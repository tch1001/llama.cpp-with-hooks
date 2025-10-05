#include "llama.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <random>

struct hook_state {
    int count;
    int max;
};

static void simple_tensor_hook(struct ggml_tensor * /*tensor*/, const char * name, int32_t il, void * user_data) {
    hook_state * state = reinterpret_cast<hook_state*>(user_data);
    if (state == nullptr) {
        return;
    }
    if (state->count < state->max) {
        fprintf(stderr, "hook: %s il=%d\n", name, il);
        state->count++;
        if (state->count == state->max) {
            fprintf(stderr, "hook: suppressing further output...\n");
        }
    }
}

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [prompt]\n", argv[0]);
    printf("\nactivation patch options (logit perturbations):\n");
    printf("  -patch {none|noise|flatten}    type of patch (default: none)\n");
    printf("  -patch-level L                 disruptiveness in [0,1] (default: 0)\n");
    printf("  -patch-sweep                   run multiple levels to compare\n");
    printf("  -seed S                        RNG seed for noise (default: 1234)\n");
    printf("\n");
}

int main(int argc, char ** argv) {
    // path to the model gguf file
    std::string model_path;
    // prompt to generate text from
    std::string prompt = "Hello my name is";
    // number of layers to offload to the GPU
    int ngl = 99;
    // number of tokens to predict
    int n_predict = 32;
    // activation patching (logit perturbation)
    std::string patch_type = "none"; // none|noise|flatten
    float patch_level = 0.0f;         // 0..1
    bool patch_sweep = false;         // run multiple levels
    uint32_t rng_seed = 1234;

    // parse command line arguments

    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) {
                    model_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try {
                        n_predict = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-ngl") == 0) {
                if (i + 1 < argc) {
                    try {
                        ngl = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-patch") == 0) {
                if (i + 1 < argc) {
                    patch_type = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-patch-level") == 0) {
                if (i + 1 < argc) {
                    try {
                        patch_level = std::stof(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                    if (patch_level < 0.0f) patch_level = 0.0f;
                    if (patch_level > 1.0f) patch_level = 1.0f;
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-patch-sweep") == 0) {
                patch_sweep = true;
            } else if (strcmp(argv[i], "-seed") == 0) {
                if (i + 1 < argc) {
                    try {
                        rng_seed = (uint32_t) std::stoul(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else {
                // prompt starts here
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argc, argv);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }

    // load dynamic backends

    ggml_backend_load_all();

    // initialize the model

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);

    if (model == NULL) {
        fprintf(stderr , "%s: error: unable to load model\n" , __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    // tokenize the prompt

    // find the number of tokens in the prompt
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);

    // allocate space for the tokens and tokenize the prompt
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        return 1;
    }

    // initialize the context

    llama_context_params ctx_params = llama_context_default_params();
    // n_ctx is the context size
    ctx_params.n_ctx = n_prompt + n_predict - 1;
    // n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
    ctx_params.n_batch = n_prompt;
    // enable performance counters
    ctx_params.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, ctx_params);

    if (ctx == NULL) {
        fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
        return 1;
    }

    // register a lightweight observation hook (prints first few tensor names per graph build)
    hook_state hstate = { 0, 20 };
    int32_t hook_id = llama_hook_add(ctx, simple_tensor_hook, &hstate);
    (void) hook_id;

    // custom sampler to patch activations indirectly via logit perturbations
    struct patch_ctx {
        int   mode;   // 0: noise, 1: flatten
        float level;  // 0..1
        std::mt19937 rng;
        std::normal_distribution<float> dist;
        patch_ctx(int m, float l, uint32_t seed) : mode(m), level(l), rng(seed), dist(0.0f, 1.0f) {}
    };

    static const llama_sampler_i PATCH_IFACE = {
        /*.name   =*/ [](const llama_sampler *) -> const char * { return "patch"; },
        /*.accept =*/ nullptr,
        /*.apply  =*/ [](llama_sampler * smpl, llama_token_data_array * cur_p) {
            auto * ctxp = reinterpret_cast<patch_ctx *>(smpl->ctx);
            if (!ctxp || cur_p == nullptr || cur_p->data == nullptr) return;
            if (ctxp->level <= 0.0f) return;
            switch (ctxp->mode) {
                case 0: {
                    const float sigma = ctxp->level; // noise scale
                    for (size_t i = 0; i < cur_p->size; ++i) {
                        cur_p->data[i].logit += sigma * ctxp->dist(ctxp->rng);
                    }
                } break;
                case 1: {
                    const float scale = ctxp->level >= 1.0f ? 0.01f : (1.0f - ctxp->level);
                    for (size_t i = 0; i < cur_p->size; ++i) {
                        cur_p->data[i].logit *= scale;
                    }
                } break;
                default: break;
            }
        },
        /*.reset  =*/ nullptr,
        /*.clone  =*/ [](const llama_sampler * smpl) -> llama_sampler * {
            auto * ctxp = reinterpret_cast<patch_ctx const *>(smpl->ctx);
            if (!ctxp) return nullptr;
            auto * nctx = new patch_ctx(*ctxp);
            return llama_sampler_init(&PATCH_IFACE, nctx);
        },
        /*.free   =*/ [](llama_sampler * smpl) {
            delete reinterpret_cast<patch_ctx *>(smpl->ctx);
            smpl->ctx = nullptr;
        },
    };

    // initialize the sampler

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    auto run_one = [&](const char * label, float level) -> int {
        // build sampler chain for this run
        auto sparams_local = sparams;
        llama_sampler * chain = llama_sampler_chain_init(sparams_local);

        int mode = 0;
        if (patch_type == "noise") mode = 0;
        else if (patch_type == "flatten") mode = 1;
        if (patch_type != "none" && level > 0.0f) {
            auto * pctx = new patch_ctx(mode, level, rng_seed);
            llama_sampler * ps = llama_sampler_init(&PATCH_IFACE, pctx);
            llama_sampler_chain_add(chain, ps);
        }
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());

        // reset KV and perf
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_perf_context_reset(ctx);

        fprintf(stderr, "\n=== PATCH: %s level=%.2f ===\n", label, level);

        // print the prompt token-by-token
        for (auto id : prompt_tokens) {
            char buf[128];
            int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                llama_sampler_free(chain);
                return 1;
            }
            std::string s(buf, n);
            printf("%s", s.c_str());
        }

        // prepare a batch for the prompt
        llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());

        // main loop
        const auto t_main_start = ggml_time_us();
        int n_decode = 0;
        llama_token new_token_id;

        for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "%s : failed to eval, return code %d\n", __func__, 1);
                llama_sampler_free(chain);
                return 1;
            }
            n_pos += batch.n_tokens;
            new_token_id = llama_sampler_sample(chain, ctx, -1);
            if (llama_vocab_is_eog(vocab, new_token_id)) {
                break;
            }
            char buf[128];
            int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
            if (n < 0) {
                fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
                llama_sampler_free(chain);
                return 1;
            }
            std::string s(buf, n);
            printf("%s", s.c_str());
            fflush(stdout);
            batch = llama_batch_get_one(&new_token_id, 1);
            n_decode += 1;
        }
        printf("\n");
        const auto t_main_end = ggml_time_us();
        fprintf(stderr, "%s: decoded %d tokens in %.2f s, speed: %.2f t/s\n",
                __func__, n_decode, (t_main_end - t_main_start) / 1000000.0f, n_decode / ((t_main_end - t_main_start) / 1000000.0f));
        fprintf(stderr, "\n");
        llama_perf_sampler_print(chain);
        llama_perf_context_print(ctx);
        fprintf(stderr, "\n");
        llama_sampler_free(chain);
        return 0;
    };

    if (patch_sweep && patch_type != "none") {
        const float levels[] = {0.00f, 0.25f, 0.50f, 0.75f};
        for (float lvl : levels) {
            if (run_one(patch_type.c_str(), lvl) != 0) {
                return 1;
            }
        }
    } else {
        if (run_one(patch_type.c_str(), patch_level) != 0) {
            return 1;
        }
    }
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
