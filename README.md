# Hooks for llama.cpp

I wrote this simple toy example because as per my current understanding, only pytorch supports an API for adding hooks to the model. I wanted to try activation patching and other things made possible by hooks, on GGUF files. So I hacked together this project to add hooks to llama.cpp.

## Usage

```bash
cmake -B build -config Release -j 31
./build/bin/llama-simple -m ~/Documents/llama.cpp/darkidol_weights.gguf -patch noise -patch-level 0 -p "hi"
./build/bin/llama-simple -m ~/Documents/llama.cpp/darkidol_weights.gguf -patch noise -patch-level 0.5 -p "hi"
```

Observe that both commands produce different output!

Looking at `hoot.filtered`, I also think there is a potential project to write a tool to help analyse the ggml_debug output.