# Test fixtures

Both models have random weights and a 128-token vocabulary, and produce no meaningful text. The
sliding-window tests (`LlamaSlidingWindowRestoreIntegrationTests`, ADR-0027) use them because their cache
layout after a `RestoreState` differs from the live one, as in Inkling 2 Mini.

- `inkling2-random.gguf` (1.4 MB): `inkling2`, 3 layers (two of them sliding-window attention with a
  32-token window), `n_embd` 128, 4 heads, 2 experts. It is a hybrid model (shortconv recurrent state),
  like Inkling 2 Mini.
- `gemma3-random.gguf` (0.9 MB): `gemma3`, pure attention, 2 layers, `n_embd` 128, 2 heads, `n_ff` 64,
  a 32-token window. Unlike the hybrid model, its sequence can be truncated.

They were written by llama.cpp b12977's `tests/test-llama-archs.cpp` model builder
(`llama_model_save_to_file` on the models it builds for `LLM_ARCH_INKLING2` with its default sizes, and
for `LLM_ARCH_GEMMA3` with `n_embd` 128 and `n_ff` 64 instead of its defaults).
