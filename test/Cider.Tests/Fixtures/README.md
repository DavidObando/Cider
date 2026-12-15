# Test fixtures

`inkling2-random.gguf` is a 1.4 MB `inkling2` model with random weights and a 128-token vocabulary. It
has 3 layers (two of them sliding-window attention with a 32-token window), `n_embd` 128, 4 heads and 2
experts. It produces no meaningful text; the sliding-window restore tests
(`LlamaSlidingWindowRestoreIntegrationTests`, ADR-0027) use it because its cache layout after a
`RestoreState` differs from the live one, as in Inkling 2 Mini.

It was written by llama.cpp b12977's `tests/test-llama-archs.cpp` model builder
(`llama_model_save_to_file` on the model it builds for `LLM_ARCH_INKLING2` with its default sizes).
