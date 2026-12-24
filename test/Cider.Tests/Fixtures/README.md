# Test fixtures

These models have random weights and a 128-token vocabulary, and produce no meaningful text. The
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
For b13696 the four-byte `*.pooling_type` metadata value in each fixture was changed from the
old unsigned `-1` sentinel (now rejected by the loader) to `LLAMA_POOLING_TYPE_NONE` (0).
The random weights are unchanged.

The Qwen4 and DFlash2 integration tests use two additional synthetic GGUFs. Neither contains trained weights.

- `qwen4exp-random.gguf`: b13696 `test-llama-archs -a qwen4exp -s 13696 -o <dir>`, with
  `n_embd=128`, `n_ff=64`, four indexer heads and indexer top-k 16. Two layers, four
  hyper-connection streams, and a sparse budget small enough to exercise QSA in a short test.
- `dflash2-random.gguf`: one F32 `dflash` layer, width 128, two 64-wide attention heads, one KV
  head, FFN 64, attention-input taps at layers 0 and 1, causal, mask ID 127, block size 8,
  convolution kernel/group 2/16, selector rank/top-k 16/4. Matrices drawn from a normal
  distribution (NumPy seed 13696, standard deviation 0.035); norm weights are ones.
  The tests check verification, state and rollback, not draft quality.
