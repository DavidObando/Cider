# ADR-0028: Context options for LlamaSession

- **Status**: Accepted
- **Date**: 2026-12-14
- **Phase**: Native decoding
- **Related**: issue #87; [ADR-0021](0021-partial-hybrid-sequence-snapshots.md); [ADR-0027](0027-normalize-sliding-window-layout-on-capture.md); [ADR-0023](0023-llama-cpp-v1-1-1-runtime-upgrade-and-soname-1-abi.md); [ADR-0030](0030-qwen4-runtime-and-drafting.md)

## Context

`LlamaSession` created its context from `llama_context_default_params()` and set only the sizes and thread
counts. Every session therefore ran with f16 K and V, flash attention `auto`, and a full-size sliding-window
(SWA) cache. Hosts that compare with llama-server, which Ollama starts with `--cache-type-k q4_0
--cache-type-v q4_0 --flash-attn on`, could not reproduce its numerics.

The KV cache also bounds the context size. Inkling 2 Mini fails to create a 32,768-token f16 context on a
24 GB card, while Ollama runs it at 131,072 tokens. The cause was hidden: the error said only
`llama_init_from_model failed`, unless a logger was attached.

`LlamaContextParams` (ADR-0023) already declares `type_k`, `type_v`, `flash_attn_type` and `swa_full`.

## Decision

`LlamaSession` and `LlamaSession.TryCreate` take an optional, trailing `context: LlamaContextOptions`
parameter:

- **`CacheTypeK` and `CacheTypeV`** are `LlamaCacheType` values, ggml types restricted to llama-server's
  `--cache-type-k/-v` list.
- **`FlashAttention`** is `Auto`, `Enabled` or `Disabled`.
- **`SwaFull`** defaults to `true`; setting it to `false` is opt-in.
- **`LlamaContextOptions.Quantized(type)`** sets both cache types and turns flash attention on.

The defaults are libllama's, so existing callers keep their behavior.

`Validate()` runs before the model is resolved or loaded. It rejects a quantized V cache with flash
attention `Disabled`, the combination libllama rejects after loading the model. `TryCreate` returns `nil`
instead.

`LlamaSession.ContextSettings` reports the settings the context was created with:

- The size, the batch size, both cache types, flash attention as requested and as resolved, `SwaFull`, and
  whether the SWA cache is window-sized.
- libllama has no getter for the flash attention it resolves under `Auto`. It decides per device and logs
  the result. So `FlashAttentionResolved` is `Enabled` or `Disabled` only when that is known in advance:
  when requested, or when a quantized V cache forces it on. Otherwise it is `Auto`.
- The startup diagnostic and the `llama_init_from_model` failure both describe these parameters. The failure
  names the likely cause (a KV cache that does not fit) and the three remedies.

With `SwaFull = false` on a model with SWA, the SWA cache holds `n_swa + n_ubatch` cells, padded to 256.
libllama reuses cells once they leave the window, so such a session cannot roll back by truncation:

- `SupportsTruncation` is `false`.
- The new `UsesPartialRollbackState` is `true`, and `TokenGenerator` takes partial state copies
  (`CaptureState(PartialOnly)`) for it, as for hybrid models. They hold the window, so restores stay exact.
- `TruncateTo` returns `false` when the window it needs is gone. This uses ADR-0027's `pos_min` check, which
  covers any SWA cache.

## Consequences

- Hosts can match llama-server's cache types and flash attention, and fit long contexts by quantizing the
  KV cache or using a window-sized SWA cache.
- Quantized caches shrink full snapshots. Restores stay exact, partial and full, on hybrid, SWA and pure
  attention models.
- An invalid combination fails fast, with an `ArgumentException` naming the option, instead of a native
  failure after the model has loaded.
- With `SwaFull = false`, rollbacks on SWA models need state copies. A host that truncates such a session
  itself must handle `TruncateTo` returning `false`.
- The constructor's and `TryCreate`'s new parameter is trailing and optional, so source callers are
  unaffected. The previous ten-parameter signatures stay as overloads that pass `nil`, so callers compiled
  against them still bind. `LlamaCppBackend` keeps libllama's defaults.
- `ContextSettings` reports what libllama runs: `BatchSize` is `llama_n_batch` (clamped to `n_ctx` for
  causal models), and `FlashAttentionResolved` is `Disabled` on Grok, where libllama turns flash attention
  off whatever was asked.

## Alternatives considered

- **One cache type for K and V:** Rejected. llama-server sets them separately, and a quantized K cache works
  without flash attention while a quantized V cache does not.
- **Default `SwaFull` to `false` as llama-server does:** Rejected. It would silently remove truncation
  rollback from SWA sessions that rely on it.
- **Read the resolved flash attention from libllama's log:** Rejected. Capturing the log needs a native log
  hook, which suppresses stderr process-wide and mixes in other sessions' lines.
- **Expose the raw `LlamaContextParams`:** Rejected. Callers could then set the fields Cider manages, such as
  `n_seq_max` and the thread counts, and the validation and reporting would be lost.
