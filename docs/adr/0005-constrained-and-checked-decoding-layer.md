# ADR-0005: Separate constrained and checked decoding layer in Cider.Native

- **Status**: Accepted
- **Date**: 2026-11-17
- **Phase**: Decoding
- **Related**: `docs/DESIGN.md` §8; PR #11; `src/Cider.Native/README.md`; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md)

## Context

`Cider.NET`'s System One decision primitives (`Choice`, `Score`, `Noul`) intentionally never generate tokens ([ADR-0001](0001-single-pass-logit-readout-and-primitives.md)). However, hosts such as Oats also need low-level token-by-token generation over the same local `llama.cpp` runtime—specifically for grammar-constrained decoding, per-step logit masking, and "seal-and-bind" workflows that pause at statement boundaries, validate the generated prefix with a compiler, roll back on error, and ban rejected tokens.

Adding generation methods onto `LlamaCppBackend` would blur the non-generating System One contract, while building a second `llama.cpp` wrapper outside Cider would duplicate native interop, GGUF loading, and GPU placement.

## Decision

Add a **separate, dedicated decoding layer** under `src/Cider.Native/Decoding/` (`LlamaSession`, `LlamaVocabulary`, `Utf8PieceDecoder`, `SamplingOptions`, `LlamaSampler`, `TokenMask`, `TokenGenerator`) without altering `LlamaCppBackend` or the System One decision path.

Lock six low-level design invariants for the decoding layer:

1. **Managed `llama_sampler_apply` loop (no native callbacks):** Fill a pinned `llama_token_data` array from logits in G#, apply `TokenMask` (allow/deny/sparse/dense biases) while filling, then run the grammar sampler and the selection chain (`llama_sampler_apply`).
2. **Grammar isolated from RNG selection chain:** Keep the GBNF grammar sampler separate from the temperature/top-k/top-p/min-p/dist chain so checkpoints clone grammar state (`llama_sampler_clone`) without rolling back RNG state, ensuring retries draw fresh samples. `Accept` refuses grammar-rejected tokens before calling into `llama.cpp` so C++ exceptions never cross the C ABI.
3. **Unconstrained-first grammar fast path (default on):** Sample unconstrained first and execute the full-vocabulary grammar pass only when the sampled token is rejected—exact for greedy decoding and substantially faster on unconstrained tokens.
4. **Lazy token evaluation:** Defer evaluating each sampled token until the start of the next step so a callback-triggered rollback never pays to decode a rejected token.
5. **Dual snapshot strategies (`Auto` / `Truncate` / `StateCopy`):** `Truncate` (`llama_memory_seq_rm`) provides `O(1)` host-time rollback on pure-attention models; `StateCopy` (`llama_state_seq_get/set_data_ext`) supports hybrid/recurrent models at `O(length)` copy cost; `Auto` chooses `Truncate` when supported.
6. **Bounded termination:** Callers supply `GenerationOptions.MaxSteps` and `MaxRollbacks` (and should update the mask on rollback under greedy decoding to avoid replaying identical tokens).

## Consequences

Positive:

- Preserves `LlamaCppBackend` and `Cider.NET` as a clean, zero-generation System One decision engine.
- Gives hosts like Oats full step-level control (grammar, logit masks, partial-UTF-8-safe streaming, compiler-checked rollback) sharing Cider's native runtime and device placement.
- Avoids native-to-managed callbacks across P/Invoke and prevents C++ exceptions from unwinding across the C ABI.

Negative:

- `Cider.Native` maintains two distinct native session types (`LlamaCppBackend` and `LlamaSession`) over `libllama`.
- `StateCopy` rollback cost scales linearly with context length on hybrid/recurrent models (~0.1 MiB/token on `Qwen3-0.6B` at F16 KV).

Neutral:

- Establishes the pattern for `Cider.Native` hosting multiple independent, stateless/low-level native primitives over `libllama` (later extended to embeddings in [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md)).

## Alternatives considered

- **Adding generation methods directly to `LlamaCppBackend`:** Rejected to avoid muddying the non-generating System One contract and per-decision prefix-rewinding state machine.
- **Calling `llama_sampler_sample` with native custom sampler callbacks:** Rejected to avoid reverse P/Invoke callbacks on the per-token hot path and NativeAOT complications.
- **Using an external daemon (Ollama/vLLM) for checked decoding:** Rejected because HTTP APIs cannot pause mid-token, apply dynamic per-step `TokenMask` updates, and roll back KV + grammar state in sub-millisecond loops.
