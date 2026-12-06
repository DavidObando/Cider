# ADR-0024: Managed Qwen3 attention geometry (GQA, Q/K RMSNorm, RoPE) and fail-closed GGUF validation

- **Status**: Accepted
- **Date**: 2026-12-04
- **Phase**: Native / Managed Engine
- **Related**: issues #54, #55; PRs #63, #64, #73, #74; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md)

## Context

`Cider.Native` ships a pure-managed G# GGUF v3 parser (`GgufFile`) and reference transformer backend (`Qwen3ManagedBackend`) that operate without `libllama`. Two gaps affected correctness and safety on real and untrusted GGUF files:

1. **Unbounded GGUF header math:** `GgufFile` cast raw `uint64` tensor dimensions and relative offsets to `int64`, computed quantized block counts as `(totalElements + blockSize - 1) / blockSize` without overflow protection, and did not check that each tensor's `[absOffset, absOffset + byteLen)` span lay within the file length. Crafted or truncated GGUF files could wrap signed arithmetic or trigger out-of-range reads later during scoring.
2. **Simplified managed attention math:** `Qwen3ManagedBackend` previously projected `Q`, `K`, and `V` as square `embdDim x embdDim` matrices, omitted grouped-query attention (GQA), skipped per-head Q/K RMSNorm, and did not apply rotary position embeddings (RoPE). It also lacked validation that GGUF 2D weight tensors (`[ne0, ne1] = [inDim, outDim]`) matched the declared head counts and embedding dimension.

## Decision

1. **Fail-closed GGUF tensor bounds validation (`GgufFile`):**
   - Reject any tensor dimension exceeding `Int64.MaxValue` and guard element-count multiplication against `int64` overflow.
   - Compute quantized block counts using overflow-safe ceiling division (`((totalElements - 1L) / blockSize) + 1L` when `totalElements > 0L`, else `0L`) before multiplying by `typeSize`.
   - Reject relative tensor offsets exceeding `Int64.MaxValue - DataSectionOffset` and reject any tensor whose `[absOffset, absOffset + byteLen)` span exceeds `BaseStream.Length`. All violations throw `InvalidDataException` during header parsing.
2. **Full Qwen3 attention geometry and strict shape validation (`Qwen3ManagedBackend`):**
   - Read 2D GGUF attention weights in `ggml` `[inDim, outDim]` layout (`attn_q`, `attn_k`, `attn_v` as `[embdDim, projDim]`; `attn_output` as `[qDim, embdDim]`) and validate 1D norm tensor lengths (`attn_norm`, optional `attn_q_norm`, `attn_k_norm`).
   - Read `<arch>.attention.head_count` and `<arch>.attention.head_count_kv` (falling back to `qwen3.*` keys), verify `qDim % headCount == 0`, `headCount % kvHeadCount == 0`, `kDim == headDim * kvHeadCount`, and `vDim == kDim`, and map each query head `h` to KV head `h * kvHeadCount / headCount`.
   - Apply optional per-head Q/K RMSNorm (`attn_q_norm.weight`, `attn_k_norm.weight`) before RoPE.
   - Apply RoPE per head using frequency base resolved from `<arch>.rope.freq_base`, `qwen3.rope.freq_base`, `<arch>.rope.theta`, or `qwen3.rope.theta` (defaulting to `1,000,000.0` for `qwen*` architectures and `10,000.0` otherwise).
   - Expose `LoadedLayerCount` and throw `InvalidOperationException` on any inconsistent head metadata or tensor shape.

## Consequences

Positive:

- Malformed or truncated GGUF files fail immediately and deterministically at parse time with `InvalidDataException` before allocating tensor buffers.
- `Qwen3ManagedBackend` implements mathematically faithful Qwen3 causal self-attention (GQA, per-head Q/K RMSNorm, and RoPE) and rejects misshaped GGUF layers instead of silently misinterpreting weights.

Negative:

- Synthetic GGUF test fixtures and custom models loaded by `Qwen3ManagedBackend` must declare valid `[inDim, outDim]` attention shapes and consistent `head_count` / `head_count_kv` metadata.

Neutral:

- `GgufWriter.BuildSyntheticGguf` gains optional `extraUInt32Metadata` and `extraFloat32Metadata` parameters so tests can construct valid multi-head GGUF fixtures with custom `rope.freq_base`.

## Alternatives considered

- **Allow inconsistent attention dimensions and fall back to single-head `embdDim` attention:** Rejected because silently ignoring GQA/RoPE metadata produces wrong logits without alerting the caller.
- **Defer GGUF bounds checks until `ReadTensorBytes`:** Rejected because callers inspect `GgufFile.Tensors` immediately after `Open` and expect invalid files to be rejected before use.
