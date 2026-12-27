# ADR-0019: Multi-sequence embedding batches and per-row token metadata

- **Status**: Accepted
- **Date**: 2026-11-27
- **Phase**: Core / Native
- **Related**: issue #50; [ADR-0017](0017-embeddings-api-and-context-isolation.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md); [ADR-0014](0014-native-aot-compatibility.md)

## Context

`EmbeddingBatchResult` reported only an aggregate `PromptTokens`. When `TruncateToContext = true`, a caller could not tell which rows were cut, so hosts that need exact per-row truncation metadata (for example Hyperplane's `CiderEmbedder`) called `Embed` once per row. Separately, `LlamaEmbeddingRunner` created its embedding context with `n_seq_max = 1` and evaluated every row in its own native call, so even a large batch paid one `llama_decode`/`llama_encode` per row. Callers that coalesced rows saw no throughput gain.

llama.cpp `b12110` can evaluate several independent sequences in one call: each token carries a sequence id, the attention mask keeps sequences apart, and `llama_get_embeddings_seq(ctx, seq)` returns each sequence's pooled vector. It has hard limits that abort the process if exceeded (`n_tokens <= n_batch`, and for encoders or non-causal attention `n_tokens <= n_ubatch`). With a unified KV cache the batch is split by `split_simple(n_ubatch)`, so a sequence that crossed a micro-batch boundary would be pooled from partial state.

## Decision

1. **Per-row token metadata (additive, `Cider.NET`):**
   - New `EmbeddingRowTokens(OriginalTokens, EffectiveTokens)` with `Truncated = EffectiveTokens < OriginalTokens`.
   - `EmbeddingBatchResult.RowTokens` is an ordered array with one entry per input. `nil` means the backend did not report per-row counts (third-party `IEmbeddingBackend` implementations keep working unchanged). `LlamaEmbedder`, `LlamaCppBackend` and `DeterministicLogitBackend` always fill it.
   - Counts come from the exact token sequence the backend evaluates: the literal input string (including any prefix the caller prepended), tokenized with `EmbeddingOptions.AddSpecialTokens` and without special-token parsing. `PromptTokens` stays the sum of `EffectiveTokens`. An empty string reports whatever the tokenizer produces for it (zero, or just the BOS token on models that add one). In the llama.cpp backends (`LlamaEmbedder` and `LlamaCppBackend`, which share the embedding runner), rows with zero tokens are not evaluated and get a zero vector; `DeterministicLogitBackend` keeps its existing deterministic vector for empty input.
   - `EmbeddingBatchResult.NativeEvaluations` reports how many `llama_decode`/`llama_encode` calls served the request (`0` means not reported).

2. **Opt-in multi-sequence evaluation (`Cider.Native`):**
   - New `EmbeddingOptions.MaxSequencesPerBatch` (default `1`, range `1..EmbeddingOptions.MaxSequencesPerBatchLimit` = `64`, otherwise `ArgumentOutOfRangeException`). The default keeps the previous one-row-per-call behavior.
   - When a request asks for more than one sequence and has at least two non-empty rows, the runner recreates its isolated embedding context (lazily, and only to grow) with `n_seq_max = MaxSequencesPerBatch` and `kv_unified = 1`, so every sequence can use the full context window. The capacity is capped by the context's `n_batch`: llama.cpp reserves one output per sequence and aborts the process with `GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)` when `n_seq_max` exceeds its output budget, which defaults to `n_batch`. The cap is remembered so later requests do not recreate the context.
   - Rows are grouped in input order. A group holds at most `MaxSequencesPerBatch` rows whose total length fits `min(n_ctx, n_batch, n_ubatch)`, so the whole group runs in one micro-batch and every row is pooled from one graph evaluation. Each row uses its own sequence id and positions starting at `0`, and the memory is cleared before every group. Rows longer than that budget use the existing single-row path (including chunked causal evaluation).
   - Follow-up for Cider #52 / DavidObando/Hyperplane#48: standalone `LlamaEmbedder` accepts allocation-time
     `LlamaEmbeddingCapacityOptions.TotalTokens` independently of per-input `nCtx`. The audited
     `gemma-embedding2` graph in llama.cpp b12110 uses model-declared RoPE parameters and row-local positions;
     unified KV storage can therefore grow without extending any row's attention/position range.
     Expanded allocations set native context, batch and microbatch to the total budget, capped at 16384
     tokens. Other architectures/scaling modes fall back rather than assuming context-dependent graphs
     preserve representations. Failed expanded allocations retry legacy capacity. Per-row planning
     uses the original input limit separately from the actual aggregate packing budget.
     `EmbeddingBatchResult.Capacity` and `LlamaEmbedder.Capacity` expose requested/effective native
     allocation and fallback status separately from unchanged vector provenance. See the
     [native API guide](../../src/Cider.Native/README.md#independent-packed-token-capacity) for identity,
     memory and external-runtime caveats.
   - Truncation and strict-mode (`StateTooLargeException`) checks run for every row before any evaluation. Results are assembled only after every group succeeds, so cancellation, disposal or a native error never publishes partial rows.
   - `LlamaEmbedder.SupportsMultiSequenceEvaluation` reports whether packing is available.

3. **Safe fallback:** Recurrent and hybrid models (`llama_model_is_recurrent`/`llama_model_is_hybrid`), and native runtimes that do not export those two model queries, never pack and evaluate rows one at a time. Encoder-decoder models also report `SupportsMultiSequenceEvaluation = false`, but they are not supported for embeddings on any path: `Embed`/`EmbedAsync` throw `NotSupportedException`, as before this change. If `llama_init_from_model` fails with `n_seq_max > 1`, or a packed call returns a non-abort error or no per-sequence pooled output, the runner disables packing for its lifetime and evaluates rows one at a time. `RowTokens` is reported the same way on every path.

4. **No server wire change:** `POST /v1/embeddings` keeps its request and response shape and the default one-row-per-call evaluation.

## Consequences

Positive:

- One request returns ordered, exact per-row truncation metadata, so callers no longer need one `Embed` call per row.
- Measured on an RTX 4060 Laptop GPU (Vulkan), 32 short rows run 2.3× to 7.0× faster at 4 to 16 sequences per call; CPU gains are smaller (1.03× to 1.21×). See [`docs/BENCHMARKS.md`](../BENCHMARKS.md) §6.
- A packed row does not depend on the content of its neighbors: replacing the other rows with different text of the same token count leaves its vector unchanged on CPU (cosine > 0.99999 in the model-gated test; bit-identical when measured on an M5 Max).

Negative:

- Packed and single-row vectors are numerically close but not bit-identical, because different batch shapes can select different kernels and accumulation orders. Observed minimum cosine against the single-row path: 0.99901 (Qwen3-0.6B `Q4_K_M`, last-token pooling, CPU), 0.99971 (same model, mean pooling), 0.999993 (EmbeddingGemma BF16, CPU and Vulkan). Do not mix packed and single-row vectors where exact equality is required, and do not assume identity across devices, quantizations or llama.cpp builds.
- The *total token count* of a call can change a packed row slightly, because it selects the kernels. On macOS, ggml's Accelerate backend takes over matrix products from 32 tokens per call, even when only the CPU is selected. Measured on an M5 Max with mean pooling (issue #100), a row's vector changed when the call reached 32 tokens and again at 64 tokens. The cosine across each step was 0.99967 and 0.99979 with Qwen3-0.6B `Q4_K_M`, and above 0.99999999 with the same weights converted to F16. We did not trace the step at 64.
- A multi-sequence context reserves compute buffers for more outputs, so the first packed request on a runner recreates the embedding context.

Neutral:

- Callers that keep `MaxSequencesPerBatch = 1` see the same native calls as before, plus the new `RowTokens` and `NativeEvaluations` fields.

## Alternatives considered

- **Pack whenever the batch fits, without an option:** Rejected because it changes vectors (slightly) for existing callers and enlarges the context; packing stays opt-in.
- **Split packed batches across micro-batches (`n_ubatch < n_tokens`):** Rejected because `split_simple` can split a sequence across micro-batches, which breaks pooling, and non-causal models assert on it.
- **Separate KV streams per sequence (`kv_unified = 0`):** Rejected because llama.cpp then divides `n_ctx` by `n_seq_max`, so long rows would no longer fit.
- **Return only a per-row truncated flag:** Rejected because callers also need original lengths to report how much text was dropped.
