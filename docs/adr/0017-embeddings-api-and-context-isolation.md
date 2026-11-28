# ADR-0017: Stateless text embeddings API, isolated embedding context, and OpenAI-compatible `/v1/embeddings`

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: issue #28; [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md); [ADR-0011](0011-concurrent-context-pool-on-shared-model.md); [ADR-0013](0013-explicit-configuration-and-logging-hook.md); [ADR-0014](0014-native-aot-compatibility.md)

## Context

Agent runtimes evaluating Cider as a local System One decision engine frequently need to rank or pre-filter many candidates (skills, tools, documents) by cosine similarity before running `Choice`/`Score`/`Noul` decisions on the top few. Per [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md), stateless local text embeddings belong inside Cider (`Cider.NET`, `Cider.Native`, and `Cider.Server`), while stateful vector indexes and supervised outcome heads live outside Cider.

Three concrete constraints govern the design:

1. **Dual model workflow:** Callers must be able to either reuse an already-loaded causal decision GGUF (`LlamaCppBackend.Embed(texts)`) with zero extra model configuration, or load a dedicated contrastive/encoder embedding GGUF (such as `Qwen3-Embedding-0.6B`, `EmbeddingGemma-2`, or BERT/Nomic) through the exact same `IEmbeddingBackend` contract (`LlamaEmbedder`).
2. **Strict KV/SSM prefix-cache isolation:** Running embeddings on a `LlamaCppBackend` must never disturb or clear the decision context pool's resident KV or recurrent SSM prefix caches ([ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md), [ADR-0011](0011-concurrent-context-pool-on-shared-model.md)).
3. **Lightweight vector provenance & NativeAOT cleanliness:** Every embedding batch must carry provenance metadata so callers cannot silently mix incompatible vectors across models, pooling modes, or normalization settings, and all new core/native code must remain zero-dependency and NativeAOT-clean ([ADR-0014](0014-native-aot-compatibility.md)).

## Decision

1. **Core zero-dependency embedding contracts (`src/Cider/Embeddings.gs`):**
   - `EmbeddingPooling` (`Auto`, `Mean`, `Last`, `Cls`).
   - `EmbeddingOptions` (`Pooling = Auto`, `Normalize = true`, `TruncateToContext = false`, `AddSpecialTokens = true`). When `TruncateToContext` is `false`, inputs exceeding the context window fail fast with `StateTooLargeException`.
   - `EmbeddingProvenance(ModelId, ModelHash, Pooling, Normalized, Dimensions)` where `Pooling` always records the **resolved** effective pooling mode (never `Auto`) and `ModelHash` is the lowercase 64-character SHA-256 hex digest of the exact GGUF file opened at model-load time (`LlamaEmbedder` computes it during construction from the opened file handle; `LlamaCppBackend` retains a read-only `FileStream` handle and hashes it lazily via a cancellation-aware `BoundFileHasher` outside the embedding context semaphore, releasing the handle immediately once cached).
   - `EmbeddingBatchResult(Embeddings, Dimensions, PromptTokens, Provenance)`. [ADR-0019](0019-multi-sequence-embedding-batches-and-per-row-tokens.md) adds ordered per-row `RowTokens` and `NativeEvaluations`.
   - `EmbeddingMath` (`CosineSimilarity`, `L2Norm`, `L2Normalize`, `L2NormalizeInPlace`, `FormatPoolingWireName`, `TryParsePoolingWireName`), computing norms and dot products in `float64`, rejecting dimension mismatches with `ArgumentException`, and handling zero-norm or empty vectors safely without `NaN`.
   - `IEmbeddingBackend` (`Embed(texts, options?, ct?)` and `EmbedAsync(texts, options?, ct?)`), also implemented on `DeterministicLogitBackend` via sparse signed feature hashing for CI-safe unit and server tests.

2. **Isolated native `llama.cpp` execution (`src/Cider.Native/LlamaEmbedder.gs`, `LlamaCppBackend.gs`, `LlamaCppInterop.gs`):**
   - Bind the verified `b12110` blittable P/Invoke exports (`llama_model_n_embd`, `llama_model_n_embd_out`, `llama_model_has_encoder`, `llama_model_has_decoder`, `llama_pooling_type`, `llama_set_embeddings`, `llama_set_causal_attn`, `llama_encode`, `llama_get_embeddings`, `llama_get_embeddings_ith`, `llama_get_embeddings_seq`, `llama_n_batch`, `llama_n_ubatch`).
   - **Shared `LlamaEmbeddingRunner` engine** used by both `LlamaCppBackend` (implementing `IEmbeddingBackend`) and standalone `LlamaEmbedder` (implementing `IEmbeddingBackend`, `ITokenCountingBackend`, `IDisposable`, supporting `LlamaDeviceOptions`, `ExplicitConfiguration`, `ICiderLogger`, `threads`, `threadsBatch`, `nCtx`, `nBatch`):
     - **Context isolation:** `LlamaCppBackend` allocates a **dedicated lightweight `llama_context`** lazily on the first `Embed`/`EmbedAsync` call (sharing the already-loaded `llama_model` weights, `n_seq_max = 1` unless a request opts into multi-sequence evaluation per [ADR-0019](0019-multi-sequence-embedding-batches-and-per-row-tokens.md), `embeddings = 1`, `swa_full = 0`, `n_outputs_max = 0`, `n_outputs_max_per_seq = 0`), guarded by its own `SemaphoreSlim(1, 1)` and `SlotAbortControl` wired to `LlamaCppBackend`'s statically rooted `LlamaAbortCallback`. Decision context slots and their KV/SSM prefix caches are never touched.
     - **Pooling resolution (`Auto`):** On first `Auto` invocation, `LlamaEmbeddingRunner` probes `llama_pooling_type(ctx)` with `LLAMA_POOLING_TYPE_UNSPECIFIED`. If the GGUF declares a native pooling mode (`Mean`, `Last`, or `Cls`), that mode is retained and cached; if it reports `LLAMA_POOLING_TYPE_NONE` (as standard causal LLMs like `Qwen3-0.6B` do), `Auto` resolves to `EmbeddingPooling.Mean` and recreates the context with `LLAMA_POOLING_TYPE_MEAN`. Switching explicit pooling modes (`Mean`, `Last`, `Cls`) cleanly recreates the embedding context when the resolved mode changes.
     - **Non-causal vs. causal models:** Attention type is detected independently of encoder/decoder topology via `llama_get_causal_attn`. Both encoder-only models (`llama_model_has_encoder && !llama_model_has_decoder`, using `llama_encode` and `LLAMA_ATTENTION_TYPE_NON_CAUSAL`) and bidirectional decoder-based embedding GGUFs (`llama_get_causal_attn == false`, using `llama_decode`) run as single whole-sequence batches with `n_batch = n_ubatch = n_ctx` and matching single-batch overflow limits so bidirectional attention is never broken across chunks. Multi-chunk evaluation across `n_batch` boundaries (exact token-count-weighted mean accumulation for `Mean`, final-chunk readout for `Last`, first-chunk readout for `Cls`) is reserved strictly for causal decoder models. Encoder-decoder models throw `NotSupportedException`.
     - **Disposal ordering:** `LlamaCppBackend.Dispose()` guards disposal entry atomically (`disposeEntered`) before signaling abort on the embedding runner and decision slots, cancels any active provenance hashing, drains and frees the dedicated embedding `llama_context` and bound file handle *before* `llama_model_free(modelPtr)`, and frees unmanaged abort flag memory only after detaching callbacks.

3. **OpenAI-compatible `POST /v1/embeddings` on `cider-server` (`src/Cider.Server/`):**
   - Exposed over both loopback TCP and `--socket` local IPC (Unix domain sockets / Windows named pipes), enforcing the same Bearer auth (`401`), `--max-inflight` (`529`), body size limit (`413`), request timeout (`504` `code: "deadline_exceeded"`), cancellation (`499` `code: "cancelled"`), and context overflow (`413` `code: "state_too_large"`) guarantees as `/v1/systemone`.
   - Accepts `{"model": "...", "input": "text" | ["t1", ...], "pooling": "auto"|"mean"|"last"|"cls", "normalize": true, "truncate_to_context": false, "timeout_ms": N}` (rejecting missing/empty/non-string input or invalid options with `400`/`422`).
   - Returns the OpenAI `object: "list"` response shape (`data[]`, `model`, `usage`) plus a Cider `provenance` block (`model_id`, `model_hash`, `pooling`, `normalized`, `dimensions`).
   - Adds `--embedding-gguf <path>`, `--embedding-model <id>`, and `--embedding-context-size N` to `ServerCliOptions` / `Program.gs` (enforcing absolute paths under `--explicit-config` while keeping `--context-size` / `--state-truncation` validated strictly against the decision backend): when `--embedding-gguf` is supplied, `/v1/embeddings` routes to a dedicated `LlamaEmbedder` (sharing `--model` unless `--embedding-model` is explicitly set, in which case `GET /v1/models` advertises both IDs and `--enforce-model-id` validates `/v1/embeddings` against `--embedding-model`); when omitted, `/v1/embeddings` delegates to the active backend if it implements `IEmbeddingBackend` or returns `501` (`code: "not_implemented"`).

## Consequences

Positive:

- Hosts can obtain both System One decisions and dense text embeddings from one in-process `LlamaCppBackend` without configuring a second model or disturbing `StateFirstV1` KV/SSM prefix caches (`0` prefix tokens re-evaluated after `Embed`, verified on `Qwen3-0.6B`).
- Hosts requiring higher retrieval accuracy can load a dedicated contrastive embedding GGUF via `LlamaEmbedder` or `cider-server --embedding-gguf` using the same API and wire contract.
- Provenance metadata makes cross-model and cross-pooling vector mismatches explicit to callers.
- Both `Cider.NET` and `Cider.Native` maintain zero trim/AOT warnings under `PublishAot=true`.

Negative:

- Calling `Embed` on `LlamaCppBackend` allocates one extra lightweight single-sequence `llama_context` (lazily, only if `Embed` is actually called).
- Switching between different explicit pooling modes (`Mean` ↔ `Last` ↔ `Cls`) on the same runner recreates the embedding context.

Neutral:

- Callers that never invoke `Embed` incur zero additional native memory or startup overhead on `LlamaCppBackend`.

## Alternatives considered

- **Reusing a decision pool `llama_context` slot and toggling `llama_set_embeddings`:** Rejected because `llama_pooling_type` is fixed at context creation and running embedding passes on a decision slot would wipe resident `#19` KV/SSM prefix caches.
- **Returning raw `float[][]` without provenance:** Rejected per [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md) because silently comparing embeddings produced under different models, GGUF quantizations, or pooling modes causes subtle retrieval degradation.
- **Bundling a vector index inside Cider:** Rejected per [ADR-0007](0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md) to keep Cider focused strictly on stateless local inference primitives.
