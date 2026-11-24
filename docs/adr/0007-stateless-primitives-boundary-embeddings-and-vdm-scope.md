# ADR-0007: Stateless local inference primitives in Cider; stateful VDM capabilities on top

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Architecture
- **Related**: issue #28, issue #19, [ADR-0001](0001-single-pass-logit-readout-and-primitives.md), [ADR-0005](0005-constrained-and-checked-decoding-layer.md); `markrussinovich/venn-vdm`

## Context

Evaluating Cider for Oats (issue #28, gap G11) highlighted a common agent-loop pattern: embed many candidates (skills, tools, documents), pre-filter them by cosine similarity, and run Cider `Noul`/`Choice` decisions only on the top few.

In parallel, exploring [markrussinovich/venn-vdm](https://github.com/markrussinovich/venn-vdm) (a Vector Decision Model) showed a broader class of embedding-native capabilities: persistent vector stores, historical outcome routing (`nearest_outcome`), one-call custom task heads (logistic regression, residual Choice, ridge/kernel regression, compiled outcome heads), and collection-level operations (`nearest_reference`, `set_membership`, `population_shift`, `index_apply`).

This raised an architectural boundary question: should Cider grow into a full Venn-style VDM framework, and where should the embeddings API (#28) live?

## Decision

Draw Cider's scope strictly at **stateless, low-level local model inference primitives**, and keep **stateful VDM capabilities** in a separate layer on top of Cider:

1. **Inside Cider (`Cider.Native` + optional `Cider.Server`) — three stateless primitives:**
   - **Decide:** System One single-pass logit readout (`Choice`, `Score`, `Noul`; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md)).
   - **Decode:** Constrained and checked token generation ([ADR-0005](0005-constrained-and-checked-decoding-layer.md)).
   - **Embed (issue #28):** Batch text embeddings (`Embed(texts)` on `LlamaCppBackend` / `Cider.Native` and optional `POST /v1/embeddings` on `cider-server`). Embeddings belong in Cider because they directly depend on `libllama`, `LlamaDevices`, GGUF loading, tokenization, pooling (`llama_context_params.embeddings` / `pooling_type`), and `Cider.Native.Runtime.<rid>`.
2. **Design requirements for Cider's embedding primitive (#28):**
   - **Model-agnostic:** Support both reusing an already-loaded causal decision GGUF (zero extra model config) and loading a dedicated contrastive embedding GGUF (e.g., `Qwen3-Embedding-0.6B` or `EmbeddingGemma-2`) through the same API, since causal-LLM pooled hidden states are often weaker for retrieval than dedicated embedders.
   - **Lightweight vector provenance:** Return metadata alongside vectors (model identifier/hash, pooling mode, normalized flag, dimension) so callers cannot silently compare incompatible vectors across model or pooling changes.
   - **Context isolation:** Use a dedicated lightweight `llama_context` (sharing loaded `llama_model` weights) so embedding passes do not disturb `#19` KV/SSM prefix cache state on the decision context.
3. **Outside / on top of Cider (Oats or a separate Venn-style library):**
   - Vector store adapters and persistence (FAISS, SQLite-vec, Qdrant, pgvector, etc.).
   - Candidate pre-filtering indexes and historical outcome ledgers (`nearest_outcome`).
   - Supervised head training, cross-validation, and custom-head persistence.
   - Collection analytics (population shift, set membership, full-index sweeps) and hybrid escalation orchestration (fast vector decision -> Cider System One fallback/refiner).

## Consequences

Positive:

- Keeps `Cider.NET` and `Cider.Native` lean, deterministic, and free of database adapters, vector-index dependencies, or ML training pipelines.
- Eliminates duplicate `llama.cpp` native interop by hosting embeddings directly in `Cider.Native`.
- Enables a clean hybrid architecture where Oats or a dedicated Venn-style library consumes Cider as both its local embedding reader and its System One escalation engine.

Negative:

- Callers wanting Venn-style outcome memory or trained linear/regression heads must implement or import a separate higher-level layer rather than getting them out of the box in Cider.
- Using one causal GGUF for both decisions and embeddings may trade retrieval accuracy for deployment simplicity unless the host configures a dedicated embedding GGUF.

Neutral:

- Mirrors `Cider.Native`'s existing separation between `LlamaCppBackend` (decisions) and `Decoding/` (generation).

## Alternatives considered

- **Building Venn-style outcome stores, family training, and vector adapters directly into Cider:** Rejected because stateful storage, index management, and supervised fitting conflict with Cider's identity as a minimal, zero-alloc local inference engine and would force storage/training dependencies on all System One consumers.
- **Placing embeddings (#28) in a separate library on top of Cider:** Rejected because computing embeddings requires direct `libllama` context/pooling/tokenizer access and native runtime packaging that already live in `Cider.Native` and `Cider.Native.Runtime.<rid>`.
