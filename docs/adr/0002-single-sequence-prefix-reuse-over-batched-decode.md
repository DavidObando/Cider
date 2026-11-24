# ADR-0002: Single-sequence prefix rewind and state restore instead of multi-sequence batched decode

- **Status**: Accepted
- **Date**: 2026-11-13
- **Phase**: Native
- **Related**: `docs/DESIGN.md` §3.2, §4.2, §6.2; PR #10; issue #19

## Context

A single Cider `DecisionRequest` carries one shared `State` and 1 to 256 named `Questions` (plus optional permutation branches). Re-evaluating the `System + State` prefix from scratch for every question wastes most of the prefill work.

Two low-level realities constrain how `LlamaCppBackend` can reuse prefix computation in `llama.cpp`:

1. **Hybrid SSM + Attention architectures (`Qwen3.5` / `Qwen3.8`, `Tev1`, `Mapika/decider`):** Three of every four layers maintain recurrent convolutional/SSM state alongside GQA KV layers. Unlike pure-attention `Qwen3`, `llama.cpp` cannot rewind recurrent SSM state by merely truncating KV cache positions; it requires saving and restoring a sequence state snapshot at the prefix boundary.
2. **Multi-sequence batch decode drift:** Packing multiple question suffixes as separate `seq_id` branches into one `llama_decode` batch causes `llama.cpp` readout probabilities to shift depending on sibling prompts in the batch (measured up to `0.02` in `BF16` and `0.16` in `Q4_K_M` on `Mapika/decider-2b-GGUF`).

## Decision

In `LlamaCppBackend`, Cider evaluates the shared `System + State` prefix **once** on `seq_id = 0` (`n_seq_max = 1`), and evaluates each question suffix **sequentially, one branch per `llama_decode` call** on `seq_id = 0`:

- **Pure-attention models (e.g., `Qwen3`):** Truncate suffix KV positions back to the prefix boundary via `llama_memory_seq_rm` (`O(1)` host time).
- **Hybrid/recurrent models (e.g., `Qwen3.5`, `Tev1`, `decider`):** Capture a prefix checkpoint via `llama_state_seq_get_data_ext` once after evaluating the shared prefix and restore it via `llama_state_seq_set_data_ext` before each branch.
- **No multi-sequence sibling batching:** Cider never packs multiple question branches into a single multi-sequence `llama_decode` batch.

In addition, for the pure managed G# GGUF path (`Qwen3ManagedBackend`), Cider implements `SelectiveLmHead`, projecting the final hidden state only against the $K \le 255$ permitted candidate rows of the unembedding matrix instead of all vocabulary rows.

## Consequences

Positive:

- Preserves exact question independence: adding, removing, or reordering sibling questions changes any question's probability by $< 10^{-5}$.
- Achieves 100% shared-prefix reuse on both pure-attention models and hybrid SSM models (where stateless Ollama HTTP suffers `0` cached tokens on hybrid `qwen35`).
- Keeps `n_seq_max = 1`, minimizing KV cache memory footprint.
- `SelectiveLmHead` delivers ~`38,000×` output-head speedup on small $K$ in managed execution.

Negative:

- Sequential suffix evaluation trades away theoretical multi-branch GPU batch throughput for numerical independence.
- Hybrid SSM state restore copies sequence state through host memory, so per-branch overhead grows with prefix length on recurrent models.
- Single-context `seq_id = 0` ownership serializes concurrent requests against one backend instance until explicit concurrency support (issue #21) is added.

Neutral:

- Cross-request prefix/KV reuse (issue #19) builds on the same prefix-boundary rewind/checkpoint mechanism.

## Alternatives considered

- **Multi-sequence batched `llama_decode` (`seq_id = 0..Q-1`):** Rejected because sibling prompts perturb logits by up to `0.16` in quantized models, violating question-independence invariants.
- **Re-evaluating the full `System + State + Question` prompt per branch:** Rejected because 10-question fan-out over a 1K–4K token state would pay $10\times$ prefill latency.
- **Supporting only pure-attention models (`Qwen3`):** Rejected because purpose-tuned decision models (`Tev1`, `Mapika/decider`) are built on hybrid `Qwen3.5`.
