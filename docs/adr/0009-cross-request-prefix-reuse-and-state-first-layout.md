# ADR-0009: Cross-request prefix/KV reuse and state-first prompt layout

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: `docs/DESIGN.md` §3.2; issue #19; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md)

## Context

Agent runtimes invoke Cider repeatedly at decision points over the same or gradually growing conversation state—for example, evaluating one decision per candidate tool or re-scoring after each tool result arrives.

Previously:

- `PromptPlanner`'s `PromptStructureV1` embedded every question's instructions into the system prompt briefing JSON before `State`, so two requests over the exact same state with different questions shared no reusable state prefix.
- `LlamaCppBackend` called `llama_memory_clear(memPtr, false)` unconditionally at the start of every `ScoreBatch`, discarding all previously evaluated KV/SSM state even when consecutive requests shared the same or an extended prefix.

## Decision

1. **Additive state-first V1 prompt policy (`PromptPolicy.StateFirstV1`):**
   - Preserve `PromptStructureV1` byte-for-byte without changing a single character of its output.
   - Add `PromptPolicy.StateFirstV1`, whose `SharedPrefix` contains only the static V1 system prompt (`StateFirstV1SystemText`), the rendered/fenced `State`, and the question-independent `V1SharedReminder`. All question instructions, options/rubrics, and JSON readout assistant prefills (`{"answer": "`, `{"answer": `, `{"answer": 0.`) live strictly in `QuestionSuffix`.
   - `Tev1` and `Decider` policies already place state before question instructions and benefit automatically.
   - **State fencing compatibility:** Callers seeking both cryptographic state fencing and cross-request prefix reuse set a fixed/per-client/per-process `FenceNonce` (for example, `client.DefaultOptions.FenceNonce = CanonicalJson.GenerateFenceNonce()`, or `cider-server --fence-nonce process`). Requests with different nonces (`"auto"` or distinct client nonces) naturally diverge at the opening `<state-{nonce}>` tag without leaking state across fences.
2. **Single-sequence cross-request prefix reuse in `LlamaCppBackend` (`n_seq_max = 1`, `seq_id = 0`):**
   - Controlled by `EnableCrossRequestPrefixCache` (default `true`, configurable via constructor parameter or property, plus `ClearPrefixCache()` to flush explicitly).
   - **Pure-attention models (e.g., `Qwen3`, and SWA attention models):** Enable full-size SWA KV storage (`llama_context_params.swa_full = 1`) so sliding-window attention layers never overwrite older prefix cells across rewinds, and track exact resident token IDs in `seq_id = 0` via `PrefixTokenTracker`. On each request, compute the longest common token prefix (`lcp`) between resident KV tokens and the new request's `prefixTokens`:
     - If `lcp == 0`, clear native memory and decode the full prefix.
     - If `lcp > 0`, truncate diverging positions via `llama_memory_seq_rm(memPtr, 0, lcp, -1)` and verify via `llama_memory_seq_pos_min` / `llama_memory_seq_pos_max` that the entire contiguous range `[0 .. lcp - 1]` remains resident (falling back safely to full clear + full decode if `seq_rm` fails or older positions were evicted), then decode only the delta `[lcp .. prefixLen)`.
     - After the last branch completes, rewind suffix positions back to `prefixLen` via `llama_memory_seq_rm(memPtr, 0, prefixLen, -1)` and verify `[0 .. prefixLen - 1]` is still contiguously resident before recording `prefixTokens`.
     - If a degenerate branch has 0 suffix tokens (`needPrefixLogits == true`), cap `lcp <= prefixLen - 1` so the final prefix token is decoded with logits enabled.
     - Works automatically for both identical states (`lcp == prefixLen`, 0 prefix tokens decoded) and growing states (reusing the full prefix up to the appended text/message before the closing fence/delimiter).
   - **Hybrid/recurrent SSM models (e.g., `Qwen3.5`, `Tev1`, `decider`):** Because `llama_memory_seq_rm` cannot rewind recurrent SSM states, retain a bounded LRU `PrefixStateCache` (`PrefixCacheMaxEntries`, default `8`; `PrefixCacheMaxBytes`, default `256 MiB`) of host `[]uint8` sequence state snapshots captured via `llama_state_seq_get_data_ext` and restored via `llama_state_seq_set_data_ext`.
     - Entries are keyed by a SHA-256 digest of the exact little-endian token ID sequence and **always verified against exact token-ID equality** before restoration so a hash collision can never restore a wrong state.
     - Lookup checks O(1) exact prefix match first and falls back to the longest cached strict prefix snapshot, evaluating only remaining delta tokens.
   - **Abort and disposal safety (ADR-0008):** Reset `PrefixTokenTracker` before mutating native memory and on any exception/abort alongside `llama_synchronize` + `llama_memory_clear(memPtr, true)` so partial/aborted KV state is never reused. Snapshots are only inserted into `PrefixStateCache` after a prefix decodes cleanly, and `Dispose()` clears both tracker and snapshot cache.
3. **Accurate `CachedTokens` accounting & server/HTTP propagation:**
   - Branch 0 reports `reusedPrefixLen` (the cross-request reused token count); subsequent branches within the same request report `prefixLen` (or `0` on fallback re-evaluation).
   - `LlamaCppBackend` exposes `LastPrefixTokensReused`, `LastPrefixTokensEvaluated`, `ResidentTokenCount`, `PrefixCacheEntryCount`, and `PrefixCacheBytes`.
   - `cider-server` propagates `Usage.CachedTokens` via `x-systemone-cached-tokens` and adds CLI flags `--policy`, `--no-prefix-cache`, `--prefix-cache-entries`, `--prefix-cache-max-mb`, and `--fence-nonce`. `SystemOneHttpBackend` reads `x-systemone-cached-tokens` when the JSON body omits `usage.cached_tokens`.

## Consequences

Positive:

- A second decision over the same state (even with a different question or primitive type) under `StateFirstV1`, `Tev1`, or `Decider` evaluates **0 prefix tokens** (only the short question suffix) and reproduces exact baseline probabilities, label mass, and logits.
- Growing text and message states automatically reuse the evaluated prefix up to the extension point on pure-attention models without manual caller cache keys.
- Preserves `n_seq_max = 1` single-sequence memory footprint and question independence ([ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md)).
- Preserves `PromptStructureV1` golden parity byte-for-byte.

Negative:

- On pure-attention models with 4-bit quantized weights (`Q4_K_M`), splitting a growing-state prefill into two `llama_decode` batches (`[0 .. lcp)` then `[lcp .. prefixLen)`) can introduce tiny quantized GEMM tiling variance on raw unnormalized logits relative to a single monolithic prefill (matching the variance of chunking a fresh `llama_decode` at the same position), while selected answers and probabilities remain consistent.
- Hybrid/recurrent snapshot caching holds host byte arrays up to `PrefixCacheMaxBytes` until evicted, cleared, or disposed.

Neutral:

- Cross-request reuse on `PromptStructureV1` still occurs whenever consecutive requests share identical system/briefing/state prefixes, though `StateFirstV1` is required to reuse the state prefix across differing questions.

## Alternatives considered

- **Mutating `PromptStructureV1` in place to remove the question briefing array:** Rejected to preserve byte-for-byte parity with existing Simple-Jev v1 golden prompts and callers relying on question-briefed attention.
- **Keying the hybrid snapshot cache purely by string hash without token verification:** Rejected because tokenizer edge cases or hash collisions could silently restore mismatched state; SHA-256 plus exact token-ID comparison guarantees soundness.
- **Retaining multi-sequence KV slots (`n_seq_max > 1`) across requests:** Rejected per [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md) to avoid extra KV memory footprint and cross-sequence batch decode drift.
