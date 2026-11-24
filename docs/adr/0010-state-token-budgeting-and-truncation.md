# ADR-0010: State token budgeting, opt-in truncation, and `StateTooLarge` outcomes

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: `docs/DESIGN.md` §2.4, §4; issue #20; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md)

## Context

Agent runtimes call Cider over conversation transcripts, tool outputs, and candidate lists that frequently exceed the default 8,192-token context window (`nCtx = 8192U`).

Previously:

- There was no caller-facing API to count the exact token footprint of a planned decision prompt before invoking `Decide`.
- There was no state-budgeting or truncation policy; an oversized prompt reached `LlamaCppBackend` and failed inside `llama_decode` with a generic `InvalidOperationException`, which `TryDecide` and `TryDecideOutcome` turned into `nil` / `DecisionStatus.Failed` ("no answer" or generic error).
- `cider-server` mapped context-window overflow to HTTP `500` rather than a structured client-budget error, and `SystemOneHttpBackend` could not distinguish state overflow from generic upstream failures.

## Decision

1. **Typed overflow exception and distinct `DecisionStatus.StateTooLarge` outcome:**
   - Append `DecisionStatus.StateTooLarge` to `DecisionStatus` without changing existing enum ordinals.
   - Add `StateTooLargeException` carrying `ContextWindowTokens`, `RequiredTokens`, `OriginalStateTokens`, and `AvailableStateTokens`.
   - `DecisionClient.TryDecideOutcome` and `DecisionClient.TryDecideAsync` catch `StateTooLargeException` and return `DecisionOutcome.StateTooLarge` (`IsStateTooLarge == true`, never `Failed` or `NoAnswer`), while `TryDecide` continues returning `nil` fail-closed.
   - Context-window-aware backends (`LlamaCppBackend`, `Qwen3ManagedBackend`, `DeterministicLogitBackend`) also verify `prefixTokens + suffixTokens <= ContextWindowTokens` before decoding (and before mutating resident KV memory in `LlamaCppBackend`), throwing `StateTooLargeException` even when `ScoreBatch` is called directly.
2. **Optional `ITokenCountingBackend` capability and caller-facing `CountPromptTokens` API:**
   - Add a companion interface `ITokenCountingBackend` (`ContextWindowTokens` property and `CountTokens(text, addSpecial, parseSpecial)` method) so existing `ILogitBackend` implementations remain source- and binary-compatible.
   - Implement `ITokenCountingBackend` on:
     - `LlamaCppBackend` (reads `llama_n_ctx(ctxPtr)` and counts exact tokens via `llama_tokenize(..., NULL, 0, ...)` without allocating a token buffer, guarded by a `ReaderWriterLockSlim` against concurrent `Dispose()`).
     - `Qwen3ManagedBackend` (reads `*.context_length` GGUF metadata and counts tokens via `GgufTokenizer`).
     - `DeterministicLogitBackend` (configurable `ContextWindowTokens`, default `0` / unbounded, with a deterministic surrogate-pair-aware default counter and optional custom `TokenCounter` delegate for tests).
   - Expose `DecisionClient.CountPromptTokens(request)` (and non-throwing `TryCountPromptTokens(request)`) returning `PromptTokenCount` (`ContextWindowTokens`, `SharedPrefixTokens`, `MaxBranchSuffixTokens`, `MaxTotalTokens`, `FixedOverheadTokens`, `StateTokens`, `AvailableStateTokens`, `BranchCount`, `FitsContextWindow`, `ResolvedFenceNonce`). When `DecisionOptions.FenceNonce` is `"auto"`, callers can pass `count.ResolvedFenceNonce` into `DecisionOptions.FenceNonce` before `Decide` to guarantee exact preflight-to-execution token parity.
3. **Opt-in state truncation policies (`StateTruncationPolicy`) and exact BPE-safe budgeting (`StateBudgeter`):**
   - Add `StateTruncationPolicy` (`Reject` [default], `KeepHeadAndTail`, `KeepHead`, `KeepTail`) and `DecisionOptions` fields: `StateTruncation`, `StateTruncationHeadRatio` (default `0.5`), `StateTruncationMarker` (default `"\n...[truncated]...\n"`), and optional `MaxContextTokens` ceiling.
   - Resolve `FenceNonce` (including `"auto"`) **once** per request so budgeting, truncation, and final planning share the exact same boundary tag.
   - Truncate **only the state payload inside the cryptographic fence**, preserving `<state-{nonce}>` / `</state-{nonce}>`, system prompt, and question suffixes untouched across `PromptStructureV1`, `StateFirstV1`, `Tev1`, and `Decider`, and across `StateKind.Text`, `StateKind.JsonText`, and `StateKind.Messages`. Sanitize the complete joined payload (head + marker + tail) for control tokens and reconstructed fence tags before fencing and before every token count so boundary concatenations can never recreate raw control tokens or break the budget.
   - Reject explicit `MaxContextTokens` or non-`Reject` `StateTruncation` options with `NotSupportedException` when the backend does not implement `ITokenCountingBackend` (both in `DecisionClient` and at `cider-server` startup), while keeping default options working cleanly on remote/non-counting backends.
   - Use galloping + binary search snapped exclusively to valid UTF-16 scalar boundaries (never splitting surrogate pairs / multi-byte UTF-8 sequences) and re-tokenize the **complete `SharedPrefix`** after inserting the marker to prove `SharedPrefixTokens + MaxBranchSuffixTokens <= ContextWindowTokens` even under non-additive BPE boundary merges.
   - Measure `FixedOverheadTokens` with an empty state payload; if fixed prompt and question overhead alone exceeds the context window (`AvailableStateTokens == 0` and `FixedOverheadTokens > ContextWindowTokens`), reject with `StateTooLargeException` even under truncation policies.
   - Report `StateBudgetInfo` on `DecisionResponse.StateBudget` (and `DecisionOutcome.StateBudget`), including `ContextWindowTokens`, `OriginalStateTokens`, `StateTokensUsed`, `StateTokensDropped`, `StateTruncated`, `Policy`, `PromptTokensBeforeTruncation`, and `PromptTokensAfterBudgeting` — populated both when truncation occurs and when the state fits unchanged (`StateTokensDropped == 0`).
4. **Server & HTTP wire integration (`cider-server` & `SystemOneHttpBackend`):**
   - `SystemOneServer` maps `StateTooLargeException` to HTTP `413` with structured JSON `{"error": "...", "code": "state_too_large", "context_window_tokens": ..., "required_tokens": ..., "original_state_tokens": ..., "available_state_tokens": ...}` and emits diagnostic headers `x-systemone-state-tokens-used`, `x-systemone-state-tokens-dropped`, `x-systemone-state-truncated`, `x-systemone-state-truncation-policy`, and (when bounded) `x-systemone-context-window-tokens` on `200` responses without altering the Jev 1.13 JSON response schema.
   - Add CLI flags `--context-size` / `--n-ctx`, `--state-truncation reject|middle|head|tail`, and `--state-truncation-head-ratio`.
   - `SystemOneHttpBackend` translates upstream HTTP `413` (`code: "state_too_large"`) directly into `StateTooLargeException` without retrying and populates `StateBudget` from the diagnostic headers.

## Consequences

Positive:

- Callers can pre-measure exact prompt and state token footprints via `CountPromptTokens` before calling `Decide`.
- Oversized agent states never trigger native `llama_decode` crashes or opaque `Failed` outcomes: they either truncate predictably inside the fence or return `DecisionStatus.StateTooLarge` / HTTP `413`.
- Because `LlamaCppBackend` checks token bounds before mutating native memory, rejected oversized requests preserve the resident KV prefix cache for subsequent valid decisions.
- Re-tokenizing the complete prefix during binary search eliminates off-by-one BPE boundary overflows and guarantees valid UTF-16/UTF-8 text.

Negative:

- When truncation is triggered on an oversized state, `StateBudgeter` runs $O(\log N)$ tokenizer count calls (`llama_tokenize` with `n_tokens_max = 0`), adding a few milliseconds of CPU tokenization before prefill (zero overhead when the state fits within the window, aside from one prefix + suffix count).
- Truncating `StateKind.JsonText` or `StateKind.Messages` slices the rendered canonical JSON text inside the state fence, which may not remain strictly valid JSON inside the fence (though the surrounding prompt structure, control-token escaping, and cryptographic fence tags remain intact).

Neutral:

- Existing callers using default `DecisionOptions` (`StateTruncation = Reject`) and non-tokenizer backends continue working unchanged; `PromptStructureV1` and `StateFirstV1` outputs for fitting states are byte-for-byte unchanged.

## Alternatives considered

- **Character-count or bytes-per-token heuristic estimation:** Rejected because BPE compression varies widely across English prose, JSON, code, and CJK/emoji text; heuristics either silently overflow `llama_decode` or waste large portions of the context window.
- **Truncating token IDs and detokenizing back to text:** Rejected because detokenizing arbitrary token slices can produce broken multi-byte UTF-8 (`U+FFFD`), corrupt JSON escape sequences in `StateKind.Text`, or re-tokenize to a different token count when concatenated with the fence and marker.
- **Mutating the Jev `/v1/systemone` JSON response body to add custom budget fields:** Rejected to preserve strict Jev 1.13 wire compatibility; budget diagnostics follow the established `x-systemone-*` header pattern ([ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md)).
