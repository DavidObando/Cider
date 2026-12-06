# ADR-0026: Complete prefix+suffix token accounting and boundary-aware truncation in `StateBudgeter`

- **Status**: Accepted
- **Date**: 2026-12-04
- **Phase**: Core / Budgeting
- **Related**: issue #59; PRs #68, #76; [ADR-0010](0010-state-token-budgeting-and-truncation.md)

## Context

[ADR-0010](0010-state-token-budgeting-and-truncation.md) defined state token budgeting and truncation by summing separate prefix and suffix token counts (`sharedPrefixTokens + maxBranchSuffixTokens` and `emptyPrefixTokens + maxBranchSuffixTokens`).

BPE tokenizers are not strictly additive across string concatenation: characters at the end of `SharedPrefix` and the start of `QuestionSuffix` can merge into fewer tokens or expand into more tokens when tokenized as one prompt. As a result:

- A prompt whose summed prefix and suffix counts fit `ContextWindowTokens` could still exceed `ContextWindowTokens` when tokenized as `SharedPrefix + QuestionSuffix`, causing late failures in `ScoreBatch`.
- Measuring `FixedOverheadTokens` by summing `emptyPrefixTokens + maxBranchSuffixTokens` could disagree with the actual empty-state prompt length, causing an empty state to report a non-zero `StateTokens` count.

## Decision

Refine `StateBudgeter` ([ADR-0010](0010-state-token-budgeting-and-truncation.md)) to account for complete concatenated prompts:

1. **Count complete `prefix + QuestionSuffix` prompts:**
   - Compute `MaxTotalTokens` and `FixedOverheadTokens` via `ComputeMaxTotalTokens(prefix, branches, ...)`, which tokenizes `prefix + branches[i].QuestionSuffix` for every branch and takes the maximum.
   - Compute `StateTokens`, `OriginalStateTokens`, and `StateTokensUsed` as `Math.Max(0, maxTotalTokens - fixedOverheadTokens)` so an empty state consistently reports `0` state tokens even when boundary merges or expansions occur.
2. **Iterative boundary-aware truncation tightening:**
   - Start with `targetMaxPrefixTokens = contextWindow - maxBranchSuffixTokens` and binary-search the truncated state payload as before.
   - After building `candidatePrefix`, verify `ComputeMaxTotalTokens(candidatePrefix, branches, ...) <= contextWindow`. If boundary tokenization across `candidatePrefix + QuestionSuffix` pushes the total above `contextWindow`, tighten `targetMaxPrefixTokens` by `Math.Min(targetMaxPrefixTokens - 1, candidatePrefixTokens - overshoot)` and re-run payload truncation until the full concatenated prompt fits (or falls back to `emptyPrefix`).
   - If `fixedOverheadTokens > contextWindow` or no prefix fits, reject with `StateTooLargeException`.

## Consequences

Positive:

- `CountPromptTokens` and `PlanWithBudget` match the exact token count of every complete `SharedPrefix + QuestionSuffix` prompt evaluated by the backend, preventing BPE boundary overflows.
- Empty-state requests always report `StateTokens == 0`, regardless of boundary compression or expansion.

Negative:

- `CountPromptTokens` and `PlanWithBudget` invoke `CountTokens` on each concatenated `prefix + QuestionSuffix` branch (and extra iterations if boundary expansion triggers tightening), increasing preflight CPU tokenization work proportionally to branch count on large states.

Neutral:

- Public APIs (`PromptTokenCount`, `StateBudgetInfo`, `StateTruncationPolicy`, `StateTooLargeException`) and wire headers from [ADR-0010](0010-state-token-budgeting-and-truncation.md) are unchanged.

## Alternatives considered

- **Adding a fixed safety margin (e.g., 1–2 tokens) to `sharedPrefixTokens + maxBranchSuffixTokens`:** Rejected because a static margin wastes context budget when no expansion occurs and cannot guarantee safety across arbitrary tokenizers and prompt templates.
- **Tokenizing the full concatenated prompt inside every binary-search step:** Rejected to keep binary search fast in the common case while verifying and tightening on the concatenated prompt only at candidate verification.
