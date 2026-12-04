package Cider

import System
import System.Threading

// Exact tokenizer-backed prompt token counting and BPE-safe state truncation within a context window.
internal shared class StateBudgeter {
    // Validates budget-specific options on DecisionOptions.
    public func ValidateBudgetOptions(options DecisionOptions) {
        if let maxCtx = options.MaxContextTokens && maxCtx <= 0 {
            throw DecisionValidationException(
                422,
                "options.max_context_tokens",
                "MaxContextTokens must be greater than 0"
            )
        }
    }

    // Rejects explicit budgeting or truncation options when the backend cannot count tokens.
    public func ValidateForNonTokenCountingBackend(options DecisionOptions, backendName string) {
        ValidateBudgetOptions(options)
        if options.MaxContextTokens != nil || options.StateTruncation != StateTruncationPolicy.Reject {
            throw NotSupportedException(
                "Backend '$backendName' does not support explicit MaxContextTokens or StateTruncation options because it does not implement ITokenCountingBackend"
            )
        }
    }

    // Resolves the effective context window from backend capacity and optional per-request MaxContextTokens override.
    public func ResolveEffectiveContextWindow(options DecisionOptions, backendWindow int32) int32 {
        ValidateBudgetOptions(options)
        let normBackend = if backendWindow > 0 {
            backendWindow
        } else {
            0
        }
        if let maxCtx = options.MaxContextTokens {
            if normBackend > 0 {
                return Math.Min(normBackend, maxCtx)
            }
            return maxCtx
        }
        return normBackend
    }

    // Counts exact prompt tokens for a planned DecisionRequest without mutating or truncating its state
    // and without materializing per-branch FullPrompt copies.
    public func CountPromptTokens(request DecisionRequest, tokenizer ITokenCountingBackend) PromptTokenCount {
        PromptPlanner.ValidateRequest(request)
        let contextWindow = ResolveEffectiveContextWindow(request.Options, tokenizer.ContextWindowTokens)
        let layout = PromptPlanner.ResolveLayout(request.Options)
        let addSpecialPrefix = PromptPlanner.ShouldAddSpecialPrefixTokens(request.Options.Policy, layout)
        let nonce = PromptPlanner.ResolveFenceNonce(request.Options)
        let (isRawText, payload) = ExtractStatePayload(request.State, layout.ControlTokens)

        let initialFenced = FormatFencedState(payload, isRawText, nonce, layout.ControlTokens)
        let sharedPrefix = PromptPlanner.BuildSharedPrefix(request, initialFenced, request.Options.Policy, layout)
        let branches = PromptPlanner.PlanQuestionBranches(request, CancellationToken.None)
        let sharedPrefixTokens = tokenizer.CountTokens(sharedPrefix, addSpecialPrefix, true)
        let maxBranchSuffixTokens = ComputeMaxBranchSuffixTokens(branches, tokenizer, CancellationToken.None)
        // Count each complete sharedPrefix + QuestionSuffix: BPE merges across the
        // prefix/suffix boundary can make the summed counts diverge from the real prompt length.
        let maxTotalTokens = ComputeMaxTotalTokens(sharedPrefix, branches, tokenizer, addSpecialPrefix, CancellationToken.None)

        let emptyFenced = FormatFencedState("", isRawText, nonce, layout.ControlTokens)
        let emptyPrefix = PromptPlanner.BuildSharedPrefix(request, emptyFenced, request.Options.Policy, layout)

        // Compute fixed overhead from complete emptyPrefix + QuestionSuffix prompts so boundary
        // merges/expansions are accounted consistently and an empty state reports 0 StateTokens.
        let fixedOverheadTokens = ComputeMaxTotalTokens(emptyPrefix, branches, tokenizer, addSpecialPrefix, CancellationToken.None)
        let stateTokens = Math.Max(0, maxTotalTokens - fixedOverheadTokens)
        let availableStateTokens = if contextWindow > 0 {
            Math.Max(0, contextWindow - fixedOverheadTokens)
        } else {
            0
        }
        let fits = contextWindow <= 0 || maxTotalTokens <= contextWindow

        return PromptTokenCount(
            contextWindow,
            sharedPrefixTokens,
            maxBranchSuffixTokens,
            maxTotalTokens,
            fixedOverheadTokens,
            stateTokens,
            availableStateTokens,
            branches.Length,
            fits,
            nonce
        )
    }

    // Plans a DecisionRequest while enforcing the effective context window and configured StateTruncationPolicy.
    // Materializes per-branch FullPrompt strings only after the shared prefix fits within the context window.
    public func PlanWithBudget(
        request DecisionRequest,
        tokenizer ITokenCountingBackend,
        cancellationToken CancellationToken = default(CancellationToken)
    )(batch PlannedPromptBatch, budget StateBudgetInfo) {
        cancellationToken.ThrowIfCancellationRequested()
        PromptPlanner.ValidateRequest(request)
        let contextWindow = ResolveEffectiveContextWindow(request.Options, tokenizer.ContextWindowTokens)
        let layout = PromptPlanner.ResolveLayout(request.Options)
        let addSpecialPrefix = PromptPlanner.ShouldAddSpecialPrefixTokens(request.Options.Policy, layout)
        let nonce = PromptPlanner.ResolveFenceNonce(request.Options)
        let (isRawText, payload) = ExtractStatePayload(request.State, layout.ControlTokens)

        let branches = PromptPlanner.PlanQuestionBranches(request, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()

        let initialFenced = FormatFencedState(payload, isRawText, nonce, layout.ControlTokens)
        let initialPrefix = PromptPlanner.BuildSharedPrefix(request, initialFenced, request.Options.Policy, layout)
        cancellationToken.ThrowIfCancellationRequested()

        // Count each complete initialPrefix + QuestionSuffix: BPE merges across the
        // prefix/suffix boundary can make the summed counts diverge from the real prompt length.
        let initialMaxTotal = ComputeMaxTotalTokens(initialPrefix, branches, tokenizer, addSpecialPrefix, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()
        let maxBranchSuffixTokens = ComputeMaxBranchSuffixTokens(branches, tokenizer, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()

        let emptyFenced = FormatFencedState("", isRawText, nonce, layout.ControlTokens)
        let emptyPrefix = PromptPlanner.BuildSharedPrefix(request, emptyFenced, request.Options.Policy, layout)
        let fixedOverheadTokens = ComputeMaxTotalTokens(emptyPrefix, branches, tokenizer, addSpecialPrefix, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()
        let originalStateTokens = Math.Max(0, initialMaxTotal - fixedOverheadTokens)
        let availableStateTokens = if contextWindow > 0 {
            Math.Max(0, contextWindow - fixedOverheadTokens)
        } else {
            0
        }

        if contextWindow <= 0 || initialMaxTotal <= contextWindow {
            let finalBatch = PromptPlanner.FinalizeBatch(request, nonce, initialPrefix, branches, cancellationToken)
            let info = StateBudgetInfo(
                contextWindow,
                originalStateTokens,
                originalStateTokens,
                0,
                false,
                request.Options.StateTruncation,
                initialMaxTotal,
                initialMaxTotal
            )
            return finalBatch, info
        }

        let policy = request.Options.StateTruncation
        if policy == StateTruncationPolicy.Reject {
            throw StateTooLargeException(contextWindow, initialMaxTotal, originalStateTokens, availableStateTokens)
        }

        if fixedOverheadTokens > contextWindow {
            throw StateTooLargeException(
                contextWindow,
                fixedOverheadTokens,
                originalStateTokens,
                0,
                "Fixed prompt and question overhead requires $fixedOverheadTokens tokens, exceeding context window of $contextWindow tokens (0 tokens available for state)"
            )
        }

        let emptyPrefixTokens = tokenizer.CountTokens(emptyPrefix, addSpecialPrefix, true)
        cancellationToken.ThrowIfCancellationRequested()
        let marker = request.Options.StateTruncationMarker ?? ""

        var targetMaxPrefixTokens = contextWindow - maxBranchSuffixTokens
        var finalPrefix = emptyPrefix
        var finalMaxTotal = fixedOverheadTokens

        // Iteratively tighten targetMaxPrefixTokens if boundary tokenization across
        // finalPrefix + QuestionSuffix pushes the concatenated prompt above contextWindow.
        while targetMaxPrefixTokens >= emptyPrefixTokens {
            cancellationToken.ThrowIfCancellationRequested()

            var effectiveMarker = ""
            var markerOnlyTokens = emptyPrefixTokens
            if marker.Length > 0 {
                let markerFenced = FormatFencedState(marker, isRawText, nonce, layout.ControlTokens)
                let markerPrefix = PromptPlanner.BuildSharedPrefix(request, markerFenced, request.Options.Policy, layout)
                let mTok = tokenizer.CountTokens(markerPrefix, addSpecialPrefix, true)
                if mTok <= targetMaxPrefixTokens {
                    effectiveMarker = marker
                    markerOnlyTokens = mTok
                }
            }

            let (truncatedPayload, _) = TruncatePayloadToFit(
                request,
                tokenizer,
                payload,
                isRawText,
                nonce,
                effectiveMarker,
                markerOnlyTokens,
                emptyPrefixTokens,
                targetMaxPrefixTokens,
                policy,
                cancellationToken
            )

            let candidateFenced = FormatFencedState(truncatedPayload, isRawText, nonce, layout.ControlTokens)
            let candidatePrefix = PromptPlanner.BuildSharedPrefix(request, candidateFenced, request.Options.Policy, layout)
            let candidatePrefixTokens = tokenizer.CountTokens(candidatePrefix, addSpecialPrefix, true)
            cancellationToken.ThrowIfCancellationRequested()

            if candidatePrefixTokens <= targetMaxPrefixTokens {
                let candidateMaxTotal = ComputeMaxTotalTokens(
                    candidatePrefix,
                    branches,
                    tokenizer,
                    addSpecialPrefix,
                    cancellationToken
                )
                if candidateMaxTotal <= contextWindow {
                    finalPrefix = candidatePrefix
                    finalMaxTotal = candidateMaxTotal
                    break
                }
                let overshoot = candidateMaxTotal - contextWindow
                targetMaxPrefixTokens = Math.Min(targetMaxPrefixTokens - 1, candidatePrefixTokens - overshoot)
            } else {
                targetMaxPrefixTokens = targetMaxPrefixTokens - 1
            }
        }

        if finalMaxTotal > contextWindow {
            throw StateTooLargeException(contextWindow, finalMaxTotal, originalStateTokens, availableStateTokens)
        }

        let finalBatch = PromptPlanner.FinalizeBatch(request, nonce, finalPrefix, branches, cancellationToken)
        let stateTokensUsed = Math.Max(0, finalMaxTotal - fixedOverheadTokens)
        let stateTokensDropped = Math.Max(0, originalStateTokens - stateTokensUsed)
        let budgetInfo = StateBudgetInfo(
            contextWindow,
            originalStateTokens,
            stateTokensUsed,
            stateTokensDropped,
            true,
            policy,
            initialMaxTotal,
            finalMaxTotal
        )
        return finalBatch, budgetInfo
    }

    private func ExtractStatePayload(state StateValue, controlTokens[]?string)(isRawText bool, payload string) {
        if state.Kind == StateKind.JsonText {
            return false, CanonicalJson.CanonicalizeJsonText(state.TextValue, controlTokens)
        }
        if state.Kind == StateKind.Messages {
            return false, PromptPlanner.RenderMessagesJson(state.Messages, controlTokens)
        }
        return true, state.TextValue
    }

    private func FormatFencedState(payload string, isRawText bool, nonce string, controlTokens[]?string) string {
        let rendered = if isRawText {
            SanitizeFenceTags(CanonicalJson.EscapeString(payload, controlTokens), nonce)
        } else {
            SanitizePayloadForFencing(payload, nonce, controlTokens)
        }
        return CanonicalJson.FenceState(rendered, nonce)
    }

    // Sanitizes the complete joined non-raw state payload (head + marker + tail) before fencing and
    // token counting so fragments joined across truncation boundaries can never reconstruct control
    // tokens (<|...|>, <think>, </think>, layout-specific markers) or cryptographic state fence tags.
    private func SanitizePayloadForFencing(payload string, nonce string, controlTokens[]?string) string {
        let safe = CanonicalJson.SanitizeControlTokens(payload, controlTokens)
        return SanitizeFenceTags(safe, nonce)
    }

    private func SanitizeFenceTags(text string, nonce string) string {
        if nonce.Length == 0 || text.Length == 0 {
            return text
        }
        var safe = text
        let closeTag = "</state-$nonce>"
        if safe.Contains(closeTag, StringComparison.Ordinal) {
            safe = safe.Replace(closeTag, "\\u003c/state-$nonce>")
        }
        let openTag = "<state-$nonce>"
        if safe.Contains(openTag, StringComparison.Ordinal) {
            safe = safe.Replace(openTag, "\\u003cstate-$nonce>")
        }
        return safe
    }

    private func ComputeMaxBranchSuffixTokens(
        branches[]PlannedQuestionBranch,
        tokenizer ITokenCountingBackend,
        cancellationToken CancellationToken
    ) int32 {
        var maxSuffix = 0
        for i in 0 ... branches.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let tok = tokenizer.CountTokens(branches[i].QuestionSuffix, false, true)
            if tok > maxSuffix {
                maxSuffix = tok
            }
        }
        return maxSuffix
    }

    // Returns the maximum token count over each complete prefix + QuestionSuffix prompt. BPE
    // tokenization of the concatenated prompt can differ at the prefix/suffix boundary, so
    // summed prefix/suffix counts are not a safe proxy for the real prompt length.
    private func ComputeMaxTotalTokens(
        prefix string,
        branches[]PlannedQuestionBranch,
        tokenizer ITokenCountingBackend,
        addSpecialPrefix bool,
        cancellationToken CancellationToken
    ) int32 {
        var maxTotal = 0
        for i in 0 ... branches.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let tok = tokenizer.CountTokens(prefix + branches[i].QuestionSuffix, addSpecialPrefix, true)
            if tok > maxTotal {
                maxTotal = tok
            }
        }
        return maxTotal
    }

    private func MeasurePrefixTokens(
        request DecisionRequest,
        tokenizer ITokenCountingBackend,
        candidatePayload string,
        isRawText bool,
        nonce string
    ) int32 {
        let layout = PromptPlanner.ResolveLayout(request.Options)
        let addSpecialPrefix = PromptPlanner.ShouldAddSpecialPrefixTokens(request.Options.Policy, layout)
        let fenced = FormatFencedState(candidatePayload, isRawText, nonce, layout.ControlTokens)
        let prefix = PromptPlanner.BuildSharedPrefix(request, fenced, request.Options.Policy, layout)
        return tokenizer.CountTokens(prefix, addSpecialPrefix, true)
    }

    private func TruncatePayloadToFit(
        request DecisionRequest,
        tokenizer ITokenCountingBackend,
        payload string,
        isRawText bool,
        nonce string,
        marker string,
        markerOnlyTokens int32,
        emptyPrefixTokens int32,
        maxPrefixTokens int32,
        policy StateTruncationPolicy,
        cancellationToken CancellationToken
    )(truncatedPayload string, prefixTokens int32) {
        if payload.Length == 0 {
            return "", emptyPrefixTokens
        }

        let contentBudget = Math.Max(0, maxPrefixTokens - markerOnlyTokens)

        if policy == StateTruncationPolicy.KeepHead {
            let (headEnd, tok) = FindMaxHeadEnd(
                request,
                tokenizer,
                payload,
                isRawText,
                nonce,
                marker,
                maxPrefixTokens,
                contentBudget,
                markerOnlyTokens,
                cancellationToken
            )
            return payload[.. headEnd] + marker, tok
        }

        if policy == StateTruncationPolicy.KeepTail {
            let (tailStart, tok) = FindMinTailStart(
                request,
                tokenizer,
                payload,
                isRawText,
                nonce,
                "",
                marker,
                0,
                maxPrefixTokens,
                contentBudget,
                markerOnlyTokens,
                cancellationToken
            )
            return marker + payload[tailStart ..], tok
        }

        // KeepHeadAndTail
        let rawRatio = request.Options.StateTruncationHeadRatio
        let headRatio = if Double.IsNaN(rawRatio) {
            0.5
        } else {
            Math.Clamp(rawRatio, 0.0, 1.0)
        }

        if headRatio <= 0.0 {
            let (tailStart, tok) = FindMinTailStart(
                request,
                tokenizer,
                payload,
                isRawText,
                nonce,
                "",
                marker,
                0,
                maxPrefixTokens,
                contentBudget,
                markerOnlyTokens,
                cancellationToken
            )
            return marker + payload[tailStart ..], tok
        }

        if headRatio >= 1.0 {
            let (headEnd, tok) = FindMaxHeadEnd(
                request,
                tokenizer,
                payload,
                isRawText,
                nonce,
                marker,
                maxPrefixTokens,
                contentBudget,
                markerOnlyTokens,
                cancellationToken
            )
            return payload[.. headEnd] + marker, tok
        }

        let headTokenBudget = int32(Math.Floor(float64(contentBudget) * headRatio))
        let headPrefixLimit = Math.Min(maxPrefixTokens, markerOnlyTokens + headTokenBudget)

        let (headEnd, headTokens) = FindMaxHeadEnd(
            request,
            tokenizer,
            payload,
            isRawText,
            nonce,
            marker,
            headPrefixLimit,
            headTokenBudget,
            markerOnlyTokens,
            cancellationToken
        )

        let headPart = payload[.. headEnd]
        let remainingBudget = Math.Max(0, maxPrefixTokens - headTokens)
        let (tailStart, totalTokens) = FindMinTailStart(
            request,
            tokenizer,
            payload,
            isRawText,
            nonce,
            headPart,
            marker,
            headEnd,
            maxPrefixTokens,
            remainingBudget,
            headTokens,
            cancellationToken
        )

        return headPart + marker + payload[tailStart ..], totalTokens
    }

    // Finds the largest UTF-16 valid boundary headEnd in [0, payload.Length] such that
    // payload[.. headEnd] + marker produces a SharedPrefix of at most tokenLimit tokens.
    private func FindMaxHeadEnd(
        request DecisionRequest,
        tokenizer ITokenCountingBackend,
        payload string,
        isRawText bool,
        nonce string,
        marker string,
        tokenLimit int32,
        tokenBudgetHint int32,
        baseTokens int32,
        cancellationToken CancellationToken
    )(headEnd int32, prefixTokens int32) {
        if payload.Length == 0 || tokenLimit < baseTokens {
            return 0, baseTokens
        }

        var bestEnd = 0
        var bestTokens = baseTokens
        var lo = NextValidBoundary(payload, 0)
        var hi = payload.Length

        // Galloping probe to avoid tokenizing multi-megabyte prefixes when the budget is small.
        let hintChars = Math.Min(int64(payload.Length), Math.Max(64L, int64(Math.Max(1, tokenBudgetHint)) * 8L))
        var probe = SnapBoundaryRight(payload, int32(hintChars))
        while probe < payload.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let tok = MeasurePrefixTokens(request, tokenizer, payload[.. probe] + marker, isRawText, nonce)
            if tok <= tokenLimit {
                bestEnd = probe
                bestTokens = tok
                lo = NextValidBoundary(payload, probe)
                let doubled = if probe > Int32.MaxValue / 2 {
                    payload.Length
                } else {
                    Math.Min(payload.Length, probe * 2)
                }
                if doubled <= probe {
                    break
                }
                probe = SnapBoundaryRight(payload, doubled)
            } else {
                hi = PrevValidBoundary(payload, probe)
                break
            }
        }

        while lo <= hi {
            cancellationToken.ThrowIfCancellationRequested()
            var mid = SnapBoundaryLeft(payload, lo + (hi - lo) / 2)
            if mid < lo {
                mid = lo
            }
            let tok = MeasurePrefixTokens(request, tokenizer, payload[.. mid] + marker, isRawText, nonce)
            if tok <= tokenLimit {
                bestEnd = mid
                bestTokens = tok
                lo = NextValidBoundary(payload, mid)
            } else {
                hi = PrevValidBoundary(payload, mid)
            }
        }

        return bestEnd, bestTokens
    }

    // Finds the smallest UTF-16 valid boundary tailStart in [minStart, payload.Length] such that
    // headPart + marker + payload[tailStart ..] produces a SharedPrefix of at most tokenLimit tokens.
    private func FindMinTailStart(
        request DecisionRequest,
        tokenizer ITokenCountingBackend,
        payload string,
        isRawText bool,
        nonce string,
        headPart string,
        marker string,
        minStart int32,
        tokenLimit int32,
        tokenBudgetHint int32,
        baseTokens int32,
        cancellationToken CancellationToken
    )(tailStart int32, prefixTokens int32) {
        let len = payload.Length
        let clampedMin = SnapBoundaryRight(payload, Math.Clamp(minStart, 0, len))
        if clampedMin >= len || tokenLimit < baseTokens {
            return len, baseTokens
        }

        var bestStart = len
        var bestTokens = baseTokens
        var lo = clampedMin
        var hi = PrevValidBoundary(payload, len)

        // Galloping probe from the tail end to avoid tokenizing multi-megabyte suffixes.
        let maxTailLen = len - clampedMin
        let hintTailChars = Math.Min(int64(maxTailLen), Math.Max(64L, int64(Math.Max(1, tokenBudgetHint)) * 8L))
        var tailLen = int32(hintTailChars)
        while tailLen < maxTailLen {
            cancellationToken.ThrowIfCancellationRequested()
            let candidateStart = SnapBoundaryLeft(payload, len - tailLen)
            let clampedStart = if candidateStart < clampedMin {
                clampedMin
            } else {
                candidateStart
            }
            let tok = MeasurePrefixTokens(
                request,
                tokenizer,
                headPart + marker + payload[clampedStart ..],
                isRawText,
                nonce
            )
            if tok <= tokenLimit {
                bestStart = clampedStart
                bestTokens = tok
                hi = PrevValidBoundary(payload, clampedStart)
                if clampedStart <= clampedMin {
                    break
                }
                let doubled = if tailLen > Int32.MaxValue / 2 {
                    maxTailLen
                } else {
                    Math.Min(maxTailLen, tailLen * 2)
                }
                if doubled <= tailLen {
                    break
                }
                tailLen = doubled
            } else {
                lo = NextValidBoundary(payload, clampedStart)
                break
            }
        }

        while lo <= hi {
            cancellationToken.ThrowIfCancellationRequested()
            var mid = SnapBoundaryRight(payload, lo + (hi - lo) / 2)
            if mid > hi {
                mid = hi
            }
            let tok = MeasurePrefixTokens(request, tokenizer, headPart + marker + payload[mid ..], isRawText, nonce)
            if tok <= tokenLimit {
                bestStart = mid
                bestTokens = tok
                hi = PrevValidBoundary(payload, mid)
            } else {
                lo = NextValidBoundary(payload, mid)
            }
        }

        return bestStart, bestTokens
    }

    // Moves index left by 1 if it lands between a UTF-16 high/low surrogate pair.
    internal func SnapBoundaryLeft(text string, idx int32) int32 {
        let clamped = Math.Clamp(idx, 0, text.Length)
        if clamped > 0 && clamped < text.Length && char.IsHighSurrogate(text[clamped - 1]) && char.IsLowSurrogate(
            text[clamped]
        ) {
            return clamped - 1
        }
        return clamped
    }

    // Moves index right by 1 if it lands between a UTF-16 high/low surrogate pair.
    internal func SnapBoundaryRight(text string, idx int32) int32 {
        let clamped = Math.Clamp(idx, 0, text.Length)
        if clamped > 0 && clamped < text.Length && char.IsHighSurrogate(text[clamped - 1]) && char.IsLowSurrogate(
            text[clamped]
        ) {
            return clamped + 1
        }
        return clamped
    }

    // Returns the next valid UTF-16 scalar boundary strictly greater than pos (or text.Length + 1 past end).
    internal func NextValidBoundary(text string, pos int32) int32 {
        if pos >= text.Length {
            return text.Length + 1
        }
        if pos + 1 < text.Length && char.IsHighSurrogate(text[pos]) && char.IsLowSurrogate(text[pos + 1]) {
            return pos + 2
        }
        return pos + 1
    }

    // Returns the previous valid UTF-16 scalar boundary strictly less than pos (or -1 before start).
    internal func PrevValidBoundary(text string, pos int32) int32 {
        if pos <= 0 {
            return -1
        }
        if pos >= 2 && char.IsHighSurrogate(text[pos - 2]) && char.IsLowSurrogate(text[pos - 1]) {
            return pos - 2
        }
        return pos - 1
    }
}
