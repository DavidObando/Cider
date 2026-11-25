package Cider

import System
import System.Collections.Generic
import System.Diagnostics
import System.Threading
import System.Threading.Tasks

// High-level orchestrator that validates requests, plans shared-prefix prompt branches,
// invokes an ILogitBackend, applies temperature calibration & permutation averaging,
// and returns strongly typed System One answers.
public class DecisionClient {
    private let backend ILogitBackend
    public var DefaultModel string = "jev-latest"
    public var DefaultOptions DecisionOptions = DecisionOptions()
    public let ExplicitConfiguration bool
    public var Logger ICiderLogger? = nil

    public init(
        logitBackend ILogitBackend,
        defaultModel string? = nil,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        backend = logitBackend
        ExplicitConfiguration = explicitConfiguration
        Logger = logger
        if explicitConfiguration {
            guard let model = defaultModel && !string.IsNullOrWhiteSpace(model) else {
                throw ArgumentException(
                    "Explicit configuration requires an explicit defaultModel; default 'jev-latest' is disabled.",
                    "defaultModel"
                )
            }
            DefaultModel = model.Trim()
        } else {
            DefaultModel = defaultModel ?? "jev-latest"
        }
    }

    public prop Backend ILogitBackend -> backend

    // Counts exact prompt tokens for a planned DecisionRequest against the effective context window.
    // Throws NotSupportedException if the configured backend does not implement ITokenCountingBackend.
    public func CountPromptTokens(request DecisionRequest) PromptTokenCount {
        if backend is ITokenCountingBackend tokenizer {
            return StateBudgeter.CountPromptTokens(ResolveEffectiveRequest(request), tokenizer)
        }
        throw NotSupportedException("Backend '${backend.Name()}' does not support prompt token counting")
    }

    // Attempts to count exact prompt tokens for a planned DecisionRequest; returns nil if the backend
    // does not implement ITokenCountingBackend.
    public func TryCountPromptTokens(request DecisionRequest) PromptTokenCount? {
        if backend is ITokenCountingBackend tokenizer {
            return StateBudgeter.CountPromptTokens(ResolveEffectiveRequest(request), tokenizer)
        }
        return nil
    }

    // Pre-validates that all candidate answer labels encode to single distinct tokens at the active
    // readout boundary without running model inference. Throws InvalidLabelTokenException on mismatch,
    // or NotSupportedException when the backend does not implement ILabelTokenValidatingBackend.
    public func ValidateLabels(request DecisionRequest) {
        if backend is ILabelTokenValidatingBackend validator {
            let effective = ResolveEffectiveRequest(request)
            let batch = PromptPlanner.Plan(effective)
            validator.ValidateLabelTokens(batch)
            return
        }
        throw NotSupportedException("Backend '${backend.Name()}' does not support single-token label validation")
    }

    // Evaluates a DecisionRequest and returns calibrated probabilities and confidences.
    public func Decide(request DecisionRequest) DecisionResponse {
        return DecideCore(request, nil, CancellationToken.None)
    }

    // Evaluates a DecisionRequest synchronously with cooperative cancellation and optional request deadline.
    public func Decide(request DecisionRequest, cancellationToken CancellationToken) DecisionResponse {
        return DecideCore(request, nil, cancellationToken)
    }

    // Evaluates a DecisionRequest synchronously with an explicit timeout budget and optional cancellation token.
    public func Decide(
        request DecisionRequest,
        timeout TimeSpan,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionResponse {
        return DecideCore(request, timeout, cancellationToken)
    }

    // Evaluates a DecisionRequest asynchronously with cooperative cancellation and optional request deadline.
    public async func DecideAsync(
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionResponse {
        return await DecideCoreAsync(request, nil, cancellationToken).ConfigureAwait(false)
    }

    // Evaluates a DecisionRequest asynchronously with an explicit timeout budget and optional cancellation token.
    public async func DecideAsync(
        request DecisionRequest,
        timeout TimeSpan,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionResponse {
        return await DecideCoreAsync(request, timeout, cancellationToken).ConfigureAwait(false)
    }

    // Fail-closed evaluation: returns nil on any validation, label-mass, cancellation, deadline, or backend error.
    public func TryDecide(request DecisionRequest) DecisionResponse? {
        return TryDecideOutcome(request, CancellationToken.None).Response
    }

    // Non-throwing synchronous evaluation distinguishing Cancelled, DeadlineExceeded, NoAnswer, and Failed.
    public func TryDecideOutcome(
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionOutcome {
        return TryDecideOutcomeCore(request, nil, cancellationToken)
    }

    // Non-throwing synchronous evaluation with an explicit timeout budget.
    public func TryDecideOutcome(
        request DecisionRequest,
        timeout TimeSpan,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionOutcome {
        return TryDecideOutcomeCore(request, timeout, cancellationToken)
    }

    // Non-throwing asynchronous evaluation distinguishing Cancelled, DeadlineExceeded, NoAnswer, and Failed.
    public async func TryDecideAsync(
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionOutcome {
        return await TryDecideAsyncCore(request, nil, cancellationToken).ConfigureAwait(false)
    }

    // Non-throwing asynchronous evaluation with an explicit timeout budget.
    public async func TryDecideAsync(
        request DecisionRequest,
        timeout TimeSpan,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionOutcome {
        return await TryDecideAsyncCore(request, timeout, cancellationToken).ConfigureAwait(false)
    }

    private func TryDecideOutcomeCore(
        request DecisionRequest,
        explicitTimeout TimeSpan?,
        cancellationToken CancellationToken
    ) DecisionOutcome {
        let sw = Stopwatch.StartNew()
        try {
            let resp = DecideCore(request, explicitTimeout, cancellationToken)
            return DecisionOutcome.Succeeded(resp, sw.Elapsed)
        } catch (ex DecisionDeadlineExceededException) {
            return DecisionOutcome.DeadlineExceeded(ex, sw.Elapsed)
        } catch (ex TimeoutException) {
            return DecisionOutcome.DeadlineExceeded(ex, sw.Elapsed)
        } catch (ex OperationCanceledException) {
            return DecisionOutcome.Cancelled(ex, sw.Elapsed)
        } catch (ex LowLabelMassException) {
            return DecisionOutcome.NoAnswer(ex, sw.Elapsed)
        } catch (ex StateTooLargeException) {
            return DecisionOutcome.StateTooLarge(ex, sw.Elapsed)
        } catch (ex Exception) {
            return DecisionOutcome.Failed(ex, sw.Elapsed)
        }
    }

    private async func TryDecideAsyncCore(
        request DecisionRequest,
        explicitTimeout TimeSpan?,
        cancellationToken CancellationToken
    ) DecisionOutcome {
        let sw = Stopwatch.StartNew()
        try {
            let resp = await DecideCoreAsync(request, explicitTimeout, cancellationToken).ConfigureAwait(false)
            return DecisionOutcome.Succeeded(resp, sw.Elapsed)
        } catch (ex DecisionDeadlineExceededException) {
            return DecisionOutcome.DeadlineExceeded(ex, sw.Elapsed)
        } catch (ex TimeoutException) {
            return DecisionOutcome.DeadlineExceeded(ex, sw.Elapsed)
        } catch (ex OperationCanceledException) {
            return DecisionOutcome.Cancelled(ex, sw.Elapsed)
        } catch (ex LowLabelMassException) {
            return DecisionOutcome.NoAnswer(ex, sw.Elapsed)
        } catch (ex StateTooLargeException) {
            return DecisionOutcome.StateTooLarge(ex, sw.Elapsed)
        } catch (ex Exception) {
            return DecisionOutcome.Failed(ex, sw.Elapsed)
        }
    }

    private func ValidateExplicitClientRequest(request DecisionRequest) {
        if !ExplicitConfiguration {
            return
        }
        if !request.HasExplicitModel || string.IsNullOrWhiteSpace(request.Model) {
            CiderLogger.SafeLog(
                Logger,
                CiderLogLevel.Error,
                "Cider.DecisionClient",
                "Rejected decision request: explicit configuration requires an explicit model"
            )
            throw DecisionValidationException(
                400,
                "model",
                "Explicit configuration requires an explicit model on DecisionRequest; default 'jev-latest' is disabled."
            )
        }
    }

    private func DecideCore(
        request DecisionRequest,
        explicitTimeout TimeSpan?,
        cancellationToken CancellationToken
    ) DecisionResponse {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateExplicitClientRequest(request)

        let (hasDeadline, remaining, budget, deadline) = ResolveDeadlineBudget(request.Options, explicitTimeout)
        if hasDeadline && remaining <= TimeSpan.Zero {
            throw DecisionDeadlineExceededException(FormatDeadlineMessage(budget, deadline, true), budget, deadline)
        }

        let effectiveDeadline DateTimeOffset? = if hasDeadline {
            DeadlineTimer.SafeAdd(DateTimeOffset.UtcNow, remaining)
        } else {
            nil
        }
        var deadlineTimer DeadlineTimer? = nil
        var linkedCts CancellationTokenSource? = nil
        var effectiveToken = cancellationToken

        try {
            if let eff = effectiveDeadline {
                let dt = DeadlineTimer(eff)
                deadlineTimer = dt
                if cancellationToken.CanBeCanceled {
                    let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, dt.Token)
                    linkedCts = lCts
                    effectiveToken = lCts.Token
                } else {
                    effectiveToken = dt.Token
                }
            }

            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            if backend is SystemOneHttpBackend httpBackend {
                StateBudgeter.ValidateBudgetOptions(request.Options)
                var passthroughResp DecisionResponse
                try {
                    passthroughResp = httpBackend.DecidePassthroughCore(request, effectiveDeadline, effectiveToken)
                } catch (ex OperationCanceledException) {
                    if cancellationToken.IsCancellationRequested {
                        throw OperationCanceledException(ex.Message, ex, cancellationToken)
                    }
                    if let dt = deadlineTimer && dt.IsExpired {
                        throw DecisionDeadlineExceededException(
                            FormatDeadlineMessage(budget, deadline, false),
                            budget,
                            deadline,
                            ex
                        )
                    }
                    if ex.InnerException is TimeoutException {
                        throw DecisionDeadlineExceededException(ex.Message, budget, deadline, ex)
                    }
                    rethrow
                }
                EnforceMinLabelMass(passthroughResp, request.Options.MinLabelMass)
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                return passthroughResp
            }

            var batch PlannedPromptBatch
            var localBudget StateBudgetInfo? = nil
            var scoreResult BatchScoreResult
            try {
                let (plannedBatch, budgetInfo) = PlanForExecution(request, effectiveToken)
                batch = plannedBatch
                localBudget = budgetInfo
                batch.EffectiveDeadline = effectiveDeadline
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                scoreResult = backend.ScoreBatch(batch, request, effectiveToken)
            } catch (ex OperationCanceledException) {
                if cancellationToken.IsCancellationRequested {
                    throw OperationCanceledException(ex.Message, ex, cancellationToken)
                }
                if let dt = deadlineTimer && dt.IsExpired {
                    throw DecisionDeadlineExceededException(
                        FormatDeadlineMessage(budget, deadline, false),
                        budget,
                        deadline,
                        ex
                    )
                }
                if ex.InnerException is TimeoutException {
                    throw DecisionDeadlineExceededException(ex.Message, budget, deadline, ex)
                }
                rethrow
            }

            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            let resp = BuildResponse(batch, request, scoreResult, localBudget)
            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            return resp
        } finally {
            linkedCts?.Dispose()
            deadlineTimer?.Dispose()
        }
    }

    private async func DecideCoreAsync(
        request DecisionRequest,
        explicitTimeout TimeSpan?,
        cancellationToken CancellationToken
    ) DecisionResponse {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateExplicitClientRequest(request)

        let (hasDeadline, remaining, budget, deadline) = ResolveDeadlineBudget(request.Options, explicitTimeout)
        if hasDeadline && remaining <= TimeSpan.Zero {
            throw DecisionDeadlineExceededException(FormatDeadlineMessage(budget, deadline, true), budget, deadline)
        }

        let effectiveDeadline DateTimeOffset? = if hasDeadline {
            DeadlineTimer.SafeAdd(DateTimeOffset.UtcNow, remaining)
        } else {
            nil
        }
        var deadlineTimer DeadlineTimer? = nil
        var linkedCts CancellationTokenSource? = nil
        var effectiveToken = cancellationToken

        try {
            if let eff = effectiveDeadline {
                let dt = DeadlineTimer(eff)
                deadlineTimer = dt
                if cancellationToken.CanBeCanceled {
                    let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, dt.Token)
                    linkedCts = lCts
                    effectiveToken = lCts.Token
                } else {
                    effectiveToken = dt.Token
                }
            }

            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            if backend is SystemOneHttpBackend httpBackend {
                StateBudgeter.ValidateBudgetOptions(request.Options)
                var passthroughResp DecisionResponse
                try {
                    passthroughResp = await httpBackend.DecidePassthroughAsyncCore(
                        request,
                        effectiveDeadline,
                        effectiveToken
                    )
                        .ConfigureAwait(false)
                } catch (ex OperationCanceledException) {
                    if cancellationToken.IsCancellationRequested {
                        throw OperationCanceledException(ex.Message, ex, cancellationToken)
                    }
                    if let dt = deadlineTimer && dt.IsExpired {
                        throw DecisionDeadlineExceededException(
                            FormatDeadlineMessage(budget, deadline, false),
                            budget,
                            deadline,
                            ex
                        )
                    }
                    if ex.InnerException is TimeoutException {
                        throw DecisionDeadlineExceededException(ex.Message, budget, deadline, ex)
                    }
                    rethrow
                }
                EnforceMinLabelMass(passthroughResp, request.Options.MinLabelMass)
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                return passthroughResp
            }

            var batch PlannedPromptBatch
            var localBudget StateBudgetInfo? = nil
            var scoreResult BatchScoreResult
            try {
                let (plannedBatch, budgetInfo) = PlanForExecution(request, effectiveToken)
                batch = plannedBatch
                localBudget = budgetInfo
                batch.EffectiveDeadline = effectiveDeadline
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                scoreResult = await backend.ScoreBatchAsync(batch, request, effectiveToken).ConfigureAwait(false)
            } catch (ex OperationCanceledException) {
                if cancellationToken.IsCancellationRequested {
                    throw OperationCanceledException(ex.Message, ex, cancellationToken)
                }
                if let dt = deadlineTimer && dt.IsExpired {
                    throw DecisionDeadlineExceededException(
                        FormatDeadlineMessage(budget, deadline, false),
                        budget,
                        deadline,
                        ex
                    )
                }
                if ex.InnerException is TimeoutException {
                    throw DecisionDeadlineExceededException(ex.Message, budget, deadline, ex)
                }
                rethrow
            }

            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            let resp = BuildResponse(batch, request, scoreResult, localBudget)
            ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
            return resp
        } finally {
            linkedCts?.Dispose()
            deadlineTimer?.Dispose()
        }
    }

    private func EnforceMinLabelMass(response DecisionResponse, minLabelMass float64) {
        for i in 0 ... response.Answers.Length {
            let na = response.Answers[i]
            if na.Result.LabelMass < minLabelMass {
                throw LowLabelMassException(na.Id, na.Result.LabelMass, minLabelMass)
            }
        }
    }

    private func ResolveEffectiveRequest(request DecisionRequest) DecisionRequest {
        if request.Options.Layout != nil {
            return request
        }
        let policy = request.Options.Policy
        if policy != PromptPolicy.PromptStructureV1 && policy != PromptPolicy.StateFirstV1 {
            return request
        }
        if backend is IPromptLayoutProvider provider {
            if let detected = provider.DetectedPromptLayout {
                let clonedOpts = DecisionOptions()
                clonedOpts.ChoiceTemperature = request.Options.ChoiceTemperature
                clonedOpts.ScoreTemperature = request.Options.ScoreTemperature
                clonedOpts.NoulTemperature = request.Options.NoulTemperature
                clonedOpts.ChoiceLabelBiases = request.Options.ChoiceLabelBiases
                clonedOpts.ScoreLabelBiases = request.Options.ScoreLabelBiases
                clonedOpts.NoulLogitBias = request.Options.NoulLogitBias
                clonedOpts.MinLabelMass = request.Options.MinLabelMass
                clonedOpts.Permutations = request.Options.Permutations
                clonedOpts.Policy = request.Options.Policy
                clonedOpts.Layout = detected
                clonedOpts.NoulMode = request.Options.NoulMode
                clonedOpts.IncludeRawLogits = request.Options.IncludeRawLogits
                clonedOpts.FenceNonce = request.Options.FenceNonce
                clonedOpts.Timeout = request.Options.Timeout
                clonedOpts.Deadline = request.Options.Deadline
                clonedOpts.StateTruncation = request.Options.StateTruncation
                clonedOpts.StateTruncationHeadRatio = request.Options.StateTruncationHeadRatio
                clonedOpts.StateTruncationMarker = request.Options.StateTruncationMarker
                clonedOpts.MaxContextTokens = request.Options.MaxContextTokens

                let copy = DecisionRequest()
                copy.Model = request.Model
                copy.HasExplicitModel = request.HasExplicitModel
                copy.State = request.State
                copy.Questions = request.Questions
                copy.Options = clonedOpts
                return copy
            }
        }
        return request
    }

    private func PlanForExecution(request DecisionRequest, cancellationToken CancellationToken)(
        batch PlannedPromptBatch,
        budget StateBudgetInfo?
    ) {
        let effectiveRequest = ResolveEffectiveRequest(request)
        if backend is ITokenCountingBackend tokenizer {
            let (planned, info) = StateBudgeter.PlanWithBudget(effectiveRequest, tokenizer, cancellationToken)
            return planned, info
        }
        StateBudgeter.ValidateForNonTokenCountingBackend(effectiveRequest.Options, backend.Name())
        return PromptPlanner.Plan(effectiveRequest), nil
    }

    private func ResolveDeadlineBudget(options DecisionOptions, explicitTimeout TimeSpan?)(
        hasDeadline bool,
        remaining TimeSpan,
        budget TimeSpan?,
        deadline DateTimeOffset?
    ) {
        var hasAny = false
        var minRem = TimeSpan.MaxValue
        var chosenBudget TimeSpan? = nil
        var chosenDeadline DateTimeOffset? = nil

        if let t = explicitTimeout && t != Timeout.InfiniteTimeSpan {
            hasAny = true
            if t < minRem {
                minRem = t
                chosenBudget = t
                chosenDeadline = nil
            }
        }

        if let optTimeout = options.Timeout && optTimeout != Timeout.InfiniteTimeSpan {
            hasAny = true
            if optTimeout < minRem {
                minRem = optTimeout
                chosenBudget = optTimeout
                chosenDeadline = nil
            }
        }

        if let optDeadline = options.Deadline {
            hasAny = true
            let rem = optDeadline - DateTimeOffset.UtcNow
            if rem < minRem {
                minRem = rem
                chosenBudget = nil
                chosenDeadline = optDeadline
            }
        }

        return hasAny, minRem, chosenBudget, chosenDeadline
    }

    private func ThrowIfCancelledOrTimedOut(
        callerToken CancellationToken,
        deadlineTimer DeadlineTimer?,
        effectiveDeadline DateTimeOffset?,
        budget TimeSpan?,
        deadline DateTimeOffset?
    ) {
        if callerToken.IsCancellationRequested {
            throw OperationCanceledException(callerToken)
        }
        if let dt = deadlineTimer && dt.IsExpired {
            throw DecisionDeadlineExceededException(FormatDeadlineMessage(budget, deadline, false), budget, deadline)
        }
        if let eff = effectiveDeadline && DateTimeOffset.UtcNow >= eff {
            throw DecisionDeadlineExceededException(FormatDeadlineMessage(budget, deadline, false), budget, deadline)
        }
    }

    private func FormatDeadlineMessage(budget TimeSpan?, deadline DateTimeOffset?, beforeStart bool) string {
        let phase = if beforeStart {
            "before execution started"
        } else {
            "during execution"
        }
        if let b = budget {
            return "Decision exceeded timeout budget of ${b.TotalMilliseconds:F1} ms $phase"
        }
        if let d = deadline {
            return "Decision exceeded deadline ${d:O} $phase"
        }
        return "Decision deadline exceeded $phase"
    }

    private func BuildResponse(
        batch PlannedPromptBatch,
        request DecisionRequest,
        scoreResult BatchScoreResult,
        localBudget StateBudgetInfo?
    ) DecisionResponse {
        let qCount = request.Questions.Length
        let namedAnswers = [qCount]NamedAnswer
        let answerMap = map[string, Answer]{}
        var minLabelMass = 1.0

        for qIdx in 0 ... qCount {
            let nq = request.Questions[qIdx]
            let q = nq.Definition

            // Collect branches belonging to this question
            let qBranches = List[PlannedQuestionBranch]()
            let qResults = List[BranchLogitResult]()
            for bIdx in 0 ... batch.Branches.Length {
                let b = batch.Branches[bIdx]
                if b.QuestionId == nq.Id {
                    qBranches.Add(b)
                    // Find matching result by QuestionId and PermutationIndex
                    var matched BranchLogitResult? = nil
                    for rIdx in 0 ... scoreResult.BranchResults.Length {
                        let r = scoreResult.BranchResults[rIdx]
                        if r.QuestionId == nq.Id && r.PermutationIndex == b.PermutationIndex {
                            matched = r
                            break
                        }
                    }
                    if let m = matched {
                        qResults.Add(m)
                    } else if bIdx < scoreResult.BranchResults.Length {
                        qResults.Add(scoreResult.BranchResults[bIdx])
                    }
                }
            }

            if qResults.Count == 0 {
                throw DecisionValidationException(
                    500,
                    "questions.${nq.Id}",
                    "Backend returned no logit results for question '${nq.Id}'"
                )
            }

            var questionMinMass = 1.0
            for rIdx in 0 ... qResults.Count {
                let mass = qResults[rIdx].ObservedLabelMass
                if mass < questionMinMass {
                    questionMinMass = mass
                }
                if mass < minLabelMass {
                    minLabelMass = mass
                }
                if mass < request.Options.MinLabelMass {
                    throw LowLabelMassException(nq.Id, mass, request.Options.MinLabelMass)
                }
            }

            let answer = BuildAnswer(q, qBranches, qResults, request.Options, questionMinMass)
            namedAnswers[qIdx] = NamedAnswer(nq.Id, answer)
            answerMap[nq.Id] = answer
        }

        let resolvedModel = if scoreResult.ModelVersion.Length > 0 {
            scoreResult.ModelVersion
        } else {
            request.Model
        }

        let resp = DecisionResponse()
        resp.Model = resolvedModel
        resp.Answers = namedAnswers
        resp.AnswerMap = answerMap
        resp.Usage = DecisionUsage(
            scoreResult.TotalInputTokens,
            0,
            scoreResult.TotalCachedTokens,
            batch.Branches.Length,
            minLabelMass
        )
        resp.StateBudget = localBudget ?? scoreResult.StateBudget ?? StateBudgetInfo()
        return resp
    }

    public func DecideChoice(stateText string, instructions string, options ...ChoiceOption) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("choice", Question.Choice(instructions, options))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result
    }

    public async func DecideChoiceAsync(
        stateText string,
        instructions string,
        cancellationToken CancellationToken,
        options ...ChoiceOption
    ) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("choice", Question.Choice(instructions, options))
        )
        req.Options = DefaultOptions
        let resp = await DecideAsync(req, cancellationToken).ConfigureAwait(false)
        return resp.Answers[0].Result
    }

    public func DecideScore(stateText string, instructions string, levels ...string) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("score", Question.Score(instructions, levels))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result
    }

    public async func DecideScoreAsync(
        stateText string,
        instructions string,
        cancellationToken CancellationToken,
        levels ...string
    ) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("score", Question.Score(instructions, levels))
        )
        req.Options = DefaultOptions
        let resp = await DecideAsync(req, cancellationToken).ConfigureAwait(false)
        return resp.Answers[0].Result
    }

    public func DecideNoul(
        stateText string,
        instructions string,
        trueCriterion string? = nil,
        falseCriterion string? = nil
    ) float64 {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("noul", Question.Noul(instructions, trueCriterion, falseCriterion))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result.NoulValue
    }

    public async func DecideNoulAsync(
        stateText string,
        instructions string,
        trueCriterion string? = nil,
        falseCriterion string? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) float64 {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("noul", Question.Noul(instructions, trueCriterion, falseCriterion))
        )
        req.Options = DefaultOptions
        let resp = await DecideAsync(req, cancellationToken).ConfigureAwait(false)
        return resp.Answers[0].Result.NoulValue
    }

    private func BuildAnswer(
        q Question,
        branches List[PlannedQuestionBranch],
        results List[BranchLogitResult],
        options DecisionOptions,
        labelMass float64
    ) Answer {
        var rawLogitsMap map[string, float64]? = nil
        if options.IncludeRawLogits && branches.Count > 0 && results.Count > 0 {
            let rm = map[string, float64]{}
            let b0 = branches[0]
            let r0 = results[0]
            let count = Math.Min(b0.Labels.Length, r0.LabelLogits.Length)
            for i in 0 ... count {
                rm[b0.Labels[i].SemanticKey] = r0.LabelLogits[i]
            }
            rawLogitsMap = rm
        }

        if q.Kind == QuestionKind.Choice {
            let n = q.Choices.Length
            let keyToIndex = map[string, int32]{}
            let orderKeys = [n]string
            for i in 0 ... n {
                let k = q.Choices[i].Key
                keyToIndex[k] = i
                orderKeys[i] = k
            }

            let accumProbs = [n]float64
            let permCount = Math.Min(branches.Count, results.Count)
            let choiceBiases[]?float64 = if options.ChoiceLabelBiases.Length > 0 {
                options.ChoiceLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, options.ChoiceTemperature, choiceBiases)
                let len = Math.Min(br.Labels.Length, probs.Length)
                for i in 0 ... len {
                    let semKey = br.Labels[i].SemanticKey
                    if keyToIndex.TryGetValue(semKey, out let origIdx) {
                        accumProbs[origIdx] = accumProbs[origIdx] + probs[i]
                    }
                }
            }

            var sumProb = 0.0
            for i in 0 ... n {
                accumProbs[i] = accumProbs[i] / float64(permCount)
                sumProb = sumProb + accumProbs[i]
            }
            if sumProb > 0.0 {
                for i in 0 ... n {
                    accumProbs[i] = accumProbs[i] / sumProb
                }
            }

            let (winIdx, topProb) = DecisionMath.TopProbability(accumProbs)
            let probMap = map[string, float64]{}
            for i in 0 ... n {
                probMap[orderKeys[i]] = accumProbs[i]
            }

            let ans = Answer()
            ans.Kind = QuestionKind.Choice
            ans.SelectedChoice = orderKeys[winIdx]
            ans.ChoiceProbabilities = probMap
            ans.ChoiceOrder = orderKeys
            ans.TopProbability = topProb
            ans.Confidence = DecisionMath.ChoiceConfidence(topProb, n)
            ans.EntropyConfidence = DecisionMath.EntropyConfidence(accumProbs)
            ans.LabelMass = labelMass
            ans.RawLogits = rawLogitsMap
            return ans
        }

        if q.Kind == QuestionKind.Score {
            let n = q.Rubric.Length
            let accumProbs = [n]float64
            let permCount = Math.Min(branches.Count, results.Count)
            let scoreBiases[]?float64 = if options.ScoreLabelBiases.Length > 0 {
                options.ScoreLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, options.ScoreTemperature, scoreBiases)
                let len = Math.Min(br.Labels.Length, probs.Length)
                for i in 0 ... len {
                    let semKey = br.Labels[i].SemanticKey
                    if Int32.TryParse(semKey, out let levelIdx) && levelIdx >= 0 && levelIdx < n {
                        accumProbs[levelIdx] = accumProbs[levelIdx] + probs[i]
                    }
                }
            }

            var sumProb = 0.0
            for i in 0 ... n {
                accumProbs[i] = accumProbs[i] / float64(permCount)
                sumProb = sumProb + accumProbs[i]
            }
            if sumProb > 0.0 {
                for i in 0 ... n {
                    accumProbs[i] = accumProbs[i] / sumProb
                }
            }

            let (_, topProb) = DecisionMath.TopProbability(accumProbs)
            let probMap = map[string, float64]{}
            let legendMap = map[string, string]{}
            for i in 0 ... n {
                let k = i.ToString()
                probMap[k] = accumProbs[i]
                legendMap[k] = q.Rubric[i]
            }

            let ans = Answer()
            ans.Kind = QuestionKind.Score
            ans.ScoreValue = DecisionMath.ExpectedScore(accumProbs)
            ans.ScoreProbabilities = probMap
            ans.ScoreLegend = legendMap
            ans.TopProbability = topProb
            ans.Confidence = DecisionMath.ScoreConfidence(accumProbs)
            ans.EntropyConfidence = DecisionMath.EntropyConfidence(accumProbs)
            ans.LabelMass = labelMass
            ans.RawLogits = rawLogitsMap
            return ans
        }

        // Noul
        var noulProb = 0.5
        if options.NoulMode == NoulScoringMode.RatingTokens1To9 {
            noulProb = DecisionMath.NoulFromRatingDigits(results[0].LabelLogits, options.NoulTemperature)
        } else {
            let (fwdTrue, fwdFalse) = ExtractBinaryNoulLogits(branches[0], results[0])
            if branches.Count >= 2 && results.Count >= 2 {
                let (revTrue, revFalse) = ExtractBinaryNoulLogits(branches[1], results[1])
                noulProb = DecisionMath.NoulFromPermutedLogits(
                    fwdTrue,
                    fwdFalse,
                    revTrue,
                    revFalse,
                    options.NoulTemperature,
                    options.NoulLogitBias
                )
            } else {
                noulProb = DecisionMath.NoulFromBinaryLogits(
                    fwdTrue,
                    fwdFalse,
                    options.NoulTemperature,
                    options.NoulLogitBias
                )
            }
        }

        let topNoulProb = Math.Max(noulProb, 1.0 - noulProb)
        let binaryProbs = []float64{noulProb, 1.0 - noulProb}

        let ans = Answer()
        ans.Kind = QuestionKind.Noul
        ans.NoulValue = noulProb
        ans.TopProbability = topNoulProb
        ans.Confidence = DecisionMath.ChoiceConfidence(topNoulProb, 2)
        ans.EntropyConfidence = DecisionMath.EntropyConfidence(binaryProbs)
        ans.LabelMass = labelMass
        ans.RawLogits = rawLogitsMap
        return ans
    }

    private func ExtractBinaryNoulLogits(branch PlannedQuestionBranch, result BranchLogitResult)(
        trueLogit float64,
        falseLogit float64
    ) {
        var tLogit = 0.0
        var fLogit = 0.0
        let len = Math.Min(branch.Labels.Length, result.LabelLogits.Length)
        for i in 0 ... len {
            if branch.Labels[i].SemanticKey == "true" {
                tLogit = result.LabelLogits[i]
            } else if branch.Labels[i].SemanticKey == "false" {
                fLogit = result.LabelLogits[i]
            }
        }
        return tLogit, fLogit
    }
}
