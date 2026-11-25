package Cider

import System
import System.Collections.Generic
import System.Diagnostics
import System.Threading
import System.Threading.Tasks

internal data class RawBranchEvaluation(Batch PlannedPromptBatch, ScoreResult BatchScoreResult)

// High-level orchestrator that validates requests, plans shared-prefix prompt branches,
// invokes an ILogitBackend, applies temperature calibration & permutation averaging,
// and returns strongly typed System One answers.
public class DecisionClient {
    private let backend ILogitBackend
    private var calibration CalibrationProfile? = nil
    private var calibrationVerifiedHash string? = nil
    public var DefaultModel string = "jev-latest"
    public var DefaultOptions DecisionOptions = DecisionOptions()
    public var RequireAllQuestionsCalibrated bool = false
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
    public prop Calibration CalibrationProfile? -> calibration

    // Loads a versioned calibration profile from JSON on disk, validates its schema and model hash
    // against the active backend, and attaches it to this DecisionClient.
    public func LoadCalibration(
        path string,
        expectedModelHash string? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CalibrationProfile {
        let profile = CalibrationProfile.LoadFromFile(path)
        SetCalibration(profile, expectedModelHash, cancellationToken)
        return profile
    }

    // Validates and attaches a CalibrationProfile to this DecisionClient (fail-closed on model_hash mismatch).
    public func SetCalibration(
        profile CalibrationProfile,
        expectedModelHash string? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        profile.Validate()
        if backend is SystemOneHttpBackend {
            throw NotSupportedException(
                "Client-side CalibrationProfile cannot be applied over SystemOneHttpBackend passthrough; configure --calibration-file on cider-server instead."
            )
        }
        ValidateCalibrationModelIdentity(profile, expectedModelHash, cancellationToken)
        calibration = profile
        calibrationVerifiedHash = expectedModelHash
    }

    // Removes any CalibrationProfile attached via LoadCalibration or SetCalibration.
    public func ClearCalibration() {
        calibration = nil
        calibrationVerifiedHash = nil
    }

    // Resolves the canonical prompt layout name effective for the supplied options and active backend.
    internal func ResolveEffectiveLayoutName(options DecisionOptions) string {
        if let explicitLayout = options.Layout {
            return explicitLayout.Name
        }
        if options.Policy == PromptPolicy.PromptStructureV1 || options.Policy == PromptPolicy.StateFirstV1 {
            if backend is IPromptLayoutProvider provider {
                if let detected = provider.DetectedPromptLayout {
                    return detected.Name
                }
            }
        }
        return PromptLayout.ChatML.Name
    }

    // Evaluates a single uncalibrated DecisionRequest and returns the planned branches and raw branch logits
    // for CalibrationWorkflow fitting (preserving all permutation branches and ignoring any attached calibration).
    internal func EvaluateRawBranches(
        request DecisionRequest,
        cancellationToken CancellationToken
    ) RawBranchEvaluation {
        cancellationToken.ThrowIfCancellationRequested()
        let effectiveRequest = ResolveEffectiveRequest(request, includeClientCalibration: false)
        let (batch, _) = PlanResolvedRequest(effectiveRequest, cancellationToken)
        let scoreResult = backend.ScoreBatch(batch, effectiveRequest, cancellationToken)
        return RawBranchEvaluation(batch, scoreResult)
    }

    internal async func EvaluateRawBranchesAsync(
        request DecisionRequest,
        cancellationToken CancellationToken
    ) RawBranchEvaluation {
        cancellationToken.ThrowIfCancellationRequested()
        let effectiveRequest = ResolveEffectiveRequest(request, includeClientCalibration: false)
        let (batch, _) = PlanResolvedRequest(effectiveRequest, cancellationToken)
        let scoreResult = await backend.ScoreBatchAsync(batch, effectiveRequest, cancellationToken).ConfigureAwait(
            false
        )
        return RawBranchEvaluation(batch, scoreResult)
    }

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
            let effectiveRequest = ResolveEffectiveRequest(request, includeClientCalibration: true)
            if effectiveRequest.Options.Calibration != nil {
                try {
                    ValidateCalibrationForRequest(effectiveRequest, effectiveToken)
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
                    rethrow
                }
            }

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
                let (plannedBatch, budgetInfo) = PlanResolvedRequest(effectiveRequest, effectiveToken)
                batch = plannedBatch
                localBudget = budgetInfo
                batch.EffectiveDeadline = effectiveDeadline
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                scoreResult = backend.ScoreBatch(batch, effectiveRequest, effectiveToken)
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
            let resp = BuildResponse(batch, effectiveRequest, scoreResult, localBudget)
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
            let effectiveRequest = ResolveEffectiveRequest(request, includeClientCalibration: true)
            if effectiveRequest.Options.Calibration != nil {
                try {
                    await ValidateCalibrationForRequestAsync(effectiveRequest, effectiveToken).ConfigureAwait(false)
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
                    rethrow
                }
            }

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
                let (plannedBatch, budgetInfo) = PlanResolvedRequest(effectiveRequest, effectiveToken)
                batch = plannedBatch
                localBudget = budgetInfo
                batch.EffectiveDeadline = effectiveDeadline
                ThrowIfCancelledOrTimedOut(cancellationToken, deadlineTimer, effectiveDeadline, budget, deadline)
                scoreResult = await backend.ScoreBatchAsync(batch, effectiveRequest, effectiveToken).ConfigureAwait(
                    false
                )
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
            let resp = BuildResponse(batch, effectiveRequest, scoreResult, localBudget)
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

    private func ResolveEffectiveRequest(
        request DecisionRequest,
        includeClientCalibration bool = true
    ) DecisionRequest {
        var detectedLayout PromptLayout? = nil
        if request.Options.Layout == nil {
            let policy = request.Options.Policy
            if policy == PromptPolicy.PromptStructureV1 || policy == PromptPolicy.StateFirstV1 {
                if backend is IPromptLayoutProvider provider {
                    detectedLayout = provider.DetectedPromptLayout
                }
            }
        }

        let attachCalibration CalibrationProfile? = if includeClientCalibration && request.Options.Calibration == nil {
            calibration
        } else {
            nil
        }
        let inheritRequireAll = includeClientCalibration &&
            RequireAllQuestionsCalibrated &&
            !request
            .Options
            .RequireAllQuestionsCalibrated

        if detectedLayout == nil && attachCalibration == nil && !inheritRequireAll {
            return request
        }

        let clonedOpts = request.Options.Clone()
        if let detected = detectedLayout {
            clonedOpts.Layout = detected
        }
        if let cal = attachCalibration {
            clonedOpts.Calibration = cal
        }
        if inheritRequireAll {
            clonedOpts.RequireAllQuestionsCalibrated = true
        }

        let copy = DecisionRequest()
        copy.Model = request.Model
        copy.HasExplicitModel = request.HasExplicitModel
        copy.State = request.State
        copy.Questions = request.Questions
        copy.Options = clonedOpts
        return copy
    }

    private func PlanResolvedRequest(effectiveRequest DecisionRequest, cancellationToken CancellationToken)(
        batch PlannedPromptBatch,
        budget StateBudgetInfo?
    ) {
        if backend is ITokenCountingBackend tokenizer {
            let (planned, info) = StateBudgeter.PlanWithBudget(effectiveRequest, tokenizer, cancellationToken)
            return planned, info
        }
        StateBudgeter.ValidateForNonTokenCountingBackend(effectiveRequest.Options, backend.Name())
        return PromptPlanner.Plan(effectiveRequest), nil
    }

    private func ValidateCalibrationModelIdentity(
        profile CalibrationProfile,
        expectedModelHash string?,
        cancellationToken CancellationToken
    ) {
        if backend is IModelIdentityProvider idProvider {
            let actualHash = idProvider.GetModelHash(cancellationToken)
            VerifyModelHashValues(profile.ModelHash, actualHash, expectedModelHash)
            return
        }
        VerifyModelHashWithoutProvider(profile.ModelHash, expectedModelHash)
    }

    private async func ValidateCalibrationModelIdentityAsync(
        profile CalibrationProfile,
        expectedModelHash string?,
        cancellationToken CancellationToken
    ) {
        if backend is IModelIdentityProvider idProvider {
            let actualHash = await idProvider.GetModelHashAsync(cancellationToken).ConfigureAwait(false)
            VerifyModelHashValues(profile.ModelHash, actualHash, expectedModelHash)
            return
        }
        VerifyModelHashWithoutProvider(profile.ModelHash, expectedModelHash)
    }

    private func VerifyModelHashValues(profileHash string, actualHash string, expectedModelHash string?) {
        if let exp = expectedModelHash && exp.Length > 0 {
            if !string.Equals(exp, profileHash, StringComparison.Ordinal) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "Calibration profile model_hash '$profileHash' does not match caller expectedModelHash '$exp'.",
                    profileHash,
                    exp
                )
            }
            if !string.Equals(exp, actualHash, StringComparison.Ordinal) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "Active backend model_hash '$actualHash' does not match caller expectedModelHash '$exp'.",
                    exp,
                    actualHash
                )
            }
        }
        if !string.Equals(profileHash, actualHash, StringComparison.Ordinal) {
            throw CalibrationMismatchException(
                CalibrationMismatchKind.ModelHash,
                "Calibration profile model_hash '$profileHash' does not match active backend model_hash '$actualHash'.",
                profileHash,
                actualHash
            )
        }
    }

    private func VerifyModelHashWithoutProvider(profileHash string, expectedModelHash string?) {
        if let exp = expectedModelHash && exp.Length > 0 {
            if !CalibrationProfile.IsValidSha256Hex(exp) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "Caller expectedModelHash '$exp' is not a valid 64-character lowercase SHA-256 hex digest.",
                    profileHash,
                    exp
                )
            }
            if !string.Equals(profileHash, exp, StringComparison.Ordinal) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "Calibration profile model_hash '$profileHash' does not match caller expectedModelHash '$exp'.",
                    profileHash,
                    exp
                )
            }
            return
        }
        throw CalibrationMismatchException(
            CalibrationMismatchKind.MissingModelIdentity,
            "Backend '${backend.Name()}' does not implement IModelIdentityProvider and cannot verify calibration profile model_hash '$profileHash'. Pass expectedModelHash explicitly to assert model identity.",
            profileHash,
            nil
        )
    }

    private func ResolveExpectedHashForProfile(profile CalibrationProfile, options DecisionOptions) string? {
        if let optExpected = options.ExpectedModelHash && optExpected.Length > 0 {
            return optExpected
        }
        if Object.ReferenceEquals(profile, calibration) {
            return calibrationVerifiedHash
        }
        return nil
    }

    private func ValidateCalibrationForRequest(effectiveRequest DecisionRequest, cancellationToken CancellationToken) {
        guard let profile = effectiveRequest.Options.Calibration else {
            return
        }
        profile.Validate()
        if backend is SystemOneHttpBackend {
            throw NotSupportedException(
                "Client-side CalibrationProfile cannot be applied over SystemOneHttpBackend passthrough; configure --calibration-file on cider-server instead."
            )
        }
        let expectedHash = ResolveExpectedHashForProfile(profile, effectiveRequest.Options)
        ValidateCalibrationModelIdentity(profile, expectedHash, cancellationToken)
        ValidateCalibrationStructureAgainstRequest(profile, effectiveRequest)
    }

    private async func ValidateCalibrationForRequestAsync(
        effectiveRequest DecisionRequest,
        cancellationToken CancellationToken
    ) {
        guard let profile = effectiveRequest.Options.Calibration else {
            return
        }
        profile.Validate()
        if backend is SystemOneHttpBackend {
            throw NotSupportedException(
                "Client-side CalibrationProfile cannot be applied over SystemOneHttpBackend passthrough; configure --calibration-file on cider-server instead."
            )
        }
        let expectedHash = ResolveExpectedHashForProfile(profile, effectiveRequest.Options)
        await ValidateCalibrationModelIdentityAsync(profile, expectedHash, cancellationToken).ConfigureAwait(false)
        ValidateCalibrationStructureAgainstRequest(profile, effectiveRequest)
    }

    private func ValidateCalibrationStructureAgainstRequest(
        profile CalibrationProfile,
        effectiveRequest DecisionRequest
    ) {
        if profile.PromptPolicy != effectiveRequest.Options.Policy {
            let expectedPol = CalibrationProfile.FormatPolicyName(profile.PromptPolicy)
            let actualPol = CalibrationProfile.FormatPolicyName(effectiveRequest.Options.Policy)
            throw CalibrationMismatchException(
                CalibrationMismatchKind.PromptPolicy,
                "Calibration profile prompt_policy '$expectedPol' does not match request policy '$actualPol'.",
                expectedPol,
                actualPol
            )
        }

        if effectiveRequest.Options.Policy == PromptPolicy.PromptStructureV1 && effectiveRequest.Questions.Length > 1 {
            throw CalibrationMismatchException(
                CalibrationMismatchKind.IncompatibleMultiQuestionPolicy,
                "Per-question calibration profiles cannot be applied to multi-question requests under PromptPolicy.PromptStructureV1 because PromptStructureV1 embeds all sibling question instructions in the shared prefix. Use PromptPolicy.StateFirstV1 (or another question-independent policy) for multi-question calibration.",
                CalibrationProfile.FormatPolicyName(PromptPolicy.StateFirstV1),
                CalibrationProfile.FormatPolicyName(PromptPolicy.PromptStructureV1)
            )
        }

        let effectiveLayoutName = PromptPlanner.ResolveLayout(effectiveRequest.Options).Name
        if !profile.PromptLayout.Equals(effectiveLayoutName, StringComparison.OrdinalIgnoreCase) {
            throw CalibrationMismatchException(
                CalibrationMismatchKind.PromptLayout,
                "Calibration profile prompt_layout '${profile.PromptLayout}' does not match effective request layout '$effectiveLayoutName'.",
                profile.PromptLayout,
                effectiveLayoutName
            )
        }

        let requireAll = effectiveRequest.Options.RequireAllQuestionsCalibrated || RequireAllQuestionsCalibrated
        for i in 0 ... effectiveRequest.Questions.Length {
            let nq = effectiveRequest.Questions[i]
            let q = nq.Definition
            if let entry = profile.GetEntry(nq.Id) {
                if entry.QuestionType != q.Kind {
                    let expectedType = CalibrationProfile.FormatQuestionType(entry.QuestionType)
                    let actualType = CalibrationProfile.FormatQuestionType(q.Kind)
                    throw CalibrationMismatchException(
                        CalibrationMismatchKind.QuestionType,
                        "Calibration entry '${nq.Id}' has question_type '$expectedType', but request question is '$actualType'.",
                        expectedType,
                        actualType,
                        nq.Id
                    )
                }
                if q.Kind == QuestionKind.Choice &&
                    entry
                    .LabelBiases
                    .Length > 0 &&
                    entry
                    .LabelBiases
                    .Length != q
                    .Choices
                    .Length {
                    throw CalibrationMismatchException(
                        CalibrationMismatchKind.LabelBiasLength,
                        "Calibration entry '${nq.Id}' has ${entry.LabelBiases.Length} label_biases, but Choice question has ${q.Choices.Length} options.",
                        entry.LabelBiases.Length.ToString(),
                        q.Choices.Length.ToString(),
                        nq.Id
                    )
                }
                if q.Kind == QuestionKind.Score &&
                    entry
                    .LabelBiases
                    .Length > 0 &&
                    entry
                    .LabelBiases
                    .Length != q
                    .Rubric
                    .Length {
                    throw CalibrationMismatchException(
                        CalibrationMismatchKind.LabelBiasLength,
                        "Calibration entry '${nq.Id}' has ${entry.LabelBiases.Length} label_biases, but Score question has ${q.Rubric.Length} rubric levels.",
                        entry.LabelBiases.Length.ToString(),
                        q.Rubric.Length.ToString(),
                        nq.Id
                    )
                }
                if q.Kind == QuestionKind.Noul && entry.NoulStrategy != effectiveRequest.Options.NoulMode {
                    let expectedStrat = CalibrationProfile.FormatNoulStrategy(entry.NoulStrategy)
                    let actualStrat = CalibrationProfile.FormatNoulStrategy(effectiveRequest.Options.NoulMode)
                    throw CalibrationMismatchException(
                        CalibrationMismatchKind.NoulStrategy,
                        "Calibration entry '${nq.Id}' requires noul_strategy '$expectedStrat', but request NoulMode is '$actualStrat'.",
                        expectedStrat,
                        actualStrat,
                        nq.Id
                    )
                }
            } else if requireAll {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.MissingQuestionEntry,
                    "Calibration profile has no entry for question '${nq.Id}' and RequireAllQuestionsCalibrated is enabled.",
                    nq.Id,
                    nil,
                    nq.Id
                )
            }
        }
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

            let calEntry = request.Options.Calibration?.GetEntry(nq.Id)
            let answer = BuildAnswer(q, qBranches, qResults, request.Options, questionMinMass, calEntry)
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
        labelMass float64,
        calEntry CalibrationEntry? = nil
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
            let choiceTemp = if let ce = calEntry {
                ce.Temperature
            } else {
                options.ChoiceTemperature
            }
            let choiceBiases[]?float64 = if let ce = calEntry {
                if ce.LabelBiases.Length > 0 {
                    ce.LabelBiases
                } else {
                    nil
                }
            } else if options.ChoiceLabelBiases.Length > 0 {
                options.ChoiceLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, choiceTemp, choiceBiases)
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
            let scoreTemp = if let ce = calEntry {
                ce.Temperature
            } else {
                options.ScoreTemperature
            }
            let scoreBiases[]?float64 = if let ce = calEntry {
                if ce.LabelBiases.Length > 0 {
                    ce.LabelBiases
                } else {
                    nil
                }
            } else if options.ScoreLabelBiases.Length > 0 {
                options.ScoreLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, scoreTemp, scoreBiases)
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
        let noulTemp = if let ce = calEntry {
            ce.Temperature
        } else {
            options.NoulTemperature
        }
        let noulBias = if let ce = calEntry {
            ce.NoulLogitBias
        } else {
            options.NoulLogitBias
        }
        var noulProb = 0.5
        if options.NoulMode == NoulScoringMode.RatingTokens1To9 {
            noulProb = DecisionMath.NoulFromRatingDigits(results[0].LabelLogits, noulTemp)
        } else {
            let (fwdTrue, fwdFalse) = ExtractBinaryNoulLogits(branches[0], results[0])
            if branches.Count >= 2 && results.Count >= 2 {
                let (revTrue, revFalse) = ExtractBinaryNoulLogits(branches[1], results[1])
                noulProb = DecisionMath.NoulFromPermutedLogits(fwdTrue, fwdFalse, revTrue, revFalse, noulTemp, noulBias)
            } else {
                noulProb = DecisionMath.NoulFromBinaryLogits(fwdTrue, fwdFalse, noulTemp, noulBias)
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
