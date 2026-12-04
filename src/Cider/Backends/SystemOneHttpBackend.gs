package Cider

import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.IO.Pipes
import System.Net.Http
import System.Net.Sockets
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks

// Configuration options for SystemOneHttpBackend.
// When ExplicitConfiguration is true, EndpointUrl must be explicitly supplied (no default remote endpoint),
// no environment variables are read, and an explicit model must be provided on either DefaultModel or each request.
public class SystemOneHttpBackendOptions {
    public var EndpointUrl string? = nil
    public var DefaultModel string? = nil
    public var ApiKey string? = nil
    public var TimeoutSeconds int32 = 60
    public var MaxRetries int32 = 2
    public var RetryBaseDelayMs int32 = 50
    public var ExplicitConfiguration bool = false
    public var Logger ICiderLogger? = nil
}

// HTTP client and ILogitBackend adapter for Jev-compatible POST /v1/systemone endpoints
// (TypeSafe API, Ollama /v1/systemone, OpenRouter Decisions, or remote Cider.Server instances).
public class SystemOneHttpBackend : ILogitBackend {
    public const DefaultRemoteEndpointUrl string = "https://api.typesafe.ai/v1/systemone"

    private let httpClient HttpClient
    public var EndpointUrl string = "https://api.typesafe.ai/v1/systemone"
    public var DefaultModel string? = nil
    public var ApiKey string? = nil
    public var MaxRetries int32 = 2
    public var RetryBaseDelayMs int32 = 50
    public var MaxResponseBytes int64 = HttpResponseBody.DefaultMaxResponseBytes
    public let ExplicitConfiguration bool
    public var Logger ICiderLogger? = nil

    public init(
        endpointUrl string? = nil,
        apiKey string? = nil,
        timeoutSeconds int32 = 60,
        maxRetries int32 = 2,
        explicitConfiguration bool = false,
        defaultModel string? = nil,
        logger ICiderLogger? = nil
    ) {
        ExplicitConfiguration = explicitConfiguration
        Logger = logger
        DefaultModel = NormalizeOptionalModel(defaultModel)
        let resolvedEndpoint = SystemOneHttpBackend.ResolveConfiguredEndpoint(endpointUrl, explicitConfiguration)
        let client = HttpClient()
        let timeoutSec = if timeoutSeconds > 0 {
            timeoutSeconds
        } else {
            60
        }
        client.Timeout = TimeSpan.FromSeconds(float64(timeoutSec))
        httpClient = client
        EndpointUrl = resolvedEndpoint
        ApiKey = apiKey
        MaxRetries = if maxRetries >= 0 {
            maxRetries
        } else {
            0
        }
    }

    public init(
        client HttpClient,
        endpointUrl string? = nil,
        apiKey string? = nil,
        maxRetries int32 = 2,
        explicitConfiguration bool = false,
        defaultModel string? = nil,
        logger ICiderLogger? = nil
    ) {
        ExplicitConfiguration = explicitConfiguration
        Logger = logger
        DefaultModel = NormalizeOptionalModel(defaultModel)
        httpClient = client
        EndpointUrl = SystemOneHttpBackend.ResolveConfiguredEndpoint(endpointUrl, explicitConfiguration)
        ApiKey = apiKey
        MaxRetries = if maxRetries >= 0 {
            maxRetries
        } else {
            0
        }
    }

    public init(options SystemOneHttpBackendOptions) {
        ExplicitConfiguration = options.ExplicitConfiguration
        Logger = options.Logger
        DefaultModel = NormalizeOptionalModel(options.DefaultModel)
        let resolvedEndpoint = SystemOneHttpBackend.ResolveConfiguredEndpoint(
            options.EndpointUrl,
            options.ExplicitConfiguration
        )
        let client = HttpClient()
        let timeoutSec = if options.TimeoutSeconds > 0 {
            options.TimeoutSeconds
        } else {
            60
        }
        client.Timeout = TimeSpan.FromSeconds(float64(timeoutSec))
        httpClient = client
        EndpointUrl = resolvedEndpoint
        ApiKey = options.ApiKey
        MaxRetries = if options.MaxRetries >= 0 {
            options.MaxRetries
        } else {
            0
        }
        RetryBaseDelayMs = if options.RetryBaseDelayMs > 0 {
            options.RetryBaseDelayMs
        } else {
            50
        }
    }

    public init(client HttpClient, options SystemOneHttpBackendOptions) {
        ExplicitConfiguration = options.ExplicitConfiguration
        Logger = options.Logger
        DefaultModel = NormalizeOptionalModel(options.DefaultModel)
        httpClient = client
        EndpointUrl = SystemOneHttpBackend.ResolveConfiguredEndpoint(options.EndpointUrl, options.ExplicitConfiguration)
        ApiKey = options.ApiKey
        MaxRetries = if options.MaxRetries >= 0 {
            options.MaxRetries
        } else {
            0
        }
        RetryBaseDelayMs = if options.RetryBaseDelayMs > 0 {
            options.RetryBaseDelayMs
        } else {
            50
        }
    }

    private func NormalizeOptionalModel(model string?) string? {
        if let m = model {
            let trimmed = m.Trim()
            if trimmed.Length > 0 {
                return trimmed
            }
        }
        return nil
    }

    private func PrepareRequestForExecution(request DecisionRequest) DecisionRequest {
        if !ExplicitConfiguration {
            return request
        }
        if request.HasExplicitModel && !string.IsNullOrWhiteSpace(request.Model) {
            return request
        }
        if let explicitDefault = DefaultModel && !string.IsNullOrWhiteSpace(explicitDefault) {
            let copy = DecisionRequest()
            copy.Model = explicitDefault
            copy.State = request.State
            copy.Questions = request.Questions
            copy.Options = request.Options
            return copy
        }
        CiderLogger.SafeLog(
            Logger,
            CiderLogLevel.Error,
            "Cider.SystemOneHttpBackend",
            "Rejected decision request: explicit configuration requires an explicit model"
        )
        throw DecisionValidationException(
            400,
            "model",
            "Explicit configuration requires an explicit model on DecisionRequest or SystemOneHttpBackend.DefaultModel; default 'jev-latest' is disabled."
        )
    }

    public func Name() string -> "systemone-http"

    // Executes a direct passthrough call to POST /v1/systemone and parses the wire response.
    public func DecidePassthrough(request DecisionRequest) DecisionResponse {
        return DecidePassthroughCore(request, nil, CancellationToken.None)
    }

    // Executes a direct passthrough call to POST /v1/systemone with cancellation support.
    public func DecidePassthrough(request DecisionRequest, cancellationToken CancellationToken) DecisionResponse {
        return DecidePassthroughCore(request, nil, cancellationToken)
    }

    // Executes an asynchronous passthrough call to POST /v1/systemone with cancellation support.
    public async func DecidePassthroughAsync(
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) DecisionResponse {
        return await DecidePassthroughAsyncCore(request, nil, cancellationToken).ConfigureAwait(false)
    }

    internal func DecidePassthroughCore(
        request DecisionRequest,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) DecisionResponse {
        cancellationToken.ThrowIfCancellationRequested()
        let effectiveRequest = PrepareRequestForExecution(request)
        PromptPlanner.ValidateRequest(effectiveRequest)
        let requestJson = SystemOneHttpBackend.SerializeSystemOneRequest(effectiveRequest)
        let url = SystemOneHttpBackend.ResolveConfiguredEndpoint(EndpointUrl, ExplicitConfiguration)
        let maxAttempts = Math.Max(1, MaxRetries + 1)
        let callDeadline = ResolveAbsoluteDeadline(effectiveRequest.Options, effectiveDeadline)

        var deadlineTimer DeadlineTimer? = nil
        var linkedCts CancellationTokenSource? = nil
        var effectiveToken = cancellationToken

        try {
            if let deadline = callDeadline {
                let initialRemaining = deadline - DateTimeOffset.UtcNow
                if initialRemaining <= TimeSpan.Zero {
                    throw DecisionDeadlineExceededException(
                        "Decision exceeded deadline ${deadline:O} before HTTP execution",
                        nil,
                        deadline
                    )
                }
                let dt = DeadlineTimer(deadline)
                deadlineTimer = dt
                if cancellationToken.CanBeCanceled {
                    let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, dt.Token)
                    linkedCts = lCts
                    effectiveToken = lCts.Token
                } else {
                    effectiveToken = dt.Token
                }
            }

            try {
                for attempt in 0 ... maxAttempts {
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                    let remainingMs = ComputeRemainingHeaderTimeoutMs(callDeadline)
                    using let reqMsg = BuildHttpRequest(url, requestJson, remainingMs)

                    using let response = httpClient.Send(reqMsg, HttpCompletionOption.ResponseHeadersRead, effectiveToken)
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                    let statusCode = int32(response.StatusCode)
                    let respText = HttpResponseBody.ReadBoundedUtf8(response.Content, MaxResponseBytes, effectiveToken)

                    if statusCode >= 200 && statusCode < 300 {
                        ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                        let (parsed, hasCachedTokensField) = SystemOneHttpBackend.ParseSystemOneResponseWithMetadata(
                            respText,
                            effectiveRequest
                        )
                        ApplyDiagnosticResponseHeaders(parsed, response, hasCachedTokensField)
                        ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                        return parsed
                    }

                    ThrowIfUpstreamStructuredError(
                        statusCode,
                        respText,
                        effectiveRequest.Options.MinLabelMass,
                        callDeadline,
                        cancellationToken
                    )
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)

                    if SystemOneHttpBackend.IsRetryableStatusCode(statusCode) && attempt + 1 < maxAttempts {
                        let delayMs = Math.Max(1, RetryBaseDelayMs) * (1 << attempt)
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Warning,
                            "Cider.SystemOneHttpBackend",
                            "HTTP $statusCode from $url on attempt ${attempt + 1}/$maxAttempts; retrying after ${delayMs}ms"
                        )
                        WaitRetryBackoff(delayMs, callDeadline, effectiveToken)
                    } else if statusCode == 400 || statusCode == 422 {
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Error,
                            "Cider.SystemOneHttpBackend",
                            "Upstream validation error ($statusCode) from $url"
                        )
                        throw DecisionValidationException(
                            statusCode,
                            "request",
                            "SystemOne upstream validation error ($statusCode): $respText"
                        )
                    } else {
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Error,
                            "Cider.SystemOneHttpBackend",
                            "HTTP $statusCode from $url after attempt ${attempt + 1}/$maxAttempts"
                        )
                        throw HttpRequestException("SystemOne HTTP endpoint returned status $statusCode: $respText")
                    }
                }
            } catch (ex OperationCanceledException) {
                TranslateCancellationException(ex, cancellationToken, deadlineTimer, callDeadline)
                rethrow
            } catch (ObjectDisposedException) {
                ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                rethrow
            }

            throw HttpRequestException("SystemOne HTTP request failed after $maxAttempts attempts")
        } finally {
            linkedCts?.Dispose()
            deadlineTimer?.Dispose()
        }
    }

    internal async func DecidePassthroughAsyncCore(
        request DecisionRequest,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) DecisionResponse {
        cancellationToken.ThrowIfCancellationRequested()
        let effectiveRequest = PrepareRequestForExecution(request)
        PromptPlanner.ValidateRequest(effectiveRequest)
        let requestJson = SystemOneHttpBackend.SerializeSystemOneRequest(effectiveRequest)
        let url = SystemOneHttpBackend.ResolveConfiguredEndpoint(EndpointUrl, ExplicitConfiguration)
        let maxAttempts = Math.Max(1, MaxRetries + 1)
        let callDeadline = ResolveAbsoluteDeadline(effectiveRequest.Options, effectiveDeadline)

        var deadlineTimer DeadlineTimer? = nil
        var linkedCts CancellationTokenSource? = nil
        var effectiveToken = cancellationToken

        try {
            if let deadline = callDeadline {
                let initialRemaining = deadline - DateTimeOffset.UtcNow
                if initialRemaining <= TimeSpan.Zero {
                    throw DecisionDeadlineExceededException(
                        "Decision exceeded deadline ${deadline:O} before HTTP execution",
                        nil,
                        deadline
                    )
                }
                let dt = DeadlineTimer(deadline)
                deadlineTimer = dt
                if cancellationToken.CanBeCanceled {
                    let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, dt.Token)
                    linkedCts = lCts
                    effectiveToken = lCts.Token
                } else {
                    effectiveToken = dt.Token
                }
            }

            try {
                for attempt in 0 ... maxAttempts {
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                    let remainingMs = ComputeRemainingHeaderTimeoutMs(callDeadline)
                    using let reqMsg = BuildHttpRequest(url, requestJson, remainingMs)

                    using let response = await httpClient.SendAsync(reqMsg, HttpCompletionOption.ResponseHeadersRead, effectiveToken).ConfigureAwait(false)
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                    let statusCode = int32(response.StatusCode)
                    let respText = await HttpResponseBody.ReadBoundedUtf8Async(response.Content, MaxResponseBytes, effectiveToken).ConfigureAwait(false)

                    if statusCode >= 200 && statusCode < 300 {
                        ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                        let (parsed, hasCachedTokensField) = SystemOneHttpBackend.ParseSystemOneResponseWithMetadata(
                            respText,
                            effectiveRequest
                        )
                        ApplyDiagnosticResponseHeaders(parsed, response, hasCachedTokensField)
                        ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                        return parsed
                    }

                    ThrowIfUpstreamStructuredError(
                        statusCode,
                        respText,
                        effectiveRequest.Options.MinLabelMass,
                        callDeadline,
                        cancellationToken
                    )
                    ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)

                    if SystemOneHttpBackend.IsRetryableStatusCode(statusCode) && attempt + 1 < maxAttempts {
                        let delayMs = Math.Max(1, RetryBaseDelayMs) * (1 << attempt)
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Warning,
                            "Cider.SystemOneHttpBackend",
                            "HTTP $statusCode from $url on attempt ${attempt + 1}/$maxAttempts; retrying after ${delayMs}ms"
                        )
                        await WaitRetryBackoffAsync(delayMs, callDeadline, effectiveToken).ConfigureAwait(false)
                    } else if statusCode == 400 || statusCode == 422 {
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Error,
                            "Cider.SystemOneHttpBackend",
                            "Upstream validation error ($statusCode) from $url"
                        )
                        throw DecisionValidationException(
                            statusCode,
                            "request",
                            "SystemOne upstream validation error ($statusCode): $respText"
                        )
                    } else {
                        CiderLogger.SafeLog(
                            Logger,
                            CiderLogLevel.Error,
                            "Cider.SystemOneHttpBackend",
                            "HTTP $statusCode from $url after attempt ${attempt + 1}/$maxAttempts"
                        )
                        throw HttpRequestException("SystemOne HTTP endpoint returned status $statusCode: $respText")
                    }
                }
            } catch (ex OperationCanceledException) {
                TranslateCancellationException(ex, cancellationToken, deadlineTimer, callDeadline)
                rethrow
            } catch (ObjectDisposedException) {
                ThrowIfLocalCancelledOrExpired(cancellationToken, deadlineTimer, callDeadline)
                rethrow
            }

            throw HttpRequestException("SystemOne HTTP request failed after $maxAttempts attempts")
        } finally {
            linkedCts?.Dispose()
            deadlineTimer?.Dispose()
        }
    }

    private func ApplyDiagnosticResponseHeaders(
        parsed DecisionResponse,
        response HttpResponseMessage,
        hasCachedTokensField bool
    ) {
        if !hasCachedTokensField && response.Headers.TryGetValues("x-systemone-cached-tokens", out let values) {
            for raw in values {
                if Int32.TryParse(raw.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out let cached) &&
                    cached >= 0 {
                    parsed.Usage = parsed.Usage with{CachedTokens = cached}
                    break
                }
            }
        }

        if TryGetNonNegativeIntHeader(response, "x-systemone-branches", out let branchesVal) && branchesVal > 0 {
            parsed.Usage = parsed.Usage with{Branches = branchesVal}
        }

        var hasStateBudgetHeader = false
        var usedTokens = parsed.StateBudget.StateTokensUsed
        var droppedTokens = parsed.StateBudget.StateTokensDropped
        var ctxWindow = parsed.StateBudget.ContextWindowTokens
        var truncated = parsed.StateBudget.StateTruncated
        var policy = parsed.StateBudget.Policy

        if TryGetNonNegativeIntHeader(response, "x-systemone-state-tokens-used", out let usedVal) {
            usedTokens = usedVal
            hasStateBudgetHeader = true
        }
        if TryGetNonNegativeIntHeader(response, "x-systemone-state-tokens-dropped", out let droppedVal) {
            droppedTokens = droppedVal
            hasStateBudgetHeader = true
        }
        if TryGetNonNegativeIntHeader(response, "x-systemone-context-window-tokens", out let ctxVal) {
            ctxWindow = ctxVal
            hasStateBudgetHeader = true
        }
        if response.Headers.TryGetValues("x-systemone-state-truncated", out let truncVals) {
            for raw in truncVals {
                let norm = raw.Trim().ToLowerInvariant()
                if norm == "true" || norm == "1" {
                    truncated = true
                    hasStateBudgetHeader = true
                    break
                }
                if norm == "false" || norm == "0" {
                    truncated = false
                    hasStateBudgetHeader = true
                    break
                }
            }
        }
        if TryGetStateTruncationPolicyHeader(response, out let parsedPolicy) {
            policy = parsedPolicy
            hasStateBudgetHeader = true
        }

        if hasStateBudgetHeader {
            parsed.StateBudget = StateBudgetInfo(
                ctxWindow,
                usedTokens + droppedTokens,
                usedTokens,
                droppedTokens,
                truncated || droppedTokens > 0,
                policy,
                parsed.StateBudget.PromptTokensBeforeTruncation,
                parsed.StateBudget.PromptTokensAfterBudgeting
            )
        }
    }

    private func TryGetStateTruncationPolicyHeader(
        response HttpResponseMessage,
        out policy StateTruncationPolicy
    ) bool {
        policy = StateTruncationPolicy.Reject
        if response.Headers.TryGetValues("x-systemone-state-truncation-policy", out let values) {
            for raw in values {
                let norm = raw.Trim().ToLowerInvariant()
                if norm == "keep_head_and_tail" ||
                    norm == "keep-head-and-tail" ||
                    norm == "keepheadandtail" ||
                    norm == "middle" ||
                    norm == "truncate_middle" ||
                    norm == "truncate-middle" {
                    policy = StateTruncationPolicy.KeepHeadAndTail
                    return true
                }
                if norm == "keep_head" || norm == "keep-head" || norm == "keephead" || norm == "head" {
                    policy = StateTruncationPolicy.KeepHead
                    return true
                }
                if norm == "keep_tail" || norm == "keep-tail" || norm == "keeptail" || norm == "tail" {
                    policy = StateTruncationPolicy.KeepTail
                    return true
                }
                if norm == "reject" {
                    policy = StateTruncationPolicy.Reject
                    return true
                }
            }
        }
        return false
    }

    private func TryGetNonNegativeIntHeader(response HttpResponseMessage, headerName string, out value int32) bool {
        value = 0
        if response.Headers.TryGetValues(headerName, out let values) {
            for raw in values {
                if Int32.TryParse(raw.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out let parsedVal) &&
                    parsedVal >= 0 {
                    value = parsedVal
                    return true
                }
            }
        }
        return false
    }

    private func ThrowIfLocalCancelledOrExpired(
        callerToken CancellationToken,
        deadlineTimer DeadlineTimer?,
        callDeadline DateTimeOffset?
    ) {
        if callerToken.IsCancellationRequested {
            throw OperationCanceledException(callerToken)
        }
        if let dt = deadlineTimer && dt.IsExpired {
            throw DecisionDeadlineExceededException("Decision exceeded deadline during HTTP request", nil, callDeadline)
        }
        if let deadline = callDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during HTTP request",
                nil,
                deadline
            )
        }
    }

    private func TranslateCancellationException(
        ex OperationCanceledException,
        callerToken CancellationToken,
        deadlineTimer DeadlineTimer?,
        callDeadline DateTimeOffset?
    ) {
        if callerToken.IsCancellationRequested {
            throw OperationCanceledException(ex.Message, ex, callerToken)
        }
        if let dt = deadlineTimer && dt.IsExpired {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline during HTTP request",
                nil,
                callDeadline,
                ex
            )
        }
        if let deadline = callDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during HTTP request",
                nil,
                deadline,
                ex
            )
        }
        if ex.InnerException is TimeoutException {
            throw DecisionDeadlineExceededException(ex.Message, nil, callDeadline, ex)
        }
    }

    private func BuildHttpRequest(url string, requestJson string, timeoutMs int64?) HttpRequestMessage {
        let reqMsg = HttpRequestMessage(HttpMethod.Post, url)
        if let key = ApiKey && key.Length > 0 {
            reqMsg.Headers.TryAddWithoutValidation("Authorization", "Bearer $key")
        }
        if let ms = timeoutMs {
            reqMsg.Headers.TryAddWithoutValidation("X-SystemOne-Timeout-Ms", ms.ToString(CultureInfo.InvariantCulture))
        }
        reqMsg.Content = StringContent(requestJson, Encoding.UTF8, "application/json")
        return reqMsg
    }

    private func ResolveAbsoluteDeadline(options DecisionOptions, effectiveDeadline DateTimeOffset?) DateTimeOffset? {
        let now = DateTimeOffset.UtcNow
        var earliest DateTimeOffset? = effectiveDeadline
        if let t = options.Timeout && t != Timeout.InfiniteTimeSpan {
            let candidate = DeadlineTimer.SafeAdd(now, t)
            if let cur = earliest {
                if candidate < cur {
                    earliest = candidate
                }
            } else {
                earliest = candidate
            }
        }
        if let d = options.Deadline {
            if let cur = earliest {
                if d < cur {
                    earliest = d
                }
            } else {
                earliest = d
            }
        }
        return earliest
    }

    private func ComputeRemainingHeaderTimeoutMs(callDeadline DateTimeOffset?) int64? {
        if let deadline = callDeadline {
            let rem = deadline - DateTimeOffset.UtcNow
            if rem <= TimeSpan.Zero {
                throw DecisionDeadlineExceededException(
                    "Decision exceeded deadline ${deadline:O} before HTTP attempt",
                    nil,
                    deadline
                )
            }
            let ceilingMs = Math.Ceiling(rem.TotalMilliseconds)
            // Keep X-SystemOne-Timeout-Ms within TimeSpan.FromMilliseconds valid range.
            if ceilingMs >= 922337203685477.0 {
                return 922337203685477L
            }
            return Math.Max(1L, int64(ceilingMs))
        }
        return nil
    }

    private func WaitRetryBackoff(delayMs int32, callDeadline DateTimeOffset?, cancellationToken CancellationToken) {
        if let deadline = callDeadline {
            let remMs = (deadline - DateTimeOffset.UtcNow).TotalMilliseconds
            if remMs <= 0.0 || remMs <= float64(delayMs) {
                throw DecisionDeadlineExceededException(
                    "Decision exceeded deadline ${deadline:O} before retry",
                    nil,
                    deadline
                )
            }
        }
        if cancellationToken.WaitHandle.WaitOne(delayMs) {
            cancellationToken.ThrowIfCancellationRequested()
        }
        if let deadline = callDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during retry backoff",
                nil,
                deadline
            )
        }
    }

    private async func WaitRetryBackoffAsync(
        delayMs int32,
        callDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) {
        if let deadline = callDeadline {
            let remMs = (deadline - DateTimeOffset.UtcNow).TotalMilliseconds
            if remMs <= 0.0 || remMs <= float64(delayMs) {
                throw DecisionDeadlineExceededException(
                    "Decision exceeded deadline ${deadline:O} before retry",
                    nil,
                    deadline
                )
            }
        }
        await Task.Delay(delayMs, cancellationToken).ConfigureAwait(false)
        if let deadline = callDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during retry backoff",
                nil,
                deadline
            )
        }
    }

    private func ThrowIfUpstreamStructuredError(
        statusCode int32,
        respText string,
        fallbackMinLabelMass float64,
        callDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) {
        let (code, errMsg) = SystemOneHttpBackend.TryParseStructuredError(respText)
        if statusCode == 413 && code == "state_too_large" || code == "state_too_large" {
            let (ctxTok, reqTok, origStateTok, availStateTok) = SystemOneHttpBackend.TryParseStateTooLargeDetails(
                respText
            )
            throw StateTooLargeException(ctxTok, reqTok, origStateTok, availStateTok, errMsg)
        }
        if code == "low_label_mass" || (statusCode == 502 && errMsg == "Low label mass") {
            let (matched, questionId, observedMass, requiredMass) = SystemOneHttpBackend.TryParseLowLabelMassDetails(
                respText,
                fallbackMinLabelMass
            )
            if code == "low_label_mass" || matched {
                throw LowLabelMassException(questionId, observedMass, requiredMass)
            }
        }
        if statusCode == 504 && code == "deadline_exceeded" {
            let msg = if let m = errMsg && m.Length > 0 {
                m
            } else {
                "Upstream SystemOne decision exceeded deadline"
            }
            throw DecisionDeadlineExceededException(msg, nil, callDeadline)
        }
        if statusCode == 499 || code == "cancelled" {
            let msg = if let m = errMsg && m.Length > 0 {
                m
            } else {
                "Upstream SystemOne decision was cancelled"
            }
            throw OperationCanceledException(msg, cancellationToken)
        }
    }

    // Implements ILogitBackend by calling POST /v1/systemone and converting returned question
    // probabilities into log-probabilities matching each PlannedQuestionBranch's labels.
    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        let response = DecidePassthroughCore(request, batch.EffectiveDeadline, cancellationToken)
        return SystemOneHttpBackend.ConvertResponseToBatchScore(response, batch)
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        let response = await DecidePassthroughAsyncCore(
            request,
            batch.EffectiveDeadline,
            cancellationToken
        ).ConfigureAwait(false)
        return SystemOneHttpBackend.ConvertResponseToBatchScore(response, batch)
    }

    shared {
        // Normalizes a Windows named pipe identifier (accepting either a bare name or \\.\pipe\<name>).
        public func NormalizeLocalPipeName(rawPipeName string) string {
            if string.IsNullOrWhiteSpace(rawPipeName) {
                throw ArgumentException("Pipe name is required", "rawPipeName")
            }
            var name = rawPipeName.Trim()
            if name.StartsWith("\\\\.\\pipe\\", StringComparison.OrdinalIgnoreCase) {
                name = name[9 ..]
            } else if name.StartsWith("//./pipe/", StringComparison.OrdinalIgnoreCase) {
                name = name[9 ..]
            }
            if string.IsNullOrWhiteSpace(name) || name.StartsWith('\\') || name.EndsWith('\\') || name.StartsWith(
                '/'
            ) ||
                name.EndsWith('/') || name.Contains("..", StringComparison.Ordinal) {
                throw ArgumentException("Invalid named pipe name: '$rawPipeName'", "rawPipeName")
            }
            for i in 0 ... name.Length {
                let c = name[i]
                if int32(c) < 0x20 || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|' {
                    throw ArgumentException("Invalid character in named pipe name: '$rawPipeName'", "rawPipeName")
                }
            }
            return name
        }

        // Creates an HttpClient configured to connect over a local Unix domain socket.
        public func CreateUnixSocketHttpClient(socketPath string, timeoutSeconds int32 = 60) HttpClient {
            if string.IsNullOrWhiteSpace(socketPath) {
                throw ArgumentException("Socket path is required", "socketPath")
            }
            let fullPath = Path.GetFullPath(socketPath)
            let handler = SocketsHttpHandler()
            handler.ConnectCallback = (_, ct) -> ValueTask[Stream](ConnectUnixSocketStreamAsync(fullPath, ct))
            let client = HttpClient(handler)
            let timeoutSec = if timeoutSeconds > 0 {
                timeoutSeconds
            } else {
                60
            }
            client.Timeout = TimeSpan.FromSeconds(float64(timeoutSec))
            return client
        }

        // Creates an HttpClient configured to connect over a current-user Windows named pipe.
        public func CreateNamedPipeHttpClient(pipeName string, timeoutSeconds int32 = 60) HttpClient {
            let normalized = NormalizeLocalPipeName(pipeName)
            let handler = SocketsHttpHandler()
            handler.ConnectCallback = (_, ct) -> ValueTask[Stream](ConnectNamedPipeStreamAsync(normalized, ct))
            let client = HttpClient(handler)
            let timeoutSec = if timeoutSeconds > 0 {
                timeoutSeconds
            } else {
                60
            }
            client.Timeout = TimeSpan.FromSeconds(float64(timeoutSec))
            return client
        }

        // Creates a SystemOneHttpBackend connected to a local Unix domain socket (Linux/macOS)
        // or a current-user Windows named pipe (Windows).
        public func ForLocalSocket(
            socketPath string,
            apiKey string? = nil,
            timeoutSeconds int32 = 60,
            maxRetries int32 = 2,
            explicitConfiguration bool = false,
            defaultModel string? = nil,
            logger ICiderLogger? = nil
        ) SystemOneHttpBackend {
            if explicitConfiguration && !OperatingSystem.IsWindows() {
                if string.IsNullOrWhiteSpace(socketPath) || !Path.IsPathFullyQualified(socketPath) {
                    throw ArgumentException(
                        "Explicit configuration requires an absolute Unix domain socket path.",
                        "socketPath"
                    )
                }
            }
            let client = if OperatingSystem.IsWindows() {
                CreateNamedPipeHttpClient(socketPath, timeoutSeconds)
            } else {
                CreateUnixSocketHttpClient(socketPath, timeoutSeconds)
            }
            return SystemOneHttpBackend(
                client,
                "http://localhost/v1/systemone",
                apiKey,
                maxRetries,
                explicitConfiguration,
                defaultModel,
                logger
            )
        }

        private async func ConnectUnixSocketStreamAsync(fullPath string, ct CancellationToken) Stream {
            let sock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            try {
                await sock.ConnectAsync(UnixDomainSocketEndPoint(fullPath), ct).ConfigureAwait(false)
                return NetworkStream(sock, true)
            } catch (Exception) {
                sock.Dispose()
                rethrow
            }
        }

        private async func ConnectNamedPipeStreamAsync(pipeName string, ct CancellationToken) Stream {
            let pipe = NamedPipeClientStream(
                ".",
                pipeName,
                PipeDirection.InOut,
                PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly
            )
            try {
                await pipe.ConnectAsync(ct).ConfigureAwait(false)
                return pipe
            } catch (Exception) {
                pipe.Dispose()
                rethrow
            }
        }

        public func TryParseLowLabelMassDetails(respText string, fallbackMinLabelMass float64)(
            hasDetails bool,
            questionId string,
            observedMass float64,
            requiredMass float64
        ) {
            if string.IsNullOrWhiteSpace(respText) {
                return false, "", 0.0, fallbackMinLabelMass
            }
            try {
                using let doc = JsonDocument.Parse(respText)
                let root = doc.RootElement
                if root.ValueKind != JsonValueKind.Object {
                    return false, "", 0.0, fallbackMinLabelMass
                }
                var hasAny = false
                var qId = ""
                var obs = 0.0
                var req = fallbackMinLabelMass

                if root.TryGetProperty("question", out let qElem) && qElem.ValueKind == JsonValueKind.String {
                    qId = qElem.GetString() ?? ""
                    hasAny = true
                }
                if root.TryGetProperty("label_mass", out let lmElem) &&
                    lmElem.ValueKind == JsonValueKind.Number &&
                    lmElem.TryGetDouble(out let lmVal) && !Double.IsNaN(lmVal) && !Double.IsInfinity(lmVal) {
                    obs = lmVal
                    hasAny = true
                } else if root.TryGetProperty("observed_label_mass", out let olmElem) &&
                    olmElem.ValueKind == JsonValueKind.Number &&
                    olmElem.TryGetDouble(out let olmVal) && !Double.IsNaN(olmVal) && !Double.IsInfinity(olmVal) {
                    obs = olmVal
                    hasAny = true
                }
                if root.TryGetProperty("min_label_mass", out let mmElem) &&
                    mmElem.ValueKind == JsonValueKind.Number &&
                    mmElem.TryGetDouble(out let mmVal) && !Double.IsNaN(mmVal) && !Double.IsInfinity(mmVal) {
                    req = mmVal
                } else if root.TryGetProperty("required_label_mass", out let rmElem) &&
                    rmElem.ValueKind == JsonValueKind.Number &&
                    rmElem.TryGetDouble(out let rmVal) && !Double.IsNaN(rmVal) && !Double.IsInfinity(rmVal) {
                    req = rmVal
                }
                return hasAny, qId, obs, req
            } catch (JsonException) {
                return false, "", 0.0, fallbackMinLabelMass
            }
        }

        public func TryParseStateTooLargeDetails(respText string)(
            contextWindowTokens int32,
            requiredTokens int32,
            originalStateTokens int32,
            availableStateTokens int32
        ) {
            if string.IsNullOrWhiteSpace(respText) {
                return 0, 0, 0, 0
            }
            try {
                using let doc = JsonDocument.Parse(respText)
                let root = doc.RootElement
                if root.ValueKind != JsonValueKind.Object {
                    return 0, 0, 0, 0
                }
                var ctxTok = 0
                var reqTok = 0
                var origStateTok = 0
                var availStateTok = 0
                if root.TryGetProperty("context_window_tokens", out let cElem) &&
                    cElem.ValueKind == JsonValueKind.Number &&
                    cElem.TryGetInt32(out let cVal) {
                    ctxTok = cVal
                }
                if root.TryGetProperty("required_tokens", out let rElem) &&
                    rElem.ValueKind == JsonValueKind.Number &&
                    rElem.TryGetInt32(out let rVal) {
                    reqTok = rVal
                }
                if root.TryGetProperty("original_state_tokens", out let oElem) &&
                    oElem.ValueKind == JsonValueKind.Number &&
                    oElem.TryGetInt32(out let oVal) {
                    origStateTok = oVal
                }
                if root.TryGetProperty("available_state_tokens", out let aElem) &&
                    aElem.ValueKind == JsonValueKind.Number &&
                    aElem.TryGetInt32(out let aVal) {
                    availStateTok = aVal
                }
                return ctxTok, reqTok, origStateTok, availStateTok
            } catch (JsonException) {
                return 0, 0, 0, 0
            }
        }

        public func TryParseStructuredError(respText string)(code string?, message string?) {
            if string.IsNullOrWhiteSpace(respText) {
                return nil, nil
            }
            try {
                using let doc = JsonDocument.Parse(respText)
                let root = doc.RootElement
                if root.ValueKind != JsonValueKind.Object {
                    return nil, nil
                }
                var parsedCode string? = nil
                if root.TryGetProperty("code", out let codeElem) && codeElem.ValueKind == JsonValueKind.String {
                    parsedCode = codeElem.GetString()
                }
                var parsedMessage string? = nil
                if root.TryGetProperty("error", out let errElem) && errElem.ValueKind == JsonValueKind.String {
                    parsedMessage = errElem.GetString()
                }
                return parsedCode, parsedMessage
            } catch (JsonException) {
                return nil, nil
            }
        }

        public func ResolveConfiguredEndpoint(endpointUrl string?, explicitConfiguration bool) string {
            if explicitConfiguration {
                guard let raw = endpointUrl && !string.IsNullOrWhiteSpace(raw) else {
                    throw ArgumentException(
                        "Explicit configuration requires an explicit endpoint URL; default remote endpoint '${DefaultRemoteEndpointUrl}' is disabled.",
                        "endpointUrl"
                    )
                }
                let trimmed = raw.Trim()
                if !Uri.TryCreate(trimmed, UriKind.Absolute, out let parsedUri) ||
                    (parsedUri.Scheme != "http" && parsedUri.Scheme != "https") {
                    throw ArgumentException(
                        "Explicit configuration requires an absolute http:// or https:// endpoint URL (got '$trimmed').",
                        "endpointUrl"
                    )
                }
                return ResolveEndpointUrl(trimmed)
            }
            let effective = if let raw = endpointUrl && !string.IsNullOrWhiteSpace(raw) {
                raw.Trim()
            } else {
                DefaultRemoteEndpointUrl
            }
            return ResolveEndpointUrl(effective)
        }

        public func ResolveEndpointUrl(baseOrFullUrl string) string {
            let trimmed = baseOrFullUrl.TrimEnd('/')
            if trimmed.EndsWith("/v1/systemone") || trimmed.EndsWith("/v1/classifier") {
                return trimmed
            }
            if trimmed.EndsWith("/v1") {
                return trimmed + "/systemone"
            }
            return trimmed + "/v1/systemone"
        }

        public func IsRetryableStatusCode(statusCode int32) bool {
            return statusCode == 429 || statusCode == 529 || statusCode == 502 || statusCode == 503 || statusCode == 504
        }

        // Serializes a DecisionRequest into the official TypeSafe Jev /v1/systemone JSON wire format.
        public func SerializeSystemOneRequest(request DecisionRequest) string {
            PromptPlanner.ValidateRequest(request)

            let sb = StringBuilder(512)
            sb.Append("{\"model\":")
            sb.Append(CanonicalJson.EscapeString(request.Model))

            if request.State.Kind == StateKind.Messages {
                sb.Append(",\"messages\":[")
                for i in 0 ... request.State.Messages.Length {
                    if i > 0 {
                        sb.Append(',')
                    }
                    let msg = request.State.Messages[i]
                    sb.Append("{\"role\":")
                    sb.Append(CanonicalJson.EscapeString(msg.Role))
                    sb.Append(",\"content\":")
                    sb.Append(CanonicalJson.EscapeString(msg.Content))
                    sb.Append('}')
                }
                sb.Append(']')
            } else if request.State.Kind == StateKind.JsonText {
                sb.Append(",\"state\":")
                sb.Append(CanonicalJson.CanonicalizeJsonText(request.State.TextValue))
            } else {
                sb.Append(",\"state\":")
                sb.Append(CanonicalJson.EscapeString(request.State.TextValue))
            }

            sb.Append(",\"questions\":{")
            for i in 0 ... request.Questions.Length {
                if i > 0 {
                    sb.Append(',')
                }
                let nq = request.Questions[i]
                let q = nq.Definition
                sb.Append(CanonicalJson.EscapeString(nq.Id))
                sb.Append(":{")

                if q.Kind == QuestionKind.Choice {
                    sb.Append("\"type\":\"choice\",\"instructions\":")
                    sb.Append(CanonicalJson.EscapeString(q.Instructions))
                    sb.Append(",\"criteria\":{")
                    for j in 0 ... q.Choices.Length {
                        if j > 0 {
                            sb.Append(',')
                        }
                        let opt = q.Choices[j]
                        sb.Append(CanonicalJson.EscapeString(opt.Key))
                        sb.Append(':')
                        if let desc = opt.Description {
                            sb.Append(CanonicalJson.EscapeString(desc))
                        } else {
                            sb.Append("null")
                        }
                    }
                    sb.Append('}')
                } else if q.Kind == QuestionKind.Score {
                    sb.Append("\"type\":\"score\",\"instructions\":")
                    sb.Append(CanonicalJson.EscapeString(q.Instructions))
                    sb.Append(",\"criteria\":")
                    sb.Append(CanonicalJson.FormatStringArray(q.Rubric))
                } else {
                    sb.Append("\"type\":\"noul\",\"instructions\":")
                    sb.Append(CanonicalJson.EscapeString(q.Instructions))
                    sb.Append(",\"criteria\":")
                    let hasTrue = if let tc = q.TrueCriterion {
                        tc.Length > 0
                    } else {
                        false
                    }
                    let hasFalse = if let fc = q.FalseCriterion {
                        fc.Length > 0
                    } else {
                        false
                    }
                    if hasTrue || hasFalse {
                        sb.Append('{')
                        var wroteField = false
                        if let tc = q.TrueCriterion && tc.Length > 0 {
                            sb.Append("\"true\":")
                            sb.Append(CanonicalJson.EscapeString(tc))
                            wroteField = true
                        }
                        if let fc = q.FalseCriterion && fc.Length > 0 {
                            if wroteField {
                                sb.Append(',')
                            }
                            sb.Append("\"false\":")
                            sb.Append(CanonicalJson.EscapeString(fc))
                        }
                        sb.Append('}')
                    } else {
                        sb.Append("null")
                    }
                }

                sb.Append('}')
            }
            sb.Append('}')
            AppendNonDefaultRequestOptions(request.Options, sb)
            sb.Append('}')
            return sb.ToString()
        }

        private func AppendNonDefaultRequestOptions(opts DecisionOptions, sb StringBuilder) {
            if opts.Permutations != 1 {
                sb.Append(",\"permutations\":")
                sb.Append(opts.Permutations.ToString(CultureInfo.InvariantCulture))
            }
            if Math.Abs(opts.MinLabelMass - 0.10) > 1e-12 && !Double.IsNaN(opts.MinLabelMass) && !Double.IsInfinity(
                opts.MinLabelMass
            ) {
                sb.Append(",\"min_label_mass\":")
                sb.Append(opts.MinLabelMass.ToString("R", CultureInfo.InvariantCulture))
            }
            if opts.Policy != PromptPolicy.PromptStructureV1 {
                let policyWire = switch opts.Policy {
                    case PromptPolicy.StateFirstV1: "state_first_v1"
                    case PromptPolicy.Tev1: "tev1"
                    case PromptPolicy.Decider: "decider"
                    default: "v1"
                }
                sb.Append(",\"policy\":")
                sb.Append(CanonicalJson.EscapeString(policyWire))
            }
            if let layoutWire = opts.LayoutName && layoutWire.Length > 0 {
                sb.Append(",\"layout\":")
                sb.Append(CanonicalJson.EscapeString(layoutWire))
            }
            if let fn = opts.FenceNonce {
                let wireNonce = if fn.Length == 0 {
                    "none"
                } else {
                    fn
                }
                sb.Append(",\"fence_nonce\":")
                sb.Append(CanonicalJson.EscapeString(wireNonce))
            }
            if opts.NoulMode != NoulScoringMode.BinaryLabels {
                sb.Append(",\"noul_strategy\":\"rating_1_to_9\"")
            }
            if Math.Abs(opts.ChoiceTemperature - 1.0) > 1e-12 && !Double.IsNaN(opts.ChoiceTemperature) &&
                !Double
                .IsInfinity(opts.ChoiceTemperature) {
                sb.Append(",\"choice_temperature\":")
                sb.Append(opts.ChoiceTemperature.ToString("R", CultureInfo.InvariantCulture))
            }
            if Math.Abs(opts.ScoreTemperature - 1.0) > 1e-12 && !Double.IsNaN(opts.ScoreTemperature) &&
                !Double
                .IsInfinity(opts.ScoreTemperature) {
                sb.Append(",\"score_temperature\":")
                sb.Append(opts.ScoreTemperature.ToString("R", CultureInfo.InvariantCulture))
            }
            if Math.Abs(opts.NoulTemperature - 1.0) > 1e-12 && !Double.IsNaN(opts.NoulTemperature) &&
                !Double
                .IsInfinity(opts.NoulTemperature) {
                sb.Append(",\"noul_temperature\":")
                sb.Append(opts.NoulTemperature.ToString("R", CultureInfo.InvariantCulture))
            }
            if Math.Abs(opts.NoulLogitBias) > 1e-12 && !Double.IsNaN(opts.NoulLogitBias) && !Double.IsInfinity(
                opts.NoulLogitBias
            ) {
                sb.Append(",\"noul_logit_bias\":")
                sb.Append(opts.NoulLogitBias.ToString("R", CultureInfo.InvariantCulture))
            }
            if opts.ChoiceLabelBiases.Length > 0 {
                sb.Append(",\"choice_label_biases\":")
                AppendFloatArray(opts.ChoiceLabelBiases, sb)
            }
            if opts.ScoreLabelBiases.Length > 0 {
                sb.Append(",\"score_label_biases\":")
                AppendFloatArray(opts.ScoreLabelBiases, sb)
            }
            if opts.StateTruncation != StateTruncationPolicy.Reject {
                let truncWire = switch opts.StateTruncation {
                    case StateTruncationPolicy.KeepHeadAndTail: "keep_head_and_tail"
                    case StateTruncationPolicy.KeepHead: "keep_head"
                    case StateTruncationPolicy.KeepTail: "keep_tail"
                    default: "reject"
                }
                sb.Append(",\"state_truncation\":")
                sb.Append(CanonicalJson.EscapeString(truncWire))
            }
            if Math.Abs(opts.StateTruncationHeadRatio - 0.5) > 1e-12 && !Double.IsNaN(opts.StateTruncationHeadRatio) &&
                !Double
                .IsInfinity(opts.StateTruncationHeadRatio) {
                sb.Append(",\"state_truncation_head_ratio\":")
                sb.Append(opts.StateTruncationHeadRatio.ToString("R", CultureInfo.InvariantCulture))
            }
            if opts.StateTruncationMarker != "\n...[truncated]...\n" {
                sb.Append(",\"state_truncation_marker\":")
                sb.Append(CanonicalJson.EscapeString(opts.StateTruncationMarker))
            }
            if let maxCtx = opts.MaxContextTokens {
                sb.Append(",\"max_context_tokens\":")
                sb.Append(maxCtx.ToString(CultureInfo.InvariantCulture))
            }
            if opts.IncludeRawLogits {
                sb.Append(",\"include_raw_logits\":true")
            }
        }

        private func AppendFloatArray(values[]float64, sb StringBuilder) {
            sb.Append('[')
            for i in 0 ... values.Length {
                if i > 0 {
                    sb.Append(',')
                }
                let v = if Double.IsNaN(values[i]) || Double.IsInfinity(values[i]) {
                    0.0
                } else {
                    values[i]
                }
                sb.Append(v.ToString("R", CultureInfo.InvariantCulture))
            }
            sb.Append(']')
        }

        // Deserializes a TypeSafe Jev /v1/systemone JSON wire response into a DecisionResponse.
        public func ParseSystemOneResponse(jsonText string, request DecisionRequest) DecisionResponse {
            let (resp, _) = ParseSystemOneResponseWithMetadata(jsonText, request)
            return resp
        }

        // Deserializes a /v1/systemone JSON wire response and reports whether usage.cached_tokens was explicitly present.
        internal func ParseSystemOneResponseWithMetadata(jsonText string, request DecisionRequest)(
            response DecisionResponse,
            hasCachedTokensField bool
        ) {
            using let doc = JsonDocument.Parse(jsonText)
            let root = doc.RootElement

            var modelName = request.Model
            if root.TryGetProperty("model", out let modelElem) && modelElem.ValueKind == JsonValueKind.String {
                let m = modelElem.GetString() ?? ""
                if m.Length > 0 {
                    modelName = m
                }
            }

            var inputTokens = 0
            var outputTokens = 0
            var cachedTokens = 0
            var hasCachedTokensField = false
            if root.TryGetProperty("usage", out let usageElem) && usageElem.ValueKind == JsonValueKind.Object {
                if usageElem.TryGetProperty("input_tokens", out let inElem) && inElem.TryGetInt32(out let inTok) {
                    inputTokens = inTok
                }
                if usageElem.TryGetProperty("output_tokens", out let outElem) && outElem.TryGetInt32(out let outTok) {
                    outputTokens = outTok
                }
                if usageElem.TryGetProperty("cached_tokens", out let cacheElem) && cacheElem.TryGetInt32(
                    out let cacheTok
                ) {
                    cachedTokens = cacheTok
                    hasCachedTokensField = true
                }
            }

            if !root.TryGetProperty("answers", out let answersElem) || answersElem.ValueKind != JsonValueKind.Object {
                throw DecisionValidationException(502, "answers", "SystemOne response missing 'answers' object")
            }

            let qCount = request.Questions.Length
            let answerList = List[NamedAnswer]()
            let answerMap = map[string, Answer]{}
            var minObservedMass = 1.0

            if qCount > 0 {
                for i in 0 ... qCount {
                    let nq = request.Questions[i]
                    let q = nq.Definition
                    if !answersElem.TryGetProperty(nq.Id, out let ansElem) ||
                        ansElem.ValueKind != JsonValueKind
                        .Object {
                        throw DecisionValidationException(
                            502,
                            "answers.${nq.Id}",
                            "SystemOne response missing answer for question '${nq.Id}'"
                        )
                    }

                    let parsedAnswer = ParseSingleAnswer(ansElem, q)
                    if parsedAnswer.LabelMass < minObservedMass {
                        minObservedMass = parsedAnswer.LabelMass
                    }
                    answerList.Add(NamedAnswer(nq.Id, parsedAnswer))
                    answerMap[nq.Id] = parsedAnswer
                }
            } else {
                let fallbackQuestion = Question()
                for prop in answersElem.EnumerateObject() {
                    if prop.Value.ValueKind == JsonValueKind.Object {
                        let parsedAnswer = ParseSingleAnswer(prop.Value, fallbackQuestion)
                        if parsedAnswer.LabelMass < minObservedMass {
                            minObservedMass = parsedAnswer.LabelMass
                        }
                        answerList.Add(NamedAnswer(prop.Name, parsedAnswer))
                        answerMap[prop.Name] = parsedAnswer
                    }
                }
            }

            let namedAnswers = [answerList.Count]NamedAnswer
            for i in 0 ... answerList.Count {
                namedAnswers[i] = answerList[i]
            }

            let resp = DecisionResponse()
            resp.Model = modelName
            resp.Answers = namedAnswers
            resp.AnswerMap = answerMap
            resp.Usage = DecisionUsage(
                inputTokens,
                outputTokens,
                cachedTokens,
                Math.Max(1, namedAnswers.Length),
                minObservedMass
            )
            return resp, hasCachedTokensField
        }

        private func IsRatingDigit(key string) bool {
            if key.Length != 1 {
                return false
            }
            let ch = key[0]
            return ch >= '1' && ch <= '9'
        }

        // Converts a parsed DecisionResponse into a BatchScoreResult with log-probabilities matching branch.Labels.
        public func ConvertResponseToBatchScore(response DecisionResponse, batch PlannedPromptBatch) BatchScoreResult {
            let branchCount = batch.Branches.Length
            let branchResults = [branchCount]BranchLogitResult

            for bIdx in 0 ... branchCount {
                let branch = batch.Branches[bIdx]
                let labelCount = branch.Labels.Length
                let logits = [labelCount]float64
                var observedMass = 1.0

                if let ans = response.GetAnswer(branch.QuestionId) {
                    observedMass = ans.LabelMass
                    for i in 0 ... labelCount {
                        let semKey = branch.Labels[i].SemanticKey
                        var prob = 1e-12

                        if branch.Kind == QuestionKind.Choice {
                            if ans.ChoiceProbabilities.TryGetValue(semKey, out let cp) {
                                prob = cp
                            }
                        } else if branch.Kind == QuestionKind.Score {
                            if ans.ScoreProbabilities.TryGetValue(semKey, out let sp) {
                                prob = sp
                            }
                        } else {
                            if semKey == "true" {
                                prob = ans.NoulValue
                            } else if semKey == "false" {
                                prob = 1.0 - ans.NoulValue
                            } else if IsRatingDigit(semKey) {
                                // 9-point rubric: digit i represents truth level i/10.
                                // Invert the design mapping to recover the expected truth level r,
                                // then place mass on the digit nearest to r.
                                let r = ((ans.NoulValue - 0.01) / 0.98 * 0.80 + 0.1) * 10.0
                                let nearest = Math.Clamp(Math.Round(r), 1.0, 9.0)
                                let digit = int32(Math.Round(double(semKey[0] - '0')))
                                prob = if digit == int32(nearest) {
                                    1.0
                                } else {
                                    1e-12
                                }
                            }
                        }

                        logits[i] = Math.Log(Math.Max(prob, 1e-12))
                    }
                }

                let brRes = BranchLogitResult()
                brRes.QuestionId = branch.QuestionId
                brRes.PermutationIndex = branch.PermutationIndex
                brRes.LabelLogits = logits
                brRes.ObservedLabelMass = observedMass
                brRes.InputTokens = if bIdx == 0 {
                    response.Usage.InputTokens
                } else {
                    0
                }
                brRes.CachedTokens = if bIdx == 0 {
                    response.Usage.CachedTokens
                } else {
                    0
                }
                branchResults[bIdx] = brRes
            }

            let scoreRes = BatchScoreResult()
            scoreRes.ModelVersion = response.Model
            scoreRes.BranchResults = branchResults
            scoreRes.TotalInputTokens = response.Usage.InputTokens
            scoreRes.TotalCachedTokens = response.Usage.CachedTokens
            scoreRes.StateBudget = response.StateBudget
            return scoreRes
        }

        private func ParseSingleAnswer(ansElem JsonElement, q Question) Answer {
            var typeStr = ""
            if ansElem.TryGetProperty("type", out let typeElem) && typeElem.ValueKind == JsonValueKind.String {
                typeStr = typeElem.GetString() ?? ""
            }

            var labelMass = 1.0
            if ansElem.TryGetProperty("label_mass", out let massElem) && massElem.TryGetDouble(out let mVal) {
                labelMass = Math.Clamp(mVal, 0.0, 1.0)
            }

            var rawLogits map[string, float64]? = nil
            if ansElem.TryGetProperty("raw_logits", out let rawElem) && rawElem.ValueKind == JsonValueKind.Object {
                let rm = map[string, float64]{}
                for prop in rawElem.EnumerateObject() {
                    if prop.Value.TryGetDouble(out let rv) && !Double.IsNaN(rv) && !Double.IsInfinity(rv) {
                        rm[prop.Name] = rv
                    }
                }
                rawLogits = rm
            }

            let isChoice = typeStr == "choice" || (typeStr.Length == 0 && q.Kind == QuestionKind.Choice)
            let isScore = typeStr == "score" || (typeStr.Length == 0 && q.Kind == QuestionKind.Score)

            if isChoice {
                var selectedChoice = ""
                if ansElem.TryGetProperty("choice", out let chElem) {
                    if chElem.ValueKind == JsonValueKind.String {
                        selectedChoice = chElem.GetString() ?? ""
                    } else if chElem.ValueKind != JsonValueKind.Null {
                        throw DecisionValidationException(
                            502,
                            "answers",
                            "SystemOne upstream returned non-string choice value"
                        )
                    }
                }

                let probMap = map[string, float64]{}
                let orderList = List[string]()
                if ansElem.TryGetProperty("probabilities", out let probsElem) &&
                    probsElem.ValueKind == JsonValueKind
                    .Object {
                    for prop in probsElem.EnumerateObject() {
                        if prop.Value.TryGetDouble(out let pVal) {
                            probMap[prop.Name] = pVal
                            orderList.Add(prop.Name)
                        }
                    }
                }

                let optionCount = if q.Choices.Length > 0 {
                    q.Choices.Length
                } else {
                    orderList.Count
                }
                let orderKeys = [optionCount]string
                let probsArr = [optionCount]float64
                if q.Choices.Length > 0 {
                    for i in 0 ... q.Choices.Length {
                        let k = q.Choices[i].Key
                        orderKeys[i] = k
                        if probMap.TryGetValue(k, out let p) {
                            probsArr[i] = p
                        }
                    }
                } else {
                    for i in 0 ... orderList.Count {
                        let k = orderList[i]
                        orderKeys[i] = k
                        probsArr[i] = probMap[k]
                    }
                }

                let (winIdx, computedTopProb) = DecisionMath.TopProbability(probsArr)
                if selectedChoice.Length == 0 && orderKeys.Length > 0 {
                    selectedChoice = orderKeys[winIdx]
                } else if q.Choices.Length > 0 && selectedChoice.Length > 0 {
                    var isRequestedChoice = false
                    for i in 0 ... q.Choices.Length {
                        if q.Choices[i].Key == selectedChoice {
                            isRequestedChoice = true
                            break
                        }
                    }
                    if !isRequestedChoice {
                        throw DecisionValidationException(
                            502,
                            "answers",
                            "SystemOne upstream returned choice '$selectedChoice' which was not in the requested options"
                        )
                    }
                }

                var topProb = computedTopProb
                if ansElem.TryGetProperty("top_probability", out let topElem) && topElem.TryGetDouble(out let tpVal) &&
                    !Double.IsNaN(tpVal) && !Double.IsInfinity(tpVal) {
                    topProb = Math.Clamp(tpVal, 0.0, 1.0)
                }

                var conf = DecisionMath.ChoiceConfidence(topProb, optionCount)
                if ansElem.TryGetProperty("confidence", out let confElem) && confElem.TryGetDouble(out let cVal) &&
                    !Double.IsNaN(cVal) && !Double.IsInfinity(cVal) {
                    conf = Math.Clamp(cVal, 0.0, 1.0)
                }

                var entConf = DecisionMath.EntropyConfidence(probsArr)
                if ansElem.TryGetProperty("entropy_confidence", out let entElem) && entElem.TryGetDouble(
                    out let eVal
                ) &&
                    !Double.IsNaN(eVal) && !Double.IsInfinity(eVal) {
                    entConf = Math.Clamp(eVal, 0.0, 1.0)
                }

                let ans = Answer()
                ans.Kind = QuestionKind.Choice
                ans.SelectedChoice = selectedChoice
                ans.ChoiceProbabilities = probMap
                ans.ChoiceOrder = orderKeys
                ans.TopProbability = topProb
                ans.Confidence = conf
                ans.EntropyConfidence = entConf
                ans.LabelMass = labelMass
                ans.RawLogits = rawLogits
                return ans
            }

            if isScore {
                let probMap = map[string, float64]{}
                if ansElem.TryGetProperty("probabilities", out let probsElem) &&
                    probsElem.ValueKind == JsonValueKind
                    .Object {
                    for prop in probsElem.EnumerateObject() {
                        if prop.Value.TryGetDouble(out let pVal) {
                            probMap[prop.Name] = pVal
                        }
                    }
                }

                let legendMap = map[string, string]{}
                if ansElem.TryGetProperty("legend", out let legElem) && legElem.ValueKind == JsonValueKind.Object {
                    for prop in legElem.EnumerateObject() {
                        legendMap[prop.Name] = prop.Value.GetString() ?? ""
                    }
                } else {
                    for i in 0 ... q.Rubric.Length {
                        legendMap[i.ToString()] = q.Rubric[i]
                    }
                }

                let levelCount = if q.Rubric.Length > 0 {
                    q.Rubric.Length
                } else {
                    Math.Max(probMap.Count, legendMap.Count)
                }
                let probsArr = [levelCount]float64
                for i in 0 ... levelCount {
                    let key = i.ToString()
                    if probMap.TryGetValue(key, out let pVal) {
                        probsArr[i] = pVal
                    }
                }

                var scoreVal = DecisionMath.ExpectedScore(probsArr)
                if ansElem.TryGetProperty("score", out let scElem) && scElem.TryGetDouble(out let sVal) {
                    scoreVal = sVal
                }

                let (_, computedTopProb) = DecisionMath.TopProbability(probsArr)
                var topProb = computedTopProb
                if ansElem.TryGetProperty("top_probability", out let topElem) && topElem.TryGetDouble(out let tpVal) &&
                    !Double.IsNaN(tpVal) && !Double.IsInfinity(tpVal) {
                    topProb = Math.Clamp(tpVal, 0.0, 1.0)
                }

                var conf = DecisionMath.ScoreConfidence(probsArr)
                if ansElem.TryGetProperty("confidence", out let confElem) && confElem.TryGetDouble(out let cVal) &&
                    !Double.IsNaN(cVal) && !Double.IsInfinity(cVal) {
                    conf = Math.Clamp(cVal, 0.0, 1.0)
                }

                var entConf = DecisionMath.EntropyConfidence(probsArr)
                if ansElem.TryGetProperty("entropy_confidence", out let entElem) && entElem.TryGetDouble(
                    out let eVal
                ) &&
                    !Double.IsNaN(eVal) && !Double.IsInfinity(eVal) {
                    entConf = Math.Clamp(eVal, 0.0, 1.0)
                }

                let ans = Answer()
                ans.Kind = QuestionKind.Score
                ans.ScoreValue = scoreVal
                ans.ScoreProbabilities = probMap
                ans.ScoreLegend = legendMap
                ans.TopProbability = topProb
                ans.Confidence = conf
                ans.EntropyConfidence = entConf
                ans.LabelMass = labelMass
                ans.RawLogits = rawLogits
                return ans
            }

            // Noul
            var noulVal = 0.5
            if ansElem.TryGetProperty("noul", out let noulElem) && noulElem.TryGetDouble(out let nVal) {
                noulVal = Math.Clamp(nVal, 0.0, 1.0)
            }

            var topNoulProb = Math.Max(noulVal, 1.0 - noulVal)
            if ansElem.TryGetProperty("top_probability", out let topElem) && topElem.TryGetDouble(out let tpVal) &&
                !Double.IsNaN(tpVal) && !Double.IsInfinity(tpVal) {
                topNoulProb = Math.Clamp(tpVal, 0.0, 1.0)
            }

            var conf = DecisionMath.ChoiceConfidence(topNoulProb, 2)
            if ansElem.TryGetProperty("confidence", out let confElem) && confElem.TryGetDouble(out let cVal) &&
                !Double.IsNaN(cVal) && !Double.IsInfinity(cVal) {
                conf = Math.Clamp(cVal, 0.0, 1.0)
            }

            var entConf = DecisionMath.EntropyConfidence([]float64{noulVal, 1.0 - noulVal})
            if ansElem.TryGetProperty("entropy_confidence", out let entElem) && entElem.TryGetDouble(out let eVal) &&
                !Double.IsNaN(eVal) && !Double.IsInfinity(eVal) {
                entConf = Math.Clamp(eVal, 0.0, 1.0)
            }

            let ans = Answer()
            ans.Kind = QuestionKind.Noul
            ans.NoulValue = noulVal
            ans.TopProbability = topNoulProb
            ans.Confidence = conf
            ans.EntropyConfidence = entConf
            ans.LabelMass = labelMass
            ans.RawLogits = rawLogits
            return ans
        }
    }
}
