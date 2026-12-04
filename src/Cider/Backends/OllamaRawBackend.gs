package Cider

import System
import System.Collections.Generic
import System.IO
import System.Net.Http
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks

// HTTP logit backend that evaluates single-token prefill logprobs via Ollama's POST /api/generate
// endpoint with raw=true, stream=false, logprobs=true, and num_predict=1.
public class OllamaRawBackend : ILogitBackend {
    public const DefaultBaseUrl string = "http://127.0.0.1:11434"

    private let httpClient HttpClient
    public var BaseUrl string = "http://127.0.0.1:11434"
    public var TopLogprobs int32 = 20
    public var MaxConcurrency int32 = 4
    public var MaxRetries int32 = 2
    public var RetryBaseDelayMs int32 = 50
    public var MaxResponseBytes int64 = HttpResponseBody.DefaultMaxResponseBytes
    public let ExplicitConfiguration bool
    public var Logger ICiderLogger? = nil

    public init(
        baseUrl string? = nil,
        timeoutSeconds int32 = 60,
        topLogprobs int32 = 20,
        maxConcurrency int32 = 4,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        ExplicitConfiguration = explicitConfiguration
        Logger = logger
        let resolvedUrl = OllamaRawBackend.ResolveConfiguredBaseUrl(baseUrl, explicitConfiguration)
        let client = HttpClient()
        let timeoutSec = if timeoutSeconds > 0 {
            timeoutSeconds
        } else {
            60
        }
        client.Timeout = TimeSpan.FromSeconds(float64(timeoutSec))
        httpClient = client
        BaseUrl = resolvedUrl
        TopLogprobs = if topLogprobs > 0 {
            topLogprobs
        } else {
            20
        }
        MaxConcurrency = if maxConcurrency > 0 {
            maxConcurrency
        } else {
            1
        }
    }

    public init(
        client HttpClient,
        baseUrl string? = nil,
        topLogprobs int32 = 20,
        maxConcurrency int32 = 4,
        explicitConfiguration bool = false,
        logger ICiderLogger? = nil
    ) {
        ExplicitConfiguration = explicitConfiguration
        Logger = logger
        httpClient = client
        BaseUrl = OllamaRawBackend.ResolveConfiguredBaseUrl(baseUrl, explicitConfiguration)
        TopLogprobs = if topLogprobs > 0 {
            topLogprobs
        } else {
            20
        }
        MaxConcurrency = if maxConcurrency > 0 {
            maxConcurrency
        } else {
            1
        }
    }

    public func Name() string -> "ollama-raw"

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return ScoreBatch(batch, request, CancellationToken.None)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateExplicitRuntimeConfiguration(request)
        let modelName = if request.Model.Length > 0 {
            request.Model
        } else {
            batch.Model
        }
        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult

        if branchCount == 0 {
            let emptyRes = BatchScoreResult()
            emptyRes.ModelVersion = modelName
            emptyRes.BranchResults = results
            return emptyRes
        }

        // Evaluate branch 0 first to warm Ollama's KV prefix cache on pure-attention Qwen3 models.
        let (firstResult, firstModel) = EvaluateBranch(
            batch.Branches[0],
            modelName,
            batch.EffectiveDeadline,
            cancellationToken
        )
        results[0] = firstResult

        if branchCount > 1 {
            if MaxConcurrency <= 1 {
                for bIdx in 1 ... branchCount {
                    cancellationToken.ThrowIfCancellationRequested()
                    let (branchRes, _) = EvaluateBranch(
                        batch.Branches[bIdx],
                        modelName,
                        batch.EffectiveDeadline,
                        cancellationToken
                    )
                    results[bIdx] = branchRes
                }
            } else {
                let maxConc = MaxConcurrency
                var waveStart = 1
                while waveStart < branchCount {
                    cancellationToken.ThrowIfCancellationRequested()
                    let waveEnd = Math.Min(waveStart + maxConc, branchCount)
                    if waveEnd - waveStart == 1 {
                        let idx = waveStart
                        let (branchRes, _) = EvaluateBranch(
                            batch.Branches[idx],
                            modelName,
                            batch.EffectiveDeadline,
                            cancellationToken
                        )
                        results[idx] = branchRes
                    } else {
                        let waveCount = waveEnd - waveStart
                        let tasks = [waveCount]Task[(BranchLogitResult, string)]
                        for offset in 0 ... waveCount {
                            let idx = waveStart + offset
                            tasks[offset] = Task.Run(
                                () -> EvaluateBranch(
                                    batch.Branches[idx],
                                    modelName,
                                    batch.EffectiveDeadline,
                                    cancellationToken
                                )
                            )
                        }
                        Task.WhenAll(tasks).GetAwaiter().GetResult()
                        for offset in 0 ... waveCount {
                            let (branchRes, _) = tasks[offset].GetAwaiter().GetResult()
                            results[waveStart + offset] = branchRes
                        }
                    }
                    waveStart = waveEnd
                }
            }
        }

        var totalInput = 0
        var totalCached = 0
        for i in 0 ... branchCount {
            totalInput = totalInput + results[i].InputTokens
            totalCached = totalCached + results[i].CachedTokens
        }

        let batchRes = BatchScoreResult()
        batchRes.ModelVersion = if firstModel.Length > 0 {
            firstModel
        } else {
            modelName
        }
        batchRes.BranchResults = results
        batchRes.TotalInputTokens = totalInput
        batchRes.TotalCachedTokens = totalCached
        return batchRes
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateExplicitRuntimeConfiguration(request)
        let modelName = if request.Model.Length > 0 {
            request.Model
        } else {
            batch.Model
        }
        let branchCount = batch.Branches.Length
        let results = [branchCount]BranchLogitResult

        if branchCount == 0 {
            let emptyRes = BatchScoreResult()
            emptyRes.ModelVersion = modelName
            emptyRes.BranchResults = results
            return emptyRes
        }

        // Evaluate branch 0 first to warm Ollama's KV prefix cache on pure-attention Qwen3 models.
        let (firstResult, firstModel) = await EvaluateBranchAsync(
            batch.Branches[0],
            modelName,
            batch.EffectiveDeadline,
            cancellationToken
        ).ConfigureAwait(false)
        results[0] = firstResult

        if branchCount > 1 {
            if MaxConcurrency <= 1 {
                for bIdx in 1 ... branchCount {
                    cancellationToken.ThrowIfCancellationRequested()
                    let (branchRes, _) = await EvaluateBranchAsync(
                        batch.Branches[bIdx],
                        modelName,
                        batch.EffectiveDeadline,
                        cancellationToken
                    ).ConfigureAwait(false)
                    results[bIdx] = branchRes
                }
            } else {
                let maxConc = MaxConcurrency
                var waveStart = 1
                while waveStart < branchCount {
                    cancellationToken.ThrowIfCancellationRequested()
                    let waveEnd = Math.Min(waveStart + maxConc, branchCount)
                    if waveEnd - waveStart == 1 {
                        let idx = waveStart
                        let (branchRes, _) = await EvaluateBranchAsync(
                            batch.Branches[idx],
                            modelName,
                            batch.EffectiveDeadline,
                            cancellationToken
                        ).ConfigureAwait(false)
                        results[idx] = branchRes
                    } else {
                        let waveCount = waveEnd - waveStart
                        let tasks = [waveCount]Task[(BranchLogitResult, string)]
                        for offset in 0 ... waveCount {
                            let idx = waveStart + offset
                            tasks[offset] = EvaluateBranchAsync(
                                batch.Branches[idx],
                                modelName,
                                batch.EffectiveDeadline,
                                cancellationToken
                            )
                        }
                        let waveResults = await Task.WhenAll(tasks).ConfigureAwait(false)
                        for offset in 0 ... waveCount {
                            let (branchRes, _) = waveResults[offset]
                            results[waveStart + offset] = branchRes
                        }
                    }
                    waveStart = waveEnd
                }
            }
        }

        var totalInput = 0
        var totalCached = 0
        for i in 0 ... branchCount {
            totalInput = totalInput + results[i].InputTokens
            totalCached = totalCached + results[i].CachedTokens
        }

        let batchRes = BatchScoreResult()
        batchRes.ModelVersion = if firstModel.Length > 0 {
            firstModel
        } else {
            modelName
        }
        batchRes.BranchResults = results
        batchRes.TotalInputTokens = totalInput
        batchRes.TotalCachedTokens = totalCached
        return batchRes
    }

    private func ValidateExplicitRuntimeConfiguration(request DecisionRequest) {
        if !ExplicitConfiguration {
            return
        }
        OllamaRawBackend.ResolveConfiguredBaseUrl(BaseUrl, true)
        if !request.HasExplicitModel || string.IsNullOrWhiteSpace(request.Model) {
            CiderLogger.SafeLog(
                Logger,
                CiderLogLevel.Error,
                "Cider.OllamaRawBackend",
                "Rejected decision request: explicit configuration requires an explicit model"
            )
            throw DecisionValidationException(
                400,
                "model",
                "Explicit configuration requires an explicit model on DecisionRequest; default 'jev-latest' is disabled."
            )
        }
    }

    private func EvaluateBranch(
        branch PlannedQuestionBranch,
        modelName string,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    )(result BranchLogitResult, modelVersion string) {
        let url = BaseUrl.TrimEnd('/') + "/api/generate"
        let topK = if TopLogprobs > 0 {
            TopLogprobs
        } else {
            20
        }
        let requestJson = OllamaRawBackend.BuildGenerateRequestJson(modelName, branch.FullPrompt, topK)
        let maxAttempts = Math.Max(1, MaxRetries + 1)

        for attempt in 0 ... maxAttempts {
            cancellationToken.ThrowIfCancellationRequested()
            using let reqMsg = HttpRequestMessage(HttpMethod.Post, url)
            reqMsg.Content = StringContent(requestJson, Encoding.UTF8, "application/json")

            using let response = httpClient.Send(reqMsg, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            let statusCode = int32(response.StatusCode)
            let respText = HttpResponseBody.ReadBoundedUtf8(response.Content, MaxResponseBytes, cancellationToken)

            if statusCode >= 200 && statusCode < 300 {
                return OllamaRawBackend.ParseGenerateResponse(respText, branch)
            }

            let canRetry = attempt +
                1 < maxAttempts &&
                (statusCode == 429 || statusCode == 529 || statusCode == 502 || statusCode == 503 || statusCode == 504)
            if canRetry {
                let delayMs = Math.Max(1, RetryBaseDelayMs) * (1 << attempt)
                CiderLogger.SafeLog(
                    Logger,
                    CiderLogLevel.Warning,
                    "Cider.OllamaRawBackend",
                    "HTTP $statusCode from $url on attempt ${attempt + 1}/$maxAttempts; retrying after ${delayMs}ms"
                )
                WaitRetryBackoff(delayMs, effectiveDeadline, cancellationToken)
            } else {
                CiderLogger.SafeLog(
                    Logger,
                    CiderLogLevel.Error,
                    "Cider.OllamaRawBackend",
                    "HTTP $statusCode from $url after attempt ${attempt + 1}/$maxAttempts"
                )
                throw HttpRequestException("Ollama /api/generate returned HTTP $statusCode: $respText")
            }
        }

        throw HttpRequestException("Ollama /api/generate failed after $maxAttempts attempts")
    }

    private async func EvaluateBranchAsync(
        branch PlannedQuestionBranch,
        modelName string,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    )(result BranchLogitResult, modelVersion string) {
        let url = BaseUrl.TrimEnd('/') + "/api/generate"
        let topK = if TopLogprobs > 0 {
            TopLogprobs
        } else {
            20
        }
        let requestJson = OllamaRawBackend.BuildGenerateRequestJson(modelName, branch.FullPrompt, topK)
        let maxAttempts = Math.Max(1, MaxRetries + 1)

        for attempt in 0 ... maxAttempts {
            cancellationToken.ThrowIfCancellationRequested()
            using let reqMsg = HttpRequestMessage(HttpMethod.Post, url)
            reqMsg.Content = StringContent(requestJson, Encoding.UTF8, "application/json")

            using let response = await httpClient.SendAsync(reqMsg, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false)
            let statusCode = int32(response.StatusCode)
            let respText = await HttpResponseBody.ReadBoundedUtf8Async(response.Content, MaxResponseBytes, cancellationToken).ConfigureAwait(false)

            if statusCode >= 200 && statusCode < 300 {
                return OllamaRawBackend.ParseGenerateResponse(respText, branch)
            }

            let canRetry = attempt +
                1 < maxAttempts &&
                (statusCode == 429 || statusCode == 529 || statusCode == 502 || statusCode == 503 || statusCode == 504)
            if canRetry {
                let delayMs = Math.Max(1, RetryBaseDelayMs) * (1 << attempt)
                CiderLogger.SafeLog(
                    Logger,
                    CiderLogLevel.Warning,
                    "Cider.OllamaRawBackend",
                    "HTTP $statusCode from $url on attempt ${attempt + 1}/$maxAttempts; retrying after ${delayMs}ms"
                )
                await WaitRetryBackoffAsync(delayMs, effectiveDeadline, cancellationToken).ConfigureAwait(false)
            } else {
                CiderLogger.SafeLog(
                    Logger,
                    CiderLogLevel.Error,
                    "Cider.OllamaRawBackend",
                    "HTTP $statusCode from $url after attempt ${attempt + 1}/$maxAttempts"
                )
                throw HttpRequestException("Ollama /api/generate returned HTTP $statusCode: $respText")
            }
        }

        throw HttpRequestException("Ollama /api/generate failed after $maxAttempts attempts")
    }

    private func WaitRetryBackoff(
        delayMs int32,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        if let deadline = effectiveDeadline {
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
        if let deadline = effectiveDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during retry backoff",
                nil,
                deadline
            )
        }
    }

    private async func WaitRetryBackoffAsync(
        delayMs int32,
        effectiveDeadline DateTimeOffset?,
        cancellationToken CancellationToken
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        if let deadline = effectiveDeadline {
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
        if let deadline = effectiveDeadline && DateTimeOffset.UtcNow >= deadline {
            throw DecisionDeadlineExceededException(
                "Decision exceeded deadline ${deadline:O} during retry backoff",
                nil,
                deadline
            )
        }
    }

    shared {
        public func ResolveConfiguredBaseUrl(baseUrl string?, explicitConfiguration bool) string {
            if explicitConfiguration {
                guard let raw = baseUrl && !string.IsNullOrWhiteSpace(raw) else {
                    throw ArgumentException(
                        "Explicit configuration requires an explicit Ollama baseUrl; default '${DefaultBaseUrl}' is disabled.",
                        "baseUrl"
                    )
                }
                let trimmed = raw.Trim()
                if !Uri.TryCreate(trimmed, UriKind.Absolute, out let parsedUri) ||
                    (parsedUri.Scheme != "http" && parsedUri.Scheme != "https") {
                    throw ArgumentException(
                        "Explicit configuration requires an absolute http:// or https:// baseUrl (got '$trimmed').",
                        "baseUrl"
                    )
                }
                return trimmed
            }
            if let raw = baseUrl && !string.IsNullOrWhiteSpace(raw) {
                return raw.Trim()
            }
            return DefaultBaseUrl
        }

        public func BuildGenerateRequestJson(model string, prompt string, topLogprobs int32 = 20) string {
            let topK = if topLogprobs > 0 {
                topLogprobs
            } else {
                20
            }
            let sb = StringBuilder(prompt.Length + 160)
            sb.Append("{\"model\":")
            sb.Append(CanonicalJson.EscapeString(model))
            sb.Append(",\"raw\":true,\"stream\":false,\"logprobs\":true,\"top_logprobs\":")
            sb.Append(topK.ToString())
            sb.Append(",\"options\":{\"num_predict\":1,\"temperature\":0},\"prompt\":")
            sb.Append(CanonicalJson.EscapeString(prompt))
            sb.Append('}')
            return sb.ToString()
        }

        public func ParseGenerateResponse(jsonText string, branch PlannedQuestionBranch)(
            result BranchLogitResult,
            modelVersion string
        ) {
            using let doc = JsonDocument.Parse(jsonText)
            let root = doc.RootElement

            var resolvedModel = ""
            if root.TryGetProperty("model", out let modelElem) && modelElem.ValueKind == JsonValueKind.String {
                resolvedModel = modelElem.GetString() ?? ""
            }

            var inputTokens = 0
            if root.TryGetProperty("prompt_eval_count", out let evalElem) && evalElem.TryGetInt32(out let inTok) {
                inputTokens = inTok
            }

            var cachedTokens = 0
            if root.TryGetProperty("prompt_eval_cached_count", out let cacheElem) && cacheElem.TryGetInt32(
                out let cacheTok
            ) {
                cachedTokens = cacheTok
            }

            let exactMap = map[string, float64]{}
            let trimmedMap = map[string, float64]{}
            var minObservedLogprob = 0.0
            var hasAnyLogprob = false
            var totalTopMass = 0.0

            if root.TryGetProperty("logprobs", out let logprobsArr) && logprobsArr.ValueKind == JsonValueKind.Array {
                for firstPos in logprobsArr.EnumerateArray() {
                    if firstPos.ValueKind == JsonValueKind.Object {
                        if firstPos.TryGetProperty("top_logprobs", out let topArr) &&
                            topArr.ValueKind == JsonValueKind
                            .Array {
                            for entry in topArr.EnumerateArray() {
                                if entry.ValueKind == JsonValueKind.Object {
                                    if entry.TryGetProperty("token", out let tokElem) && entry.TryGetProperty(
                                        "logprob",
                                        out let lpElem
                                    ) {
                                        let tok = tokElem.GetString() ?? ""
                                        if lpElem.TryGetDouble(out let lp) {
                                            if !hasAnyLogprob || lp < minObservedLogprob {
                                                minObservedLogprob = lp
                                                hasAnyLogprob = true
                                            }
                                            totalTopMass = totalTopMass + Math.Exp(lp)

                                            if !exactMap.TryGetValue(tok, out let prevExact) || lp > prevExact {
                                                exactMap[tok] = lp
                                            }

                                            let trimmed = tok.TrimStart()
                                            if trimmed.Length > 0 && trimmed != tok {
                                                if !trimmedMap.TryGetValue(trimmed, out let prevTrim) || lp > prevTrim {
                                                    trimmedMap[trimmed] = lp
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Fallback if top_logprobs was omitted but top-1 token/logprob are present on logprobs[0]
                        if !hasAnyLogprob {
                            if firstPos.TryGetProperty("token", out let tokElem) && firstPos.TryGetProperty(
                                "logprob",
                                out let lpElem
                            ) {
                                let tok = tokElem.GetString() ?? ""
                                if lpElem.TryGetDouble(out let lp) {
                                    minObservedLogprob = lp
                                    hasAnyLogprob = true
                                    totalTopMass = Math.Exp(lp)
                                    exactMap[tok] = lp
                                    let trimmed = tok.TrimStart()
                                    if trimmed.Length > 0 && trimmed != tok {
                                        trimmedMap[trimmed] = lp
                                    }
                                }
                            }
                        }
                    }
                    break
                }
            }

            let fallbackLogit = if hasAnyLogprob {
                minObservedLogprob - 10.0
            } else {
                -25.0
            }
            let labelCount = branch.Labels.Length
            let labelLogits = [labelCount]float64
            var matchedLabelMass = 0.0

            for i in 0 ... labelCount {
                let targetToken = branch.Labels[i].LabelToken
                if exactMap.TryGetValue(targetToken, out let exactLp) {
                    labelLogits[i] = exactLp
                    matchedLabelMass = matchedLabelMass + Math.Exp(exactLp)
                } else if trimmedMap.TryGetValue(targetToken, out let trimmedLp) {
                    labelLogits[i] = trimmedLp
                    matchedLabelMass = matchedLabelMass + Math.Exp(trimmedLp)
                } else {
                    labelLogits[i] = fallbackLogit
                }
            }

            let observedMass = if hasAnyLogprob {
                Math.Clamp(matchedLabelMass, 0.0, 1.0)
            } else {
                0.0
            }

            let res = BranchLogitResult()
            res.QuestionId = branch.QuestionId
            res.PermutationIndex = branch.PermutationIndex
            res.LabelLogits = labelLogits
            res.ObservedLabelMass = observedMass
            res.InputTokens = inputTokens
            res.CachedTokens = cachedTokens
            return res, resolvedModel
        }
    }
}
