package Cider.Server

import Cider
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.IO.Pipes
import System.Net
import System.Net.Sockets
import System.Security.Cryptography
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks

// Structured HTTP response returned by async SystemOneServer handlers.
public data class RawHttpResponse(StatusCode int32, Headers map[string, string], ResponseBody string)

// Lightweight, Jev-compatible HTTP server exposing POST /v1/systemone, POST /v1/classifier,
// POST /v1/embeddings, GET /v1/models, and GET /health over loopback TCP, user-only local sockets
// (Unix domain socket or Windows named pipe), or direct in-memory invocation.
public class SystemOneServer : IDisposable {
    public var Client DecisionClient
    public var ServedModelId string = "jev-1.13.0"
    // Optional dedicated embedding backend (e.g. LlamaEmbedder from --embedding-gguf).
    // When nil, POST /v1/embeddings delegates to Client.Backend if it implements IEmbeddingBackend.
    public var EmbeddingBackend IEmbeddingBackend? = nil
    // Optional served model identifier reported for /v1/embeddings (defaults to ServedModelId).
    public var EmbeddingModelId string? = nil
    public var EnforceModelId bool = false
    public var ApiKey string? = nil
    public var MaxInflight int32 = 8
    public var MaxRequestBodyBytes int64 = 1048576L
    public var MaxHeaderBytes int32 = LocalSocketHttpTransport.DefaultMaxHeaderBytes
    // Finite deadline applied while reading incoming HTTP request headers and body over local IPC
    // (or loopback TCP body reads) so stalled connections release their MaxInflight admission slots.
    public var RequestReadTimeout TimeSpan = LocalSocketHttpTransport.DefaultRequestReadTimeout
    // Per-server default cryptographic fence nonce applied when Client.DefaultOptions.FenceNonce is nil.
    public var DefaultFenceNonce string = CanonicalJson.GenerateFenceNonce()
    // Optional default deadline applied to incoming decision requests when no shorter per-request header is sent.
    public var DefaultRequestTimeout TimeSpan? = nil

    private var currentInflight int32 = 0
    // Bounds the number of accepted connections dispatched to worker tasks at the accept boundary,
    // so a connection flood cannot accumulate unbounded queued tasks before MaxInflight admission
    // rejects them. The effective cap tracks MaxInflight plus a small backlog for in-flight
    // transitions; excess connections are rejected at the accept boundary instead of dispatched.
    private var currentDispatched int64 = 0L
    private const DispatchBacklog int32 = 16
    private var listener HttpListener? = nil
    private var boundUnixSocket BoundUnixSocket? = nil
    private var pendingPipe NamedPipeServerStream? = nil
    private var boundSocketPath string? = nil
    private var isSocketTransportRunning bool = false
    private var cts CancellationTokenSource? = nil
    private var acceptLoopTask Task? = nil
    private var boundPort int32 = 0
    private var disposed bool = false

    public init(client DecisionClient, servedModelId string = "jev-1.13.0") {
        Client = client
        ServedModelId = servedModelId
    }

    public init() {
        let backend = DeterministicLogitBackend()
        Client = DecisionClient(backend, "jev-1.13.0")
        ServedModelId = "jev-1.13.0"
    }

    public prop Port int32 -> boundPort

    public prop SocketPath string? -> boundSocketPath

    public prop BaseUrl string -> if boundPort > 0 {
        "http://127.0.0.1:$boundPort"
    } else if let sp = boundSocketPath {
        if OperatingSystem.IsWindows() {
            "pipe://$sp"
        } else {
            "unix://$sp"
        }
    } else {
        ""
    }

    public prop IsRunning bool -> if let l = listener {
        l.IsListening
    } else {
        isSocketTransportRunning
    }

    public prop CurrentInflight int32 -> Volatile.Read(in currentInflight)
    internal prop CurrentDispatched int64 -> Volatile.Read(in currentDispatched)

    // Starts a background HttpListener on http://127.0.0.1:<port>/ (pass port = 0 for an ephemeral port).
    public func Start(port int32 = 0) int32 {
        Stop()

        var targetPort = port
        if targetPort <= 0 {
            targetPort = AllocateLoopbackPort()
        }

        let httpListener = HttpListener()
        httpListener.Prefixes.Add("http://127.0.0.1:$targetPort/")
        httpListener.Start()

        let tokenSource = CancellationTokenSource()
        listener = httpListener
        cts = tokenSource
        boundPort = targetPort
        acceptLoopTask = Task.Run(() -> RunAcceptLoop(httpListener, tokenSource.Token))
        return targetPort
    }

    // Starts a background user-only local-socket listener (Unix domain socket with 0600 mode on
    // Linux/macOS, or CurrentUserOnly NamedPipeServerStream on Windows).
    public func StartSocket(socketPath string) string {
        Stop()

        if string.IsNullOrWhiteSpace(socketPath) {
            throw ArgumentException("Socket path is required", "socketPath")
        }

        let tokenSource = CancellationTokenSource()
        if OperatingSystem.IsWindows() {
            let pipeName = LocalSocketHttpTransport.NormalizeWindowsPipeName(socketPath)
            let initialPipe = CreateNamedPipeInstance(pipeName)
            pendingPipe = initialPipe
            cts = tokenSource
            boundSocketPath = pipeName
            isSocketTransportRunning = true
            acceptLoopTask = Task.Run(() -> RunNamedPipeAcceptLoopAsync(pipeName, initialPipe, tokenSource.Token))
            return pipeName
        }

        let fullPath = Path.GetFullPath(socketPath.Trim())
        let ownedSock = LocalSocketHttpTransport.BindUnixSocketWithOwnership(fullPath)
        boundUnixSocket = ownedSock
        cts = tokenSource
        boundSocketPath = ownedSock.FullPath
        isSocketTransportRunning = true
        acceptLoopTask = Task.Run(() -> RunUnixSocketAcceptLoopAsync(ownedSock.Socket, tokenSource.Token))
        return ownedSock.FullPath
    }

    // Stops the active HTTP or local-socket listener and removes any owned Unix socket file cleanly.
    public func Stop() {
        isSocketTransportRunning = false

        if let tokenSource = cts {
            try {
                tokenSource.Cancel()
            } catch (Exception) { }
            try {
                tokenSource.Dispose()
            } catch (Exception) { }
            cts = nil
        }

        if let httpListener = listener {
            try {
                if httpListener.IsListening {
                    httpListener.Stop()
                }
            } catch (Exception) { }
            try {
                httpListener.Close()
            } catch (Exception) { }
            listener = nil
        }

        if let owned = boundUnixSocket {
            boundUnixSocket = nil
            owned.CloseAndCleanup()
        }

        if let pipe = pendingPipe {
            try {
                pipe.Dispose()
            } catch (Exception) { }
            pendingPipe = nil
        }

        boundPort = 0
        boundSocketPath = nil
        acceptLoopTask = nil
    }

    public func Dispose() {
        if !disposed {
            disposed = true
            Stop()
        }
    }

    // Processes an HTTP request directly in memory (used by both the live HttpListener loop and unit tests).
    public func HandleRawRequest(method string, path string, authHeader string? = nil, requestBody string = "")(
        statusCode int32,
        headers map[string, string],
        responseBody string
    ) {
        return HandleRawRequest(method, path, authHeader, requestBody, CancellationToken.None, nil)
    }

    // Processes an HTTP request directly in memory with cancellation and optional per-request timeout.
    public func HandleRawRequest(
        method string,
        path string,
        authHeader string?,
        requestBody string,
        cancellationToken CancellationToken,
        requestTimeout TimeSpan? = nil
    )(statusCode int32, headers map[string, string], responseBody string) {
        let headers = map[string, string]{"Content-Type": "application/json"}

        // 1. Optional constant-time Bearer API key authentication check
        if !SystemOneServer.IsAuthorizedBearerHeader(authHeader, ApiKey) {
            return 401, headers, "{\"error\": \"Unauthorized\"}"
        }

        // 2. Bounded concurrency admission control (HTTP 529)
        let inflight = Interlocked.Increment(ref currentInflight)
        try {
            if inflight > MaxInflight {
                headers["Retry-After"] = "1"
                return 529, headers, "{\"error\": \"Server overloaded\"}"
            }

            let maxBytes = if MaxRequestBodyBytes > 0L {
                MaxRequestBodyBytes
            } else {
                1048576L
            }
            if int64(Encoding.UTF8.GetByteCount(requestBody)) > maxBytes {
                return 413, headers, "{\"error\":\"Request payload too large\"}"
            }

            return DispatchAdmittedRequest(method, path, requestBody, headers, cancellationToken, requestTimeout)
        } finally {
            Interlocked.Decrement(ref currentInflight)
        }
    }

    // Processes an HTTP request directly in memory asynchronously with cancellation and optional timeout.
    public async func HandleRawRequestAsync(
        method string,
        path string,
        authHeader string? = nil,
        requestBody string = "",
        cancellationToken CancellationToken = default(CancellationToken),
        requestTimeout TimeSpan? = nil
    ) RawHttpResponse {
        let headers = map[string, string]{"Content-Type": "application/json"}

        if !SystemOneServer.IsAuthorizedBearerHeader(authHeader, ApiKey) {
            return RawHttpResponse(401, headers, "{\"error\": \"Unauthorized\"}")
        }

        let inflight = Interlocked.Increment(ref currentInflight)
        try {
            if inflight > MaxInflight {
                headers["Retry-After"] = "1"
                return RawHttpResponse(529, headers, "{\"error\": \"Server overloaded\"}")
            }

            let maxBytes = if MaxRequestBodyBytes > 0L {
                MaxRequestBodyBytes
            } else {
                1048576L
            }
            if int64(Encoding.UTF8.GetByteCount(requestBody)) > maxBytes {
                return RawHttpResponse(413, headers, "{\"error\":\"Request payload too large\"}")
            }

            return await DispatchAdmittedRequestAsync(
                method,
                path,
                requestBody,
                headers,
                cancellationToken,
                requestTimeout
            ).ConfigureAwait(false)
        } finally {
            Interlocked.Decrement(ref currentInflight)
        }
    }

    private func DispatchAdmittedRequest(
        method string,
        path string,
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    )(statusCode int32, respHeaders map[string, string], responseBody string) {
        let normMethod = NormalizeMethod(method)
        let normPath = NormalizePath(path)

        if normPath == "/health" {
            if normMethod != "GET" {
                return 405, headers, "{\"error\":\"Method not allowed\"}"
            }
            return 200, headers, SystemOneServer.FormatHealthJson(ServedModelId)
        }

        if normPath == "/v1/models" {
            if normMethod != "GET" {
                return 405, headers, "{\"error\":\"Method not allowed\"}"
            }
            return 200, headers, SystemOneServer.FormatModelsJson(ServedModelId, EmbeddingModelId)
        }

        if normPath == "/v1/systemone" || normPath == "/v1/classifier" {
            if normMethod != "POST" {
                return 405, headers, "{\"error\":\"Method not allowed\"}"
            }
            return HandleDecisionPost(requestBody, headers, cancellationToken, requestTimeout)
        }

        if normPath == "/v1/embeddings" {
            if normMethod != "POST" {
                return 405, headers, "{\"error\":\"Method not allowed\"}"
            }
            return HandleEmbeddingsPost(requestBody, headers, cancellationToken, requestTimeout)
        }

        return 404, headers, "{\"error\":\"Not found\"}"
    }

    private async func DispatchAdmittedRequestAsync(
        method string,
        path string,
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    ) RawHttpResponse {
        let normMethod = NormalizeMethod(method)
        let normPath = NormalizePath(path)

        if normPath == "/health" {
            if normMethod != "GET" {
                return RawHttpResponse(405, headers, "{\"error\":\"Method not allowed\"}")
            }
            return RawHttpResponse(200, headers, SystemOneServer.FormatHealthJson(ServedModelId))
        }

        if normPath == "/v1/models" {
            if normMethod != "GET" {
                return RawHttpResponse(405, headers, "{\"error\":\"Method not allowed\"}")
            }
            return RawHttpResponse(200, headers, SystemOneServer.FormatModelsJson(ServedModelId, EmbeddingModelId))
        }

        if normPath == "/v1/systemone" || normPath == "/v1/classifier" {
            if normMethod != "POST" {
                return RawHttpResponse(405, headers, "{\"error\":\"Method not allowed\"}")
            }
            return await HandleDecisionPostAsync(
                requestBody,
                headers,
                cancellationToken,
                requestTimeout
            ).ConfigureAwait(false)
        }

        if normPath == "/v1/embeddings" {
            if normMethod != "POST" {
                return RawHttpResponse(405, headers, "{\"error\":\"Method not allowed\"}")
            }
            return await HandleEmbeddingsPostAsync(
                requestBody,
                headers,
                cancellationToken,
                requestTimeout
            ).ConfigureAwait(false)
        }

        return RawHttpResponse(404, headers, "{\"error\":\"Not found\"}")
    }

    private func ApplyEffectiveTimeout(req DecisionRequest, requestTimeout TimeSpan?) {
        var effective TimeSpan? = if let cur = req.Options.Timeout && cur != Timeout.InfiniteTimeSpan {
            cur
        } else {
            nil
        }
        if let defTimeout = DefaultRequestTimeout && defTimeout != Timeout.InfiniteTimeSpan {
            if let cur = effective {
                if defTimeout < cur {
                    effective = defTimeout
                }
            } else {
                effective = defTimeout
            }
        }
        if let reqTimeout = requestTimeout && reqTimeout != Timeout.InfiniteTimeSpan {
            if let cur = effective {
                if reqTimeout < cur {
                    effective = reqTimeout
                }
            } else {
                effective = reqTimeout
            }
        }
        req.Options.Timeout = effective
    }

    private func ResolveEmbeddingBackend() IEmbeddingBackend? {
        if let explicitBackend = EmbeddingBackend {
            return explicitBackend
        }
        if Client.Backend is IEmbeddingBackend emb {
            return emb
        }
        return nil
    }

    private func ResolveEffectiveEmbeddingTimeout(requestTimeout TimeSpan?, bodyTimeout TimeSpan?) TimeSpan? {
        var effective TimeSpan? = nil
        if let defTimeout = DefaultRequestTimeout && defTimeout != Timeout.InfiniteTimeSpan {
            effective = defTimeout
        }
        if let reqTimeout = requestTimeout && reqTimeout != Timeout.InfiniteTimeSpan {
            if let cur = effective {
                if reqTimeout < cur {
                    effective = reqTimeout
                }
            } else {
                effective = reqTimeout
            }
        }
        if let bTimeout = bodyTimeout && bTimeout != Timeout.InfiniteTimeSpan {
            if let cur = effective {
                if bTimeout < cur {
                    effective = bTimeout
                }
            } else {
                effective = bTimeout
            }
        }
        return effective
    }

    private func EffectiveEmbeddingModelId() string {
        if let embModel = EmbeddingModelId && embModel.Length > 0 {
            return embModel
        }
        return ServedModelId
    }

    private func HandleEmbeddingsPost(
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    )(statusCode int32, respHeaders map[string, string], responseBody string) {
        let effectiveModel = EffectiveEmbeddingModelId()
        let (parseStatus, parseErrorJson, inputs, embOptions, bodyTimeout) = SystemOneServer.TryParseEmbeddingRequest(
            requestBody,
            effectiveModel,
            EnforceModelId
        )
        if parseStatus != 200 || inputs == nil || embOptions == nil {
            return parseStatus, headers, parseErrorJson
        }

        guard let embBackend = ResolveEmbeddingBackend() else {
            return 501,
            headers,
            "{\"error\":\"Active backend does not support embeddings\",\"code\":\"not_implemented\"}"
        }

        let effectiveTimeout = ResolveEffectiveEmbeddingTimeout(requestTimeout, bodyTimeout)
        if let t = effectiveTimeout && t <= TimeSpan.Zero {
            return 504, headers, "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
        }

        var timeoutCts CancellationTokenSource? = nil
        var linkedCts CancellationTokenSource? = nil
        let execToken = if let t = effectiveTimeout {
            let tCts = CancellationTokenSource(t)
            let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, tCts.Token)
            timeoutCts = tCts
            linkedCts = lCts
            lCts.Token
        } else {
            cancellationToken
        }

        try {
            let result = embBackend.Embed(inputs, embOptions, execToken)
            if cancellationToken.IsCancellationRequested {
                return 499, headers, "{\"error\":\"Embedding request cancelled\",\"code\":\"cancelled\"}"
            }
            if let tCts = timeoutCts && tCts.IsCancellationRequested {
                return 504,
                headers,
                "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
            }
            let json = SystemOneServer.FormatEmbeddingResponseJson(result, effectiveModel)
            return 200, headers, json
        } catch (ex StateTooLargeException) {
            return 413, headers, SystemOneServer.FormatStateTooLargeJson(ex)
        } catch (ex DecisionDeadlineExceededException) {
            return 504, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) +
                ",\"code\":\"deadline_exceeded\"}"
        } catch (OperationCanceledException) {
            if !cancellationToken.IsCancellationRequested {
                if let tCts = timeoutCts && tCts.IsCancellationRequested {
                    return 504,
                    headers,
                    "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
                }
            }
            return 499, headers, "{\"error\":\"Embedding request cancelled\",\"code\":\"cancelled\"}"
        } catch (ex DecisionValidationException) {
            let status = if ex.StatusCode >= 400 && ex.StatusCode < 600 {
                ex.StatusCode
            } else {
                422
            }
            return status, headers, SystemOneServer.FormatValidationExceptionJson(ex)
        } catch (ex NotSupportedException) {
            return 501, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) +
                ",\"code\":\"not_implemented\"}"
        } catch (ex Exception) {
            return 500, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + "}"
        } finally {
            linkedCts?.Dispose()
            timeoutCts?.Dispose()
        }
    }

    private async func HandleEmbeddingsPostAsync(
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    ) RawHttpResponse {
        let effectiveModel = EffectiveEmbeddingModelId()
        let (parseStatus, parseErrorJson, inputs, embOptions, bodyTimeout) = SystemOneServer.TryParseEmbeddingRequest(
            requestBody,
            effectiveModel,
            EnforceModelId
        )
        if parseStatus != 200 || inputs == nil || embOptions == nil {
            return RawHttpResponse(parseStatus, headers, parseErrorJson)
        }

        guard let embBackend = ResolveEmbeddingBackend() else {
            return RawHttpResponse(
                501,
                headers,
                "{\"error\":\"Active backend does not support embeddings\",\"code\":\"not_implemented\"}"
            )
        }

        let effectiveTimeout = ResolveEffectiveEmbeddingTimeout(requestTimeout, bodyTimeout)
        if let t = effectiveTimeout && t <= TimeSpan.Zero {
            return RawHttpResponse(
                504,
                headers,
                "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
            )
        }

        var timeoutCts CancellationTokenSource? = nil
        var linkedCts CancellationTokenSource? = nil
        let execToken = if let t = effectiveTimeout {
            let tCts = CancellationTokenSource(t)
            let lCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, tCts.Token)
            timeoutCts = tCts
            linkedCts = lCts
            lCts.Token
        } else {
            cancellationToken
        }

        try {
            try {
                let result = await embBackend.EmbedAsync(inputs, embOptions, execToken).ConfigureAwait(false)
                if cancellationToken.IsCancellationRequested {
                    return RawHttpResponse(
                        499,
                        headers,
                        "{\"error\":\"Embedding request cancelled\",\"code\":\"cancelled\"}"
                    )
                }
                if let tCts = timeoutCts && tCts.IsCancellationRequested {
                    return RawHttpResponse(
                        504,
                        headers,
                        "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
                    )
                }
                let json = SystemOneServer.FormatEmbeddingResponseJson(result, effectiveModel)
                return RawHttpResponse(200, headers, json)
            } catch (ex StateTooLargeException) {
                return RawHttpResponse(413, headers, SystemOneServer.FormatStateTooLargeJson(ex))
            } catch (ex DecisionDeadlineExceededException) {
                return RawHttpResponse(
                    504,
                    headers,
                    "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + ",\"code\":\"deadline_exceeded\"}"
                )
            } catch (OperationCanceledException) {
                if !cancellationToken.IsCancellationRequested {
                    if let tCts = timeoutCts && tCts.IsCancellationRequested {
                        return RawHttpResponse(
                            504,
                            headers,
                            "{\"error\":\"Embedding request deadline exceeded\",\"code\":\"deadline_exceeded\"}"
                        )
                    }
                }
                return RawHttpResponse(
                    499,
                    headers,
                    "{\"error\":\"Embedding request cancelled\",\"code\":\"cancelled\"}"
                )
            } catch (ex DecisionValidationException) {
                let status = if ex.StatusCode >= 400 && ex.StatusCode < 600 {
                    ex.StatusCode
                } else {
                    422
                }
                return RawHttpResponse(status, headers, SystemOneServer.FormatValidationExceptionJson(ex))
            } catch (ex NotSupportedException) {
                return RawHttpResponse(
                    501,
                    headers,
                    "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + ",\"code\":\"not_implemented\"}"
                )
            } catch (ex Exception) {
                return RawHttpResponse(500, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + "}")
            }
        } finally {
            linkedCts?.Dispose()
            timeoutCts?.Dispose()
        }
    }

    private func HandleDecisionPost(
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    )(statusCode int32, respHeaders map[string, string], responseBody string) {
        let (parseStatus, parseErrorJson, decisionReq) = SystemOneServer.TryParseDecisionRequest(
            requestBody,
            ServedModelId,
            EnforceModelId,
            Client.DefaultOptions,
            DefaultFenceNonce
        )
        if parseStatus != 200 || decisionReq == nil {
            return parseStatus, headers, parseErrorJson
        }

        let req = decisionReq
        ApplyEffectiveTimeout(req, requestTimeout)
        try {
            let decisionResp = Client.Decide(req, cancellationToken)
            PopulateDiagnosticHeaders(headers, decisionResp)

            let effectiveModel = if ServedModelId.Length > 0 {
                ServedModelId
            } else {
                decisionResp.Model
            }
            let json = SystemOneServer.FormatDecisionResponseJson(decisionResp, effectiveModel)
            return 200, headers, json
        } catch (ex StateTooLargeException) {
            return 413, headers, SystemOneServer.FormatStateTooLargeJson(ex)
        } catch (ex DecisionDeadlineExceededException) {
            return 504, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) +
                ",\"code\":\"deadline_exceeded\"}"
        } catch (OperationCanceledException) {
            return 499, headers, "{\"error\":\"Decision cancelled\",\"code\":\"cancelled\"}"
        } catch (ex DecisionValidationException) {
            let status = if ex.StatusCode >= 400 && ex.StatusCode < 600 {
                ex.StatusCode
            } else {
                422
            }
            return status, headers, SystemOneServer.FormatValidationExceptionJson(ex)
        } catch (ex NotSupportedException) {
            return 422, headers, SystemOneServer.FormatDetailErrorJson([]string{"body"}, ex.Message)
        } catch (ex LowLabelMassException) {
            return 502, headers, SystemOneServer.FormatLowLabelMassJson(ex)
        } catch (ex Exception) {
            return 500, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + "}"
        }
    }

    private async func HandleDecisionPostAsync(
        requestBody string,
        headers map[string, string],
        cancellationToken CancellationToken,
        requestTimeout TimeSpan?
    ) RawHttpResponse {
        let (parseStatus, parseErrorJson, decisionReq) = SystemOneServer.TryParseDecisionRequest(
            requestBody,
            ServedModelId,
            EnforceModelId,
            Client.DefaultOptions,
            DefaultFenceNonce
        )
        if parseStatus != 200 || decisionReq == nil {
            return RawHttpResponse(parseStatus, headers, parseErrorJson)
        }

        let req = decisionReq
        ApplyEffectiveTimeout(req, requestTimeout)
        try {
            let decisionResp = await Client.DecideAsync(req, cancellationToken).ConfigureAwait(false)
            PopulateDiagnosticHeaders(headers, decisionResp)

            let effectiveModel = if ServedModelId.Length > 0 {
                ServedModelId
            } else {
                decisionResp.Model
            }
            let json = SystemOneServer.FormatDecisionResponseJson(decisionResp, effectiveModel)
            return RawHttpResponse(200, headers, json)
        } catch (ex StateTooLargeException) {
            return RawHttpResponse(413, headers, SystemOneServer.FormatStateTooLargeJson(ex))
        } catch (ex DecisionDeadlineExceededException) {
            return RawHttpResponse(
                504,
                headers,
                "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + ",\"code\":\"deadline_exceeded\"}"
            )
        } catch (OperationCanceledException) {
            return RawHttpResponse(499, headers, "{\"error\":\"Decision cancelled\",\"code\":\"cancelled\"}")
        } catch (ex DecisionValidationException) {
            let status = if ex.StatusCode >= 400 && ex.StatusCode < 600 {
                ex.StatusCode
            } else {
                422
            }
            return RawHttpResponse(status, headers, SystemOneServer.FormatValidationExceptionJson(ex))
        } catch (ex NotSupportedException) {
            return RawHttpResponse(422, headers, SystemOneServer.FormatDetailErrorJson([]string{"body"}, ex.Message))
        } catch (ex LowLabelMassException) {
            return RawHttpResponse(502, headers, SystemOneServer.FormatLowLabelMassJson(ex))
        } catch (ex Exception) {
            return RawHttpResponse(500, headers, "{\"error\":" + CanonicalJson.EscapeString(ex.Message) + "}")
        }
    }

    private func PopulateDiagnosticHeaders(headers map[string, string], decisionResp DecisionResponse) {
        headers["x-systemone-label-mass"] = decisionResp
            .Usage
            .MinObservedLabelMass
            .ToString("F4", CultureInfo.InvariantCulture)
        headers["x-systemone-branches"] = decisionResp.Usage.Branches.ToString(CultureInfo.InvariantCulture)
        headers["x-systemone-cached-tokens"] = decisionResp.Usage.CachedTokens.ToString(CultureInfo.InvariantCulture)
        headers["x-systemone-state-tokens-used"] = decisionResp
            .StateBudget
            .StateTokensUsed
            .ToString(CultureInfo.InvariantCulture)
        headers["x-systemone-state-tokens-dropped"] = decisionResp
            .StateBudget
            .StateTokensDropped
            .ToString(CultureInfo.InvariantCulture)
        headers["x-systemone-state-truncated"] = if decisionResp.StateBudget.StateTruncated {
            "true"
        } else {
            "false"
        }
        headers["x-systemone-state-truncation-policy"] = FormatStateTruncationPolicyHeader(
            decisionResp.StateBudget.Policy
        )
        if decisionResp.StateBudget.ContextWindowTokens > 0 {
            headers["x-systemone-context-window-tokens"] = decisionResp
                .StateBudget
                .ContextWindowTokens
                .ToString(CultureInfo.InvariantCulture)
        }
    }

    private func FormatStateTruncationPolicyHeader(policy StateTruncationPolicy) string -> switch policy {
        case StateTruncationPolicy.KeepHeadAndTail: "keep_head_and_tail"
        case StateTruncationPolicy.KeepHead: "keep_head"
        case StateTruncationPolicy.KeepTail: "keep_tail"
        default: "reject"
    }

    private func CreateNamedPipeInstance(pipeName string) NamedPipeServerStream {
        return NamedPipeServerStream(
            pipeName,
            PipeDirection.InOut,
            NamedPipeServerStream.MaxAllowedServerInstances,
            PipeTransmissionMode.Byte,
            PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly
        )
    }

    // Atomically reserves a dispatch slot for an accepted connection. Returns false (and leaves the
    // counter unchanged) once MaxInflight + DispatchBacklog connections are already in flight, so the
    // accept boundary can reject the excess instead of queueing unbounded work.
    internal func TryAcquireDispatchSlot() bool {
        let dispatched = Interlocked.Increment(ref currentDispatched)
        let effectiveMaxInflight = if MaxInflight > 0 {
            int64(MaxInflight)
        } else {
            0L
        }
        let dispatchCap = effectiveMaxInflight + int64(DispatchBacklog)
        if dispatched > dispatchCap {
            Interlocked.Decrement(ref currentDispatched)
            return false
        }
        return true
    }

    internal func ReleaseDispatchSlot() {
        Interlocked.Decrement(ref currentDispatched)
    }

    private async func RunUnixSocketAcceptLoopAsync(serverSocket Socket, cancellationToken CancellationToken) {
        while !cancellationToken.IsCancellationRequested {
            try {
                let clientSocket = await serverSocket.AcceptAsync(cancellationToken).ConfigureAwait(false)
                if !TryAcquireDispatchSlot() {
                    // Dispatch backlog exhausted: reject the excess connection instead of queueing it.
                    try {
                        clientSocket.Dispose()
                    } catch (Exception) { }
                    continue
                }
                try {
                    Task.Run(() -> ProcessUnixClientSocketDispatchedAsync(clientSocket, cancellationToken))
                } catch (Exception) {
                    ReleaseDispatchSlot()
                    try {
                        clientSocket.Dispose()
                    } catch (Exception) { }
                }
            } catch (OperationCanceledException) {
                break
            } catch (ObjectDisposedException) {
                break
            } catch (SocketException) {
                if cancellationToken.IsCancellationRequested {
                    break
                }
            } catch (Exception) {
                if cancellationToken.IsCancellationRequested {
                    break
                }
            }
        }
    }

    private async func ProcessUnixClientSocketDispatchedAsync(clientSocket Socket, serverToken CancellationToken) {
        try {
            await ProcessUnixClientSocketAsync(clientSocket, serverToken).ConfigureAwait(false)
        } finally {
            ReleaseDispatchSlot()
        }
    }

    private async func ProcessUnixClientSocketAsync(clientSocket Socket, serverToken CancellationToken) {
        using let sock = clientSocket
        using let netStream = NetworkStream(sock, false)
        await ProcessStreamConnectionAsync(netStream, serverToken).ConfigureAwait(false)
        try {
            sock.Shutdown(SocketShutdown.Send)
        } catch (Exception) { }
        // Drain any small unread bytes already queued by the peer (e.g. after early 413/431/529 rejection)
        // so closing the Unix stream socket delivers clean EOF instead of ECONNRESET on the peer's read.
        try {
            let drainBuf = [1024]uint8
            var drained = 0
            while drained < 65536 && sock.Available > 0 {
                let n = sock.Receive(drainBuf, 0, drainBuf.Length, SocketFlags.None)
                if n <= 0 {
                    break
                }
                drained = drained + n
            }
        } catch (Exception) { }
    }

    private async func RunNamedPipeAcceptLoopAsync(
        pipeName string,
        initialPipe NamedPipeServerStream,
        cancellationToken CancellationToken
    ) {
        var currentPipe NamedPipeServerStream? = initialPipe
        while !cancellationToken.IsCancellationRequested {
            let pipe = currentPipe ?? CreateNamedPipeInstance(pipeName)
            pendingPipe = pipe
            currentPipe = nil
            try {
                await pipe.WaitForConnectionAsync(cancellationToken).ConfigureAwait(false)
                pendingPipe = nil
                if !TryAcquireDispatchSlot() {
                    // Dispatch backlog exhausted: reject the excess connection instead of queueing it.
                    try {
                        pipe.Dispose()
                    } catch (Exception) { }
                    continue
                }
                try {
                    Task.Run(() -> ProcessNamedPipeClientDispatchedAsync(pipe, cancellationToken))
                } catch (Exception) {
                    ReleaseDispatchSlot()
                    try {
                        pipe.Dispose()
                    } catch (Exception) { }
                }
            } catch (OperationCanceledException) {
                try {
                    pipe.Dispose()
                } catch (Exception) { }
                break
            } catch (ObjectDisposedException) {
                break
            } catch (IOException) {
                try {
                    pipe.Dispose()
                } catch (Exception) { }
                if cancellationToken.IsCancellationRequested {
                    break
                }
            } catch (Exception) {
                try {
                    pipe.Dispose()
                } catch (Exception) { }
                if cancellationToken.IsCancellationRequested {
                    break
                }
            }
        }
    }

    private async func ProcessNamedPipeClientDispatchedAsync(pipe NamedPipeServerStream, serverToken CancellationToken) {
        try {
            await ProcessNamedPipeClientAsync(pipe, serverToken).ConfigureAwait(false)
        } finally {
            ReleaseDispatchSlot()
        }
    }

    private async func ProcessNamedPipeClientAsync(pipe NamedPipeServerStream, serverToken CancellationToken) {
        using let p = pipe
        await ProcessStreamConnectionAsync(p, serverToken).ConfigureAwait(false)
    }

    private func ResolveEffectiveReadTimeout() TimeSpan {
        var readTimeout = if RequestReadTimeout > TimeSpan.Zero && RequestReadTimeout != Timeout.InfiniteTimeSpan {
            RequestReadTimeout
        } else {
            LocalSocketHttpTransport.DefaultRequestReadTimeout
        }
        if let defTimeout = DefaultRequestTimeout &&
            defTimeout > TimeSpan.Zero &&
            defTimeout != Timeout.InfiniteTimeSpan &&
            defTimeout < readTimeout {
            readTimeout = defTimeout
        }
        return readTimeout
    }

    private async func WriteStreamResponseBoundedAsync(
        stream Stream,
        statusCode int32,
        headers map[string, string],
        body string,
        serverToken CancellationToken,
        timeout TimeSpan
    ) {
        using let writeCts = CancellationTokenSource.CreateLinkedTokenSource(serverToken)
        writeCts.CancelAfter(timeout)
        await LocalSocketHttpTransport.WriteHttpResponseAsync(stream, statusCode, headers, body, writeCts.Token)
            .ConfigureAwait(false)
    }

    // Serves one bounded HTTP/1.1 request over a local IPC stream (Unix socket or Windows named pipe).
    internal async func ProcessStreamConnectionAsync(stream Stream, serverToken CancellationToken) {
        let inflight = Interlocked.Increment(ref currentInflight)
        try {
            let headers = map[string, string]{"Content-Type": "application/json"}
            let maxBytes = if MaxRequestBodyBytes > 0L {
                MaxRequestBodyBytes
            } else {
                1048576L
            }
            let effectiveReadTimeout = ResolveEffectiveReadTimeout()

            if inflight > MaxInflight {
                headers["Retry-After"] = "1"
                await WriteStreamResponseBoundedAsync(
                    stream,
                    529,
                    headers,
                    "{\"error\": \"Server overloaded\"}",
                    serverToken,
                    effectiveReadTimeout
                ).ConfigureAwait(false)
                return
            }

            var readRes StreamHttpReadResult
            {
                using let readCts = CancellationTokenSource.CreateLinkedTokenSource(serverToken)
                readCts.CancelAfter(effectiveReadTimeout)
                try {
                    readRes = await LocalSocketHttpTransport.TryReadHttpRequestAsync(
                        stream,
                        maxBytes,
                        MaxHeaderBytes,
                        readCts.Token
                    )
                        .ConfigureAwait(false)
                } catch (OperationCanceledException) {
                    if !serverToken.IsCancellationRequested {
                        let shortWriteTimeout = if effectiveReadTimeout < TimeSpan.FromMilliseconds(500.0) {
                            effectiveReadTimeout
                        } else {
                            TimeSpan.FromMilliseconds(500.0)
                        }
                        try {
                            await WriteStreamResponseBoundedAsync(
                                stream,
                                408,
                                headers,
                                "{\"error\":\"Request read timed out\",\"code\":\"request_timeout\"}",
                                serverToken,
                                shortWriteTimeout
                            ).ConfigureAwait(false)
                        } catch (Exception) { }
                    }
                    return
                }
            }

            if readRes.IsEof {
                return
            }
            if readRes.ErrorStatusCode != 0 {
                await WriteStreamResponseBoundedAsync(
                    stream,
                    readRes.ErrorStatusCode,
                    headers,
                    readRes.ErrorBody,
                    serverToken,
                    effectiveReadTimeout
                ).ConfigureAwait(false)
                return
            }

            if !SystemOneServer.IsAuthorizedBearerHeader(readRes.AuthorizationHeader, ApiKey) {
                await WriteStreamResponseBoundedAsync(
                    stream,
                    401,
                    headers,
                    "{\"error\": \"Unauthorized\"}",
                    serverToken,
                    effectiveReadTimeout
                ).ConfigureAwait(false)
                return
            }

            let (timeoutValid, requestTimeout, timeoutErrorJson) = TryParseTimeoutHeader(readRes.TimeoutHeader)
            if !timeoutValid {
                await WriteStreamResponseBoundedAsync(
                    stream,
                    400,
                    headers,
                    timeoutErrorJson,
                    serverToken,
                    effectiveReadTimeout
                ).ConfigureAwait(false)
                return
            }

            let httpResult = await DispatchAdmittedRequestAsync(
                readRes.Method,
                readRes.Path,
                readRes.Body,
                headers,
                serverToken,
                requestTimeout
            ).ConfigureAwait(false)
            await WriteStreamResponseBoundedAsync(
                stream,
                httpResult.StatusCode,
                httpResult.Headers,
                httpResult.ResponseBody,
                serverToken,
                effectiveReadTimeout
            ).ConfigureAwait(false)
        } catch (Exception) {
            // Connection closed, timed out, or broken peer; nothing further to write.

        } finally {
            Interlocked.Decrement(ref currentInflight)
        }
    }

    private func RunAcceptLoop(httpListener HttpListener, cancellationToken CancellationToken) {
        while !cancellationToken.IsCancellationRequested && httpListener.IsListening {
            try {
                let ctx = httpListener.GetContext()
                if !TryAcquireDispatchSlot() {
                    // Dispatch backlog exhausted: reject the excess connection instead of queueing it.
                    try {
                        ctx.Response.StatusCode = 503
                        ctx.Response.Close()
                    } catch (Exception) { }
                    continue
                }
                try {
                    Task.Run(() -> ProcessHttpContextDispatchedAsync(ctx, cancellationToken))
                } catch (Exception) {
                    ReleaseDispatchSlot()
                    try {
                        ctx.Response.StatusCode = 503
                        ctx.Response.Close()
                    } catch (Exception) { }
                }
            } catch (HttpListenerException) {
                break
            } catch (ObjectDisposedException) {
                break
            } catch (Exception) {
                if !httpListener.IsListening || cancellationToken.IsCancellationRequested {
                    break
                }
            }
        }
    }

    private func TryParseTimeoutHeader(rawHeader string?)(isValid bool, timeout TimeSpan?, errorJson string) {
        return SystemOneServer.TryParseTimeoutHeaderValue(rawHeader)
    }

    private async func ProcessHttpContextDispatchedAsync(ctx HttpListenerContext, serverToken CancellationToken) {
        try {
            await ProcessHttpContextAsync(ctx, serverToken).ConfigureAwait(false)
        } finally {
            ReleaseDispatchSlot()
        }
    }

    private async func ProcessHttpContextAsync(ctx HttpListenerContext, serverToken CancellationToken) {
        let inflight = Interlocked.Increment(ref currentInflight)
        try {
            let headers = map[string, string]{"Content-Type": "application/json"}

            if inflight > MaxInflight {
                headers["Retry-After"] = "1"
                WriteHttpResponse(ctx.Response, 529, headers, "{\"error\": \"Server overloaded\"}")
                return
            }

            let req = ctx.Request
            let method = req.HttpMethod ?? "GET"
            let rawPath = if let u = req.Url {
                u.AbsolutePath
            } else {
                "/"
            }
            let authHeader = req.Headers["Authorization"]

            if !SystemOneServer.IsAuthorizedBearerHeader(authHeader, ApiKey) {
                WriteHttpResponse(ctx.Response, 401, headers, "{\"error\": \"Unauthorized\"}")
                return
            }

            let (timeoutValid, requestTimeout, timeoutErrorJson) = TryParseTimeoutHeader(
                req.Headers["X-SystemOne-Timeout-Ms"]
            )
            if !timeoutValid {
                WriteHttpResponse(ctx.Response, 400, headers, timeoutErrorJson)
                return
            }

            let maxBytes = if MaxRequestBodyBytes > 0L {
                MaxRequestBodyBytes
            } else {
                1048576L
            }
            if req.ContentLength64 > maxBytes {
                WriteHttpResponse(ctx.Response, 413, headers, "{\"error\":\"Request payload too large\"}")
                return
            }

            var bodyText = ""
            if req.HasEntityBody {
                let effectiveReadTimeout = ResolveEffectiveReadTimeout()
                using let readCts = CancellationTokenSource.CreateLinkedTokenSource(serverToken)
                readCts.CancelAfter(effectiveReadTimeout)
                try {
                    let (tooLarge, readBody) = await ReadBoundedRequestBodyAsync(
                        req.InputStream,
                        maxBytes,
                        readCts.Token
                    ).ConfigureAwait(false)
                    if tooLarge {
                        WriteHttpResponse(ctx.Response, 413, headers, "{\"error\":\"Request payload too large\"}")
                        return
                    }
                    bodyText = readBody
                } catch (OperationCanceledException) {
                    if !serverToken.IsCancellationRequested {
                        WriteHttpResponse(
                            ctx.Response,
                            408,
                            headers,
                            "{\"error\":\"Request read timed out\",\"code\":\"request_timeout\"}"
                        )
                    } else {
                        try {
                            ctx.Response.Abort()
                        } catch (Exception) { }
                    }
                    return
                }
            }

            let httpResult = await DispatchAdmittedRequestAsync(
                method,
                rawPath,
                bodyText,
                headers,
                serverToken,
                requestTimeout
            ).ConfigureAwait(false)
            WriteHttpResponse(ctx.Response, httpResult.StatusCode, httpResult.Headers, httpResult.ResponseBody)
        } catch (Exception) {
            try {
                ctx.Response.Abort()
            } catch (Exception) { }
        } finally {
            Interlocked.Decrement(ref currentInflight)
        }
    }

    private async func ReadBoundedRequestBodyAsync(stream Stream, maxBytes int64, cancellationToken CancellationToken)(
        tooLarge bool,
        body string
    ) {
        let limit = if maxBytes > 0L {
            int32(Math.Min(maxBytes, 67108864L))
        } else {
            1048576
        }
        using let ms = MemoryStream()
        let buf = [8192]uint8
        var totalRead = 0
        while true {
            let n = await stream.ReadAsync(buf, 0, buf.Length, cancellationToken).ConfigureAwait(false)
            if n <= 0 {
                break
            }
            totalRead = totalRead + n
            if totalRead > limit {
                return true, ""
            }
            ms.Write(buf, 0, n)
        }
        ms.Position = 0L
        using let reader = StreamReader(ms, Encoding.UTF8, true, 4096, true)
        return false, reader.ReadToEnd()
    }

    private func WriteHttpResponse(
        resp HttpListenerResponse,
        statusCode int32,
        respHeaders map[string, string],
        respBody string
    ) {
        resp.StatusCode = statusCode
        if statusCode == 529 {
            resp.StatusDescription = "Server Overloaded"
        }

        for kv in respHeaders {
            if kv.Key.Equals("Content-Type", StringComparison.OrdinalIgnoreCase) {
                resp.ContentType = kv.Value
            } else {
                resp.Headers[kv.Key] = kv.Value
            }
        }

        let payloadBytes = Encoding.UTF8.GetBytes(respBody)
        resp.ContentLength64 = int64(payloadBytes.Length)
        resp.OutputStream.Write(payloadBytes, 0, payloadBytes.Length)
        resp.OutputStream.Close()
        resp.Close()
    }

    private func NormalizeMethod(method string) string {
        if string.IsNullOrWhiteSpace(method) {
            return "GET"
        }
        return method.Trim().ToUpperInvariant()
    }

    private func NormalizePath(path string) string {
        if string.IsNullOrWhiteSpace(path) {
            return "/"
        }
        var p = path.Trim()
        let qIdx = p.IndexOf('?')
        if qIdx >= 0 {
            p = p[.. qIdx]
        }
        if p.Length > 1 && p.EndsWith('/') {
            p = p[.. ^1]
        }
        if p.Length == 0 {
            return "/"
        }
        return p
    }

    private func AllocateLoopbackPort() int32 {
        let tcp = TcpListener(IPAddress.Loopback, 0)
        tcp.Start()
        let ep = tcp.LocalEndpoint as IPEndPoint
        let port = if let ipEp = ep {
            ipEp.Port
        } else {
            18080
        }
        tcp.Stop()
        return port
    }

    shared {
        // Constant-time Bearer Authorization header validation using fixed-length SHA-256 digests
        // and CryptographicOperations.FixedTimeEquals to eliminate both byte-position and length timing leaks.
        public func IsAuthorizedBearerHeader(authHeader string?, requiredKey string?) bool {
            guard let key = requiredKey && key.Length > 0 else {
                return true
            }
            guard let rawAuth = authHeader else {
                return false
            }
            let actualHeader = rawAuth.Trim()
            let expectedHeader = "Bearer " + key
            let expectedDigest = SHA256.HashData(Encoding.UTF8.GetBytes(expectedHeader))
            let actualDigest = SHA256.HashData(Encoding.UTF8.GetBytes(actualHeader))
            return CryptographicOperations.FixedTimeEquals(expectedDigest, actualDigest)
        }

        public func TryParseTimeoutHeaderValue(rawHeader string?)(isValid bool, timeout TimeSpan?, errorJson string) {
            guard let raw = rawHeader else {
                return true, nil, ""
            }
            let trimmed = raw.Trim()
            if trimmed.Length == 0 {
                return true, nil, ""
            }
            if !Double.TryParse(trimmed, NumberStyles.Float, CultureInfo.InvariantCulture, out let ms) || Double.IsNaN(
                ms
            ) ||
                Double
                .IsInfinity(ms) {
                return false, nil, "{\"error\":\"Invalid X-SystemOne-Timeout-Ms header\",\"code\":\"invalid_timeout\"}"
            }
            if ms <= 0.0 {
                return true, TimeSpan.Zero, ""
            }
            if ms > 922337203685477.0 {
                return false,
                nil,
                "{\"error\":\"X-SystemOne-Timeout-Ms header is out of range\",\"code\":\"invalid_timeout\"}"
            }
            try {
                return true, TimeSpan.FromMilliseconds(ms), ""
            } catch (OverflowException) {
                return false,
                nil,
                "{\"error\":\"X-SystemOne-Timeout-Ms header is out of range\",\"code\":\"invalid_timeout\"}"
            } catch (ArgumentException) {
                return false, nil, "{\"error\":\"Invalid X-SystemOne-Timeout-Ms header\",\"code\":\"invalid_timeout\"}"
            }
        }

        public func IsAllowedModelId(modelName string, servedModelId string = "jev-1.13.0") bool {
            if modelName == "jev-9" {
                return false
            }
            return modelName == servedModelId ||
                modelName == "jev-latest" ||
                modelName == "jev-preview" ||
                modelName == "jev-1.13.0"
        }

        public func FormatHealthJson(servedModelId string) string {
            return "{\"status\":\"ok\",\"model\":" + CanonicalJson.EscapeString(servedModelId) + "}"
        }

        public func FormatModelsJson(servedModelId string) string -> FormatModelsJson(servedModelId, nil)

        public func FormatModelsJson(servedModelId string, embeddingModelId string?) string {
            let sb = StringBuilder()
            sb.Append("{\"object\":\"list\",\"data\":[{\"id\":")
            sb.Append(CanonicalJson.EscapeString(servedModelId))
            sb.Append(",\"object\":\"model\"}")
            if let embModel = embeddingModelId && embModel.Length > 0 && embModel != servedModelId {
                sb.Append(",{\"id\":")
                sb.Append(CanonicalJson.EscapeString(embModel))
                sb.Append(",\"object\":\"model\"}")
            }
            sb.Append("]}")
            return sb.ToString()
        }

        public func FormatDetailErrorJson(loc[]string, message string) string {
            let sb = StringBuilder()
            sb.Append("{\"detail\":[{\"loc\":[")
            for i in 0 ... loc.Length {
                if i > 0 {
                    sb.Append(',')
                }
                sb.Append(CanonicalJson.EscapeString(loc[i]))
            }
            sb.Append("],\"msg\":")
            sb.Append(CanonicalJson.EscapeString(message))
            sb.Append("}]}")
            return sb.ToString()
        }

        public func FormatValidationExceptionJson(ex DecisionValidationException) string {
            if ex.Details.Length == 0 {
                return FormatDetailErrorJson([]string{"body"}, ex.Message)
            }

            let sb = StringBuilder()
            sb.Append("{\"detail\":[")
            for i in 0 ... ex.Details.Length {
                if i > 0 {
                    sb.Append(',')
                }
                let d = ex.Details[i]
                sb.Append("{\"loc\":[\"body\"")
                if d.Path.Length > 0 {
                    let parts = d.Path.Split('.')
                    for pIdx in 0 ... parts.Length {
                        let seg = parts[pIdx]
                        if seg.Length > 0 {
                            sb.Append(',')
                            sb.Append(CanonicalJson.EscapeString(seg))
                        }
                    }
                }
                sb.Append("],\"msg\":")
                sb.Append(CanonicalJson.EscapeString(d.Message))
                sb.Append('}')
            }
            sb.Append("]}")
            return sb.ToString()
        }

        public func FormatLowLabelMassJson(ex LowLabelMassException) string {
            let sb = StringBuilder()
            sb.Append("{\"error\":\"Low label mass\",\"code\":\"low_label_mass\",\"question\":")
            sb.Append(CanonicalJson.EscapeString(ex.QuestionId))
            sb.Append(",\"label_mass\":")
            sb.Append(FormatJsonNumber(ex.ObservedMass))
            sb.Append(",\"min_label_mass\":")
            sb.Append(FormatJsonNumber(ex.RequiredMass))
            sb.Append('}')
            return sb.ToString()
        }

        public func FormatStateTooLargeJson(ex StateTooLargeException) string {
            let sb = StringBuilder()
            sb.Append("{\"error\":")
            sb.Append(CanonicalJson.EscapeString(ex.Message))
            sb.Append(",\"code\":\"state_too_large\",\"context_window_tokens\":")
            sb.Append(ex.ContextWindowTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append(",\"required_tokens\":")
            sb.Append(ex.RequiredTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append(",\"original_state_tokens\":")
            sb.Append(ex.OriginalStateTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append(",\"available_state_tokens\":")
            sb.Append(ex.AvailableStateTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append('}')
            return sb.ToString()
        }

        // Parses a /v1/systemone JSON request payload into a DecisionRequest or returns an HTTP status + error JSON.
        public func TryParseDecisionRequest(
            requestBody string,
            servedModelId string = "jev-1.13.0",
            enforceModelId bool = false,
            defaultOptions DecisionOptions? = nil,
            defaultFenceNonce string? = nil
        )(statusCode int32, errorJson string, request DecisionRequest?) {
            if string.IsNullOrWhiteSpace(requestBody) {
                return 400, "{\"error\":\"Request body is required\"}", nil
            }

            try {
                using let doc = JsonDocument.Parse(requestBody)
                let root = doc.RootElement
                if root.ValueKind != JsonValueKind.Object {
                    return 400, "{\"error\":\"Request body must be a JSON object\"}", nil
                }

                // 1. Validate "model"
                if !root.TryGetProperty("model", out let modelElem) || modelElem.ValueKind != JsonValueKind.String {
                    return 400, "{\"error\":\"model is required\"}", nil
                }
                let modelName = modelElem.GetString() ?? ""
                if string.IsNullOrWhiteSpace(modelName) {
                    return 400, "{\"error\":\"model is required\"}", nil
                }

                if modelName == "jev-9" || (enforceModelId && !IsAllowedModelId(modelName, servedModelId)) {
                    return 400, "{\"error\":" + CanonicalJson.EscapeString("Unsupported model: " + modelName) + "}", nil
                }

                // 2. Validate "state" vs "messages"
                let hasState = root.TryGetProperty("state", out let stateElem) &&
                    stateElem.ValueKind != JsonValueKind.Null &&
                    stateElem.ValueKind != JsonValueKind.Undefined
                let hasMessages = root.TryGetProperty("messages", out let messagesElem) &&
                    messagesElem.ValueKind != JsonValueKind.Null &&
                    messagesElem.ValueKind != JsonValueKind.Undefined

                if (hasState && hasMessages) || (!hasState && !hasMessages) {
                    let err = FormatDetailErrorJson(
                        []string{"body", "state"},
                        "Exactly one of state or messages must be provided"
                    )
                    return 422, err, nil
                }

                var parsedState = StateValue.FromText("")
                if hasState {
                    let sk = stateElem.ValueKind
                    if sk == JsonValueKind.String {
                        parsedState = StateValue.FromText(stateElem.GetString() ?? "")
                    } else if sk == JsonValueKind.Object || sk == JsonValueKind.Array {
                        let rawJson = stateElem.GetRawText()
                        let canonical = CanonicalJson.CanonicalizeJsonText(rawJson)
                        parsedState = StateValue.FromJson(canonical)
                    } else {
                        let err = FormatDetailErrorJson(
                            []string{"body", "state"},
                            "state must be a string, object, or array"
                        )
                        return 422, err, nil
                    }
                } else {
                    if messagesElem.ValueKind != JsonValueKind.Array {
                        let err = FormatDetailErrorJson([]string{"body", "messages"}, "messages must be an array")
                        return 422, err, nil
                    }

                    let msgList = List[ChatMessage]()
                    for msgItem in messagesElem.EnumerateArray() {
                        if msgItem.ValueKind != JsonValueKind.Object {
                            let err = FormatDetailErrorJson(
                                []string{"body", "messages"},
                                "Each message must be an object with role and content"
                            )
                            return 422, err, nil
                        }
                        if !msgItem.TryGetProperty("role", out let roleElem) ||
                            roleElem.ValueKind != JsonValueKind
                            .String {
                            let err = FormatDetailErrorJson([]string{"body", "messages"}, "Message role is required")
                            return 422, err, nil
                        }
                        if !msgItem.TryGetProperty("content", out let contentElem) ||
                            contentElem.ValueKind != JsonValueKind
                            .String {
                            let err = FormatDetailErrorJson([]string{"body", "messages"}, "Message content is required")
                            return 422, err, nil
                        }
                        let roleStr = roleElem.GetString() ?? ""
                        let contentStr = contentElem.GetString() ?? ""
                        msgList.Add(ChatMessage(roleStr, contentStr))
                    }

                    if msgList.Count == 0 {
                        let err = FormatDetailErrorJson([]string{"body", "messages"}, "messages must not be empty")
                        return 422, err, nil
                    }

                    let msgArr = [msgList.Count]ChatMessage
                    for i in 0 ... msgList.Count {
                        msgArr[i] = msgList[i]
                    }
                    parsedState = StateValue.FromMessages(msgArr)
                }

                // 3. Validate "questions"
                if !root.TryGetProperty("questions", out let questionsElem) ||
                    questionsElem.ValueKind != JsonValueKind
                    .Object {
                    let err = FormatDetailErrorJson([]string{"body", "questions"}, "questions is required")
                    return 422, err, nil
                }

                let namedQuestionsList = List[NamedQuestion]()
                for qProp in questionsElem.EnumerateObject() {
                    let qId = qProp.Name
                    let qObj = qProp.Value
                    if string.IsNullOrWhiteSpace(qId) {
                        let err = FormatDetailErrorJson([]string{"body", "questions"}, "Question key must not be empty")
                        return 422, err, nil
                    }

                    if qObj.ValueKind != JsonValueKind.Object {
                        let err = FormatDetailErrorJson(
                            []string{"body", "questions", qId},
                            "Question definition must be an object"
                        )
                        return 422, err, nil
                    }

                    // Reject unknown fields inside question objects
                    for fieldProp in qObj.EnumerateObject() {
                        let fName = fieldProp.Name
                        if fName != "type" && fName != "instructions" && fName != "criteria" {
                            let err = FormatDetailErrorJson([]string{"body", "questions", qId, fName}, "Unknown field")
                            return 422, err, nil
                        }
                    }

                    if !qObj.TryGetProperty("type", out let typeElem) || typeElem.ValueKind != JsonValueKind.String {
                        let err = FormatDetailErrorJson(
                            []string{"body", "questions", qId, "type"},
                            "Question type is required"
                        )
                        return 422, err, nil
                    }

                    let qType = typeElem.GetString() ?? ""
                    var instructions = ""
                    var hasInstructions = false
                    if qObj.TryGetProperty("instructions", out let instElem) {
                        if instElem.ValueKind == JsonValueKind.String {
                            instructions = instElem.GetString() ?? ""
                            hasInstructions = !string.IsNullOrWhiteSpace(instructions)
                        } else if instElem.ValueKind != JsonValueKind.Null {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "instructions"},
                                "instructions must be a string"
                            )
                            return 422, err, nil
                        }
                    }

                    if qType == "choice" {
                        if !hasInstructions {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "instructions"},
                                "instructions is required for choice questions"
                            )
                            return 422, err, nil
                        }
                        if !qObj.TryGetProperty("criteria", out let critElem) ||
                            critElem.ValueKind != JsonValueKind
                            .Object {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "criteria"},
                                "criteria object is required for choice questions"
                            )
                            return 422, err, nil
                        }

                        let choicesList = List[ChoiceOption]()
                        for cProp in critElem.EnumerateObject() {
                            let optKey = cProp.Name
                            if string.IsNullOrWhiteSpace(optKey) {
                                let err = FormatDetailErrorJson(
                                    []string{"body", "questions", qId, "criteria"},
                                    "choice option key must not be empty"
                                )
                                return 422, err, nil
                            }

                            let cVal = cProp.Value
                            var desc string? = nil
                            if cVal.ValueKind == JsonValueKind.String {
                                desc = cVal.GetString()
                            } else if cVal.ValueKind == JsonValueKind.Null {
                                desc = nil
                            } else if cVal.ValueKind == JsonValueKind.Object {
                                desc = CanonicalJson.CanonicalizeJsonText(cVal.GetRawText())
                            } else {
                                let err = FormatDetailErrorJson(
                                    []string{"body", "questions", qId, "criteria", optKey},
                                    "Choice criterion description must be string, object, or null"
                                )
                                return 422, err, nil
                            }
                            choicesList.Add(ChoiceOption(optKey, desc))
                        }

                        if choicesList.Count < 2 || choicesList.Count > 255 {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "criteria"},
                                "choice criteria must contain between 2 and 255 options"
                            )
                            return 422, err, nil
                        }

                        let choicesArr = [choicesList.Count]ChoiceOption
                        for i in 0 ... choicesList.Count {
                            choicesArr[i] = choicesList[i]
                        }
                        namedQuestionsList.Add(NamedQuestion(qId, Question.Choice(instructions, choicesArr)))
                    } else if qType == "score" {
                        if !hasInstructions {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "instructions"},
                                "instructions is required for score questions"
                            )
                            return 422, err, nil
                        }
                        if !qObj.TryGetProperty("criteria", out let critElem) ||
                            critElem.ValueKind != JsonValueKind
                            .Array {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "criteria"},
                                "criteria array is required for score questions"
                            )
                            return 422, err, nil
                        }

                        let rubricList = List[string]()
                        for rItem in critElem.EnumerateArray() {
                            if rItem.ValueKind != JsonValueKind.String {
                                let err = FormatDetailErrorJson(
                                    []string{"body", "questions", qId, "criteria"},
                                    "score criteria elements must be strings"
                                )
                                return 422, err, nil
                            }
                            let levelStr = rItem.GetString() ?? ""
                            if string.IsNullOrWhiteSpace(levelStr) {
                                let err = FormatDetailErrorJson(
                                    []string{"body", "questions", qId, "criteria"},
                                    "score criteria elements must be non-empty strings"
                                )
                                return 422, err, nil
                            }
                            rubricList.Add(levelStr)
                        }

                        if rubricList.Count < 2 || rubricList.Count > 50 {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId, "criteria"},
                                "score criteria must contain between 2 and 50 levels"
                            )
                            return 422, err, nil
                        }

                        let rubricArr = [rubricList.Count]string
                        for i in 0 ... rubricList.Count {
                            rubricArr[i] = rubricList[i]
                        }
                        namedQuestionsList.Add(NamedQuestion(qId, Question.Score(instructions, rubricArr)))
                    } else if qType == "noul" {
                        var trueCriterion string? = nil
                        var falseCriterion string? = nil

                        if qObj.TryGetProperty("criteria", out let critElem) &&
                            critElem.ValueKind != JsonValueKind
                            .Null {
                            if critElem.ValueKind != JsonValueKind.Object {
                                let err = FormatDetailErrorJson(
                                    []string{"body", "questions", qId, "criteria"},
                                    "criteria must be an object for noul questions"
                                )
                                return 422, err, nil
                            }

                            for cProp in critElem.EnumerateObject() {
                                if cProp.Name == "true" {
                                    if cProp.Value.ValueKind == JsonValueKind.String {
                                        trueCriterion = cProp.Value.GetString()
                                    } else if cProp.Value.ValueKind != JsonValueKind.Null {
                                        let err = FormatDetailErrorJson(
                                            []string{"body", "questions", qId, "criteria", "true"},
                                            "true criterion must be a string"
                                        )
                                        return 422, err, nil
                                    }
                                } else if cProp.Name == "false" {
                                    if cProp.Value.ValueKind == JsonValueKind.String {
                                        falseCriterion = cProp.Value.GetString()
                                    } else if cProp.Value.ValueKind != JsonValueKind.Null {
                                        let err = FormatDetailErrorJson(
                                            []string{"body", "questions", qId, "criteria", "false"},
                                            "false criterion must be a string"
                                        )
                                        return 422, err, nil
                                    }
                                } else {
                                    let err = FormatDetailErrorJson(
                                        []string{"body", "questions", qId, "criteria", cProp.Name},
                                        "Unknown field"
                                    )
                                    return 422, err, nil
                                }
                            }
                        }

                        let hasTrue = if let tc = trueCriterion {
                            !string.IsNullOrWhiteSpace(tc)
                        } else {
                            false
                        }
                        let hasFalse = if let fc = falseCriterion {
                            !string.IsNullOrWhiteSpace(fc)
                        } else {
                            false
                        }
                        if !hasInstructions && !hasTrue && !hasFalse {
                            let err = FormatDetailErrorJson(
                                []string{"body", "questions", qId},
                                "noul question requires instructions or criteria"
                            )
                            return 422, err, nil
                        }

                        namedQuestionsList.Add(
                            NamedQuestion(qId, Question.Noul(instructions, trueCriterion, falseCriterion))
                        )
                    } else {
                        let err = FormatDetailErrorJson(
                            []string{"body", "questions", qId, "type"},
                            "type must be choice, score, or noul"
                        )
                        return 422, err, nil
                    }
                }

                if namedQuestionsList.Count == 0 {
                    let err = FormatDetailErrorJson([]string{"body", "questions"}, "questions is required")
                    return 422, err, nil
                }

                if namedQuestionsList.Count > 256 {
                    let err = FormatDetailErrorJson(
                        []string{"body", "questions"},
                        "questions must contain between 1 and 256 entries"
                    )
                    return 422, err, nil
                }

                let questionsArr = [namedQuestionsList.Count]NamedQuestion
                for i in 0 ... namedQuestionsList.Count {
                    questionsArr[i] = namedQuestionsList[i]
                }

                let opts = CloneOptions(defaultOptions)
                if opts.FenceNonce == nil {
                    if let defFence = defaultFenceNonce && defFence.Length > 0 {
                        opts.FenceNonce = defFence
                    }
                }

                let (optStatus, optErr) = ApplyPerRequestOptions(root, opts)
                if optStatus != 200 {
                    return optStatus, optErr, nil
                }

                let req = DecisionRequest()
                req.Model = modelName
                req.State = parsedState
                req.Questions = questionsArr
                req.Options = opts
                return 200, "", req
            } catch (ex DecisionValidationException) {
                let status = if ex.StatusCode >= 400 && ex.StatusCode < 600 {
                    ex.StatusCode
                } else {
                    422
                }
                return status, FormatValidationExceptionJson(ex), nil
            } catch (JsonException) {
                return 400, "{\"error\":\"Malformed JSON request body\"}", nil
            } catch (Exception) {
                return 400, "{\"error\":\"Invalid request body\"}", nil
            }
        }

        private func ApplyPerRequestOptions(root JsonElement, opts DecisionOptions)(
            statusCode int32,
            errorJson string
        ) {
            if root.TryGetProperty("permutations", out let permElem) {
                if permElem.ValueKind != JsonValueKind.Number || !permElem.TryGetInt32(out let permVal) ||
                    permVal < 1 ||
                    permVal > 255 {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "permutations"},
                        "permutations must be an integer between 1 and 255"
                    )
                }
                opts.Permutations = permVal
            }

            if root.TryGetProperty("min_label_mass", out let massElem) {
                if massElem.ValueKind != JsonValueKind.Number || !massElem.TryGetDouble(out let massVal) ||
                    Double.IsNaN(massVal) || Double.IsInfinity(massVal) || massVal < 0.0 || massVal > 1.0 {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "min_label_mass"},
                        "min_label_mass must be a finite number in [0, 1]"
                    )
                }
                opts.MinLabelMass = massVal
            }

            if root.TryGetProperty("policy", out let policyElem) {
                if policyElem.ValueKind != JsonValueKind.String {
                    return 422, FormatDetailErrorJson([]string{"body", "policy"}, "policy must be a string")
                }
                let p = (policyElem.GetString() ?? "").Trim().ToLowerInvariant()
                if p == "v1" || p == "prompt_structure_v1" || p == "prompt-structure-v1" {
                    opts.Policy = PromptPolicy.PromptStructureV1
                } else if p == "state_first_v1" ||
                    p == "state-first-v1" ||
                    p == "statefirstv1" ||
                    p == "state_first" ||
                    p == "state-first" {
                    opts.Policy = PromptPolicy.StateFirstV1
                } else if p == "tev1" {
                    opts.Policy = PromptPolicy.Tev1
                } else if p == "decider" {
                    opts.Policy = PromptPolicy.Decider
                } else {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "policy"},
                        "policy must be one of: v1, state_first_v1, tev1, decider"
                    )
                }
            }

            if root.TryGetProperty("layout", out let layoutElem) {
                if layoutElem.ValueKind != JsonValueKind.String {
                    return 422, FormatDetailErrorJson([]string{"body", "layout"}, "layout must be a string")
                }
                let rawLayout = (layoutElem.GetString() ?? "").Trim()
                if rawLayout.Length == 0 {
                    return 422, FormatDetailErrorJson([]string{"body", "layout"}, "layout must not be empty")
                }
                if rawLayout.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                    opts.Layout = nil
                } else if PromptLayoutRegistry.TryGet(rawLayout) != nil {
                    opts.LayoutName = rawLayout
                } else {
                    let supported = String.Join(", ", PromptLayoutRegistry.BuiltInNames)
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "layout"},
                        "Unknown layout '$rawLayout'; expected auto or one of: $supported"
                    )
                }
            }

            if root.TryGetProperty("fence_nonce", out let fenceElem) {
                if fenceElem.ValueKind != JsonValueKind.String {
                    return 422, FormatDetailErrorJson([]string{"body", "fence_nonce"}, "fence_nonce must be a string")
                }
                let rawNonce = fenceElem.GetString() ?? ""
                if rawNonce.Equals("none", StringComparison.OrdinalIgnoreCase) {
                    opts.FenceNonce = ""
                } else if rawNonce.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                    opts.FenceNonce = "auto"
                } else if CanonicalJson.IsValidFenceNonce(rawNonce) {
                    opts.FenceNonce = rawNonce
                } else {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "fence_nonce"},
                        "fence_nonce must be 'auto', 'none', or 1..64 ASCII [A-Za-z0-9_-] characters"
                    )
                }
            }

            if root.TryGetProperty("noul_strategy", out let noulStratElem) {
                if noulStratElem.ValueKind != JsonValueKind.String {
                    return 422,
                    FormatDetailErrorJson([]string{"body", "noul_strategy"}, "noul_strategy must be a string")
                }
                let ns = (noulStratElem.GetString() ?? "").Trim().ToLowerInvariant()
                if ns == "binary" || ns == "binary_labels" || ns == "binary-labels" {
                    opts.NoulMode = NoulScoringMode.BinaryLabels
                } else if ns == "rating_1_to_9" ||
                    ns == "rating-1-to-9" ||
                    ns == "rating_tokens_1_to_9" ||
                    ns == "ratingtokens1to9" {
                    opts.NoulMode = NoulScoringMode.RatingTokens1To9
                } else {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "noul_strategy"},
                        "noul_strategy must be 'binary' or 'rating_1_to_9'"
                    )
                }
            }

            if root.TryGetProperty("choice_temperature", out let ctElem) {
                let (ok, val, err) = ParsePositiveFiniteDouble(ctElem, "choice_temperature")
                if !ok {
                    return 422, err
                }
                opts.ChoiceTemperature = val
            }

            if root.TryGetProperty("score_temperature", out let stElem) {
                let (ok, val, err) = ParsePositiveFiniteDouble(stElem, "score_temperature")
                if !ok {
                    return 422, err
                }
                opts.ScoreTemperature = val
            }

            if root.TryGetProperty("noul_temperature", out let ntElem) {
                let (ok, val, err) = ParsePositiveFiniteDouble(ntElem, "noul_temperature")
                if !ok {
                    return 422, err
                }
                opts.NoulTemperature = val
            }

            if root.TryGetProperty("noul_logit_bias", out let nbElem) {
                if nbElem.ValueKind != JsonValueKind.Number || !nbElem.TryGetDouble(out let nbVal) || Double.IsNaN(
                    nbVal
                ) ||
                    Double
                    .IsInfinity(nbVal) {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "noul_logit_bias"},
                        "noul_logit_bias must be a finite number"
                    )
                }
                opts.NoulLogitBias = nbVal
            }

            if root.TryGetProperty("choice_label_biases", out let cbElem) {
                let (ok, arr, err) = ParseFiniteDoubleArray(cbElem, "choice_label_biases", 255)
                if !ok {
                    return 422, err
                }
                opts.ChoiceLabelBiases = arr
            }

            if root.TryGetProperty("score_label_biases", out let sbElem) {
                let (ok, arr, err) = ParseFiniteDoubleArray(sbElem, "score_label_biases", 50)
                if !ok {
                    return 422, err
                }
                opts.ScoreLabelBiases = arr
            }

            if root.TryGetProperty("state_truncation", out let truncElem) {
                if truncElem.ValueKind != JsonValueKind.String {
                    return 422,
                    FormatDetailErrorJson([]string{"body", "state_truncation"}, "state_truncation must be a string")
                }
                let tr = (truncElem.GetString() ?? "").Trim().ToLowerInvariant()
                if tr == "reject" {
                    opts.StateTruncation = StateTruncationPolicy.Reject
                } else if tr == "middle" ||
                    tr == "keep_head_and_tail" ||
                    tr == "keep-head-and-tail" ||
                    tr == "truncate_middle" ||
                    tr == "truncate-middle" {
                    opts.StateTruncation = StateTruncationPolicy.KeepHeadAndTail
                } else if tr == "head" || tr == "keep_head" || tr == "keep-head" {
                    opts.StateTruncation = StateTruncationPolicy.KeepHead
                } else if tr == "tail" || tr == "keep_tail" || tr == "keep-tail" {
                    opts.StateTruncation = StateTruncationPolicy.KeepTail
                } else {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "state_truncation"},
                        "state_truncation must be one of: reject, middle, keep_head_and_tail, head, keep_head, tail, keep_tail"
                    )
                }
            }

            if root.TryGetProperty("state_truncation_head_ratio", out let ratioElem) {
                if ratioElem.ValueKind != JsonValueKind.Number || !ratioElem.TryGetDouble(out let ratioVal) ||
                    Double.IsNaN(ratioVal) || Double.IsInfinity(ratioVal) || ratioVal <= 0.0 || ratioVal >= 1.0 {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "state_truncation_head_ratio"},
                        "state_truncation_head_ratio must be a finite number strictly in (0, 1)"
                    )
                }
                opts.StateTruncationHeadRatio = ratioVal
            }

            if root.TryGetProperty("state_truncation_marker", out let markerElem) {
                if markerElem.ValueKind != JsonValueKind.String {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "state_truncation_marker"},
                        "state_truncation_marker must be a string"
                    )
                }
                let markerVal = markerElem.GetString() ?? ""
                if markerVal.Length > 1024 {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "state_truncation_marker"},
                        "state_truncation_marker must be at most 1024 characters"
                    )
                }
                opts.StateTruncationMarker = markerVal
            }

            if root.TryGetProperty("max_context_tokens", out let maxCtxElem) {
                if maxCtxElem.ValueKind != JsonValueKind.Number || !maxCtxElem.TryGetInt32(out let maxCtxVal) ||
                    maxCtxVal < 1 {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "max_context_tokens"},
                        "max_context_tokens must be an integer >= 1"
                    )
                }
                opts.MaxContextTokens = maxCtxVal
            }

            if root.TryGetProperty("include_raw_logits", out let rawElem) {
                if rawElem.ValueKind != JsonValueKind.True && rawElem.ValueKind != JsonValueKind.False {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "include_raw_logits"},
                        "include_raw_logits must be a boolean"
                    )
                }
                opts.IncludeRawLogits = rawElem.GetBoolean()
            }

            if root.TryGetProperty("timeout_ms", out let toElem) {
                if toElem.ValueKind != JsonValueKind.Number || !toElem.TryGetDouble(out let msVal) || Double.IsNaN(
                    msVal
                ) ||
                    Double.IsInfinity(msVal) || msVal <= 0.0 {
                    return 422,
                    FormatDetailErrorJson([]string{"body", "timeout_ms"}, "timeout_ms must be a finite number > 0")
                }
                if msVal > 922337203685477.0 {
                    return 422, FormatDetailErrorJson([]string{"body", "timeout_ms"}, "timeout_ms is out of range")
                }
                try {
                    let bodyTimeout = TimeSpan.FromMilliseconds(msVal)
                    if let cur = opts.Timeout && cur != Timeout.InfiniteTimeSpan {
                        if bodyTimeout < cur {
                            opts.Timeout = bodyTimeout
                        }
                    } else {
                        opts.Timeout = bodyTimeout
                    }
                } catch (OverflowException) {
                    return 422, FormatDetailErrorJson([]string{"body", "timeout_ms"}, "timeout_ms is out of range")
                } catch (ArgumentException) {
                    return 422, FormatDetailErrorJson([]string{"body", "timeout_ms"}, "timeout_ms is invalid")
                }
            }

            return 200, ""
        }

        private func ParsePositiveFiniteDouble(elem JsonElement, fieldName string)(
            ok bool,
            value float64,
            errorJson string
        ) {
            if elem.ValueKind != JsonValueKind.Number || !elem.TryGetDouble(out let val) || Double.IsNaN(val) ||
                Double.IsInfinity(val) || val <= 0.0 || Double.IsInfinity(1.0 / val) {
                return false,
                0.0,
                FormatDetailErrorJson(
                    []string{"body", fieldName},
                    "$fieldName must be a finite number > 0 with a finite reciprocal"
                )
            }
            return true, val, ""
        }

        private func ParseFiniteDoubleArray(elem JsonElement, fieldName string, maxLen int32)(
            ok bool,
            values[]float64,
            errorJson string
        ) {
            if elem.ValueKind != JsonValueKind.Array {
                return false,
                []float64{},
                FormatDetailErrorJson([]string{"body", fieldName}, "$fieldName must be an array of finite numbers")
            }
            let list = List[float64]()
            for item in elem.EnumerateArray() {
                if item.ValueKind != JsonValueKind.Number || !item.TryGetDouble(out let v) || Double.IsNaN(v) ||
                    Double
                    .IsInfinity(v) {
                    return false,
                    []float64{},
                    FormatDetailErrorJson([]string{"body", fieldName}, "$fieldName elements must be finite numbers")
                }
                list.Add(v)
                if list.Count > maxLen {
                    return false,
                    []float64{},
                    FormatDetailErrorJson(
                        []string{"body", fieldName},
                        "$fieldName must contain at most $maxLen entries"
                    )
                }
            }
            let arr = [list.Count]float64
            for i in 0 ... list.Count {
                arr[i] = list[i]
            }
            return true, arr, ""
        }

        // Serializes a DecisionResponse to the TypeSafe Jev /v1/systemone wire format.
        public func FormatDecisionResponseJson(response DecisionResponse, servedModelId string = "") string {
            let modelStr = if servedModelId.Length > 0 {
                servedModelId
            } else if response.Model.Length > 0 {
                response.Model
            } else {
                "jev-1.13.0"
            }

            let sb = StringBuilder()
            sb.Append("{\"model\":")
            sb.Append(CanonicalJson.EscapeString(modelStr))
            sb.Append(",\"answers\":{")

            for i in 0 ... response.Answers.Length {
                if i > 0 {
                    sb.Append(',')
                }
                let na = response.Answers[i]
                let ans = na.Result
                sb.Append(CanonicalJson.EscapeString(na.Id))
                sb.Append(':')
                WriteAnswerJson(ans, sb)
            }

            sb.Append("},\"usage\":{\"input_tokens\":")
            sb.Append(response.Usage.InputTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append(",\"output_tokens\":")
            sb.Append(response.Usage.OutputTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append("}}")
            return sb.ToString()
        }

        private func WriteAnswerJson(ans Answer, sb StringBuilder) {
            if ans.Kind == QuestionKind.Choice {
                sb.Append("{\"type\":\"choice\",\"choice\":")
                sb.Append(CanonicalJson.EscapeString(ans.SelectedChoice))
                sb.Append(",\"confidence\":")
                sb.Append(FormatJsonNumber(ans.Confidence))
                sb.Append(",\"entropy_confidence\":")
                sb.Append(FormatJsonNumber(ans.EntropyConfidence))
                sb.Append(",\"top_probability\":")
                sb.Append(FormatJsonNumber(ans.TopProbability))
                sb.Append(",\"label_mass\":")
                sb.Append(FormatJsonNumber(ans.LabelMass))
                sb.Append(",\"probabilities\":{")

                if ans.ChoiceOrder.Length > 0 {
                    for i in 0 ... ans.ChoiceOrder.Length {
                        if i > 0 {
                            sb.Append(',')
                        }
                        let key = ans.ChoiceOrder[i]
                        var prob = 0.0
                        if ans.ChoiceProbabilities.TryGetValue(key, out let p) {
                            prob = p
                        }
                        sb.Append(CanonicalJson.EscapeString(key))
                        sb.Append(':')
                        sb.Append(FormatJsonNumber(prob))
                    }
                } else {
                    var first = true
                    for kv in ans.ChoiceProbabilities {
                        if !first {
                            sb.Append(',')
                        }
                        first = false
                        sb.Append(CanonicalJson.EscapeString(kv.Key))
                        sb.Append(':')
                        sb.Append(FormatJsonNumber(kv.Value))
                    }
                }
                sb.Append('}')
                AppendOptionalRawLogits(ans.RawLogits, sb)
                sb.Append('}')
                return
            }

            if ans.Kind == QuestionKind.Score {
                sb.Append("{\"type\":\"score\",\"score\":")
                sb.Append(FormatJsonNumber(ans.ScoreValue))
                sb.Append(",\"confidence\":")
                sb.Append(FormatJsonNumber(ans.Confidence))
                sb.Append(",\"entropy_confidence\":")
                sb.Append(FormatJsonNumber(ans.EntropyConfidence))
                sb.Append(",\"top_probability\":")
                sb.Append(FormatJsonNumber(ans.TopProbability))
                sb.Append(",\"label_mass\":")
                sb.Append(FormatJsonNumber(ans.LabelMass))
                sb.Append(",\"probabilities\":{")

                let levelCount = ans.ScoreProbabilities.Count
                for i in 0 ... levelCount {
                    if i > 0 {
                        sb.Append(',')
                    }
                    let key = i.ToString(CultureInfo.InvariantCulture)
                    var prob = 0.0
                    if ans.ScoreProbabilities.TryGetValue(key, out let p) {
                        prob = p
                    }
                    sb.Append(CanonicalJson.EscapeString(key))
                    sb.Append(':')
                    sb.Append(FormatJsonNumber(prob))
                }

                sb.Append("},\"legend\":{")
                let legendCount = ans.ScoreLegend.Count
                for i in 0 ... legendCount {
                    if i > 0 {
                        sb.Append(',')
                    }
                    let key = i.ToString(CultureInfo.InvariantCulture)
                    var label = ""
                    if ans.ScoreLegend.TryGetValue(key, out let l) {
                        label = l
                    }
                    sb.Append(CanonicalJson.EscapeString(key))
                    sb.Append(':')
                    sb.Append(CanonicalJson.EscapeString(label))
                }
                sb.Append('}')
                AppendOptionalRawLogits(ans.RawLogits, sb)
                sb.Append('}')
                return
            }

            // Noul
            sb.Append("{\"type\":\"noul\",\"noul\":")
            sb.Append(FormatJsonNumber(ans.NoulValue))
            sb.Append(",\"confidence\":")
            sb.Append(FormatJsonNumber(ans.Confidence))
            sb.Append(",\"entropy_confidence\":")
            sb.Append(FormatJsonNumber(ans.EntropyConfidence))
            sb.Append(",\"top_probability\":")
            sb.Append(FormatJsonNumber(ans.TopProbability))
            sb.Append(",\"label_mass\":")
            sb.Append(FormatJsonNumber(ans.LabelMass))
            AppendOptionalRawLogits(ans.RawLogits, sb)
            sb.Append('}')
        }

        private func AppendOptionalRawLogits(rawLogits map[string, float64]?, sb StringBuilder) {
            guard let rm = rawLogits else {
                return
            }
            sb.Append(",\"raw_logits\":{")
            var first = true
            for kv in rm {
                if !first {
                    sb.Append(',')
                }
                first = false
                sb.Append(CanonicalJson.EscapeString(kv.Key))
                sb.Append(':')
                sb.Append(FormatJsonNumber(kv.Value))
            }
            sb.Append('}')
        }

        private func FormatJsonNumber(value float64) string {
            if Double.IsNaN(value) || Double.IsInfinity(value) || value == 0.0 {
                return "0"
            }
            return value.ToString("G15", CultureInfo.InvariantCulture)
        }

        private func FormatJsonFloat32(value float32) string {
            if Single.IsNaN(value) || Single.IsInfinity(value) || value == 0.0F {
                return "0"
            }
            return value.ToString("G9", CultureInfo.InvariantCulture)
        }

        // Parses and validates an OpenAI-compatible POST /v1/embeddings JSON request payload.
        public func TryParseEmbeddingRequest(requestBody string, servedModelId string, enforceModelId bool = false)(
            statusCode int32,
            errorJson string,
            inputs[]?string,
            options EmbeddingOptions?,
            timeout TimeSpan?
        ) {
            if string.IsNullOrWhiteSpace(requestBody) {
                return 400, "{\"error\":\"Request body must not be empty\"}", nil, nil, nil
            }

            try {
                using let doc = JsonDocument.Parse(requestBody)
                let root = doc.RootElement
                if root.ValueKind != JsonValueKind.Object {
                    return 400, "{\"error\":\"Request body must be a JSON object\"}", nil, nil, nil
                }

                if root.TryGetProperty("model", out let modelElem) && modelElem.ValueKind != JsonValueKind.Null {
                    if modelElem.ValueKind != JsonValueKind.String {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "model"}, "model must be a string"),
                        nil,
                        nil,
                        nil
                    }
                    let reqModel = modelElem.GetString() ?? ""
                    if enforceModelId && servedModelId.Length > 0 && reqModel != servedModelId {
                        return 400, "{\"error\":" + CanonicalJson.EscapeString(
                            "Requested model '$reqModel' does not match served model '$servedModelId'"
                        ) +
                            "}",
                        nil,
                        nil,
                        nil
                    }
                }

                if !root.TryGetProperty("input", out let inputElem) {
                    return 422, FormatDetailErrorJson([]string{"body", "input"}, "input is required"), nil, nil, nil
                }

                var parsedInputs[]string = []string{}
                if inputElem.ValueKind == JsonValueKind.String {
                    let s = inputElem.GetString() ?? ""
                    if s.Length == 0 {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "input"}, "input string must not be empty"),
                        nil,
                        nil,
                        nil
                    }
                    parsedInputs = []string{s}
                } else if inputElem.ValueKind == JsonValueKind.Array {
                    let list = List[string]()
                    var idx = 0
                    for item in inputElem.EnumerateArray() {
                        if item.ValueKind != JsonValueKind.String {
                            return 422,
                            FormatDetailErrorJson(
                                []string{"body", "input", idx.ToString(CultureInfo.InvariantCulture)},
                                "input array elements must be non-empty strings"
                            ),
                            nil,
                            nil,
                            nil
                        }
                        let s = item.GetString() ?? ""
                        if s.Length == 0 {
                            return 422,
                            FormatDetailErrorJson(
                                []string{"body", "input", idx.ToString(CultureInfo.InvariantCulture)},
                                "input array elements must not be empty"
                            ),
                            nil,
                            nil,
                            nil
                        }
                        list.Add(s)
                        if list.Count > 2048 {
                            return 422,
                            FormatDetailErrorJson(
                                []string{"body", "input"},
                                "input array must contain at most 2048 items"
                            ),
                            nil,
                            nil,
                            nil
                        }
                        idx = idx + 1
                    }
                    if list.Count == 0 {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "input"}, "input array must not be empty"),
                        nil,
                        nil,
                        nil
                    }
                    parsedInputs = list.ToArray()
                } else {
                    return 422,
                    FormatDetailErrorJson(
                        []string{"body", "input"},
                        "input must be a non-empty string or an array of non-empty strings"
                    ),
                    nil,
                    nil,
                    nil
                }

                let opts = EmbeddingOptions()
                if root.TryGetProperty("pooling", out let poolElem) && poolElem.ValueKind != JsonValueKind.Null {
                    if poolElem.ValueKind != JsonValueKind.String {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "pooling"}, "pooling must be a string"),
                        nil,
                        nil,
                        nil
                    }
                    let rawPool = poolElem.GetString() ?? ""
                    let (okPool, parsedPool) = EmbeddingMath.TryParsePoolingWireName(rawPool)
                    if !okPool {
                        return 422,
                        FormatDetailErrorJson(
                            []string{"body", "pooling"},
                            "pooling must be one of: auto, mean, last, cls"
                        ),
                        nil,
                        nil,
                        nil
                    }
                    opts.Pooling = parsedPool
                }

                if root.TryGetProperty("normalize", out let normElem) && normElem.ValueKind != JsonValueKind.Null {
                    if normElem.ValueKind != JsonValueKind.True && normElem.ValueKind != JsonValueKind.False {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "normalize"}, "normalize must be a boolean"),
                        nil,
                        nil,
                        nil
                    }
                    opts.Normalize = normElem.GetBoolean()
                }

                if root.TryGetProperty("truncate_to_context", out let truncElem) &&
                    truncElem.ValueKind != JsonValueKind
                    .Null {
                    if truncElem.ValueKind != JsonValueKind.True && truncElem.ValueKind != JsonValueKind.False {
                        return 422,
                        FormatDetailErrorJson(
                            []string{"body", "truncate_to_context"},
                            "truncate_to_context must be a boolean"
                        ),
                        nil,
                        nil,
                        nil
                    }
                    opts.TruncateToContext = truncElem.GetBoolean()
                } else if root.TryGetProperty("truncate", out let truncAliasElem) &&
                    truncAliasElem.ValueKind != JsonValueKind
                    .Null {
                    if truncAliasElem.ValueKind != JsonValueKind.True &&
                        truncAliasElem.ValueKind != JsonValueKind
                        .False {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "truncate"}, "truncate must be a boolean"),
                        nil,
                        nil,
                        nil
                    }
                    opts.TruncateToContext = truncAliasElem.GetBoolean()
                }

                var parsedTimeout TimeSpan? = nil
                if root.TryGetProperty("timeout_ms", out let timeoutElem) &&
                    timeoutElem.ValueKind != JsonValueKind
                    .Null {
                    if timeoutElem.ValueKind != JsonValueKind.Number || !timeoutElem.TryGetInt32(out let timeoutMs) ||
                        timeoutMs <= 0 {
                        return 422,
                        FormatDetailErrorJson([]string{"body", "timeout_ms"}, "timeout_ms must be a positive integer"),
                        nil,
                        nil,
                        nil
                    }
                    parsedTimeout = TimeSpan.FromMilliseconds(float64(timeoutMs))
                }

                return 200, "", parsedInputs, opts, parsedTimeout
            } catch (JsonException) {
                return 400, "{\"error\":\"Malformed JSON request body\"}", nil, nil, nil
            } catch (Exception) {
                return 400, "{\"error\":\"Invalid request body\"}", nil, nil, nil
            }
        }

        // Serializes an EmbeddingBatchResult to the OpenAI-compatible POST /v1/embeddings wire shape
        // plus Cider's lightweight vector provenance metadata (ADR-0007).
        public func FormatEmbeddingResponseJson(result EmbeddingBatchResult, servedModelId string = "") string {
            let modelStr = if servedModelId.Length > 0 {
                servedModelId
            } else if result.Provenance.ModelId.Length > 0 {
                result.Provenance.ModelId
            } else {
                "jev-1.13.0"
            }
            let provModelId = if result.Provenance.ModelId.Length > 0 {
                result.Provenance.ModelId
            } else {
                modelStr
            }

            let sb = StringBuilder()
            sb.Append("{\"object\":\"list\",\"data\":[")
            for i in 0 ... result.Embeddings.Length {
                if i > 0 {
                    sb.Append(',')
                }
                sb.Append("{\"object\":\"embedding\",\"index\":")
                sb.Append(i.ToString(CultureInfo.InvariantCulture))
                sb.Append(",\"embedding\":[")
                let vec = result.Embeddings[i]
                for d in 0 ... vec.Length {
                    if d > 0 {
                        sb.Append(',')
                    }
                    sb.Append(FormatJsonFloat32(vec[d]))
                }
                sb.Append("]}")
            }
            sb.Append("],\"model\":")
            sb.Append(CanonicalJson.EscapeString(modelStr))
            sb.Append(",\"usage\":{\"prompt_tokens\":")
            sb.Append(result.PromptTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append(",\"total_tokens\":")
            sb.Append(result.PromptTokens.ToString(CultureInfo.InvariantCulture))
            sb.Append("},\"provenance\":{\"model_id\":")
            sb.Append(CanonicalJson.EscapeString(provModelId))
            sb.Append(",\"model_hash\":")
            sb.Append(CanonicalJson.EscapeString(result.Provenance.ModelHash))
            sb.Append(",\"pooling\":")
            sb.Append(CanonicalJson.EscapeString(EmbeddingMath.FormatPoolingWireName(result.Provenance.Pooling)))
            sb.Append(",\"normalized\":")
            sb.Append(
                if result.Provenance.Normalized {
                    "true"
                } else {
                    "false"
                }
            )
            sb.Append(",\"dimensions\":")
            sb.Append(result.Provenance.Dimensions.ToString(CultureInfo.InvariantCulture))
            sb.Append("}}")
            return sb.ToString()
        }

        private func CloneOptions(src DecisionOptions?) DecisionOptions {
            if let s = src {
                return s.Clone()
            }
            return DecisionOptions()
        }
    }
}
