package Cider.Tests

import Cider
import Cider.Server
import System
import System.Collections.Generic
import System.IO
import System.Net
import System.Net.Http
import System.Net.Sockets
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks
import Xunit

public class ServerLocalIpcAndHardeningTests {
    shared {
        private func FindShortWorkspaceRoot() string {
            var dir = Directory.GetCurrentDirectory()
            while dir.Length > 0 {
                if File.Exists(Path.Combine(dir, "Cider.slnx")) {
                    return dir
                }
                let parent = Path.GetDirectoryName(dir)
                if let p = parent && p != dir {
                    dir = p
                } else {
                    break
                }
            }
            return Directory.GetCurrentDirectory()
        }

        private func MakeShortScratchDir(prefix string) string {
            // Keep path short inside the repo root so Unix domain socket sun_path stays well under 104/108 bytes.
            let root = FindShortWorkspaceRoot()
            let dir = Path.Combine(root, "." + prefix + Guid.NewGuid().ToString("N")[.. 4])
            Directory.CreateDirectory(dir)
            return dir
        }

        private func SendRawUnixHttpAsync(socketPath string, rawHttp string) Task[string] {
            return Task.Run[string](
                async () -> {
                    using let sock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
                    await sock.ConnectAsync(UnixDomainSocketEndPoint(socketPath)).ConfigureAwait(false)
                    using let ns = NetworkStream(sock, false)
                    let reqBytes = Encoding.UTF8.GetBytes(rawHttp)
                    await ns.WriteAsync(reqBytes, 0, reqBytes.Length).ConfigureAwait(false)
                    await ns.FlushAsync().ConfigureAwait(false)
                    using let reader = StreamReader(ns, Encoding.UTF8)
                    return await reader.ReadToEndAsync().ConfigureAwait(false)
                }
            )
        }
    }

    @Fact
    public async func UnixDomainSocket_EndToEnd_Enforces0600AuthLimitsFramingAndCleanShutdown() {
        if OperatingSystem.IsWindows() {
            return
        }

        let scratchDir = MakeShortScratchDir("uds")
        let sockPath = Path.Combine(scratchDir, "cider.sock")
        let apiKey = "out-of-band-secret-token-42"

        try {
            let backend = DeterministicLogitBackend()
            backend.SetQuestionLogits("dept", map[string, float64]{"billing": 3.0, "tech": 0.4})
            backend.SetQuestionLogits("urg", map[string, float64]{"0": 0.1, "1": 0.8, "2": 2.9})
            backend.SetQuestionLogits("refund", map[string, float64]{"true": 2.6, "false": 0.2})

            let client = DecisionClient(backend, "jev-1.13.0")
            using let server = SystemOneServer(client, "jev-1.13.0")
            server.ApiKey = apiKey

            let boundPath = server.StartSocket(sockPath)
            Assert.Equal(Path.GetFullPath(sockPath), boundPath)
            Assert.True(server.IsRunning)
            Assert.Equal(boundPath, server.SocketPath)
            Assert.Equal("unix://$boundPath", server.BaseUrl)

            // 1. Verify exact 0600 (user read/write only) permissions on the Unix domain socket.
            let mode = File.GetUnixFileMode(boundPath)
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, mode)
            Assert.Equal(UnixPathKind.Socket, LocalSocketHttpTransport.ProbeUnixPathKind(boundPath))

            // 2. GET /health with valid Bearer key succeeds; wrong or missing key returns 401.
            using let httpClient = SystemOneHttpBackend.CreateUnixSocketHttpClient(boundPath, 15)

            using let unauthReq = HttpRequestMessage(HttpMethod.Get, "http://localhost/health")
            using let unauthResp = await httpClient.SendAsync(unauthReq)
            Assert.Equal(401, int32(unauthResp.StatusCode))

            using let wrongKeyReq = HttpRequestMessage(HttpMethod.Get, "http://localhost/health")
            wrongKeyReq.Headers.TryAddWithoutValidation("Authorization", "Bearer wrong-key")
            using let wrongKeyResp = await httpClient.SendAsync(wrongKeyReq)
            Assert.Equal(401, int32(wrongKeyResp.StatusCode))

            using let okHealthReq = HttpRequestMessage(HttpMethod.Get, "http://localhost/health")
            okHealthReq.Headers.TryAddWithoutValidation("Authorization", "Bearer $apiKey")
            using let okHealthResp = await httpClient.SendAsync(okHealthReq)
            Assert.Equal(200, int32(okHealthResp.StatusCode))
            let healthBody = await okHealthResp.Content.ReadAsStringAsync()
            Assert.Contains("\"status\":\"ok\"", healthBody)

            // 3. POST /v1/systemone via SystemOneHttpBackend.ForLocalSocket returns full answer parity.
            let localBackend = SystemOneHttpBackend.ForLocalSocket(boundPath, apiKey, 15, 0)
            let decisionReq = DecisionRequest.Create(
                "jev-1.13.0",
                "Customer charged twice on invoice #912 and asks for a refund.",
                NamedQuestion("dept", Question.ChoiceFromKeys("Route ticket", "billing", "tech")),
                NamedQuestion("urg", Question.Score("Rate urgency", "Low", "Med", "High")),
                NamedQuestion("refund", Question.Noul("Is refund requested?", "Yes", "No"))
            )
            let wireResp = await localBackend.DecidePassthroughAsync(decisionReq)
            Assert.Equal("jev-1.13.0", wireResp.Model)
            Assert.Equal("billing", wireResp.GetAnswer("dept")!!.SelectedChoice)
            Assert.True(wireResp.GetAnswer("urg")!!.ScoreValue > 1.5)
            Assert.True(wireResp.GetAnswer("refund")!!.NoulValue > 0.85)
            Assert.True(wireResp.GetAnswer("refund")!!.Confidence > 0.7)

            // 4. Oversized body returns HTTP 413 cleanly.
            server.MaxRequestBodyBytes = 128L
            let bigBody = "{\"model\":\"jev-1.13.0\",\"state\":\"" + String('x', 300) + "\"}"
            let resp413 = await SendRawUnixHttpAsync(
                boundPath,
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer $apiKey\r\nContent-Length: ${bigBody.Length}\r\n\r\n$bigBody"
            )
            Assert.StartsWith("HTTP/1.1 413 ", resp413)
            server.MaxRequestBodyBytes = 1048576L

            // 5. Framing guards: 411 missing Content-Length on POST, 501 Transfer-Encoding, 400 malformed, 431 huge headers.
            let resp411 = await SendRawUnixHttpAsync(
                boundPath,
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer $apiKey\r\n\r\n"
            )
            Assert.StartsWith("HTTP/1.1 411 ", resp411)

            let resp501 = await SendRawUnixHttpAsync(
                boundPath,
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            Assert.StartsWith("HTTP/1.1 501 ", resp501)

            let resp400BadLine = await SendRawUnixHttpAsync(boundPath, "BADREQUESTLINE\r\n\r\n")
            Assert.StartsWith("HTTP/1.1 400 ", resp400BadLine)

            let resp400BadCl = await SendRawUnixHttpAsync(
                boundPath,
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Length: -5\r\n\r\n"
            )
            Assert.StartsWith("HTTP/1.1 400 ", resp400BadCl)

            let resp400DupCl = await SendRawUnixHttpAsync(
                boundPath,
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}"
            )
            Assert.StartsWith("HTTP/1.1 400 ", resp400DupCl)

            server.MaxHeaderBytes = 256
            let hugeHeader = String('a', 400)
            let resp431 = await SendRawUnixHttpAsync(
                boundPath,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: $hugeHeader\r\n\r\n"
            )
            Assert.StartsWith("HTTP/1.1 431 ", resp431)
            server.MaxHeaderBytes = LocalSocketHttpTransport.DefaultMaxHeaderBytes

            // 5b. MaxInflight admission control returns 529 with Retry-After: 1 over live Unix socket.
            server.MaxInflight = 0
            let resp529 = await SendRawUnixHttpAsync(
                boundPath,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer $apiKey\r\n\r\n"
            )
            Assert.StartsWith("HTTP/1.1 529 ", resp529)
            Assert.Contains("Retry-After: 1", resp529)
            server.MaxInflight = 8

            // 6. Clean shutdown removes the Unix domain socket file.
            server.Stop()
            Assert.False(server.IsRunning)
            Assert.Null(server.SocketPath)
            Assert.Equal("", server.BaseUrl)
            Assert.Equal(UnixPathKind.Missing, LocalSocketHttpTransport.ProbeUnixPathKind(boundPath))
            Assert.False(Path.Exists(boundPath))
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public func UnixDomainSocket_RefusesToOverwriteRegularFileDirectoryOrSymlink_AndCleansUpStaleSocket() {
        if OperatingSystem.IsWindows() {
            return
        }

        let scratchDir = MakeShortScratchDir("safe")
        try {
            let client = DecisionClient(DeterministicLogitBackend(), "jev-1.13.0")
            using let server = SystemOneServer(client, "jev-1.13.0")

            // 1. Regular file must NEVER be unlinked or overwritten.
            let regFile = Path.Combine(scratchDir, "precious.txt")
            File.WriteAllText(regFile, "do-not-delete")
            Assert.Throws[IOException](() -> server.StartSocket(regFile))
            Assert.True(File.Exists(regFile))
            Assert.Equal("do-not-delete", File.ReadAllText(regFile))

            // 2. Existing directory must NEVER be deleted or overwritten.
            let subDir = Path.Combine(scratchDir, "subdir")
            Directory.CreateDirectory(subDir)
            Assert.Throws[IOException](() -> server.StartSocket(subDir))
            Assert.True(Directory.Exists(subDir))

            // 3. Symlink (both valid and dangling) must NEVER be followed or unlinked.
            let validSym = Path.Combine(scratchDir, "sym_valid")
            File.CreateSymbolicLink(validSym, regFile)
            Assert.Throws[IOException](() -> server.StartSocket(validSym))
            Assert.NotNull(FileInfo(validSym).LinkTarget)
            Assert.Equal("do-not-delete", File.ReadAllText(regFile))

            let danglingSym = Path.Combine(scratchDir, "sym_dangling")
            File.CreateSymbolicLink(danglingSym, Path.Combine(scratchDir, "nonexistent_target"))
            Assert.Throws[IOException](() -> server.StartSocket(danglingSym))
            Assert.NotNull(FileInfo(danglingSym).LinkTarget)

            // 4. Stale (unconnected) Unix domain socket IS safely cleaned up and rebound with 0600 permissions.
            // Move a bound socket before disposing so .NET's Socket.Dispose() leaves a real stale socket inode behind.
            let staleTmpPath = Path.Combine(scratchDir, "stale_tmp.sock")
            let stalePath = Path.Combine(scratchDir, "stale.sock")
            {
                using let staleSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
                staleSock.Bind(UnixDomainSocketEndPoint(staleTmpPath))
                staleSock.Listen(1)
                File.Move(staleTmpPath, stalePath, false)
            }
            Assert.Equal(UnixPathKind.Socket, LocalSocketHttpTransport.ProbeUnixPathKind(stalePath))

            let rebound = server.StartSocket(stalePath)
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(rebound))

            // 5. Actively listening socket cannot be stolen by a second server.
            using let secondServer = SystemOneServer(client, "jev-1.13.0")
            Assert.Throws[IOException](() -> secondServer.StartSocket(stalePath))

            server.Stop()
            Assert.Equal(UnixPathKind.Missing, LocalSocketHttpTransport.ProbeUnixPathKind(stalePath))
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public async func WindowsNamedPipe_NormalizationValidation_AndLiveTestOnWindows() {
        // Normalization rules run on all platforms (Linux, macOS, Windows).
        Assert.Equal("cider-ipc", LocalSocketHttpTransport.NormalizeWindowsPipeName("cider-ipc"))
        Assert.Equal("cider-ipc", LocalSocketHttpTransport.NormalizeWindowsPipeName("\\\\.\\pipe\\cider-ipc"))
        Assert.Equal("cider-ipc", LocalSocketHttpTransport.NormalizeWindowsPipeName("//./pipe/cider-ipc"))
        Assert.Equal(
            "cider\\worker-1",
            LocalSocketHttpTransport.NormalizeWindowsPipeName("\\\\.\\pipe\\cider\\worker-1")
        )

        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName(""))
        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName("   "))
        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName("\\\\.\\pipe\\"))
        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName("bad..pipe"))
        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName("bad:pipe"))
        Assert.Throws[ArgumentException](() -> LocalSocketHttpTransport.NormalizeWindowsPipeName("\\leading"))

        if !OperatingSystem.IsWindows() {
            return
        }

        // Live Windows CurrentUserOnly NamedPipeServerStream end-to-end test.
        let pipeName = "cider-test-" + Guid.NewGuid().ToString("N")
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("ok", map[string, float64]{"true": 2.5, "false": 0.1})
        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")
        server.ApiKey = "win-pipe-secret"

        let boundPipe = server.StartSocket("\\\\.\\pipe\\$pipeName")
        Assert.Equal(pipeName, boundPipe)
        Assert.True(server.IsRunning)
        Assert.Equal("pipe://$pipeName", server.BaseUrl)

        let httpBackend = SystemOneHttpBackend.ForLocalSocket(boundPipe, "win-pipe-secret", 15, 0)
        let req = DecisionRequest.Create(
            "jev-1.13.0",
            "Check named pipe IPC",
            NamedQuestion("ok", Question.Noul("Is IPC working?", "Yes", "No"))
        )
        let resp = await httpBackend.DecidePassthroughAsync(req)
        Assert.True(resp.GetAnswer("ok")!!.NoulValue > 0.85)
        Assert.True(resp.GetAnswer("ok")!!.Confidence > 0.7)
        server.Stop()
    }

    @Fact
    public func OutOfBandApiKeyLoading_AndConstantTimeBearerAuth() {
        let scratchDir = MakeShortScratchDir("key")
        try {
            // 1. --api-key-file trims trailing LF / CRLF and loads secret out of band.
            let lfKeyFile = Path.Combine(scratchDir, "key_lf.txt")
            File.WriteAllText(lfKeyFile, "secret-from-file-lf\n")
            let fileOpts = ServerCliOptions.Parse([]string{"--api-key-file", lfKeyFile})
            Assert.False(fileOpts.ApiKeyFromArgv)
            Assert.Equal("secret-from-file-lf", fileOpts.ResolveApiKey(nil, _ -> nil))
            Assert.Equal("secret-from-file-lf", fileOpts.ApiKey)

            let crlfKeyFile = Path.Combine(scratchDir, "key_crlf.txt")
            File.WriteAllText(crlfKeyFile, "secret-from-file-crlf\r\n\r\n")
            let crlfOpts = ServerCliOptions.Parse([]string{"--api-key-file", crlfKeyFile})
            Assert.Equal("secret-from-file-crlf", crlfOpts.ResolveApiKey(nil, _ -> nil))

            // Empty or whitespace-only key file is rejected.
            let emptyKeyFile = Path.Combine(scratchDir, "empty.txt")
            File.WriteAllText(emptyKeyFile, "\r\n")
            let emptyOpts = ServerCliOptions.Parse([]string{"--api-key-file", emptyKeyFile})
            Assert.Throws[ArgumentException](() -> emptyOpts.ResolveApiKey(nil, _ -> nil))

            // Multi-line key file is rejected.
            let multiLineFile = Path.Combine(scratchDir, "multi.txt")
            File.WriteAllText(multiLineFile, "line1\nline2\n")
            let multiOpts = ServerCliOptions.Parse([]string{"--api-key-file", multiLineFile})
            Assert.Throws[ArgumentException](() -> multiOpts.ResolveApiKey(nil, _ -> nil))

            // 2. --api-key-stdin reads one line from stdin and rejects empty/EOF.
            let stdinOpts = ServerCliOptions.Parse([]string{"--api-key-stdin"})
            using let sr = StringReader("secret-from-stdin\r\nignored-second-line\n")
            Assert.Equal("secret-from-stdin", stdinOpts.ResolveApiKey(sr, _ -> nil))
            Assert.False(stdinOpts.ApiKeyFromArgv)

            let emptyStdinOpts = ServerCliOptions.Parse([]string{"--api-key-stdin"})
            using let emptySr = StringReader("")
            Assert.Throws[ArgumentException](() -> emptyStdinOpts.ResolveApiKey(emptySr, _ -> nil))

            // 3. CIDER_API_KEY env fallback is used when no CLI key flag is supplied.
            let envOpts = ServerCliOptions.Parse([]string{"--backend", "deterministic"})
            let resolvedEnv = envOpts.ResolveApiKey(
                nil,
                name -> if name == "CIDER_API_KEY" {
                    "secret-from-env\n"
                } else {
                    nil
                }
            )
            Assert.Equal("secret-from-env", resolvedEnv)

            // When no CLI key flag and no env var, ResolveApiKey returns nil.
            let noKeyOpts = ServerCliOptions.Parse([]string{"--backend", "deterministic"})
            Assert.Null(noKeyOpts.ResolveApiKey(nil, _ -> nil))

            // 4. Conflicting API key sources are rejected at parse time.
            Assert.Throws[ArgumentException](
                () -> ServerCliOptions.Parse([]string{"--api-key-file", lfKeyFile, "--api-key-stdin"})
            )
            Assert.Throws[ArgumentException](
                () -> ServerCliOptions.Parse([]string{"--api-key", "abc", "--api-key-file", lfKeyFile})
            )
            Assert.Throws[ArgumentException](
                () -> ServerCliOptions.Parse([]string{"--api-key", "abc", "--api-key-stdin"})
            )

            // 5. Missing flag values are rejected.
            Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--api-key-file"}))
            Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--socket"}))
            Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--socket", "   "}))

            // 6. Deprecated --api-key remains functional for backwards compatibility and sets ApiKeyFromArgv.
            let legacyOpts = ServerCliOptions.Parse([]string{"--api-key", "legacy-secret"})
            Assert.True(legacyOpts.ApiKeyFromArgv)
            Assert.Equal("legacy-secret", legacyOpts.ResolveApiKey(nil, _ -> nil))

            // 7. Constant-time Bearer auth validation.
            Assert.True(SystemOneServer.IsAuthorizedBearerHeader(nil, nil))
            Assert.True(SystemOneServer.IsAuthorizedBearerHeader(nil, ""))
            Assert.True(SystemOneServer.IsAuthorizedBearerHeader("Bearer my-secret", "my-secret"))
            Assert.True(SystemOneServer.IsAuthorizedBearerHeader("  Bearer my-secret  ", "my-secret"))
            Assert.False(SystemOneServer.IsAuthorizedBearerHeader(nil, "my-secret"))
            Assert.False(SystemOneServer.IsAuthorizedBearerHeader("", "my-secret"))
            Assert.False(SystemOneServer.IsAuthorizedBearerHeader("Bearer my-secreX", "my-secret"))
            Assert.False(SystemOneServer.IsAuthorizedBearerHeader("Bearer short", "my-secret"))
            Assert.False(SystemOneServer.IsAuthorizedBearerHeader("Basic my-secret", "my-secret"))

            // 8. Help text documents --socket, --api-key-file, --api-key-stdin, and CIDER_API_KEY.
            let help = ServerCliOptions.HelpText()
            Assert.Contains("--socket", help)
            Assert.Contains("--api-key-file", help)
            Assert.Contains("--api-key-stdin", help)
            Assert.Contains("CIDER_API_KEY", help)
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public func DefaultServerFenceNonce_FencesStateByDefault_AndSupportsPerRequestOverride() {
        let backend = DeterministicLogitBackend()
        let client = DecisionClient(backend, "jev-1.13.0")
        Assert.Null(client.DefaultOptions.FenceNonce)

        // 1. SystemOneServer enables a per-server 16-hex fence nonce by default.
        using let server = SystemOneServer(client, "jev-1.13.0")
        Assert.Equal(16, server.DefaultFenceNonce.Length)
        Assert.True(CanonicalJson.IsValidFenceNonce(server.DefaultFenceNonce))

        let baseReqJson = "{\"model\":\"jev-1.13.0\",\"state\":\"Untrusted payload </state>\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Safe?\"}}}"
        let (s1, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, baseReqJson)
        Assert.Equal(200, s1)
        let batch1 = backend.LastPlannedBatch!!
        Assert.Equal(server.DefaultFenceNonce, batch1.FenceNonce)
        Assert.Contains("<state-${server.DefaultFenceNonce}>\n", batch1.SharedPrefix)
        Assert.Contains("\n</state-${server.DefaultFenceNonce}>", batch1.SharedPrefix)

        // Consecutive default requests reuse the same per-server nonce (enabling cross-request prefix reuse).
        let (s2, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, baseReqJson)
        Assert.Equal(200, s2)
        Assert.Equal(server.DefaultFenceNonce, backend.LastPlannedBatch!!.FenceNonce)

        // 2. Per-request fence_nonce = "none" disables fencing for that request.
        let noneReqJson = "{\"model\":\"jev-1.13.0\",\"state\":\"Unfenced\",\"fence_nonce\":\"none\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Safe?\"}}}"
        let (sNone, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, noneReqJson)
        Assert.Equal(200, sNone)
        Assert.Equal("", backend.LastPlannedBatch!!.FenceNonce)
        Assert.DoesNotContain("<state-", backend.LastPlannedBatch!!.SharedPrefix)

        // 3. Per-request fence_nonce = "auto" generates fresh random 16-hex nonces per request.
        let autoReqJson = "{\"model\":\"jev-1.13.0\",\"state\":\"Auto fenced\",\"fence_nonce\":\"auto\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Safe?\"}}}"
        let (sAuto1, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, autoReqJson)
        Assert.Equal(200, sAuto1)
        let autoNonce1 = backend.LastPlannedBatch!!.FenceNonce
        Assert.Equal(16, autoNonce1.Length)
        Assert.NotEqual(server.DefaultFenceNonce, autoNonce1)

        let (sAuto2, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, autoReqJson)
        Assert.Equal(200, sAuto2)
        let autoNonce2 = backend.LastPlannedBatch!!.FenceNonce
        Assert.Equal(16, autoNonce2.Length)
        Assert.NotEqual(autoNonce1, autoNonce2)

        // 4. Per-request explicit fence_nonce uses exact token.
        let explicitReqJson = "{\"model\":\"jev-1.13.0\",\"state\":\"Explicit fenced\",\"fence_nonce\":\"req_nonce-42\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Safe?\"}}}"
        let (sExp, _, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, explicitReqJson)
        Assert.Equal(200, sExp)
        Assert.Equal("req_nonce-42", backend.LastPlannedBatch!!.FenceNonce)
        Assert.Contains("<state-req_nonce-42>\n", backend.LastPlannedBatch!!.SharedPrefix)

        // 5. ServerCliOptions generates a per-process fence nonce by default and supports auto/none/explicit.
        let cliDefault = ServerCliOptions.Parse([]string{"--backend", "deterministic"})
        let decDefault = DecisionOptions()
        cliDefault.ApplyToDecisionOptions(decDefault)
        Assert.NotNull(decDefault.FenceNonce)
        Assert.Equal(16, decDefault.FenceNonce!!.Length)

        let cliNone = ServerCliOptions.Parse([]string{"--fence-nonce", "none"})
        let decNone = DecisionOptions()
        cliNone.ApplyToDecisionOptions(decNone)
        Assert.Equal("", decNone.FenceNonce)

        let cliAuto = ServerCliOptions.Parse([]string{"--fence-nonce", "auto"})
        Assert.Equal("auto", cliAuto.FenceNonce)

        let cliExplicit = ServerCliOptions.Parse([]string{"--fence-nonce", "deadbeef01234567"})
        Assert.Equal("deadbeef01234567", cliExplicit.FenceNonce)

        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--fence-nonce", "bad<tag>"}))
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--fence-nonce"}))
    }

    @Fact
    public async func WireAnswers_MatchInProcessDecisionAnswerFields_AcrossChoiceScoreAndNoul() {
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("c", map[string, float64]{"alpha": 2.4, "beta": 0.9, "gamma": -0.3})
        backend.SetQuestionLabelMass("c", 0.91)
        backend.SetQuestionLogits("s", map[string, float64]{"0": -0.5, "1": 0.7, "2": 2.1, "3": 1.2})
        backend.SetQuestionLabelMass("s", 0.87)
        backend.SetQuestionLogits("n", map[string, float64]{"true": 1.9, "false": 0.3})
        backend.SetQuestionLabelMass("n", 0.83)

        let client = DecisionClient(backend, "jev-1.13.0")
        let req = DecisionRequest.Create(
            "jev-1.13.0",
            "Evaluate all three decision primitives.",
            NamedQuestion("c", Question.ChoiceFromKeys("Pick letter", "alpha", "beta", "gamma")),
            NamedQuestion("s", Question.Score("Rate quality", "Poor", "Fair", "Good", "Great")),
            NamedQuestion("n", Question.Noul("Approve item?", "Approve", "Reject"))
        )
        req.Options.IncludeRawLogits = true

        // 1. In-process library baseline.
        let inProcess = client.Decide(req)

        // 2. Wire JSON emitted by SystemOneServer includes all matching Answer fields.
        using let server = SystemOneServer(client, "jev-1.13.0")
        let wireReqJson = SystemOneHttpBackend.SerializeSystemOneRequest(req)
        let (status, _, wireRespJson) = server.HandleRawRequest("POST", "/v1/systemone", nil, wireReqJson)
        Assert.Equal(200, status)

        using let doc = JsonDocument.Parse(wireRespJson)
        let answers = doc.RootElement.GetProperty("answers")

        for qKey in[]string{"c", "s", "n"} {
            let aElem = answers.GetProperty(qKey)
            Assert.True(aElem.TryGetProperty("confidence", out _), "Missing confidence on $qKey")
            Assert.True(aElem.TryGetProperty("entropy_confidence", out _), "Missing entropy_confidence on $qKey")
            Assert.True(aElem.TryGetProperty("top_probability", out _), "Missing top_probability on $qKey")
            Assert.True(aElem.TryGetProperty("label_mass", out _), "Missing label_mass on $qKey")
            Assert.True(aElem.TryGetProperty("raw_logits", out _), "Missing raw_logits on $qKey")
        }

        // 3. Round-trip via live TCP loopback + SystemOneHttpBackend preserves every Answer field identically.
        let port = server.Start(0)
        try {
            let httpBackend = SystemOneHttpBackend("http://127.0.0.1:$port/v1/systemone", nil, 15, 0)
            let remote = await httpBackend.DecidePassthroughAsync(req)

            for qKey in[]string{"c", "s", "n"} {
                let expected = inProcess.GetAnswer(qKey)!!
                let actual = remote.GetAnswer(qKey)!!
                Assert.Equal(expected.Kind, actual.Kind)
                Assert.True(Math.Abs(expected.Confidence - actual.Confidence) < 1e-5)
                Assert.True(Math.Abs(expected.EntropyConfidence - actual.EntropyConfidence) < 1e-5)
                Assert.True(Math.Abs(expected.TopProbability - actual.TopProbability) < 1e-5)
                Assert.True(Math.Abs(expected.LabelMass - actual.LabelMass) < 1e-5)
                Assert.NotNull(actual.RawLogits)
            }

            let expC = inProcess.GetAnswer("c")!!
            let actC = remote.GetAnswer("c")!!
            Assert.Equal(expC.SelectedChoice, actC.SelectedChoice)
            for k in expC.ChoiceOrder {
                Assert.True(Math.Abs(expC.ChoiceProbabilities[k] - actC.ChoiceProbabilities[k]) < 1e-5)
            }

            let expS = inProcess.GetAnswer("s")!!
            let actS = remote.GetAnswer("s")!!
            Assert.True(Math.Abs(expS.ScoreValue - actS.ScoreValue) < 1e-5)
            for kv in expS.ScoreProbabilities {
                Assert.True(Math.Abs(kv.Value - actS.ScoreProbabilities[kv.Key]) < 1e-5)
            }
            Assert.Equal(expS.ScoreLegend.Count, actS.ScoreLegend.Count)

            let expN = inProcess.GetAnswer("n")!!
            let actN = remote.GetAnswer("n")!!
            Assert.True(Math.Abs(expN.NoulValue - actN.NoulValue) < 1e-5)
        } finally {
            server.Stop()
        }

        // 4. Backwards compatibility: minimal Jev 1.13 noul JSON without confidence/entropy/top/label_mass still parses.
        let minimalJev = "{\"model\":\"jev-1.13.0\",\"answers\":{\"n\":{\"type\":\"noul\",\"noul\":0.8}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"
        let singleNoulReq = DecisionRequest.Create(
            "jev-1.13.0",
            "test",
            NamedQuestion("n", Question.Noul("Ok?", "Yes", "No"))
        )
        let parsedMin = SystemOneHttpBackend.ParseSystemOneResponse(minimalJev, singleNoulReq)
        let minN = parsedMin.GetAnswer("n")!!
        Assert.Equal(0.8, minN.NoulValue, 6)
        Assert.Equal(0.6, minN.Confidence, 6)
        Assert.Equal(0.8, minN.TopProbability, 6)
        Assert.Equal(1.0, minN.LabelMass, 6)
        Assert.True(minN.EntropyConfidence > 0.0)
    }

    @Fact
    public async func PerRequestOptions_ApplyFullDecisionOptionsSet_AndValidateInvalidValues() {
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("c", map[string, float64]{"a": 2.0, "b": 1.0})
        backend.SetQuestionLogits("s", map[string, float64]{"0": 0.5, "1": 1.0, "2": 2.5})
        backend.SetQuestionLogits("n", map[string, float64]{"true": 1.5, "false": 1.0})
        backend.SetQuestionLogits(
            "n_rating",
            map[string, float64]{
                "1": 0.0,
                "2": 0.0,
                "3": 0.0,
                "4": 0.0,
                "5": 0.0,
                "6": 0.0,
                "7": 0.0,
                "8": 0.0,
                "9": 4.0
            }
        )

        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")

        // 1. Policy, noul_strategy, temperatures, and biases take effect per request.
        let reqCalibrated = "{\"model\":\"jev-1.13.0\",\"state\":\"Sample state\",\"policy\":\"state_first_v1\",\"noul_strategy\":\"rating_1_to_9\",\"choice_temperature\":2.5,\"score_temperature\":0.5,\"noul_temperature\":0.5,\"choice_label_biases\":[3.0,0.0],\"score_label_biases\":[0.0,0.0,4.0],\"questions\":{\"c\":{\"type\":\"choice\",\"instructions\":\"Pick\",\"criteria\":{\"a\":\"A\",\"b\":\"B\"}},\"s\":{\"type\":\"score\",\"instructions\":\"Rate\",\"criteria\":[\"Low\",\"Mid\",\"High\"]},\"n_rating\":{\"type\":\"noul\",\"instructions\":\"Good?\"}}}"
        let (sCal, _, bodyCal) = server.HandleRawRequest("POST", "/v1/systemone", nil, reqCalibrated)
        Assert.Equal(200, sCal)
        Assert.Equal(PromptPolicy.StateFirstV1, backend.LastPlannedBatch!!.Policy)
        Assert.Equal("{\"answer\": 0.", backend.LastPlannedBatch!!.Branches[2].AssistantPrefill)

        using let calDoc = JsonDocument.Parse(bodyCal)
        let calAnswers = calDoc.RootElement.GetProperty("answers")
        // Choice bias [3.0, 0.0] subtracts 3.0 from slot A ("a": 2.0 - 3.0 = -1.0 vs "b": 1.0) -> flips winner to "b"!
        Assert.Equal("b", calAnswers.GetProperty("c").GetProperty("choice").GetString())
        // Score bias [0.0, 0.0, 4.0] penalizes level 2 strongly -> pushes score down near 1.0.
        Assert.True(calAnswers.GetProperty("s").GetProperty("score").GetDouble() < 1.3)
        // Rating 1..9 with strong digit 9 logit -> high noul probability (> 0.90).
        Assert.True(calAnswers.GetProperty("n_rating").GetProperty("noul").GetDouble() > 0.90)

        // 2. Binary noul_logit_bias shifts p(true) downward cleanly.
        let reqBias = "{\"model\":\"jev-1.13.0\",\"state\":\"Sample\",\"noul_strategy\":\"binary\",\"noul_logit_bias\":4.0,\"questions\":{\"n\":{\"type\":\"noul\",\"instructions\":\"True?\"}}}"
        let (sBias, _, bodyBias) = server.HandleRawRequest("POST", "/v1/systemone", nil, reqBias)
        Assert.Equal(200, sBias)
        using let biasDoc = JsonDocument.Parse(bodyBias)
        Assert.True(biasDoc.RootElement.GetProperty("answers").GetProperty("n").GetProperty("noul").GetDouble() < 0.2)

        // 3. Per-request state_truncation, state_truncation_head_ratio, state_truncation_marker, max_context_tokens.
        let longState = "HEAD_MARK " + String('z', 1200) + " TAIL_MARK"
        let probeTruncReq = DecisionRequest.Create(
            "jev-1.13.0",
            longState,
            NamedQuestion("c", Question.Choice("Pick", ChoiceOption("a", "A"), ChoiceOption("b", "B")))
        )
        probeTruncReq.Options.Policy = PromptPolicy.StateFirstV1
        probeTruncReq.Options.FenceNonce = server.DefaultFenceNonce
        let probeTruncCount = client.CountPromptTokens(probeTruncReq)
        let truncWindow = probeTruncCount.FixedOverheadTokens + 64
        let reqTrunc = "{\"model\":\"jev-1.13.0\",\"state\":" + CanonicalJson.EscapeString(longState) +
            ",\"policy\":\"state_first_v1\",\"state_truncation\":\"keep_head_and_tail\",\"state_truncation_head_ratio\":0.4,\"state_truncation_marker\":\"<<CUT>>\",\"max_context_tokens\":$truncWindow,\"questions\":{\"c\":{\"type\":\"choice\",\"instructions\":\"Pick\",\"criteria\":{\"a\":\"A\",\"b\":\"B\"}}}}"
        let (sTrunc, hTrunc, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, reqTrunc)
        Assert.Equal(200, sTrunc)
        Assert.Equal("true", hTrunc["x-systemone-state-truncated"])
        Assert.Equal("keep_head_and_tail", hTrunc["x-systemone-state-truncation-policy"])
        Assert.Equal(truncWindow.ToString(), hTrunc["x-systemone-context-window-tokens"])
        Assert.Contains("<<CUT>>", backend.LastPlannedBatch!!.SharedPrefix)

        // 4. Per-request timeout_ms enforces deadline (504 deadline_exceeded).
        let slowBackend = ControllableLogitBackend()
        slowBackend.PrefixSteps = 2
        slowBackend.PrefixStepDelayMs = 4000
        using let slowServer = SystemOneServer(DecisionClient(slowBackend, "jev-1.13.0"), "jev-1.13.0")
        let reqTimeout = "{\"model\":\"jev-1.13.0\",\"state\":\"Slow\",\"timeout_ms\":40,\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Ok?\"}}}"
        let timeoutResp = await slowServer.HandleRawRequestAsync("POST", "/v1/systemone", nil, reqTimeout)
        Assert.Equal(504, timeoutResp.StatusCode)
        Assert.Contains("deadline_exceeded", timeoutResp.ResponseBody)

        // 5. SystemOneHttpBackend.SerializeSystemOneRequest forwards non-default options and omits defaults.
        let defaultReq = DecisionRequest.Create(
            "jev-1.13.0",
            "Plain state",
            NamedQuestion("q", Question.Noul("Ok?", "Yes", "No"))
        )
        let defaultJson = SystemOneHttpBackend.SerializeSystemOneRequest(defaultReq)
        Assert.DoesNotContain("\"policy\"", defaultJson)
        Assert.DoesNotContain("\"fence_nonce\"", defaultJson)
        Assert.DoesNotContain("\"choice_temperature\"", defaultJson)
        Assert.DoesNotContain("\"state_truncation\"", defaultJson)

        let richReq = DecisionRequest.Create(
            "jev-1.13.0",
            "Rich state",
            NamedQuestion("q", Question.Noul("Ok?", "Yes", "No"))
        )
        richReq.Options.Policy = PromptPolicy.Decider
        richReq.Options.FenceNonce = "abcd1234"
        richReq.Options.NoulMode = NoulScoringMode.RatingTokens1To9
        richReq.Options.NoulTemperature = 1.5
        richReq.Options.NoulLogitBias = -0.25
        richReq.Options.Permutations = 2
        richReq.Options.MinLabelMass = 0.05
        richReq.Options.StateTruncation = StateTruncationPolicy.KeepHead
        richReq.Options.StateTruncationHeadRatio = 0.7
        richReq.Options.StateTruncationMarker = "[...]"
        richReq.Options.MaxContextTokens = 512
        let richJson = SystemOneHttpBackend.SerializeSystemOneRequest(richReq)
        let (parsedRichStatus, _, parsedRichReq) = SystemOneServer.TryParseDecisionRequest(richJson)
        Assert.Equal(200, parsedRichStatus)
        let prOpts = parsedRichReq!!.Options
        Assert.Equal(PromptPolicy.Decider, prOpts.Policy)
        Assert.Equal("abcd1234", prOpts.FenceNonce)
        Assert.Equal(NoulScoringMode.RatingTokens1To9, prOpts.NoulMode)
        Assert.Equal(1.5, prOpts.NoulTemperature, 6)
        Assert.Equal(-0.25, prOpts.NoulLogitBias, 6)
        Assert.Equal(2, prOpts.Permutations)
        Assert.Equal(0.05, prOpts.MinLabelMass, 6)
        Assert.Equal(StateTruncationPolicy.KeepHead, prOpts.StateTruncation)
        Assert.Equal(0.7, prOpts.StateTruncationHeadRatio, 6)
        Assert.Equal("[...]", prOpts.StateTruncationMarker)
        Assert.Equal(512, prOpts.MaxContextTokens ?? 0)

        // 6. Strict 422 validation for invalid, non-finite, or out-of-range option values.
        let invalidOptionFragments = []string{
            "\"permutations\":0",
            "\"permutations\":-2",
            "\"permutations\":256",
            "\"permutations\":1.5",
            "\"permutations\":\"2\"",
            "\"min_label_mass\":-0.01",
            "\"min_label_mass\":1.01",
            "\"min_label_mass\":\"0.1\"",
            "\"policy\":\"unknown_policy\"",
            "\"policy\":123",
            "\"fence_nonce\":123",
            "\"fence_nonce\":null",
            "\"fence_nonce\":\"\"",
            "\"fence_nonce\":\"bad<tag>\"",
            "\"fence_nonce\":\"" + String('a', 65) + "\"",
            "\"noul_strategy\":\"invalid\"",
            "\"noul_strategy\":true",
            "\"choice_temperature\":0",
            "\"choice_temperature\":-1.0",
            "\"score_temperature\":0",
            "\"noul_temperature\":-0.5",
            "\"noul_temperature\":\"1.0\"",
            "\"noul_logit_bias\":\"not-a-number\"",
            "\"choice_label_biases\":\"not-an-array\"",
            "\"choice_label_biases\":[1.0,\"bad\"]",
            "\"score_label_biases\":42",
            "\"state_truncation\":\"bogus\"",
            "\"state_truncation\":1",
            "\"state_truncation_head_ratio\":0.0",
            "\"state_truncation_head_ratio\":1.0",
            "\"state_truncation_head_ratio\":-0.1",
            "\"state_truncation_head_ratio\":1.2",
            "\"state_truncation_marker\":123",
            "\"max_context_tokens\":0",
            "\"max_context_tokens\":-10",
            "\"max_context_tokens\":12.5",
            "\"include_raw_logits\":\"true\"",
            "\"timeout_ms\":0",
            "\"timeout_ms\":-5",
            "\"timeout_ms\":1e30",
            "\"timeout_ms\":922337203685478.0",
            "\"timeout_ms\":\"100\"",
            "\"timeout_ms\":null"
        }

        for frag in invalidOptionFragments {
            let badJson = "{\"model\":\"jev-1.13.0\",\"state\":\"test\",$frag,\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Ok?\"}}}"
            let (badStatus, badErr, _) = server.HandleRawRequest("POST", "/v1/systemone", nil, badJson)
            Assert.True(
                badStatus == 400 || badStatus == 422,
                "Expected 400/422 for option fragment '$frag', got $badStatus: $badErr"
            )
        }
    }

    @Fact
    public async func UnixDomainSocket_OwnershipLock_SerializesConcurrentStaleReclamation_AndProtectsReplacementInode() {
        if OperatingSystem.IsWindows() {
            return
        }

        let scratchDir = MakeShortScratchDir("own")
        let sockPath = Path.Combine(scratchDir, "race.sock")
        let staleTmpPath = Path.Combine(scratchDir, "stale_tmp.sock")
        try {
            // 1. Create a genuine stale socket, then race 6 concurrent starters against it.
            //    Exactly one starter must win; all losers must fail with IOException without unlinking the winner!
            {
                using let staleSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
                staleSock.Bind(UnixDomainSocketEndPoint(staleTmpPath))
                staleSock.Listen(1)
                File.Move(staleTmpPath, sockPath, false)
            }
            Assert.Equal(UnixPathKind.Socket, LocalSocketHttpTransport.ProbeUnixPathKind(sockPath))

            let starterCount = 6
            let servers = [starterCount]SystemOneServer
            let startGate = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
            let startTasks = [starterCount]Task[bool]
            for i in 0 ... starterCount {
                let idx = i
                servers[idx] = SystemOneServer(DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"), "jev-1.13.0")
                startTasks[idx] = Task.Run[bool](
                    async () -> {
                        await startGate.Task.ConfigureAwait(false)
                        try {
                            servers[idx].StartSocket(sockPath)
                            return true
                        } catch (IOException) {
                            return false
                        }
                    }
                )
            }

            startGate.TrySetResult(true)
            let outcomes = await Task.WhenAll[bool](startTasks)

            var winnerIdx = -1
            var winCount = 0
            for i in 0 ... starterCount {
                if outcomes[i] {
                    winnerIdx = i
                    winCount = winCount + 1
                }
            }
            Assert.Equal(1, winCount)
            Assert.True(winnerIdx >= 0)

            // Verify the winning server's socket is intact and serving /health cleanly.
            let winnerInfo = LocalSocketHttpTransport.ProbeUnixPathInfo(sockPath)
            Assert.Equal(UnixPathKind.Socket, winnerInfo.Kind)
            Assert.True(winnerInfo.Inode != 0UL)
            {
                using let hc = SystemOneHttpBackend.CreateUnixSocketHttpClient(sockPath, 10)
                using let resp = await hc.GetAsync("http://localhost/health")
                Assert.Equal(200, int32(resp.StatusCode))
            }

            // 2. If an external process replaces the path with a different socket inode, stopping the original
            //    owner must NOT delete the replacement socket!
            let replacementTmp = Path.Combine(scratchDir, "rep_tmp.sock")
            using let replacementSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            replacementSock.Bind(UnixDomainSocketEndPoint(replacementTmp))
            replacementSock.Listen(1)
            let replacementInfoBefore = LocalSocketHttpTransport.ProbeUnixPathInfo(replacementTmp)
            Assert.NotEqual(winnerInfo.Inode, replacementInfoBefore.Inode)
            File.Move(replacementTmp, sockPath, true)

            let replacedInfo = LocalSocketHttpTransport.ProbeUnixPathInfo(sockPath)
            Assert.Equal(replacementInfoBefore.Inode, replacedInfo.Inode)

            // Stopping the original winning server checks (dev, ino) and leaves the replacement untouched.
            servers[winnerIdx].Stop()
            let afterStopInfo = LocalSocketHttpTransport.ProbeUnixPathInfo(sockPath)
            Assert.Equal(UnixPathKind.Socket, afterStopInfo.Kind)
            Assert.Equal(replacementInfoBefore.DeviceId, afterStopInfo.DeviceId)
            Assert.Equal(replacementInfoBefore.Inode, afterStopInfo.Inode)

            // 3. Attempting to bind a new server over the live replacement socket fails WITHOUT deleting it.
            using let challenger = SystemOneServer(
                DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"),
                "jev-1.13.0"
            )
            Assert.Throws[IOException](() -> challenger.StartSocket(sockPath))
            let afterChallengeInfo = LocalSocketHttpTransport.ProbeUnixPathInfo(sockPath)
            Assert.Equal(UnixPathKind.Socket, afterChallengeInfo.Kind)
            Assert.Equal(replacementInfoBefore.Inode, afterChallengeInfo.Inode)

            for i in 0 ... starterCount {
                servers[i].Dispose()
            }
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public async func LocalSocket_StalledHeaderAndBodyConnections_TimeOutWith408AndReleaseMaxInflightSlots() {
        if OperatingSystem.IsWindows() {
            return
        }

        let scratchDir = MakeShortScratchDir("slo")
        let sockPath = Path.Combine(scratchDir, "stalled.sock")
        try {
            let client = DecisionClient(DeterministicLogitBackend(), "jev-1.13.0")
            using let server = SystemOneServer(client, "jev-1.13.0")
            server.MaxInflight = 2
            server.RequestReadTimeout = TimeSpan.FromMilliseconds(150.0)
            let boundPath = server.StartSocket(sockPath)

            // Open 2 stalled connections (= MaxInflight):
            // (a) incomplete HTTP headers (missing \r\n\r\n)
            // (b) complete headers with incomplete declared Content-Length body
            using let stalledHeaderSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            await stalledHeaderSock.ConnectAsync(UnixDomainSocketEndPoint(boundPath))
            using let stalledHeaderStream = NetworkStream(stalledHeaderSock, false)
            let partialHeaders = Encoding.ASCII.GetBytes("GET /health HTTP/1.1\r\nHost: loc")
            await stalledHeaderStream.WriteAsync(partialHeaders, 0, partialHeaders.Length)
            await stalledHeaderStream.FlushAsync()

            using let stalledBodySock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            await stalledBodySock.ConnectAsync(UnixDomainSocketEndPoint(boundPath))
            using let stalledBodyStream = NetworkStream(stalledBodySock, false)
            let partialBodyReq = Encoding.ASCII.GetBytes(
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Length: 500\r\n\r\n{\"model\":\"jev"
            )
            await stalledBodyStream.WriteAsync(partialBodyReq, 0, partialBodyReq.Length)
            await stalledBodyStream.FlushAsync()

            // Both stalled connections must time out promptly with HTTP 408 Request Timeout.
            using let reader1 = StreamReader(stalledHeaderStream, Encoding.UTF8)
            using let reader2 = StreamReader(stalledBodyStream, Encoding.UTF8)
            let resp1 = await reader1.ReadToEndAsync().WaitAsync(TimeSpan.FromSeconds(3.0))
            let resp2 = await reader2.ReadToEndAsync().WaitAsync(TimeSpan.FromSeconds(3.0))
            Assert.StartsWith("HTTP/1.1 408 ", resp1)
            Assert.Contains("request_timeout", resp1)
            Assert.StartsWith("HTTP/1.1 408 ", resp2)
            Assert.Contains("request_timeout", resp2)

            // Wait briefly for finally blocks to decrement CurrentInflight, then verify /health succeeds with 200.
            let deadline = DateTimeOffset.UtcNow.AddSeconds(2.0)
            while server.CurrentInflight > 0 && DateTimeOffset.UtcNow < deadline {
                await Task.Delay(10)
            }
            Assert.Equal(0, server.CurrentInflight)

            using let healthyClient = SystemOneHttpBackend.CreateUnixSocketHttpClient(boundPath, 10)
            using let healthResp = await healthyClient.GetAsync("http://localhost/health")
            Assert.Equal(200, int32(healthResp.StatusCode))

            server.Stop()
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public async func DecisionClientOverHttpBackend_MultiPermutationWithTemperatureAndBiases_MatchesInProcessWithin1e9() {
        // Configure asymmetric per-slot position bias so permutation branches have genuinely different logits.
        // Calibrating each branch before averaging (true DecisionClient behavior) differs materially from
        // averaging uncalibrated branch probabilities and calibrating afterward.
        let backend = DeterministicLogitBackend()
        backend.SlotPositionBiases = []float64{1.85, -0.95, 0.45}
        backend.SetQuestionLogits("c", map[string, float64]{"alpha": 2.3, "beta": 1.1, "gamma": -0.4})
        backend.SetQuestionLabelMass("c", 0.93)
        backend.SetQuestionLogits("n", map[string, float64]{"true": 1.75, "false": 0.45})
        backend.SetQuestionLabelMass("n", 0.89)

        let inProcessClient = DecisionClient(backend, "jev-1.13.0")
        let req = DecisionRequest.Create(
            "jev-1.13.0",
            "Multi-permutation calibration parity test.",
            NamedQuestion("c", Question.ChoiceFromKeys("Pick option", "alpha", "beta", "gamma")),
            NamedQuestion("n", Question.Noul("Approve?", "Yes", "No"))
        )
        req.Options.Permutations = 2
        req.Options.ChoiceTemperature = 2.4
        req.Options.ChoiceLabelBiases = []float64{0.75, -0.55, 0.25}
        req.Options.NoulTemperature = 1.9
        req.Options.NoulLogitBias = 0.65

        let inProcessResp = inProcessClient.Decide(req)

        using let server = SystemOneServer(inProcessClient, "jev-1.13.0")
        let port = server.Start(0)
        try {
            let httpBackend = SystemOneHttpBackend("http://127.0.0.1:$port/v1/systemone", nil, 15, 0)
            let remoteClient = DecisionClient(httpBackend, "jev-1.13.0")

            let syncRemoteResp = remoteClient.Decide(req)
            let asyncRemoteResp = await remoteClient.DecideAsync(req)

            for remote in[]DecisionResponse{syncRemoteResp, asyncRemoteResp} {
                Assert.Equal(inProcessResp.Usage.Branches, remote.Usage.Branches)
                let expC = inProcessResp.GetAnswer("c")!!
                let actC = remote.GetAnswer("c")!!
                Assert.Equal(expC.SelectedChoice, actC.SelectedChoice)
                Assert.True(
                    Math.Abs(expC.Confidence - actC.Confidence) < 1e-9,
                    "Choice confidence drift: expected=${expC.Confidence}, actual=${actC.Confidence}"
                )
                Assert.True(
                    Math.Abs(expC.EntropyConfidence - actC.EntropyConfidence) < 1e-9,
                    "Choice entropy confidence drift: expected=${expC.EntropyConfidence}, actual=${actC.EntropyConfidence}"
                )
                Assert.True(
                    Math.Abs(expC.TopProbability - actC.TopProbability) < 1e-9,
                    "Choice top probability drift: expected=${expC.TopProbability}, actual=${actC.TopProbability}"
                )
                Assert.True(Math.Abs(expC.LabelMass - actC.LabelMass) < 1e-9)
                for key in expC.ChoiceOrder {
                    let ep = expC.ChoiceProbabilities[key]
                    let ap = actC.ChoiceProbabilities[key]
                    Assert.True(
                        Math.Abs(ep - ap) < 1e-9,
                        "Choice probability drift for '$key': expected=$ep, actual=$ap"
                    )
                }

                let expN = inProcessResp.GetAnswer("n")!!
                let actN = remote.GetAnswer("n")!!
                Assert.True(
                    Math.Abs(expN.NoulValue - actN.NoulValue) < 1e-9,
                    "Noul probability drift: expected=${expN.NoulValue}, actual=${actN.NoulValue}"
                )
                Assert.True(
                    Math.Abs(expN.Confidence - actN.Confidence) < 1e-9,
                    "Noul confidence drift: expected=${expN.Confidence}, actual=${actN.Confidence}"
                )
                Assert.True(
                    Math.Abs(expN.EntropyConfidence - actN.EntropyConfidence) < 1e-9,
                    "Noul entropy confidence drift: expected=${expN.EntropyConfidence}, actual=${actN.EntropyConfidence}"
                )
                Assert.True(Math.Abs(expN.TopProbability - actN.TopProbability) < 1e-9)
                Assert.True(Math.Abs(expN.LabelMass - actN.LabelMass) < 1e-9)
            }

            // Single choice question with Permutations = 2 must report Usage.Branches == 2 (not 1) over both sync and async HTTP.
            let singleChoiceReq = DecisionRequest.Create(
                "jev-1.13.0",
                "Single question branch count test.",
                NamedQuestion("c", Question.ChoiceFromKeys("Pick option", "alpha", "beta", "gamma"))
            )
            singleChoiceReq.Options.Permutations = 2
            let syncSingle = remoteClient.Decide(singleChoiceReq)
            let asyncSingle = await remoteClient.DecideAsync(singleChoiceReq)
            Assert.Equal(2, syncSingle.Usage.Branches)
            Assert.Equal(2, asyncSingle.Usage.Branches)
        } finally {
            server.Stop()
        }
    }

    @Fact
    public func UnixDomainSocket_LongPathStagingLimit_AndNonBlockingFullBacklogProbe() {
        if OperatingSystem.IsWindows() {
            return
        }

        let maxUnixPathBytes = if OperatingSystem.IsMacOS() {
            103
        } else {
            107
        }
        // Staging path adds "/.cXXXXXX/s" (11 bytes) to parentDir.
        let rootDir = MakeShortScratchDir("lp")
        try {
            // 1. Long parent directory right at the maximum safe staged length: binds via staging,
            //    and replacing the published path with a regular file is NEVER deleted on Stop().
            let targetParentLen = maxUnixPathBytes - 11
            let padNeeded = targetParentLen - Encoding.UTF8.GetByteCount(rootDir) - 1
            if padNeeded >= 4 {
                let maxStagedParent = Path.Combine(rootDir, String('p', padNeeded))
                Directory.CreateDirectory(maxStagedParent)
                let stagedPath = Path.Combine(maxStagedParent, "a.sock")
                let client = DecisionClient(DeterministicLogitBackend(), "jev-1.13.0")
                using let server = SystemOneServer(client, "jev-1.13.0")
                let bound = server.StartSocket(stagedPath)
                Assert.Equal(stagedPath, bound)

                // Replace the bound socket path externally with a regular file before stopping.
                let replacementFile = Path.Combine(maxStagedParent, "rep.tmp")
                File.WriteAllText(replacementFile, "keep-me")
                File.Move(replacementFile, stagedPath, true)

                server.Stop()
                Assert.True(File.Exists(stagedPath))
                Assert.Equal("keep-me", File.ReadAllText(stagedPath))
            }

            // 2. Parent directory too long for safe staged binding (even though fullPath itself <= maxUnixPathBytes):
            //    must be rejected with ArgumentOutOfRangeException without touching existing files.
            let overLimitParentLen = maxUnixPathBytes - 7
            let overPad = overLimitParentLen - Encoding.UTF8.GetByteCount(rootDir) - 1
            if overPad >= 4 {
                let tooLongParent = Path.Combine(rootDir, String('q', overPad))
                Directory.CreateDirectory(tooLongParent)
                let unstageablePath = Path.Combine(tooLongParent, "x.sock")
                Assert.True(Encoding.UTF8.GetByteCount(unstageablePath) <= maxUnixPathBytes)

                let client = DecisionClient(DeterministicLogitBackend(), "jev-1.13.0")
                using let server = SystemOneServer(client, "jev-1.13.0")
                Assert.Throws[ArgumentOutOfRangeException](() -> server.StartSocket(unstageablePath))
                Assert.Equal(UnixPathKind.Missing, LocalSocketHttpTransport.ProbeUnixPathKind(unstageablePath))
            }

            // 3. A socket that another program listens on is refused. The probe leaves no connection in its
            //    queue, and with a saturated accept backlog it still fails fast (< 2s) rather than hanging.
            let fullBacklogPath = Path.Combine(rootDir, "backlog.sock")
            using let listenerSock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
            listenerSock.Bind(UnixDomainSocketEndPoint(fullBacklogPath))
            listenerSock.Listen(1)
            using let idleProbeServer = SystemOneServer(
                DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"),
                "jev-1.13.0"
            )
            Assert.Throws[IOException](() -> idleProbeServer.StartSocket(fullBacklogPath))
            Assert.False(listenerSock.Poll(0, SelectMode.SelectRead))

            let heldClients = List[Socket]()
            try {
                for _ in 0 ... 16 {
                    let cli = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
                    cli.Blocking = false
                    try {
                        cli.Connect(UnixDomainSocketEndPoint(fullBacklogPath))
                        heldClients.Add(cli)
                    } catch (ex SocketException) {
                        if ex.SocketErrorCode == SocketError.WouldBlock ||
                            ex.SocketErrorCode == SocketError.InProgress {
                            heldClients.Add(cli)
                            break
                        }
                        cli.Dispose()
                        break
                    }
                }

                let sw = System.Diagnostics.Stopwatch.StartNew()
                using let server = SystemOneServer(
                    DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"),
                    "jev-1.13.0"
                )
                Assert.Throws[IOException](() -> server.StartSocket(fullBacklogPath))
                sw.Stop()
                Assert.True(
                    sw.ElapsedMilliseconds < 2000L,
                    "Expected nonblocking probe to fail fast on full backlog, took ${sw.ElapsedMilliseconds} ms"
                )
                Assert.Equal(UnixPathKind.Socket, LocalSocketHttpTransport.ProbeUnixPathKind(fullBacklogPath))
            } finally {
                for cli in heldClients {
                    try {
                        cli.Dispose()
                    } catch (Exception) { }
                }
            }
        } finally {
            if Directory.Exists(rootDir) {
                Directory.Delete(rootDir, true)
            }
        }
    }

    @Fact
    public async func HttpBackend_TranslatesLowLabelMass502ToNoAnswerWithoutRetrying_WhileRetryingPlain502() {
        // 1. Live server rejecting low label mass (observed 0.5 vs required 0.8) translates to NoAnswer
        //    with exact QuestionId, ObservedMass, and RequiredMass on both sync and async paths.
        let detBackend = DeterministicLogitBackend()
        detBackend.SetQuestionLogits("c", map[string, float64]{"yes": 2.0, "no": 0.5})
        detBackend.SetQuestionLabelMass("c", 0.5)

        let serverClient = DecisionClient(detBackend, "jev-1.13.0")
        using let server = SystemOneServer(serverClient, "jev-1.13.0")
        let port = server.Start(0)
        try {
            let httpBackend = SystemOneHttpBackend("http://127.0.0.1:$port/v1/systemone", nil, 15, 3)
            httpBackend.RetryBaseDelayMs = 1
            let remoteClient = DecisionClient(httpBackend, "jev-1.13.0")

            let req = DecisionRequest.Create(
                "jev-1.13.0",
                "Check label mass threshold.",
                NamedQuestion("c", Question.ChoiceFromKeys("Pick", "yes", "no"))
            )
            req.Options.MinLabelMass = 0.8

            let syncOutcome = remoteClient.TryDecideOutcome(req)
            Assert.Equal(DecisionStatus.NoAnswer, syncOutcome.Status)
            Assert.True(syncOutcome.IsNoAnswer)
            let syncEx = Assert.IsType[LowLabelMassException](syncOutcome.Error)
            Assert.Equal("c", syncEx.QuestionId)
            Assert.True(Math.Abs(syncEx.ObservedMass - 0.5) < 1e-9)
            Assert.True(Math.Abs(syncEx.RequiredMass - 0.8) < 1e-9)

            let asyncOutcome = await remoteClient.TryDecideAsync(req)
            Assert.Equal(DecisionStatus.NoAnswer, asyncOutcome.Status)
            Assert.True(asyncOutcome.IsNoAnswer)
            let asyncEx = Assert.IsType[LowLabelMassException](asyncOutcome.Error)
            Assert.Equal("c", asyncEx.QuestionId)
            Assert.True(Math.Abs(asyncEx.ObservedMass - 0.5) < 1e-9)
            Assert.True(Math.Abs(asyncEx.RequiredMass - 0.8) < 1e-9)
        } finally {
            server.Stop()
        }

        // 2. Structured 502 low_label_mass is never retried (CallCount == 1 per call),
        //    whereas a plain proxy 502 Bad Gateway still retries and succeeds.
        let lowMassJson = "{\"error\":\"Low label mass\",\"code\":\"low_label_mass\",\"question\":\"c\",\"label_mass\":0.5,\"min_label_mass\":0.8}"
        using let lowHandler = ScriptedHttpMessageHandler()
        lowHandler.Responses.Add((HttpStatusCode.BadGateway, lowMassJson, 0))
        using let lowHttp = HttpClient(lowHandler)
        let lowHttpBackend = SystemOneHttpBackend(lowHttp, "http://127.0.0.1:19999/v1/systemone", nil, 3)
        lowHttpBackend.RetryBaseDelayMs = 1
        let lowClient = DecisionClient(lowHttpBackend, "jev-1.13.0")

        let req2 = DecisionRequest.Create(
            "jev-1.13.0",
            "Test retry behavior.",
            NamedQuestion("c", Question.ChoiceFromKeys("Pick", "yes", "no"))
        )
        req2.Options.MinLabelMass = 0.8

        let syncLow = lowClient.TryDecideOutcome(req2)
        Assert.Equal(DecisionStatus.NoAnswer, syncLow.Status)
        Assert.Equal(1, lowHandler.CallCount)

        let asyncLow = await lowClient.TryDecideAsync(req2)
        Assert.Equal(DecisionStatus.NoAnswer, asyncLow.Status)
        Assert.Equal(2, lowHandler.CallCount)

        let okJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"c\":{\"type\":\"choice\",\"choice\":\"yes\",\"confidence\":0.9,\"probabilities\":{\"yes\":0.95,\"no\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"
        using let plain502Handler = ScriptedHttpMessageHandler()
        plain502Handler.Responses.Add((HttpStatusCode.BadGateway, "upstream bad gateway", 0))
        plain502Handler.Responses.Add((HttpStatusCode.OK, okJson, 0))
        using let plain502Http = HttpClient(plain502Handler)
        let plain502Backend = SystemOneHttpBackend(plain502Http, "http://127.0.0.1:19999/v1/systemone", nil, 2)
        plain502Backend.RetryBaseDelayMs = 1
        let plain502Client = DecisionClient(plain502Backend, "jev-1.13.0")

        let recovered = await plain502Client.TryDecideAsync(req2)
        Assert.Equal(DecisionStatus.Succeeded, recovered.Status)
        Assert.Equal(2, plain502Handler.CallCount)
    }

    @Fact
    public func ExclusiveStagingDirectory_SkipsPreexistingDirsAndSymlinks_AndEnforces0700() {
        if OperatingSystem.IsWindows() {
            return
        }

        let scratchDir = MakeShortScratchDir("stg")
        try {
            let maxUnixPathBytes = if OperatingSystem.IsMacOS() {
                103
            } else {
                107
            }

            // Pre-create a world-readable directory and a symlink colliding with the first two candidate names.
            let preExistingDir = Path.Combine(scratchDir, ".c000001")
            Directory.CreateDirectory(preExistingDir)
            File.SetUnixFileMode(
                preExistingDir,
                UnixFileMode.UserRead |
                UnixFileMode.UserWrite |
                UnixFileMode.UserExecute |
                UnixFileMode.GroupRead |
                UnixFileMode.GroupExecute |
                UnixFileMode.OtherRead |
                UnixFileMode.OtherExecute
            )
            let preExistingSym = Path.Combine(scratchDir, ".c000002")
            File.CreateSymbolicLink(preExistingSym, preExistingDir)

            let candidates = []string{".c000001", ".c000002", ".c000003"}
            var attempt = 0
            let created = LocalSocketHttpTransport.CreateExclusiveStagingDirectory(
                scratchDir,
                maxUnixPathBytes,
                () -> {
                    let chosen = candidates[Math.Min(attempt, candidates.Length - 1)]
                    attempt = attempt + 1
                    return chosen
                }
            )

            Assert.Equal(Path.Combine(scratchDir, ".c000003"), created)
            Assert.Equal(3, attempt)
            Assert.Equal(
                UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute,
                File.GetUnixFileMode(created)
            )
            Assert.Equal(UnixPathKind.Directory, LocalSocketHttpTransport.ProbeUnixPathKind(created))

            // Exhausting all retries on collisions must fail with IOException and never reuse the pre-existing dir.
            Assert.Throws[IOException](
                () -> LocalSocketHttpTransport.CreateExclusiveStagingDirectory(
                    scratchDir,
                    maxUnixPathBytes,
                    () -> ".c000001"
                )
            )
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public async func HttpBackend_RejectsUnrequestedUpstreamChoiceKey_WithoutRecalibratingValidAnswers() {
        let req = DecisionRequest.Create(
            "jev-1.13.0",
            "Pick between a and b.",
            NamedQuestion("c", Question.ChoiceFromKeys("Pick", "a", "b"))
        )

        let rogueJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"c\":{\"type\":\"choice\",\"choice\":\"outside\",\"confidence\":0.9,\"probabilities\":{\"a\":0.95,\"b\":0.05}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"

        // 1. Direct parser rejects unrequested choice key with 502 DecisionValidationException.
        let parseEx = Assert.Throws[DecisionValidationException](
            () -> SystemOneHttpBackend.ParseSystemOneResponse(rogueJson, req)
        )
        Assert.Equal(502, parseEx.StatusCode)
        Assert.Contains("outside", parseEx.Message)

        // 2. Both sync and async DecisionClient(SystemOneHttpBackend) passthrough paths reject it.
        using let rogueHandler = ScriptedHttpMessageHandler()
        rogueHandler.Responses.Add((HttpStatusCode.OK, rogueJson, 0))
        rogueHandler.Responses.Add((HttpStatusCode.OK, rogueJson, 0))
        using let rogueHttp = HttpClient(rogueHandler)
        let rogueBackend = SystemOneHttpBackend(rogueHttp, "http://127.0.0.1:19999/v1/systemone", nil, 0)
        let client = DecisionClient(rogueBackend, "jev-1.13.0")

        let syncOutcome = client.TryDecideOutcome(req)
        Assert.Equal(DecisionStatus.Failed, syncOutcome.Status)
        Assert.IsType[DecisionValidationException](syncOutcome.Error)

        let asyncOutcome = await client.TryDecideAsync(req)
        Assert.Equal(DecisionStatus.Failed, asyncOutcome.Status)
        Assert.IsType[DecisionValidationException](asyncOutcome.Error)

        // 3. Valid requested choice key is preserved verbatim without recalibration.
        let validJson = "{\"model\":\"jev-1.13.0\",\"answers\":{\"c\":{\"type\":\"choice\",\"choice\":\"b\",\"confidence\":0.6,\"probabilities\":{\"a\":0.2,\"b\":0.8}}},\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}"
        let validResp = SystemOneHttpBackend.ParseSystemOneResponse(validJson, req)
        Assert.Equal("b", validResp.GetAnswer("c")!!.SelectedChoice)
        Assert.Equal(0.6, validResp.GetAnswer("c")!!.Confidence, 6)
    }

    @Fact
    public func SubnormalTemperature_IsRejectedByServer422_AndProducesFiniteProbabilitiesInSoftmax() {
        // 1. Shared DecisionMath.SoftmaxWithBias stays finite (no NaN) even at subnormal 1e-320.
        let pDistinct = DecisionMath.SoftmaxWithBias([]float64{2.0, 1.0}, 1e-320)
        Assert.Equal(2, pDistinct.Length)
        Assert.False(Double.IsNaN(pDistinct[0]) || Double.IsInfinity(pDistinct[0]))
        Assert.False(Double.IsNaN(pDistinct[1]) || Double.IsInfinity(pDistinct[1]))
        Assert.Equal(1.0, pDistinct[0], 12)
        Assert.Equal(0.0, pDistinct[1], 12)

        let pTied = DecisionMath.Softmax([]float64{1.5, 1.5, 0.5}, 1e-320)
        Assert.Equal(0.5, pTied[0], 12)
        Assert.Equal(0.5, pTied[1], 12)
        Assert.Equal(0.0, pTied[2], 12)

        // 1b. Large finite biases + large temperature (T > 1.0) scale before subtraction so
        //     logits=[2, 1], biases=[1e308, -1e308], T=1e308 evaluates ~[-1, +1] -> [0.1192029..., 0.8807970...].
        let pLarge = DecisionMath.SoftmaxWithBias([]float64{2.0, 1.0}, 1e308, []float64{1e308, -1e308})
        let expected0 = Math.Exp(-2.0) / (Math.Exp(-2.0) + 1.0)
        let expected1 = 1.0 / (Math.Exp(-2.0) + 1.0)
        Assert.Equal(2, pLarge.Length)
        Assert.True(Math.Abs(pLarge[0] - expected0) < 1e-12)
        Assert.True(Math.Abs(pLarge[1] - expected1) < 1e-12)

        // 2. SystemOneServer rejects subnormal temperatures (1e-320) on all three temperature fields with 422.
        let backend = DeterministicLogitBackend()
        using let server = SystemOneServer(DecisionClient(backend, "jev-1.13.0"), "jev-1.13.0")
        for field in[]string{"choice_temperature", "score_temperature", "noul_temperature"} {
            let badJson = "{\"model\":\"jev-1.13.0\",\"state\":\"test\",\"$field\":1e-320,\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"Ok?\"}}}"
            let (status, _, body) = server.HandleRawRequest("POST", "/v1/systemone", nil, badJson)
            Assert.Equal(422, status)
            Assert.Contains(field, body)
        }
    }

    @Fact
    public async func TryReadHttpRequest_OversizedContentLength_AboveInt32_IsRejectedWithBounded413() {
        // A Content-Length above Int32.MaxValue would wrap the int32 body length into a negative
        // array allocation. The body limit is capped at a supported maximum so such requests are
        // rejected with a bounded 413 instead of overflowing or allocating unbounded memory.
        let oversized = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2147483648\r\n\r\n"
        let oversizedBytes = Encoding.UTF8.GetBytes(oversized)
        using let oversizedStream = MemoryStream(oversizedBytes)
        let oversizedResult = await LocalSocketHttpTransport.TryReadHttpRequestAsync(oversizedStream, 4294967296L)
        Assert.Equal(413, oversizedResult.ErrorStatusCode)

        // A body within the capped limit still parses normally (the cap does not over-reject).
        let normal = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\nhello world"
        let normalBytes = Encoding.UTF8.GetBytes(normal)
        using let normalStream = MemoryStream(normalBytes)
        let normalResult = await LocalSocketHttpTransport.TryReadHttpRequestAsync(normalStream, 4294967296L)
        Assert.Equal(0, normalResult.ErrorStatusCode)
        Assert.Equal("hello world", normalResult.Body)
    }

    @Fact
    public func DispatchGate_BoundsDispatchedConnections_AndRejectsExcess() {
        // The accept boundary bounds concurrently dispatched connection tasks at MaxInflight plus a
        // small backlog, so a connection flood cannot accumulate unbounded queued tasks before
        // MaxInflight admission rejects them.
        using let server = SystemOneServer(DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"), "jev-1.13.0")
        server.MaxInflight = 2
        // The dispatch backlog is 16, so the cap is MaxInflight + 16 = 18 slots.
        for i in 0 ... 18 {
            Assert.True(server.TryAcquireDispatchSlot())
        }
        // The next connection exceeds the cap and is rejected at the accept boundary.
        Assert.False(server.TryAcquireDispatchSlot())
        // Releasing a slot lets the next accepted connection through.
        server.ReleaseDispatchSlot()
        Assert.True(server.TryAcquireDispatchSlot())
        // Release every held slot so the counter is left balanced.
        for i in 0 ... 18 {
            server.ReleaseDispatchSlot()
        }

        // Negative MaxInflight clamps to 0 rather than reducing the backlog cap below DispatchBacklog.
        server.MaxInflight = -5
        for i in 0 ... 16 {
            Assert.True(server.TryAcquireDispatchSlot())
        }
        Assert.False(server.TryAcquireDispatchSlot())
        for i in 0 ... 16 {
            server.ReleaseDispatchSlot()
        }
    }

    @Fact
    public async func HttpAcceptLoop_RejectsWith503_WhenDispatchGateIsSaturated_AndReleasesSlotAfterCompletion() {
        using let server = SystemOneServer(DecisionClient(DeterministicLogitBackend(), "jev-1.13.0"), "jev-1.13.0")
        server.MaxInflight = 2
        let port = server.Start(0)
        using let httpClient = HttpClient()
        let url = "http://127.0.0.1:$port/health"

        var held = 0
        try {
            // Saturate all 18 dispatch slots (MaxInflight=2 + DispatchBacklog=16).
            for i in 0 ... 18 {
                Assert.True(server.TryAcquireDispatchSlot())
                held = held + 1
            }

            // While saturated, the live HTTP accept loop rejects excess requests with 503.
            using let rejected = await httpClient.GetAsync(url)
            Assert.Equal(HttpStatusCode.ServiceUnavailable, rejected.StatusCode)

            // Free exactly one slot. Receiving the body can precede the dispatcher's finally block.
            server.ReleaseDispatchSlot()
            held = held - 1

            for _ in 0 ... 2 {
                using let ok = await httpClient.GetAsync(url)
                Assert.Equal(HttpStatusCode.OK, ok.StatusCode)
                let elapsed = System.Diagnostics.Stopwatch.StartNew()
                while server.CurrentDispatched > int64(held) && elapsed.ElapsedMilliseconds < 2000L {
                    await Task.Delay(10)
                }
                Assert.Equal(int64(held), server.CurrentDispatched)
            }
        } finally {
            for i in 0 ... held {
                server.ReleaseDispatchSlot()
            }
            server.Stop()
        }
    }
}
