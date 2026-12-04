package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Net
import System.Net.Http
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

@CollectionDefinition("LlamaRuntimeProcessState", DisableParallelization: true)
public class LlamaRuntimeProcessStateCollection { }

internal class RecordingCiderLogger : ICiderLogger {
    private let syncLock object = Object()
    private let entries List[CiderLogEntry] = List[CiderLogEntry]()

    public func Log(level CiderLogLevel, category string, message string) {
        lock syncLock {
            entries.Add(CiderLogEntry(level, category, message))
        }
    }

    public func Snapshot()[]CiderLogEntry {
        lock syncLock {
            return entries.ToArray()
        }
    }

    public prop Count int32 {
        get {
            lock syncLock {
                return entries.Count
            }
        }
    }
}

internal class StaticSequenceHttpHandler(responses[]HttpResponseMessage) : HttpMessageHandler {
    private var idx int32 = 0
    public let CapturedRequests List[string] = List[string]()

    protected override func Send(request HttpRequestMessage, cancellationToken CancellationToken) HttpResponseMessage {
        let body = if let content = request.Content {
            content.ReadAsStringAsync(cancellationToken).GetAwaiter().GetResult()
        } else {
            ""
        }
        CapturedRequests.Add(body)
        let current = Math.Min(idx, responses.Length - 1)
        idx = idx + 1
        return responses[current]
    }

    protected override func SendAsync(request HttpRequestMessage, cancellationToken CancellationToken) Task[
        HttpResponseMessage
    ] {
        return Task.FromResult(Send(request, cancellationToken))
    }
}

@Collection("LlamaRuntimeProcessState")
public class ExplicitConfigAndLoggingTests {
    shared {
        private func MakeFakeOllamaRoot() string {
            let root = Path.Combine(
                AppContext.BaseDirectory,
                "explicit-config-test-ollama-" + Guid.NewGuid().ToString("N")
            )
            let manifestDir = Path.Combine(root, "manifests", "registry.ollama.ai", "library", "qwen3")
            let blobsDir = Path.Combine(root, "blobs")
            Directory.CreateDirectory(manifestDir)
            Directory.CreateDirectory(blobsDir)
            let digestHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            let blobPath = Path.Combine(blobsDir, "sha256-$digestHex")
            File.WriteAllBytes(blobPath, []uint8{0x47, 0x47, 0x55, 0x46})
            let manifestJson = `{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:` +
                digestHex +
                `"}]}`
            File.WriteAllText(Path.Combine(manifestDir, "0.6b"), manifestJson)
            return root
        }

        private func WithAmbientEnvAndCapturedStderr(ollamaRoot string, action(StringWriter) -> void) {
            let keys = []string{
                "CIDER_LLAMA_BACKEND",
                "CIDER_LLAMA_DEVICE",
                "CIDER_LLAMA_QUIET",
                "CIDER_LLAMA_LIB",
                "GGML_BACKEND_PATH",
                "CIDER_API_KEY",
                "OLLAMA_MODELS"
            }
            let saved = [keys.Length]string?
            for i in 0 ... keys.Length {
                saved[i] = Environment.GetEnvironmentVariable(keys[i])
            }
            let prevErr = Console.Error
            let prevLogger = LlamaRuntime.Logger
            using let sw = StringWriter()

            try {
                Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", "nosuchbackend")
                Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", "NoSuchDevice99")
                Environment.SetEnvironmentVariable("CIDER_LLAMA_QUIET", "0")
                Environment.SetEnvironmentVariable("CIDER_LLAMA_LIB", "/nonexistent/libllama.so")
                Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", "/nonexistent/libggml-fake.so")
                Environment.SetEnvironmentVariable("CIDER_API_KEY", "ambient-secret-token")
                Environment.SetEnvironmentVariable("OLLAMA_MODELS", ollamaRoot)
                Console.SetError(sw)
                LlamaRuntime.SetLogger(nil)
                action(sw)
            } finally {
                LlamaRuntime.SetLogger(prevLogger)
                Console.SetError(prevErr)
                for i in 0 ... keys.Length {
                    Environment.SetEnvironmentVariable(keys[i], saved[i])
                }
            }
        }

        private func SyntheticCpuOnlyDevices()[]LlamaDeviceInfo -> []LlamaDeviceInfo{
            LlamaDeviceInfo("CPU", "Host CPU", "CPU", LlamaDeviceKind.Cpu, 0L, 0L, nint(1))
        }

        private func SyntheticCpuAndVulkanDevices()[]LlamaDeviceInfo -> []LlamaDeviceInfo{
            LlamaDeviceInfo("CPU", "Host CPU", "CPU", LlamaDeviceKind.Cpu, 0L, 0L, nint(1)),
            LlamaDeviceInfo(
                "Vulkan0",
                "Test Vulkan GPU",
                "Vulkan",
                LlamaDeviceKind.Gpu,
                8L * 1024L * 1024L * 1024L,
                8L * 1024L * 1024L * 1024L,
                nint(2)
            )
        }
    }

    @Fact
    public func ExplicitMode_IgnoresAllAmbientEnvVars_AndNeverWritesToStderr() {
        let fakeOllamaRoot = ExplicitConfigAndLoggingTests.MakeFakeOllamaRoot()
        try {
            ExplicitConfigAndLoggingTests.WithAmbientEnvAndCapturedStderr(
                fakeOllamaRoot,
                stderrCapture -> {
                    let logger = RecordingCiderLogger()

                    // 1. LlamaDeviceOptions explicit CPU ignores CIDER_LLAMA_BACKEND / CIDER_LLAMA_DEVICE.
                    let cpuOpts = LlamaDeviceOptions.ExplicitCpu(logger)
                    let cpuPlacement = LlamaRuntime.SelectCore(
                        cpuOpts,
                        ExplicitConfigAndLoggingTests.SyntheticCpuAndVulkanDevices(),
                        nil
                    )
                    Assert.False(cpuPlacement.UsesGpu)
                    Assert.False(cpuPlacement.IsFallback)
                    Assert.Equal("cpu", cpuPlacement.BackendLabel)

                    // 2. LlamaDeviceOptions explicit Auto selects Vulkan0 despite CIDER_LLAMA_DEVICE=NoSuchDevice99.
                    let autoOpts = LlamaDeviceOptions.Auto(-1)
                    autoOpts.ExplicitConfiguration = true
                    autoOpts.Logger = logger
                    let gpuPlacement = LlamaRuntime.SelectCore(
                        autoOpts,
                        ExplicitConfigAndLoggingTests.SyntheticCpuAndVulkanDevices(),
                        nil
                    )
                    Assert.True(gpuPlacement.UsesGpu)
                    Assert.False(gpuPlacement.IsFallback)
                    Assert.Equal("vulkan", gpuPlacement.BackendLabel)
                    Assert.Equal("Vulkan0", gpuPlacement.Devices[0].Name)

                    // 3. Explicit mode NEVER falls back silently from GPU to CPU; throws and logs to hook only.
                    let ex = Assert.Throws[InvalidOperationException](
                        () -> LlamaRuntime.SelectCore(
                            autoOpts,
                            ExplicitConfigAndLoggingTests.SyntheticCpuOnlyDevices(),
                            nil
                        )
                    )
                    Assert.Contains("Explicit configuration disables silent GPU-to-CPU fallback", ex.Message)

                    let namedGpuOpts = LlamaDeviceOptions.ExplicitGpu("vulkan", -1, logger)
                    Assert.Throws[InvalidOperationException](
                        () -> LlamaRuntime.SelectCore(
                            namedGpuOpts,
                            ExplicitConfigAndLoggingTests.SyntheticCpuOnlyDevices(),
                            nil
                        )
                    )

                    let entries = logger.Snapshot()
                    Assert.True(entries.Length >= 2)
                    Assert.Equal(CiderLogLevel.Error, entries[0].Level)
                    Assert.Equal("Cider.Native", entries[0].Category)

                    // 4. Non-explicit mode DOES observe ambient CIDER_LLAMA_BACKEND/DEVICE (proving the env vars were active).
                    let legacyOpts = LlamaDeviceOptions.Auto(-1)
                    legacyOpts.Logger = logger
                    let legacyPlacement = LlamaRuntime.SelectCore(
                        legacyOpts,
                        ExplicitConfigAndLoggingTests.SyntheticCpuAndVulkanDevices(),
                        nil
                    )
                    Assert.False(legacyPlacement.UsesGpu)
                    Assert.True(legacyPlacement.IsFallback)
                    Assert.Contains("NoSuchDevice99", legacyPlacement.FallbackReason!!)

                    // 5. Explicit mode with no logger also writes ZERO output to Console.Error.
                    let silentExplicitOpts = LlamaDeviceOptions.Auto(-1)
                    silentExplicitOpts.ExplicitConfiguration = true
                    Assert.Throws[InvalidOperationException](
                        () -> LlamaRuntime.SelectCore(
                            silentExplicitOpts,
                            ExplicitConfigAndLoggingTests.SyntheticCpuOnlyDevices(),
                            nil
                        )
                    )

                    // 6. ServerCliOptions with --explicit-config ignores CIDER_API_KEY env var.
                    let cliExplicit = ServerCliOptions.Parse(
                        []string{"--explicit-config", "--backend", "deterministic", "--model", "explicit-model"}
                    )
                    Assert.Null(cliExplicit.ResolveApiKey())

                    // Contrast: without --explicit-config, CIDER_API_KEY is picked up.
                    let cliLegacy = ServerCliOptions.Parse([]string{"--backend", "deterministic"})
                    Assert.Equal("ambient-secret-token", cliLegacy.ResolveApiKey())

                    // Zero output reached Console.Error throughout the entire test!
                    Assert.Equal("", stderrCapture.ToString())
                }
            )
        } finally {
            if Directory.Exists(fakeOllamaRoot) {
                Directory.Delete(fakeOllamaRoot, true)
            }
        }
    }

    @Fact
    public func ExplicitMode_RejectsOllamaTagsAndRelativePaths_AcrossNativeBackends() {
        let fakeOllamaRoot = ExplicitConfigAndLoggingTests.MakeFakeOllamaRoot()
        let relativeName = "relative-explicit-test-" + Guid.NewGuid().ToString("N") + ".gguf"
        let fullTempFile = Path.Combine(Environment.CurrentDirectory, relativeName)
        File.WriteAllBytes(fullTempFile, []uint8{0x47, 0x47, 0x55, 0x46})
        try {
            ExplicitConfigAndLoggingTests.WithAmbientEnvAndCapturedStderr(
                fakeOllamaRoot,
                stderrCapture -> {
                    // Sanity check: non-explicit OllamaBlobResolver resolves the fake tag from OLLAMA_MODELS.
                    let nonExplicitResolved = OllamaBlobResolver.TryResolveGgufPath("qwen3:0.6b")
                    Assert.NotNull(nonExplicitResolved)

                    // Explicit path resolver rejects Ollama tags and relative paths, accepts absolute existing file.
                    Assert.Null(OllamaBlobResolver.TryResolveExplicitGgufPath("qwen3:0.6b"))
                    Assert.Null(OllamaBlobResolver.TryResolveExplicitGgufPath(relativeName))
                    Assert.Equal(
                        Path.GetFullPath(fullTempFile),
                        OllamaBlobResolver.TryResolveExplicitGgufPath(fullTempFile)
                    )
                    Assert.Equal(
                        Path.GetFullPath(fullTempFile),
                        OllamaBlobResolver.ResolveExplicitGgufPath(fullTempFile)
                    )

                    Assert.Throws[ArgumentException](() -> OllamaBlobResolver.ResolveExplicitGgufPath("qwen3:0.6b"))
                    Assert.Throws[ArgumentException](() -> OllamaBlobResolver.ResolveExplicitGgufPath(relativeName))
                    Assert.Throws[FileNotFoundException](
                        () -> OllamaBlobResolver.ResolveExplicitGgufPath(
                            Path.Combine(fakeOllamaRoot, "does-not-exist.gguf")
                        )
                    )

                    // LlamaCppBackend rejects Ollama tag, relative path, and modelsRoot in explicit mode.
                    Assert.Throws[ArgumentException](() -> LlamaCppBackend("qwen3:0.6b", explicitConfiguration: true))
                    Assert.Throws[ArgumentException](() -> LlamaCppBackend(relativeName, explicitConfiguration: true))
                    Assert.Throws[ArgumentException](
                        () -> LlamaCppBackend(fullTempFile, modelsRoot: fakeOllamaRoot, explicitConfiguration: true)
                    )
                    Assert.Null(LlamaCppBackend.TryCreate("qwen3:0.6b", explicitConfiguration: true))
                    Assert.Null(LlamaCppBackend.TryCreate(relativeName, explicitConfiguration: true))

                    // LlamaSession rejects Ollama tag, relative path, and modelsRoot in explicit mode.
                    Assert.Throws[ArgumentException](() -> LlamaSession("qwen3:0.6b", explicitConfiguration: true))
                    Assert.Throws[ArgumentException](() -> LlamaSession(relativeName, explicitConfiguration: true))
                    Assert.Throws[ArgumentException](
                        () -> LlamaSession(fullTempFile, modelsRoot: fakeOllamaRoot, explicitConfiguration: true)
                    )
                    Assert.Null(LlamaSession.TryCreate("qwen3:0.6b", explicitConfiguration: true))
                    Assert.Null(LlamaSession.TryCreate(relativeName, explicitConfiguration: true))

                    // Qwen3ManagedBackend rejects Ollama tag and relative path in explicit mode.
                    Assert.Throws[ArgumentException](
                        () -> Qwen3ManagedBackend("qwen3:0.6b", explicitConfiguration: true)
                    )
                    Assert.Throws[ArgumentException](
                        () -> Qwen3ManagedBackend.FromFile(relativeName, explicitConfiguration: true)
                    )
                    Assert.Throws[ArgumentException](
                        () -> Qwen3ManagedBackend.FromModelOrPath("qwen3:0.6b", explicitConfiguration: true)
                    )

                    Assert.Equal("", stderrCapture.ToString())
                }
            )
        } finally {
            if File.Exists(fullTempFile) {
                File.Delete(fullTempFile)
            }
            if Directory.Exists(fakeOllamaRoot) {
                Directory.Delete(fakeOllamaRoot, true)
            }
        }
    }

    @Fact
    public func ExplicitMode_HttpAndOllamaBackends_AndDecisionClient_RejectImplicitDefaults() {
        let logger = RecordingCiderLogger()

        // 1. SystemOneHttpBackend rejects missing, blank, or relative endpointUrl in explicit mode.
        Assert.Throws[ArgumentException](() -> SystemOneHttpBackend(explicitConfiguration: true))
        Assert.Throws[ArgumentException](() -> SystemOneHttpBackend(endpointUrl: "", explicitConfiguration: true))
        Assert.Throws[ArgumentException](() -> SystemOneHttpBackend(endpointUrl: "   ", explicitConfiguration: true))
        Assert.Throws[ArgumentException](
            () -> SystemOneHttpBackend(endpointUrl: "/v1/systemone", explicitConfiguration: true)
        )
        let badOpts = SystemOneHttpBackendOptions()
        badOpts.ExplicitConfiguration = true
        Assert.Throws[ArgumentException](() -> SystemOneHttpBackend(badOpts))

        // 2. SystemOneHttpBackend rejects implicit default model ("jev-latest" on raw DecisionRequest) unless explicitly set.
        let okJson = "{\"model\":\"explicit-model\",\"answers\":{\"q\":{\"noul\":0.85,\"confidence\":0.7,\"label_mass\":0.98}}}"
        using let retryResp = HttpResponseMessage(HttpStatusCode.ServiceUnavailable)
        retryResp.Content = StringContent("{\"error\":\"busy\"}", Encoding.UTF8, "application/json")
        using let okResp = HttpResponseMessage(HttpStatusCode.OK)
        okResp.Content = StringContent(okJson, Encoding.UTF8, "application/json")
        using let handler = StaticSequenceHttpHandler([]HttpResponseMessage{retryResp, okResp})
        using let httpClient = HttpClient(handler)

        let httpOpts = SystemOneHttpBackendOptions()
        httpOpts.EndpointUrl = "http://127.0.0.1:18080/v1/systemone"
        httpOpts.ExplicitConfiguration = true
        httpOpts.MaxRetries = 1
        httpOpts.RetryBaseDelayMs = 1
        httpOpts.Logger = logger

        let httpBackend = SystemOneHttpBackend(httpClient, httpOpts)
        let implicitModelReq = DecisionRequest()
        implicitModelReq.State = StateValue.FromText("context")
        implicitModelReq.Questions = []NamedQuestion{NamedQuestion("q", Question.Noul("Is it true?"))}
        // Note: implicitModelReq.Model is still default "jev-latest" (never explicitly assigned).
        Assert.Throws[DecisionValidationException](() -> httpBackend.DecidePassthrough(implicitModelReq))

        // Explicitly setting Model succeeds and routes retry warning to logger!
        let explicitReq = DecisionRequest.Create(
            "explicit-model",
            "context",
            NamedQuestion("q", Question.Noul("Is it true?"))
        )
        let resp = httpBackend.DecidePassthrough(explicitReq)
        Assert.Equal("explicit-model", resp.Model)
        Assert.Equal(2, handler.CapturedRequests.Count)
        Assert.Contains("\"model\":\"explicit-model\"", handler.CapturedRequests[0])

        var sawWarning = false
        for entry in logger.Snapshot() {
            if entry.Category == "Cider.SystemOneHttpBackend" && entry.Level == CiderLogLevel.Warning {
                sawWarning = true
            }
        }
        Assert.True(sawWarning)

        // 3. OllamaRawBackend rejects missing/blank/relative baseUrl in explicit mode.
        Assert.Throws[ArgumentException](() -> OllamaRawBackend(explicitConfiguration: true))
        Assert.Throws[ArgumentException](() -> OllamaRawBackend(baseUrl: "", explicitConfiguration: true))
        Assert.Throws[ArgumentException](
            () -> OllamaRawBackend(baseUrl: "localhost:11434", explicitConfiguration: true)
        )
        let explicitOllama = OllamaRawBackend("http://127.0.0.1:11434", explicitConfiguration: true, logger: logger)
        let planned = PromptPlanner.Plan(implicitModelReq)
        Assert.Throws[DecisionValidationException](() -> explicitOllama.ScoreBatch(planned, implicitModelReq))

        // 4. DecisionClient rejects missing defaultModel in explicit mode and rejects implicit request model.
        let det = DeterministicLogitBackend()
        Assert.Throws[ArgumentException](() -> DecisionClient(det, explicitConfiguration: true))
        Assert.Throws[ArgumentException](() -> DecisionClient(det, "", explicitConfiguration: true))
        let explicitClient = DecisionClient(det, "my-explicit-model", true, logger)
        Assert.Throws[DecisionValidationException](() -> explicitClient.Decide(implicitModelReq))
        let detResp = explicitClient.Decide(explicitReq)
        Assert.Equal("my-explicit-model", explicitClient.DefaultModel)
        Assert.Equal("cider-deterministic-1.0", detResp.Model)
        let noulProb = explicitClient.DecideNoul("context", "Is it true?")
        Assert.True(noulProb >= 0.0 && noulProb <= 1.0)
    }

    @Fact
    public func ServerCliOptions_ExplicitConfig_ValidatesRequiredFlagsAndDisablesFallback() {
        // Missing --backend fails
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--explicit-config"}))

        // Missing --model fails
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "deterministic"})
        )

        // llamacpp requires explicit absolute --gguf (rejects missing, Ollama tag, and relative path)
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "llamacpp", "--model", "qwen3"})
        )
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse(
                []string{"--explicit-config", "--backend", "llamacpp", "--model", "qwen3", "--gguf", "qwen3:0.6b"}
            )
        )
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse(
                []string{"--explicit-config", "--backend", "llamacpp", "--model", "qwen3", "--gguf", "./qwen3.gguf"}
            )
        )

        // ollama requires explicit --ollama-url
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "ollama", "--model", "qwen3"})
        )

        // systemone requires explicit --upstream-url
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "systemone", "--model", "qwen3"})
        )

        // Valid llamacpp explicit GPU config disables silent CPU fallback (sets RequireGpu = true).
        let absPath = Path.Combine(AppContext.BaseDirectory, "model.gguf")
        let gpuCli = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "llamacpp",
                "--model",
                "qwen3",
                "--gguf",
                absPath,
                "--llama-backend",
                "vulkan"
            }
        )
        Assert.True(gpuCli.ExplicitConfig)
        Assert.True(gpuCli.RequireGpu)
        let gpuDevOpts = gpuCli.BuildLlamaDeviceOptions()
        Assert.True(gpuDevOpts.ExplicitConfiguration)
        Assert.True(gpuDevOpts.RequireGpu)
        Assert.Equal("vulkan", gpuDevOpts.Backend)

        // Valid llamacpp explicit CPU config keeps RequireGpu = false while forwarding ExplicitConfiguration = true.
        let cpuCli = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "llamacpp",
                "--model",
                "qwen3",
                "--gguf",
                absPath,
                "--llama-backend",
                "cpu"
            }
        )
        Assert.True(cpuCli.ExplicitConfig)
        Assert.False(cpuCli.RequireGpu)
        let cpuDevOpts = cpuCli.BuildLlamaDeviceOptions()
        Assert.True(cpuDevOpts.ExplicitConfiguration)
        Assert.False(cpuDevOpts.RequireGpu)
        Assert.Equal("cpu", cpuDevOpts.Backend)

        // Valid ollama and systemone explicit configs succeed.
        let ollamaCli = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "ollama",
                "--model",
                "qwen3",
                "--ollama-url",
                "http://127.0.0.1:11434"
            }
        )
        Assert.True(ollamaCli.ExplicitConfig)
        Assert.Equal("http://127.0.0.1:11434", ollamaCli.OllamaUrl)

        let upstreamCli = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "systemone",
                "--model",
                "qwen3",
                "--upstream-url",
                "http://127.0.0.1:8080/v1/systemone"
            }
        )
        Assert.True(upstreamCli.ExplicitConfig)
        Assert.Equal("http://127.0.0.1:8080/v1/systemone", upstreamCli.UpstreamUrl)
    }

    @Fact
    public func FlushNativeLogs_WhenQueueIsFull_DeliversContinuationEntry_AndNeverHangs() {
        // Gate every logger delivery so the delivery worker parks on the first queued entry
        // and the queue stays full while the test arranges a protected backlog.
        let gate = ManualResetEventSlim(false)
        let workerParked = ManualResetEventSlim(false)
        let flushEnqueued = ManualResetEventSlim(false)
        let received = List[CiderLogEntry]()
        let receivedLock object = Object()
        let gateLogger = DelegateCiderLogger.FromEntryCallback(entry -> {
            workerParked.Set()
            gate.Wait()
            lock receivedLock {
                received.Add(entry)
            }
        })

        let prevLogger = LlamaRuntime.Logger
        try {
            // Shrink the delivery cap so the queue-full path is reachable without an 8K backlog.
            LlamaLogDispatcher.QueuedEntryCapForTests = 4
            LlamaRuntime.SetLogger(gateLogger)
            LlamaLogDispatcher.FlushEntriesEnqueuedForTests = () -> flushEnqueued.Set()

            // Park the delivery worker on the gate so the queue stops draining.
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "seed\n")
            Assert.True(workerParked.Wait(30000))

            // Fill the queue back up to its cap while the worker is parked.
            for i in 0 ... 4 {
                LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "filler-$i\n")
            }

            // A flush issued while the queue is full must still have its continuation entry
            // delivered together with its fence.
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "flush-marker")
            let flushTask = Task.Run(() -> LlamaLogDispatcher.FlushNativeLogs())
            // Deterministic barrier: the continuation entry and its fence are now enqueued.
            Assert.True(flushEnqueued.Wait(30000))

            // Flood the queue. Eviction pressure would drop a non-critical continuation entry
            // from the head, but a flush-critical entry is preserved and further logs are
            // dropped instead of evicting it.
            for i in 0 ... 8 {
                LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "tail-$i\n")
            }

            // Release the worker; the flush must complete (never hang) and its continuation
            // entry must have been delivered exactly once.
            gate.Set()
            Assert.True(flushTask.Wait(30000))

            var markerCount = 0
            lock receivedLock {
                for entry in received {
                    if entry.Message == "flush-marker" {
                        markerCount = markerCount + 1
                    }
                }
            }
            Assert.Equal(1, markerCount)
        } finally {
            LlamaLogDispatcher.FlushEntriesEnqueuedForTests = nil
            gate.Set()
            LlamaLogDispatcher.QueuedEntryCapForTests = 0
            LlamaRuntime.SetLogger(prevLogger)
        }
    }

    @Fact
    public func LoggingHook_ReassemblesNativeContinuationLines_AndSwallowsCallbackErrors() {
        let received = List[CiderLogEntry]()
        let delegateLogger = DelegateCiderLogger((lvl, cat, msg) -> received.Add(CiderLogEntry(lvl, cat, msg)))

        // Extension helper methods deliver structured entries cleanly.
        delegateLogger.Trace("TestCat", "t")
        delegateLogger.Debug("TestCat", "d")
        delegateLogger.Info("TestCat", "i")
        delegateLogger.Warning("TestCat", "w")
        delegateLogger.Error("TestCat", "e")
        delegateLogger.Log(CiderLogEntry(CiderLogLevel.Info, "TestCat", "entry"))
        Assert.Equal(6, received.Count)
        Assert.Equal(CiderLogLevel.Trace, received[0].Level)
        Assert.Equal(CiderLogLevel.Error, received[4].Level)
        Assert.Equal("entry", received[5].Message)

        // Native dispatcher reassembles GGML_LOG_LEVEL_CONT chunks without splitting or losing lines.
        let nativeEntries = List[CiderLogEntry]()
        let entryLogger = DelegateCiderLogger.FromEntryCallback(entry -> nativeEntries.Add(entry))
        let prevLogger = LlamaRuntime.Logger
        let prevErr = Console.Error
        using let sw = StringWriter()
        try {
            Console.SetError(sw)
            LlamaRuntime.SetLogger(entryLogger)

            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "load_tensors: ")
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_CONT, "offloading 28 layers")
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_CONT, " to CPU\n")
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_WARN, "lineA\nlineB\n")
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_ERROR, "dangling tail")
            LlamaRuntime.FlushLogs()

            Assert.Equal(4, nativeEntries.Count)
            Assert.Equal(
                CiderLogEntry(CiderLogLevel.Info, "llama.cpp", "load_tensors: offloading 28 layers to CPU"),
                nativeEntries[0]
            )
            Assert.Equal(CiderLogEntry(CiderLogLevel.Warning, "llama.cpp", "lineA"), nativeEntries[1])
            Assert.Equal(CiderLogEntry(CiderLogLevel.Warning, "llama.cpp", "lineB"), nativeEntries[2])
            Assert.Equal(CiderLogEntry(CiderLogLevel.Error, "llama.cpp", "dangling tail"), nativeEntries[3])

            // Cider.Native Warn routes exclusively to attached logger, never Console.Error.
            LlamaRuntime.Warn("test warning routed to hook")
            Assert.Equal(5, nativeEntries.Count)
            Assert.Equal(CiderLogLevel.Warning, nativeEntries[4].Level)
            Assert.Equal("Cider.Native", nativeEntries[4].Category)
            Assert.Equal("test warning routed to hook", nativeEntries[4].Message)
            Assert.Equal("", sw.ToString())

            // Throwing user callback is swallowed cleanly so it can never cross the C ABI boundary
            // or terminate the background native log delivery worker.
            let throwingLogger = DelegateCiderLogger((_, _, _) -> throw InvalidOperationException("boom"))
            LlamaRuntime.SetLogger(throwingLogger)
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "safe line\n")
            LlamaRuntime.FlushLogs()
            LlamaRuntime.SetLogger(entryLogger)
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "after throw\n")
            LlamaRuntime.FlushLogs()
            Assert.Equal(6, nativeEntries.Count)
            Assert.Equal("after throw", nativeEntries[5].Message)
        } finally {
            LlamaRuntime.SetLogger(prevLogger)
            Console.SetError(prevErr)
        }
    }

    @Fact
    public func ExplicitBackendDiscovery_IgnoresGgmlBackendPathEnvVar() {
        if !TestModel.NativeAvailable() {
            return
        }
        let nativeDir = LlamaRuntime.NativeDirectory()
        if nativeDir.Length == 0 {
            return
        }
        let prev = Environment.GetEnvironmentVariable("GGML_BACKEND_PATH")
        try {
            Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", "/nonexistent/libggml-injected.so")
            let discovered = LlamaCppInterop.DiscoverBestBackendPaths(nativeDir)
            Assert.True(discovered.Length >= 1)
            for p in discovered {
                Assert.DoesNotContain("libggml-injected", p)
                Assert.True(File.Exists(p))
            }
        } finally {
            Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", prev)
        }
    }

    @Fact
    public func ExplicitLibraryLoadFailure_ThrowsBeforePInvoke_WithoutAmbientFallback() {
        let prevLib = Environment.GetEnvironmentVariable("CIDER_LLAMA_LIB")
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            // Even when CIDER_LLAMA_LIB is set in the environment, an explicit load failure must throw
            // DllNotFoundException before any P/Invoke rather than falling back via DllImportResolver.
            Environment.SetEnvironmentVariable("CIDER_LLAMA_LIB", "/ambient/should-never-be-loaded/libllama.so")
            let missingPath = Path.Combine(
                AppContext.BaseDirectory,
                "nonexistent-explicit-lib-" + Guid.NewGuid().ToString("N"),
                "libllama.so"
            )

            let ex1 = Assert.Throws[DllNotFoundException](
                () -> LlamaCppInterop.RequireLoadedHandle(IntPtr.Zero, true, missingPath)
            )
            Assert.Contains("Explicit configuration failed to load libllama", ex1.Message)

            let ex2 = Assert.Throws[DllNotFoundException](
                () -> LlamaCppInterop.RequireLoadedHandle(IntPtr.Zero, true, nil)
            )
            Assert.Contains("bundled application runtime directories", ex2.Message)

            Assert.Throws[DllNotFoundException](
                () -> LlamaCppInterop.EnsureBackendInitialized(
                    explicitConfiguration: true,
                    explicitLibraryPath: missingPath,
                    suppressStderr: true
                )
            )

            let logger = RecordingCiderLogger()
            Assert.Throws[DllNotFoundException](
                () -> LlamaRuntime.Initialize(
                    explicitConfiguration: true,
                    logger: logger,
                    nativeLibraryPath: missingPath
                )
            )
            // Failed LlamaRuntime.Initialize must roll back global logger and suppression state cleanly.
            Assert.Equal(prevLogger, LlamaRuntime.Logger)
            Assert.Equal(prevSuppress, LlamaLogDispatcher.GetGlobalSuppressStderr())
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
            Environment.SetEnvironmentVariable("CIDER_LLAMA_LIB", prevLib)
        }
    }

    @Fact
    public func NativeLogHookReconciliation_ConcurrentRegisterAndDispose_NeverLosesActiveHook() {
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)

            // 1. Deterministic serialization check: even when an older reconciler runs AFTER a new scope
            // is registered, ReconcileNativeHook rechecks live dispatcher state and keeps the hook active.
            var lastAppliedState = false
            let activeLogger = RecordingCiderLogger()
            let transientScope = LlamaLogDispatcher.RegisterScope(RecordingCiderLogger(), true)
            let activeScope = LlamaLogDispatcher.RegisterScope(activeLogger, true)
            try {
                transientScope.Dispose()
                LlamaLogDispatcher.ReconcileNativeHook(
                    false,
                    needHook -> {
                        lastAppliedState = needHook
                    }
                )
                Assert.True(lastAppliedState)
                Assert.True(LlamaLogDispatcher.ShouldSuppressStderr)
                if LlamaCppInterop.IsLoaded {
                    Assert.True(LlamaCppInterop.IsNativeLogHookInstalled)
                }

                // 2. Multi-threaded stress: concurrent workers churning scopes cannot uninstall the hook
                // while activeScope remains registered.
                let workerCount = 4
                let tasks = [workerCount]Task
                for w in 0 ... workerCount {
                    tasks[w] = Task.Run(
                        () -> {
                            for iter in 0 ... 75 {
                                using let tmp = LlamaLogDispatcher.RegisterScope(NullCiderLogger.Instance, true)
                                Assert.True(LlamaLogDispatcher.ShouldSuppressStderr)
                            }
                        }
                    )
                }
                Task.WaitAll(tasks)

                Assert.True(LlamaLogDispatcher.ShouldSuppressStderr)
                if LlamaCppInterop.IsLoaded {
                    Assert.True(LlamaCppInterop.IsNativeLogHookInstalled)
                }
                LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "still hooked\n")
                LlamaRuntime.FlushLogs()
                let entries = activeLogger.Snapshot()
                Assert.True(entries.Length >= 1)
                Assert.Equal("still hooked", entries[entries.Length - 1].Message)
            } finally {
                activeScope.Dispose()
            }

            Assert.Equal(0, LlamaLogDispatcher.ScopedRegistrationCount)
            if LlamaCppInterop.IsLoaded && !prevSuppress && prevLogger == nil {
                Assert.False(LlamaCppInterop.IsNativeLogHookInstalled)
            }
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
        }
    }

    @Fact
    public func ExplicitConfiguration_IsConstructorOnly_OnRuntimeInstances_AndMutableOnOptions() {
        let httpField = typeof(SystemOneHttpBackend).GetField("ExplicitConfiguration")
        Assert.NotNull(httpField)
        Assert.True(httpField!!.IsInitOnly)

        let ollamaField = typeof(OllamaRawBackend).GetField("ExplicitConfiguration")
        Assert.NotNull(ollamaField)
        Assert.True(ollamaField!!.IsInitOnly)

        let clientField = typeof(DecisionClient).GetField("ExplicitConfiguration")
        Assert.NotNull(clientField)
        Assert.True(clientField!!.IsInitOnly)

        // Option DTOs remain mutable so callers can populate fields before constructing instances.
        let httpOptsField = typeof(SystemOneHttpBackendOptions).GetField("ExplicitConfiguration")
        Assert.NotNull(httpOptsField)
        Assert.False(httpOptsField!!.IsInitOnly)

        let deviceOptsField = typeof(LlamaDeviceOptions).GetField("ExplicitConfiguration")
        Assert.NotNull(deviceOptsField)
        Assert.False(deviceOptsField!!.IsInitOnly)

        let defaultHttp = SystemOneHttpBackend()
        Assert.False(defaultHttp.ExplicitConfiguration)
        let defaultOllama = OllamaRawBackend()
        Assert.False(defaultOllama.ExplicitConfiguration)
        let defaultClient = DecisionClient(DeterministicLogitBackend())
        Assert.False(defaultClient.ExplicitConfiguration)
    }

    @Fact
    public func NativeBackends_DisposeLogRegistration_WhenIsAvailableThrowsOrReturnsFalse() {
        let tempModelFile = Path.Combine(
            AppContext.BaseDirectory,
            "explicit-rel-lib-test-" + Guid.NewGuid().ToString("N") + ".gguf"
        )
        File.WriteAllBytes(tempModelFile, []uint8{0x47, 0x47, 0x55, 0x46})
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)
            let beforeCount = LlamaLogDispatcher.ScopedRegistrationCount
            let beforeSuppress = LlamaLogDispatcher.ShouldSuppressStderr

            // Relative NativeLibraryPath causes IsAvailable to throw ArgumentException after RegisterScope.
            let relOpts = LlamaDeviceOptions.ExplicitCpu(RecordingCiderLogger())
            relOpts.NativeLibraryPath = "relative/libllama.so"

            Assert.Throws[ArgumentException](() -> LlamaCppBackend(tempModelFile, device: relOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
            Assert.Equal(beforeSuppress, LlamaLogDispatcher.ShouldSuppressStderr)

            Assert.Throws[ArgumentException](() -> LlamaSession(tempModelFile, device: relOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
            Assert.Equal(beforeSuppress, LlamaLogDispatcher.ShouldSuppressStderr)

            // Missing absolute NativeLibraryPath causes IsAvailable to return false and throw InvalidOperationException.
            let missingOpts = LlamaDeviceOptions.ExplicitCpu(RecordingCiderLogger())
            missingOpts.NativeLibraryPath = Path.Combine(
                AppContext.BaseDirectory,
                "missing-dir-" + Guid.NewGuid().ToString("N"),
                "libllama.so"
            )

            Assert.Throws[InvalidOperationException](() -> LlamaCppBackend(tempModelFile, device: missingOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
            Assert.Equal(beforeSuppress, LlamaLogDispatcher.ShouldSuppressStderr)

            Assert.Throws[InvalidOperationException](() -> LlamaSession(tempModelFile, device: missingOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
            Assert.Equal(beforeSuppress, LlamaLogDispatcher.ShouldSuppressStderr)
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
            if File.Exists(tempModelFile) {
                File.Delete(tempModelFile)
            }
        }
    }

    @Fact
    public func ReentrantLogger_CallingSetLoggerConcurrentlyDuringSyncLock_NeverDeadlocks() {
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            let received = List[CiderLogEntry]()
            let secondary = RecordingCiderLogger()
            var reentrantSetLoggerCompleted = 0
            let reentrantLogger = DelegateCiderLogger(
                (lvl, cat, msg) -> {
                    received.Add(CiderLogEntry(lvl, cat, msg))
                    // Re-entrantly mutate the global logger (acquires hookReconcileLock -> syncLock).
                    LlamaRuntime.SetLogger(secondary)
                    Interlocked.Exchange(ref reentrantSetLoggerCompleted, 1)
                }
            )

            LlamaRuntime.SetLogger(reentrantLogger)

            using let insideSyncLock = ManualResetEventSlim(false)
            using let contenderStarted = ManualResetEventSlim(false)

            // Thread A holds LlamaCppInterop.syncLock (with deferred native log delivery) and emits a
            // native log entry while Thread B concurrently holds hookReconcileLock waiting for syncLock.
            let taskA = Task.Run(
                () -> {
                    LlamaCppInterop.RunUnderSyncLockWithDeferredLogs(
                        () -> {
                            insideSyncLock.Set()
                            contenderStarted.Wait(TimeSpan.FromSeconds(2))
                            Thread.Sleep(25)
                            LlamaLogDispatcher.HandleNativeLog(
                                LlamaCppInterop.GGML_LOG_LEVEL_INFO,
                                "deferred native init line\n"
                            )
                        }
                    )
                }
            )

            let taskB = Task.Run(
                () -> {
                    Assert.True(insideSyncLock.Wait(TimeSpan.FromSeconds(2)))
                    contenderStarted.Set()
                    // Acquires hookReconcileLock and calls into LlamaCppInterop.syncLock while taskA holds syncLock.
                    for i in 0 ... 10 {
                        LlamaLogDispatcher.ReconcileNativeHook(false)
                    }
                }
            )

            let finished = Task.WhenAll(taskA, taskB).Wait(TimeSpan.FromSeconds(5))
            Assert.True(finished, "Deadlock detected between syncLock deferred log delivery and hookReconcileLock")
            Assert.Equal(1, Volatile.Read(in reentrantSetLoggerCompleted))
            Assert.True(received.Count >= 1)
            Assert.Equal("deferred native init line", received[0].Message)
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
        }
    }

    @Fact
    public func DirectLlamaRuntimeSelect_ExplicitOptions_RegistersAndCleansScopeCleanly() {
        if !TestModel.NativeAvailable() {
            return
        }
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        let prevErr = Console.Error
        using let stderrCapture = StringWriter()
        try {
            Console.SetError(stderrCapture)
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)
            let beforeCount = LlamaLogDispatcher.ScopedRegistrationCount

            // Explicit CPU select completes cleanly and leaves no leaked scope.
            let cpuLogger = RecordingCiderLogger()
            let cpuPlacement = LlamaRuntime.Select(LlamaDeviceOptions.ExplicitCpu(cpuLogger))
            Assert.False(cpuPlacement.UsesGpu)
            Assert.False(cpuPlacement.IsFallback)
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)

            // Explicit unavailable GPU select keeps its scope alive through Devices() discovery,
            // delivers the error diagnostic to its logger, writes zero Console.Error, and cleans up.
            let errLogger = RecordingCiderLogger()
            let badOpts = LlamaDeviceOptions.ExplicitGpu("nosuchbackend", -1, errLogger)
            Assert.Throws[InvalidOperationException](() -> LlamaRuntime.Select(badOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
            Assert.True(errLogger.Count >= 1)
            Assert.Equal(CiderLogLevel.Error, errLogger.Snapshot()[0].Level)
            Assert.Equal("", stderrCapture.ToString())
        } finally {
            Console.SetError(prevErr)
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
        }
    }

    @Fact
    public func ServerCliOptions_ExplicitConfig_RejectsUnknownBackendTypo() {
        let ex1 = Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "typo", "--model", "my-model"})
        )
        Assert.Contains("Unknown --backend 'typo'", ex1.Message)

        let ex2 = Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse([]string{"--explicit-config", "--backend", "olama", "--self-test"})
        )
        Assert.Contains("Unknown --backend 'olama'", ex2.Message)
    }

    @Fact
    public async func SystemOneHttpBackend_ExplicitDefaultModel_PreservedWhenUpstreamOmitsModel_SyncAndAsync() {
        let noModelJson = "{\"answers\":{\"q\":{\"noul\":0.82,\"confidence\":0.64,\"label_mass\":0.97}}}"
        let emptyModelJson = "{\"model\":\"\",\"answers\":{\"q\":{\"noul\":0.75,\"confidence\":0.50,\"label_mass\":0.96}}}"
        using let resp1 = HttpResponseMessage(HttpStatusCode.OK)
        resp1.Content = StringContent(noModelJson, Encoding.UTF8, "application/json")
        using let resp2 = HttpResponseMessage(HttpStatusCode.OK)
        resp2.Content = StringContent(emptyModelJson, Encoding.UTF8, "application/json")
        using let handler = StaticSequenceHttpHandler([]HttpResponseMessage{resp1, resp2})
        using let httpClient = HttpClient(handler)

        let opts = SystemOneHttpBackendOptions()
        opts.EndpointUrl = "http://127.0.0.1:18080/v1/systemone"
        opts.DefaultModel = "configured-explicit-model"
        opts.ExplicitConfiguration = true
        opts.MaxRetries = 0
        let backend = SystemOneHttpBackend(httpClient, opts)

        // Raw DecisionRequest has implicit default Model = "jev-latest" (HasExplicitModel == false).
        let rawReq = DecisionRequest()
        rawReq.State = StateValue.FromText("context")
        rawReq.Questions = []NamedQuestion{NamedQuestion("q", Question.Noul("Is it true?"))}

        let syncResp = backend.DecidePassthrough(rawReq)
        Assert.Equal("configured-explicit-model", syncResp.Model)

        let asyncResp = await backend.DecidePassthroughAsync(rawReq)
        Assert.Equal("configured-explicit-model", asyncResp.Model)

        Assert.Equal(2, handler.CapturedRequests.Count)
        Assert.Contains("\"model\":\"configured-explicit-model\"", handler.CapturedRequests[0])
        Assert.Contains("\"model\":\"configured-explicit-model\"", handler.CapturedRequests[1])
        Assert.DoesNotContain("jev-latest", handler.CapturedRequests[0])
        Assert.DoesNotContain("jev-latest", handler.CapturedRequests[1])
    }

    @Fact
    public func LoggerCallback_DisposingActiveOwnerDuringNativeLog_NeverDeadlocksOrFreesMidOp() {
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)

            // Simulate an active context owner (like LlamaCppBackend holding a ContextSlotPool permit
            // or LlamaSession holding syncRoot) whose Dispose() drains that permit and unregisters its
            // LlamaLogRegistration. Because native logs are delivered on a dedicated background thread,
            // calling Dispose() from inside the logger callback waits for the active operation to
            // finish cleanly with zero deadlock and zero mid-operation disposal.
            using let slotPermit = SemaphoreSlim(1, 1)
            using let opFinished = ManualResetEventSlim(false)
            using let disposeCompleted = ManualResetEventSlim(false)
            var activeDuringDispose = 0
            var opInFlight = 0
            var callbackThreadId = -1
            let callerThreadId = Environment.CurrentManagedThreadId
            var reg LlamaLogRegistration? = nil

            let disposeOwner() -> void = () -> {
                slotPermit.Wait()
                try {
                    if Volatile.Read(in opInFlight) != 0 {
                        Interlocked.Exchange(ref activeDuringDispose, 1)
                    }
                } finally {
                    slotPermit.Release()
                }
                reg?.Dispose()
                disposeCompleted.Set()
            }

            let logger = DelegateCiderLogger(
                (_, _, _) -> {
                    Volatile.Write(ref callbackThreadId, Environment.CurrentManagedThreadId)
                    disposeOwner()
                }
            )
            reg = LlamaLogDispatcher.RegisterScope(logger, true)

            slotPermit.Wait()
            try {
                Volatile.Write(ref opInFlight, 1)
                LlamaLogDispatcher.HandleNativeLog(
                    LlamaCppInterop.GGML_LOG_LEVEL_INFO,
                    "native decode log while holding slot\n"
                )
                // Hold the slot briefly so the background logger callback definitely enters Dispose()
                // while this operation is still in flight.
                Thread.Sleep(30)
                Volatile.Write(ref opInFlight, 0)
            } finally {
                slotPermit.Release()
                opFinished.Set()
            }

            Assert.True(disposeCompleted.Wait(TimeSpan.FromSeconds(5)), "Logger-triggered Dispose deadlocked")
            Assert.Equal(0, Volatile.Read(in activeDuringDispose))
            Assert.NotEqual(callerThreadId, Volatile.Read(in callbackThreadId))
            Assert.Equal(0, LlamaLogDispatcher.ScopedRegistrationCount)
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
        }
    }

    @Fact
    public func TryCreate_WithRelativeNativeLibraryPathInExplicitMode_ReturnsNilWithoutThrowing() {
        let tempModelFile = Path.Combine(
            AppContext.BaseDirectory,
            "explicit-trycreate-rel-lib-" + Guid.NewGuid().ToString("N") + ".gguf"
        )
        File.WriteAllBytes(tempModelFile, []uint8{0x47, 0x47, 0x55, 0x46})
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)
            let beforeCount = LlamaLogDispatcher.ScopedRegistrationCount

            let relOpts = LlamaDeviceOptions.ExplicitCpu(RecordingCiderLogger())
            relOpts.NativeLibraryPath = "relative/libllama.so"

            Assert.Null(LlamaCppBackend.TryCreate(tempModelFile, device: relOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)

            Assert.Null(LlamaSession.TryCreate(tempModelFile, device: relOpts))
            Assert.Equal(beforeCount, LlamaLogDispatcher.ScopedRegistrationCount)
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
            if File.Exists(tempModelFile) {
                File.Delete(tempModelFile)
            }
        }
    }

    @Fact
    public func ExplicitConfigListDevices_KeepsNativeStderrSuppressionActiveThroughDescribe() {
        if !TestModel.NativeAvailable() {
            return
        }

        // 1. In-process verification: LlamaRuntime.Initialize(explicitConfiguration: true) keeps
        // suppression and the native log hook active across Describe() and Devices().
        let prevLogger = LlamaRuntime.Logger
        let prevSuppress = LlamaLogDispatcher.GetGlobalSuppressStderr()
        try {
            LlamaRuntime.SetLogger(nil)
            LlamaLogDispatcher.SetGlobalSuppressStderr(false)

            LlamaRuntime.Initialize(explicitConfiguration: true)
            let desc = LlamaRuntime.Describe()
            let devs = LlamaRuntime.Devices()
            Assert.Contains("libllama:", desc)
            Assert.True(devs.Length >= 1)
            Assert.True(LlamaLogDispatcher.ShouldSuppressStderr)
            Assert.True(LlamaCppInterop.IsNativeLogHookInstalled)
        } finally {
            LlamaLogDispatcher.SetGlobalSuppressStderr(prevSuppress)
            LlamaRuntime.SetLogger(prevLogger)
        }

        // 2. Cold child-process verification: cider-server --explicit-config --list-devices writes
        // ZERO bytes to OS-level stderr even with hostile ambient env vars.
        let serverDll = typeof(ServerCliOptions).Assembly.Location
        let psi = ProcessStartInfo()
        psi.FileName = "dotnet"
        psi.ArgumentList.Add(serverDll)
        psi.ArgumentList.Add("--explicit-config")
        psi.ArgumentList.Add("--list-devices")
        psi.UseShellExecute = false
        psi.RedirectStandardOutput = true
        psi.RedirectStandardError = true
        psi.Environment["CIDER_LLAMA_BACKEND"] = "nosuchbackend"
        psi.Environment["CIDER_LLAMA_DEVICE"] = "NoSuchDevice99"
        psi.Environment["CIDER_LLAMA_LIB"] = "/nonexistent/hostile/libllama.so"
        psi.Environment["GGML_BACKEND_PATH"] = "/nonexistent/hostile/libggml-fake.so"

        using let proc = Process.Start(psi)
        Assert.NotNull(proc)
        let p = proc!!
        let stdoutTask = p.StandardOutput.ReadToEndAsync()
        let stderrTask = p.StandardError.ReadToEndAsync()
        let exited = p.WaitForExit(60000)
        if !exited {
            try {
                p.Kill(true)
            } catch (Exception) { }
        }
        let stdout = stdoutTask.GetAwaiter().GetResult()
        let stderr = stderrTask.GetAwaiter().GetResult()

        Assert.True(
            exited,
            "cider-server --explicit-config --list-devices timed out.\nSTDOUT:\n$stdout\nSTDERR:\n$stderr"
        )
        Assert.True(
            p.ExitCode == 0,
            "cider-server --explicit-config --list-devices exited ${p.ExitCode}.\nSTDOUT:\n$stdout\nSTDERR:\n$stderr"
        )
        Assert.Contains("libllama:", stdout)
        Assert.Contains("backends:", stdout)
        Assert.Equal("", stderr)
    }
}
