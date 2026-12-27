package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Runtime.InteropServices
import System.Threading
import Xunit

// Model-gated integration tests verifying ExplicitConfiguration and native llama.cpp log hook capture
// against a real GGUF model (set CIDER_TEST_MODEL to an absolute GGUF file path). Skipped cleanly if unset.
@Collection("LlamaRuntimeProcessState")
public class LlamaExplicitConfigIntegrationTests {
    // Runs inside a fresh cold child process spawned by ExplicitConfig_CapturesNativeLlamaLogs_IgnoresEnvVars_AndWritesZeroStderr
    // with hostile ambient env vars set BEFORE process startup and RedirectStandardError capturing native C stderr.
    @Fact
    public func ColdExplicitChild_ModelLoadAndInference_Probe() {
        if Environment.GetEnvironmentVariable("CIDER_TEST_COLD_CHILD") != "1" {
            return
        }
        guard let modelPath = TestModel.Path() else {
            throw InvalidOperationException("CIDER_TEST_MODEL must be set in cold child probe")
        }
        let absoluteModelPath = Path.GetFullPath(modelPath)

        // Do NOT call legacy LlamaCppInterop.IsAvailable() first — exercise cold explicit loading directly!
        // 0. Direct LlamaRuntime.Select in a cold process registers its logger/suppression scope before
        // EnsureBackendInitialized, captures native init logs through the hook, keeps the hook active
        // across Devices() discovery, writes zero C stderr, and cleans up on throw.
        let selectLogs = RecordingCiderLogger()
        Assert.Throws[InvalidOperationException](
            () -> LlamaRuntime.Select(LlamaDeviceOptions.ExplicitGpu("nosuchbackend", -1, selectLogs))
        )
        Assert.Equal(0, LlamaLogDispatcher.ScopedRegistrationCount)
        var selectNativeCount = 0
        var selectErrorCount = 0
        for e in selectLogs.Snapshot() {
            if e.Category == "llama.cpp" && e.Message.Length > 0 {
                selectNativeCount = selectNativeCount + 1
            }
            if e.Category == "Cider.Native" && e.Level == CiderLogLevel.Error {
                selectErrorCount = selectErrorCount + 1
            }
        }
        Assert.True(
            selectNativeCount > 0,
            "Expected direct cold LlamaRuntime.Select to capture native llama.cpp init logs via its logger"
        )
        Assert.True(selectErrorCount > 0, "Expected direct cold LlamaRuntime.Select to log Error diagnostic")

        // 1. Passing an Ollama tag in explicit mode fails cleanly even when ~/.ollama/models exists locally.
        Assert.Throws[ArgumentException](() -> LlamaCppBackend("qwen3:0.6b", device: LlamaDeviceOptions.ExplicitCpu()))
        Assert.Throws[ArgumentException](() -> LlamaSession("qwen3:0.6b", device: LlamaDeviceOptions.ExplicitCpu()))

        // 2. LlamaCppBackend in ExplicitConfiguration = true performs cold explicit library + ggml backend load,
        // ignores hostile ambient env vars, and captures real native llama.cpp logs via the logging hook.
        let backendLogs = RecordingCiderLogger()
        let backendOpts = LlamaDeviceOptions.ExplicitCpu(backendLogs)
        using let backend = LlamaCppBackend(absoluteModelPath, nCtx: 1024U, nBatch: 256U, device: backendOpts)
        Assert.Equal("llamacpp-cpu", backend.Name())
        Assert.False(backend.Placement.UsesGpu)
        Assert.False(backend.Placement.IsFallback)

        let client = DecisionClient(backend, "explicit-qwen3", true, backendLogs)
        let req = DecisionRequest.Create(
            "explicit-qwen3",
            "Customer reports duplicate charge on invoice #42 and asks for an immediate refund.",
            NamedQuestion(
                "dept",
                Question.Choice(
                    "Route the ticket.",
                    ChoiceOption("billing", "Invoices and refunds"),
                    ChoiceOption("engineering", "Server outages")
                )
            )
        )
        let resp = client.Decide(req)
        Assert.Equal("billing", resp.GetAnswer("dept")?.SelectedChoice)

        var backendNativeCount = 0
        var backendCiderCount = 0
        for e in backendLogs.Snapshot() {
            if e.Category == "llama.cpp" && e.Message.Length > 0 {
                backendNativeCount = backendNativeCount + 1
            }
            if e.Category == "Cider.Native" && e.Message.Length > 0 {
                backendCiderCount = backendCiderCount + 1
            }
        }
        Assert.True(
            backendNativeCount > 0,
            "Expected non-empty native llama.cpp log entries from cold LlamaCppBackend load"
        )
        Assert.True(backendCiderCount > 0, "Expected Cider.Native diagnostic entry from LlamaCppBackend load")

        // 3. LlamaSession in ExplicitConfiguration = true also captures real native llama.cpp logs via hook.
        let sessionLogs = RecordingCiderLogger()
        let sessionOpts = LlamaDeviceOptions.ExplicitCpu(sessionLogs)
        using let session = LlamaSession(absoluteModelPath, nCtx: 512U, nBatch: 128U, device: sessionOpts)
        Assert.Equal("llamacpp-cpu", session.BackendName)
        Assert.False(session.Placement.UsesGpu)
        Assert.False(session.Placement.IsFallback)
        let tokens = session.Tokenize("Hello", false, false)
        Assert.True(tokens.Length > 0)

        var sessionNativeCount = 0
        for e in sessionLogs.Snapshot() {
            if e.Category == "llama.cpp" && e.Message.Length > 0 {
                sessionNativeCount = sessionNativeCount + 1
            }
        }
        Assert.True(sessionNativeCount > 0, "Expected non-empty native llama.cpp log entries from LlamaSession load")

        // 4. Logger-triggered Dispose() during real LlamaCppBackend.ScoreBatch and LlamaSession.Evaluate
        // completes cleanly on the background log delivery thread without deadlocking or freeing active contexts.
        using let backendDisposeDone = ManualResetEventSlim(false)
        var disposableBackend LlamaCppBackend? = nil
        var triggerBackendDispose = 0
        let backendDisposeLogger = DelegateCiderLogger(
            (_, _, msg) -> {
                if msg == "trigger-backend-dispose" && Interlocked.Exchange(ref triggerBackendDispose, 0) == 1 {
                    disposableBackend?.Dispose()
                    backendDisposeDone.Set()
                }
            }
        )
        disposableBackend = LlamaCppBackend(
            absoluteModelPath,
            nCtx: 512U,
            nBatch: 128U,
            device: LlamaDeviceOptions.ExplicitCpu(backendDisposeLogger)
        )
        disposableBackend.OnBranchDecodeStarting = (_, _) -> {
            Volatile.Write(ref triggerBackendDispose, 1)
            LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "trigger-backend-dispose\n")
            Thread.Sleep(25)
        }
        let disposeClient = DecisionClient(disposableBackend, "explicit-qwen3", true, backendDisposeLogger)
        try {
            let _ = disposeClient.Decide(req)
        } catch (OperationCanceledException) {
            // Expected if Dispose() aborted the in-flight decode via the slot's abort flag.

        } catch (ObjectDisposedException) { }
        Assert.True(
            backendDisposeDone.Wait(TimeSpan.FromSeconds(10)),
            "Logger-triggered LlamaCppBackend.Dispose() deadlocked during ScoreBatch"
        )

        using let sessionDisposeDone = ManualResetEventSlim(false)
        var disposableSession LlamaSession? = nil
        var triggerSessionDispose = 0
        let sessionDisposeLogger = DelegateCiderLogger(
            (_, _, msg) -> {
                if msg == "trigger-session-dispose" && Interlocked.Exchange(ref triggerSessionDispose, 0) == 1 {
                    disposableSession?.Dispose()
                    sessionDisposeDone.Set()
                }
            }
        )
        disposableSession = LlamaSession(
            absoluteModelPath,
            nCtx: 512U,
            nBatch: 128U,
            device: LlamaDeviceOptions.ExplicitCpu(sessionDisposeLogger)
        )
        let evalTokens = disposableSession.Tokenize("Hello world", false, false)
        Volatile.Write(ref triggerSessionDispose, 1)
        LlamaLogDispatcher.HandleNativeLog(LlamaCppInterop.GGML_LOG_LEVEL_INFO, "trigger-session-dispose\n")
        try {
            disposableSession.Evaluate(evalTokens)
        } catch (ObjectDisposedException) { }
        Assert.True(
            sessionDisposeDone.Wait(TimeSpan.FromSeconds(10)),
            "Logger-triggered LlamaSession.Dispose() deadlocked during Evaluate"
        )
    }

    @Fact
    public func ExplicitConfig_CapturesNativeLlamaLogs_IgnoresEnvVars_AndWritesZeroStderr() {
        if Environment.GetEnvironmentVariable("CIDER_TEST_COLD_CHILD") == "1" {
            return
        }
        guard let modelPath = TestModel.Path() else {
            return
        }
        let absoluteModelPath = Path.GetFullPath(modelPath)
        let testAssembly = typeof(LlamaExplicitConfigIntegrationTests).Assembly.Location

        let psi = ProcessStartInfo()
        psi.FileName = "dotnet"
        psi.ArgumentList.Add("vstest")
        psi.ArgumentList.Add(testAssembly)
        // vstest assumes x64 unless told otherwise, and needs the slash form of this option.
        psi.ArgumentList.Add("/Platform:${RuntimeInformation.ProcessArchitecture}")
        psi.ArgumentList.Add("/Tests:ColdExplicitChild_ModelLoadAndInference_Probe")
        psi.UseShellExecute = false
        psi.RedirectStandardOutput = true
        psi.RedirectStandardError = true

        // Inject hostile ambient environment variables BEFORE the cold child process starts.
        psi.Environment["CIDER_TEST_COLD_CHILD"] = "1"
        psi.Environment["CIDER_TEST_MODEL"] = absoluteModelPath
        psi.Environment["CIDER_LLAMA_BACKEND"] = "nosuchbackend"
        psi.Environment["CIDER_LLAMA_DEVICE"] = "NoSuchDevice99"
        psi.Environment["CIDER_LLAMA_QUIET"] = "0"
        psi.Environment["CIDER_LLAMA_LIB"] = "/nonexistent/hostile/libllama.so"
        psi.Environment["GGML_BACKEND_PATH"] = "/nonexistent/hostile/libggml-ambient.so"
        psi.Environment["NUGET_PACKAGES"] = "/nonexistent/hostile/nuget"
        psi.Environment["OLLAMA_MODELS"] = "/nonexistent/hostile/ollama"

        using let proc = Process.Start(psi)
        Assert.NotNull(proc)
        let p = proc!!
        let stdoutTask = p.StandardOutput.ReadToEndAsync()
        let stderrTask = p.StandardError.ReadToEndAsync()
        let exited = p.WaitForExit(120000)
        if !exited {
            try {
                p.Kill(true)
            } catch (Exception) { }
        }
        let stdout = stdoutTask.GetAwaiter().GetResult()
        let stderr = stderrTask.GetAwaiter().GetResult()

        Assert.True(exited, "Cold explicit-config child process timed out.\nSTDOUT:\n$stdout\nSTDERR:\n$stderr")
        Assert.True(
            p.ExitCode == 0,
            "Cold explicit-config child process exited with code ${p.ExitCode}.\nSTDOUT:\n$stdout\nSTDERR:\n$stderr"
        )
        // vstest also exits with 0 when it runs no test.
        Assert.Matches("Passed:\\s+1,", stdout)
        // Verifies true OS-level C stderr + managed Console.Error received ZERO bytes during cold explicit load.
        Assert.Equal("", stderr)
    }
}
