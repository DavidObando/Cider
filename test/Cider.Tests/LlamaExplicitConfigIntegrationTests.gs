package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import Xunit

// Model-gated integration tests verifying ExplicitConfiguration and native llama.cpp log hook capture
// against a real GGUF model (set CIDER_TEST_MODEL to an absolute GGUF file path). Skipped cleanly if unset.
@Collection("LlamaRuntimeProcessState")
public class LlamaExplicitConfigIntegrationTests {
    @Fact
    public func ExplicitConfig_CapturesNativeLlamaLogs_IgnoresEnvVars_AndWritesZeroStderr() {
        guard let modelPath = TestModel.Path() else {
            return
        }
        if !LlamaCppInterop.IsAvailable() {
            return
        }
        let absoluteModelPath = Path.GetFullPath(modelPath)

        let keys = []string{
            "CIDER_LLAMA_BACKEND",
            "CIDER_LLAMA_DEVICE",
            "CIDER_LLAMA_QUIET",
            "GGML_BACKEND_PATH",
            "OLLAMA_MODELS"
        }
        let saved = [keys.Length]string?
        for i in 0 ... keys.Length {
            saved[i] = Environment.GetEnvironmentVariable(keys[i])
        }
        let prevErr = Console.Error
        let prevLogger = LlamaRuntime.Logger
        using let stderrCapture = StringWriter()

        try {
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", "nosuchbackend")
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", "NoSuchDevice99")
            Environment.SetEnvironmentVariable("CIDER_LLAMA_QUIET", "0")
            Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", "/nonexistent/libggml-ambient.so")
            Environment.SetEnvironmentVariable("OLLAMA_MODELS", "/nonexistent/ollama")
            Console.SetError(stderrCapture)
            LlamaRuntime.SetLogger(nil)

            // 1. Passing an Ollama tag in explicit mode fails cleanly even when ~/.ollama/models exists locally.
            Assert.Throws[ArgumentException](
                () -> LlamaCppBackend("qwen3:0.6b", device: LlamaDeviceOptions.ExplicitCpu())
            )
            Assert.Throws[ArgumentException](() -> LlamaSession("qwen3:0.6b", device: LlamaDeviceOptions.ExplicitCpu()))

            // 2. LlamaCppBackend in ExplicitConfiguration = true captures real native llama.cpp logs via hook.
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

            let backendEntries = backendLogs.Snapshot()
            var backendNativeCount = 0
            var backendCiderCount = 0
            for e in backendEntries {
                if e.Category == "llama.cpp" && e.Message.Length > 0 {
                    backendNativeCount = backendNativeCount + 1
                }
                if e.Category == "Cider.Native" && e.Message.Length > 0 {
                    backendCiderCount = backendCiderCount + 1
                }
            }
            Assert.True(
                backendNativeCount > 0,
                "Expected non-empty native llama.cpp log entries from LlamaCppBackend load"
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
            Assert.True(
                sessionNativeCount > 0,
                "Expected non-empty native llama.cpp log entries from LlamaSession load"
            )

            // 4. Zero output written to Console.Error throughout explicit mode.
            Assert.Equal("", stderrCapture.ToString())
        } finally {
            LlamaRuntime.SetLogger(prevLogger)
            Console.SetError(prevErr)
            for i in 0 ... keys.Length {
                Environment.SetEnvironmentVariable(keys[i], saved[i])
            }
        }
    }
}
