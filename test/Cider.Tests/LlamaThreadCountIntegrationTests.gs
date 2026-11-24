package Cider.Tests

import Cider
import Cider.Native
import System
import System.IO
import System.Threading.Tasks
import Xunit
import Xunit.Abstractions

// Model-gated integration tests verifying that configured (threads, threadsBatch) reach every
// native llama_context (verified via llama_n_threads / llama_n_threads_batch), appear in backend
// properties and diagnostics, and produce accurate decisions on both single and pooled contexts.
// Skips cleanly when CIDER_TEST_MODEL is unset.
public class LlamaThreadCountIntegrationTests {
    private let output ITestOutputHelper

    public init(testOutput ITestOutputHelper) {
        output = testOutput
    }

    shared {
        private func ResolveModelPath() string? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            let p = Environment.GetEnvironmentVariable("CIDER_TEST_MODEL")
            if let path = p && path.Length > 0 && File.Exists(path) {
                return path
            }
            return nil
        }

        private func MakeSampleRequest() DecisionRequest {
            let req = DecisionRequest.Create(
                "local-test-model",
                "Customer states: I was charged twice on invoice #912 and request an immediate refund.",
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this ticket?",
                        ChoiceOption("billing", "Duplicate charges, invoices, and refunds"),
                        ChoiceOption("technical", "Outages, bugs, and API errors")
                    )
                ),
                NamedQuestion("refund", Question.Noul("Is the customer requesting a refund?", "Yes", "No"))
            )
            req.Options.Policy = PromptPolicy.StateFirstV1
            req.Options.FenceNonce = "abcdef0123456789"
            req.Options.MinLabelMass = 0.0
            return req
        }
    }

    @Fact
    public async func LlamaCppBackend_ConfiguredThreadsReachEveryNativeContext_AndDecisionsSucceed() {
        guard let modelPath = LlamaThreadCountIntegrationTests.ResolveModelPath() else {
            return
        }

        // 1. Explicit (threads: 2, threadsBatch: 3) on maxConcurrency = 1.
        using let singleExplicit = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            maxConcurrency: 1,
            threads: 2,
            threadsBatch: 3
        )
        Assert.Equal(2, singleExplicit.Threads)
        Assert.Equal(3, singleExplicit.ThreadsBatch)
        Assert.Equal(2, singleExplicit.ThreadsPerContext)
        Assert.Equal(2, singleExplicit.Placement.Threads)
        Assert.Equal(3, singleExplicit.Placement.ThreadsBatch)
        Assert.Contains("threads 2, threads_batch 3", singleExplicit.Placement.Describe())
        Assert.Contains("threads 2, threads_batch 3", singleExplicit.DescribeDiagnostics())
        Assert.Contains("context pool: 1", singleExplicit.DescribeDiagnostics())

        let (nativeT0, nativeTb0) = singleExplicit.GetSlotNativeThreads(0)
        Assert.Equal(2, nativeT0)
        Assert.Equal(3, nativeTb0)
        output.WriteLine("single (2, 3): ${singleExplicit.DescribeDiagnostics()}")

        let clientSingle = DecisionClient(singleExplicit, "local-test-model")
        let singleResp = clientSingle.Decide(LlamaThreadCountIntegrationTests.MakeSampleRequest())
        Assert.Equal("billing", singleResp.GetAnswer("team")?.SelectedChoice)
        Assert.True((singleResp.GetAnswer("refund")?.NoulValue ?? 0.0) > 0.5)

        // 2. Explicit (threads: 2, threadsBatch: 0) sets both native n_threads and n_threads_batch to 2.
        using let singleThreadsOnly = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            maxConcurrency: 1,
            threads: 2
        )
        Assert.Equal(2, singleThreadsOnly.Threads)
        Assert.Equal(2, singleThreadsOnly.ThreadsBatch)
        let (nativeTo0, nativeTbo0) = singleThreadsOnly.GetSlotNativeThreads(0)
        Assert.Equal(2, nativeTo0)
        Assert.Equal(2, nativeTbo0)
        Assert.Contains("threads 2, threads_batch 2", singleThreadsOnly.DescribeDiagnostics())

        // 3. Explicit (threads: 2, threadsBatch: 3) on maxConcurrency = 2 reaches EVERY context slot.
        using let pooledExplicit = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            maxConcurrency: 2,
            threads: 2,
            threadsBatch: 3
        )
        Assert.Equal(2, pooledExplicit.MaxConcurrency)
        Assert.Equal(2, pooledExplicit.Threads)
        Assert.Equal(3, pooledExplicit.ThreadsBatch)
        Assert.Equal(2, pooledExplicit.ThreadsPerContext)
        Assert.Contains("threads 2, threads_batch 3", pooledExplicit.Placement.Describe())
        Assert.Contains("context pool: 2", pooledExplicit.DescribeDiagnostics())

        for s in 0 ... pooledExplicit.MaxConcurrency {
            let (slotT, slotTb) = pooledExplicit.GetSlotNativeThreads(s)
            Assert.Equal(2, slotT)
            Assert.Equal(3, slotTb)
        }
        output.WriteLine("pooled (2, 3): ${pooledExplicit.DescribeDiagnostics()}")

        let clientPooled = DecisionClient(pooledExplicit, "local-test-model")
        let t1 = clientPooled.DecideAsync(LlamaThreadCountIntegrationTests.MakeSampleRequest())
        let t2 = clientPooled.DecideAsync(LlamaThreadCountIntegrationTests.MakeSampleRequest())
        let pooledResps = await Task.WhenAll(t1, t2)
        for r in pooledResps {
            Assert.Equal("billing", r.GetAnswer("team")?.SelectedChoice)
            Assert.True((r.GetAnswer("refund")?.NoulValue ?? 0.0) > 0.5)
        }

        // 4. Explicit (threads: 2, threadsBatch: 0) on maxConcurrency = 2 sets both counts to 2 on every slot.
        using let pooledThreadsOnly = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            maxConcurrency: 2,
            threads: 2,
            threadsBatch: 0
        )
        Assert.Equal(2, pooledThreadsOnly.Threads)
        Assert.Equal(2, pooledThreadsOnly.ThreadsBatch)
        for s in 0 ... pooledThreadsOnly.MaxConcurrency {
            let (slotT, slotTb) = pooledThreadsOnly.GetSlotNativeThreads(s)
            Assert.Equal(2, slotT)
            Assert.Equal(2, slotTb)
        }
    }

    @Fact
    public func LlamaSession_ConfiguredThreadsAndThreadsBatch_ReachNativeContextAndPlacement() {
        guard let modelPath = LlamaThreadCountIntegrationTests.ResolveModelPath() else {
            return
        }

        using let session = LlamaSession(
            modelPath,
            nGpuLayers: 0,
            nCtx: 512U,
            nBatch: 128U,
            nThreads: 2,
            device: LlamaDeviceOptions.Cpu(),
            threadsBatch: 3
        )
        Assert.Equal(2, session.Threads)
        Assert.Equal(3, session.ThreadsBatch)
        Assert.Equal(2, session.Placement.Threads)
        Assert.Equal(3, session.Placement.ThreadsBatch)
        Assert.Contains("threads 2, threads_batch 3", session.Placement.Describe())
    }
}
