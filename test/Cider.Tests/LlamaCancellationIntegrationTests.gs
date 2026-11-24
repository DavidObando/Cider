package Cider.Tests

import Cider
import Cider.Native
import System
import System.Diagnostics
import System.IO
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit
import Xunit.Abstractions

// End-to-end native abort_callback integration tests against a real GGUF model (CIDER_TEST_MODEL).
// Skips cleanly in CI when CIDER_TEST_MODEL is unset or libllama is unavailable.
public class LlamaCancellationIntegrationTests {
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

        private func MakeShortBaselineRequest() DecisionRequest {
            let req = DecisionRequest.Create(
                "local-test-model",
                "Customer was charged twice on invoice #912 and asks for an immediate refund.",
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this ticket?",
                        ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                        ChoiceOption("technical", "Outages, bugs, and API errors")
                    )
                ),
                NamedQuestion("refund", Question.Noul("Is the customer requesting a refund?", "Yes", "No"))
            )
            req.Options.IncludeRawLogits = true
            req.Options.MinLabelMass = 0.0
            req.Options.FenceNonce = "0123456789abcdef"
            return req
        }

        private func MakeLargeStateText(paragraphs int32) string {
            let sb = StringBuilder(paragraphs * 220)
            for i in 0 ... paragraphs {
                sb.Append(
                    "Log entry #$i: customer account activity review for invoice #$i, latency metrics nominal, "
                )
                sb.Append(
                    "payment processor settlement confirmed, audit trail verified across billing and support queues.\n"
                )
            }
            return sb.ToString()
        }

        private func AssertExactMatch(expected DecisionResponse, actual DecisionResponse) {
            Assert.Equal(expected.Answers.Length, actual.Answers.Length)
            for i in 0 ... expected.Answers.Length {
                let expAns = expected.Answers[i].Result
                let actAns = actual.Answers[i].Result
                Assert.Equal(expAns.Kind, actAns.Kind)
                if expAns.Kind == QuestionKind.Choice {
                    Assert.Equal(expAns.SelectedChoice, actAns.SelectedChoice)
                    for kv in expAns.ChoiceProbabilities {
                        Assert.True(
                            Math.Abs(kv.Value - actAns.ChoiceProbabilities[kv.Key]) < 1e-4,
                            "Choice prob drift for ${kv.Key}: expected ${kv.Value}, got ${actAns.ChoiceProbabilities[kv.Key]}"
                        )
                    }
                } else if expAns.Kind == QuestionKind.Noul {
                    Assert.True(
                        Math.Abs(expAns.NoulValue - actAns.NoulValue) < 1e-4,
                        "Noul drift: expected ${expAns.NoulValue}, got ${actAns.NoulValue}"
                    )
                }
                Assert.True(
                    Math.Abs(expAns.LabelMass - actAns.LabelMass) < 1e-4,
                    "LabelMass drift: expected ${expAns.LabelMass}, got ${actAns.LabelMass}"
                )
                if let expRaw = expAns.RawLogits, let actRaw = actAns.RawLogits {
                    for kv in expRaw {
                        Assert.True(
                            Math.Abs(kv.Value - actRaw[kv.Key]) < 1e-3,
                            "Raw logit drift for ${kv.Key}: expected ${kv.Value}, got ${actRaw[kv.Key]}"
                        )
                    }
                }
            }
        }
    }

    @Fact
    public async func LlamaCppBackend_CancelBeforeStart_MidPrefix_MidBranch_AndCleanRecovery() {
        guard let modelPath = LlamaCancellationIntegrationTests.ResolveModelPath() else {
            return
        }

        // Run on CPU with nBatch=256 so multi-chunk prefix prefill takes noticeable wall time on any host,
        // exercising both intra-decode abort_callback and inter-chunk/inter-branch cancellation deterministically.
        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu()
        )
        let client = DecisionClient(backend, "local-test-model")

        // 0. Capture exact clean baseline before any aborts occur.
        let baselineReq = LlamaCancellationIntegrationTests.MakeShortBaselineRequest()
        let baselineResp = await client.DecideAsync(baselineReq)

        // 1. Cancellation before start (pre-cancelled token & expired deadline).
        using let preCancelled = CancellationTokenSource()
        preCancelled.Cancel()
        let swPre = Stopwatch.StartNew()
        let preOutcome = await client.TryDecideAsync(baselineReq, preCancelled.Token)
        swPre.Stop()
        Assert.Equal(DecisionStatus.Cancelled, preOutcome.Status)
        Assert.True(swPre.ElapsedMilliseconds < 250L)

        let zeroOutcome = await client.TryDecideAsync(baselineReq, TimeSpan.Zero)
        Assert.Equal(DecisionStatus.DeadlineExceeded, zeroOutcome.Status)

        // 2. Single-batch mid-prefix cancellation INSIDE a single llama_decode call via native abort_callback.
        // Using nBatch=2048 so ~1500 tokens go into ONE llama_decode call — proving ggml abort_callback
        // interrupts native graph compute rather than only checking between batches.
        using let singleBatchBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 2048U,
            device: LlamaDeviceOptions.Cpu()
        )
        let singleBatchClient = DecisionClient(singleBatchBackend, "local-test-model")
        let singleBatchBaseline = await singleBatchClient.DecideAsync(baselineReq)

        let largeState = LlamaCancellationIntegrationTests.MakeLargeStateText(60)
        let largeReq = DecisionRequest.Create(
            "local-test-model",
            largeState,
            NamedQuestion("team", Question.ChoiceFromKeys("Route ticket", "billing", "technical"))
        )
        largeReq.Options.MinLabelMass = 0.0
        largeReq.Options.FenceNonce = "fedcba9876543210"

        using let singleDecodeCts = CancellationTokenSource(TimeSpan.FromMilliseconds(30.0))
        let swSingleDecodeAbort = Stopwatch.StartNew()
        let singleDecodeOutcome = await singleBatchClient.TryDecideAsync(largeReq, singleDecodeCts.Token)
        swSingleDecodeAbort.Stop()
        Assert.Equal(DecisionStatus.Cancelled, singleDecodeOutcome.Status)
        Assert.True(
            swSingleDecodeAbort.ElapsedMilliseconds < 5000L,
            "Single-batch native mid-prefix abort took too long: ${swSingleDecodeAbort.ElapsedMilliseconds} ms"
        )

        // Exact recovery on singleBatchBackend immediately after aborting inside llama_decode!
        let afterSingleDecodeResp = await singleBatchClient.DecideAsync(baselineReq)
        LlamaCancellationIntegrationTests.AssertExactMatch(singleBatchBaseline, afterSingleDecodeResp)
        output.WriteLine(
            "Model hybrid=${singleBatchBackend.IsHybridOrRecurrent}, single-batch mid-prefix abort elapsed=${swSingleDecodeAbort.ElapsedMilliseconds} ms (cancel after 30 ms)"
        )

        // 3. Multi-chunk mid-prefix cancellation via native llama.cpp abort_callback on backend (nBatch=256).
        using let prefixCts = CancellationTokenSource(TimeSpan.FromMilliseconds(25.0))
        let swPrefixAbort = Stopwatch.StartNew()
        let prefixOutcome = await client.TryDecideAsync(largeReq, prefixCts.Token)
        swPrefixAbort.Stop()
        Assert.Equal(DecisionStatus.Cancelled, prefixOutcome.Status)
        Assert.True(
            swPrefixAbort.ElapsedMilliseconds < 5000L,
            "Native mid-prefix abort took too long: ${swPrefixAbort.ElapsedMilliseconds} ms"
        )
        output.WriteLine(
            "Multi-chunk mid-prefix abort elapsed=${swPrefixAbort.ElapsedMilliseconds} ms (cancel after 25 ms)"
        )

        // Verify immediate clean recovery after mid-prefix native abort: exact baseline match!
        let afterPrefixResp = await client.DecideAsync(baselineReq)
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, afterPrefixResp)

        // 4. Mid-branch cancellation + queued caller cancellation + queued handoff on a multi-question batch.
        let multiBranchReq = DecisionRequest.Create(
            "local-test-model",
            "Short shared state so prefix completes quickly and cancellation lands mid-branch.",
            NamedQuestion("q1", Question.ChoiceFromKeys("Category?", "billing", "technical", "sales")),
            NamedQuestion("q2", Question.ChoiceFromKeys("Priority?", "low", "medium", "high")),
            NamedQuestion("q3", Question.Score("Severity?", "Minor", "Moderate", "Severe")),
            NamedQuestion("q4", Question.Noul("Needs escalation?", "Yes", "No")),
            NamedQuestion("q5", Question.Noul("Refund requested?", "Yes", "No")),
            NamedQuestion("q6", Question.Noul("Resolved?", "Yes", "No")),
            NamedQuestion("q7", Question.Noul("VIP account?", "Yes", "No")),
            NamedQuestion("q8", Question.Noul("Needs legal review?", "Yes", "No"))
        )
        multiBranchReq.Options.Permutations = 2
        multiBranchReq.Options.MinLabelMass = 0.0
        multiBranchReq.Options.FenceNonce = "1122334455667788"

        // Start in-flight 16-branch decision with a deadline that lands mid-branch.
        let swMulti = Stopwatch.StartNew()
        let inFlightTask = client.TryDecideAsync(multiBranchReq, TimeSpan.FromMilliseconds(120.0))

        // While inFlightTask holds the semaphore, queue one caller that cancels on a 25ms timeout
        // and another caller that waits for handoff and must succeed cleanly.
        await Task.Delay(15)
        let queuedCancelledTask = client.TryDecideAsync(baselineReq, TimeSpan.FromMilliseconds(25.0))
        let queuedSuccessTask = client.TryDecideAsync(baselineReq)

        let queuedCancelOutcome = await queuedCancelledTask.WaitAsync(TimeSpan.FromSeconds(5.0))
        let multiOutcome = await inFlightTask.WaitAsync(TimeSpan.FromSeconds(10.0))
        let multiElapsed = swMulti.ElapsedMilliseconds
        let queuedOutcome = await queuedSuccessTask.WaitAsync(TimeSpan.FromSeconds(15.0))
        let totalHandoffElapsed = swMulti.ElapsedMilliseconds

        output.WriteLine(
            "Mid-branch deadline=${multiElapsed} ms, queued cancel=${queuedCancelOutcome.Elapsed.TotalMilliseconds:F1} ms, total handoff=${totalHandoffElapsed} ms"
        )

        Assert.Equal(DecisionStatus.DeadlineExceeded, queuedCancelOutcome.Status)
        Assert.Equal(DecisionStatus.DeadlineExceeded, multiOutcome.Status)
        Assert.Equal(DecisionStatus.Succeeded, queuedOutcome.Status)
        Assert.NotNull(queuedOutcome.Response)
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, queuedOutcome.Response!!)

        // 5. Concurrent Dispose() aborts an in-flight uncancellable (CancellationToken.None) decode promptly.
        let disposeBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu()
        )
        let disposeClient = DecisionClient(disposeBackend, "local-test-model")
        let inFlightUncancellable = disposeClient.TryDecideAsync(largeReq, CancellationToken.None)
        await Task.Delay(25)
        let swDispose = Stopwatch.StartNew()
        disposeBackend.Dispose()
        let disposeOutcome = await inFlightUncancellable.WaitAsync(TimeSpan.FromSeconds(5.0))
        swDispose.Stop()

        Assert.False(disposeOutcome.IsSuccess)
        Assert.True(
            swDispose.ElapsedMilliseconds < 5000L,
            "Dispose() with in-flight uncancellable decode took too long: ${swDispose.ElapsedMilliseconds} ms"
        )
        let afterDisposeOutcome = await disposeClient.TryDecideAsync(baselineReq)
        Assert.Equal(DecisionStatus.Failed, afterDisposeOutcome.Status)
        Assert.IsType[ObjectDisposedException](afterDisposeOutcome.Error)
        output.WriteLine("Concurrent Dispose() unwind elapsed=${swDispose.ElapsedMilliseconds} ms")
    }
}
