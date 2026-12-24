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

        // No DecisionClient timer: an expired batch must stop on the slot itself, even on a warm cache hit.
        let expired = PromptPlanner.Plan(baselineReq)
        expired.EffectiveDeadline = DateTimeOffset.UtcNow.AddSeconds(-1.0)
        Assert.Throws[OperationCanceledException](() -> backend.ScoreBatch(expired, baselineReq))
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, await client.DecideAsync(baselineReq))

        // 2. Single-batch mid-prefix cancellation INSIDE a single llama_decode call via native abort_callback.
        // Synchronize directly on OnNativeAbortCallbackPoll so we prove llama_decode itself aborted
        // natively (rather than a managed check before or after llama_decode).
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

        var singleBatchBranchesStarted = 0
        var singleBatchPolls = 0
        singleBatchBackend.OnBranchDecodeStarting = (_, _) -> {
            Interlocked.Increment(ref singleBatchBranchesStarted)
        }
        using let singleDecodeCts = CancellationTokenSource()
        singleBatchBackend.OnNativeAbortCallbackPoll = () -> {
            if Interlocked.Increment(ref singleBatchPolls) == 1 {
                singleDecodeCts.Cancel()
            }
        }
        let abortsBeforeSingle = singleBatchBackend.NativeDecodeAbortCount
        let swSingleDecodeAbort = Stopwatch.StartNew()
        let singleDecodeOutcome = await singleBatchClient.TryDecideAsync(largeReq, singleDecodeCts.Token)
        swSingleDecodeAbort.Stop()
        singleBatchBackend.OnNativeAbortCallbackPoll = nil
        singleBatchBackend.OnBranchDecodeStarting = nil

        let singleAbortRc = singleBatchBackend.LastNativeDecodeStatus
        Assert.Equal(DecisionStatus.Cancelled, singleDecodeOutcome.Status)
        Assert.Equal(0, Volatile.Read(in singleBatchBranchesStarted))
        Assert.True(Volatile.Read(in singleBatchPolls) >= 1)
        Assert.Equal(abortsBeforeSingle + 1, singleBatchBackend.NativeDecodeAbortCount)
        Assert.Equal(2, singleAbortRc)
        Assert.True(
            swSingleDecodeAbort.ElapsedMilliseconds < 5000L,
            "Single-batch native mid-prefix abort took too long: ${swSingleDecodeAbort.ElapsedMilliseconds} ms"
        )

        // Exact recovery on singleBatchBackend immediately after aborting inside llama_decode!
        let afterSingleDecodeResp = await singleBatchClient.DecideAsync(baselineReq)
        LlamaCancellationIntegrationTests.AssertExactMatch(singleBatchBaseline, afterSingleDecodeResp)
        output.WriteLine(
            "Model hybrid=${singleBatchBackend.IsHybridOrRecurrent}, single-batch native prefix abort elapsed=${swSingleDecodeAbort.ElapsedMilliseconds} ms (rc=$singleAbortRc, polls=${Volatile.Read(in singleBatchPolls)})"
        )

        // 3. Multi-chunk mid-prefix native abort on backend (nBatch=256), cancelling on native poll inside prefix decode.
        var prefixTestBranchesStarted = 0
        var prefixPolls = 0
        backend.OnBranchDecodeStarting = (_, _) -> {
            Interlocked.Increment(ref prefixTestBranchesStarted)
        }
        using let prefixCts = CancellationTokenSource()
        backend.OnNativeAbortCallbackPoll = () -> {
            if Interlocked.Increment(ref prefixPolls) == 2 {
                prefixCts.Cancel()
            }
        }
        let abortsBeforePrefix = backend.NativeDecodeAbortCount
        let swPrefixAbort = Stopwatch.StartNew()
        let prefixOutcome = await client.TryDecideAsync(largeReq, prefixCts.Token)
        swPrefixAbort.Stop()
        backend.OnNativeAbortCallbackPoll = nil
        backend.OnBranchDecodeStarting = nil

        Assert.Equal(DecisionStatus.Cancelled, prefixOutcome.Status)
        Assert.Equal(0, Volatile.Read(in prefixTestBranchesStarted))
        Assert.Equal(abortsBeforePrefix + 1, backend.NativeDecodeAbortCount)
        Assert.Equal(2, backend.LastNativeDecodeStatus)
        Assert.True(
            swPrefixAbort.ElapsedMilliseconds < 5000L,
            "Native mid-prefix abort took too long: ${swPrefixAbort.ElapsedMilliseconds} ms"
        )
        output.WriteLine(
            "Multi-chunk native prefix abort elapsed=${swPrefixAbort.ElapsedMilliseconds} ms (rc=${backend.LastNativeDecodeStatus}, branchesStarted=0)"
        )

        // Verify immediate clean recovery after mid-prefix native abort: exact baseline match!
        let afterPrefixResp = await client.DecideAsync(baselineReq)
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, afterPrefixResp)

        // 4. Native suffix (mid-branch) abort INSIDE branch 1's llama_decode + exact baseline recovery.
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

        var suffixBranchesStarted = 0
        var suffixPolls = 0
        using let nativeSuffixCts = CancellationTokenSource()
        backend.OnBranchDecodeStarting = (branchIdx, _) -> {
            Interlocked.Increment(ref suffixBranchesStarted)
            if branchIdx == 1 {
                // Arm cancellation on the first native abort_callback poll inside branch 1's suffix llama_decode.
                backend.OnNativeAbortCallbackPoll = () -> {
                    if Interlocked.Increment(ref suffixPolls) == 1 {
                        nativeSuffixCts.Cancel()
                    }
                }
            }
        }
        let abortsBeforeSuffix = backend.NativeDecodeAbortCount
        let swSuffixAbort = Stopwatch.StartNew()
        let suffixOutcome = await client.TryDecideAsync(multiBranchReq, nativeSuffixCts.Token)
        swSuffixAbort.Stop()
        backend.OnNativeAbortCallbackPoll = nil
        backend.OnBranchDecodeStarting = nil

        let suffixAbortRc = backend.LastNativeDecodeStatus
        Assert.Equal(DecisionStatus.Cancelled, suffixOutcome.Status)
        Assert.Equal(2, Volatile.Read(in suffixBranchesStarted))
        Assert.True(Volatile.Read(in suffixPolls) >= 1)
        Assert.Equal(abortsBeforeSuffix + 1, backend.NativeDecodeAbortCount)
        Assert.Equal(2, suffixAbortRc)

        let afterSuffixResp = await client.DecideAsync(baselineReq)
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, afterSuffixResp)
        output.WriteLine(
            "Native suffix abort elapsed=${swSuffixAbort.ElapsedMilliseconds} ms (rc=$suffixAbortRc, branchesStarted=2/16, polls=${Volatile.Read(in suffixPolls)})"
        )

        // 5. Hook-based mid-branch cancellation + queued caller cancellation + queued handoff.
        let branch0Started = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        let queuedReady = ManualResetEventSlim(false)
        var branchesStarted = 0
        using let midBranchCts = CancellationTokenSource()

        backend.OnBranchDecodeStarting = (branchIdx, _) -> {
            let count = Interlocked.Increment(ref branchesStarted)
            if branchIdx == 0 {
                branch0Started.TrySetResult(true)
            } else if count == 2 {
                // Hold briefly right as branch 1 starts until the test thread queues the waiting callers,
                // then clear the hook and fire cancellation deterministically mid-branch.
                queuedReady.Wait(5000)
                backend.OnBranchDecodeStarting = nil
                midBranchCts.Cancel()
            }
        }

        let swMulti = Stopwatch.StartNew()
        let inFlightTask = client.TryDecideAsync(multiBranchReq, midBranchCts.Token)

        // Wait until prefix decode has completed and native branch 0 decode has started.
        await branch0Started.Task.WaitAsync(TimeSpan.FromSeconds(15.0))

        // Queue one caller that expires immediately while queued, and another that waits for handoff.
        let queuedCancelledTask = client.TryDecideAsync(baselineReq, TimeSpan.FromMilliseconds(25.0))
        let queuedSuccessTask = client.TryDecideAsync(baselineReq)

        let queuedCancelOutcome = await queuedCancelledTask.WaitAsync(TimeSpan.FromSeconds(5.0))
        Assert.Equal(DecisionStatus.DeadlineExceeded, queuedCancelOutcome.Status)
        Assert.False(inFlightTask.IsCompleted)
        Assert.False(queuedSuccessTask.IsCompleted)

        // Release branch 1 to trigger deterministic mid-branch cancellation while queuedSuccessTask is waiting.
        queuedReady.Set()

        let multiOutcome = await inFlightTask.WaitAsync(TimeSpan.FromSeconds(10.0))
        let multiElapsed = swMulti.ElapsedMilliseconds
        backend.OnBranchDecodeStarting = nil
        let queuedOutcome = await queuedSuccessTask.WaitAsync(TimeSpan.FromSeconds(15.0))
        let totalHandoffElapsed = swMulti.ElapsedMilliseconds
        queuedReady.Dispose()

        let startedCount = Volatile.Read(in branchesStarted)
        output.WriteLine(
            "Mid-branch queued handoff cancel=${multiElapsed} ms (branchesStarted=$startedCount/16), queued cancel=${queuedCancelOutcome.Elapsed.TotalMilliseconds:F1} ms, total handoff=${totalHandoffElapsed} ms"
        )

        Assert.True(startedCount >= 2 && startedCount < 16, "Expected mid-branch abort after branch 0, got $startedCount/16")
        Assert.Equal(DecisionStatus.Cancelled, multiOutcome.Status)
        Assert.Equal(DecisionStatus.Succeeded, queuedOutcome.Status)
        Assert.NotNull(queuedOutcome.Response)
        LlamaCancellationIntegrationTests.AssertExactMatch(baselineResp, queuedOutcome.Response!!)

        // 6. Concurrent Dispose() aborts an in-flight uncancellable (CancellationToken.None) decode promptly.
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
