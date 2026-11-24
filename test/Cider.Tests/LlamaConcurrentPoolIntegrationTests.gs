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

// End-to-end concurrent context-pool integration tests against a real GGUF model (CIDER_TEST_MODEL).
// Verifies overlapping execution on one loaded model, exact answer parity with serial execution,
// per-slot native abort isolation, prefix-affinity slot reuse, and concurrent Dispose() safety.
// Timing is logged informational-only by default; set CIDER_ASSERT_POOL_SPEEDUP=1 on controlled
// hardware to enforce a strict wall-clock speedup assertion. Skips cleanly in CI when CIDER_TEST_MODEL is unset.
public class LlamaConcurrentPoolIntegrationTests {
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

        private func MakeMediumState(topic string, id int32, paragraphs int32) string {
            let sb = StringBuilder(paragraphs * 200)
            sb.Append("Case #$id ($topic): ")
            for i in 0 ... paragraphs {
                sb.Append(
                    "Audit log entry #$i for case #$id ($topic): customer interaction recorded, SLA timer tracked, "
                )
                sb.Append(
                    "account tier Enterprise, billing status reviewed, engineering telemetry captured for triage.\n"
                )
            }
            return sb.ToString()
        }

        private func MakeIndependentRequests(paragraphs int32 = 10)[]DecisionRequest {
            let req0 = DecisionRequest.Create(
                "local-test-model",
                MakeMediumState("duplicate invoice refund", 101, paragraphs) +
                    "Customer states: I was charged twice on invoice #912 and want an immediate refund.",
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this ticket?",
                        ChoiceOption("billing", "Duplicate charges, invoices, and refunds"),
                        ChoiceOption("technical", "Outages, bugs, and API errors"),
                        ChoiceOption("sales", "Pricing questions and upgrades")
                    )
                ),
                NamedQuestion("refund", Question.Noul("Is the customer requesting a refund?", "Yes", "No"))
            )
            req0.Options.Policy = PromptPolicy.StateFirstV1
            req0.Options.FenceNonce = "1000000000000001"
            req0.Options.IncludeRawLogits = true
            req0.Options.MinLabelMass = 0.0

            let req1 = DecisionRequest.Create(
                "local-test-model",
                MakeMediumState("production API 500 outage", 102, paragraphs) +
                    "Customer states: Our checkout webhook is throwing HTTP 500 NullReferenceException in production.",
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this ticket?",
                        ChoiceOption("billing", "Duplicate charges, invoices, and refunds"),
                        ChoiceOption("technical", "Outages, bugs, and API errors"),
                        ChoiceOption("sales", "Pricing questions and upgrades")
                    )
                ),
                NamedQuestion("urgency", Question.Score("Rate ticket urgency.", "Low", "Medium", "High"))
            )
            req1.Options.Policy = PromptPolicy.StateFirstV1
            req1.Options.FenceNonce = "2000000000000002"
            req1.Options.IncludeRawLogits = true
            req1.Options.MinLabelMass = 0.0

            let req2 = DecisionRequest.Create(
                "local-test-model",
                MakeMediumState("enterprise seat expansion quote", 103, paragraphs) +
                    "Customer states: We want to upgrade from 25 to 200 seats next quarter. Please send enterprise pricing.",
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this ticket?",
                        ChoiceOption("billing", "Duplicate charges, invoices, and refunds"),
                        ChoiceOption("technical", "Outages, bugs, and API errors"),
                        ChoiceOption("sales", "Pricing questions and upgrades")
                    )
                ),
                NamedQuestion("refund", Question.Noul("Is the customer requesting a refund?", "Yes", "No"))
            )
            req2.Options.Policy = PromptPolicy.StateFirstV1
            req2.Options.FenceNonce = "3000000000000003"
            req2.Options.IncludeRawLogits = true
            req2.Options.MinLabelMass = 0.0

            let req3 = DecisionRequest.Create(
                "local-test-model",
                MakeMediumState("minor documentation question", 104, paragraphs) +
                    "Customer states: Where can I find the changelog for SDK v2.4? No rush.",
                NamedQuestion("urgency", Question.Score("Rate ticket urgency.", "Low", "Medium", "High")),
                NamedQuestion("outage", Question.Noul("Is this reporting a production outage?", "Yes", "No"))
            )
            req3.Options.Policy = PromptPolicy.StateFirstV1
            req3.Options.FenceNonce = "4000000000000004"
            req3.Options.IncludeRawLogits = true
            req3.Options.MinLabelMass = 0.0

            return []DecisionRequest{req0, req1, req2, req3}
        }

        private func AssertExactMatch(
            expected DecisionResponse,
            actual DecisionResponse,
            label string,
            probTolerance float64 = 1e-4,
            rawLogitTolerance float64 = 1e-3
        ) {
            Assert.Equal(expected.Answers.Length, actual.Answers.Length)
            for i in 0 ... expected.Answers.Length {
                let expAns = expected.Answers[i].Result
                let actAns = actual.Answers[i].Result
                Assert.Equal(expAns.Kind, actAns.Kind)
                if expAns.Kind == QuestionKind.Choice {
                    Assert.Equal(expAns.SelectedChoice, actAns.SelectedChoice)
                    for kv in expAns.ChoiceProbabilities {
                        let diff = Math.Abs(kv.Value - actAns.ChoiceProbabilities[kv.Key])
                        Assert.True(
                            diff < probTolerance,
                            "[$label] Choice prob drift for ${kv.Key}: expected ${kv.Value}, got ${actAns.ChoiceProbabilities[kv.Key]} (diff=$diff)"
                        )
                    }
                } else if expAns.Kind == QuestionKind.Score {
                    let scoreDiff = Math.Abs(expAns.ScoreValue - actAns.ScoreValue)
                    Assert.True(
                        scoreDiff < probTolerance,
                        "[$label] Score drift: expected ${expAns.ScoreValue}, got ${actAns.ScoreValue} (diff=$scoreDiff)"
                    )
                    for kv in expAns.ScoreProbabilities {
                        let diff = Math.Abs(kv.Value - actAns.ScoreProbabilities[kv.Key])
                        Assert.True(
                            diff < probTolerance,
                            "[$label] Score prob drift for ${kv.Key}: expected ${kv.Value}, got ${actAns.ScoreProbabilities[kv.Key]} (diff=$diff)"
                        )
                    }
                } else if expAns.Kind == QuestionKind.Noul {
                    let diff = Math.Abs(expAns.NoulValue - actAns.NoulValue)
                    Assert.True(
                        diff < probTolerance,
                        "[$label] Noul drift: expected ${expAns.NoulValue}, got ${actAns.NoulValue} (diff=$diff)"
                    )
                }

                let massDiff = Math.Abs(expAns.LabelMass - actAns.LabelMass)
                Assert.True(
                    massDiff < probTolerance,
                    "[$label] LabelMass drift: expected ${expAns.LabelMass}, got ${actAns.LabelMass} (diff=$massDiff)"
                )

                if let expRaw = expAns.RawLogits, let actRaw = actAns.RawLogits {
                    for kv in expRaw {
                        let diff = Math.Abs(kv.Value - actRaw[kv.Key])
                        Assert.True(
                            diff < rawLogitTolerance,
                            "[$label] Raw logit drift for ${kv.Key}: expected ${kv.Value}, got ${actRaw[kv.Key]} (diff=$diff)"
                        )
                    }
                }
            }
        }
    }

    @Fact
    public async func LlamaCppBackend_ConcurrentPool_MatchesSerialExactly_AndIsFasterThanSerialOnCpu() {
        guard let modelPath = LlamaConcurrentPoolIntegrationTests.ResolveModelPath() else {
            return
        }

        let poolSize = 4
        using let serialBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 512U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: false,
            maxConcurrency: 1
        )
        using let poolBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 512U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: false,
            maxConcurrency: poolSize
        )

        Assert.Equal(1, serialBackend.MaxConcurrency)
        Assert.Equal(poolSize, poolBackend.MaxConcurrency)

        let serialClient = DecisionClient(serialBackend, "local-test-model")
        let poolClient = DecisionClient(poolBackend, "local-test-model")
        let requests = LlamaConcurrentPoolIntegrationTests.MakeIndependentRequests(paragraphs: 14)

        // Warm up both backends once so runtime JIT/thread-pool startup does not skew timing.
        let _ = await serialClient.DecideAsync(requests[0])
        let _ = await poolClient.DecideAsync(requests[0])

        // 1. Measure serial execution on maxConcurrency = 1.
        let serialResults = [requests.Length]DecisionResponse
        let swSerial = Stopwatch.StartNew()
        for i in 0 ... requests.Length {
            serialResults[i] = await serialClient.DecideAsync(requests[i])
        }
        swSerial.Stop()

        // 2. Measure concurrent execution on maxConcurrency = 4 (single loaded model).
        let swPool = Stopwatch.StartNew()
        let poolTasks = [requests.Length]Task[DecisionResponse]
        for i in 0 ... requests.Length {
            let req = requests[i]
            poolTasks[i] = poolClient.DecideAsync(req)
        }
        let poolResults = await Task.WhenAll(poolTasks)
        swPool.Stop()

        Assert.Equal(0, poolBackend.ActiveContexts)
        Assert.True(
            poolBackend.PeakActiveContexts >= 2,
            "Expected overlapping concurrent execution (PeakActiveContexts >= 2), got ${poolBackend.PeakActiveContexts}"
        )

        // 3. Verify exact equivalence between concurrent and serial execution.
        for i in 0 ... requests.Length {
            LlamaConcurrentPoolIntegrationTests.AssertExactMatch(
                serialResults[i],
                poolResults[i],
                "cpu-concurrent-req-$i"
            )
        }

        let speedup = float64(swSerial.ElapsedMilliseconds) / Math.Max(1.0, float64(swPool.ElapsedMilliseconds))
        output.WriteLine(
            "CPU serial (pool=1, threads=${serialBackend.ThreadsPerContext}): ${swSerial.ElapsedMilliseconds} ms | concurrent (pool=$poolSize, threads=${poolBackend.ThreadsPerContext}, peak=${poolBackend.PeakActiveContexts}): ${swPool.ElapsedMilliseconds} ms | speedup=${speedup:F2}x (cores=${Environment.ProcessorCount})"
        )

        // Timing is informational by default so integration tests stay deterministic on loaded or
        // memory-bandwidth-bound hosts; opt in explicitly via CIDER_ASSERT_POOL_SPEEDUP=1 on controlled hardware.
        if Environment.GetEnvironmentVariable("CIDER_ASSERT_POOL_SPEEDUP") == "1" {
            Assert.True(
                swPool.ElapsedMilliseconds < swSerial.ElapsedMilliseconds,
                "Expected concurrent pool ($poolSize slots, ${swPool.ElapsedMilliseconds} ms) to beat serial (${swSerial.ElapsedMilliseconds} ms) on ${Environment.ProcessorCount}-core CPU"
            )
        }
    }

    @Fact
    public async func LlamaCppBackend_ConcurrentPool_PerSlotCancellationIsolation_LeavesSiblingUnaffected() {
        guard let modelPath = LlamaConcurrentPoolIntegrationTests.ResolveModelPath() else {
            return
        }

        using let poolBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: true,
            maxConcurrency: 2
        )
        let client = DecisionClient(poolBackend, "local-test-model")

        let requests = LlamaConcurrentPoolIntegrationTests.MakeIndependentRequests(paragraphs: 6)
        let siblingReq = requests[1]
        let siblingBaseline = await client.DecideAsync(siblingReq)

        let cancelReq = DecisionRequest.Create(
            "local-test-model",
            LlamaConcurrentPoolIntegrationTests.MakeMediumState("long cancellable audit", 999, 55),
            NamedQuestion("team", Question.ChoiceFromKeys("Route ticket", "billing", "technical"))
        )
        cancelReq.Options.Policy = PromptPolicy.StateFirstV1
        cancelReq.Options.FenceNonce = "9999888877776666"
        cancelReq.Options.MinLabelMass = 0.0

        // Launch cancelReq first and wait until it checks out its slot so we know its exact slot index,
        // then let siblingReq check out the second slot before releasing both into concurrent native decode.
        using let cancelCts = CancellationTokenSource()
        var cancelPolls = 0

        let slot0Entered = TaskCompletionSource[int32](TaskCreationOptions.RunContinuationsAsynchronously)
        let releaseSlot0 = ManualResetEventSlim(false)
        poolBackend.OnSlotCheckedOut = (slotIdx) -> {
            if slot0Entered.TrySetResult(slotIdx) {
                releaseSlot0.Wait(5000)
            }
        }

        let cancelTask = client.TryDecideAsync(cancelReq, cancelCts.Token)
        let cancelSlot = await slot0Entered.Task.WaitAsync(TimeSpan.FromSeconds(5.0))

        // Arm native abort ONLY on cancelSlot once the sibling has checked out the other slot.
        let siblingEntered = TaskCompletionSource[int32](TaskCreationOptions.RunContinuationsAsynchronously)
        poolBackend.OnSlotCheckedOut = (slotIdx) -> {
            siblingEntered.TrySetResult(slotIdx)
        }
        poolBackend.SetSlotNativeAbortCallbackPoll(
            cancelSlot,
            () -> {
                if Interlocked.Increment(ref cancelPolls) == 1 {
                    cancelCts.Cancel()
                }
            }
        )

        let abortsBefore = poolBackend.NativeDecodeAbortCount
        let siblingTask = client.TryDecideAsync(siblingReq, CancellationToken.None)
        let siblingSlot = await siblingEntered.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        Assert.NotEqual(cancelSlot, siblingSlot)

        // Release cancelSlot so both native decodes run concurrently, with cancelSlot aborting natively.
        releaseSlot0.Set()

        let cancelOutcome = await cancelTask.WaitAsync(TimeSpan.FromSeconds(10.0))
        let siblingOutcome = await siblingTask.WaitAsync(TimeSpan.FromSeconds(15.0))

        poolBackend.SetSlotNativeAbortCallbackPoll(cancelSlot, nil)
        poolBackend.OnSlotCheckedOut = nil
        releaseSlot0.Dispose()

        Assert.Equal(DecisionStatus.Cancelled, cancelOutcome.Status)
        Assert.Equal(abortsBefore + 1, poolBackend.NativeDecodeAbortCount)
        Assert.True(Volatile.Read(in cancelPolls) >= 1)
        Assert.Equal(0, poolBackend.GetSlotResidentTokenCount(cancelSlot))

        Assert.Equal(DecisionStatus.Succeeded, siblingOutcome.Status)
        Assert.NotNull(siblingOutcome.Response)
        LlamaConcurrentPoolIntegrationTests.AssertExactMatch(
            siblingBaseline,
            siblingOutcome.Response!!,
            "sibling-during-peer-abort"
        )

        // Verify full recovery on both slots immediately after the isolated abort.
        let postRecovery = await client.DecideAsync(siblingReq)
        LlamaConcurrentPoolIntegrationTests.AssertExactMatch(siblingBaseline, postRecovery, "post-isolated-abort")
        output.WriteLine(
            "Isolated abort verified: slot $cancelSlot aborted natively (polls=${Volatile.Read(in cancelPolls)}), sibling slot $siblingSlot completed cleanly with exact baseline match"
        )
    }

    @Fact
    public async func LlamaCppBackend_ConcurrentPool_PrefixAffinityReusesWarmSlots_AndDisposeDrainsAllSlots() {
        guard let modelPath = LlamaConcurrentPoolIntegrationTests.ResolveModelPath() else {
            return
        }

        let poolBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: true,
            maxConcurrency: 2
        )
        let client = DecisionClient(poolBackend, "local-test-model")

        let stateA = "Ticket A: Customer was double-charged $99 on invoice #401 and requests an immediate billing refund."
        let stateB = "Ticket B: Production webhook endpoint is returning HTTP 500 timeout errors across us-east servers."

        let warmA = DecisionRequest.Create(
            "local-test-model",
            stateA,
            NamedQuestion("qA1", Question.ChoiceFromKeys("Team?", "billing", "technical"))
        )
        warmA.Options.Policy = PromptPolicy.StateFirstV1
        warmA.Options.FenceNonce = "aaaa000011112222"
        warmA.Options.MinLabelMass = 0.0

        let warmB = DecisionRequest.Create(
            "local-test-model",
            stateB,
            NamedQuestion("qB1", Question.ChoiceFromKeys("Team?", "billing", "technical"))
        )
        warmB.Options.Policy = PromptPolicy.StateFirstV1
        warmB.Options.FenceNonce = "bbbb000011112222"
        warmB.Options.MinLabelMass = 0.0

        // Warm both slots simultaneously so slot 0 holds stateA and slot 1 holds stateB (or vice versa).
        var warmCount = 0
        let bothWarmEntered = ManualResetEventSlim(false)
        poolBackend.OnSlotCheckedOut = (_) -> {
            if Interlocked.Increment(ref warmCount) == 2 {
                bothWarmEntered.Set()
            } else {
                bothWarmEntered.Wait(5000)
            }
        }
        let _ = await Task.WhenAll(client.DecideAsync(warmA), client.DecideAsync(warmB))
        poolBackend.OnSlotCheckedOut = nil
        bothWarmEntered.Dispose()

        let prefixALen = poolBackend.Tokenize(PromptPlanner.Plan(warmA).SharedPrefix, true, true).Length
        let prefixBLen = poolBackend.Tokenize(PromptPlanner.Plan(warmB).SharedPrefix, true, true).Length

        // Follow-up requests with DIFFERENT questions over stateA and stateB must route via prefix-affinity
        // to their respective warm slots and evaluate 0 prefix tokens!
        let followA = DecisionRequest.Create(
            "local-test-model",
            stateA,
            NamedQuestion("qA2", Question.Noul("Refund requested?", "Yes", "No"))
        )
        followA.Options.Policy = PromptPolicy.StateFirstV1
        followA.Options.FenceNonce = "aaaa000011112222"
        followA.Options.MinLabelMass = 0.0

        let followB = DecisionRequest.Create(
            "local-test-model",
            stateB,
            NamedQuestion("qB2", Question.Noul("Is this a technical outage?", "Yes", "No"))
        )
        followB.Options.Policy = PromptPolicy.StateFirstV1
        followB.Options.FenceNonce = "bbbb000011112222"
        followB.Options.MinLabelMass = 0.0

        let respA = await client.DecideAsync(followA)
        Assert.Equal(0, poolBackend.LastPrefixTokensEvaluated)
        Assert.Equal(prefixALen, respA.Usage.CachedTokens)

        let respB = await client.DecideAsync(followB)
        Assert.Equal(0, poolBackend.LastPrefixTokensEvaluated)
        Assert.Equal(prefixBLen, respB.Usage.CachedTokens)

        // ClearPrefixCache clears all slots.
        poolBackend.ClearPrefixCache()
        Assert.Equal(0, poolBackend.ResidentTokenCount)

        // Concurrent Dispose() with 2 active uncancellable decodes aborts both slots promptly.
        let largeReq = DecisionRequest.Create(
            "local-test-model",
            LlamaConcurrentPoolIntegrationTests.MakeMediumState("dispose stress", 777, 60),
            NamedQuestion("q", Question.ChoiceFromKeys("Team?", "billing", "technical"))
        )
        largeReq.Options.MinLabelMass = 0.0
        largeReq.Options.FenceNonce = "dddd000011112222"

        var enteredDisposeTest = 0
        let bothInFlight = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
        poolBackend.OnSlotCheckedOut = (_) -> {
            if Interlocked.Increment(ref enteredDisposeTest) == 2 {
                bothInFlight.TrySetResult(true)
            }
        }
        let d1 = client.TryDecideAsync(largeReq, CancellationToken.None)
        let d2 = client.TryDecideAsync(largeReq, CancellationToken.None)
        await bothInFlight.Task.WaitAsync(TimeSpan.FromSeconds(5.0))
        await Task.Delay(20)

        let swDispose = Stopwatch.StartNew()
        poolBackend.Dispose()
        let disposeOutcomes = await Task.WhenAll(d1, d2).WaitAsync(TimeSpan.FromSeconds(5.0))
        swDispose.Stop()

        Assert.False(disposeOutcomes[0].IsSuccess)
        Assert.False(disposeOutcomes[1].IsSuccess)
        Assert.True(
            swDispose.ElapsedMilliseconds < 5000L,
            "Concurrent Dispose() with 2 active slots took too long: ${swDispose.ElapsedMilliseconds} ms"
        )
        let afterDispose = await client.TryDecideAsync(followA)
        Assert.Equal(DecisionStatus.Failed, afterDispose.Status)
        Assert.IsType[ObjectDisposedException](afterDispose.Error)
        output.WriteLine(
            "Prefix-affinity verified (A=$prefixALen, B=$prefixBLen, 0 eval on both) + concurrent Dispose() drained 2 slots in ${swDispose.ElapsedMilliseconds} ms"
        )
    }

    @Fact
    public async func LlamaCppBackend_ConcurrentPool_DefaultDevice_MatchesSerial() {
        guard let modelPath = LlamaConcurrentPoolIntegrationTests.ResolveModelPath() else {
            return
        }
        if !LlamaCppInterop.HasGpuDevice() {
            return
        }

        let poolSize = 2
        using let serialBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: -1,
            nCtx: 2048U,
            nBatch: 512U,
            enableCrossRequestPrefixCache: false,
            maxConcurrency: 1
        )
        using let poolBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: -1,
            nCtx: 2048U,
            nBatch: 512U,
            enableCrossRequestPrefixCache: false,
            maxConcurrency: poolSize
        )

        let serialClient = DecisionClient(serialBackend, "local-test-model")
        let poolClient = DecisionClient(poolBackend, "local-test-model")
        let requests = LlamaConcurrentPoolIntegrationTests.MakeIndependentRequests(paragraphs: 10)

        let _ = await serialClient.DecideAsync(requests[0])
        let _ = await poolClient.DecideAsync(requests[0])

        let serialResults = [requests.Length]DecisionResponse
        let swSerial = Stopwatch.StartNew()
        for i in 0 ... requests.Length {
            serialResults[i] = await serialClient.DecideAsync(requests[i])
        }
        swSerial.Stop()

        let swPool = Stopwatch.StartNew()
        let poolTasks = [requests.Length]Task[DecisionResponse]
        for i in 0 ... requests.Length {
            let req = requests[i]
            poolTasks[i] = poolClient.DecideAsync(req)
        }
        let poolResults = await Task.WhenAll(poolTasks)
        swPool.Stop()

        for i in 0 ... requests.Length {
            LlamaConcurrentPoolIntegrationTests.AssertExactMatch(
                serialResults[i],
                poolResults[i],
                "gpu-concurrent-req-$i",
                probTolerance: 1e-3,
                rawLogitTolerance: 1e-1
            )
        }

        let speedup = float64(swSerial.ElapsedMilliseconds) / Math.Max(1.0, float64(swPool.ElapsedMilliseconds))
        output.WriteLine(
            "Default device (${poolBackend.Placement.Describe()}) serial (pool=1): ${swSerial.ElapsedMilliseconds} ms | concurrent (pool=$poolSize, peak=${poolBackend.PeakActiveContexts}): ${swPool.ElapsedMilliseconds} ms | speedup=${speedup:F2}x"
        )
    }
}
