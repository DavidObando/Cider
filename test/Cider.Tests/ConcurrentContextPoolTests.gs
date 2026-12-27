package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Collections.Generic
import System.Runtime.InteropServices
import System.Threading
import System.Threading.Tasks
import Xunit

internal class MockPoolSlot : IContextPoolSlot {
    private let slotIndex int32
    private let prefixTracker PrefixTokenTracker = PrefixTokenTracker()
    private let abortControl SlotAbortControl = SlotAbortControl()

    public init(slotIndex int32) {
        this.slotIndex = slotIndex
    }

    public prop SlotIndex int32 -> slotIndex
    public prop PrefixTracker PrefixTokenTracker -> prefixTracker
    public prop AbortControl SlotAbortControl -> abortControl

    public func Free() {
        abortControl.FreeNative()
    }
}

// Backend that requires `requiredConcurrency` callers to enter ScoreBatchAsync simultaneously
// before any of them can complete, proving SystemOneServer does not serialize backend execution.
internal class BarrierConcurrentBackend : ILogitBackend {
    private let inner DeterministicLogitBackend = DeterministicLogitBackend()
    private let requiredConcurrency int32
    private var currentActive int32 = 0
    private var peakActive int32 = 0
    private let allArrived TaskCompletionSource[bool] =
    TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)

    public init(requiredConcurrency int32) {
        this.requiredConcurrency = requiredConcurrency
    }

    public prop PeakActive int32 -> Volatile.Read(in peakActive)

    public func Name() string -> "barrier-concurrent"

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        return inner.ScoreBatch(batch, request)
    }

    public async func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) BatchScoreResult {
        let cur = Interlocked.Increment(ref currentActive)
        RecordPeak(cur)
        try {
            if cur >= requiredConcurrency {
                allArrived.TrySetResult(true)
            }
            await allArrived.Task.WaitAsync(TimeSpan.FromSeconds(5.0), cancellationToken).ConfigureAwait(false)
            return inner.ScoreBatch(batch, request, cancellationToken)
        } finally {
            Interlocked.Decrement(ref currentActive)
        }
    }

    private func RecordPeak(val int32) {
        while true {
            let obs = Volatile.Read(in peakActive)
            if val <= obs {
                return
            }
            if Interlocked.CompareExchange(ref peakActive, val, obs) == obs {
                return
            }
        }
    }
}

public class ConcurrentContextPoolTests {
    @Fact
    public func NativePoll_ObservesDeadlineWithoutTimerAndResetsOnRelease() {
        let slots = ConcurrentContextPoolTests.MakeSlots(2)
        try {
            let poll = Marshal.GetDelegateForFunctionPointer[LlamaAbortCallback](LlamaCppBackend.AbortCallbackPtr)
            let ctrl = slots[0].AbortControl
            let (_, reg) = ctrl.BeginRequest(CancellationToken.None, () -> false)
            try {
                ctrl.SetDeadline(DateTimeOffset.MaxValue)
                Assert.Equal(uint8(0), poll(ctrl.AbortFlagPtr))
                ctrl.SetDeadline(DateTimeOffset.MinValue)
                Assert.Equal(0, ctrl.ReadAbortFlag())
                Assert.Equal(uint8(1), poll(ctrl.AbortFlagPtr))
                Assert.Equal(uint8(0), poll(slots[1].AbortControl.AbortFlagPtr))
            } finally {
                ctrl.EndRequest(reg)
            }
            Assert.Equal(uint8(0), poll(ctrl.AbortFlagPtr))
        } finally {
            ConcurrentContextPoolTests.FreeSlots(slots)
        }
    }

    shared {
        private func MakeSlots(count int32)[]MockPoolSlot {
            let slots = [count]MockPoolSlot
            for i in 0 ... count {
                slots[i] = MockPoolSlot(i)
            }
            return slots
        }

        private func FreeSlots(slots[]MockPoolSlot) {
            for s in slots {
                s.Free()
            }
        }
    }

    @Fact
    public async func ContextSlotPool_EnforcesBoundedConcurrency_AndCancelsQueuedCallerCleanly() {
        let slots = ConcurrentContextPoolTests.MakeSlots(2)
        try {
            let pool = ContextSlotPool[MockPoolSlot](slots)
            Assert.Equal(2, pool.Capacity)
            Assert.Equal(0, pool.ActiveCount)

            // Check out both available slots.
            let s0 = pool.Checkout([]int32{1, 2, 3}, true, CancellationToken.None)
            let s1 = pool.Checkout([]int32{4, 5, 6}, true, CancellationToken.None)
            Assert.NotEqual(s0.SlotIndex, s1.SlotIndex)
            Assert.Equal(2, pool.ActiveCount)
            Assert.Equal(2, pool.PeakActiveCount)

            // 3rd caller queues and cancels promptly without touching either active slot.
            using let queuedCts = CancellationTokenSource()
            let queuedCancelTask = pool.CheckoutAsync([]int32{7, 8}, true, queuedCts.Token)
            await Task.Delay(30)
            Assert.False(queuedCancelTask.IsCompleted)

            queuedCts.Cancel()
            await Assert.ThrowsAnyAsync[OperationCanceledException](() -> queuedCancelTask)
            Assert.Equal(2, pool.ActiveCount)
            Assert.Equal(0, s0.AbortControl.ReadAbortFlag())
            Assert.Equal(0, s1.AbortControl.ReadAbortFlag())

            // 4th caller queues and unblocks as soon as slot 0 is released.
            let queuedWaiterTask = pool.CheckoutAsync([]int32{1, 2, 3}, true, CancellationToken.None)
            await Task.Delay(30)
            Assert.False(queuedWaiterTask.IsCompleted)

            pool.Release(s0)
            let handedOff = await queuedWaiterTask.WaitAsync(TimeSpan.FromSeconds(3.0))
            Assert.Equal(s0.SlotIndex, handedOff.SlotIndex)
            Assert.Equal(2, pool.ActiveCount)

            pool.Release(handedOff)
            pool.Release(s1)
            Assert.Equal(0, pool.ActiveCount)
        } finally {
            ConcurrentContextPoolTests.FreeSlots(slots)
        }
    }

    @Fact
    public func ContextSlotPool_PrefixAffinity_PicksLongestMatch_PrefersExactAndEmpty_AndEvictsLru() {
        let slots = ConcurrentContextPoolTests.MakeSlots(3)
        try {
            let pool = ContextSlotPool[MockPoolSlot](slots)

            // 1. All empty -> picks slot 0.
            let first = pool.Checkout([]int32{10, 20, 30, 40}, true, CancellationToken.None)
            Assert.Equal(0, first.SlotIndex)
            first.PrefixTracker.SetResidentTokens([]int32{10, 20, 30, 40})
            pool.Release(first)

            // 2. Disjoint prefix (LCP=0) prefers empty slot 1 over evicting warm slot 0.
            let second = pool.Checkout([]int32{90, 91, 92}, true, CancellationToken.None)
            Assert.Equal(1, second.SlotIndex)
            second.PrefixTracker.SetResidentTokens([]int32{90, 91, 92})
            pool.Release(second)

            // 3. Query matching slot 0 prefix returns slot 0 (LCP=4 vs LCP=0).
            let third = pool.Checkout([]int32{10, 20, 30, 40, 50}, true, CancellationToken.None)
            Assert.Equal(0, third.SlotIndex)
            pool.Release(third)

            // 4. Populate slot 2 with an extended prefix sharing [10, 20, 30, 40] + overshoot [50, 60].
            let fourth = pool.Checkout([]int32{77, 78}, true, CancellationToken.None)
            Assert.Equal(2, fourth.SlotIndex)
            fourth.PrefixTracker.SetResidentTokens([]int32{10, 20, 30, 40, 50, 60})
            pool.Release(fourth)

            // 5. Query [10, 20, 30, 40] has LCP=4 on both slot 0 (exact, overshoot 0) and slot 2 (overshoot 2):
            // must pick exact-match slot 0.
            let exactPick = pool.Checkout([]int32{10, 20, 30, 40}, true, CancellationToken.None)
            Assert.Equal(0, exactPick.SlotIndex)
            pool.Release(exactPick)

            // 6. Query [10, 20, 30, 40, 50, 60] has LCP=6 on slot 2 vs LCP=4 on slot 0: must pick slot 2.
            let longerPick = pool.Checkout([]int32{10, 20, 30, 40, 50, 60}, true, CancellationToken.None)
            Assert.Equal(2, longerPick.SlotIndex)
            pool.Release(longerPick)

            // 7. Current idle LRU order is: slot 1 (oldest), slot 0, slot 2 (newest).
            // A disjoint prefix (LCP=0 across all warm slots) must evict LRU slot 1.
            let lruEvict = pool.Checkout([]int32{500, 501, 502}, true, CancellationToken.None)
            Assert.Equal(1, lruEvict.SlotIndex)
            pool.Release(lruEvict)

            Assert.Equal(4 + 3 + 6, pool.TotalResidentTokenCount)
        } finally {
            ConcurrentContextPoolTests.FreeSlots(slots)
        }
    }

    @Fact
    public async func ContextSlotPool_PerSlotAbortIsolation_AndDisposeAbortsAndDrainsAllActiveSlots() {
        let slots = ConcurrentContextPoolTests.MakeSlots(2)
        try {
            let pool = ContextSlotPool[MockPoolSlot](slots)
            let s0 = pool.Checkout([]int32{1}, false, CancellationToken.None)
            let s1 = pool.Checkout([]int32{2}, false, CancellationToken.None)

            using let cts0 = CancellationTokenSource()
            using let cts1 = CancellationTokenSource()
            let (_, reg0) = s0.AbortControl.BeginRequest(cts0.Token, () -> pool.IsDisposing)
            let (_, reg1) = s1.AbortControl.BeginRequest(cts1.Token, () -> pool.IsDisposing)

            Assert.Equal(0, s0.AbortControl.ReadAbortFlag())
            Assert.Equal(0, s1.AbortControl.ReadAbortFlag())

            // Cancelling slot 0 aborts ONLY slot 0; slot 1 remains completely untouched.
            cts0.Cancel()
            Assert.Equal(1, s0.AbortControl.ReadAbortFlag())
            Assert.Equal(0, s1.AbortControl.ReadAbortFlag())

            s0.AbortControl.EndRequest(reg0)
            s0.AbortControl.ResetAbortFlag()
            Assert.Equal(0, s0.AbortControl.ReadAbortFlag())
            Assert.Equal(0, s1.AbortControl.ReadAbortFlag())

            // Start a fresh uncancellable request on slot 0 while slot 1 is still active.
            let (_, reg0b) = s0.AbortControl.BeginRequest(CancellationToken.None, () -> pool.IsDisposing)
            Assert.Equal(0, s0.AbortControl.ReadAbortFlag())

            var disposeActionRan = 0
            let disposeTask = Task.Run(
                () -> pool.BeginDisposeAndDrain(
                    () -> {
                        Volatile.Write(ref disposeActionRan, 1)
                    }
                )
            )

            // Wait briefly for BeginDisposeAndDrain to set disposeStarted and signal every slot's abort flag.
            let sw = System.Diagnostics.Stopwatch.StartNew()
            while (s0.AbortControl.ReadAbortFlag() == 0 || s1.AbortControl.ReadAbortFlag() == 0) &&
                sw.ElapsedMilliseconds < 2000L {
                await Task.Delay(5)
            }
            Assert.True(pool.IsDisposing)
            Assert.Equal(1, s0.AbortControl.ReadAbortFlag())
            Assert.Equal(1, s1.AbortControl.ReadAbortFlag())
            // Dispose action MUST NOT run while any slot is still checked out!
            await Task.Delay(25)
            Assert.Equal(0, Volatile.Read(in disposeActionRan))
            Assert.False(disposeTask.IsCompleted)

            // Release slot 0: dispose must still wait for slot 1.
            s0.AbortControl.EndRequest(reg0b)
            pool.Release(s0)
            await Task.Delay(25)
            Assert.Equal(0, Volatile.Read(in disposeActionRan))

            // Release slot 1: dispose drains and runs disposeAction immediately.
            s1.AbortControl.EndRequest(reg1)
            pool.Release(s1)

            let ran = await disposeTask.WaitAsync(TimeSpan.FromSeconds(3.0))
            Assert.True(ran)
            Assert.Equal(1, Volatile.Read(in disposeActionRan))

            // Subsequent disposal is idempotent and checkouts fail with ObjectDisposedException.
            Assert.False(pool.BeginDisposeAndDrain(() -> { }))
            Assert.Throws[ObjectDisposedException](() -> pool.Checkout([]int32{1}, false, CancellationToken.None))
            await Assert.ThrowsAsync[ObjectDisposedException](
                () -> pool.CheckoutAsync([]int32{1}, false, CancellationToken.None)
            )
            Assert.Throws[ObjectDisposedException](() -> pool.ExecuteExclusive(() -> { }))
        } finally {
            ConcurrentContextPoolTests.FreeSlots(slots)
        }
    }

    @Fact
    public async func ContextSlotPool_ExecuteExclusive_DrainsActiveSlots_AndSerializesAgainstNewCheckouts() {
        let slots = ConcurrentContextPoolTests.MakeSlots(2)
        try {
            let pool = ContextSlotPool[MockPoolSlot](slots)
            let s0 = pool.Checkout([]int32{1}, false, CancellationToken.None)

            let insideBarrier = ManualResetEventSlim(false)
            let releaseBarrier = ManualResetEventSlim(false)
            var activeDuringExclusive = -1

            let exclusiveTask = Task.Run(
                () -> pool.ExecuteExclusive(
                    () -> {
                        activeDuringExclusive = pool.ActiveCount
                        insideBarrier.Set()
                        releaseBarrier.Wait(5000)
                    }
                )
            )

            await Task.Delay(25)
            Assert.False(insideBarrier.IsSet)

            // Release active slot so ExecuteExclusive enters.
            pool.Release(s0)
            Assert.True(insideBarrier.Wait(3000))
            Assert.Equal(0, activeDuringExclusive)

            // New checkout blocks while ExecuteExclusive holds all permits.
            let blockedCheckout = pool.CheckoutAsync([]int32{2}, false, CancellationToken.None)
            await Task.Delay(25)
            Assert.False(blockedCheckout.IsCompleted)

            releaseBarrier.Set()
            await exclusiveTask.WaitAsync(TimeSpan.FromSeconds(3.0))

            let checkedOut = await blockedCheckout.WaitAsync(TimeSpan.FromSeconds(3.0))
            pool.Release(checkedOut)
            insideBarrier.Dispose()
            releaseBarrier.Dispose()
        } finally {
            ConcurrentContextPoolTests.FreeSlots(slots)
        }
    }

    @Fact
    public func LlamaCppBackend_ComputeDefaultSlotThreads_AndBuildContextParams_PreventsOversubscription() {
        // maxConcurrency == 1 preserves llama.cpp default thread counts, up to the available cores.
        Assert.Equal(4, LlamaCppBackend.ComputeDefaultSlotThreads(4, 20, 1))
        Assert.Equal(8, LlamaCppBackend.ComputeDefaultSlotThreads(8, 16, 1))
        Assert.Equal(20, LlamaCppBackend.ComputeDefaultSlotThreads(0, 20, 1))

        // maxConcurrency > 1 divides available cores fairly and never exceeds baseThreads or drops below 1.
        Assert.Equal(4, LlamaCppBackend.ComputeDefaultSlotThreads(4, 20, 2))
        Assert.Equal(4, LlamaCppBackend.ComputeDefaultSlotThreads(4, 20, 4))
        Assert.Equal(2, LlamaCppBackend.ComputeDefaultSlotThreads(4, 20, 8))
        Assert.Equal(1, LlamaCppBackend.ComputeDefaultSlotThreads(4, 4, 4))
        Assert.Equal(1, LlamaCppBackend.ComputeDefaultSlotThreads(4, 2, 4))
        Assert.Equal(5, LlamaCppBackend.ComputeDefaultSlotThreads(20, 20, 4))
        Assert.Equal(5, LlamaCppBackend.ComputeDefaultSlotThreads(0, 20, 4))

        // BuildContextParams keeps n_threads that fit the cores when maxConcurrency == 1, and divides when > 1.
        var baseParams = LlamaContextParams()
        baseParams.n_threads = 8
        baseParams.n_threads_batch = 16

        let single = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 1, 16)
        Assert.Equal(8, single.n_threads)
        Assert.Equal(16, single.n_threads_batch)
        Assert.Equal(1U, single.n_seq_max)
        Assert.Equal(uint8(1), single.swa_full)

        let pooled = LlamaCppBackend.BuildContextParams(baseParams, 4096U, 512U, nint(1), nint(2), 4, 16)
        Assert.Equal(4, pooled.n_threads)
        Assert.Equal(4, pooled.n_threads_batch)
        Assert.Equal(1U, pooled.n_seq_max)
        Assert.Equal(uint8(1), pooled.swa_full)
    }

    @Fact
    public func LlamaCppBackend_RejectsNonPositiveMaxConcurrency() {
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend("nonexistent.gguf", maxConcurrency: 0))
        Assert.Throws[ArgumentOutOfRangeException](() -> LlamaCppBackend("nonexistent.gguf", maxConcurrency: -2))
        Assert.Null(LlamaCppBackend.TryCreate("nonexistent.gguf", maxConcurrency: 0))
        Assert.Null(LlamaCppBackend.TryCreate("nonexistent.gguf", maxConcurrency: -1))
    }

    @Fact
    public func ServerCliOptions_ParsesAndValidatesContextPoolSize() {
        let defaults = ServerCliOptions.Parse([]string{"--backend", "llamacpp"})
        Assert.Equal(1, defaults.ContextPoolSize)

        let explicitPool = ServerCliOptions.Parse([]string{"--context-pool-size", "4"})
        Assert.Equal(4, explicitPool.ContextPoolSize)

        let aliasPool = ServerCliOptions.Parse([]string{"--concurrency", "3"})
        Assert.Equal(3, aliasPool.ContextPoolSize)

        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--context-pool-size", "0"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--context-pool-size", "-2"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--context-pool-size", "abc"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--context-pool-size"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--concurrency", "0"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--concurrency", "-1"}))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--concurrency"}))
    }

    @Fact
    public async func SystemOneServer_DispatchesConcurrentRequestsToBackendWithoutSerialization() {
        let backend = BarrierConcurrentBackend(2)
        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")
        server.MaxInflight = 4

        let body = `{"model":"jev-1.13.0","state":"Customer requested a refund.","questions":{"refund":{"type":"noul","instructions":"Refund requested?","criteria":{"true":"Yes","false":"No"}}}}`

        let t1 = server.HandleRawRequestAsync("POST", "/v1/systemone", nil, body)
        let t2 = server.HandleRawRequestAsync("POST", "/v1/systemone", nil, body)
        let responses = await Task.WhenAll(t1, t2).WaitAsync(TimeSpan.FromSeconds(5.0))

        Assert.Equal(200, responses[0].StatusCode)
        Assert.Equal(200, responses[1].StatusCode)
        Assert.True(backend.PeakActive >= 2)
    }
}
