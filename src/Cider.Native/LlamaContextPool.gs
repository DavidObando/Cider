package Cider.Native

import System
import System.Collections.Generic
import System.Runtime.InteropServices
import System.Threading
import System.Threading.Tasks

// Per-slot native abort flag, aligned UTC deadline and monotonic request generation counter
// so cancelling or timing out a decision on one context slot aborts only that slot without
// affecting concurrent sibling slots sharing the same loaded model.
public class SlotAbortControl {
    private const DeadlineOffset = 8
    private var abortFlagPtr nint = IntPtr.Zero
    private var activeRequestGen int64 = 0L

    public init() {
        abortFlagPtr = Marshal.AllocHGlobal(16)
        Marshal.WriteInt32(abortFlagPtr, 0)
        Marshal.WriteInt64(abortFlagPtr, DeadlineOffset, -1L)
        Interlocked.MemoryBarrier()
    }

    public prop AbortFlagPtr nint -> abortFlagPtr

    // Only the slot owner sets the deadline, outside native decode. The timer can be delayed
    // by thread pool saturation, but a native worker can still check expiry at each poll.
    internal func SetDeadline(deadline DateTimeOffset?) {
        Marshal.WriteInt64(abortFlagPtr, DeadlineOffset, deadline?.UtcTicks ?? -1L)
        Interlocked.MemoryBarrier()
    }

    shared {
        internal func DeadlineExpired(ptr nint) bool {
            let ticks = Marshal.ReadInt64(ptr, DeadlineOffset)
            return ticks >= 0L && DateTimeOffset.UtcNow.UtcTicks >= ticks
        }
    }

    // Begins a cancellable native request scope on this slot: advances the generation counter,
    // clears the abort flag, rechecks disposal (preventing a lost Dispose signal), and binds
    // cancellationToken so cancellation writes 1 strictly to this slot's unmanaged flag.
    public func BeginRequest(cancellationToken CancellationToken, isDisposing() -> bool)(
        generation int64,
        registration CancellationTokenRegistration
    ) {
        let gen = Interlocked.Increment(ref activeRequestGen)
        WriteAbortFlag(0)
        if isDisposing() {
            WriteAbortFlag(1)
            throw ObjectDisposedException("LlamaCppBackend")
        }
        var reg CancellationTokenRegistration = default
        if cancellationToken.CanBeCanceled {
            reg = cancellationToken.Register(
                () -> {
                    if Interlocked.Read(in activeRequestGen) == gen {
                        WriteAbortFlag(1)
                    }
                }
            )
        }
        return gen, reg
    }

    // Invalidates the request generation and synchronously drains any running cancellation callback.
    public func EndRequest(registration CancellationTokenRegistration) {
        Interlocked.Increment(ref activeRequestGen)
        registration.Dispose()
        SetDeadline(nil)
    }

    public func SignalAbort() {
        WriteAbortFlag(1)
    }

    public func ResetAbortFlag() {
        WriteAbortFlag(0)
    }

    public func WriteAbortFlag(value int32) {
        let ptr = abortFlagPtr
        if ptr != IntPtr.Zero {
            Marshal.WriteInt32(ptr, value)
            Interlocked.MemoryBarrier()
        }
    }

    public func ReadAbortFlag() int32 {
        let ptr = abortFlagPtr
        if ptr == IntPtr.Zero {
            return 0
        }
        Interlocked.MemoryBarrier()
        return Marshal.ReadInt32(ptr)
    }

    // Frees the unmanaged abort control. Must be called only after native abort callbacks
    // have been detached and the owning llama_context has been freed.
    public func FreeNative() nint {
        let ptr = abortFlagPtr
        if ptr != IntPtr.Zero {
            abortFlagPtr = IntPtr.Zero
            Marshal.FreeHGlobal(ptr)
        }
        return ptr
    }
}

// Slot contract for ContextSlotPool: exposes slot index, resident prefix tracker, and abort control.
public interface IContextPoolSlot {
    prop SlotIndex int32 {
        get;
    }
    prop PrefixTracker PrefixTokenTracker {
        get;
    }
    prop AbortControl SlotAbortControl {
        get;
    }
}

// Per-context slot owned by LlamaCppBackend: independent llama_context (n_seq_max=1),
// independent KV/SSM memory, independent abort flag, independent prefix tracker, and scratch logits buffer.
internal class LlamaContextSlot : IContextPoolSlot {
    private let slotIndex int32
    private let prefixTracker PrefixTokenTracker = PrefixTokenTracker()
    private let abortControl SlotAbortControl

    public var CtxPtr nint
    public var MemPtr nint
    public var VocabLogits[]float32

    public init(slotIndex int32, ctxPtr nint, memPtr nint, abortControl SlotAbortControl, vocabSize int32) {
        this.slotIndex = slotIndex
        CtxPtr = ctxPtr
        MemPtr = memPtr
        this.abortControl = abortControl
        VocabLogits = if vocabSize > 0 {
            [vocabSize]float32
        } else {
            []float32{}
        }
    }

    public prop SlotIndex int32 -> slotIndex
    public prop PrefixTracker PrefixTokenTracker -> prefixTracker
    public prop AbortControl SlotAbortControl -> abortControl
}

// Bounded, cancellable, prefix-affinity pool of context slots.
//
// Lock ordering (strict DAG, deadlock-free):
//   1. barrierLock (taken only by ExecuteExclusive / BeginDisposeAndDrain)
//   2. permits SemaphoreSlim (workers acquire 1 permit; barrier callers acquire all N permits)
//   3. poolLock (short leaf lock protecting only idleSlots list mutation)
public class ContextSlotPool[TSlot IContextPoolSlot] {
    private let slots[]TSlot
    private let idleSlots List[TSlot]
    private let permits SemaphoreSlim
    private let poolLock object = Object()
    private let barrierLock object = Object()
    private var activeCount int32 = 0
    private var peakActiveCount int32 = 0
    private var disposeStarted int32 = 0

    public init(slots[]TSlot) {
        if slots.Length < 1 {
            throw ArgumentOutOfRangeException("slots", slots.Length, "Context pool must contain at least 1 slot")
        }
        this.slots = slots
        idleSlots = List[TSlot](slots.Length)
        for s in slots {
            idleSlots.Add(s)
        }
        permits = SemaphoreSlim(slots.Length, slots.Length)
    }

    public prop Capacity int32 -> slots.Length
    public prop ActiveCount int32 -> Volatile.Read(in activeCount)
    public prop PeakActiveCount int32 -> Volatile.Read(in peakActiveCount)
    public prop IsDisposing bool -> Volatile.Read(in disposeStarted) != 0

    public func GetSlot(index int32) TSlot -> slots[index]

    public prop AllSlots[]TSlot -> slots

    // Total resident KV tokens currently tracked across all slots in the pool.
    public prop TotalResidentTokenCount int32 {
        get {
            var total = 0
            for s in slots {
                total = total + s.PrefixTracker.ResidentCount
            }
            return total
        }
    }

    // Checks out an idle slot synchronously, blocking with cancellation support when all slots are busy.
    public func Checkout(prefixTokens[]int32, preferPrefixAffinity bool, cancellationToken CancellationToken) TSlot {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposing()
        permits.Wait(cancellationToken)
        try {
            EnsureNotDisposing()
            cancellationToken.ThrowIfCancellationRequested()
            return TakeBestIdleSlot(prefixTokens, preferPrefixAffinity)
        } catch (Exception) {
            permits.Release()
            rethrow
        }
    }

    // Checks out an idle slot asynchronously, waiting with cancellation support when all slots are busy.
    public async func CheckoutAsync(
        prefixTokens[]int32,
        preferPrefixAffinity bool,
        cancellationToken CancellationToken
    ) TSlot {
        cancellationToken.ThrowIfCancellationRequested()
        EnsureNotDisposing()
        await permits.WaitAsync(cancellationToken).ConfigureAwait(false)
        try {
            EnsureNotDisposing()
            cancellationToken.ThrowIfCancellationRequested()
            return TakeBestIdleSlot(prefixTokens, preferPrefixAffinity)
        } catch (Exception) {
            permits.Release()
            rethrow
        }
    }

    // Returns a checked-out slot to the idle pool (at MRU position) and releases its permit.
    public func Release(slot TSlot) {
        lock poolLock {
            idleSlots.Add(slot)
        }
        Interlocked.Decrement(ref activeCount)
        permits.Release()
    }

    // Signals every slot's native abort flag immediately.
    public func SignalAllAbortFlags() {
        for s in slots {
            s.AbortControl.SignalAbort()
        }
    }

    // Runs action while holding exclusive ownership of every slot in the pool (e.g., ClearPrefixCache).
    public func ExecuteExclusive(action() -> void) {
        EnsureNotDisposing()
        lock barrierLock {
            EnsureNotDisposing()
            var acquired = 0
            try {
                while acquired < slots.Length {
                    permits.Wait()
                    acquired = acquired + 1
                }
                EnsureNotDisposing()
                action()
            } finally {
                if acquired > 0 {
                    permits.Release(acquired)
                }
            }
        }
    }

    // Marks the pool as disposing, immediately signals every slot's abort flag so in-flight native
    // decodes stop promptly, drains all active slots, and invokes disposeAction once under full barrier.
    // Returns true if this call performed disposal, false if another thread already began disposal.
    public func BeginDisposeAndDrain(disposeAction() -> void) bool {
        if Interlocked.Exchange(ref disposeStarted, 1) != 0 {
            return false
        }
        SignalAllAbortFlags()
        lock barrierLock {
            var acquired = 0
            try {
                while acquired < slots.Length {
                    permits.Wait()
                    acquired = acquired + 1
                }
                disposeAction()
            } finally {
                if acquired > 0 {
                    permits.Release(acquired)
                }
            }
        }
        return true
    }

    private func EnsureNotDisposing() {
        if Volatile.Read(in disposeStarted) != 0 {
            throw ObjectDisposedException("LlamaCppBackend")
        }
    }

    // Selects the optimal idle slot under poolLock:
    //   1. When preferPrefixAffinity is enabled, maximize LongestCommonPrefixWith(prefixTokens).
    //   2. Among ties with LCP > 0, prefer least wasted truncation (smallest ResidentCount - LCP),
    //      then lowest SlotIndex.
    //   3. Among ties with LCP == 0, prefer an empty slot (ResidentCount == 0, lowest SlotIndex)
    //      so warm prefixes on other slots are preserved; if all idle slots are warm, pick the
    //      least-recently-used idle slot (lowest index in idleSlots).
    private func TakeBestIdleSlot(prefixTokens[]int32, preferPrefixAffinity bool) TSlot {
        var chosen TSlot
        lock poolLock {
            if idleSlots.Count == 0 {
                throw InvalidOperationException("ContextSlotPool invariant violated: permit acquired with no idle slot")
            }
            var bestIdx = 0
            if idleSlots.Count > 1 {
                if preferPrefixAffinity && prefixTokens.Length > 0 {
                    var bestLcp = idleSlots[0].PrefixTracker.LongestCommonPrefixWith(prefixTokens)
                    var bestRes = idleSlots[0].PrefixTracker.ResidentCount
                    var bestSlotIdx = idleSlots[0].SlotIndex

                    for i in 1 ... idleSlots.Count {
                        let cand = idleSlots[i]
                        let candLcp = cand.PrefixTracker.LongestCommonPrefixWith(prefixTokens)
                        let candRes = cand.PrefixTracker.ResidentCount
                        let candSlotIdx = cand.SlotIndex

                        if IsBetterCandidate(candLcp, candRes, candSlotIdx, bestLcp, bestRes, bestSlotIdx) {
                            bestIdx = i
                            bestLcp = candLcp
                            bestRes = candRes
                            bestSlotIdx = candSlotIdx
                        }
                    }
                } else {
                    // Without prefix affinity, pick the idle slot with the lowest SlotIndex for determinism.
                    var bestSlotIdx = idleSlots[0].SlotIndex
                    for i in 1 ... idleSlots.Count {
                        let candSlotIdx = idleSlots[i].SlotIndex
                        if candSlotIdx < bestSlotIdx {
                            bestIdx = i
                            bestSlotIdx = candSlotIdx
                        }
                    }
                }
            }
            chosen = idleSlots[bestIdx]
            idleSlots.RemoveAt(bestIdx)
        }

        let currentActive = Interlocked.Increment(ref activeCount)
        RecordPeakActive(currentActive)
        return chosen
    }

    private func IsBetterCandidate(
        candLcp int32,
        candRes int32,
        candSlotIdx int32,
        bestLcp int32,
        bestRes int32,
        bestSlotIdx int32
    ) bool {
        if candLcp != bestLcp {
            return candLcp > bestLcp
        }
        if candLcp > 0 {
            let candOvershoot = candRes - candLcp
            let bestOvershoot = bestRes - bestLcp
            if candOvershoot != bestOvershoot {
                return candOvershoot < bestOvershoot
            }
            return candSlotIdx < bestSlotIdx
        }
        // Both have LCP == 0: prefer an empty slot over evicting a warm slot.
        let candEmpty = candRes == 0
        let bestEmpty = bestRes == 0
        if candEmpty != bestEmpty {
            return candEmpty
        }
        if candEmpty {
            return candSlotIdx < bestSlotIdx
        }
        // Both are warm with LCP == 0: keep the earlier entry in idleSlots (LRU).
        return false
    }

    private func RecordPeakActive(current int32) {
        while true {
            let observed = Volatile.Read(in peakActiveCount)
            if current <= observed {
                return
            }
            if Interlocked.CompareExchange(ref peakActiveCount, current, observed) == observed {
                return
            }
        }
    }
}
