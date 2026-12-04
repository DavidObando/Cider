package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.Text
import System.Threading
import System.Threading.Tasks

// Lifetime handle for an instance-scoped native log sink and/or stderr suppression guard.
internal class LlamaLogRegistration : IDisposable {
    internal let Logger ICiderLogger?
    internal let SuppressStderr bool
    private var disposed bool = false

    internal init(logger ICiderLogger?, suppressStderr bool) {
        Logger = logger
        SuppressStderr = suppressStderr
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if disposed {
            return
        }
        disposed = true
        LlamaLogDispatcher.UnregisterScope(this)
    }
}

// Queued work item drained by the dedicated native-log background delivery thread.
internal class NativeLogDeliveryItem {
    internal let Targets[]?ICiderLogger
    internal let Entry CiderLogEntry?
    internal let Fence TaskCompletionSource[bool]?

    // Flush-critical entries (and fences) must never be evicted to make room for new logs,
    // otherwise a flush could complete without delivering its buffered continuation line.
    internal let FlushCritical bool

    private init(targets[]?ICiderLogger, entry CiderLogEntry?, fence TaskCompletionSource[bool]?, flushCritical bool) {
        Targets = targets
        Entry = entry
        Fence = fence
        FlushCritical = flushCritical
    }

    shared {
        internal func ForLog(targets[]ICiderLogger, entry CiderLogEntry) NativeLogDeliveryItem ->
        NativeLogDeliveryItem(targets, entry, nil, false)

        internal func ForFlushLog(targets[]ICiderLogger, entry CiderLogEntry) NativeLogDeliveryItem ->
        NativeLogDeliveryItem(targets, entry, nil, true)

        internal func ForFence(fence TaskCompletionSource[bool]) NativeLogDeliveryItem ->
        NativeLogDeliveryItem(nil, nil, fence, false)
    }
}

// Thread-safe dispatcher bridging native llama.cpp/ggml log callbacks and Cider.Native diagnostics
// to ICiderLogger sinks while guaranteeing zero stderr output whenever a logger is attached or
// ExplicitConfiguration is active.
//
// Native log entries are NEVER delivered synchronously on the calling native llama.cpp thread:
// HandleNativeLog buffers/enqueues completed lines onto a FIFO queue drained by a dedicated
// background worker thread. This guarantees user logger callbacks cannot deadlock against
// LlamaCppInterop.syncLock, hookReconcileLock, LlamaCppBackend slot locks, or LlamaSession.syncRoot,
// nor free an active native context mid-llama_decode.
//
// Strict lock hierarchy (no cycles): hookReconcileLock -> LlamaCppInterop.syncLock -> stateLock -> deliveryLock.
// No lock is ever held while invoking user logger callbacks or waiting on a flush fence.
internal shared class LlamaLogDispatcher {
    private const MaxQueuedEntries int32 = 8192

    // Test-only override of the delivery queue cap so unit tests can deterministically exercise
    // the queue-full paths; 0 means "use MaxQueuedEntries".
    internal var QueuedEntryCapForTests int32 = 0

    // Test-only callback invoked after FlushNativeLogs has enqueued its continuation entry and
    // fence (before it waits on the fence), so tests can synchronize on the enqueue deterministically.
    internal var FlushEntriesEnqueuedForTests (() -> void)? = nil

    private let hookReconcileLock object = Object()
    private let stateLock object = Object()
    private let deliveryLock object = Object()
    private let deliveryQueue Queue[NativeLogDeliveryItem] = Queue[NativeLogDeliveryItem]()
    private var workerStarted bool = false
    private var workerThreadId int32 = -1
    private var globalLogger ICiderLogger? = nil
    private var globalSuppressStderr bool = false
    private var scopedSuppressStderrCount int32 = 0
    private let scopedRegistrations List[LlamaLogRegistration] = List[LlamaLogRegistration]()
    private let contBuffer StringBuilder = StringBuilder(256)
    private var contLevel CiderLogLevel = CiderLogLevel.Info

    internal prop ScopedRegistrationCount int32 {
        get {
            lock stateLock {
                return scopedRegistrations.Count
            }
        }
    }

    public prop HasActiveLogger bool {
        get {
            lock stateLock {
                if globalLogger != nil {
                    return true
                }
                for reg in scopedRegistrations {
                    if reg.Logger != nil {
                        return true
                    }
                }
                return false
            }
        }
    }

    public prop ShouldSuppressStderr bool {
        get {
            lock stateLock {
                if globalSuppressStderr || scopedSuppressStderrCount > 0 || globalLogger != nil {
                    return true
                }
                for reg in scopedRegistrations {
                    if reg.Logger != nil {
                        return true
                    }
                }
                return false
            }
        }
    }

    public func GetGlobalLogger() ICiderLogger? {
        lock stateLock {
            return globalLogger
        }
    }

    internal func GetGlobalSuppressStderr() bool {
        lock stateLock {
            return globalSuppressStderr
        }
    }

    public func SetGlobalLogger(logger ICiderLogger?) {
        FlushNativeLogs()
        lock stateLock {
            globalLogger = logger
        }
        ReconcileNativeHook()
    }

    public func SetGlobalSuppressStderr(suppress bool) {
        FlushNativeLogs()
        lock stateLock {
            globalSuppressStderr = suppress
        }
        ReconcileNativeHook()
    }

    public func RegisterScope(logger ICiderLogger?, suppressStderr bool) LlamaLogRegistration {
        let reg = LlamaLogRegistration(logger, suppressStderr)
        lock stateLock {
            scopedRegistrations.Add(reg)
            if suppressStderr {
                scopedSuppressStderrCount = scopedSuppressStderrCount + 1
            }
        }
        ReconcileNativeHook()
        return reg
    }

    internal func UnregisterScope(reg LlamaLogRegistration) {
        FlushNativeLogs()
        lock stateLock {
            if scopedRegistrations.Remove(reg) {
                if reg.SuppressStderr && scopedSuppressStderrCount > 0 {
                    scopedSuppressStderrCount = scopedSuppressStderrCount - 1
                }
            }
        }
        ReconcileNativeHook()
    }

    private func ShouldSuppressStderrUnsafe() bool {
        if globalSuppressStderr || scopedSuppressStderrCount > 0 || globalLogger != nil {
            return true
        }
        for reg in scopedRegistrations {
            if reg.Logger != nil {
                return true
            }
        }
        return false
    }

    // Serializes native hook reconciliation and rechecks current dispatcher state under
    // hookReconcileLock (releasing stateLock before calling LlamaCppInterop) so a concurrent
    // scope removal can never uninstall the hook after another thread registers an active sink.
    internal func ReconcileNativeHook(forceInstall bool = false, hookApply((bool) -> void)? = nil) {
        lock hookReconcileLock {
            var needHook = forceInstall
            if !needHook {
                lock stateLock {
                    needHook = ShouldSuppressStderrUnsafe()
                }
            }
            if let apply = hookApply {
                apply(needHook)
                return
            }
            if !LlamaCppInterop.IsLoaded {
                return
            }
            if needHook {
                LlamaCppInterop.InstallNativeLogHook()
            } else {
                LlamaCppInterop.UninstallNativeLogHook()
            }
        }
    }

    // Maps ggml_log_level integers (ggml.h) to CiderLogLevel.
    public func MapGgmlLogLevel(ggmlLevel int32) CiderLogLevel {
        if ggmlLevel == LlamaCppInterop.GGML_LOG_LEVEL_DEBUG {
            return CiderLogLevel.Debug
        }
        if ggmlLevel == LlamaCppInterop.GGML_LOG_LEVEL_WARN {
            return CiderLogLevel.Warning
        }
        if ggmlLevel == LlamaCppInterop.GGML_LOG_LEVEL_ERROR {
            return CiderLogLevel.Error
        }
        return CiderLogLevel.Info
    }

    // Receives raw text chunks from llama_log_set / ggml_log_set, reassembles GGML_LOG_LEVEL_CONT
    // continuation chunks into complete lines, and enqueues them for asynchronous delivery on the
    // dedicated background worker thread without invoking user callbacks on the native call stack.
    public func HandleNativeLog(ggmlLevel int32, text string) {
        if text.Length == 0 {
            return
        }

        var pending List[CiderLogEntry]? = nil
        var targets[]ICiderLogger = []ICiderLogger{}

        lock stateLock {
            targets = CollectActiveLoggersUnsafe(nil)
            if targets.Length == 0 {
                contBuffer.Clear()
                return
            }

            if ggmlLevel == LlamaCppInterop.GGML_LOG_LEVEL_CONT {
                pending = AppendTextAndExtractLinesUnsafe(text, contLevel, pending)
            } else {
                let mappedLevel = MapGgmlLogLevel(ggmlLevel)
                if contBuffer.Length > 0 {
                    let flushed = contBuffer.ToString().TrimEnd('\r', '\n')
                    contBuffer.Clear()
                    if flushed.Length > 0 {
                        let list = pending ?? List[CiderLogEntry]()
                        list.Add(CiderLogEntry(contLevel, "llama.cpp", flushed))
                        pending = list
                    }
                }
                contLevel = mappedLevel
                pending = AppendTextAndExtractLinesUnsafe(text, mappedLevel, pending)
            }
        }

        if let entries = pending {
            EnqueueLogEntries(targets, entries)
        }
    }

    // Flushes any buffered partial continuation line and waits until the background delivery worker
    // has finished delivering all previously queued native log entries (no-op wait when called
    // re-entrantly from the delivery worker thread itself).
    public func FlushNativeLogs() {
        var entry CiderLogEntry? = nil
        var targets[]ICiderLogger = []ICiderLogger{}

        lock stateLock {
            if contBuffer.Length > 0 {
                let flushed = contBuffer.ToString().TrimEnd('\r', '\n')
                contBuffer.Clear()
                if flushed.Length > 0 {
                    targets = CollectActiveLoggersUnsafe(nil)
                    if targets.Length > 0 {
                        entry = CiderLogEntry(contLevel, "llama.cpp", flushed)
                    }
                }
            }
        }

        var fence TaskCompletionSource[bool]? = nil
        var enqueuedCallback (() -> void)? = nil
        lock deliveryLock {
            if !workerStarted && deliveryQueue.Count == 0 && entry == nil {
                return
            }
            EnsureWorkerStartedLocked()
            if let e = entry {
                // The flushed continuation entry must be delivered before this flush's fence, so
                // enqueue it together with the fence and never evict either — even when the queue
                // is already at its cap.
                deliveryQueue.Enqueue(NativeLogDeliveryItem.ForFlushLog(targets, e))
            }
            // The delivery worker must never enqueue (and later block on) a fence it would have to
            // signal itself. A re-entrant flush still delivers the buffered entry above, but skips
            // the fence so it cannot deadlock the worker.
            if Environment.CurrentManagedThreadId != Volatile.Read(in workerThreadId) {
                let tcs = TaskCompletionSource[bool](TaskCreationOptions.RunContinuationsAsynchronously)
                deliveryQueue.Enqueue(NativeLogDeliveryItem.ForFence(tcs))
                fence = tcs
                enqueuedCallback = FlushEntriesEnqueuedForTests
            }
            Monitor.Pulse(deliveryLock)
        }

        if let callback = enqueuedCallback {
            callback()
        }

        if let waitFence = fence {
            waitFence.Task.GetAwaiter().GetResult()
        }
    }

    // Dispatches a Cider.Native diagnostic to the instance logger (if provided) and any active global
    // logger. Returns true if delivered to a logger OR if stderr is suppressed (explicit mode / active
    // logger), meaning the caller MUST NOT write to Console.Error.
    public func EmitCiderDiagnostic(
        level CiderLogLevel,
        category string,
        message string,
        instanceLogger ICiderLogger? = nil,
        suppressStderr bool = false
    ) bool {
        var targets[]ICiderLogger = []ICiderLogger{}
        var suppressed = suppressStderr

        lock stateLock {
            targets = CollectDiagnosticTargetsUnsafe(instanceLogger)
            if !suppressed {
                suppressed = ShouldSuppressStderrUnsafe()
            }
        }

        if targets.Length > 0 {
            for sink in targets {
                CiderLogger.SafeLog(sink, level, category, message)
            }
            return true
        }
        return suppressed
    }

    private func EnqueueLogEntries(targets[]ICiderLogger, entries List[CiderLogEntry]) {
        if entries.Count == 0 || targets.Length == 0 {
            return
        }
        lock deliveryLock {
            EnsureWorkerStartedLocked()
            for entry in entries {
                EnqueueItemLocked(NativeLogDeliveryItem.ForLog(targets, entry))
            }
            Monitor.Pulse(deliveryLock)
        }
    }

    private func EnqueueItemLocked(item NativeLogDeliveryItem) {
        // Flush fences and flush-critical entries are never dropped and never count against the
        // cap; only bounded log entries participate in eviction.
        if item.Fence == nil && !item.FlushCritical {
            let cap = if QueuedEntryCapForTests > 0 {
                QueuedEntryCapForTests
            } else {
                MaxQueuedEntries
            }
            if deliveryQueue.Count >= cap {
                // Evict the oldest log entry only when the queue head is a plain log item; a head
                // fence or flush-critical entry is preserved and the incoming log is dropped.
                let head = deliveryQueue.Peek()
                if head.Fence == nil && !head.FlushCritical {
                    deliveryQueue.Dequeue()
                } else {
                    return
                }
            }
        }
        deliveryQueue.Enqueue(item)
    }

    private func EnsureWorkerStartedLocked() {
        if workerStarted {
            return
        }
        workerStarted = true
        let worker = Thread(() -> LlamaLogDispatcher.DeliveryWorkerLoop())
        worker.IsBackground = true
        worker.Name = "Cider.Native.LogDispatcher"
        worker.Start()
    }

    private func DeliveryWorkerLoop() {
        Volatile.Write(ref workerThreadId, Environment.CurrentManagedThreadId)
        while true {
            var next NativeLogDeliveryItem? = nil
            lock deliveryLock {
                while deliveryQueue.Count == 0 {
                    Monitor.Wait(deliveryLock)
                }
                next = deliveryQueue.Dequeue()
            }
            if let work = next {
                if let fence = work.Fence {
                    fence.TrySetResult(true)
                } else if let targets = work.Targets, let entry = work.Entry {
                    for sink in targets {
                        CiderLogger.SafeLog(sink, entry.Level, entry.Category, entry.Message)
                    }
                }
            }
        }
    }

    private func AppendTextAndExtractLinesUnsafe(text string, level CiderLogLevel, existing List[CiderLogEntry]?) List[
        CiderLogEntry
    ]? {
        var entries = existing
        var start = 0
        for i in 0 ... text.Length {
            if text[i] == '\n' {
                if i > start {
                    contBuffer.Append(text, start, i - start)
                }
                let line = contBuffer.ToString().TrimEnd('\r')
                contBuffer.Clear()
                if line.Length > 0 {
                    let list = entries ?? List[CiderLogEntry]()
                    list.Add(CiderLogEntry(level, "llama.cpp", line))
                    entries = list
                }
                start = i + 1
            }
        }
        if start < text.Length {
            contBuffer.Append(text, start, text.Length - start)
            if contBuffer.Length >= 4096 {
                let overflowLine = contBuffer.ToString().TrimEnd('\r', '\n')
                contBuffer.Clear()
                if overflowLine.Length > 0 {
                    let list = entries ?? List[CiderLogEntry]()
                    list.Add(CiderLogEntry(level, "llama.cpp", overflowLine))
                    entries = list
                }
            }
        }
        return entries
    }

    private func CollectActiveLoggersUnsafe(extra ICiderLogger?)[]ICiderLogger {
        let list = List[ICiderLogger]()
        if let e = extra {
            list.Add(e)
        }
        if let g = globalLogger {
            if !ContainsRef(list, g) {
                list.Add(g)
            }
        }
        for reg in scopedRegistrations {
            if let l = reg.Logger && !ContainsRef(list, l) {
                list.Add(l)
            }
        }
        return list.ToArray()
    }

    private func CollectDiagnosticTargetsUnsafe(instanceLogger ICiderLogger?)[]ICiderLogger {
        let list = List[ICiderLogger]()
        if let inst = instanceLogger {
            list.Add(inst)
        }
        if let g = globalLogger && !ContainsRef(list, g) {
            list.Add(g)
        }
        if list.Count == 0 {
            for reg in scopedRegistrations {
                if let l = reg.Logger && !ContainsRef(list, l) {
                    list.Add(l)
                }
            }
        }
        return list.ToArray()
    }

    private func ContainsRef(list List[ICiderLogger], target ICiderLogger) bool {
        for item in list {
            if Object.ReferenceEquals(item, target) {
                return true
            }
        }
        return false
    }
}
