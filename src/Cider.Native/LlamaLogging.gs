package Cider.Native

import Cider
import System
import System.Collections.Generic
import System.Text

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

// Thread-safe dispatcher bridging native llama.cpp/ggml log callbacks and Cider.Native diagnostics
// to ICiderLogger sinks while guaranteeing zero stderr output whenever a logger is attached or
// ExplicitConfiguration is active.
//
// Strict lock hierarchy (no cycles): hookReconcileLock -> LlamaCppInterop.syncLock -> stateLock.
// stateLock is ALWAYS a leaf lock: it is never held while invoking user callbacks or LlamaCppInterop.
internal shared class LlamaLogDispatcher {
    private let hookReconcileLock object = Object()
    private let stateLock object = Object()
    private var globalLogger ICiderLogger? = nil
    private var globalSuppressStderr bool = false
    private var scopedSuppressStderrCount int32 = 0
    private let scopedRegistrations List[LlamaLogRegistration] = List[LlamaLogRegistration]()
    private let contBuffer StringBuilder = StringBuilder(256)
    private var contLevel CiderLogLevel = CiderLogLevel.Info
    private var deferDeliveryDepth int32 = 0
    private let deferredQueue List[([]ICiderLogger, CiderLogEntry)] = List[([]ICiderLogger, CiderLogEntry)]()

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

    // Defers user-logger delivery while LlamaCppInterop.syncLock is held so a re-entrant callback
    // calling SetLogger/RegisterScope/Dispose can never deadlock against hookReconcileLock.
    internal func BeginDeferNativeDelivery() {
        lock stateLock {
            deferDeliveryDepth = deferDeliveryDepth + 1
        }
    }

    // Ends a deferred-delivery region (must be called AFTER releasing LlamaCppInterop.syncLock)
    // and delivers any buffered native log entries outside all locks.
    internal func EndDeferNativeDeliveryAndFlush() {
        var toDeliver[]([]ICiderLogger, CiderLogEntry) = []([]ICiderLogger, CiderLogEntry){}
        lock stateLock {
            if deferDeliveryDepth > 0 {
                deferDeliveryDepth = deferDeliveryDepth - 1
            }
            if deferDeliveryDepth == 0 && deferredQueue.Count > 0 {
                toDeliver = deferredQueue.ToArray()
                deferredQueue.Clear()
            }
        }
        for item in toDeliver {
            let (targets, entry) = item
            for sink in targets {
                CiderLogger.SafeLog(sink, entry.Level, entry.Category, entry.Message)
            }
        }
    }

    // Receives raw text chunks from llama_log_set / ggml_log_set, reassembles GGML_LOG_LEVEL_CONT
    // continuation chunks into complete lines, and forwards outside all locks without throwing.
    // When native interop holds syncLock (deferDeliveryDepth > 0), queues completed entries for
    // delivery immediately after syncLock is released.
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

            if deferDeliveryDepth > 0 {
                if let entries = pending {
                    for entry in entries {
                        deferredQueue.Add((targets, entry))
                    }
                }
                return
            }
        }

        if let entries = pending {
            DispatchEntries(targets, entries)
        }
    }

    // Flushes any buffered partial line (e.g. a log message emitted without a trailing newline).
    public func FlushNativeLogs() {
        var entry CiderLogEntry? = nil
        var targets[]ICiderLogger = []ICiderLogger{}

        lock stateLock {
            if contBuffer.Length == 0 {
                return
            }
            let flushed = contBuffer.ToString().TrimEnd('\r', '\n')
            contBuffer.Clear()
            if flushed.Length == 0 {
                return
            }
            targets = CollectActiveLoggersUnsafe(nil)
            if targets.Length == 0 {
                return
            }
            let built = CiderLogEntry(contLevel, "llama.cpp", flushed)
            if deferDeliveryDepth > 0 {
                deferredQueue.Add((targets, built))
                return
            }
            entry = built
        }

        if let e = entry {
            for sink in targets {
                CiderLogger.SafeLog(sink, e.Level, e.Category, e.Message)
            }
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

    private func DispatchEntries(targets[]ICiderLogger, entries List[CiderLogEntry]) {
        for entry in entries {
            for sink in targets {
                CiderLogger.SafeLog(sink, entry.Level, entry.Category, entry.Message)
            }
        }
    }
}
