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
internal shared class LlamaLogDispatcher {
    private let stateLock object = Object()
    private var globalLogger ICiderLogger? = nil
    private var globalSuppressStderr bool = false
    private var scopedSuppressStderrCount int32 = 0
    private let scopedRegistrations List[LlamaLogRegistration] = List[LlamaLogRegistration]()
    private let contBuffer StringBuilder = StringBuilder(256)
    private var contLevel CiderLogLevel = CiderLogLevel.Info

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

    public func SetGlobalLogger(logger ICiderLogger?) {
        FlushNativeLogs()
        var needHook = false
        lock stateLock {
            globalLogger = logger
            needHook = ShouldSuppressStderrUnsafe()
        }
        SyncNativeHook(needHook)
    }

    public func SetGlobalSuppressStderr(suppress bool) {
        FlushNativeLogs()
        var needHook = false
        lock stateLock {
            globalSuppressStderr = suppress
            needHook = ShouldSuppressStderrUnsafe()
        }
        SyncNativeHook(needHook)
    }

    public func RegisterScope(logger ICiderLogger?, suppressStderr bool) LlamaLogRegistration {
        let reg = LlamaLogRegistration(logger, suppressStderr)
        var needHook = false
        lock stateLock {
            scopedRegistrations.Add(reg)
            if suppressStderr {
                scopedSuppressStderrCount = scopedSuppressStderrCount + 1
            }
            needHook = ShouldSuppressStderrUnsafe()
        }
        SyncNativeHook(needHook)
        return reg
    }

    internal func UnregisterScope(reg LlamaLogRegistration) {
        FlushNativeLogs()
        var needHook = false
        lock stateLock {
            if scopedRegistrations.Remove(reg) {
                if reg.SuppressStderr && scopedSuppressStderrCount > 0 {
                    scopedSuppressStderrCount = scopedSuppressStderrCount - 1
                }
            }
            needHook = ShouldSuppressStderrUnsafe()
        }
        SyncNativeHook(needHook)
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

    private func SyncNativeHook(needHook bool) {
        if !LlamaCppInterop.IsLoaded {
            return
        }
        if needHook {
            LlamaCppInterop.InstallNativeLogHook()
        } else {
            LlamaCppInterop.UninstallNativeLogHook()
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
    // continuation chunks into complete lines, and forwards outside the lock without throwing.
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
            entry = CiderLogEntry(contLevel, "llama.cpp", flushed)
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
