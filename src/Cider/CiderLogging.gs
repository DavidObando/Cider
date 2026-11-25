package Cider

import System

// Severity level for diagnostics emitted by Cider components and native llama.cpp callbacks.
public enum CiderLogLevel {
    Trace,
    Debug,
    Info,
    Warning,
    Error
}

// Structured log entry delivered to an ICiderLogger.
public data class CiderLogEntry(Level CiderLogLevel, Category string, Message string)

// Zero-dependency logging sink for Cider diagnostics (including native llama.cpp logs).
// Hosts can implement this directly or use DelegateCiderLogger to bridge Microsoft.Extensions.Logging.ILogger.
public interface ICiderLogger {
    func Log(level CiderLogLevel, category string, message string);
}

public func (self ICiderLogger) Log(entry CiderLogEntry) {
    self.Log(entry.Level, entry.Category, entry.Message)
}

public func (self ICiderLogger) Trace(category string, message string) {
    self.Log(CiderLogLevel.Trace, category, message)
}

public func (self ICiderLogger) Debug(category string, message string) {
    self.Log(CiderLogLevel.Debug, category, message)
}

public func (self ICiderLogger) Info(category string, message string) {
    self.Log(CiderLogLevel.Info, category, message)
}

public func (self ICiderLogger) Warning(category string, message string) {
    self.Log(CiderLogLevel.Warning, category, message)
}

public func (self ICiderLogger) Error(category string, message string) {
    self.Log(CiderLogLevel.Error, category, message)
}

// Callback-backed ICiderLogger adapter so hosts can pass a lambda or bridge any logging framework.
public class DelegateCiderLogger : ICiderLogger {
    private let callback(CiderLogLevel, string, string) -> void

    public init(callback(CiderLogLevel, string, string) -> void) {
        this.callback = callback
    }

    public func Log(level CiderLogLevel, category string, message string) {
        callback(level, category, message)
    }

    shared {
        public func FromEntryCallback(callback(CiderLogEntry) -> void) DelegateCiderLogger {
            return DelegateCiderLogger((level, category, message) -> callback(CiderLogEntry(level, category, message)))
        }
    }
}

// No-op ICiderLogger that discards all messages without touching stdout or stderr.
public class NullCiderLogger : ICiderLogger {
    shared {
        public let Instance ICiderLogger = NullCiderLogger()
    }

    public func Log(level CiderLogLevel, category string, message string) { }
}

// Convenience factory and safe-dispatch helpers for ICiderLogger.
public shared class CiderLogger {
    public prop Null ICiderLogger -> NullCiderLogger.Instance

    public func Create(callback(CiderLogLevel, string, string) -> void) ICiderLogger -> DelegateCiderLogger(callback)

    public func FromEntryCallback(callback(CiderLogEntry) -> void) ICiderLogger ->
    DelegateCiderLogger.FromEntryCallback(callback)

    // Invokes a logger without allowing user-callback exceptions to escape across native/runtime boundaries.
    public func SafeLog(logger ICiderLogger?, level CiderLogLevel, category string, message string) {
        guard let sink = logger else {
            return
        }
        try {
            sink.Log(level, category, message)
        } catch (Exception) {
            // Never let a misbehaving log sink destabilize inference or cross a native ABI boundary.

        }
    }
}
