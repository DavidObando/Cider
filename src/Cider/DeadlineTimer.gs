package Cider

import System
import System.Threading

// Rearming deadline timer that safely supports arbitrary future deadlines beyond .NET's
// 49.7-day (uint.MaxValue - 1 ms) CancellationTokenSource / Timer single-interval ceiling.
internal class DeadlineTimer : IDisposable {
    // 24.85 days in milliseconds (Int32.MaxValue), safely within every platform's Timer/CTS limit.
    private const MaxIntervalMs int64 = 2147483647L

    private let targetDeadline DateTimeOffset
    private let cts CancellationTokenSource = CancellationTokenSource()
    private var timer Timer? = nil
    private var disposed int32 = 0

    public init(deadline DateTimeOffset) {
        targetDeadline = deadline
        let remaining = targetDeadline - DateTimeOffset.UtcNow
        if remaining <= TimeSpan.Zero {
            cts.Cancel()
        } else {
            let nextMs = DeadlineTimer.ComputeNextDelayMs(remaining)
            timer = Timer((_) -> OnTick(), nil, nextMs, Timeout.Infinite)
        }
    }

    public prop TargetDeadline DateTimeOffset -> targetDeadline
    public prop Token CancellationToken -> cts.Token
    public prop IsExpired bool -> cts.IsCancellationRequested || DateTimeOffset.UtcNow >= targetDeadline

    private func OnTick() {
        if Volatile.Read(in disposed) != 0 {
            return
        }
        let remaining = targetDeadline - DateTimeOffset.UtcNow
        if remaining <= TimeSpan.Zero {
            try {
                cts.Cancel()
            } catch (ObjectDisposedException) { }
            return
        }
        let nextMs = DeadlineTimer.ComputeNextDelayMs(remaining)
        try {
            timer?.Change(nextMs, Timeout.Infinite)
        } catch (ObjectDisposedException) { }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if Interlocked.Exchange(ref disposed, 1) != 0 {
            return
        }
        try {
            timer?.Dispose()
        } catch (Exception) { }
        try {
            cts.Dispose()
        } catch (Exception) { }
    }

    shared {
        public func ComputeNextDelayMs(remaining TimeSpan) int64 {
            let ms = remaining.TotalMilliseconds
            if ms <= 0.0 {
                return 0L
            }
            if ms >= float64(MaxIntervalMs) {
                return MaxIntervalMs
            }
            return Math.Max(1L, int64(Math.Ceiling(ms)))
        }

        // Adds a relative timeout to now without overflowing DateTimeOffset.MaxValue.
        public func SafeAdd(now DateTimeOffset, offset TimeSpan) DateTimeOffset {
            if offset <= TimeSpan.Zero {
                let minDelta = DateTimeOffset.MinValue - now
                if offset <= minDelta {
                    return DateTimeOffset.MinValue
                }
                return now + offset
            }
            let maxDelta = DateTimeOffset.MaxValue - now
            if offset >= maxDelta {
                return DateTimeOffset.MaxValue
            }
            return now + offset
        }
    }
}
