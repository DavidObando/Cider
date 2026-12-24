# ADR-0031: Check decision deadlines at native abort polls

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Native decisions
- **Related**: [#95](https://github.com/DavidObando/Cider/issues/95), [Design section 4](../DESIGN.md#4-low-level-architecture--execution-backends), [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md), [ADR-0011](0011-concurrent-context-pool-on-shared-model.md)

## Context

`DecisionClient` schedules a timer to cancel the effective token and also puts the absolute UTC
deadline on `PlannedPromptBatch`. When the thread pool is busy, the timer callback can run late.
Previously a native worker polling the abort flag could not see an expired deadline until a pool
thread ran the cancellation callback. A CI timing failure highlighted this dependency; starvation
was not confirmed as its cause.

## Decision

Keep the existing timer and cancellation registration. Extend the unmanaged control owned by each
context slot to 16 bytes. Offset 0 remains the 32-bit cancellation/disposal flag. Offset 8 holds
the aligned 64-bit UTC deadline in ticks, or -1 for no deadline. The slot owner sets the deadline
before calling native code and clears it at request completion before returning the slot.
Embeddings share the callback but do not set a decision deadline.

The native abort callback checks the flag and, only for timed requests, the UTC clock. Check
expiry before and after each decode chunk as well, since not all execution backends poll.
Route expiry through the existing cancellation cleanup and `DecisionClient` classification so
caller cancellation still takes precedence and failed requests cannot publish partial KV state.

## Consequences

- An active CPU decode can stop on its next poll without a timer callback. Timed calls pay for a
  clock read; untimed calls only check the sentinel.
- This is cooperative cancellation, not a hard latency guarantee. Queue waits, HTTP backends,
  non-polling kernels and scheduling the caller's continuation can still delay completion.
- There is no new public option, per-call native callback or managed reference in native memory.

## Alternatives considered

- Isolating the test alone reduces CI contention but leaves native workers dependent on the timer.
- A dedicated timer thread per decision adds a thread and teardown cost to every timed call.
- Returning before native completion would release a context that could still be in use.
