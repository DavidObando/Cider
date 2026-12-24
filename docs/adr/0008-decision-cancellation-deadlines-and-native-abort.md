# ADR-0008: Decision cancellation, per-request deadlines, and native `llama.cpp` abort lifecycle

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: issue #18; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md); [ADR-0031](0031-native-deadline-polling.md)

## Context

Agent runtimes and latency-bounded hosts invoke Cider at decision points with tight time budgets (for example, overlapping a System One decision with a streaming model response) and fall back to host defaults when no answer arrives in time.

Previously:

- `DecisionClient.Decide` was synchronous and accepted neither a `CancellationToken` nor a deadline/timeout.
- `DecisionClient.TryDecide` collapsed every failure into `nil`, preventing callers from distinguishing cancellation or deadline expiration from a model producing insufficient label mass ("no answer").
- `LlamaCppBackend` held an uninterruptible `lock` for the entire request and never wired `llama.cpp`'s `abort_callback`, so a slow decision could not be interrupted mid-`llama_decode` and stalled every queued caller behind it.

## Decision

1. **Async & cancellable decision APIs with backwards compatibility:**
   - Keep `DecisionClient.Decide(request)` and `DecisionClient.TryDecide(request)` unchanged for source and binary compatibility.
   - Add per-request `DecisionOptions.Timeout` (`TimeSpan?`) and `DecisionOptions.Deadline` (`DateTimeOffset?`); when both or an explicit `timeout` parameter are provided, the earliest budget applies.
   - Add `Decide(request, cancellationToken)`, `Decide(request, timeout, cancellationToken)`, `DecideAsync(request, cancellationToken)`, and `DecideAsync(request, timeout, cancellationToken)`, plus async primitive helpers (`DecideChoiceAsync`, `DecideScoreAsync`, `DecideNoulAsync`).
   - Throwing APIs throw `OperationCanceledException` when the caller cancels and `DecisionDeadlineExceededException` (subclassing `TimeoutException`) when a timeout/deadline expires. Caller cancellation takes precedence if both fire. `DecisionClient` also rechecks cancellation/deadline state after backend scoring and response assembly so legacy non-cooperative backends cannot report `Succeeded` after expiry or cancellation.
   - Store the per-call effective UTC deadline on `PlannedPromptBatch.EffectiveDeadline` so backends see explicit call timeouts without mutating shared `DecisionOptions`.
2. **Structured non-throwing outcome (`DecisionOutcome` / `DecisionStatus`):**
   - Add `TryDecideAsync` and `TryDecideOutcome` returning `DecisionOutcome` (`Status`, `Response`, `Error`, `Elapsed`) with five distinct states: `Succeeded`, `Cancelled`, `DeadlineExceeded`, `NoAnswer` (`LowLabelMassException`), and `Failed` (validation/backend errors).
3. **Non-breaking `ILogitBackend` extension via default interface methods:**
   - Extend `ILogitBackend` with default implementations of `ScoreBatch(batch, request, cancellationToken)` and `ScoreBatchAsync(batch, request, cancellationToken)` so existing custom backends keep compiling without changes while built-in backends (`LlamaCppBackend`, `Qwen3ManagedBackend`, `DeterministicLogitBackend`, `OllamaRawBackend`, `SystemOneHttpBackend`) implement true cooperative cancellation and async execution.
4. **Native `llama.cpp` abort callback and cancellable serialization (`LlamaCppBackend`):**
   - Replace the uninterruptible `lock` with a `SemaphoreSlim(1, 1)` so queued callers cancel or time out immediately via `WaitAsync(ct)` / `Wait(ct)` without touching the in-flight decision.
   - Register one process-lifetime `@UnmanagedFunctionPointer(CallingConvention.Cdecl)` static callback (`LlamaAbortCallback` returning 1-byte `uint8` for C `bool` ABI parity) and one per-instance 4-byte unmanaged flag (`Marshal.AllocHGlobal(4)`) passed through `llama_context_params.abort_callback` / `abort_callback_data`.
   - Scope each active request with a monotonic generation counter (`activeRequestGen`) and a `CancellationTokenRegistration` that writes `1` to the unmanaged abort flag when its generation matches. Immediately recheck `EnsureNotDisposed()` after resetting the abort flag to `0` so a concurrent `Dispose()` racing before the reset cannot have its abort signal erased. On exit (`finally`), increment the generation first, synchronously drain `reg.Dispose()`, call `llama_synchronize` + `llama_memory_clear(memPtr, true)` if aborted or failed so partial KV/SSM state is wiped, and reset the abort flag to `0` before releasing the semaphore.
   - On `Dispose()`, set the abort flag to nudge any in-flight decode to exit, acquire the semaphore, clear the callback via `llama_set_abort_callback(ctxPtr, 0, 0)`, free the native context and model, and only then free the unmanaged abort flag memory.
5. **HTTP & server integration:**
   - `SystemOneHttpBackend` and `OllamaRawBackend` pass `CancellationToken` to `HttpClient.SendAsync` / `Send` and retry backoff waits; `SystemOneHttpBackend` resolves a single absolute call deadline from `PlannedPromptBatch.EffectiveDeadline` and `DecisionOptions`, forwards only the remaining millisecond budget in `X-SystemOne-Timeout-Ms` on each retry attempt, and translates structured upstream `504` (`code: "deadline_exceeded"`) and `499` (`code: "cancelled"`) responses directly into `DecisionDeadlineExceededException` and `OperationCanceledException` without retrying.
   - `SystemOneServer` preserves `Timeout`/`Deadline` from `Client.DefaultOptions` (treating `Timeout.InfiniteTimeSpan` as unbounded), honors server shutdown cancellation, `DefaultRequestTimeout` (`--request-timeout-ms`), and `X-SystemOne-Timeout-Ms`, returning HTTP `504` (`code: "deadline_exceeded"`) on deadline expiration and HTTP `499` (`code: "cancelled"`) on cancellation.

## Consequences

Positive:

- In-flight `llama_decode` calls abort promptly inside native graph evaluation (measured ~11–23 ms after cancellation on CPU) and release the backend semaphore for the next queued caller.
- Post-abort synchronization and full KV/SSM memory clearing ensure subsequent decisions on the same `LlamaCppBackend` reproduce exact pre-abort logits and probabilities.
- Queued callers can cancel or expire without waiting for an in-flight request.
- Callers cleanly separate `Cancelled`, `DeadlineExceeded`, `NoAnswer`, and `Failed` without parsing exception messages.
- Static delegate + unmanaged flag + `Dispose()` ordering eliminates GC-collection and use-after-free risks across native worker threads.

Negative:

- An aborted request discards its partial prefix KV/SSM state (`llama_memory_clear(..., true)`), so the next request starts from a clean context.
- Single-context `seq_id = 0` execution remains serialized via `SemaphoreSlim(1, 1)` until multi-context concurrency is introduced (issue #21).

Neutral:

- Existing `Decide`, `TryDecide`, and two-argument `ILogitBackend` callers continue to work without modification.

## Alternatives considered

- **Wrapping synchronous `Decide` in `Task.Run(...).WaitAsync(ct)` without native abort:** Rejected because abandoning the task leaves `llama_decode` running to completion and holding the backend lock, starving queued decisions.
- **Re-installing `llama_set_abort_callback` per request with a per-request delegate:** Rejected due to per-request backend iteration/logging overhead in `llama_context::set_abort_callback`, delegate allocation/pinning churn, and higher risk of callback lifetime races.
- **Throwing `OperationCanceledException` for both cancellation and deadlines without a structured outcome type:** Rejected because agent hosts must distinguish caller-initiated cancellation, latency-budget expiration, and low-label-mass "no answer" outcomes cleanly.
