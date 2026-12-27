# ADR-0011: Concurrent single-sequence `llama_context` pool on one shared loaded model

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Native / Server
- **Related**: `docs/DESIGN.md` §3.2; issue #21; [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md); [ADR-0031](0031-native-deadline-polling.md); [ADR-0010](0010-state-token-budgeting-and-truncation.md); narrowed by [ADR-0032](0032-cap-default-cpu-threads-at-the-core-count.md)

## Context

Agent runtimes frequently need several independent System One decisions in flight at the same time—for example, scoring candidate tool calls or evaluating multiple guards concurrently while another decision runs.

Previously:

- `LlamaCppBackend` created one `llama_context` (`n_seq_max = 1`) and serialized every `ScoreBatch` / `ScoreBatchAsync` call behind a `SemaphoreSlim(1, 1)`.
- Achieving concurrency required instantiating multiple `LlamaCppBackend` objects, which loaded duplicate copies of the GGUF model weights into RAM/VRAM.
- Packing multiple concurrent requests as separate `seq_id` branches in a single multi-sequence `llama_decode` batch is intentionally forbidden by [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md) because quantized `llama.cpp` batched decodes shift readout probabilities depending on sibling sequences.

## Decision

1. **One shared `llama_model`, configurable pool of `N` independent `llama_context` slots (`maxConcurrency`):**
   - Extend `LlamaCppBackend` (and `LlamaCppBackend.TryCreate`) with `maxConcurrency int32 = 1` (rejecting `< 1` with `ArgumentOutOfRangeException`). Default `1` preserves full backwards compatibility.
   - Extend `LlamaLoadedModel` with `LoadPool(path, options, contextParamsPerSlot)` (keeping `Load` unchanged for `LlamaSession`). `LoadPool` loads `llama_model` **once** and calls `llama_init_from_model` `N` times against the shared model weights.
   - If allocating any slot `k` fails on GPU (for example, VRAM exhaustion from `N` KV caches), `TryLoadPool` detaches abort callbacks and calls `llama_free` on all previously allocated slots `0 .. k-1` plus `llama_model_free(model)` before either retrying on CPU or throwing (`RequireGpu == true`), preventing native leaks.
2. **Per-slot isolation preserving single-sequence invariants (`ADR-0002`, `ADR-0008`, `ADR-0009`):**
   - Each `LlamaContextSlot` owns:
     - Its own `llama_context*` (`n_seq_max = 1`, `swa_full = 1`) and `llama_memory*`, evaluating branches sequentially on `seq_id = 0` so concurrent decisions produce answers identical to serial execution.
     - Its own `SlotAbortControl` (a dedicated 4-byte unmanaged abort flag + monotonic request generation counter) passed via `abort_callback_data`. Cancelling or timing out a decision on slot `A` sets only slot `A`'s flag and never disturbs sibling decisions running on slot `B`.
     - Its own `PrefixTokenTracker` and scratch `VocabLogits` buffer.
   - Shared state across slots is strictly thread-safe:
     - Immutable `llama_model*` and `llama_vocab*` (`Tokenize` / `CountTokens` protected by `ReaderWriterLockSlim` against `Dispose()`).
     - `labelTokenCache` uses `ConcurrentDictionary[string, int32]`.
     - Shared hybrid/recurrent `PrefixStateCache` (bounded LRU of immutable `[]uint8` sequence snapshots) is guarded by a dedicated `prefixStateCacheLock` so snapshots captured on one slot can be restored concurrently on any sibling slot.
3. **Cancellable, prefix-affinity checkout (`ContextSlotPool`) and deadlock-free barrier lifecycle:**
   - `LlamaCppBackend` tokenizes `SharedPrefix` and `QuestionSuffix` and validates the context-window budget (`StateTooLargeException`, [ADR-0010](0010-state-token-budgeting-and-truncation.md)) **before** checking out a slot, keeping tokenization parallel and immediately supplying `prefixTokens` for slot affinity.
   - `ContextSlotPool` uses a `SemaphoreSlim(N, N)` so queued callers cancel or time out promptly via `Wait(ct)` / `WaitAsync(ct)`.
   - On checkout, when cross-request prefix reuse is enabled for pure-attention models, `ContextSlotPool` selects the idle slot maximizing `LongestCommonPrefixWith(prefixTokens)` (breaking positive-LCP ties by minimal truncation overshoot, and zero-LCP ties by preferring empty slots first, then least-recently-used warm slots).
   - Lock ordering is a strict DAG (`barrierLock` → `permits` → leaf locks `poolLock` / `vocabLock` / `prefixStateCacheLock`), eliminating deadlocks between concurrent `ClearPrefixCache()`, `Dispose()`, and workers:
     - `ClearPrefixCache()` runs under `ExecuteExclusive`, draining all `N` permits before clearing every slot's tracker/KV memory and the shared hybrid snapshot cache.
     - `Dispose()` atomically sets `disposeStarted = 1`, immediately writes `1` to **every** slot's unmanaged abort flag so all in-flight native decodes abort promptly, acquires `barrierLock` + all `N` permits + `vocabLock.EnterWriteLock()`, detaches abort callbacks, frees every `llama_context`, frees the shared `llama_model`, removes poll observers, and only then frees every slot's unmanaged abort flag.
4. **CPU thread budgeting across pool slots:**
   - When `maxConcurrency == 1`, `BuildContextParams` leaves `n_threads` and `n_threads_batch` unchanged from `llama_context_default_params()`. [ADR-0032](0032-cap-default-cpu-threads-at-the-core-count.md) now caps them at the core count.
   - When `maxConcurrency > 1`, `ComputeDefaultSlotThreads` caps each slot's `n_threads` and `n_threads_batch` to `min(baseThreads, max(1, processorCount / maxConcurrency))`, avoiding thread oversubscription on multi-core hosts while leaving room for explicit thread configuration in a future issue (#22).
5. **Server CLI integration (`cider-server`):**
   - Add `--context-pool-size N` (alias `--concurrency N`, default `1`, validated `>= 1`) to `ServerCliOptions` and wire it into `LlamaCppBackend` and the startup placement banner (`context pool: N, threads/context: T`).
   - `SystemOneServer` already dispatches admitted requests asynchronously via `Task.Run` and `Interlocked` inflight counting (`--max-inflight`), so concurrent HTTP requests flow directly into the backend pool without server-side serialization.

## Consequences

Positive:

- Multiple independent decisions execute concurrently against a single copy of the GGUF model weights in RAM/VRAM.
- Measured on a 14-core / 20-thread Intel i7-13800H with `Qwen3-0.6B` (`Q4_K_M`), 4 independent decisions ran in `13.0 s` (`maxConcurrency = 4`) vs `25.9 s` serially (`maxConcurrency = 1`) — **`1.99×` speedup** on CPU with identical answers, probabilities, label mass, and raw logits; on an RTX 4060 Laptop GPU (Vulkan, all layers offloaded), `maxConcurrency = 2` ran in `342 ms` vs `428 ms` serially (**`1.25×` speedup**).
- Per-slot native abort callbacks isolate cancellations and timeouts strictly to the target slot; sibling slots finish with exact baseline answers.
- Prefix-affinity slot checkout preserves cross-request prefix reuse (`0` prefix tokens evaluated on warm hits) across multiple concurrently active conversation states.

Negative:

- Each additional context slot allocates its own KV/recurrent state cache proportional to `n_ctx`, so memory grows by `(N - 1) × KV_size` (still far smaller than loading `N` full copies of model weights).
- On saturated GPUs where a single context already fills compute bandwidth, speedup is bounded by host/command-submission overlap rather than linear in `N`.

Neutral:

- Existing `LlamaCppBackend` callers and `cider-server` invocations default to `maxConcurrency = 1` with unchanged behavior and memory footprint.

## Alternatives considered

- **Multi-sequence batching inside one `llama_context` (`n_seq_max = N`):** Rejected per [ADR-0002](0002-single-sequence-prefix-reuse-over-batched-decode.md) because sibling sequences in a shared quantized batch perturb readout probabilities, violating equivalence with serial execution.
- **Instantiating `N` separate `LlamaCppBackend` instances:** Rejected because each instance loads an independent copy of the model weights, multiplying RAM/VRAM usage by `N`.
- **Sharing one abort flag across all slots:** Rejected because cancelling or timing out one decision would spuriously abort unrelated sibling decisions running on other slots.
