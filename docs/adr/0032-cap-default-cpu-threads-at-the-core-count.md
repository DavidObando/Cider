# ADR-0032: Cap default CPU threads at the core count

- **Status**: Accepted
- **Date**: 2026-12-26
- **Phase**: Native / Server
- **Related**: issue #102, issue #100, PR #101; narrows [ADR-0011](0011-concurrent-context-pool-on-shared-model.md) §4

## Context

llama.cpp's default is 4 CPU threads on every machine. [ADR-0011](0011-concurrent-context-pool-on-shared-model.md) kept that default for a single context and divided the cores only between the contexts of a pool.

ggml's threads busy-wait for each other between graph nodes. With more threads than cores, a running thread waits for one that is not scheduled. Machines with fewer than 4 cores hit this without any configuration.

Generation speed of Cider 0.1.63 on GitHub-hosted runners, CPU only, Qwen3 0.6B `Q8_0`, in tokens per second (median of 3 rounds):

| Runner | 1 thread | 2 threads | 3 threads | 4 threads | 5 threads |
| --- | --- | --- | --- | --- | --- |
| macOS, 3 cores | 34.9 | 43.6 | 44.2 | 0.7 | not run |
| Linux, pinned to 2 cores | 26.0 | 49.0 | 31.0 | 39.0 | not run |
| Linux, 4 cores | 25.1 | 47.5 | 38.3 | 47.8 | 30.9 |
| Windows, 4 cores | 14.9 | 25.6 | 30.5 | 33.7 | 27.9 |

## Decision

When the caller sets no thread count, each context uses `min(llama.cpp default, max(1, cores / contexts))` threads, including when there is one context. This applies to `n_threads` and `n_threads_batch`, in `LlamaCppBackend`, `LlamaSession`, `LlamaEmbedder` and `cider-server`.

`cores` is `Environment.ProcessorCount`, which respects CPU affinity and container CPU limits.

A thread count set by the caller is used as given, even above the core count.

## Consequences

Positive:

- The default no longer oversubscribes a machine or container with fewer than 4 cores.

Negative:

- The reported default (`Threads`, `ThreadsBatch`, the startup banner) now depends on the machine below 4 cores.

Neutral:

- Nothing changes for one context on 4 or more cores, or for pools, which already used this formula.
- Other busy processes can still take cores away from ggml's threads. Hosts that share the CPU should set a lower count.

## Alternatives considered

- **Leave one core free:** rejected. It nearly halves generation speed on 2 cores (26.0 instead of 49.0 tokens per second) and was not faster on 3 or 4 cores with the real model.
- **Raise the default to the core count on larger machines:** rejected. It is a separate trade-off; on hybrid CPUs extra threads can land on slower cores (see `docs/BENCHMARKS.md`).
- **Cap explicit counts too:** rejected. It would silently override the caller.
