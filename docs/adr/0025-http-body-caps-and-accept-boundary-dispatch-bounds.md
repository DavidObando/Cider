# ADR-0025: Accept-boundary dispatch bounds and 64 MiB HTTP request/response streaming caps

- **Status**: Accepted
- **Date**: 2026-12-04
- **Phase**: Server / HTTP / Security
- **Related**: issues #57, #58, #60; PRs #66, #67, #69, #72, #77; [ADR-0012](0012-cider-server-local-ipc-and-wire-hardening.md)

## Context

`SystemOneServer` and the HTTP logit backends (`OllamaRawBackend`, `SystemOneHttpBackend`) enforce `MaxInflight` admission control and request size limits ([ADR-0012](0012-cider-server-local-ipc-and-wire-hardening.md)), but three resource-exhaustion edges remained:

1. **Unbounded accept-loop task dispatch:** Accept loops for Unix sockets, Windows named pipes, and TCP `HttpListener` handed every accepted connection directly to `Task.Run(...)`. Under a connection flood, thousands of pending tasks could queue before reaching the `MaxInflight` check.
2. **Inconsistent and overflow-prone request body limits:** `LocalSocketHttpTransport` allowed `maxBodyBytes` values above `Int32.MaxValue`, risking an `int32` overflow when allocating a request body buffer, while TCP `HttpListener` silently reverted values above 64 MiB back to 1 MiB instead of clamping.
3. **Unbounded upstream HTTP response buffering:** Both `OllamaRawBackend` and `SystemOneHttpBackend` buffered entire upstream responses via default `HttpCompletionOption.ResponseContentRead` / `ReadToEnd()` / `ReadAsStringAsync()`, allowing a malformed or hostile upstream to trigger unbounded memory allocation.

## Decision

1. **Accept-boundary dispatch gate in `SystemOneServer`:**
   - Track accepted-but-unfinished worker tasks with an atomic `currentDispatched` counter bounded at `effectiveMaxInflight + DispatchBacklog` (`DispatchBacklog = 16`, where `effectiveMaxInflight = Max(0, MaxInflight)`).
   - Enforce the gate uniformly at the accept boundary across Unix domain sockets, Windows named pipes, and TCP `HttpListener`. When saturated, immediately dispose excess stream sockets/pipes or return HTTP `503` and close the TCP response without queuing a `Task.Run` work item. Release the dispatch slot in a `finally` block (and if `Task.Run` itself throws).
2. **Unified 64 MiB (`67,108,864` byte) request body ceiling:**
   - Cap effective request body limits to `Math.Min(maxBytes, 67108864L)` (defaulting to `1 MiB` when `maxBytes <= 0`) in both `LocalSocketHttpTransport` (`MaxSupportedBodyBytes`) and TCP `SystemOneServer`. Oversized `Content-Length` values are rejected with bounded HTTP `413` before `int32` buffer allocation.
3. **Bounded streaming upstream HTTP response reads (`HttpResponseBody`):**
   - Add configurable `MaxResponseBytes` (default `67,108,864` bytes / 64 MiB) on both `OllamaRawBackend` and `SystemOneHttpBackend`.
   - Issue sync and async HTTP requests with `HttpCompletionOption.ResponseHeadersRead`.
   - Check declared `Content-Length` up front and stream response bodies in 8 KiB chunks reading at most `limit + 1` bytes so oversized responses fail immediately with `HttpRequestException` without buffering the full payload.
   - Strip a leading UTF-8 BOM (`0xEF 0xBB 0xBF`) during decoding to preserve compatibility with `StreamReader` / `ReadAsStringAsync`.

## Consequences

Positive:

- Connection floods cannot exhaust thread-pool queues or memory ahead of `MaxInflight` admission control.
- Local-socket and TCP transports enforce identical, overflow-safe request body caps.
- Hostile or broken upstream HTTP servers cannot cause unbounded allocation in `OllamaRawBackend` or `SystemOneHttpBackend`.

Negative:

- Callers expecting HTTP `529` under extreme burst saturation may observe connection resets (on local sockets/pipes) or HTTP `503` (on TCP) once concurrent accepted connections exceed `MaxInflight + 16`.
- Upstream responses larger than 64 MiB require explicitly raising `MaxResponseBytes` (legitimate decision responses are kilobytes).

Neutral:

- Existing `MaxInflight`, `MaxRequestBodyBytes`, and wire schemas remain compatible for workloads within the 64 MiB ceiling.

## Alternatives considered

- **Enforcing only `MaxInflight` inside worker tasks:** Rejected because `Task.Run` still queues unbounded work items and retains open sockets/contexts before workers execute.
- **Using `HttpClient.MaxResponseContentBufferSize` alone:** Rejected because `HttpClient` instances can be caller-supplied and `ResponseHeadersRead` streaming gives deterministic per-backend byte caps without mutating shared `HttpClient` settings.
