# ADR-0012: `cider-server` local-socket IPC, out-of-band API keys, default fencing, and wire option/answer parity

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Server / Wire / Security
- **Related**: issue #23; [ADR-0001](0001-single-pass-logit-readout-and-primitives.md); [ADR-0008](0008-decision-cancellation-deadlines-and-native-abort.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md); [ADR-0010](0010-state-token-budgeting-and-truncation.md)

## Context

Hosts that run `cider-server` as a supervised local helper process (such as agent runtimes calling Cider at decision points) need stronger local isolation and closer parity with the in-process `DecisionClient` API than loopback TCP with CLI-flag secrets provides:

- `HttpListener` previously bound only to `127.0.0.1:<port>`, leaving the endpoint reachable by any local user on a multi-user machine without OS-enforced peer ownership.
- The optional Bearer key could only be supplied via `--api-key`, exposing the secret in process listings (`argv`).
- `cider-server` did not enable cryptographic state fencing by default and did not accept a per-request `fence_nonce`.
- Wire `noul` answers returned only `noul` (omitting `confidence`, `entropy_confidence`, `top_probability`, and `label_mass`), and `choice` / `score` answers omitted `entropy_confidence`, `top_probability`, and `label_mass`.
- Only `permutations` and `min_label_mass` could be configured per request over HTTP, forcing callers to restart the server to vary policies, temperatures, biases, truncation rules, or body deadlines.

## Decision

1. **User-only local-socket transport (`--socket <path>` / `SystemOneServer.StartSocket`):**
   - Keep `127.0.0.1:<port>` loopback HTTP unchanged when `--socket` is omitted.
   - On **Linux and macOS**, bind a Unix domain stream socket (`AddressFamily.Unix`, `UnixDomainSocketEndPoint`) exclusively under a distinct pathname inside a private `0700` staging directory on the same filesystem, set exact `0600` (`UserRead | UserWrite`) permissions, call `Listen`, and atomically move it into place—eliminating any TOCTOU window where the socket is world-accessible and preventing `.NET`'s `Socket.Dispose()` from unlinking the published path without identity verification. Paths whose parent directory is too long for safe staged binding are rejected with `ArgumentOutOfRangeException`.
   - Before binding or cleaning up on shutdown, acquire an exclusive per-path interprocess lock (`FileStream` with `FileShare.None` / POSIX `flock`, `0600`) in a user-private `0700` lock directory and inspect the path without following symlinks or opening FIFOs (`FileInfo.LinkTarget` plus Linux `statx` / macOS `lstat` returning kind + `(dev, ino)`). Probe existing sockets with a **nonblocking datagram** `Connect` (see the 2026-12-26 refinement; anything except `ConnectionRefused` counts as occupied, so startup never hangs or unlinks a live socket), never delete or overwrite a regular file, directory, FIFO, symlink, or actively listening socket, remove only a verified stale socket after confirming its `(dev, ino)` identity under the lock, and record the published `(dev, ino)` on `BoundUnixSocket` so shutdown cleanup (`Stop()`, `Dispose()`, `SIGINT`, `SIGTERM`) only unlinks the exact inode this server published while still holding the ownership lock.
   - On **Windows**, serve the same HTTP/1.1 protocol over `NamedPipeServerStream` with `PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly`, accepting either a bare pipe name or `\\.\pipe\<name>`.
   - Enforce bounded, strict HTTP/1.1-over-stream parsing in `LocalSocketHttpTransport`: finite header/body read deadlines (`RequestReadTimeout`, default `10s`, clamped to `DefaultRequestTimeout` when shorter) returning `408 Request Timeout` and releasing admission slots on stalled peers, max header size (`431`), max body size (`413`), malformed request line/headers/conflicting `Content-Length` (`400`), missing `Content-Length` on `POST`/`PUT`/`PATCH` (`411`), unsupported `Transfer-Encoding` (`501`), `Expect: 100-continue` support, `MaxInflight` admission control (`529` + `Retry-After: 1`), and clean half-close drain on early rejections.
   - Add `SystemOneHttpBackend.CreateUnixSocketHttpClient`, `CreateNamedPipeHttpClient`, and `ForLocalSocket` helpers for .NET clients.
2. **Out-of-band API key loading and constant-time Bearer validation:**
   - Support `--api-key-file <path>` (trims trailing `\r`/`\n`, rejects empty or multi-line secrets), `--api-key-stdin` (reads one line from stdin, rejects empty secrets), and `CIDER_API_KEY` environment variable fallback.
   - Reject conflicting CLI API key sources simultaneously (`ArgumentException`).
   - Keep `--api-key` for backwards compatibility with a deprecation warning on `stderr` noting `argv` exposure.
   - Validate Bearer tokens in `SystemOneServer.IsAuthorizedBearerHeader` using fixed-length SHA-256 digests compared via `CryptographicOperations.FixedTimeEquals` to avoid byte-position and length timing leaks.
3. **Default cryptographic state fencing and per-request `fence_nonce`:**
   - Enable cryptographic state fencing by default in both `cider-server` (`ServerCliOptions.ApplyToDecisionOptions`) and `SystemOneServer` (`DefaultFenceNonce`), generating a per-process/per-server random 64-bit hex nonce when `--fence-nonce` / `Client.DefaultOptions.FenceNonce` is not explicitly configured. This protects untrusted state by default while preserving [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md) cross-request KV prefix reuse within the server process.
   - Support `--fence-nonce process|auto|none|<token>` on CLI and per-request `"fence_nonce": "auto" | "none" | "<token>"` in JSON payloads, validating explicit tokens against ASCII `[A-Za-z0-9_-]{1,64}` (`422` on non-string/invalid values).
4. **Wire answer parity and full per-request `DecisionOptions` support:**
   - Add additive `confidence`, `entropy_confidence`, `top_probability`, and `label_mass` fields (plus `raw_logits` when `include_raw_logits: true`) to `choice`, `score`, and `noul` wire answers while preserving all Jev 1.13 fields and semantics.
   - Update `SystemOneHttpBackend.ParseSingleAnswer` to read these fields verbatim when present and fall back to computing them when omitted by Jev upstreams.
   - Accept and strictly validate (`422` on invalid, non-finite, or out-of-range values) the library's per-request options in `/v1/systemone` and `/v1/classifier`: `permutations`, `min_label_mass`, `policy`, `fence_nonce`, `noul_strategy`, `choice_temperature`, `score_temperature`, `noul_temperature`, `noul_logit_bias`, `choice_label_biases`, `score_label_biases`, `state_truncation`, `state_truncation_head_ratio`, `state_truncation_marker`, `max_context_tokens`, `include_raw_logits`, and `timeout_ms` (combining with `Client.DefaultOptions.Timeout`, `DefaultRequestTimeout`, and `X-SystemOne-Timeout-Ms` by selecting the shortest budget).
   - Forward non-default `DecisionOptions` in `SystemOneHttpBackend.SerializeSystemOneRequest` (omitting defaults to keep Jev wire payloads minimal), serialize response numbers with full `G15` precision, propagate `x-systemone-branches` into `DecisionResponse.Usage.Branches`, translate structured HTTP `502` (`code: "low_label_mass"`) directly into `LowLabelMassException` without retrying (while still retrying plain proxy `502`s), and delegate `DecisionClient` requests directly to `SystemOneHttpBackend`'s passthrough execution so server-calibrated multi-permutation answers are returned verbatim without lossy client-side reconstruction.

### 2026-12-26 refinement: probe with a datagram socket

The first version probed with a stream `Connect` and treated `ConnectionRefused` as a stale socket. macOS also
refuses a stream connection when a live listener's backlog is full, so `cider-server` could unlink a socket that
another program was using (issue #100). For a datagram `Connect` to a stream socket, Linux and macOS compare
socket types before looking at the backlog:

| Socket file | Stream probe on macOS | Datagram probe |
| --- | --- | --- |
| Live listener, free backlog | Connects, and queues a connection on the owner | `EPROTOTYPE` |
| Live listener, full backlog | `ECONNREFUSED` | `EPROTOTYPE` |
| Bound, not listening yet | `ECONNREFUSED` | `EPROTOTYPE` |
| Owner exited or crashed | `ECONNREFUSED` | `ECONNREFUSED` |

Only the last row is reclaimed.

## Consequences

Positive:

- Parent runtimes can supervise `cider-server` over a user-only Unix socket or Windows named pipe with secrets never exposed in `argv` and untrusted state cryptographically fenced out of the box.
- HTTP clients (`SystemOneHttpBackend` and direct callers) receive the exact same `Answer` fields (`Confidence`, `EntropyConfidence`, `TopProbability`, `LabelMass`, `Probabilities`, optional `RawLogits`) as in-process `DecisionClient` callers, including confidence on `noul` decisions.
- Callers can tune calibration, prompt policy, fencing, state truncation, and deadlines per request without restarting the server.
- Existing loopback TCP deployments and Jev 1.13 wire clients remain compatible.

Negative:

- Adding `confidence`, `entropy_confidence`, `top_probability`, and `label_mass` slightly increases JSON response payload size (~80–100 bytes per answer).
- Enabling a default per-process fence nonce adds `<state-{16hex}>\n...\n</state-{16hex}>` (~16–20 tokens) to default server prompts unless `--fence-nonce none` or `"fence_nonce": "none"` is explicitly chosen.

Neutral:

- Local-socket HTTP uses `Connection: close` per request to keep stream framing simple and bounded; reconnect latency over local Unix sockets / named pipes is negligible compared to model prefill.

## Alternatives considered

- **Binding the Unix socket directly at the target path and calling `chmod 0600` afterward:** Rejected because a brief TOCTOU window exists between `bind(2)` and `chmod(2)` where another local user could connect under a permissive `umask`.
- **Unlinking any existing file at `--socket` unconditionally before binding:** Rejected because a misconfigured path or symlink attack could cause `cider-server` to delete an arbitrary user file.
- **Retrying a refused stream probe for a short time:** Rejected because a backlog can stay full for longer than any reasonable startup delay.
- **Recording the `(dev, ino)` of sockets Cider creates and reclaiming only those:** Rejected because the datagram probe gives a definite answer without extra state on disk, and stale sockets left by other programs can still be replaced.
- **Passing secrets only via environment variables:** Rejected because some supervisors inspect child environments or prefer ephemeral secret files/pipes (`--api-key-file` / `--api-key-stdin`); `CIDER_API_KEY` is provided as a fallback alongside both.
- **Removing `--api-key` immediately:** Rejected to avoid breaking existing scripts; it now emits a clear deprecation warning to `stderr` steering callers to out-of-band key sources.
