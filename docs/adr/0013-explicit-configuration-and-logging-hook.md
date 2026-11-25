# ADR-0013: Explicit-configuration mode and zero-dependency logging hook

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / Server
- **Related**: issue #24; [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md); [ADR-0011](0011-concurrent-context-pool-on-shared-model.md); [ADR-0012](0012-cider-server-local-ipc-and-wire-hardening.md)

## Context

Embedding hosts such as .NET agent runtimes that guarantee **no ambient configuration** (no hidden environment variables, no implicit user-home filesystem discovery, no default external network endpoints, and no unsolicited writes to `stderr`) could not safely embed Cider as-is:

- `LlamaRuntime.Select` read `CIDER_LLAMA_BACKEND` and `CIDER_LLAMA_DEVICE` when options were left at defaults, and `LlamaCppInterop` read `CIDER_LLAMA_LIB`, `NUGET_PACKAGES`, and called `ggml_backend_load_all_from_path` (which internally calls `getenv("GGML_BACKEND_PATH")` inside `libggml`).
- `OllamaBlobResolver` resolved tags such as `qwen3:0.6b` by reading `OLLAMA_MODELS` and inspecting `~/.ollama/models`.
- GPU requests fell back silently to the CPU unless `RequireGpu = true`, writing warnings to `Console.Error` (`CIDER_LLAMA_QUIET=1` to silence).
- Native `llama.cpp` / `ggml` diagnostics wrote directly to C `stderr` via `llama_log_callback_default` / `ggml_log_callback_default`.
- `SystemOneHttpBackend` defaulted to `https://api.typesafe.ai/v1/systemone`, `OllamaRawBackend` defaulted to `http://127.0.0.1:11434`, and `DecisionClient` / `DecisionRequest` defaulted to model `jev-latest`.
- `cider-server` read `CIDER_API_KEY` and allowed ambient defaults unless overridden.

## Decision

1. **Zero-dependency logging abstraction in `Cider` (`CiderLogging.gs`):**
   - Introduce `CiderLogLevel` (`Trace`, `Debug`, `Info`, `Warning`, `Error`), `CiderLogEntry(Level, Category, Message)`, single-method `ICiderLogger` (plus extension helpers `Trace`, `Debug`, `Info`, `Warning`, `Error`, `Log(entry)`), `DelegateCiderLogger` (`init((CiderLogLevel, string, string) -> void)` and `FromEntryCallback((CiderLogEntry) -> void)`), `NullCiderLogger`, and `CiderLogger.SafeLog` so hosts can pass a lambda or bridge `Microsoft.Extensions.Logging.ILogger` without adding package dependencies to `Cider.NET`.
2. **Native `llama.cpp` / `ggml` log bridge (`LlamaCppInterop.gs` & `LlamaLogging.gs`):**
   - Bind `llama_log_set` (from `llama`) and `ggml_log_set` (from `ggml-base`, avoiding transitive lookup issues on Windows per [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md)) to a **process-lifetime statically rooted `LlamaLogCallback` delegate** that catches all managed exceptions so nothing ever throws across the C ABI.
   - Route both native `llama.cpp`/`ggml` logs (under category `"llama.cpp"`) and `Cider.Native` runtime/placement diagnostics (under category `"Cider.Native"`) through a thread-safe `LlamaLogDispatcher` supporting:
     - Process-wide attachment via `LlamaRuntime.SetLogger(ICiderLogger?)` / `LlamaRuntime.Logger` and `LlamaRuntime.Initialize(...)`.
     - Per-instance scoped attachment via `LlamaDeviceOptions.Logger` or the `logger` constructor parameter on `LlamaCppBackend`, `LlamaSession`, and `Qwen3ManagedBackend`, unregistered cleanly on `Dispose()` or constructor failure.
     - Clean reassembly of `GGML_LOG_LEVEL_CONT` (`5`) continuation chunks into complete logical lines, flushing on newlines, level transitions, or `LlamaRuntime.FlushLogs()`, and invoking user callbacks outside locks.
   - Installs native log hooks (`llama_log_set` and `ggml_log_set`) **before** loading ggml backends or calling `llama_backend_init()`, using a strict deadlock-free lock hierarchy (`hookReconcileLock -> LlamaCppInterop.syncLock -> stateLock -> deliveryLock`) and delivering all native log entries asynchronously via a dedicated background worker thread (with a deterministic `FlushNativeLogs()` fence that skips self-waiting on the worker thread). User logger callbacks never run on the native `llama.cpp` stack frame, eliminating deadlocks and use-after-free hazards when callbacks call `SetLogger` or `Dispose()`. Whenever any logger is attached **or** `ExplicitConfiguration` is enabled, **zero bytes** are written to `Console.Error` or native `stderr`.
3. **Explicit-configuration mode (`ExplicitConfiguration = true`) across all surfaces (100% backwards compatible when `false`):**
   - **Native (`LlamaDeviceOptions`, `LlamaRuntime`, `LlamaCppInterop`, `LlamaCppBackend`, `LlamaSession`, `Qwen3ManagedBackend`):**
     - Ignores `CIDER_LLAMA_BACKEND`, `CIDER_LLAMA_DEVICE`, `CIDER_LLAMA_QUIET`, `CIDER_LLAMA_LIB`, `NUGET_PACKAGES`, `OLLAMA_MODELS`, and `GGML_BACKEND_PATH`. Throws `DllNotFoundException` before any P/Invoke when explicit native library loading returns zero, preventing the parameterless `DllImportResolver` from falling back to ambient paths.
     - Loads ggml backends explicitly via per-family module discovery + `ggml_backend_score()` + `ggml_backend_load(path)` instead of `ggml_backend_load_all_from_path`, so `libggml` never calls `getenv("GGML_BACKEND_PATH")` and process environment variables are never mutated. Supports optional explicit `NativeLibraryPath` and `ExtraBackendPaths` on `LlamaDeviceOptions`.
     - Resolves model paths exclusively via `OllamaBlobResolver.ResolveExplicitGgufPath`: requires a fully-qualified (`Path.IsPathFullyQualified`) existing file path, rejecting Ollama tags (`qwen3:0.6b`), relative paths, and `modelsRoot` without touching `~/.ollama/models` or `OLLAMA_MODELS`.
     - Disables silent GPU-to-CPU fallback during both device selection (`LlamaRuntime.Select`) and model/context loading (`LlamaLoadedModel.LoadPool`): unless CPU was explicitly chosen (`Backend == "cpu"` or `GpuLayers == 0` with `Backend == "auto"`), unavailable or failing GPU placements throw `InvalidOperationException`.
     - Never writes to `Console.Error` or native `stderr` (delivers diagnostics exclusively to the attached `ICiderLogger`, or drops silently if none was provided).
   - **HTTP backends and client (`SystemOneHttpBackend`, `SystemOneHttpBackendOptions`, `OllamaRawBackend`, `DecisionClient`):**
     - `ExplicitConfiguration` is constructor-only (`readonly` / `let`) on runtime instances (`SystemOneHttpBackend`, `OllamaRawBackend`, `DecisionClient`) so it cannot be toggled post-construction to bypass constructor validation, while remaining mutable on options DTOs (`SystemOneHttpBackendOptions`, `LlamaDeviceOptions`).
     - Require an explicit absolute `http://` or `https://` endpoint URL (never defaulting to `https://api.typesafe.ai/v1/systemone` or `http://127.0.0.1:11434`).
     - Require an explicit model (`DecisionClient` requires explicit `defaultModel`; `SystemOneHttpBackend` and `OllamaRawBackend` reject implicit default `DecisionRequest.Model == "jev-latest"` via `DecisionRequest.HasExplicitModel` unless an explicit model was set on the request or `SystemOneHttpBackend.DefaultModel`).
     - Route HTTP retry and error diagnostics through the configured `Logger`.
   - **Server CLI (`cider-server` `--explicit-config`):**
     - Ignores `CIDER_API_KEY` and all `CIDER_LLAMA_*` / `GGML_BACKEND_PATH` / `OLLAMA_MODELS` env vars.
     - Requires explicit `--backend`, explicit `--model`, explicit absolute `--gguf` (for `llamacpp`/`managed`), explicit `--ollama-url` (for `ollama`), or explicit `--upstream-url` (for `systemone`/`http`).
     - Disables silent GPU-to-CPU fallback and forwards `ExplicitConfiguration = true` to the backend and `DecisionClient`.

## Consequences

Positive:

- Embedding hosts can run Cider with strict zero-ambient-configuration and zero-stderr guarantees while capturing full structured diagnostics (including native `llama.cpp` logs) in their own logging pipeline.
- Avoiding `ggml_backend_load_all_from_path` in explicit mode eliminates `GGML_BACKEND_PATH` reads without resorting to thread-unsafe `Environment.SetEnvironmentVariable` mutations.
- Backwards compatibility is preserved completely: all defaults remain unchanged when `ExplicitConfiguration` is `false` and no logger is attached.

Negative:

- Explicit-mode callers must supply absolute file paths, explicit URLs, explicit model identifiers, and explicit CPU/GPU intent rather than relying on convenience defaults.
- Because `llama.cpp`'s native log callback is process-global, concurrent `LlamaCppBackend` / `LlamaSession` instances with separate instance loggers both receive native `llama.cpp` log messages emitted while both are active (hosts wanting single-sink routing can attach one process-wide logger via `LlamaRuntime.SetLogger`).

Neutral:

- `Cider.NET` remains zero-dependency (no `Microsoft.Extensions.Logging.Abstractions` dependency); bridging `Microsoft.Extensions.Logging.ILogger` is a single `DelegateCiderLogger` lambda.

## Alternatives considered

- **Adding a package dependency on `Microsoft.Extensions.Logging.Abstractions`:** Rejected to keep `Cider.NET` zero-dependency and avoid version diamond conflicts in embedding hosts; `ICiderLogger` + `DelegateCiderLogger` bridges `ILogger` trivially.
- **Temporarily unsetting `GGML_BACKEND_PATH` around `ggml_backend_load_all_from_path`:** Rejected because mutating process environment variables is not thread-safe in multi-threaded host processes (`setenv`/`unsetenv` races with concurrent `getenv` on POSIX). Discovering bundled plugins via `ggml_backend_score` and calling `ggml_backend_load(path)` avoids `getenv("GGML_BACKEND_PATH")` altogether.
- **Requiring `.gguf` file extension in explicit mode:** Rejected because content-addressed GGUF files (such as local blob paths `/path/to/sha256-...`) are valid GGUF files without a `.gguf` suffix; requiring `Path.IsPathFullyQualified` and `File.Exists` cleanly rejects Ollama tags and relative paths while supporting any explicit file path.
