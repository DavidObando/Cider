# ADR-0015: Linux musl runtime packages and explicit CUDA module loading

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Packaging / Native / Server
- **Related**: issue #26; [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md); [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md); [ADR-0013](0013-explicit-configuration-and-logging-hook.md); [ADR-0014](0014-native-aot-compatibility.md); [ADR-0030](0030-qwen4-runtime-and-drafting.md)

## Context

Two deployment gaps surfaced when evaluating Cider for containerised and GPU-accelerated .NET hosts:

1. **Alpine / `linux-musl` containers were blocked:** `Cider.Native.Runtime.<rid>` published six RIDs (`linux-x64`, `linux-arm64`, `win-x64`, `win-arm64`, `osx-x64`, `osx-arm64`). Upstream `ggml-org/llama.cpp` `b12110` publishes glibc Ubuntu archives only, and `LlamaCppInterop.GetCurrentRid()` returned `linux-<arch>` on all Linux hosts (missing `linux-musl-<arch>`). In addition, stock `mcr.microsoft.com/dotnet/runtime:10.0-alpine` ships `libc.musl-*.so.1`, `libstdc++.so.6`, and `libgcc_s.so.1`, but does **not** include `libgomp.so.1`, so an OpenMP-linked build would still fail unless the container added `apk add libgomp`.
2. **CUDA required ambient `GGML_BACKEND_PATH` with minimal ABI diagnostics:** Per [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md), CUDA is intentionally user-supplied rather than bundled due to package size (~160–600 MB `ggml-cuda` plus ~870 MB cuBLAS) and NVIDIA redistribution terms. However, default-mode callers and `cider-server` users still had to rely on `GGML_BACKEND_PATH`, and `ExtraBackendPaths` (added in [ADR-0013](0013-explicit-configuration-and-logging-hook.md)) only ran in explicit mode during `LlamaRuntime.Select`, accepted only file paths, and surfaced a generic error when a module failed to load or came from a mismatched llama.cpp build.

## Decision

1. **Publish `Cider.Native.Runtime.linux-musl-x64` and `Cider.Native.Runtime.linux-musl-arm64` (8 RID packages total):**
   - Build both musl RIDs in `build/stage-llama-runtimes.py` from the pinned official `ggml-org/llama.cpp` `b12110` source tarball (`SHA-256: 442a8ec2c5e8b8895175abfcede851964572370f0a56b33166c94905260da008`) inside an `alpine:3.21` container (`clang` + `lld` + `cmake` + `ninja`, with an official signed Alpine `aarch64` sysroot for fast `linux-musl-arm64` cross-compilation on x86_64 hosts).
   - Configure CMake with `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'`. Disabling OpenMP removes the `libgomp.so.1` dependency so the staged libraries depend **exclusively** on `libc.musl-*.so.1`, `libstdc++.so.6`, and `libgcc_s.so.1` — all preinstalled in stock `mcr.microsoft.com/dotnet/runtime:10.0-alpine` with **zero `apk add` packages**.
   - Verify ELF target machine (`X86-64` / `AArch64`), musl `DT_NEEDED`, and absence of `libc.so.6` / `libgomp.so` during build, and cache deterministic `.tar.gz` archives in `~/.cache/cider-llama-runtimes/b12110/` (and CI cache) so repeated packs are instant.
   - Update `LlamaCppInterop.GetCurrentRid()`, `src/Cider.Native/build/Cider.Native.props`, `build/Cider.HostNativeRuntime.targets`, `src/Cider.Native.Runtime/Cider.Native.Runtime.gsproj`, `src/Cider.Server/Cider.Server.gsproj`, `build/release-publish.py`, and `build/check-rid-packages.py` to recognize and bundle all 8 RIDs (including normalizing `alpine*-x64` / `alpine*-arm64` to `linux-musl-*` and detecting musl processes via `RuntimeInformation.RuntimeIdentifier` + `/proc/self/maps`).
   - Add an `alpine-musl-smoke` CI job running unmodified `mcr.microsoft.com/dotnet/sdk:10.0-alpine` (zero `apk add`) against only the packed NuGet packages (`Cider.NET`, `Cider.Native`, `Cider.Native.Runtime.linux-musl-x64`, and `Cider.Server`).

2. **Keep CUDA user-supplied and make it explicitly selectable with ABI/version checks:**
   - Preserve [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md)'s decision not to bundle NVIDIA CUDA binaries in NuGet packages.
   - Expose `LlamaRuntime.ExpectedLlamaRelease` (`"b12110"`) and `LlamaRuntime.ExpectedGgmlBackendApiVersion` (`3`), convenience factories `LlamaDeviceOptions.Cuda(path, ...)` and `LlamaDeviceOptions.ExplicitCuda(path, ...)`, and `LlamaRuntime.LoadBackendModule(s)` alongside `LlamaDeviceOptions.ExtraBackendPaths`.
   - Support `ExtraBackendPaths` (accepting either a backend module file path such as `/opt/llama-b12110/libggml-cuda.so` or a directory containing backend modules) in **both** default mode and `ExplicitConfiguration = true` mode (rejecting relative paths in explicit mode), without requiring `GGML_BACKEND_PATH`.
   - Add repeatable `--llama-backend-path <path>` to `cider-server` (propagated into `LlamaDeviceOptions.ExtraBackendPaths`, validated as absolute under `--explicit-config`, honored by `--list-devices` and `--self-test --backend llamacpp`, and rejected for non-`llamacpp` backends).
   - Validate every explicit backend module before and after `ggml_backend_load` using NativeAOT-safe `NativeLibrary.Load` / `TryGetExport` and blittable `Cdecl` probes (`ggml_backend_score` and failure-path `ggml_backend_init` `api_version` inspection), surfacing actionable exceptions containing the exact path, underlying OS loader error (`dlerror` / Win32 error) or API version mismatch, and required `ggml-org/llama.cpp b12110` release tag.

## Consequences

Positive:

- .NET apps and `cider-server` run in-process decisions on stock Alpine Linux (`x64` and `arm64`) using only NuGet packages and zero `apk add` commands.
- Both library and CLI hosts can select and verify a user-supplied CUDA module through explicit options (including under `ExplicitConfiguration = true`) without relying on `GGML_BACKEND_PATH`.
- Mismatched modules (e.g. from Ollama or another llama.cpp release) and missing `libcudart`/`libcublas` dependencies fail immediately with clear `b12110` / API v3 diagnostics instead of cryptic NULL returns.
- All new interop remains 100% NativeAOT-compatible (zero `IL2xxx`/`IL3xxx` warnings).

Negative:

- First-time cold staging of `linux-musl-*` requires Docker (`alpine:3.21`) to build from the pinned `b12110` source (~2–3 minutes once, cached thereafter locally and in CI).
- `Cider.Server` bundles 8 RIDs instead of 6 (~14 MB compressed increase, remaining well below NuGet package size limits).

Neutral:

- Legacy `GGML_BACKEND_PATH` continues to work unchanged when `ExplicitConfiguration` is `false`.

## Alternatives considered

- **Publishing `Cider.Native.Runtime.<rid>-cuda` NuGet packages:** Rejected for the same reasons as [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md): `ggml-cuda` + cuBLAS exceeds NuGet package limits and introduces NVIDIA redistribution constraints, whereas explicit options + ABI verification satisfy container and explicit-config hosts cleanly.
- **Emulating `linux/arm64` via QEMU to build `linux-musl-arm64`:** Rejected because QEMU user-mode emulation of C++ template compilation is 5–10× slower and flakier in CI than native x86_64 `clang`/`lld` cross-compilation against an official signed Alpine `aarch64` sysroot (~67 seconds).
- **Keeping `GGML_OPENMP=ON` on Alpine:** Rejected because stock `mcr.microsoft.com/dotnet/runtime:10.0-alpine` does not include `libgomp.so.1`, which would violate the acceptance criterion of running on Alpine using only NuGet packages.
