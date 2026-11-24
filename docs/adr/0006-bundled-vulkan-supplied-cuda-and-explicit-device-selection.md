# ADR-0006: Bundled Vulkan, user-supplied CUDA, pinned checksums, and explicit device selection

- **Status**: Accepted
- **Date**: 2026-11-17
- **Phase**: Native
- **Related**: PR #8, PR #12; issue #26; `src/Cider.Native/README.md`; [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md)

## Context

Initial `Cider.Native.Runtime.<rid>` packages shipped CPU-only libraries on `linux-x64` and `win-x64`, while `osx-arm64` shipped Metal. Users on Linux and Windows machines with NVIDIA, AMD, or Intel GPUs had no out-of-the-box GPU acceleration, and multi-GPU machines (e.g., integrated iGPU + discrete GPU) had no explicit device selection or transparent reporting when GPU loading fell back to CPU.

At the same time, bundling NVIDIA CUDA in NuGet packages is prohibitive: `ggml-cuda` alone is 159–608 MB per platform and depends on ~870 MB of NVIDIA cuBLAS libraries, which would blow past NuGet package size limits, repeat inside the six-RID `Cider.Server` tool, and trigger NVIDIA redistribution terms.

## Decision

1. **Bundle Vulkan on `linux-x64` and `win-x64`:** Source those two RIDs from the official `ggml-org/llama.cpp` `b12110` Vulkan release archives (`libllama`, `libggml`, and CPU variants remain byte-identical to the CPU-only archives; only `ggml-vulkan` is added). `osx-arm64` continues to bundle Metal and BLAS; ARM64 Linux/Windows and `osx-x64` remain CPU (+ BLAS on macOS).
2. **Keep CUDA user-supplied, never bundled:** Support CUDA when the user supplies `ggml-cuda` and matching `cudart`/`cublas` libraries from the **same `b12110` release** via `GGML_BACKEND_PATH` and `LD_LIBRARY_PATH` / `PATH`. No NVIDIA binaries are shipped in Cider packages.
3. **Pin SHA-256 checksums for all six runtime archives:** `build/stage-llama-runtimes.py` verifies every downloaded and cached archive against its pinned SHA-256 digest and refuses to stage on mismatch.
4. **Explicit device selection via `LlamaDeviceOptions`:**
   - Optional `device: LlamaDeviceOptions` parameter on `LlamaCppBackend` and `LlamaSession` (`Backend`: `auto` | `cpu` | backend name; `Device`: comma-separated ggml device names; `GpuLayers`; `RequireGpu`), plus `CIDER_LLAMA_BACKEND` / `CIDER_LLAMA_DEVICE` environment defaults and `cider-server` CLI flags (`--gpu-layers`, `--llama-backend`, `--llama-device`, `--require-gpu`, `--list-devices`).
   - Pass an explicit device list via `llama_model_params.devices` (empty list for `cpu`, single highest-ranked GPU for `auto`: discrete before integrated; CUDA before Metal/ROCm before Vulkan on the same card; largest free memory).
5. **Visible placement and fallback reporting:**
   - Expose `Placement` (`Describe()`, `FallbackReason`) on `LlamaCppBackend` and `LlamaSession`, report exact backend names (`llamacpp-cpu`, `llamacpp-vulkan`, `llamacpp-cuda`, `llamacpp-metal`), log fallback reasons once per process to stderr (`CIDER_LLAMA_QUIET=1` silences), and expose `LlamaRuntime.Devices()`, `RegisteredBackends()`, and `BackendLoadErrors()`.
   - When `RequireGpu` is true, throw instead of silently falling back to CPU.

## Consequences

Positive:

- Linux and Windows x64 users get vendor-neutral GPU acceleration (NVIDIA, AMD, Intel) out of the box with only a GPU Vulkan driver installed, and clean CPU fallback when no Vulkan loader or GPU exists.
- Avoids >150 MB package bloat and NVIDIA CUDA redistribution licensing in NuGet packages while still enabling CUDA when needed.
- Eliminates silent CPU fallbacks and multi-GPU ambiguity (e.g., picking a discrete RTX GPU over an integrated iGPU).
- SHA-256 pins harden runtime staging against corrupted or tampered downloads.

Negative:

- `Cider.Native.Runtime.linux-x64` and `win-x64` grow from ~10 MB to ~22–23 MB compressed (~41 MB on disk for `ggml-vulkan`), and `Cider.Server` grows from ~34 MB to ~60 MB.
- CUDA users must manually fetch version-matched `b12110` binaries (modules from mismatched builds such as Ollama fail with undefined symbols).

Neutral:

- Bindings for `ggml_backend_dev_type` and device accessors resolve through `ggml-base` so Windows `GetProcAddress` works reliably without transitive symbol lookup.

## Alternatives considered

- **Bundling `ggml-cuda` (with or without cuBLAS) in NuGet packages:** Rejected due to package size limits, multi-hundred-megabyte overhead in `Cider.Server`, and NVIDIA redistribution terms.
- **Staying CPU-only on Linux and Windows x64:** Rejected because local decision and decoding latency on consumer x64 GPUs benefits dramatically from Vulkan offload with minimal operational complexity.
- **Letting `llama.cpp` pick default devices silently without `llama_model_params.devices`:** Rejected because `llama.cpp` could silently fall back to CPU or split across iGPU/dGPU without surfacing clear diagnostics to the host.
