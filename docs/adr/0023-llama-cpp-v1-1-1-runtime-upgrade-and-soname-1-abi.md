# ADR-0023: Upgrade bundled `llama.cpp` runtime to v1.1.1 (`b12977`) and SONAME 1 ABI

- **Status**: Superseded by [ADR-0030](0030-qwen4-runtime-and-drafting.md)
- **Date**: 2026-12-04
- **Phase**: Packaging / Native
- **Related**: PR #79; [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md); [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md); [ADR-0015](0015-linux-musl-runtimes-and-explicit-cuda-loading.md); [ADR-0020](0020-loaded-native-runtime-identity.md)

## Context

`Cider.Native` and `Cider.Native.Runtime.<rid>` previously pinned `ggml-org/llama.cpp` `v0.9.0` (`b12110`, `ggml 0.29.0`, SONAME `0`). Upstream `llama.cpp` `v1.1.1` (`b12977`, `ggml 1.2.0`) brings newer model and backend support, bumps the shared-library SONAME from `0` to `1`, and changes the C ABI layout of `struct llama_context_params` (removing `defrag_thold` and adding `moe_cache_cpu_share`).

Because `Cider.Native` invokes `libllama` directly through blittable `@StructLayout(LayoutKind.Sequential)` P/Invoke structs without a C shim, any mismatch in struct size, field offset, or SONAME silently corrupts native memory or breaks library loading.

## Decision

1. **Upgrade all eight bundled RID runtimes to `llama.cpp` `v1.1.1` (`b12977`, `ggml 1.2.0`):**
   - Pin `LLAMA_RELEASE_TAG = "b12977"` and verified SHA-256 digests in `build/stage-llama-runtimes.py` for all six prebuilt upstream archives (`linux-x64` Vulkan, `linux-arm64`, `win-x64` Vulkan, `win-arm64`, `osx-x64`, `osx-arm64` Metal) and the `b12977` source tarball used to build `linux-musl-x64` and `linux-musl-arm64` in `alpine:3.21` (`MUSL_BUILD_TAG = "alpine3.21-clang-noomp-v2"`).
   - Update `LlamaCppInterop.EXPECTED_LLAMA_RELEASE` to `"b12977"` (`EXPECTED_GGML_BACKEND_API_VERSION` remains `3`).
2. **Adopt SONAME `1` across native staging and resolution:**
   - Stage and resolve `libllama.so.1`, `libggml.so.1`, `libggml-base.so.1` on Linux (`linux-*` and `linux-musl-*`) and `libllama.1.dylib`, `libggml.1.dylib`, `libggml-base.1.dylib`, `libggml-cpu.1.dylib`, `libggml-metal.1.dylib` on macOS.
3. **Update `LlamaContextParams` to the v1.1.1 64-bit ABI and lock it with offset tests:**
   - Match the 176-byte `struct llama_context_params` layout on 64-bit targets: remove `defrag_thold`, add `moe_cache_cpu_share` after `moe_cache_size`, and declare explicit alignment padding (`_pad0`, `_pad1`, `_pad2`).
   - Add 64-bit `Marshal.SizeOf` and `Marshal.OffsetOf` regression tests for `LlamaModelParams` (80 bytes) and `LlamaContextParams` (176 bytes), plus a live `llama_context_default_params()` validation test in `LinuxMuslAndCudaOptionsTests.gs`.

## Consequences

Positive:

- Consumers receive `llama.cpp` `v1.1.1` (`b12977`) and `ggml 1.2.0` across all eight RIDs with pinned SHA-256 provenance.
- Explicit struct size and field-offset tests catch future `llama.h` ABI drift during `dotnet test` instead of failing with native memory corruption.

Negative:

- Hosts supplying external CUDA or custom `ggml` backend modules must provide binaries built against `llama.cpp` `b12977` (SONAME `1`); `b12110` (SONAME `0`) libraries are no longer resolved by default.

Neutral:

- `GGML_BACKEND_API_VERSION` remains `3`, and two-stage NuGet publishing ([ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md)) is unchanged.

## Alternatives considered

- **Remain on `b12110` (SONAME `0`):** Rejected because newer `llama.cpp` model architectures, hybrid state APIs, and bug fixes depend on v1.x releases.
- **Support both SONAME `0` and SONAME `1` in one managed `LlamaContextParams` struct:** Rejected because `struct llama_context_params` changed layout across the v1.0.0 boundary; loading a SONAME `0` library with a v1.1.1 struct would pass misaligned fields to `llama_init_from_model`.
