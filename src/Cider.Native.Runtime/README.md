# Cider.Native.Runtime

**Prebuilt native `llama.cpp` (`v0.9.0` / `b12110`) shared libraries for [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/).**

Published as eight per-RID NuGet packages:

- `Cider.Native.Runtime.linux-x64` (CPU and Vulkan GPU)
- `Cider.Native.Runtime.linux-arm64` (CPU)
- `Cider.Native.Runtime.linux-musl-x64` (CPU — Alpine Linux / musl; zero extra `apk` packages required on `mcr.microsoft.com/dotnet/runtime:10.0-alpine`)
- `Cider.Native.Runtime.linux-musl-arm64` (CPU — Alpine Linux / musl ARM64)
- `Cider.Native.Runtime.win-x64` (CPU and Vulkan GPU)
- `Cider.Native.Runtime.win-arm64` (CPU)
- `Cider.Native.Runtime.osx-x64` (CPU, BLAS)
- `Cider.Native.Runtime.osx-arm64` (CPU, BLAS and Apple Metal GPU)

The glibc Linux, Windows, and macOS libraries are the official [ggml-org/llama.cpp `b12110`](https://github.com/ggml-org/llama.cpp/releases/tag/b12110)
release assets, verified against pinned SHA-256 checksums when they are packed. Because upstream `b12110` does not
publish prebuilt `linux-musl` archives, `linux-musl-x64` and `linux-musl-arm64` are built deterministically from the
pinned official `b12110` source tarball in `alpine:3.21` (`GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON`,
`GGML_OPENMP=OFF`) so stock .NET Alpine images require no extra system packages.

The Vulkan backend loads only when the GPU driver provides a Vulkan loader; otherwise llama.cpp runs on the CPU.
See the [Cider.Native README](https://github.com/DavidObando/Cider/tree/main/src/Cider.Native#gpu-backends) for device
selection and for loading a user-supplied CUDA module via explicit options (`LlamaDeviceOptions.Cuda`,
`LlamaDeviceOptions.ExplicitCuda`, `ExtraBackendPaths`, or `cider-server --llama-backend-path`).

`Cider.Native` asks for the matching `Cider.Native.Runtime.<rid>` package via a `PackageDownload` in its build props,
but NuGet does not see package props during the restore that would need them. Reference the runtime package for each
RID you deploy to directly (the build warns with `CIDER001` when it is missing):

```xml
<PackageReference Include="Cider.Native.Runtime.linux-x64" Version="<same version as Cider.Native>" />
<!-- For Alpine Linux containers: -->
<PackageReference Include="Cider.Native.Runtime.linux-musl-x64" Version="<same version as Cider.Native>" />
```

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
