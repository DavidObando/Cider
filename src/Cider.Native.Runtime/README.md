# Cider.Native.Runtime

**Prebuilt native `llama.cpp` (`v0.9.0` / `b12110`) shared libraries for [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/).**

Published as six per-RID NuGet packages:

- `Cider.Native.Runtime.linux-x64` (CPU and Vulkan GPU)
- `Cider.Native.Runtime.linux-arm64` (CPU)
- `Cider.Native.Runtime.win-x64` (CPU and Vulkan GPU)
- `Cider.Native.Runtime.win-arm64` (CPU)
- `Cider.Native.Runtime.osx-x64` (CPU, BLAS)
- `Cider.Native.Runtime.osx-arm64` (CPU, BLAS and Apple Metal GPU)

The libraries are the official [ggml-org/llama.cpp `b12110`](https://github.com/ggml-org/llama.cpp/releases/tag/b12110)
release assets, verified against pinned SHA-256 checksums when they are packed. The Vulkan backend loads only when
the GPU driver provides a Vulkan loader; otherwise llama.cpp runs on the CPU. See the
[Cider.Native README](https://github.com/DavidObando/Cider/tree/main/src/Cider.Native#gpu-backends) for device
selection and for using CUDA.

`Cider.Native` asks for the matching `Cider.Native.Runtime.<rid>` package via a `PackageDownload` in its build props,
but NuGet does not see package props during the restore that would need them. Reference the runtime package for each
RID you deploy to directly (the build warns with `CIDER001` when it is missing):

```xml
<PackageReference Include="Cider.Native.Runtime.linux-x64" Version="<same version as Cider.Native>" />
```

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
