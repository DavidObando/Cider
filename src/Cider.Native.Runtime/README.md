# Cider.Native.Runtime

**Prebuilt native `llama.cpp` (`v0.9.0` / `b12110`) shared libraries for [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/).**

Published as six per-RID NuGet packages:

- `Cider.Native.Runtime.linux-x64`
- `Cider.Native.Runtime.linux-arm64`
- `Cider.Native.Runtime.win-x64`
- `Cider.Native.Runtime.win-arm64`
- `Cider.Native.Runtime.osx-x64`
- `Cider.Native.Runtime.osx-arm64` (includes Apple Metal GPU support)

`Cider.Native` restores the matching `Cider.Native.Runtime.<rid>` package automatically via `PackageDownload` (or you can reference `Cider.Native.Runtime.<rid>` directly).

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
