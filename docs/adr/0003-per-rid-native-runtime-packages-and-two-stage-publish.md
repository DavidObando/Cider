# ADR-0003: Per-RID native runtime packages and two-stage NuGet publishing

- **Status**: Accepted
- **Date**: 2026-11-13
- **Phase**: Packaging
- **Related**: PR #1, PR #3, PR #5, PR #6, PR #12; `src/Cider.Native.Runtime/README.md`; [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md); [ADR-0030](0030-qwen4-runtime-and-drafting.md)

## Context

`Cider.Native` calls `libllama` and its `ggml` backend modules via `@DllImport` so .NET applications can load GGUF weights directly in-process without installing or running an external server like Ollama.

Bundling native shared libraries for all six supported targets (`linux-x64`, `linux-arm64`, `win-x64`, `win-arm64`, `osx-x64`, `osx-arm64`) inside a single `Cider.Native` library package would inflate every consumer's download and deployment with five unused platforms' binaries, and building `llama.cpp` from source in CI would add fragile cross-compilation and SDK dependencies.

## Decision

Adopt a **per-RID runtime package** layout and **two-stage release publishing**, modeled on `DavidObando/gsharp`:

- **Upstream prebuilt archives with pinned checksums:** `build/stage-llama-runtimes.py` downloads official `ggml-org/llama.cpp` (`v0.9.0` / `b12110`) release archives per RID, verifies pinned SHA-256 checksums (added in PR #12), and stages shared libraries into `out/llama-runtimes/<rid>/`. Cider does not build `llama.cpp` from source.
- **Six per-RID NuGet packages:** `Cider.Native.Runtime.<rid>` packages place native binaries under `runtimes/<rid>/native/` for `linux-x64`, `linux-arm64`, `win-x64`, `win-arm64`, `osx-x64`, and `osx-arm64`.
- **Self-contained `Cider.Server` global tool:** `Cider.Server` bundles all six RID runtimes under `tools/net10.0/any/runtimes/` so `dotnet tool install --global Cider.Server` works out of the box with no extra runtime package step.
- **Explicit consumer reference with `CIDER001` diagnostic:** Because NuGet does not evaluate `PackageDownload` items declared inside a package's own `build/` props during the initial restore, library consumers reference the `Cider.Native.Runtime.<rid>` package(s) they deploy to directly; `Cider.Native.targets` emits build warning `CIDER001` with the exact `PackageReference` if missing.
- **Two-stage NuGet release pipeline:** CI publishes the six `Cider.Native.Runtime.<rid>` packages first (`--group runtime`), waits until `api.nuget.org/v3-flatcontainer` indexes them (`build/check-rid-packages.py`), and only then publishes `Cider.NET`, `Cider.Native`, and `Cider.Server` (`--group sdk`).

## Consequences

Positive:

- Library consumers download only the native runtime for their target platform(s).
- `Cider.Server` remains a single-command zero-dependency local decision server across Linux, Windows, and macOS.
- Pinning official `b12110` archives keeps CI fast, deterministic, and verifiable by SHA-256.
- Two-stage publishing prevents broken NuGet restores where `Cider.Native` is visible before its matching runtime version is indexed.

Negative:

- Library consumers must add one explicit `Cider.Native.Runtime.<rid>` `PackageReference` per target RID until a meta-package or RID-specific dependency group is introduced.
- Upgrading `llama.cpp` requires updating all six archive pins and verifying ABI/symbol compatibility across platforms.

Neutral:

- Source builds of `Cider.Server` and `Cider.Bench` share `build/Cider.HostNativeRuntime.targets` to stage the pinned host RID runtime locally.

## Alternatives considered

- **Bundling all six RIDs inside `Cider.Native.nupkg`:** Rejected because the combined native payloads (~60 MB compressed after Vulkan support) would bloat every consumer package and app publish output.
- **Building `llama.cpp` from source in CI:** Rejected due to multi-OS toolchain maintenance (Metal, Vulkan, Windows/Linux cross-builds) when official upstream releases already match our targets.
- **Requiring users to install `llama.cpp` system-wide:** Rejected because zero-setup local portability is a primary goal of Cider.
