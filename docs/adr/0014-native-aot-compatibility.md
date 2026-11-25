# ADR-0014: NativeAOT compatibility and CI parity verification

- **Status**: Accepted
- **Date**: 2026-11-24
- **Phase**: Core / Native / CI
- **Related**: issue #25; [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md); [ADR-0006](0006-bundled-vulkan-supplied-cuda-and-explicit-device-selection.md); [ADR-0013](0013-explicit-configuration-and-logging-hook.md)

## Context

Embedding hosts that ship as .NET NativeAOT binaries (`PublishAot=true`) across Linux, Windows, and macOS (`x64` and `arm64`) can only embed `Cider.NET` and `Cider.Native` in-process if both libraries:

1. Declare NativeAOT and trimming compatibility (`IsAotCompatible=true`, emitting `AssemblyMetadata("IsTrimmable", "True")` and `AssemblyMetadata("IsAotCompatible", "True")`),
2. Compile and trim under `ilc` with **zero** `IL2xxx` / `IL3xxx` warnings across their entire public and internal surface,
3. Execute all P/Invoke calls, native library loading, unmanaged callbacks, and decision math identically under NativeAOT and JIT.

Although Cider is authored in G# (`Gsharp.NET.Sdk`), `Cider.dll` and `Cider.Native.dll` compile to standard .NET 10 assemblies with no `Gsharp.*` runtime dependencies and already avoid reflection-based JSON serialization (`JsonDocument` / `CanonicalJson` only). However, NativeAOT compatibility was neither declared in assembly metadata nor verified by `ilc` in CI.

## Decision

1. **Declare `<IsAotCompatible>true</IsAotCompatible>` on both libraries:**
   - Enable `<IsAotCompatible>true</IsAotCompatible>` in `src/Cider/Cider.gsproj` and `src/Cider.Native/Cider.Native.gsproj`.
   - `Gsharp.NET.Sdk`'s `WriteGsharpAssemblyInfoTask` emits standard `@assembly: System.Reflection.AssemblyMetadata("IsTrimmable", "True")` and `@assembly: System.Reflection.AssemblyMetadata("IsAotCompatible", "True")` attributes into both assemblies (verified by unit tests in `test/Cider.Tests/NativeAotCompatibilityTests.gs`).

2. **NativeAOT interop rules for `Cider` and `Cider.Native`:**
   - **No reflection-based serialization or dynamic code generation:** All JSON parsing and formatting uses `System.Text.Json.JsonDocument` and `CanonicalJson`. Never introduce `JsonSerializer.Serialize`/`Deserialize` without a source-generated `JsonSerializerContext`, `Activator.CreateInstance`, `Assembly.Location`, or `RegexOptions.Compiled`.
   - **Blittable P/Invoke signatures:** `LlamaCppInterop.gs` uses `@StructLayout(LayoutKind.Sequential)` structs containing exclusively primitive/pointer fields (`LlamaModelParams`, `LlamaContextParams`, `LlamaBatch`, `LlamaTokenData`, `LlamaTokenDataArray`, `LlamaSamplerChainParams`), explicit `nint` UTF-8 pointers (`Marshal.StringToCoTaskMemUTF8` / `Marshal.PtrToStringUTF8`) instead of marshalled `string` parameters, `uint8` for C `bool` return values, and `@MarshalAs(UnmanagedType.U1)` for C `bool` parameters.
   - **Statically rooted unmanaged callbacks:** Reverse P/Invoke delegates (`LlamaAbortCallback`, `LlamaLogCallback`) carry `@UnmanagedFunctionPointer(CallingConvention.Cdecl)`, use only blittable primitive/pointer signatures, catch all managed exceptions before returning across the C ABI, and are rooted in process-lifetime static fields (`LlamaCppBackend.abortCallbackDelegate`, `LlamaCppInterop.nativeLogCallbackDelegate`). Forward function-pointer probes (`GgmlBackendScoreCallback`) likewise use blittable `Cdecl` signatures.
   - **Native library discovery without `Assembly.Location`:** `LlamaCppInterop` resolves `libllama`, `libggml`, and `libggml-base` via `NativeLibrary.SetDllImportResolver(typeof(LlamaCppInterop).Assembly, ...)` and `AppContext.BaseDirectory` (checking `runtimes/<rid>/native/` and `AppContext.BaseDirectory` directly, matching both RID-agnostic and NativeAOT single-RID publish layouts).

3. **NativeAOT smoke & parity harness (`test/Cider.AotSmoke/`):**
   - Add a standalone C# consumer (`test/Cider.AotSmoke/Cider.AotSmoke.csproj` + `Program.cs`, included in `Cider.slnx` with `<IsPackable>false</IsPackable>`) that can consume either in-repo `ProjectReference`s or packed `Cider.NET` + `Cider.Native` + `Cider.Native.Runtime.<rid>` NuGet packages via `-p:CiderPackageVersion=<ver>`.
   - Enable `EnableTrimAnalyzer`, `EnableAotAnalyzer`, `EnableSingleFileAnalyzer`, `TrimmerSingleWarn=false`, `IlcSingleWarn=false`, treat all compiler, trim, and AOT diagnostics as build errors (`TreatWarningsAsErrors=true`, `IlcTreatWarningsAsErrors=true`), and root both libraries in full (`<TrimmerRootAssembly Include="Cider" RootMode="All" />`, `<TrimmerRootAssembly Include="Cider.Native" RootMode="All" />`) so `ilc` analyzes every type and method in `Cider` and `Cider.Native`, not only those reachable from `Program.cs`.
   - Exercise `DecisionClient` (`Choice`, `Score`, `Noul`, `PromptStructureV1`, `StateFirstV1`, `Permutations = 2`, `StateBudgeter` token counting & `KeepHeadAndTail` truncation, sync `Decide`, `DecideAsync`, `TryDecideAsync` cancellation & deadline expiration, `CanonicalJson`, `DecisionMath`), `SelectiveLmHead`, `GgufFile.FromFile` (synthetic GGUF v3), `LlamaDeviceOptions`, `LlamaRuntime.Initialize(explicitConfiguration: true, logger: ...)`, `LlamaCppBackend.IsAvailable()` (abort callback rooting), `LlamaCppInterop` default struct marshalling, and `LlamaSampler.WithoutVocabulary` (pinned `LlamaTokenData` + native greedy sampling). Supports optional `--gguf <path>` for local end-to-end NativeAOT GGUF inference verification.

4. **Cross-OS CI gate (`.github/workflows/build.yml`):**
   - Add a `native-aot-smoke` matrix job (`ubuntu-latest`, `windows-latest`, `macos-latest`) that restores the packed NuGet artifacts from `build`, builds and runs the JIT output, publishes with `PublishAot=true` for the host RID, runs the native executable, and asserts exit code 0 and byte-for-byte identical output between JIT and NativeAOT.
   - Gate `publish-verify` on `native-aot-smoke` alongside `build` and `server-native-smoke`.

## Consequences

Positive:

- NativeAOT hosts on Linux, Windows, and macOS can embed `Cider.NET` and `Cider.Native` in-process with zero trim/AOT warnings and verified numerical parity with JIT.
- Because `Cider.AotSmoke` roots 100% of `Cider` and `Cider.Native` under `ilc` with `WarningsAsErrors` for all `IL2xxx`/`IL3xxx` codes, any future PR introducing reflection, non-AOT-safe marshalling, or trim-unsafe patterns fails CI immediately.
- CI verifies the actual packed NuGet packages (`Cider.NET`, `Cider.Native`, `Cider.Native.Runtime.<rid>`) on all three desktop/server OS families before tag releases can publish.

Negative:

- CI adds one `PublishAot=true` publish step per OS runner (Linux, Windows, macOS).

Neutral:

- `LlamaCppInterop.gs` retains `@DllImport` with purely blittable signatures rather than rewriting 80+ declarations to `@LibraryImport`.

## Alternatives considered

- **Rewriting all P/Invokes in `LlamaCppInterop.gs` from `@DllImport` to `@LibraryImport`:** Considered and deferred. `LlamaCppInterop.gs` already avoids runtime string/bool-return marshalling by using `nint` UTF-8 buffers, `uint8` C bool returns, and purely blittable `@StructLayout(LayoutKind.Sequential)` structs, so `ilc` compiles every P/Invoke with zero trim/AOT warnings today. Additionally, `Gsharp.NET.Sdk` `0.5.698` implements `@LibraryImport` natively in `gsc` rather than through Roslyn's `LibraryImportGenerator`, and rewriting 80+ working declarations would add churn and ABI risk without eliminating any warnings. If future bindings require custom marshallers, `@LibraryImport` can be adopted incrementally.
- **Writing `Cider.AotSmoke` as a `.gsproj` instead of a `.csproj`:** Rejected because `Gsharp.NET.Sdk` automatically adds trimmer descriptors for `Gsharp.*` helper assemblies during `PublishAot=true`. Testing with a standard C# `.csproj` consumer proves that `Cider.NET` and `Cider.Native` work out-of-the-box in standard .NET NativeAOT hosts (without `Gsharp.NET.Sdk` installed) and carry zero hidden runtime dependencies.
