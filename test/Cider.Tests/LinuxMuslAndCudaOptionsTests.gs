package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Diagnostics
import System.IO
import System.Runtime.InteropServices
import Xunit

@Collection("LlamaRuntimeProcessState")
public class LinuxMuslAndCudaOptionsTests {
    @Fact
    public func ResolveRid_DetectsLinuxMuslAndGlibcAndOtherPlatforms() {
        // Explicit linux-musl RIDs
        Assert.Equal(
            "linux-musl-x64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.X64, "linux-musl-x64", false)
        )
        Assert.Equal(
            "linux-musl-arm64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.Arm64, "linux-musl-arm64", false)
        )

        // Distro-qualified Alpine RIDs normalize to linux-musl-*
        Assert.Equal(
            "linux-musl-x64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.X64, "alpine.3.21-x64", false)
        )
        Assert.Equal(
            "linux-musl-arm64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.Arm64, "alpine-arm64", false)
        )

        // Process-level musl detection overrides generic linux-x64/arm64 RuntimeIdentifier
        Assert.Equal(
            "linux-musl-x64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.X64, "linux-x64", true)
        )
        Assert.Equal(
            "linux-musl-arm64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.Arm64, "linux-arm64", true)
        )

        // Standard glibc Linux, Windows, macOS
        Assert.Equal("linux-x64", LlamaCppInterop.ResolveRid(false, true, false, Architecture.X64, "linux-x64", false))
        Assert.Equal(
            "linux-arm64",
            LlamaCppInterop.ResolveRid(false, true, false, Architecture.Arm64, "linux-arm64", false)
        )
        Assert.Equal("win-x64", LlamaCppInterop.ResolveRid(false, false, true, Architecture.X64, "win-x64", false))
        Assert.Equal(
            "win-arm64",
            LlamaCppInterop.ResolveRid(false, false, true, Architecture.Arm64, "win-arm64", false)
        )
        Assert.Equal("", LlamaCppInterop.ResolveRid(true, false, false, Architecture.X64, "osx-x64", false))
        Assert.Equal(
            "osx-arm64",
            LlamaCppInterop.ResolveRid(true, false, false, Architecture.Arm64, "osx-arm64", false)
        )

        // Unsupported architecture returns empty string
        Assert.Equal("", LlamaCppInterop.ResolveRid(false, true, false, Architecture.X86, "linux-x86", false))
    }

    @Fact
    public func RuntimeConstants_AndCudaDeviceOptionFactories_AreConfiguredCorrectly() {
        Assert.Equal("b13696", LlamaRuntime.ExpectedLlamaRelease)
        Assert.Equal(3, LlamaRuntime.ExpectedGgmlBackendApiVersion)

        // Verify llama.cpp v1.2.0 (b13696) 64-bit C struct ABI layout for LlamaContextParams.
        Assert.Equal(80, Marshal.SizeOf[LlamaModelParams]())
        Assert.Equal(184, Marshal.SizeOf[LlamaContextParams]())
        Assert.Equal(nint(88), Marshal.OffsetOf[LlamaContextParams]("cb_eval"))
        Assert.Equal(nint(112), Marshal.OffsetOf[LlamaContextParams]("moe_cache_size"))
        Assert.Equal(nint(120), Marshal.OffsetOf[LlamaContextParams]("moe_cache_cpu_share"))
        Assert.Equal(nint(128), Marshal.OffsetOf[LlamaContextParams]("kv_offload_dir"))
        Assert.Equal(nint(136), Marshal.OffsetOf[LlamaContextParams]("abort_callback"))
        Assert.Equal(nint(152), Marshal.OffsetOf[LlamaContextParams]("embeddings"))
        Assert.Equal(nint(160), Marshal.OffsetOf[LlamaContextParams]("samplers"))
        Assert.Equal(nint(176), Marshal.OffsetOf[LlamaContextParams]("ctx_other"))

        if TestModel.NativeAvailable() {
            let defaults = LlamaCppInterop.llama_context_default_params()
            Assert.Equal(uint32(512), defaults.n_ctx)
            Assert.Equal(IntPtr.Zero, defaults.kv_offload_dir)
            Assert.Equal(IntPtr.Zero, defaults.abort_callback)
            Assert.Equal(IntPtr.Zero, defaults.samplers)
            Assert.Equal(IntPtr.Zero, defaults.ctx_other)
            Assert.Equal(uint8(0), defaults.embeddings)
            Assert.Equal(uint8(1), defaults.offload_kqv)
        }

        let cudaOpts = LlamaDeviceOptions.Cuda("/opt/llama-b13696/libggml-cuda.so", gpuLayers: 24, requireGpu: true)
        Assert.Equal("cuda", cudaOpts.Backend)
        Assert.Equal(24, cudaOpts.GpuLayers)
        Assert.True(cudaOpts.RequireGpu)
        Assert.False(cudaOpts.ExplicitConfiguration)
        Assert.Equal(1, cudaOpts.ExtraBackendPaths.Length)
        Assert.Equal("/opt/llama-b13696/libggml-cuda.so", cudaOpts.ExtraBackendPaths[0])

        let logger = RecordingCiderLogger()
        let explicitCuda = LlamaDeviceOptions.ExplicitCuda("/opt/llama-b13696/libggml-cuda.so", logger: logger)
        Assert.Equal("cuda", explicitCuda.Backend)
        Assert.Equal(-1, explicitCuda.GpuLayers)
        Assert.True(explicitCuda.RequireGpu)
        Assert.True(explicitCuda.ExplicitConfiguration)
        Assert.Same(logger, explicitCuda.Logger)
        Assert.Equal(1, explicitCuda.ExtraBackendPaths.Length)
        Assert.Equal("/opt/llama-b13696/libggml-cuda.so", explicitCuda.ExtraBackendPaths[0])

        Assert.Throws[ArgumentException](() -> LlamaDeviceOptions.Cuda(""))
        Assert.Throws[ArgumentException](() -> LlamaDeviceOptions.ExplicitCuda("   "))
    }

    @Fact
    public func ExplicitBackendModuleValidation_RejectsInvalidPathsCorruptFilesAndNonPluginLibraries() {
        if !TestModel.NativeAvailable() {
            return
        }

        let prevEnv = Environment.GetEnvironmentVariable("GGML_BACKEND_PATH")
        let scratchDir = Path.Combine(AppContext.BaseDirectory, "cuda-module-test-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(scratchDir)

        try {
            // Confirm explicit backend loading works without GGML_BACKEND_PATH set.
            Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", nil)

            // 1. Empty path rejected
            Assert.Throws[ArgumentException](() -> LlamaRuntime.LoadBackendModule("", explicitConfiguration: false))
            Assert.Throws[ArgumentException](() -> LlamaRuntime.LoadBackendModule("   ", explicitConfiguration: true))

            // 2. Relative path rejected in explicit mode, resolved in default mode (failing with FileNotFoundException + b13696)
            let relEx = Assert.Throws[ArgumentException](
                () -> LlamaRuntime.LoadBackendModule("./relative/libggml-cuda.so", explicitConfiguration: true)
            )
            Assert.Contains("absolute", relEx.Message)

            let missingRelEx = Assert.Throws[FileNotFoundException](
                () -> LlamaRuntime.LoadBackendModule("./does-not-exist-libggml-cuda.so", explicitConfiguration: false)
            )
            Assert.Contains("b13696", missingRelEx.Message)

            // 3. Nonexistent absolute file rejected with clear error mentioning b13696
            let missingAbs = Path.Combine(scratchDir, "libggml-cuda-missing.so")
            let missingAbsEx = Assert.Throws[FileNotFoundException](
                () -> LlamaRuntime.LoadBackendModule(missingAbs, explicitConfiguration: true)
            )
            Assert.Contains(missingAbs, missingAbsEx.Message)
            Assert.Contains("b13696", missingAbsEx.Message)

            // 4. Empty directory rejected with clear error mentioning b13696
            let emptyDirEx = Assert.Throws[FileNotFoundException](
                () -> LlamaRuntime.LoadBackendModule(scratchDir, explicitConfiguration: true)
            )
            Assert.Contains(scratchDir, emptyDirEx.Message)
            Assert.Contains("b13696", emptyDirEx.Message)

            // 5. Corrupt/non-shared-library file rejected with OS loader diagnostic + b13696
            let corruptFile = Path.Combine(scratchDir, "libggml-cuda-corrupt.so")
            File.WriteAllText(corruptFile, "not a shared library")
            let corruptEx = Assert.Throws[InvalidOperationException](
                () -> LlamaRuntime.LoadBackendModule(corruptFile, explicitConfiguration: true)
            )
            Assert.Contains(corruptFile, corruptEx.Message)
            Assert.Contains("b13696", corruptEx.Message)

            // 6. Valid native shared library that is NOT a ggml backend plugin (missing ggml_backend_init)
            let nativeDir = LlamaRuntime.NativeDirectory()
            if nativeDir.Length > 0 {
                let baseCandidates = []string{"libggml-base.so.1", "ggml-base.dll", "libggml-base.1.dylib"}
                var baseLibPath string? = nil
                for name in baseCandidates {
                    let candidate = Path.Combine(nativeDir, name)
                    if File.Exists(candidate) {
                        baseLibPath = candidate
                        break
                    }
                }
                if let nonPlugin = baseLibPath {
                    let nonPluginEx = Assert.Throws[InvalidOperationException](
                        () -> LlamaRuntime.LoadBackendModule(nonPlugin, explicitConfiguration: true)
                    )
                    Assert.Contains("ggml_backend_init", nonPluginEx.Message)
                    Assert.Contains("b13696", nonPluginEx.Message)
                }
            }

            // 7. Default-mode LlamaRuntime.Select also validates/loads ExtraBackendPaths without GGML_BACKEND_PATH
            let selectCudaOpts = LlamaDeviceOptions.Cuda(corruptFile)
            let selectEx = Assert.Throws[InvalidOperationException](() -> LlamaRuntime.Select(selectCudaOpts))
            Assert.Contains(corruptFile, selectEx.Message)
            Assert.Contains("b13696", selectEx.Message)
        } finally {
            Environment.SetEnvironmentVariable("GGML_BACKEND_PATH", prevEnv)
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public func ExplicitBackendModuleValidation_DetectsAbiVersionMismatchAndZeroScore_WhenCompilerPresent() {
        if !TestModel.NativeAvailable() || !RuntimeInformation.IsOSPlatform(OSPlatform.Linux) {
            return
        }

        // Only run synthetic shared-object compilation when cc/gcc/clang is installed locally or in CI.
        var compiler string? = nil
        for candidate in[]string{"cc", "gcc", "clang"} {
            try {
                let probe = ProcessStartInfo(candidate, "--version")
                probe.UseShellExecute = false
                probe.RedirectStandardOutput = true
                probe.RedirectStandardError = true
                using let proc = Process.Start(probe)
                if let p = proc {
                    p.WaitForExit(5000)
                    if p.ExitCode == 0 {
                        compiler = candidate
                        break
                    }
                }
            } catch (Exception) { }
        }
        guard let cc = compiler else {
            return
        }

        let scratchDir = Path.Combine(AppContext.BaseDirectory, "cuda-abi-test-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(scratchDir)

        try {
            // Synthetic plugin exporting ggml_backend_init returning api_version = 99 (mismatched ABI!)
            let mismatchSrc = Path.Combine(scratchDir, "mismatch.c")
            let mismatchSo = Path.Combine(scratchDir, "libggml-fake-abi.so")
            File.WriteAllText(
                mismatchSrc,
                "struct fake_reg { int api_version; char pad[128]; };\n" +
                    "static struct fake_reg reg = { 99 };\n" +
                    "void* ggml_backend_init(void) { return &reg; }\n"
            )
            let ccPsi1 = ProcessStartInfo(cc)
            ccPsi1.ArgumentList.Add("-shared")
            ccPsi1.ArgumentList.Add("-fPIC")
            ccPsi1.ArgumentList.Add("-o")
            ccPsi1.ArgumentList.Add(mismatchSo)
            ccPsi1.ArgumentList.Add(mismatchSrc)
            ccPsi1.UseShellExecute = false
            ccPsi1.RedirectStandardError = true
            using let p1 = Process.Start(ccPsi1)!!
            p1.WaitForExit(15000)
            Assert.Equal(0, p1.ExitCode)

            let abiEx = Assert.Throws[InvalidOperationException](
                () -> LlamaRuntime.LoadBackendModule(mismatchSo, explicitConfiguration: true)
            )
            Assert.Contains("API version 99", abiEx.Message)
            Assert.Contains("expected 3", abiEx.Message)
            Assert.Contains("b13696", abiEx.Message)

            // Synthetic plugin exporting ggml_backend_score() == 0 (unsupported hardware/driver)
            let zeroScoreSrc = Path.Combine(scratchDir, "zeroscore.c")
            let zeroScoreSo = Path.Combine(scratchDir, "libggml-fake-score0.so")
            File.WriteAllText(
                zeroScoreSrc,
                "int ggml_backend_score(void) { return 0; }\n" + "void* ggml_backend_init(void) { return (void*)0; }\n"
            )
            let ccPsi2 = ProcessStartInfo(cc)
            ccPsi2.ArgumentList.Add("-shared")
            ccPsi2.ArgumentList.Add("-fPIC")
            ccPsi2.ArgumentList.Add("-o")
            ccPsi2.ArgumentList.Add(zeroScoreSo)
            ccPsi2.ArgumentList.Add(zeroScoreSrc)
            ccPsi2.UseShellExecute = false
            ccPsi2.RedirectStandardError = true
            using let p2 = Process.Start(ccPsi2)!!
            p2.WaitForExit(15000)
            Assert.Equal(0, p2.ExitCode)

            let scoreEx = Assert.Throws[InvalidOperationException](
                () -> LlamaRuntime.LoadBackendModule(zeroScoreSo, explicitConfiguration: true)
            )
            Assert.Contains("ggml_backend_score() == 0", scoreEx.Message)
            Assert.Contains("b13696", scoreEx.Message)
        } finally {
            if Directory.Exists(scratchDir) {
                Directory.Delete(scratchDir, true)
            }
        }
    }

    @Fact
    public func LoadedBackendApiVersionCheck_RejectsAndUnloadsNonV3Registry_WithoutCaching() {
        let fakePath = "/opt/custom-llama/libggml-cuda.so"
        let fakeReg = nint(0x123456)

        // Matching v3 registry is accepted without unloading.
        var acceptedUnloaded = false
        LlamaCppInterop.ValidateLoadedBackendApiVersion(
            fakePath,
            fakeReg,
            LlamaRuntime.ExpectedGgmlBackendApiVersion,
            _ -> {
                acceptedUnloaded = true
            }
        )
        Assert.False(acceptedUnloaded)

        // Non-v3 registries (older v2, newer v4, or invalid 0) must unload and throw clear diagnostics.
        for badVersion in[]int32{0, 2, 4} {
            var unloadedHandle = IntPtr.Zero
            let ex = Assert.Throws[InvalidOperationException](
                () -> LlamaCppInterop.ValidateLoadedBackendApiVersion(
                    fakePath,
                    fakeReg,
                    badVersion,
                    r -> {
                        unloadedHandle = r
                    }
                )
            )
            Assert.Equal(fakeReg, unloadedHandle)
            Assert.False(LlamaCppInterop.IsExtraBackendCached(fakePath))
            Assert.Contains("API version $badVersion", ex.Message)
            Assert.Contains("expected 3", ex.Message)
            Assert.Contains("b13696", ex.Message)
            Assert.Contains("unloaded", ex.Message)
        }
    }

    @Fact
    public func ExplicitDirectoryDiscovery_PreservesMultiCandidateFailures_AndSkipsUnsupportedIsaVariantsWhenCompatibleExists() {
        if !TestModel.NativeAvailable() {
            return
        }

        let cudaNames = if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            []string{"ggml-cuda.dll", "ggml-cuda-12.dll"}
        } else if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            []string{"libggml-cuda.dylib", "libggml-cuda.1.dylib"}
        } else {
            []string{"libggml-cuda.so", "libggml-cuda.so.1"}
        }

        let unsupportedCpuName = if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) {
            "ggml-cpu-zzunsupported.dll"
        } else if RuntimeInformation.IsOSPlatform(OSPlatform.OSX) {
            "libggml-cpu-zzunsupported.dylib"
        } else {
            "libggml-cpu-zzunsupported.so"
        }

        let scratchRoot = Path.Combine(AppContext.BaseDirectory, "cuda-dir-discovery-" + Guid.NewGuid().ToString("N"))
        let cudaOnlyDir = Path.Combine(scratchRoot, "cuda-only")
        let mixedDir = Path.Combine(scratchRoot, "mixed-families")
        let isaVariantsDir = Path.Combine(scratchRoot, "isa-variants")
        Directory.CreateDirectory(cudaOnlyDir)
        Directory.CreateDirectory(mixedDir)
        Directory.CreateDirectory(isaVariantsDir)

        try {
            // 1. Directory with multiple failing CUDA candidates must throw InvalidOperationException
            //    preserving both candidate paths and loader diagnostics (NOT "No ggml backend module found").
            let cudaA = Path.Combine(cudaOnlyDir, cudaNames[0])
            let cudaB = Path.Combine(cudaOnlyDir, cudaNames[1])
            File.WriteAllText(cudaA, "corrupt cuda primary")
            File.WriteAllText(cudaB, "corrupt cuda soname")

            let cudaOnlyEx = Assert.Throws[InvalidOperationException](
                () -> LlamaRuntime.LoadBackendModule(cudaOnlyDir, explicitConfiguration: true)
            )
            Assert.Contains("cuda", cudaOnlyEx.Message)
            Assert.Contains(cudaA, cudaOnlyEx.Message)
            Assert.Contains(cudaB, cudaOnlyEx.Message)
            Assert.Contains("b13696", cudaOnlyEx.Message)

            // Locate a real working CPU plugin from the bundled native runtime directory.
            let nativeDir = LlamaRuntime.NativeDirectory()
            var realCpuPath string? = nil
            if nativeDir.Length > 0 && Directory.Exists(nativeDir) {
                for p in LlamaCppInterop.DiscoverBestBackendPaths(nativeDir) {
                    if LlamaCppInterop.IsBackendModuleForFamily(Path.GetFileName(p), "cpu") {
                        realCpuPath = p
                        break
                    }
                }
            }

            if let validCpu = realCpuPath {
                // 2. Mixed directory: a valid CPU backend exists alongside failing multi-candidate CUDA.
                //    Discovery must NOT silently omit CUDA; LoadBackendModule must fail with CUDA diagnostics.
                let mixedCpu = Path.Combine(mixedDir, Path.GetFileName(validCpu))
                let mixedCudaA = Path.Combine(mixedDir, cudaNames[0])
                let mixedCudaB = Path.Combine(mixedDir, cudaNames[1])
                File.Copy(validCpu, mixedCpu)
                File.WriteAllText(mixedCudaA, "corrupt cuda primary")
                File.WriteAllText(mixedCudaB, "corrupt cuda soname")

                let mixedEx = Assert.Throws[InvalidOperationException](
                    () -> LlamaRuntime.LoadBackendModule(mixedDir, explicitConfiguration: true)
                )
                Assert.Contains("cuda", mixedEx.Message)
                Assert.Contains(mixedCudaA, mixedEx.Message)
                Assert.Contains(mixedCudaB, mixedEx.Message)
                Assert.Contains("b13696", mixedEx.Message)

                // 3. Single family with one compatible ISA variant and one failing/unsupported ISA variant:
                //    discovery selects the compatible variant, skips the unsupported one, and reports no failure.
                let goodVariant = Path.Combine(isaVariantsDir, Path.GetFileName(validCpu))
                let badVariant = Path.Combine(isaVariantsDir, unsupportedCpuName)
                File.Copy(validCpu, goodVariant)
                File.WriteAllText(badVariant, "unsupported cpu variant")

                let (selected, failures, matchedCount) = LlamaCppInterop.DiscoverBackendPathsWithDiagnostics(
                    isaVariantsDir
                )
                Assert.Equal(2, matchedCount)
                if OperatingSystem.IsMacOS() {
                    // b13696 links the Apple CPU backend directly. It is not a loadable ISA plugin.
                    Assert.Empty(selected)
                    Assert.Single(failures)
                    Assert.Contains("ggml_backend_init", failures[0])
                    Assert.Contains(goodVariant, failures[0])
                    Assert.Contains(badVariant, failures[0])
                } else {
                    Assert.Empty(failures)
                    Assert.Equal(1, selected.Length)
                    Assert.Equal(goodVariant, selected[0])
                }
            }
        } finally {
            if Directory.Exists(scratchRoot) {
                Directory.Delete(scratchRoot, true)
            }
        }
    }

    @Fact
    public func ServerCliOptions_LlamaBackendPath_ParsesValidatesAndPropagates() {
        // Missing or empty value rejected
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--llama-backend-path"}))
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--llama-backend-path", "   "}))

        // Repeatable in default mode (relative and absolute allowed)
        let defaultOpts = ServerCliOptions.Parse(
            []string{
                "--backend",
                "llamacpp",
                "--llama-backend",
                "cuda",
                "--llama-backend-path",
                "./cuda/libggml-cuda.so",
                "--llama-backend-path",
                "/opt/llama-b13696/libggml-extra.so"
            }
        )
        Assert.Equal(2, defaultOpts.LlamaBackendPaths.Count)
        Assert.Equal("./cuda/libggml-cuda.so", defaultOpts.LlamaBackendPaths[0])
        Assert.Equal("/opt/llama-b13696/libggml-extra.so", defaultOpts.LlamaBackendPaths[1])

        let devOpts = defaultOpts.BuildLlamaDeviceOptions()
        Assert.Equal("cuda", devOpts.Backend)
        Assert.Equal(2, devOpts.ExtraBackendPaths.Length)
        Assert.Equal("./cuda/libggml-cuda.so", devOpts.ExtraBackendPaths[0])
        Assert.Equal("/opt/llama-b13696/libggml-extra.so", devOpts.ExtraBackendPaths[1])

        // Relative path rejected in --explicit-config mode
        let absGguf = Path.Combine(AppContext.BaseDirectory, "model.gguf")
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse(
                []string{
                    "--explicit-config",
                    "--backend",
                    "llamacpp",
                    "--model",
                    "qwen3",
                    "--gguf",
                    absGguf,
                    "--llama-backend",
                    "cuda",
                    "--llama-backend-path",
                    "./relative/libggml-cuda.so"
                }
            )
        )

        // Absolute path accepted in --explicit-config mode and propagated with RequireGpu = true
        let absCuda = Path.Combine(AppContext.BaseDirectory, "libggml-cuda.so")
        let explicitOpts = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "llamacpp",
                "--model",
                "qwen3",
                "--gguf",
                absGguf,
                "--llama-backend",
                "cuda",
                "--llama-backend-path",
                absCuda
            }
        )
        Assert.True(explicitOpts.ExplicitConfig)
        Assert.True(explicitOpts.RequireGpu)
        let explicitDev = explicitOpts.BuildLlamaDeviceOptions()
        Assert.Equal(1, explicitDev.ExtraBackendPaths.Length)
        Assert.Equal(absCuda, explicitDev.ExtraBackendPaths[0])

        // Rejected for non-llamacpp backends
        let detBackend = DeterministicLogitBackend()
        let wrongBackendOpts = ServerCliOptions.Parse(
            []string{"--backend", "deterministic", "--llama-backend-path", absCuda}
        )
        Assert.Throws[NotSupportedException](() -> wrongBackendOpts.ValidateForBackend(detBackend))

        // Help text documents --llama-backend-path
        Assert.Contains("--llama-backend-path", ServerCliOptions.HelpText())
    }
}
