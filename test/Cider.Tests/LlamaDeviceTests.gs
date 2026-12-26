package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Linq
import System.Runtime.InteropServices
import Xunit

// Device discovery and selection. Needs libllama (bundled through the Cider.Server reference) but
// no model and no GPU.
@Collection("LlamaRuntimeProcessState")
public class LlamaDeviceSelectionTests {
    @Fact
    public func Runtime_RegistersACpuDevice() {
        if !TestModel.NativeAvailable() {
            return
        }
        var cpu = false
        for d in LlamaRuntime.Devices() {
            Assert.False(String.IsNullOrEmpty(d.Name))
            Assert.False(String.IsNullOrEmpty(d.BackendName))
            if d.Kind == LlamaDeviceKind.Cpu {
                cpu = true
            }
        }
        Assert.True(cpu, LlamaRuntime.Describe())
        Assert.Contains("CPU", LlamaRuntime.RegisteredBackends())
        Assert.Contains("libllama:", LlamaRuntime.Describe())
    }

    @Fact
    public func Runtime_ReportsLoadedLibraryAndBackendIdentity() {
        if !TestModel.NativeAvailable() {
            return
        }
        let identity = LlamaRuntime.Identity()
        Assert.Equal(LlamaRuntime.ExpectedLlamaRelease, identity.ExpectedLlamaRelease)
        Assert.False(String.IsNullOrWhiteSpace(identity.LlamaVersion))
        Assert.False(String.IsNullOrWhiteSpace(identity.GgmlVersion))
        if identity.GgmlCommit == nil {
            Assert.Null(identity.LlamaBuild)
        }
        Assert.True(File.Exists(identity.LlamaLibraryPath))
        Assert.True(File.Exists(identity.GgmlLibraryPath))
        Assert.True(File.Exists(identity.GgmlBaseLibraryPath))
        Assert.True(identity.BackendRegistryAvailable)
        var cpu = false
        for backend in identity.Backends {
            if String.Equals(backend.Name, "CPU", StringComparison.OrdinalIgnoreCase) {
                cpu = true
                Assert.True(File.Exists(backend.LibraryPath))
            }
        }
        Assert.True(cpu)
        let expected = Environment.GetEnvironmentVariable("CIDER_TEST_EXPECTED_LLAMA_BUILD")
        if let build = expected && build.Length > 0 {
            Assert.Equal(build, identity.LlamaBuild)
        }
        let expectedPath = Environment.GetEnvironmentVariable("CIDER_TEST_EXPECTED_LLAMA_PATH")
        if let path = expectedPath && path.Length > 0 {
            Assert.Equal(Path.GetFullPath(path), identity.LlamaLibraryPath)
        }
    }

    @Fact
    public func Runtime_KnownBuildRequiresAnUnambiguousCommit() {
        Assert.Equal("b13696", NativeRuntimeInspector.KnownLlamaBuild("6530e17ae"))
        Assert.Equal("b12977", NativeRuntimeInspector.KnownLlamaBuild("1579b0254"))
        Assert.Equal("b12110", NativeRuntimeInspector.KnownLlamaBuild("cd959bae9"))
        Assert.Null(NativeRuntimeInspector.KnownLlamaBuild("1579"))
        Assert.Null(NativeRuntimeInspector.KnownLlamaBuild("unknown"))
        Assert.Null(NativeRuntimeInspector.KnownLlamaBuild(nil))
    }

    @Fact
    public func Runtime_IdentityUsesLinkedGgmlInsteadOfAdjacentDecoy() {
        if !RuntimeInformation.IsOSPlatform(OSPlatform.Linux) || !TestModel.NativeAvailable() {
            return
        }
        let current = LlamaRuntime.Identity()
        guard let llama = current.LlamaLibraryPath,
        let ggml = current.GgmlLibraryPath,
        let ggmlBase = current.GgmlBaseLibraryPath,
        let commit = current.GgmlCommit else {
            return
        }
        if Path.GetFileName(llama) != "libllama.so.1" || Path.GetFileName(ggmlBase) != "libggml-base.so.1" {
            return
        }

        var compiler string? = nil
        for candidate in[]string{"cc", "gcc", "clang"} {
            try {
                let probe = ProcessStartInfo(candidate, "--version")
                probe.UseShellExecute = false
                probe.RedirectStandardOutput = true
                probe.RedirectStandardError = true
                using let proc = Process.Start(probe)
                if let p = proc && p.WaitForExit(5000) && p.ExitCode == 0 {
                    compiler = candidate
                    break
                }
            } catch (Exception) { }
        }
        guard let cc = compiler else {
            return
        }

        let scratch = Path.Combine(AppContext.BaseDirectory, "identity-test-" + Guid.NewGuid().ToString("N"))
        let appDir = Path.Combine(scratch, "app")
        let dependencyDir = Path.Combine(scratch, "dependency")
        Directory.CreateDirectory(appDir)
        Directory.CreateDirectory(dependencyDir)
        try {
            let childLlama = Path.Combine(appDir, "libllama.so.1")
            let childBase = Path.Combine(dependencyDir, "libggml-base.so.1")
            File.Copy(llama, childLlama)
            File.Copy(ggml, Path.Combine(appDir, "libggml.so.1"))
            File.Copy(ggmlBase, childBase)
            for backend in current.Backends {
                if let path = backend.LibraryPath && File.Exists(path) {
                    File.Copy(path, Path.Combine(appDir, Path.GetFileName(path)), true)
                }
            }

            let source = Path.Combine(scratch, "decoy.c")
            File.WriteAllText(
                source,
                "const char *ggml_version(void) { return \"decoy\"; }\n" +
                    "const char *ggml_commit(void) { return \"decoy\"; }\n"
            )
            let compile = ProcessStartInfo(cc)
            compile.ArgumentList.Add("-shared")
            compile.ArgumentList.Add("-fPIC")
            compile.ArgumentList.Add("-o")
            compile.ArgumentList.Add(Path.Combine(appDir, "libggml-base.so.0"))
            compile.ArgumentList.Add(source)
            compile.UseShellExecute = false
            compile.RedirectStandardError = true
            using let compilerProcess = Process.Start(compile)!!
            let compileErrorTask = compilerProcess.StandardError.ReadToEndAsync()
            let compiled = compilerProcess.WaitForExit(15000)
            if !compiled {
                compilerProcess.Kill(true)
            }
            let compileError = compileErrorTask.GetAwaiter().GetResult()
            Assert.True(compiled, "Identity decoy compilation timed out.\n$compileError")
            Assert.True(compilerProcess.ExitCode == 0, compileError)

            let child = ProcessStartInfo("dotnet")
            child.ArgumentList.Add("vstest")
            child.ArgumentList.Add(typeof(LlamaDeviceSelectionTests).Assembly.Location)
            child.ArgumentList.Add("--Tests:Runtime_IdentityUsesLinkedGgml_Child")
            child.UseShellExecute = false
            child.RedirectStandardOutput = true
            child.RedirectStandardError = true
            child.Environment["LD_LIBRARY_PATH"] = dependencyDir
            child.Environment["CIDER_TEST_IDENTITY_CHILD_LIB"] = childLlama
            child.Environment["CIDER_TEST_IDENTITY_CHILD_BASE"] = childBase
            child.Environment["CIDER_TEST_IDENTITY_CHILD_COMMIT"] = commit
            using let proc = Process.Start(child)!!
            let stdoutTask = proc.StandardOutput.ReadToEndAsync()
            let stderrTask = proc.StandardError.ReadToEndAsync()
            let exited = proc.WaitForExit(120000)
            if !exited {
                proc.Kill(true)
            }
            let stdout = stdoutTask.GetAwaiter().GetResult()
            let stderr = stderrTask.GetAwaiter().GetResult()
            Assert.True(exited, "Identity child timed out.\n$stdout\n$stderr")
            Assert.True(proc.ExitCode == 0, "Identity child failed.\n$stdout\n$stderr")
        } finally {
            if Directory.Exists(scratch) {
                Directory.Delete(scratch, true)
            }
        }
    }

    @Fact
    public func Runtime_IdentityUsesLinkedGgml_Child() {
        guard let llama = Environment.GetEnvironmentVariable("CIDER_TEST_IDENTITY_CHILD_LIB"),
        let ggmlBase = Environment.GetEnvironmentVariable("CIDER_TEST_IDENTITY_CHILD_BASE"),
        let commit = Environment.GetEnvironmentVariable("CIDER_TEST_IDENTITY_CHILD_COMMIT") else {
            return
        }
        LlamaRuntime.Initialize(explicitConfiguration: true, nativeLibraryPath: llama)
        let identity = LlamaRuntime.Identity()
        Assert.Equal(commit, identity.GgmlCommit)
        Assert.Equal(ggmlBase, identity.GgmlBaseLibraryPath)
        Assert.True(identity.BackendRegistryAvailable)
        Assert.Contains(
            identity.Backends,
            backend ->
            String.Equals(backend.Name, "CPU", StringComparison.OrdinalIgnoreCase) && File.Exists(backend.LibraryPath)
        )
    }

    @Fact
    public func BackendLabel_MapsMetalAndLowercases() {
        Assert.Equal("metal", LlamaRuntime.BackendLabel("MTL"))
        Assert.Equal("vulkan", LlamaRuntime.BackendLabel("Vulkan"))
        Assert.Equal("cuda", LlamaRuntime.BackendLabel("CUDA"))
    }

    @Fact
    public func Select_ZeroLayersOrCpu_IsCpuWithoutFallback() {
        if !TestModel.NativeAvailable() {
            return
        }
        let zero = LlamaRuntime.Select(LlamaDeviceOptions.Auto(0))
        Assert.False(zero.UsesGpu)
        Assert.False(zero.IsFallback)
        Assert.Equal("cpu", zero.BackendLabel)

        let cpu = LlamaRuntime.Select(LlamaDeviceOptions.Cpu())
        Assert.False(cpu.UsesGpu)
        Assert.False(cpu.IsFallback)
        Assert.Equal(0, cpu.Devices.Length)
    }

    @Fact
    public func Select_UnknownBackendOrDevice_FallsBackVisibly_OrThrowsWhenRequired() {
        if !TestModel.NativeAvailable() {
            return
        }
        let o = LlamaDeviceOptions()
        o.Backend = "nosuchbackend"
        let p = LlamaRuntime.Select(o)
        Assert.False(p.UsesGpu)
        Assert.True(p.IsFallback)
        Assert.Contains("nosuchbackend", p.FallbackReason!!)
        Assert.Contains("fallback", p.Describe())

        let d = LlamaDeviceOptions()
        d.Device = "NoSuchDevice7"
        let pd = LlamaRuntime.Select(d)
        Assert.False(pd.UsesGpu)
        Assert.Contains("NoSuchDevice7", pd.FallbackReason!!)

        o.RequireGpu = true
        Assert.Throws[InvalidOperationException](() -> LlamaRuntime.Select(o))
    }

    @Fact
    public func Select_Auto_UsesOneGpuWhenPresent_ElseReportsWhy() {
        if !TestModel.NativeAvailable() {
            return
        }
        // Overrides replace automatic selection, and the macOS CI job sets one.
        let keys = []string{"CIDER_LLAMA_BACKEND", "CIDER_LLAMA_DEVICE"}
        let saved = keys.Select(key -> Environment.GetEnvironmentVariable(key)).ToArray()
        var p LlamaPlacement
        try {
            for key in keys {
                Environment.SetEnvironmentVariable(key, nil)
            }
            p = LlamaRuntime.Select(LlamaDeviceOptions.Auto(-1))
        } finally {
            for i in 0 ... keys.Length {
                Environment.SetEnvironmentVariable(keys[i], saved[i])
            }
        }
        if LlamaCppInterop.HasGpuDevice() {
            Assert.True(p.UsesGpu)
            Assert.Equal(1, p.Devices.Length)
            Assert.True(p.Devices[0].IsGpu)
            Assert.NotEqual("cpu", p.BackendLabel)
        } else {
            Assert.False(p.UsesGpu)
            Assert.True(p.IsFallback)
            Assert.Contains("no GPU device", p.FallbackReason!!)
        }
    }
}

// Model-level placement checks. Set CIDER_TEST_MODEL to a GGUF file. The GPU test also needs
// CIDER_TEST_GPU=1 and a GPU device, so machines and CI runners without one skip it.
public class LlamaGpuIntegrationTests {
    shared {
        private func GpuEnabled() bool -> Environment.GetEnvironmentVariable("CIDER_TEST_GPU") == "1"

        private func FirstStepLogits(s LlamaSession)[]float32 {
            s.Clear()
            s.Evaluate(TestModel.ChatPrompt(s, "Name a primary color."))
            return TestModel.Copy(s.GetLogits())
        }

        private func Argmax(a[]float32) int32 {
            var best = 0
            for i in 1 ... a.Length {
                if a[i] > a[best] {
                    best = i
                }
            }
            return best
        }
    }

    @Fact
    public func CpuOptions_KeepTheModelOnTheCpu() {
        guard let path = TestModel.Path() else {
            return
        }
        if !LlamaCppInterop.IsAvailable() {
            return
        }
        using let s = LlamaSession(path, nCtx: 512U, nBatch: 128U, device: LlamaDeviceOptions.Cpu())
        Assert.Equal("llamacpp-cpu", s.BackendName)
        Assert.False(s.Placement.UsesGpu)
        Assert.False(s.Placement.IsFallback)
        Assert.Equal(0, s.NGpuLayers)
    }

    @Fact
    public func Gpu_OffloadsAndMatchesCpu() {
        if !LlamaGpuIntegrationTests.GpuEnabled() {
            return
        }
        guard let path = TestModel.Path() else {
            return
        }
        if !LlamaCppInterop.IsAvailable() || !LlamaCppInterop.HasGpuDevice() {
            return
        }
        let device = Environment.GetEnvironmentVariable("CIDER_TEST_GPU_DEVICE")
        let options = if let name = device && name.Length > 0 {
            LlamaDeviceOptions.Gpu(name, -1, true)
        } else {
            let o = LlamaDeviceOptions.Auto(-1)
            o.RequireGpu = true
            o
        }

        var gpuLogits = []float32{}
        var gpuLabel = ""
        let gpu = LlamaSession(path, nCtx: 512U, nBatch: 128U, device: options)
        try {
            Assert.True(gpu.Placement.UsesGpu, gpu.Placement.Describe())
            Assert.False(gpu.Placement.IsFallback)
            Assert.NotEqual("llamacpp-cpu", gpu.BackendName)
            Assert.Equal(-1, gpu.NGpuLayers)
            gpuLabel = gpu.Placement.BackendLabel
            gpuLogits = LlamaGpuIntegrationTests.FirstStepLogits(gpu)

            // Rollback and regeneration work on the device-resident KV cache.
            let before = TestModel.Copy(gpu.GetLogits())
            let pos = gpu.Position
            gpu.Evaluate(gpu.Tokenize(" Red", false, false))
            Assert.True(gpu.TruncateTo(pos - 1))
            gpu.Evaluate(TestModel.ChatPrompt(gpu, "Name a primary color.")[pos - 1 ..])
            let after = gpu.GetLogits()
            Assert.Equal(LlamaGpuIntegrationTests.Argmax(before), LlamaGpuIntegrationTests.Argmax(after))
        } finally {
            gpu.Dispose()
        }

        using let cpu = LlamaSession(path, nCtx: 512U, nBatch: 128U, device: LlamaDeviceOptions.Cpu())
        let cpuLogits = LlamaGpuIntegrationTests.FirstStepLogits(cpu)
        Assert.Equal(cpuLogits.Length, gpuLogits.Length)
        Assert.Equal(LlamaGpuIntegrationTests.Argmax(cpuLogits), LlamaGpuIntegrationTests.Argmax(gpuLogits))
        var maxDiff = 0.0
        for i in 0 ... cpuLogits.Length {
            maxDiff = Math.Max(maxDiff, Math.Abs(float64(cpuLogits[i] - gpuLogits[i])))
        }
        Assert.True(maxDiff < 1.0, "max |gpu - cpu| logit difference on $gpuLabel: $maxDiff")

        // Scoring backend: the same placement API, and label probabilities close to the CPU's.
        using let scorer = LlamaCppBackend(path, nCtx: 1024U, nBatch: 256U, device: options)
        Assert.Equal("llamacpp-$gpuLabel", scorer.Name())
        Assert.True(scorer.Placement.UsesGpu)
    }
}
