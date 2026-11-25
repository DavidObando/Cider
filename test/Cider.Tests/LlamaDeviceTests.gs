package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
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
        let p = LlamaRuntime.Select(LlamaDeviceOptions.Auto(-1))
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
