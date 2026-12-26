package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import Xunit

// LlamaContextOptions without a model (#87, ADR-0028).
public class LlamaContextOptionsTests {
    @Fact
    public func DraftAndOffloadPaths_AreExplicitAndCloned() {
        let options = LlamaContextOptions()
        options.DFlashModelPath = "relative.gguf"
        Assert.Throws[ArgumentException](() -> options.Validate())
        options.MaxDraftTokens = 7
        Assert.Throws[ArgumentException](() -> options.Validate())
        options.DFlashModelPath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "gemma3-random.gguf")
        options.MtpDraft = true
        Assert.Throws[ArgumentException](() -> options.Validate())
        options.MtpDraft = false
        options.KvOffloadDirectory = "relative"
        Assert.Throws[ArgumentException](() -> options.Validate())
        options.KvOffloadDirectory = Path.GetTempPath()
        let copy = options.Clone()
        Assert.Equal(options.DFlashModelPath, copy.DFlashModelPath)
        Assert.Equal(options.KvOffloadDirectory, copy.KvOffloadDirectory)
        if OperatingSystem.IsLinux() || OperatingSystem.IsMacOS() {
            copy.Validate()
            copy.KvOffloadDirectory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString())
            Assert.Throws[DirectoryNotFoundException](() -> copy.Validate())
        } else {
            Assert.Throws[PlatformNotSupportedException](() -> copy.Validate())
        }
    }

    @Fact
    public func DFlashSelector_FollowsPredecessorAndRejectsInvalidToken() {
        let rows = []float32{
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            0.0F,
            7.0F,
            4.0F,
            0.1F,
            0.9F,
            0.8F,
            0.2F,
            9.0F,
            6.0F,
            0.2F,
            0.8F,
            0.7F,
            0.3F
        }
        Assert.Equal[int32]([]int32{4, 9}, LlamaDFlashDrafter.Select(rows, 2, 6, 2, 10))
        rows[12] = Single.NaN
        Assert.Throws[InvalidOperationException](() -> LlamaDFlashDrafter.Select(rows, 2, 6, 2, 10))
    }

    @Fact
    public func Defaults_AreLibllamaDefaults() {
        let o = LlamaContextOptions()
        Assert.Equal(LlamaCacheType.F16, o.CacheTypeK)
        Assert.Equal(LlamaCacheType.F16, o.CacheTypeV)
        Assert.Equal(LlamaFlashAttention.Auto, o.FlashAttention)
        Assert.True(o.SwaFull)
        o.Validate()
    }

    @Fact
    public func QuantizedVCache_WithoutFlashAttention_IsRejectedEarly() {
        let o = LlamaContextOptions.Quantized(LlamaCacheType.Q4_0)
        o.FlashAttention = LlamaFlashAttention.Disabled
        let ex = Assert.Throws[ArgumentException](() -> o.Validate())
        Assert.Equal("CacheTypeV", ex.ParamName)
        Assert.Contains("flash attention", ex.Message)

        // Before the model path is even resolved.
        Assert.Throws[ArgumentException](() -> LlamaSession("/nonexistent/model.gguf", context: o))
        Assert.Null(LlamaSession.TryCreate("/nonexistent/model.gguf", context: o))

        // A quantized K cache alone, or Auto with a quantized V cache, is accepted.
        let k = LlamaContextOptions()
        k.CacheTypeK = LlamaCacheType.Q8_0
        k.FlashAttention = LlamaFlashAttention.Disabled
        k.Validate()
        let auto = LlamaContextOptions.Quantized(LlamaCacheType.Q8_0)
        auto.FlashAttention = LlamaFlashAttention.Auto
        auto.Validate()
    }

    @Fact
    public func UnknownCacheType_IsRejected() {
        let o = LlamaContextOptions()
        o.CacheTypeK = LlamaCacheType(12)
        Assert.Equal("CacheTypeK", Assert.Throws[ArgumentException](() -> o.Validate()).ParamName)
    }

    @Fact
    public func ApplyTo_SetsTheContextParameters() {
        let o = LlamaContextOptions()
        o.CacheTypeK = LlamaCacheType.Q4_0
        o.CacheTypeV = LlamaCacheType.Q8_0
        o.FlashAttention = LlamaFlashAttention.Enabled
        o.SwaFull = false
        var p = LlamaContextParams()
        p.n_ctx = 32768U
        p.n_batch = 64U
        p.swa_full = uint8(1)
        let applied = o.ApplyTo(p)
        Assert.Equal(2, applied.type_k)
        Assert.Equal(8, applied.type_v)
        Assert.Equal(1, applied.flash_attn_type)
        Assert.Equal(uint8(0), applied.swa_full)
        Assert.Equal(32768U, applied.n_ctx)
        Assert.Equal(
            "n_ctx 32768, n_batch 64, K q4_0, V q8_0, flash attention on, SWA cache window-sized",
            LlamaContextOptions.Describe(applied)
        )

        let defaults = LlamaContextOptions().ApplyTo(p)
        Assert.Equal(1, defaults.type_k)
        Assert.Equal(1, defaults.type_v)
        Assert.Equal(-1, defaults.flash_attn_type)
        Assert.Equal(uint8(1), defaults.swa_full)
    }

    @Fact
    public func Settings_ResolveFlashAttentionForAQuantizedVCache() {
        let auto = LlamaContextSettings(
            8192,
            64,
            LlamaCacheType.Q4_0,
            LlamaCacheType.Q4_0,
            LlamaFlashAttention.Auto,
            true,
            true
        )
        Assert.Equal(LlamaFlashAttention.Enabled, auto.FlashAttentionResolved)
        Assert.False(auto.WindowSizedSwaCache)
        Assert.Equal(
            "n_ctx 8192, n_batch 64, K q4_0, V q4_0, flash attention on (auto, required by the quantized V cache)",
            auto.Describe()
        )

        let f16 = LlamaContextSettings(
            4096,
            512,
            LlamaCacheType.F16,
            LlamaCacheType.F16,
            LlamaFlashAttention.Auto,
            false,
            true
        )
        Assert.Equal(LlamaFlashAttention.Auto, f16.FlashAttentionResolved)
        Assert.True(f16.WindowSizedSwaCache)
        Assert.Equal(
            "n_ctx 4096, n_batch 512, K f16, V f16, flash attention auto, SWA cache window-sized",
            f16.Describe()
        )

        // No SWA layers: SwaFull has no effect.
        let plain = LlamaContextSettings(
            4096,
            512,
            LlamaCacheType.F16,
            LlamaCacheType.F16,
            LlamaFlashAttention.Disabled,
            false,
            false
        )
        Assert.False(plain.WindowSizedSwaCache)

        // libllama runs Grok without flash attention, whatever was asked.
        let grok = LlamaContextSettings(
            4096,
            512,
            LlamaCacheType.F16,
            LlamaCacheType.F16,
            LlamaFlashAttention.Enabled,
            true,
            false,
            LlamaContextSettings.ModelForcesFlashAttentionOff("grok")
        )
        Assert.Equal(LlamaFlashAttention.Enabled, grok.FlashAttention)
        Assert.Equal(LlamaFlashAttention.Disabled, grok.FlashAttentionResolved)
        Assert.Equal(
            "n_ctx 4096, n_batch 512, K f16, V f16, flash attention off (not supported by the model)",
            grok.Describe()
        )
        Assert.False(LlamaContextSettings.ModelForcesFlashAttentionOff("gemma3"))
        Assert.False(LlamaContextSettings.ModelForcesFlashAttentionOff(nil))
    }

    // Callers compiled before the context options bind to these signatures.
    @Fact
    public func Session_KeepsTheSignaturesBeforeTheContextOptions() {
        let types = []Type{
            typeof(string),
            typeof(int32),
            typeof(uint32),
            typeof(uint32),
            typeof(int32),
            typeof(string),
            typeof(LlamaDeviceOptions),
            typeof(int32),
            typeof(bool),
            typeof(ICiderLogger)
        }
        Assert.NotNull(typeof(LlamaSession).GetConstructor(types))
        let tryCreate = typeof(LlamaSession).GetMethod("TryCreate", types)
        Assert.NotNull(tryCreate)
        Assert.Null(
            tryCreate!!.Invoke(nil, []object? {"/nonexistent/model.gguf", -1, 4096U, 512U, 0, nil, nil, 0, false, nil})
        )
    }
}

// Sessions with context options on a model. The fixture tests run on the committed random-weight models
// (sliding-window attention, see Fixtures/README.md); the hybrid tests need CIDER_TEST_HYBRID_MODEL.
@Collection("LlamaFixtureModels")
public class LlamaContextOptionsIntegrationTests {
    shared {
        private func FixturePath(name string = "inkling2-random.gguf") string? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            let fixture = Path.Combine(AppContext.BaseDirectory, "Fixtures", name)
            return if File.Exists(fixture) {
                fixture
            } else {
                nil
            }
        }

        private func HybridPath() string? {
            let path = Environment.GetEnvironmentVariable("CIDER_TEST_HYBRID_MODEL")
            if let p = path && p.Length > 0 && File.Exists(p) && LlamaCppInterop.IsAvailable() {
                return p
            }
            return nil
        }

        private func Tokens(vocab int32, n int32, seed int32)[]int32 {
            let tokens = [n]int32
            var x = uint32(seed) * 2654435761U + 1U
            for i in 0 ... n {
                x = x * 1664525U + 1013904223U
                tokens[i] = int32((x >> 8) % uint32(vocab))
            }
            return tokens
        }

        private func MaxDiff(a[]float32, b[]float32) float64 {
            var d = 0.0
            for i in 0 ... a.Length {
                d = Math.Max(d, Math.Abs(float64(a[i] - b[i])))
            }
            return d
        }

        private func Range(a[]float32) float64 {
            var lo = a[0]
            var hi = a[0]
            for x in a {
                lo = Math.Min(lo, x)
                hi = Math.Max(hi, x)
            }
            return float64(hi - lo)
        }

        // Prefill, capture full and partial state, then check both restores repeat the next decode exactly.
        private func AssertExactRestores(s LlamaSession, prompt[]int32)(int64, []float32) {
            let n = prompt.Length
            s.Clear()
            s.Evaluate(prompt[.. (n - 1)])
            let partial = s.CaptureState(SequenceStatePart.PartialOnly)
            let full = s.CaptureState(SequenceStatePart.Full)
            s.Evaluate([]int32{prompt[n - 1]})
            let reference = TestModel.Copy(s.GetLogits())
            s.Evaluate(prompt[.. 16])
            for state in[]SequenceState{partial, partial, full} {
                s.RestoreState(state)
                s.Evaluate([]int32{prompt[n - 1]})
                Assert.True(
                    reference.AsSpan().SequenceEqual(s.GetLogits().AsSpan()),
                    "logits after a ${state.Part} restore differ (${s.ContextSettings})"
                )
            }
            return (full.SizeBytes, reference)
        }
    }

    @Fact
    public func QuantizedCache_DecodesCloseToF16_AndRestoresExactly() {
        guard let path = LlamaContextOptionsIntegrationTests.FixturePath() else {
            return
        }
        using let f16 = LlamaSession(path, nCtx: 2048U, nBatch: 64U, nThreads: TestModel.Threads())
        using let q = LlamaSession(
            path,
            nCtx: 2048U,
            nBatch: 64U,
            nThreads: TestModel.Threads(),
            context: LlamaContextOptions.Quantized(LlamaCacheType.Q8_0)
        )
        Assert.Equal(LlamaCacheType.Q8_0, q.ContextSettings.CacheTypeK)
        Assert.Equal(LlamaCacheType.Q8_0, q.ContextSettings.CacheTypeV)
        Assert.Equal(LlamaFlashAttention.Enabled, q.ContextSettings.FlashAttentionResolved)
        Assert.Equal(LlamaFlashAttention.Auto, f16.ContextSettings.FlashAttention)
        Assert.Equal(LlamaCacheType.F16, f16.ContextSettings.CacheTypeV)

        // libllama clamps n_batch to n_ctx; the settings report the clamped size.
        using let small = LlamaSession(path, nCtx: 256U, nBatch: 512U, nThreads: TestModel.Threads())
        Assert.Equal(256, small.ContextSettings.BatchSize)
        Assert.StartsWith("n_ctx 256, n_batch 256,", small.ContextSettings.Describe())
        small.Evaluate(LlamaContextOptionsIntegrationTests.Tokens(small.VocabSize, 256, 3))
        Assert.Equal(256, small.Position)

        let prompt = LlamaContextOptionsIntegrationTests.Tokens(q.VocabSize, 300, 5)
        let (fullF16, logitsF16) = LlamaContextOptionsIntegrationTests.AssertExactRestores(f16, prompt)
        let (fullQ, logitsQ) = LlamaContextOptionsIntegrationTests.AssertExactRestores(q, prompt)
        let diff = LlamaContextOptionsIntegrationTests.MaxDiff(logitsF16, logitsQ)
        let span = LlamaContextOptionsIntegrationTests.Range(logitsF16)
        Assert.True(diff < 0.05 * span, "q8_0 vs f16 max logit difference $diff (range $span)")
        Assert.True(fullQ * 10L < fullF16 * 7L, "full snapshot: q8_0 $fullQ bytes, f16 $fullF16 bytes")
    }

    // gemma3 is pure attention, so only the window-sized cache stands in the way of truncation.
    @Fact
    public func WindowSizedSwaCache_RefusesTruncationsPastTheWindow() {
        guard let path = LlamaContextOptionsIntegrationTests.FixturePath("gemma3-random.gguf") else {
            return
        }
        using let full = LlamaSession(path, nCtx: 2048U, nBatch: 64U, nThreads: TestModel.Threads())
        Assert.True(full.HasSlidingWindowAttention)
        Assert.False(full.IsHybridOrRecurrent)
        Assert.True(full.SupportsTruncation)
        Assert.False(full.UsesPartialRollbackState)

        let options = LlamaContextOptions()
        options.SwaFull = false
        using let s = LlamaSession(path, nCtx: 2048U, nBatch: 64U, nThreads: TestModel.Threads(), context: options)
        Assert.True(s.ContextSettings.WindowSizedSwaCache)
        Assert.False(s.SupportsTruncation)
        Assert.True(s.UsesPartialRollbackState)

        // Far longer than the window-sized cache (n_swa + n_ubatch, padded to 256 cells).
        let prompt = LlamaContextOptionsIntegrationTests.Tokens(s.VocabSize, 900, 9)
        for session in[]LlamaSession{full, s} {
            session.Evaluate(prompt)
        }
        Assert.False(s.TruncateTo(300), "the window before position 300 has been overwritten")
        Assert.Equal(900, s.Position)
        Assert.True(s.TruncateTo(890))
        Assert.Equal(890, s.Position)
        // The full-size cache truncates anywhere; both then decode the same next token.
        Assert.True(full.TruncateTo(890))
        s.Evaluate([]int32{prompt[890]})
        full.Evaluate([]int32{prompt[890]})
        let diff = LlamaContextOptionsIntegrationTests.MaxDiff(full.GetLogits(), s.GetLogits())
        Assert.True(diff < 1e-3, "window-sized vs full-size SWA cache after a truncation: $diff")
        Assert.True(full.TruncateTo(300))
        Assert.True(s.TruncateTo(0))

        // State copies of the window-sized cache restore exactly.
        LlamaContextOptionsIntegrationTests.AssertExactRestores(s, prompt)
    }

    // inkling2 is hybrid (its rollbacks were partial before); gemma3 is pure attention with SWA.
    @Theory
    @InlineData("inkling2-random.gguf")
    @InlineData("gemma3-random.gguf")
    public func WindowSizedSwaCache_GeneratorRollsBackWithPartialState(fixture string) {
        guard let path = LlamaContextOptionsIntegrationTests.FixturePath(fixture) else {
            return
        }
        let options = LlamaContextOptions()
        options.SwaFull = false
        using let s = LlamaSession(path, nCtx: 2048U, nBatch: 64U, nThreads: TestModel.Threads(), context: options)
        Assert.True(s.ContextSettings.WindowSizedSwaCache)
        Assert.False(s.SupportsTruncation)
        let prompt = LlamaContextOptionsIntegrationTests.Tokens(s.VocabSize, 900, 9)

        // State copies restore exactly, and the generator rolls back with them.
        LlamaContextOptionsIntegrationTests.AssertExactRestores(s, prompt)

        let opts = GenerationOptions()
        opts.MaxTokens = 24
        opts.StopAtEndOfGeneration = false
        s.Clear()
        using let refSampler = s.CreateSampler(SamplingOptions.Greedy())
        let reference = TokenGenerator(s, refSampler).Run(
            prompt,
            opts,
            step -> {
                if step.OutputTokenCount == 4 {
                    step.Generator.Checkpoint()
                }
                StepAction.Continue
            }
        )
        s.Clear()
        using let sampler = s.CreateSampler(SamplingOptions.Greedy())
        var cp GenerationCheckpoint? = nil
        var rollbacks = 0
        let result = TokenGenerator(s, sampler).Run(
            prompt,
            opts,
            step -> {
                if step.OutputTokenCount == 4 && cp == nil {
                    cp = step.Generator.Checkpoint()
                    Assert.Equal(SequenceStatePart.PartialOnly, cp.State!!.Part)
                }
                if step.OutputTokenCount == 20 && rollbacks < 1 {
                    rollbacks = rollbacks + 1
                    return StepAction.RollbackTo(cp!!)
                }
                StepAction.Continue
            }
        )
        Assert.Equal(1, result.Rollbacks)
        Assert.Equal(reference.Tokens, result.Tokens)
    }

    @Fact
    public func Hybrid_QuantizedCache_DecodesCloseToF16_AndRestoresExactly() {
        guard let path = LlamaContextOptionsIntegrationTests.HybridPath() else {
            return
        }
        using let f16 = LlamaSession(path, nGpuLayers: 0, nCtx: 4096U, nBatch: 256U, nThreads: TestModel.Threads())
        using let q = LlamaSession(
            path,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            nThreads: TestModel.Threads(),
            context: LlamaContextOptions.Quantized(LlamaCacheType.Q4_0)
        )
        Assert.True(q.IsHybridOrRecurrent)
        let token = q.Tokenize(" context", false, false)[0]
        let prompt = TestModel.ChatPrompt(q, "Write one sentence about the sea.")
        let long = [1024 + prompt.Length]int32
        for i in 0 ... 1024 {
            long[i] = token
        }
        Array.Copy(prompt, 0, long, 1024, prompt.Length)

        let (fullF16, logitsF16) = LlamaContextOptionsIntegrationTests.AssertExactRestores(f16, long)
        let (fullQ, logitsQ) = LlamaContextOptionsIntegrationTests.AssertExactRestores(q, long)
        let diff = LlamaContextOptionsIntegrationTests.MaxDiff(logitsF16, logitsQ)
        let span = LlamaContextOptionsIntegrationTests.Range(logitsF16)
        Assert.True(diff < 0.1 * span, "q4_0 vs f16 max logit difference $diff (range $span)")
        Assert.True(fullQ < fullF16, "full snapshot: q4_0 $fullQ bytes, f16 $fullF16 bytes")
    }
}
