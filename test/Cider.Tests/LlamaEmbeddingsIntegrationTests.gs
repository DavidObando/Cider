package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Diagnostics
import System.IO
import System.Linq
import System.Text.Json
import System.Threading
import System.Threading.Tasks
import Xunit
import Xunit.Abstractions

// Model-gated native GGUF integration tests for Cider's embeddings API (issue #28, ADR-0007).
// Runs when CIDER_TEST_MODEL points to an existing local GGUF file (e.g. Qwen3-0.6B); skips cleanly in CI.
public class LlamaEmbeddingsIntegrationTests {
    private let output ITestOutputHelper

    public init(testOutput ITestOutputHelper) {
        output = testOutput
    }

    shared {
        private func ResolveModelPath() string? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            let p = Environment.GetEnvironmentVariable("CIDER_TEST_MODEL")
            if let path = p && path.Length > 0 && File.Exists(path) {
                return path
            }
            return nil
        }

        private func IsLowerHexSha256(value string) bool {
            if value.Length != 64 {
                return false
            }
            for i in 0 ... value.Length {
                let ch = value[i]
                let isDigit = ch >= '0' && ch <= '9'
                let isHex = ch >= 'a' && ch <= 'f'
                if !isDigit && !isHex {
                    return false
                }
            }
            return true
        }

        // Models for the multi-sequence checks: CIDER_TEST_MODEL (typically a causal decoder such as Qwen3) and
        // the optional CIDER_TEST_EMBEDDING_MODEL (typically a non-causal embedding model such as EmbeddingGemma).
        private func ResolveMultiSequenceModelPaths()[]string {
            if !LlamaCppInterop.IsAvailable() {
                return []string{}
            }
            let paths = System.Collections.Generic.List[string]()
            for name in[]string{"CIDER_TEST_MODEL", "CIDER_TEST_EMBEDDING_MODEL"} {
                let p = Environment.GetEnvironmentVariable(name)
                if let path = p && path.Length > 0 && File.Exists(path) && !paths.Contains(path) {
                    paths.Add(path)
                }
            }
            return paths.ToArray()
        }

        private func AssertAllFinite(vec[]float32) {
            for v in vec {
                Assert.True(Single.IsFinite(v), "Expected finite float32 embedding value, got $v")
            }
        }

        // Appends " the" (one token per word in the tested tokenizers) until the text has exactly target tokens.
        private func TextWithTokenCount(embedder LlamaEmbedder, prefix string, target int32, addSpecial bool) string {
            var text = prefix
            var count = embedder.CountTokens(text, addSpecial, false)
            while count < target {
                text = text + String.Concat(Enumerable.Repeat(" the", target - count))
                count = embedder.CountTokens(text, addSpecial, false)
            }
            if count != target {
                throw Xunit.Sdk.XunitException("Could not build a text of exactly $target tokens (got $count)")
            }
            return text
        }
    }

    @Fact
    public async func LlamaCppBackend_And_LlamaEmbedder_BatchEmbeddings_StableDimensionsProvenanceAndCosineSanity() {
        guard let modelPath = ResolveModelPath() else {
            output.WriteLine("Skipping native embeddings test: CIDER_TEST_MODEL is unset or missing.")
            return
        }

        let texts = []string{
            "Customer was charged twice on invoice #912 and requested an immediate refund for the duplicate billing charge.",
            "Please refund the duplicate credit card charge on my monthly billing invoice as soon as possible.",
            "Plant tomato seedlings in sunny, well-drained garden soil after the last spring frost and water the roots regularly.",
            "Jupiter is the largest gas giant planet in the solar system and orbits the sun beyond the asteroid belt."
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )
        using let embedder = LlamaEmbedder(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )

        Assert.False(backend.HasEmbeddingContextAllocated)
        Assert.True(backend.EmbeddingDimensions > 0)
        Assert.Equal(backend.EmbeddingDimensions, embedder.Dimensions)

        let batchFromBackend = backend.Embed(texts)
        let batchFromEmbedder = await embedder.EmbedAsync(texts)

        Assert.True(backend.HasEmbeddingContextAllocated)
        Assert.Equal(backend.EmbeddingDimensions, batchFromBackend.Dimensions)
        Assert.Equal(4, batchFromBackend.Embeddings.Length)
        Assert.True(batchFromBackend.PromptTokens > 0)
        Assert.True(IsLowerHexSha256(batchFromBackend.Provenance.ModelHash))
        Assert.Equal(backend.ModelHash, batchFromBackend.Provenance.ModelHash)
        Assert.Equal(batchFromBackend.Provenance.ModelHash, batchFromEmbedder.Provenance.ModelHash)
        Assert.True(batchFromBackend.Provenance.Normalized)
        Assert.Equal(batchFromBackend.Dimensions, batchFromBackend.Provenance.Dimensions)
        Assert.NotEqual(EmbeddingPooling.Auto, batchFromBackend.Provenance.Pooling)

        for i in 0 ... texts.Length {
            let v1 = batchFromBackend.Embeddings[i]
            let v2 = batchFromEmbedder.Embeddings[i]
            Assert.Equal(batchFromBackend.Dimensions, v1.Length)
            Assert.Equal(batchFromEmbedder.Dimensions, v2.Length)
            AssertAllFinite(v1)
            AssertAllFinite(v2)
            Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(v1) - 1.0), 0.0, 1e-4)
            Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(v2) - 1.0), 0.0, 1e-4)
            let parity = EmbeddingMath.CosineSimilarity(v1, v2)
            Assert.True(parity > 0.9999, "LlamaCppBackend vs LlamaEmbedder parity drift at index $i: cos=$parity")
        }

        // Cosine-similarity sanity test: billing/invoice pair > unrelated gardening & astronomy topics
        let simBilling = EmbeddingMath.CosineSimilarity(batchFromBackend.Embeddings[0], batchFromBackend.Embeddings[1])
        let simGarden = EmbeddingMath.CosineSimilarity(batchFromBackend.Embeddings[0], batchFromBackend.Embeddings[2])
        let simAstro = EmbeddingMath.CosineSimilarity(batchFromBackend.Embeddings[0], batchFromBackend.Embeddings[3])
        output.WriteLine(
            "Qwen3 embeddings (dims=${batchFromBackend.Dimensions}, pooling=${batchFromBackend.Provenance.Pooling}): sim(billing,billing)=$simBilling, sim(billing,garden)=$simGarden, sim(billing,astro)=$simAstro"
        )
        Assert.True(
            simBilling > simGarden,
            "Expected related billing similarity ($simBilling) > unrelated gardening similarity ($simGarden)"
        )
        Assert.True(
            simBilling > simAstro,
            "Expected related billing similarity ($simBilling) > unrelated astronomy similarity ($simAstro)"
        )

        // Unnormalized option returns raw pooled vectors whose L2 norm differs from 1.0
        let rawOpts = EmbeddingOptions()
        rawOpts.Normalize = false
        let rawBatch = backend.Embed([]string{texts[0]}, rawOpts)
        Assert.False(rawBatch.Provenance.Normalized)
        AssertAllFinite(rawBatch.Embeddings[0])
        Assert.True(Math.Abs(EmbeddingMath.L2Norm(rawBatch.Embeddings[0]) - 1.0) > 1e-2)
    }

    @Fact
    public func LlamaCppBackend_MeanAndLastPooling_SwitchCleanlyAndAreDeterministic() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )

        let sample = []string{"Customer requested a refund for duplicate invoice charge #912."}

        let meanOpts = EmbeddingOptions()
        meanOpts.Pooling = EmbeddingPooling.Mean
        let lastOpts = EmbeddingOptions()
        lastOpts.Pooling = EmbeddingPooling.Last

        let mean1 = backend.Embed(sample, meanOpts)
        let last1 = backend.Embed(sample, lastOpts)
        let mean2 = backend.Embed(sample, meanOpts)
        let last2 = backend.Embed(sample, lastOpts)

        Assert.Equal(EmbeddingPooling.Mean, mean1.Provenance.Pooling)
        Assert.Equal(EmbeddingPooling.Last, last1.Provenance.Pooling)
        Assert.Equal(EmbeddingPooling.Mean, mean2.Provenance.Pooling)
        Assert.Equal(EmbeddingPooling.Last, last2.Provenance.Pooling)

        let meanRepeat = EmbeddingMath.CosineSimilarity(mean1.Embeddings[0], mean2.Embeddings[0])
        let lastRepeat = EmbeddingMath.CosineSimilarity(last1.Embeddings[0], last2.Embeddings[0])
        let crossMode = EmbeddingMath.CosineSimilarity(mean1.Embeddings[0], last1.Embeddings[0])
        output.WriteLine("Pooling repeatability: mean=$meanRepeat, last=$lastRepeat, cross(mean,last)=$crossMode")

        Assert.True(meanRepeat > 0.99999, "Mean pooling was not reproducible (cos=$meanRepeat)")
        Assert.True(lastRepeat > 0.99999, "Last pooling was not reproducible (cos=$lastRepeat)")
        Assert.True(
            crossMode < 0.999,
            "Expected Mean and Last pooling to produce distinct representations (cos=$crossMode)"
        )
    }

    @Fact
    public func LlamaCppBackend_Embed_DoesNotDisturbStateFirstV1DecisionPrefixCache() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        let sharedState = "Support ticket #912: Customer Jane Doe reports she was billed twice on April 14 for invoice INV-4410 ($49.00 each). She wants the duplicate charge refunded immediately and confirmation sent to her billing email."
        let fixedNonce = "0123456789abcdef"

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 2048U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            enableCrossRequestPrefixCache: true,
            maxConcurrency: 1,
            explicitConfiguration: true
        )
        let client = DecisionClient(backend, "local-qwen", explicitConfiguration: true)

        let req1 = DecisionRequest.Create(
            "local-qwen",
            sharedState,
            NamedQuestion(
                "dept",
                Question.Choice(
                    "Which team should handle this ticket?",
                    ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                    ChoiceOption("technical", "API outages and bugs")
                )
            )
        )
        req1.Options.Policy = PromptPolicy.StateFirstV1
        req1.Options.FenceNonce = fixedNonce
        req1.Options.IncludeRawLogits = true
        req1.Options.MinLabelMass = 0.0

        // 1. Warm the StateFirstV1 decision prefix on the decision context slot
        let baseline = client.Decide(req1)
        let residentAfterWarm = backend.ResidentTokenCount
        Assert.True(residentAfterWarm > 0, "Expected warm resident prefix tokens on decision slot")
        Assert.False(backend.HasEmbeddingContextAllocated)

        // 2. Run a batch of embeddings on the exact same LlamaCppBackend instance
        let embResult = backend.Embed(
            []string{
                "Invoice duplicate billing charge refund",
                "Server outage 500 error in production",
                "Tomato gardening tips for spring"
            }
        )
        Assert.True(backend.HasEmbeddingContextAllocated)
        Assert.Equal(3, embResult.Embeddings.Length)
        Assert.Equal(residentAfterWarm, backend.ResidentTokenCount)

        // 3. Follow-up StateFirstV1 decision with a DIFFERENT question over the exact same state
        let req2 = DecisionRequest.Create(
            "local-qwen",
            sharedState,
            NamedQuestion("refund", Question.Noul("Is the customer asking for a refund?"))
        )
        req2.Options.Policy = PromptPolicy.StateFirstV1
        req2.Options.FenceNonce = fixedNonce
        req2.Options.MinLabelMass = 0.0

        let followUp = client.Decide(req2)
        output.WriteLine(
            "Prefix isolation: resident=$residentAfterWarm, evalAfterEmbed=${backend.LastPrefixTokensEvaluated}, reusedAfterEmbed=${backend.LastPrefixTokensReused}, cached=${followUp.Usage.CachedTokens}"
        )
        Assert.Equal(0, backend.LastPrefixTokensEvaluated)
        Assert.Equal(residentAfterWarm, backend.LastPrefixTokensReused)
        Assert.True(followUp.Usage.CachedTokens >= residentAfterWarm)

        // 4. Re-running req1 reproduces exact baseline answer, probabilities, and raw logits
        let replay = client.Decide(req1)
        Assert.Equal(0, backend.LastPrefixTokensEvaluated)
        let baseAns = baseline.GetAnswer("dept")!!
        let replayAns = replay.GetAnswer("dept")!!
        Assert.Equal(baseAns.SelectedChoice, replayAns.SelectedChoice)
        Assert.InRange(Math.Abs(baseAns.Confidence - replayAns.Confidence), 0.0, 1e-4)
        Assert.InRange(Math.Abs(baseAns.LabelMass - replayAns.LabelMass), 0.0, 1e-4)
        if let baseRaw = baseAns.RawLogits, let replayRaw = replayAns.RawLogits {
            for kv in baseRaw {
                let diff = Math.Abs(kv.Value - replayRaw[kv.Key])
                Assert.True(diff < 1e-3, "Raw logit drift after Embed for ${kv.Key}: diff=$diff")
            }
        }
    }

    @Fact
    public func LlamaEmbedder_ContextOverflowAndChunkedCausalDecode_WorkCleanly() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        using let embedder = LlamaEmbedder(
            modelPath,
            nGpuLayers: 0,
            nCtx: 256U,
            nBatch: 64U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )

        let ctxWindow = embedder.ContextWindowTokens
        Assert.True(ctxWindow >= 128, "Expected valid context window, got $ctxWindow")

        // > nBatch=64 and <= ctxWindow: exercises chunked causal mean pooling cleanly
        let mediumText = String.Join(" ", Enumerable.Repeat("billing-invoice-refund", 24))
        let medTokCount = embedder.CountTokens(mediumText)
        Assert.True(medTokCount > 64 && medTokCount <= ctxWindow, "Expected 65..$ctxWindow tokens, got $medTokCount")
        let chunkedRes = embedder.Embed([]string{mediumText})
        Assert.Equal(embedder.Dimensions, chunkedRes.Dimensions)
        AssertAllFinite(chunkedRes.Embeddings[0])
        Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(chunkedRes.Embeddings[0]) - 1.0), 0.0, 1e-4)
        Assert.Equal(medTokCount, chunkedRes.PromptTokens)
        Assert.Equal(EmbeddingRowTokens(medTokCount, medTokCount), chunkedRes.RowTokens!![0])
        Assert.True(chunkedRes.NativeEvaluations > 1, "Expected a chunked decode, got ${chunkedRes.NativeEvaluations}")

        // Chunked causal CLS pooling submits every chunk, so the reported effective tokens were all evaluated.
        let clsOpts = EmbeddingOptions()
        clsOpts.Pooling = EmbeddingPooling.Cls
        let clsRes = embedder.Embed([]string{mediumText}, clsOpts)
        AssertAllFinite(clsRes.Embeddings[0])
        Assert.Equal(medTokCount, clsRes.PromptTokens)
        Assert.Equal(EmbeddingRowTokens(medTokCount, medTokCount), clsRes.RowTokens!![0])
        Assert.Equal(chunkedRes.NativeEvaluations, clsRes.NativeEvaluations)

        // > ctxWindow tokens: rejected with StateTooLargeException by default, succeeds with TruncateToContext=true
        let longText = String.Join(" ", Enumerable.Repeat("billing-invoice-refund-entry", ctxWindow))
        Assert.True(embedder.CountTokens(longText) > ctxWindow)
        Assert.Throws[StateTooLargeException](() -> embedder.Embed([]string{longText}))

        let truncOpts = EmbeddingOptions()
        truncOpts.TruncateToContext = true
        let truncRes = embedder.Embed([]string{longText}, truncOpts)
        Assert.Equal(ctxWindow, truncRes.PromptTokens)
        Assert.Equal(embedder.CountTokens(longText), truncRes.RowTokens!![0].OriginalTokens)
        Assert.Equal(ctxWindow, truncRes.RowTokens!![0].EffectiveTokens)
        Assert.True(truncRes.RowTokens!![0].Truncated)
        AssertAllFinite(truncRes.Embeddings[0])
        Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(truncRes.Embeddings[0]) - 1.0), 0.0, 1e-4)
    }

    @Fact
    public func LlamaEmbedder_MultiSequenceCapacity_IsCappedByBatchSize() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        // llama.cpp reserves one output per sequence and asserts that n_seq_max fits the output budget (n_batch),
        // so a sequence limit above n_batch must be capped instead of aborting the process.
        using let embedder = LlamaEmbedder(
            modelPath,
            nGpuLayers: 0,
            nCtx: 256U,
            nBatch: 32U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )
        let texts = []string{
            "refund invoice",
            "reset the router",
            "plant tomatoes",
            "largest planet",
            "quarterly report"
        }
        let opts = EmbeddingOptions()
        opts.MaxSequencesPerBatch = EmbeddingOptions.MaxSequencesPerBatchLimit
        let first = embedder.Embed(texts, opts)
        let capacity = embedder.ContextSequenceCapacity
        if embedder.SupportsMultiSequenceEvaluation {
            Assert.InRange(capacity, 2, 32)
            Assert.True(first.NativeEvaluations < texts.Length)
        }
        let second = embedder.Embed(texts, opts)
        Assert.Equal(capacity, embedder.ContextSequenceCapacity)
        Assert.Equal(first.NativeEvaluations, second.NativeEvaluations)
        for i in 0 ... texts.Length {
            Assert.Equal(
                EmbeddingRowTokens(embedder.CountTokens(texts[i]), embedder.CountTokens(texts[i])),
                second.RowTokens!![i]
            )
            Assert.True(EmbeddingMath.CosineSimilarity(first.Embeddings[i], second.Embeddings[i]) > 0.99999)
        }
    }

    @Fact
    public async func LlamaCppBackend_EmbedAsync_CancellationAbortsCleanlyAndRecovers() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )

        let baselineText = "Customer requested a refund on invoice #912 for a duplicate charge."
        let baseline = backend.Embed([]string{baselineText})

        let longText = String.Join(" ", Enumerable.Repeat("invoice billing refund duplicate charge check", 40))
        using let cts = CancellationTokenSource()
        var triggered = 0
        backend.SetEmbeddingAbortCallbackPoll(
            () -> {
                if Interlocked.Exchange(ref triggered, 1) == 0 {
                    cts.Cancel()
                }
            }
        )

        try {
            await Assert.ThrowsAnyAsync[OperationCanceledException](
                () -> backend.EmbedAsync([]string{longText}, nil, cts.Token)
            )
        } finally {
            backend.SetEmbeddingAbortCallbackPoll(nil)
        }

        Assert.True(backend.EmbeddingNativeAbortCount > 0 || triggered == 1)

        // Subsequent Embed call recovers cleanly and reproduces exact baseline vector
        let recovered = backend.Embed([]string{baselineText})
        AssertAllFinite(recovered.Embeddings[0])
        let sim = EmbeddingMath.CosineSimilarity(baseline.Embeddings[0], recovered.Embeddings[0])
        output.WriteLine("Post-cancellation embedding recovery cosine similarity: $sim")
        Assert.True(sim > 0.99999, "Post-cancellation embedding drifted from baseline (cos=$sim)")
    }

    @Fact
    public async func SystemOneServer_PostV1Embeddings_WithRealLlamaCppBackend() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )
        let client = DecisionClient(backend, "qwen3-0.6b", explicitConfiguration: true)
        using let server = SystemOneServer(client, "qwen3-0.6b")

        let resp = await server.HandleRawRequestAsync(
            "POST",
            "/v1/embeddings",
            nil,
            `{"model":"qwen3-0.6b","input":["Duplicate charge on billing invoice needs refund","Planting tomatoes in a vegetable garden"],"pooling":"mean","normalize":true}`
        )
        Assert.Equal(200, resp.StatusCode)
        using let doc = JsonDocument.Parse(resp.ResponseBody)
        let root = doc.RootElement
        Assert.Equal("list", root.GetProperty("object").GetString())
        Assert.Equal("qwen3-0.6b", root.GetProperty("model").GetString())
        Assert.Equal(2, root.GetProperty("data").GetArrayLength())
        Assert.Equal(backend.EmbeddingDimensions, root.GetProperty("data")[0].GetProperty("embedding").GetArrayLength())
        Assert.Equal(backend.ModelHash, root.GetProperty("provenance").GetProperty("model_hash").GetString())
        Assert.Equal("mean", root.GetProperty("provenance").GetProperty("pooling").GetString())
    }

    @Fact
    public async func LlamaCppBackend_ConcurrentDispose_AfterEmbeddingIsSafeAndIdempotent() {
        guard let modelPath = ResolveModelPath() else {
            return
        }

        let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 512U,
            nBatch: 256U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )
        let warmed = backend.Embed([]string{"warmup embedding before concurrent dispose"})
        Assert.True(backend.HasEmbeddingContextAllocated)
        Assert.Equal(backend.EmbeddingDimensions, warmed.Dimensions)

        let workerCount = 8
        using let barrier = Barrier(workerCount)
        let tasks = [workerCount]Task
        for i in 0 ... workerCount {
            tasks[i] = Task.Run(
                () -> {
                    barrier.SignalAndWait()
                    backend.Dispose()
                }
            )
        }
        await Task.WhenAll(tasks)
        backend.Dispose()

        Assert.Throws[ObjectDisposedException](() -> backend.Embed([]string{"after dispose"}))
    }

    // Issue #50: one request with MaxSequencesPerBatch > 1 returns ordered per-row token metadata, evaluates
    // several rows per native call, and stays numerically close to the one-row-per-call path.
    @Fact
    public async func LlamaEmbedder_ExpandedCapacity_LongRowsScaleAtFixedInputLimit() {
        let path = Environment.GetEnvironmentVariable("CIDER_TEST_EMBEDDING_MODEL")
        if path == nil || !File.Exists(path) || !LlamaCppInterop.IsAvailable() {
            output.WriteLine("Skipping expanded-capacity test: CIDER_TEST_EMBEDDING_MODEL unavailable.")
            return
        }
        let deviceName = Environment.GetEnvironmentVariable("CIDER_TEST_EMBEDDING_DEVICE") ?? "cpu"
        let device = if deviceName == "cpu" {
            LlamaDeviceOptions.ExplicitCpu()
        } else {
            LlamaDeviceOptions.ExplicitGpu(deviceName)
        }
        {
            using let capabilityProbe = LlamaEmbedder(
                path,
                LlamaEmbeddingCapacityOptions(){TotalTokens = 4096U},
                nCtx: 2048U,
                device: device,
                threads: 4,
                threadsBatch: 4
            )
            // Encoder-only runners allocate lazily. An empty request resolves allocation without evaluating rows.
            let probe = capabilityProbe.Embed([]string{})
            Assert.Equal(0, probe.NativeEvaluations)
            if probe.Capacity!!.ExpansionStatus == "unsupported-model" {
                let fallback = capabilityProbe.Embed(
                    []string{"refund the duplicate invoice", "plant tomatoes"},
                    EmbeddingOptions(){MaxSequencesPerBatch = 8}
                )
                Assert.Equal("unsupported-model", fallback.Capacity!!.ExpansionStatus)
                Assert.Equal(2048, fallback.Capacity!!.NativeContextTokens)
                Assert.Equal(2048, fallback.Capacity!!.PerInputTokens)
                Assert.Equal(4096, fallback.Capacity!!.RequestedTotalTokens)
                Assert.Equal(2, fallback.RowTokens!!.Length)
                output.WriteLine(
                    "Expansion workload skipped after verifying unsupported-model fallback: ${fallback.Capacity}"
                )
                return
            }
        }
        using let baseline = LlamaEmbedder(path, nCtx: 2048U, device: device, threads: 4, threadsBatch: 4)
        let texts = [8]string
        let topics = []string{
            "Refund a duplicate invoice charge to the customer.",
            "Plant tomato seedlings in spring after the last frost.",
            "Jupiter and Saturn orbit the sun beyond the asteroid belt.",
            "Restart the router and update firmware to restore networking.",
            "Quarterly revenue grew with sales in the northern region.",
            "Bake bread with yeast and flour until the crust is golden.",
            "Review the legal contract before signing the rental agreement.",
            "An orchestra plays symphonies with violins and woodwinds."
        }
        for i in 0 ... texts.Length {
            texts[i] = TextWithTokenCount(baseline, String.Join(" ", Enumerable.Repeat(topics[i], 40)), 900, true)
        }
        let packed = EmbeddingOptions(){MaxSequencesPerBatch = 8}
        let independent = baseline.Embed(texts)
        let legacy = baseline.Embed(texts, packed)
        Assert.Equal(8, independent.NativeEvaluations)
        Assert.Equal(4, legacy.NativeEvaluations)
        Assert.Equal(2048, legacy.Capacity!!.PerInputTokens)
        for total in[]uint32{4096U, 8192U} {
            using let expanded = LlamaEmbedder(
                path,
                LlamaEmbeddingCapacityOptions(){TotalTokens = total},
                nCtx: 2048U,
                device: device,
                threads: 4,
                threadsBatch: 4
            )
            Assert.Equal(2048, expanded.ContextWindowTokens)
            let warm = expanded.Embed(texts, packed)
            Assert.Equal("enabled", warm.Capacity!!.ExpansionStatus)
            Assert.Equal(int32(total), warm.Capacity!!.PackedTokenBudget)
            Assert.Equal(2048, warm.Capacity!!.PerInputTokens)
            Assert.Equal(total == 4096U ? 2 : 1, warm.NativeEvaluations)
            Assert.Equal(independent.Provenance, warm.Provenance)
            Assert.Equal(independent.RowTokens!!, warm.RowTokens!!)
            let defaultRows = expanded.Embed([]string{texts[0], texts[1]})
            Assert.Equal(2, defaultRows.NativeEvaluations)
            Assert.Equal(warm.RowTokens!![0], defaultRows.RowTokens!![0])
            let neighborsA = expanded.Embed([]string{texts[0], texts[1]}, packed)
            let neighborsB = expanded.Embed([]string{texts[7], texts[1]}, packed)
            let isolation = EmbeddingMath.CosineSimilarity(neighborsA.Embeddings[1], neighborsB.Embeddings[1])
            Assert.True(isolation > 0.995, "Row changed with its neighbor: cosine=$isolation")
            var minCos = 1.0
            for i in 0 ... texts.Length {
                minCos = Math.Min(minCos, EmbeddingMath.CosineSimilarity(independent.Embeddings[i], warm.Embeddings[i]))
            }
            // Shape-dependent accumulation differs; 0.995 is the existing CPU/quantization parity tolerance.
            Assert.True(minCos > 0.995, "Expanded vs independent min cosine=$minCos")
            var legacyMs = 0.0
            var expandedMs = 0.0
            baseline.Embed(texts, packed)
            for round in 0 ... 2 {
                for index in 0 ... 2 {
                    let useExpanded = (round + index) % 2 == 0
                    let timer = Stopwatch.StartNew()
                    let measured = if useExpanded {
                        expanded.Embed(texts, packed)
                    } else {
                        baseline.Embed(texts, packed)
                    }
                    timer.Stop()
                    Assert.Equal(useExpanded ? warm.NativeEvaluations : 4, measured.NativeEvaluations)
                    if useExpanded {
                        expandedMs = expandedMs + timer.Elapsed.TotalMilliseconds
                    } else {
                        legacyMs = legacyMs + timer.Elapsed.TotalMilliseconds
                    }
                }
            }
            output.WriteLine(
                "capacity requestedDevice=$deviceName resolvedPlacement=${expanded.Placement.Describe()} perInput=2048 rowTokens=900 rows=8 total=$total calls=${warm.NativeEvaluations} minCos=$minCos isolation=$isolation warmedInterleaved legacyMs=$legacyMs expandedMs=$expandedMs speedup=${legacyMs / expandedMs}"
            )
            if total == 8192U {
                let atLimit = TextWithTokenCount(expanded, "boundary ", 2048, true)
                let over = TextWithTokenCount(expanded, "overflow ", 2049, true)
                Assert.Throws[StateTooLargeException](() -> expanded.Embed([]string{texts[0], over}, packed))
                let truncating = packed.Clone()
                truncating.TruncateToContext = true
                truncating.AddSpecialTokens = false
                let mixed = []string{"", texts[0], atLimit, over}
                let a = baseline.Embed(mixed, truncating)
                let b = expanded.Embed(mixed, truncating)
                Assert.Equal(a.RowTokens!!, b.RowTokens!!)
                Assert.Equal(0, b.RowTokens!![0].EffectiveTokens)
                Assert.Equal(2048, expanded.ContextWindowTokens)
                // With specials enabled the exact boundary and overflow retain the original input accounting.
                let boundary = expanded.Embed([]string{atLimit, over}, packed.Clone(){TruncateToContext = true})
                Assert.Equal(EmbeddingRowTokens(2048, 2048), boundary.RowTokens!![0])
                Assert.Equal(EmbeddingRowTokens(2049, 2048), boundary.RowTokens!![1])
                for i in 1 ... mixed.Length {
                    Assert.True(EmbeddingMath.CosineSimilarity(a.Embeddings[i], b.Embeddings[i]) > 0.995)
                }
                let reversed = expanded.Embed(texts.Reverse().ToArray(), packed)
                for i in 0 ... texts.Length {
                    let orderCos = EmbeddingMath.CosineSimilarity(warm.Embeddings[i], reversed.Embeddings[7 - i])
                    Assert.True(orderCos > 0.995, "Reordered row $i cosine=$orderCos")
                }
                using let cancelled = CancellationTokenSource()
                cancelled.Cancel()
                await Assert.ThrowsAnyAsync[OperationCanceledException](
                    () -> expanded.EmbedAsync(texts, packed, cancelled.Token)
                )
                using let inFlight = CancellationTokenSource()
                var triggered = 0
                expanded.SetAbortCallbackPollObserver(
                    () -> {
                        if Interlocked.Exchange(ref triggered, 1) == 0 {
                            inFlight.Cancel()
                        }
                    }
                )
                try {
                    await Assert.ThrowsAnyAsync[OperationCanceledException](
                        () -> expanded.EmbedAsync(texts, packed, inFlight.Token)
                    )
                } finally {
                    expanded.SetAbortCallbackPollObserver(nil)
                }
                Assert.Equal(1, triggered)
                let recovery = expanded.Embed(texts, packed)
                Assert.Equal(warm.NativeEvaluations, recovery.NativeEvaluations)
                Assert.Equal(warm.RowTokens!!, recovery.RowTokens!!)
                for i in 0 ... texts.Length {
                    Assert.True(EmbeddingMath.CosineSimilarity(warm.Embeddings[i], recovery.Embeddings[i]) > 0.99999)
                }
                expanded.SetSimulatePackedRejection(true)
                let fallback = expanded.Embed(texts, packed)
                expanded.SetSimulatePackedRejection(false)
                Assert.False(fallback.Capacity!!.SupportsMultiSequence)
                Assert.Equal(8, fallback.NativeEvaluations)
                Assert.Equal(warm.RowTokens!!, fallback.RowTokens!!)
                for i in 0 ... texts.Length {
                    Assert.True(EmbeddingMath.CosineSimilarity(warm.Embeddings[i], fallback.Embeddings[i]) > 0.995)
                }
                expanded.SetSimulateExpandedAllocationFailure(true)
                let alternatePooling = warm.Provenance.Pooling == EmbeddingPooling.Last ?
                EmbeddingPooling.Mean : EmbeddingPooling.Last
                let allocationFallback = expanded.Embed(texts, packed.Clone(){Pooling = alternatePooling})
                expanded.SetSimulateExpandedAllocationFailure(false)
                Assert.Equal("allocation-fallback", allocationFallback.Capacity!!.ExpansionStatus)
                Assert.Equal(2048, allocationFallback.Capacity!!.NativeContextTokens)
                Assert.Equal(2048, allocationFallback.Capacity!!.PerInputTokens)
                Assert.Equal(8192, allocationFallback.Capacity!!.RequestedTotalTokens)
                Assert.Equal(warm.RowTokens!!, allocationFallback.RowTokens!!)
            }
        }
    }

    @Fact
    public async func LlamaEmbedder_MultiSequenceBatch_MatchesSingleRowPathWithPerRowTokens() {
        let modelPaths = ResolveMultiSequenceModelPaths()
        if modelPaths.Length == 0 {
            output.WriteLine("Skipping multi-sequence embeddings test: no CIDER_TEST_MODEL/CIDER_TEST_EMBEDDING_MODEL.")
            return
        }
        for modelPath in modelPaths {
            await CheckMultiSequenceParity(modelPath)
        }
    }

    private func FillerWithTokenCount(embedder LlamaEmbedder, options EmbeddingOptions, count int32) string {
        var text = "house"
        while embedder.CountTokens(text, options.AddSpecialTokens, false) < count {
            text = text + " house"
        }
        Assert.Equal(count, embedder.CountTokens(text, options.AddSpecialTokens, false))
        return text
    }

    private async func CheckMultiSequenceParity(modelPath string) {
        using let embedder = LlamaEmbedder(
            modelPath,
            nGpuLayers: 0,
            nCtx: 256U,
            nBatch: 256U,
            device: LlamaDeviceOptions.ExplicitCpu(),
            explicitConfiguration: true
        )
        let prefix = "task: search result | query: "
        let longText = prefix + String.Join(" ", Enumerable.Repeat("duplicate invoice refund escalation", 120))
        let texts = []string{
            prefix + "Customer was charged twice on invoice #912 and asked for a refund.",
            "",
            longText,
            prefix + "Plant tomato seedlings after the last spring frost.",
            prefix + "Jupiter is the largest planet in the solar system.",
            prefix + "Refund the duplicate card charge on my monthly invoice.",
            prefix + "Reset the router and update its firmware before calling support.",
            prefix + "The quarterly report shows revenue growth in the northern region."
        }

        let maxTokens = embedder.ContextWindowTokens
        let pooling = []EmbeddingPooling{EmbeddingPooling.Mean, EmbeddingPooling.Last}
        for mode in pooling {
            let single = EmbeddingOptions()
            single.Pooling = mode
            single.TruncateToContext = true
            let packed = single.Clone()
            packed.MaxSequencesPerBatch = 8

            let a = embedder.Embed(texts, single)
            let b = embedder.Embed(texts, packed)
            let c = await embedder.EmbedAsync(texts, packed)
            Assert.Equal(a.Provenance, b.Provenance)
            Assert.Equal(b.Provenance, c.Provenance)
            Assert.Equal(a.PromptTokens, b.PromptTokens)

            guard let rowsA = a.RowTokens else {
                throw Xunit.Sdk.XunitException("RowTokens missing for the single-row path")
            }
            guard let rowsB = b.RowTokens else {
                throw Xunit.Sdk.XunitException("RowTokens missing for the packed path")
            }
            Assert.Equal(texts.Length, rowsB.Length)
            var effectiveSum = 0
            for i in 0 ... texts.Length {
                Assert.Equal(rowsA[i], rowsB[i])
                Assert.Equal(embedder.CountTokens(texts[i], packed.AddSpecialTokens, false), rowsB[i].OriginalTokens)
                Assert.Equal(Math.Min(rowsB[i].OriginalTokens, maxTokens), rowsB[i].EffectiveTokens)
                Assert.Equal(i == 2, rowsB[i].Truncated)
                effectiveSum = effectiveSum + rowsB[i].EffectiveTokens
            }
            Assert.Equal(effectiveSum, b.PromptTokens)

            // Rows are isolated: replacing the text of the other rows leaves this row's vector unchanged. Their
            // lengths stay the same, because the total token count can select different kernels (ADR-0019).
            let withNeighborsA = embedder.Embed([]string{texts[0], texts[3], texts[4]}, packed)
            let withNeighborsB = embedder.Embed(
                []string{
                    FillerWithTokenCount(embedder, packed, rowsA[0].OriginalTokens),
                    texts[3],
                    FillerWithTokenCount(embedder, packed, rowsA[4].OriginalTokens)
                },
                packed
            )
            let isolation = EmbeddingMath.CosineSimilarity(withNeighborsA.Embeddings[1], withNeighborsB.Embeddings[1])
            Assert.True(isolation > 0.99999, "Packed row changed with its neighbors: cos=$isolation")

            var minCos = 1.0
            for i in 0 ... texts.Length {
                if rowsB[i].EffectiveTokens == 0 {
                    Assert.All(b.Embeddings[i], v -> Assert.Equal(0.0f, v))
                    continue
                }
                AssertAllFinite(b.Embeddings[i])
                minCos = Math.Min(minCos, EmbeddingMath.CosineSimilarity(a.Embeddings[i], b.Embeddings[i]))
                Assert.True(EmbeddingMath.CosineSimilarity(b.Embeddings[i], c.Embeddings[i]) > 0.99999)
            }
            output.WriteLine(
                "${Path.GetFileName(modelPath)} pooling=${b.Provenance.Pooling} multiSeq=${embedder.SupportsMultiSequenceEvaluation} evaluations single=${a.NativeEvaluations} packed=${b.NativeEvaluations} min cos(single, packed)=$minCos"
            )
            // Packing changes matrix shapes, so CPU kernels may pick different paths and accumulate in a different
            // order; vectors agree within a numerical tolerance, not bit for bit. Observed minimums on CPU: 0.99901
            // (Q4_K_M Qwen3-0.6B, last-token pooling), 0.99971 (same model, mean), 0.999993 (BF16 EmbeddingGemma).
            // 0.995 leaves margin for other quantizations while still failing on swapped or leaked rows.
            Assert.True(minCos > 0.995, "Packed vs single-row embeddings drifted: min cos=$minCos")
            var nonEmpty = 0
            for row in rowsA {
                if row.EffectiveTokens > 0 {
                    nonEmpty = nonEmpty + 1
                }
            }
            Assert.Equal(nonEmpty, a.NativeEvaluations)
            if embedder.SupportsMultiSequenceEvaluation {
                Assert.True(b.NativeEvaluations < a.NativeEvaluations)
            }
        }

        // Order is preserved: reversing the input reverses the output rows and their token metadata.
        let opts = EmbeddingOptions()
        opts.TruncateToContext = true
        opts.MaxSequencesPerBatch = 8
        let forward = embedder.Embed(texts, opts)
        let reversedTexts = texts.Reverse().ToArray()
        let backward = embedder.Embed(reversedTexts, opts)
        for i in 0 ... texts.Length {
            let j = texts.Length - 1 - i
            Assert.Equal(forward.RowTokens!![i], backward.RowTokens!![j])
            if forward.RowTokens!![i].EffectiveTokens > 0 {
                let cos = EmbeddingMath.CosineSimilarity(forward.Embeddings[i], backward.Embeddings[j])
                Assert.True(cos > 0.995, "Row $i changed when reordered: cos=$cos")
            }
        }

        // Strict mode still rejects an over-long row before any evaluation, and the embedder recovers.
        let strict = EmbeddingOptions()
        strict.MaxSequencesPerBatch = 8
        Assert.Throws[StateTooLargeException](() -> embedder.Embed(texts, strict))

        // Exact context boundary: rows of maxTokens - 1 and maxTokens are kept whole (strict mode accepts them), and a
        // row of maxTokens + 1 is rejected in strict mode or cut to maxTokens, with the same metadata on both paths.
        let underLimit = LlamaEmbeddingsIntegrationTests.TextWithTokenCount(
            embedder,
            prefix,
            maxTokens - 1,
            strict.AddSpecialTokens
        )
        let atLimit = LlamaEmbeddingsIntegrationTests.TextWithTokenCount(
            embedder,
            prefix,
            maxTokens,
            strict.AddSpecialTokens
        )
        let overLimit = LlamaEmbeddingsIntegrationTests.TextWithTokenCount(
            embedder,
            prefix,
            maxTokens + 1,
            strict.AddSpecialTokens
        )
        let strictBoundary = embedder.Embed([]string{texts[0], texts[3], underLimit, atLimit}, strict)
        Assert.Equal(EmbeddingRowTokens(maxTokens - 1, maxTokens - 1), strictBoundary.RowTokens!![2])
        Assert.Equal(EmbeddingRowTokens(maxTokens, maxTokens), strictBoundary.RowTokens!![3])
        Assert.Throws[StateTooLargeException](() -> embedder.Embed([]string{texts[0], overLimit}, strict))
        let boundaryTexts = []string{texts[0], texts[3], texts[4], atLimit, underLimit, overLimit, texts[5]}
        let boundarySingle = opts.Clone()
        boundarySingle.MaxSequencesPerBatch = 1
        let boundaryA = embedder.Embed(boundaryTexts, boundarySingle)
        let boundaryB = embedder.Embed(boundaryTexts, opts)
        Assert.Equal(boundaryA.RowTokens!!, boundaryB.RowTokens!!)
        Assert.Equal(boundaryA.PromptTokens, boundaryB.PromptTokens)
        Assert.Equal(EmbeddingRowTokens(maxTokens, maxTokens), boundaryB.RowTokens!![3])
        Assert.Equal(EmbeddingRowTokens(maxTokens - 1, maxTokens - 1), boundaryB.RowTokens!![4])
        Assert.Equal(EmbeddingRowTokens(maxTokens + 1, maxTokens), boundaryB.RowTokens!![5])
        Assert.True(boundaryB.RowTokens!![5].Truncated)
        Assert.False(boundaryB.RowTokens!![3].Truncated)
        for i in 0 ... boundaryTexts.Length {
            AssertAllFinite(boundaryB.Embeddings[i])
            let cos = EmbeddingMath.CosineSimilarity(boundaryA.Embeddings[i], boundaryB.Embeddings[i])
            Assert.True(cos > 0.995, "Boundary row $i drifted between single-row and packed paths: cos=$cos")
        }
        if embedder.SupportsMultiSequenceEvaluation {
            Assert.True(boundaryB.NativeEvaluations < boundaryA.NativeEvaluations)
        }

        // A cancelled request publishes nothing and the next packed request still succeeds.
        using let cts = CancellationTokenSource()
        cts.Cancel()
        await Assert.ThrowsAnyAsync[OperationCanceledException](() -> embedder.EmbedAsync(texts, opts, cts.Token))
        let after = embedder.Embed(texts, opts)
        for i in 0 ... texts.Length {
            if forward.RowTokens!![i].EffectiveTokens > 0 {
                Assert.True(EmbeddingMath.CosineSimilarity(forward.Embeddings[i], after.Embeddings[i]) > 0.99999)
            }
        }

        // Cancelling while a packed native call is running aborts it without disabling packing, and the next
        // packed request reproduces the same vectors, row metadata and evaluation count.
        let packedTexts = []string{texts[0], texts[3], texts[4], texts[5]}
        let packedBaseline = embedder.Embed(packedTexts, opts)
        let packingBefore = embedder.SupportsMultiSequenceEvaluation
        if packingBefore {
            Assert.Equal(1, packedBaseline.NativeEvaluations)
        }
        let abortsBefore = embedder.NativeAbortCount
        using let inFlight = CancellationTokenSource()
        var triggered = 0
        embedder.SetAbortCallbackPollObserver(
            () -> {
                if Interlocked.Exchange(ref triggered, 1) == 0 {
                    inFlight.Cancel()
                }
            }
        )
        try {
            await Assert.ThrowsAnyAsync[OperationCanceledException](
                () -> embedder.EmbedAsync(packedTexts, opts, inFlight.Token)
            )
        } finally {
            embedder.SetAbortCallbackPollObserver(nil)
        }
        Assert.Equal(1, triggered)
        Assert.True(embedder.NativeAbortCount > abortsBefore, "Expected the native call to observe the abort")
        Assert.Equal(packingBefore, embedder.SupportsMultiSequenceEvaluation)
        let recovered = embedder.Embed(packedTexts, opts)
        Assert.Equal(packedBaseline.NativeEvaluations, recovered.NativeEvaluations)
        for i in 0 ... packedTexts.Length {
            Assert.Equal(packedBaseline.RowTokens!![i], recovered.RowTokens!![i])
            let cos = EmbeddingMath.CosineSimilarity(packedBaseline.Embeddings[i], recovered.Embeddings[i])
            Assert.True(cos > 0.99999, "Packed row $i drifted after in-flight cancellation: cos=$cos")
        }

        // Concurrent packed requests on one embedder serialize safely and return the same vectors.
        let tasks = [4]Task[EmbeddingBatchResult]
        for t in 0 ... tasks.Length {
            tasks[t] = Task.Run(() -> embedder.Embed(texts, opts))
        }
        let results = await Task.WhenAll(tasks)
        for r in results {
            for i in 0 ... texts.Length {
                Assert.Equal(forward.RowTokens!![i], r.RowTokens!![i])
                if forward.RowTokens!![i].EffectiveTokens > 0 {
                    Assert.True(EmbeddingMath.CosineSimilarity(forward.Embeddings[i], r.Embeddings[i]) > 0.99999)
                }
            }
        }

        let rejected = EmbeddingOptions()
        rejected.MaxSequencesPerBatch = EmbeddingOptions.MaxSequencesPerBatchLimit + 1
        Assert.Throws[ArgumentOutOfRangeException](() -> embedder.Embed(texts, rejected))

        // Safe fallback: when the backend rejects a packed batch, the request still succeeds by evaluating rows
        // one at a time, packing stays disabled for this embedder, and the results match the single-row path.
        if embedder.SupportsMultiSequenceEvaluation {
            let singleOpts = opts.Clone()
            singleOpts.MaxSequencesPerBatch = 1
            let singleRows = embedder.Embed(texts, singleOpts)
            embedder.SetSimulatePackedRejection(true)
            var fallback = EmbeddingBatchResult()
            try {
                fallback = embedder.Embed(texts, opts)
            } finally {
                embedder.SetSimulatePackedRejection(false)
            }
            Assert.False(embedder.SupportsMultiSequenceEvaluation)
            Assert.Equal(singleRows.NativeEvaluations, fallback.NativeEvaluations)
            Assert.Equal(singleRows.PromptTokens, fallback.PromptTokens)
            for i in 0 ... texts.Length {
                Assert.Equal(singleRows.RowTokens!![i], fallback.RowTokens!![i])
                if singleRows.RowTokens!![i].EffectiveTokens > 0 {
                    let cos = EmbeddingMath.CosineSimilarity(singleRows.Embeddings[i], fallback.Embeddings[i])
                    Assert.True(cos > 0.99999, "Fallback row $i differs from the single-row path: cos=$cos")
                }
            }
            let capacity = embedder.ContextSequenceCapacity
            let afterFallback = embedder.Embed(texts, opts)
            Assert.Equal(singleRows.NativeEvaluations, afterFallback.NativeEvaluations)
            Assert.Equal(capacity, embedder.ContextSequenceCapacity)
        }
    }
}
