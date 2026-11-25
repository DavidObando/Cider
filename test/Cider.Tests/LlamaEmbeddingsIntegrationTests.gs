package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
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

        private func AssertAllFinite(vec[]float32) {
            for v in vec {
                Assert.True(Single.IsFinite(v), "Expected finite float32 embedding value, got $v")
            }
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

        // > ctxWindow tokens: rejected with StateTooLargeException by default, succeeds with TruncateToContext=true
        let longText = String.Join(" ", Enumerable.Repeat("billing-invoice-refund-entry", ctxWindow))
        Assert.True(embedder.CountTokens(longText) > ctxWindow)
        Assert.Throws[StateTooLargeException](() -> embedder.Embed([]string{longText}))

        let truncOpts = EmbeddingOptions()
        truncOpts.TruncateToContext = true
        let truncRes = embedder.Embed([]string{longText}, truncOpts)
        Assert.Equal(ctxWindow, truncRes.PromptTokens)
        AssertAllFinite(truncRes.Embeddings[0])
        Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(truncRes.Embeddings[0]) - 1.0), 0.0, 1e-4)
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
}
