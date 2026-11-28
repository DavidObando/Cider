package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.Collections.Generic
import System.IO
import System.Linq
import System.Net
import System.Net.Http
import System.Net.Sockets
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks
import Xunit

// Stub ILogitBackend that intentionally does NOT implement IEmbeddingBackend (for HTTP 501 tests).
internal class NonEmbeddingStubBackend : ILogitBackend {
    public func Name() string -> "stub-no-embeddings"

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        let res = BatchScoreResult()
        res.ModelVersion = "stub-1.0"
        return res
    }
}

// Slow IEmbeddingBackend stub for testing HTTP 504 timeout and HTTP 499 cancellation behavior.
internal class CancellableSlowEmbeddingBackend : IEmbeddingBackend {
    public var DelayMs int32 = 5000

    public func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        cancellationToken.WaitHandle.WaitOne(DelayMs)
        cancellationToken.ThrowIfCancellationRequested()
        let res = EmbeddingBatchResult()
        res.Dimensions = 4
        res.Embeddings = [][]float32{[]float32{1.0F, 0.0F, 0.0F, 0.0F}}
        res.PromptTokens = 1
        res.Provenance = EmbeddingProvenance("slow-stub", "0", EmbeddingPooling.Mean, true, 4)
        return res
    }

    public async func EmbedAsync(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        await Task.Delay(DelayMs, cancellationToken).ConfigureAwait(false)
        let res = EmbeddingBatchResult()
        res.Dimensions = 4
        res.Embeddings = [][]float32{[]float32{1.0F, 0.0F, 0.0F, 0.0F}}
        res.PromptTokens = 1
        res.Provenance = EmbeddingProvenance("slow-stub", "0", EmbeddingPooling.Mean, true, 4)
        return res
    }
}

public class EmbeddingsTests {
    shared {
        private func FindShortWorkspaceRoot() string {
            var dir = Directory.GetCurrentDirectory()
            while dir.Length > 0 {
                if File.Exists(Path.Combine(dir, "Cider.slnx")) {
                    return dir
                }
                let parent = Path.GetDirectoryName(dir)
                if let p = parent && p != dir {
                    dir = p
                } else {
                    break
                }
            }
            return Directory.GetCurrentDirectory()
        }

        private func MakeShortScratchDir(prefix string) string {
            let root = FindShortWorkspaceRoot()
            let dir = Path.Combine(root, "." + prefix + Guid.NewGuid().ToString("N")[.. 4])
            Directory.CreateDirectory(dir)
            return dir
        }

        private func SendRawUnixHttpAsync(socketPath string, rawHttp string) Task[string] {
            return Task.Run[string](
                async () -> {
                    using let sock = Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified)
                    await sock.ConnectAsync(UnixDomainSocketEndPoint(socketPath)).ConfigureAwait(false)
                    using let ns = NetworkStream(sock, false)
                    let reqBytes = Encoding.UTF8.GetBytes(rawHttp)
                    await ns.WriteAsync(reqBytes, 0, reqBytes.Length).ConfigureAwait(false)
                    await ns.FlushAsync().ConfigureAwait(false)
                    using let reader = StreamReader(ns, Encoding.UTF8)
                    return await reader.ReadToEndAsync().ConfigureAwait(false)
                }
            )
        }
    }

    @Fact
    public func EmbeddingMath_L2Normalize_HandlesUnitZeroEmptyAndPreservesInput() {
        let input = []float32{3.0F, 4.0F}
        let norm = EmbeddingMath.L2Normalize(input)

        Assert.Equal(3.0F, input[0])
        Assert.Equal(4.0F, input[1])
        Assert.InRange(Math.Abs(float64(norm[0]) - 0.6), 0.0, 1e-6)
        Assert.InRange(Math.Abs(float64(norm[1]) - 0.8), 0.0, 1e-6)
        Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(norm) - 1.0), 0.0, 1e-6)

        let zero = []float32{0.0F, 0.0F, 0.0F}
        let normZero = EmbeddingMath.L2Normalize(zero)
        Assert.Equal(3, normZero.Length)
        for v in normZero {
            Assert.False(Single.IsNaN(v))
            Assert.False(Single.IsInfinity(v))
            Assert.Equal(0.0F, v)
        }

        // Mixed finite / non-finite input: both L2Normalize and L2NormalizeInPlace clear every component to 0
        let mixedCopy = EmbeddingMath.L2Normalize([]float32{3.0F, Single.NaN})
        Assert.Equal(0.0F, mixedCopy[0])
        Assert.Equal(0.0F, mixedCopy[1])

        let mixedInPlace = []float32{3.0F, Single.NaN}
        let mixedNorm = EmbeddingMath.L2NormalizeInPlace(mixedInPlace)
        Assert.Equal(0.0, mixedNorm)
        Assert.Equal(0.0F, mixedInPlace[0])
        Assert.Equal(0.0F, mixedInPlace[1])

        let infInPlace = []float32{2.0F, Single.PositiveInfinity}
        Assert.Equal(0.0, EmbeddingMath.L2NormalizeInPlace(infInPlace))
        Assert.Equal(0.0F, infInPlace[0])
        Assert.Equal(0.0F, infInPlace[1])

        let empty = EmbeddingMath.L2Normalize([]float32{})
        Assert.Empty(empty)
        Assert.Equal(0.0, EmbeddingMath.L2Norm(empty))
    }

    @Fact
    public func EmbeddingMath_CosineSimilarity_CoversIdenticalOrthogonalOppositeZeroAndMismatch() {
        let a = []float32{1.0F, 2.0F, 3.0F}
        let aScaled = []float32{2.0F, 4.0F, 6.0F}
        let aOpp = []float32{-1.0F, -2.0F, -3.0F}
        let x = []float32{1.0F, 0.0F, 0.0F}
        let y = []float32{0.0F, 1.0F, 0.0F}
        let zero = []float32{0.0F, 0.0F, 0.0F}

        Assert.InRange(Math.Abs(EmbeddingMath.CosineSimilarity(a, a) - 1.0), 0.0, 1e-6)
        Assert.InRange(Math.Abs(EmbeddingMath.CosineSimilarity(a, aScaled) - 1.0), 0.0, 1e-6)
        Assert.InRange(Math.Abs(EmbeddingMath.CosineSimilarity(a, aOpp) + 1.0), 0.0, 1e-6)
        Assert.InRange(Math.Abs(EmbeddingMath.CosineSimilarity(x, y)), 0.0, 1e-6)

        let zeroSim = EmbeddingMath.CosineSimilarity(a, zero)
        Assert.False(Double.IsNaN(zeroSim))
        Assert.Equal(0.0, zeroSim)
        Assert.Equal(0.0, EmbeddingMath.CosineSimilarity([]float32{}, []float32{}))

        Assert.Throws[ArgumentException](() -> EmbeddingMath.CosineSimilarity([]float32{1.0F, 2.0F}, []float32{1.0F}))
    }

    @Fact
    public func EmbeddingMath_PoolingWireNameRoundTrip() {
        Assert.Equal("auto", EmbeddingMath.FormatPoolingWireName(EmbeddingPooling.Auto))
        Assert.Equal("mean", EmbeddingMath.FormatPoolingWireName(EmbeddingPooling.Mean))
        Assert.Equal("last", EmbeddingMath.FormatPoolingWireName(EmbeddingPooling.Last))
        Assert.Equal("cls", EmbeddingMath.FormatPoolingWireName(EmbeddingPooling.Cls))

        let (okMean, pMean) = EmbeddingMath.TryParsePoolingWireName("MEAN")
        Assert.True(okMean)
        Assert.Equal(EmbeddingPooling.Mean, pMean)

        let (okLast, pLast) = EmbeddingMath.TryParsePoolingWireName(" last ")
        Assert.True(okLast)
        Assert.Equal(EmbeddingPooling.Last, pLast)

        let (okBad, _) = EmbeddingMath.TryParsePoolingWireName("max")
        Assert.False(okBad)
    }

    @Fact
    public async func DeterministicLogitBackend_EmbedAndEmbedAsync_StableDimensionsProvenanceAndCancellation() {
        let backend = DeterministicLogitBackend()
        backend.EmbeddingDimensions = 48
        backend.ModelVersion = "det-embed-v1"

        let texts = []string{
            "Customer was charged twice on invoice 912 and needs a refund",
            "Duplicate invoice charge refund request from customer",
            "How to prune tomato plants in summer vegetable gardening"
        }

        let res = backend.Embed(texts)
        let resAsync = await backend.EmbedAsync(texts)

        Assert.Equal(48, res.Dimensions)
        Assert.Equal(3, res.Embeddings.Length)
        Assert.True(res.PromptTokens > 0)
        Assert.Equal("det-embed-v1", res.Provenance.ModelId)
        Assert.Equal(64, res.Provenance.ModelHash.Length)
        Assert.Equal(EmbeddingPooling.Mean, res.Provenance.Pooling)
        Assert.True(res.Provenance.Normalized)
        Assert.Equal(48, res.Provenance.Dimensions)

        for i in 0 ... 3 {
            Assert.Equal(48, res.Embeddings[i].Length)
            Assert.InRange(Math.Abs(EmbeddingMath.L2Norm(res.Embeddings[i]) - 1.0), 0.0, 1e-5)
            Assert.InRange(
                Math.Abs(EmbeddingMath.CosineSimilarity(res.Embeddings[i], resAsync.Embeddings[i]) - 1.0),
                0.0,
                1e-6
            )
        }

        let simRelated = EmbeddingMath.CosineSimilarity(res.Embeddings[0], res.Embeddings[1])
        let simUnrelated = EmbeddingMath.CosineSimilarity(res.Embeddings[0], res.Embeddings[2])
        Assert.True(simRelated > simUnrelated, "Expected related ($simRelated) > unrelated ($simUnrelated)")

        // Pooling switch changes provenance and vector
        let lastOpts = EmbeddingOptions()
        lastOpts.Pooling = EmbeddingPooling.Last
        lastOpts.Normalize = false
        let lastRes = backend.Embed([]string{"invoice charge refund"}, lastOpts)
        Assert.Equal(EmbeddingPooling.Last, lastRes.Provenance.Pooling)
        Assert.False(lastRes.Provenance.Normalized)

        // Empty batch returns empty embeddings with stable provenance
        let emptyRes = backend.Embed([]string{})
        Assert.Empty(emptyRes.Embeddings)
        Assert.Equal(48, emptyRes.Dimensions)
        Assert.Equal(0, emptyRes.PromptTokens)

        // Context overflow throws StateTooLargeException unless TruncateToContext = true
        backend.ContextWindowTokens = 4
        Assert.Throws[StateTooLargeException](() -> backend.Embed([]string{"one two three four five six seven eight"}))
        let truncMeanOpts = EmbeddingOptions()
        truncMeanOpts.Pooling = EmbeddingPooling.Mean
        truncMeanOpts.TruncateToContext = true
        let truncMeanA = backend.Embed([]string{"alpha beta gamma delta epsilon zeta"}, truncMeanOpts)
        let truncMeanB = backend.Embed([]string{"alpha beta gamma delta COMPLETELY_DIFFERENT_SUFFIX"}, truncMeanOpts)
        Assert.Equal(4, truncMeanA.PromptTokens)
        Assert.Equal(4, truncMeanB.PromptTokens)
        Assert.InRange(
            Math.Abs(EmbeddingMath.CosineSimilarity(truncMeanA.Embeddings[0], truncMeanB.Embeddings[0]) - 1.0),
            0.0,
            1e-6
        )

        let truncLastOpts = EmbeddingOptions()
        truncLastOpts.Pooling = EmbeddingPooling.Last
        truncLastOpts.TruncateToContext = true
        let truncLastA = backend.Embed([]string{"alpha beta gamma delta suffix_one"}, truncLastOpts)
        let truncLastB = backend.Embed([]string{"alpha beta gamma delta suffix_two_different"}, truncLastOpts)
        Assert.InRange(
            Math.Abs(EmbeddingMath.CosineSimilarity(truncLastA.Embeddings[0], truncLastB.Embeddings[0]) - 1.0),
            0.0,
            1e-6
        )

        // Cancellation honored synchronously and asynchronously
        using let cts = CancellationTokenSource()
        cts.Cancel()
        Assert.Throws[OperationCanceledException](() -> backend.Embed(texts, nil, cts.Token))
        await Assert.ThrowsAnyAsync[OperationCanceledException](() -> backend.EmbedAsync(texts, nil, cts.Token))
    }

    @Fact
    public async func DeterministicLogitBackend_Embed_ReportsOrderedPerRowTokens() {
        let backend = DeterministicLogitBackend()
        backend.EmbeddingDimensions = 16
        backend.ContextWindowTokens = 4
        let prefix = "query: "
        let texts = []string{prefix + "one two three four five six", "", prefix + "a", "wxyz"}

        let opts = EmbeddingOptions()
        opts.TruncateToContext = true
        opts.MaxSequencesPerBatch = 4
        let res = backend.Embed(texts, opts)
        let resAsync = await backend.EmbedAsync(texts, opts)

        guard let rows = res.RowTokens else {
            throw Xunit.Sdk.XunitException("Expected per-row token metadata")
        }
        Assert.Equal(texts.Length, rows.Length)
        var effectiveSum = 0
        for i in 0 ... texts.Length {
            let original = backend.CountTokens(texts[i], opts.AddSpecialTokens, false)
            Assert.Equal(original, rows[i].OriginalTokens)
            Assert.Equal(Math.Min(original, 4), rows[i].EffectiveTokens)
            Assert.Equal(original > 4, rows[i].Truncated)
            Assert.Equal(rows[i], resAsync.RowTokens!![i])
            effectiveSum = effectiveSum + rows[i].EffectiveTokens
        }
        Assert.True(rows[0].Truncated)
        Assert.Equal(0, rows[1].OriginalTokens)
        Assert.False(rows[3].Truncated)
        Assert.Equal(effectiveSum, res.PromptTokens)
        Assert.Equal(0, res.NativeEvaluations)

        // MaxSequencesPerBatch only changes how work is scheduled; vectors and counts match the default.
        let defaults = EmbeddingOptions()
        defaults.TruncateToContext = true
        let baseline = backend.Embed(texts, defaults)
        for i in 0 ... texts.Length {
            Assert.Equal(baseline.RowTokens!![i], rows[i])
            Assert.Equal(baseline.Embeddings[i], res.Embeddings[i])
        }

        // Strict mode rejects the over-long row whatever the batch setting; the empty batch reports no rows.
        let strict = EmbeddingOptions()
        strict.MaxSequencesPerBatch = 4
        Assert.Throws[StateTooLargeException](() -> backend.Embed(texts, strict))
        Assert.Empty(backend.Embed([]string{}, opts).RowTokens!!)

        for invalid in[]int32{0, -1, EmbeddingOptions.MaxSequencesPerBatchLimit + 1} {
            let bad = EmbeddingOptions()
            bad.MaxSequencesPerBatch = invalid
            Assert.Throws[ArgumentOutOfRangeException](() -> backend.Embed(texts, bad))
            await Assert.ThrowsAsync[ArgumentOutOfRangeException](() -> backend.EmbedAsync(texts, bad))
        }

        Assert.Equal(4, opts.Clone().MaxSequencesPerBatch)
        Assert.Equal(1, EmbeddingOptions().MaxSequencesPerBatch)
        Assert.False(EmbeddingRowTokens(3, 3).Truncated)
        Assert.True(EmbeddingRowTokens(5, 3).Truncated)
    }

    @Fact
    public func LlamaEmbeddingRunner_PlanSequenceGroups_KeepsOrderAndRespectsLimits() {
        let lengths = []int32{10, 0, 20, 300, 30, 40, 50, 5, 0}

        let packed = LlamaEmbeddingRunner.PlanSequenceGroups(lengths, 3, 100)
        Assert.Equal(4, packed.Length)
        Assert.Equal([]int32{0, 2}, packed[0])
        Assert.Equal([]int32{3}, packed[1])
        Assert.Equal([]int32{4, 5}, packed[2])
        Assert.Equal([]int32{6, 7}, packed[3])

        // A row exactly at the token budget fits; the sequence limit closes groups independently of tokens.
        let bySeq = LlamaEmbeddingRunner.PlanSequenceGroups([]int32{1, 1, 1, 1, 1}, 2, 100)
        Assert.Equal(3, bySeq.Length)
        Assert.Equal([]int32{4}, bySeq[2])
        let atBudget = LlamaEmbeddingRunner.PlanSequenceGroups([]int32{50, 50, 1}, 8, 100)
        Assert.Equal(2, atBudget.Length)
        Assert.Equal([]int32{0, 1}, atBudget[0])

        let single = LlamaEmbeddingRunner.PlanSequenceGroups(lengths, 1, 100)
        Assert.Equal(7, single.Length)
        for group in single {
            Assert.Single(group)
        }
        Assert.Empty(LlamaEmbeddingRunner.PlanSequenceGroups([]int32{0, 0}, 8, 100))
        Assert.Empty(LlamaEmbeddingRunner.PlanSequenceGroups([]int32{}, 8, 100))
    }

    @Fact
    public func LlamaEmbeddingRunner_BuildEmbeddingContextParams_MultiSequenceUsesUnifiedKv() {
        var baseParams LlamaContextParams = default
        let multi = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            2048U,
            512U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            nint(0x1234),
            nint(0x5678),
            0,
            0,
            false,
            8U
        )
        Assert.Equal(8U, multi.n_seq_max)
        Assert.Equal(uint8(1), multi.kv_unified)
        Assert.Equal(2048U, multi.n_ctx)

        let single = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            2048U,
            512U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            nint(0x1234),
            nint(0x5678),
            0,
            0
        )
        Assert.Equal(1U, single.n_seq_max)
        Assert.Equal(uint8(0), single.kv_unified)

        // llama.cpp asserts n_seq_max <= n_batch (its default output budget), so capacity is capped by the batch.
        let capped = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            256U,
            32U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            nint(0x1234),
            nint(0x5678),
            0,
            0,
            false,
            64U
        )
        Assert.Equal(32U, capped.n_batch)
        Assert.Equal(32U, capped.n_seq_max)

        Assert.False(LlamaEmbeddingRunner.DetectMultiSequenceSupport(IntPtr.Zero, false, true))
    }

    @Fact
    public async func SystemOneServer_EmbeddingsEndpoint_OpenAiShapeProvenanceOptionsAndErrors() {
        let backend = DeterministicLogitBackend()
        backend.EmbeddingDimensions = 32
        backend.ContextWindowTokens = 12
        let client = DecisionClient(backend, "cider-embed-test")
        using let server = SystemOneServer(client, "cider-embed-test")
        server.ApiKey = "secret-embed-key"

        // 1. Unauthorized without Bearer token -> 401
        let (unauthStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", nil, `{"input":"hello"}`)
        Assert.Equal(401, unauthStatus)

        let auth = "Bearer secret-embed-key"

        // 2. Single string input -> OpenAI-compatible list shape + provenance
        let (singleStatus, _, singleBody) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            `{"model":"cider-embed-test","input":"duplicate invoice refund"}`
        )
        Assert.Equal(200, singleStatus)
        using let singleDoc = JsonDocument.Parse(singleBody)
        let sRoot = singleDoc.RootElement
        Assert.Equal("list", sRoot.GetProperty("object").GetString())
        Assert.Equal("cider-embed-test", sRoot.GetProperty("model").GetString())
        let sData = sRoot.GetProperty("data")
        Assert.Equal(1, sData.GetArrayLength())
        Assert.Equal("embedding", sData[0].GetProperty("object").GetString())
        Assert.Equal(0, sData[0].GetProperty("index").GetInt32())
        Assert.Equal(32, sData[0].GetProperty("embedding").GetArrayLength())
        Assert.True(sRoot.GetProperty("usage").GetProperty("prompt_tokens").GetInt32() > 0)
        Assert.Equal(
            sRoot.GetProperty("usage").GetProperty("prompt_tokens").GetInt32(),
            sRoot.GetProperty("usage").GetProperty("total_tokens").GetInt32()
        )
        let sProv = sRoot.GetProperty("provenance")
        Assert.Equal("mean", sProv.GetProperty("pooling").GetString())
        Assert.True(sProv.GetProperty("normalized").GetBoolean())
        Assert.Equal(32, sProv.GetProperty("dimensions").GetInt32())
        Assert.Equal(64, (sProv.GetProperty("model_hash").GetString() ?? "").Length)

        // 3. Array input with explicit pooling & normalize=false
        let batchResp = await server.HandleRawRequestAsync(
            "POST",
            "/v1/embeddings",
            auth,
            `{"input":["invoice refund","gardening soil"],"pooling":"last","normalize":false}`
        )
        Assert.Equal(200, batchResp.StatusCode)
        using let batchDoc = JsonDocument.Parse(batchResp.ResponseBody)
        let bRoot = batchDoc.RootElement
        Assert.Equal(2, bRoot.GetProperty("data").GetArrayLength())
        Assert.Equal(0, bRoot.GetProperty("data")[0].GetProperty("index").GetInt32())
        Assert.Equal(1, bRoot.GetProperty("data")[1].GetProperty("index").GetInt32())
        Assert.Equal("last", bRoot.GetProperty("provenance").GetProperty("pooling").GetString())
        Assert.False(bRoot.GetProperty("provenance").GetProperty("normalized").GetBoolean())

        // 4. Validation errors (400 / 422 / 405)
        let (badJsonStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", auth, "{not json")
        Assert.Equal(400, badJsonStatus)

        let (missingInputStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", auth, `{}`)
        Assert.Equal(422, missingInputStatus)

        let (emptyStrStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", auth, `{"input":""}`)
        Assert.Equal(422, emptyStrStatus)

        let (emptyArrStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", auth, `{"input":[]}`)
        Assert.Equal(422, emptyArrStatus)

        let (nonStrArrStatus, _, _) = server.HandleRawRequest("POST", "/v1/embeddings", auth, `{"input":[123]}`)
        Assert.Equal(422, nonStrArrStatus)

        let (badPoolStatus, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            `{"input":"hello","pooling":"max"}`
        )
        Assert.Equal(422, badPoolStatus)

        let (badNormStatus, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            `{"input":"hello","normalize":"yes"}`
        )
        Assert.Equal(422, badNormStatus)

        let (getMethodStatus, _, _) = server.HandleRawRequest("GET", "/v1/embeddings", auth, "")
        Assert.Equal(405, getMethodStatus)

        // 5. EnforceModelId rejects mismatch with 400 and properly escapes special characters in error JSON
        server.EnforceModelId = true
        let (wrongModelStatus, _, wrongModelBody) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            `{"model":"bad\"model\\name\n","input":"hello"}`
        )
        Assert.Equal(400, wrongModelStatus)
        using let wrongModelDoc = JsonDocument.Parse(wrongModelBody)
        let wrongModelErr = wrongModelDoc.RootElement.GetProperty("error").GetString() ?? ""
        Assert.Contains("bad\"model\\name\n", wrongModelErr)
        Assert.Contains("cider-embed-test", wrongModelErr)
        server.EnforceModelId = false

        // 6. Oversized text returns 413 state_too_large (and truncate_to_context succeeds)
        let longText = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
        let (tooLargeStatus, _, tooLargeBody) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            "{\"input\":\"$longText\"}"
        )
        Assert.Equal(413, tooLargeStatus)
        Assert.Contains("state_too_large", tooLargeBody)

        let (truncOkStatus, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            auth,
            "{\"input\":\"$longText\",\"truncate_to_context\":true}"
        )
        Assert.Equal(200, truncOkStatus)
    }

    @Fact
    public async func SystemOneServer_Embeddings_Returns501WithoutSupport_AndSupportsOverrideTimeoutCancel() {
        let stub = NonEmbeddingStubBackend()
        let client = DecisionClient(stub, "stub-model")
        using let server = SystemOneServer(client, "stub-model")

        // Without IEmbeddingBackend -> 501
        let (status501, _, body501) = server.HandleRawRequest("POST", "/v1/embeddings", nil, `{"input":"hello"}`)
        Assert.Equal(501, status501)
        Assert.Contains("not_implemented", body501)

        // Attaching a dedicated EmbeddingBackend without overriding EmbeddingModelId shares ServedModelId
        // (including under EnforceModelId = true and GET /v1/models discovery).
        let dedicated = DeterministicLogitBackend()
        dedicated.EmbeddingDimensions = 16
        server.EmbeddingBackend = dedicated
        server.EnforceModelId = true

        let (sharedIdStatus, _, sharedIdBody) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            nil,
            `{"model":"stub-model","input":"hello"}`
        )
        Assert.Equal(200, sharedIdStatus)
        using let sharedDoc = JsonDocument.Parse(sharedIdBody)
        Assert.Equal("stub-model", sharedDoc.RootElement.GetProperty("model").GetString())

        let (modelsSingleStatus, _, modelsSingleBody) = server.HandleRawRequest("GET", "/v1/models", nil, "")
        Assert.Equal(200, modelsSingleStatus)
        using let modelsSingleDoc = JsonDocument.Parse(modelsSingleBody)
        Assert.Equal(1, modelsSingleDoc.RootElement.GetProperty("data").GetArrayLength())
        Assert.Equal("stub-model", modelsSingleDoc.RootElement.GetProperty("data")[0].GetProperty("id").GetString())

        // Setting a distinct EmbeddingModelId advertises both models in GET /v1/models and enforces it on /v1/embeddings
        server.EmbeddingModelId = "dedicated-embedder"
        let (modelsDualStatus, _, modelsDualBody) = server.HandleRawRequest("GET", "/v1/models", nil, "")
        Assert.Equal(200, modelsDualStatus)
        using let modelsDualDoc = JsonDocument.Parse(modelsDualBody)
        Assert.Equal(2, modelsDualDoc.RootElement.GetProperty("data").GetArrayLength())
        Assert.Equal("stub-model", modelsDualDoc.RootElement.GetProperty("data")[0].GetProperty("id").GetString())
        Assert.Equal(
            "dedicated-embedder",
            modelsDualDoc.RootElement.GetProperty("data")[1].GetProperty("id").GetString()
        )

        let (wrongEmbIdStatus, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            nil,
            `{"model":"stub-model","input":"hello"}`
        )
        Assert.Equal(400, wrongEmbIdStatus)

        let (status200, _, body200) = server.HandleRawRequest(
            "POST",
            "/v1/embeddings",
            nil,
            `{"model":"dedicated-embedder","input":"hello"}`
        )
        Assert.Equal(200, status200)
        using let doc = JsonDocument.Parse(body200)
        Assert.Equal("dedicated-embedder", doc.RootElement.GetProperty("model").GetString())
        Assert.Equal(16, doc.RootElement.GetProperty("provenance").GetProperty("dimensions").GetInt32())
        server.EnforceModelId = false

        // Timeout -> 504 deadline_exceeded; caller cancellation -> 499 cancelled
        let slow = CancellableSlowEmbeddingBackend()
        slow.DelayMs = 5000
        server.EmbeddingBackend = slow

        let timeoutResp = await server.HandleRawRequestAsync(
            "POST",
            "/v1/embeddings",
            nil,
            `{"input":"slow","timeout_ms":50}`
        )
        Assert.Equal(504, timeoutResp.StatusCode)
        Assert.Contains("deadline_exceeded", timeoutResp.ResponseBody)

        using let cts = CancellationTokenSource(50)
        let cancelResp = await server.HandleRawRequestAsync(
            "POST",
            "/v1/embeddings",
            nil,
            `{"input":"slow"}`,
            cts.Token
        )
        Assert.Equal(499, cancelResp.StatusCode)
        Assert.Contains("cancelled", cancelResp.ResponseBody)
    }

    @Fact
    public async func SystemOneServer_Embeddings_WorksOverLoopbackTcpAndUnixDomainSocket() {
        let backend = DeterministicLogitBackend()
        backend.EmbeddingDimensions = 24
        let client = DecisionClient(backend, "ipc-embed-model")

        // 1. Loopback TCP
        using let tcpServer = SystemOneServer(client, "ipc-embed-model")
        tcpServer.ApiKey = "tcp-embed-secret"
        let port = tcpServer.Start(0)
        using let http = HttpClient()
        let reqMsg = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/v1/embeddings")
        reqMsg.Headers.Add("Authorization", "Bearer tcp-embed-secret")
        reqMsg.Content = StringContent(`{"input":["hello world","goodbye world"]}`, Encoding.UTF8, "application/json")
        let tcpResp = await http.SendAsync(reqMsg)
        Assert.Equal(HttpStatusCode.OK, tcpResp.StatusCode)
        let tcpBody = await tcpResp.Content.ReadAsStringAsync()
        using let tcpDoc = JsonDocument.Parse(tcpBody)
        Assert.Equal("list", tcpDoc.RootElement.GetProperty("object").GetString())
        Assert.Equal(2, tcpDoc.RootElement.GetProperty("data").GetArrayLength())
        Assert.Equal(24, tcpDoc.RootElement.GetProperty("provenance").GetProperty("dimensions").GetInt32())
        tcpServer.Stop()

        // 2. Local Unix domain socket (Linux/macOS)
        if OperatingSystem.IsWindows() {
            return
        }
        let scratchDir = MakeShortScratchDir("emb")
        let sockPath = Path.Combine(scratchDir, "cider.sock")
        try {
            using let sockServer = SystemOneServer(client, "ipc-embed-model")
            sockServer.ApiKey = "uds-embed-secret"
            let bound = sockServer.StartSocket(sockPath)

            let payload = `{"input":["invoice billing","gardening plants"],"pooling":"mean"}`
            let byteLen = Encoding.UTF8.GetByteCount(payload)
            let rawReq = "POST /v1/embeddings HTTP/1.1\r\n" +
                "Host: localhost\r\n" +
                "Authorization: Bearer uds-embed-secret\r\n" +
                "Content-Type: application/json\r\n" +
                "Content-Length: $byteLen\r\n" +
                "Connection: close\r\n\r\n" +
                payload

            let rawResp = await SendRawUnixHttpAsync(bound, rawReq)
            Assert.StartsWith("HTTP/1.1 200 OK", rawResp)
            let splitIdx = rawResp.IndexOf("\r\n\r\n", StringComparison.Ordinal)
            Assert.True(splitIdx > 0)
            let jsonBody = rawResp[(splitIdx + 4) ..]
            using let udsDoc = JsonDocument.Parse(jsonBody)
            Assert.Equal("list", udsDoc.RootElement.GetProperty("object").GetString())
            Assert.Equal(2, udsDoc.RootElement.GetProperty("data").GetArrayLength())
            Assert.Equal(24, udsDoc.RootElement.GetProperty("provenance").GetProperty("dimensions").GetInt32())
            sockServer.Stop()
        } finally {
            try {
                if Directory.Exists(scratchDir) {
                    Directory.Delete(scratchDir, true)
                }
            } catch (Exception) { }
        }
    }

    @Fact
    public func ServerCliOptions_EmbeddingGguf_ParsesAndEnforcesExplicitConfig() {
        let absModel = Path.GetFullPath("model.gguf")
        let absEmbed = Path.GetFullPath("embed.gguf")

        let opts = ServerCliOptions.Parse([]string{"--embedding-gguf", "qwen3:0.6b"})
        Assert.Equal("qwen3:0.6b", opts.EmbeddingGguf)

        // Missing or empty value throws ArgumentException
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--embedding-gguf"}))
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--embedding-gguf", "  "}))

        // Under --explicit-config, relative path and Ollama tag are rejected for --embedding-gguf
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse(
                []string{
                    "--explicit-config",
                    "--backend",
                    "deterministic",
                    "--model",
                    "det-1",
                    "--embedding-gguf",
                    "qwen3:0.6b"
                }
            )
        )
        Assert.Throws[ArgumentException](
            () -> ServerCliOptions.Parse(
                []string{
                    "--explicit-config",
                    "--backend",
                    "deterministic",
                    "--model",
                    "det-1",
                    "--embedding-gguf",
                    "./relative-embed.gguf"
                }
            )
        )

        // Absolute --embedding-gguf under --explicit-config succeeds and requires GPU unless CPU is chosen
        let explicitGpu = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "deterministic",
                "--model",
                "det-1",
                "--embedding-gguf",
                absEmbed
            }
        )
        Assert.Equal(absEmbed, explicitGpu.EmbeddingGguf)
        Assert.True(explicitGpu.RequireGpu)

        let explicitCpu = ServerCliOptions.Parse(
            []string{
                "--explicit-config",
                "--backend",
                "llamacpp",
                "--model",
                "local",
                "--gguf",
                absModel,
                "--embedding-gguf",
                absEmbed,
                "--llama-backend",
                "cpu",
                "--threads",
                "2"
            }
        )
        Assert.Equal(absEmbed, explicitCpu.EmbeddingGguf)
        Assert.False(explicitCpu.RequireGpu)

        // --threads is allowed when --embedding-gguf is configured alongside deterministic decision backend
        explicitGpu.Threads = 2
        explicitGpu.ValidateForBackend(DeterministicLogitBackend())

        // --context-size and --state-truncation remain validated strictly against the decision backend
        // even when --embedding-gguf is configured; --embedding-context-size configures the embedder independently.
        let nonTokenCounting = NonEmbeddingStubBackend()
        let ollamaWithCtx = ServerCliOptions.Parse(
            []string{"--backend", "ollama", "--embedding-gguf", absEmbed, "--context-size", "512"}
        )
        Assert.Throws[NotSupportedException](() -> ollamaWithCtx.ValidateForBackend(nonTokenCounting))

        let ollamaWithTrunc = ServerCliOptions.Parse(
            []string{"--backend", "ollama", "--embedding-gguf", absEmbed, "--state-truncation", "middle"}
        )
        Assert.Throws[NotSupportedException](() -> ollamaWithTrunc.ValidateForBackend(nonTokenCounting))

        let ollamaWithEmbCtx = ServerCliOptions.Parse(
            []string{"--backend", "ollama", "--embedding-gguf", absEmbed, "--embedding-context-size", "512"}
        )
        Assert.Equal(512, ollamaWithEmbCtx.EmbeddingContextSize)
        ollamaWithEmbCtx.ValidateForBackend(nonTokenCounting)

        // --embedding-context-size requires --embedding-gguf and a positive integer value
        let embCtxWithoutGguf = ServerCliOptions.Parse([]string{"--embedding-context-size", "512"})
        Assert.Throws[NotSupportedException](() -> embCtxWithoutGguf.ValidateForBackend(DeterministicLogitBackend()))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerCliOptions.Parse([]string{"--embedding-context-size"}))
        Assert.Throws[ArgumentOutOfRangeException](
            () -> ServerCliOptions.Parse([]string{"--embedding-context-size", "0"})
        )

        // --embedding-model parses cleanly, requires --embedding-gguf, and defaults to nil (sharing --model)
        let withEmbModel = ServerCliOptions.Parse(
            []string{"--embedding-gguf", absEmbed, "--embedding-model", "custom-embed"}
        )
        Assert.Equal("custom-embed", withEmbModel.EmbeddingModel)
        withEmbModel.ValidateForBackend(nonTokenCounting)

        let embModelWithoutGguf = ServerCliOptions.Parse([]string{"--embedding-model", "custom-embed"})
        Assert.Throws[NotSupportedException](() -> embModelWithoutGguf.ValidateForBackend(DeterministicLogitBackend()))
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--embedding-model"}))
        Assert.Throws[ArgumentException](() -> ServerCliOptions.Parse([]string{"--embedding-model", "  "}))

        // Help text documents --embedding-gguf, --embedding-model, and --embedding-context-size
        Assert.Contains("--embedding-gguf", ServerCliOptions.HelpText())
        Assert.Contains("--embedding-model", ServerCliOptions.HelpText())
        Assert.Contains("--embedding-context-size", ServerCliOptions.HelpText())
    }

    @Fact
    public func LlamaEmbeddingRunner_ExpandedCapacity_ValidatesAndPreservesPerInputLimit() {
        LlamaEmbeddingRunner.ValidateTotalTokens(2048U, 0U)
        LlamaEmbeddingRunner.ValidateTotalTokens(2048U, 8192U)
        LlamaEmbeddingRunner.ValidateTotalTokens(2048U, LlamaEmbeddingCapacityOptions.MaxTotalTokens)
        for invalid in[]uint32{1U, 2047U, LlamaEmbeddingCapacityOptions.MaxTotalTokens + 1U, UInt32.MaxValue} {
            Assert.Throws[ArgumentOutOfRangeException](
                () -> LlamaEmbedder("missing.gguf", LlamaEmbeddingCapacityOptions(){TotalTokens = invalid})
            )
        }
        Assert.True(LlamaEmbeddingRunner.SupportsExpandedCapacity("gemma-embedding2", "none"))
        Assert.False(LlamaEmbeddingRunner.SupportsExpandedCapacity("gemma-embedding2", "longrope"))
        Assert.False(LlamaEmbeddingRunner.SupportsExpandedCapacity("unknown", "none"))
        let expanded = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            default,
            8192U,
            2048U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            IntPtr.Zero,
            IntPtr.Zero,
            0,
            0,
            true,
            64U
        )
        Assert.Equal(8192U, expanded.n_ctx)
        Assert.Equal(8192U, expanded.n_batch)
        Assert.Equal(8192U, expanded.n_ubatch)
        Assert.Equal(64U, expanded.n_seq_max)
        Assert.Equal(uint8(1), expanded.kv_unified)
        let (limit, chunking, _) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            false,
            false,
            2048,
            int32(expanded.n_batch),
            int32(expanded.n_ubatch)
        )
        Assert.Equal(2048, limit)
        Assert.False(chunking)
        let capped = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            default,
            2U,
            2U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            IntPtr.Zero,
            IntPtr.Zero,
            0,
            0,
            true,
            64U
        )
        Assert.Equal(2U, capped.n_seq_max)
        let overflow = LlamaEmbeddingRunner.PlanSequenceGroups([]int32{Int32.MaxValue - 1, 2}, 8, Int32.MaxValue)
        Assert.Equal(2, overflow.Length)
        let rows = Enumerable.Repeat(900, 8).ToArray()
        Assert.Equal(4, LlamaEmbeddingRunner.PlanSequenceGroups(rows, 8, 2048).Length)
        Assert.Equal(2, LlamaEmbeddingRunner.PlanSequenceGroups(rows, 8, 4096).Length)
        Assert.Single(LlamaEmbeddingRunner.PlanSequenceGroups(rows, 8, 8192))
    }

    @Fact
    public func LlamaEmbeddingRunner_BuildEmbeddingContextParams_ConfiguresIsolationAndAttention() {
        var baseParams LlamaContextParams = default
        baseParams.n_threads = 8
        baseParams.n_threads_batch = 8

        let decoderParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            4096U,
            1024U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            nint(0x1234),
            nint(0x5678),
            2,
            4
        )
        Assert.Equal(4096U, decoderParams.n_ctx)
        Assert.Equal(1024U, decoderParams.n_batch)
        Assert.Equal(1024U, decoderParams.n_ubatch)
        Assert.Equal(1U, decoderParams.n_seq_max)
        Assert.Equal(0U, decoderParams.n_outputs_max)
        Assert.Equal(0U, decoderParams.n_outputs_max_per_seq)
        Assert.Equal(uint8(1), decoderParams.embeddings)
        Assert.Equal(uint8(0), decoderParams.swa_full)
        Assert.Equal(LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN, decoderParams.pooling_type)
        Assert.Equal(LlamaCppInterop.LLAMA_ATTENTION_TYPE_UNSPECIFIED, decoderParams.attention_type)
        Assert.Equal(2, decoderParams.n_threads)
        Assert.Equal(4, decoderParams.n_threads_batch)

        // Non-causal decoder upgrade forces full-context batch/ubatch without changing attention override
        let nonCausalDecoderParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            4096U,
            512U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_MEAN,
            false,
            nil,
            nint(0x1234),
            nint(0x5678),
            0,
            0,
            true
        )
        Assert.Equal(4096U, nonCausalDecoderParams.n_batch)
        Assert.Equal(4096U, nonCausalDecoderParams.n_ubatch)

        let encoderParams = LlamaEmbeddingRunner.BuildEmbeddingContextParams(
            baseParams,
            512U,
            128U,
            LlamaCppInterop.LLAMA_POOLING_TYPE_CLS,
            true,
            nil,
            nint(0x1234),
            nint(0x5678),
            0,
            0
        )
        Assert.Equal(512U, encoderParams.n_ctx)
        Assert.Equal(512U, encoderParams.n_batch)
        Assert.Equal(512U, encoderParams.n_ubatch)
        Assert.Equal(LlamaCppInterop.LLAMA_ATTENTION_TYPE_NON_CAUSAL, encoderParams.attention_type)
        Assert.Equal(LlamaCppInterop.LLAMA_POOLING_TYPE_CLS, encoderParams.pooling_type)

        // Non-causal models (both encoder-only and bidirectional decoder embedders) never chunk;
        // chunking is reserved strictly for causal decoder models.
        let (causalMax, causalChunk, causalChunkSize) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            false,
            true,
            4096,
            512,
            512
        )
        Assert.Equal(4096, causalMax)
        Assert.True(causalChunk)
        Assert.Equal(512, causalChunkSize)

        let (bidirDecMax, bidirDecChunk, bidirDecChunkSize) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            false,
            false,
            4096,
            512,
            512
        )
        Assert.Equal(512, bidirDecMax)
        Assert.False(bidirDecChunk)
        Assert.Equal(512, bidirDecChunkSize)

        let (bidirUpgradedMax, bidirUpgradedChunk, bidirUpgradedChunkSize) =
        LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(false, false, 4096, 4096, 4096)
        Assert.Equal(4096, bidirUpgradedMax)
        Assert.False(bidirUpgradedChunk)
        Assert.Equal(4096, bidirUpgradedChunkSize)

        let (encMax, encChunk, encChunkSize) = LlamaEmbeddingRunner.ResolveSequenceEvaluationPlan(
            true,
            false,
            512,
            512,
            512
        )
        Assert.Equal(512, encMax)
        Assert.False(encChunk)
        Assert.Equal(512, encChunkSize)

        // LlamaEmbedder.TryCreate rejects invalid arguments and non-absolute paths in explicit mode
        Assert.Null(LlamaEmbedder.TryCreate("qwen3:0.6b", threads: -1))
        Assert.Null(LlamaEmbedder.TryCreate("qwen3:0.6b", explicitConfiguration: true))
    }

    @Fact
    public async func BoundFileHasher_StaysBoundAfterPathReplaceOrDelete_AndHonorsCancellation() {
        let scratchDir = MakeShortScratchDir("hsh")
        try {
            // 1. Replacing or deleting the pathname after opening never changes or empties the digest
            let originalPath = Path.Combine(scratchDir, "model.gguf")
            let originalBytes = [600000]uint8
            for i in 0 ... originalBytes.Length {
                originalBytes[i] = uint8((i * 31 + 7) & 0xFF)
            }
            File.WriteAllBytes(originalPath, originalBytes)
            let expectedHash = EmbeddingMath.ToLowerHex(System.Security.Cryptography.SHA256.HashData(originalBytes))

            let openedStream = BoundFileHasher.OpenForModelLoad(originalPath)
            let preSnapshot = BoundFileHasher.CaptureSnapshot(openedStream, originalPath)
            // Unchanged file passes post-load identity verification cleanly
            BoundFileHasher.VerifyPathMatchesBoundStream(openedStream, originalPath, preSnapshot)

            using let hasher = BoundFileHasher(openedStream, "TestModel")
            Assert.False(hasher.IsCached)
            Assert.True(hasher.HasOpenStream)

            // Replace the pathname after opening:
            // - On Unix, replacing the pathname succeeds, VerifyPathMatchesBoundStream rejects the swap
            //   with IOException, and BoundFileHasher still hashes the original bound inode.
            // - On Windows, FileShare.Read blocks deleting or overwriting the pathname at the OS level.
            let replacementPath = Path.Combine(scratchDir, "replacement.gguf")
            File.WriteAllBytes(replacementPath, Encoding.UTF8.GetBytes("completely different replacement GGUF bytes"))
            if !OperatingSystem.IsWindows() {
                File.Move(replacementPath, originalPath, true)
                Assert.Throws[IOException](
                    () -> BoundFileHasher.VerifyPathMatchesBoundStream(openedStream, originalPath, preSnapshot)
                )
            } else {
                Assert.Throws[IOException](() -> File.Delete(originalPath))
            }

            // 2. Cancellation during chunked hashing aborts cleanly without caching a partial digest
            using let cancelCts = CancellationTokenSource()
            var chunksSeen = 0
            hasher.OnChunkRead = () -> {
                chunksSeen = chunksSeen + 1
                if chunksSeen == 1 {
                    cancelCts.Cancel()
                }
            }
            await Assert.ThrowsAnyAsync[OperationCanceledException](() -> hasher.GetOrComputeHashAsync(cancelCts.Token))
            Assert.False(hasher.IsCached)
            Assert.True(hasher.HasOpenStream)

            // 3. Subsequent uncancelled hash rewinds the bound handle, matches original bytes, and closes the stream
            hasher.OnChunkRead = nil
            let computed = await hasher.GetOrComputeHashAsync(CancellationToken.None)
            Assert.Equal(expectedHash, computed)
            Assert.True(hasher.IsCached)
            Assert.False(hasher.HasOpenStream)
            Assert.Equal(expectedHash, hasher.GetOrComputeHash(CancellationToken.None))

            // 4. Queued caller waiting while another thread hashes cancels promptly
            let ms = MemoryStream(originalBytes)
            using let contended = BoundFileHasher(ms, "TestModel")
            using let enteredHash = ManualResetEventSlim(false)
            using let releaseHash = ManualResetEventSlim(false)
            contended.OnChunkRead = () -> {
                enteredHash.Set()
                releaseHash.Wait(5000)
            }
            let firstTask = Task.Run[string](() -> contended.GetOrComputeHash(CancellationToken.None))
            Assert.True(enteredHash.Wait(5000))

            using let waiterCts = CancellationTokenSource(50)
            await Assert.ThrowsAnyAsync[OperationCanceledException](
                () -> contended.GetOrComputeHashAsync(waiterCts.Token)
            )
            releaseHash.Set()
            let firstDigest = await firstTask
            Assert.Equal(expectedHash, firstDigest)
        } finally {
            try {
                if Directory.Exists(scratchDir) {
                    Directory.Delete(scratchDir, true)
                }
            } catch (Exception) { }
        }
    }

    @Fact
    public func BoundFileHasher_ResolveNativeLoadPath_PreservesSplitGgufPathname() {
        Assert.True(BoundFileHasher.IsSplitGgufPath("model-00001-of-00003.gguf"))
        Assert.True(BoundFileHasher.IsSplitGgufPath("/models/Qwen3-32B-Q4_K_M-00001-of-00004.GGUF"))
        Assert.False(BoundFileHasher.IsSplitGgufPath("model.gguf"))
        Assert.False(BoundFileHasher.IsSplitGgufPath("sha256-7f4030143c1c477224c5434f8272c662"))
        Assert.False(BoundFileHasher.IsSplitGgufPath("model-of-00003.gguf"))
        Assert.False(BoundFileHasher.IsSplitGgufPath("model-00001-of-.gguf"))
        Assert.False(BoundFileHasher.IsSplitGgufPath("model-00001-of-00003.bin"))

        let scratchDir = MakeShortScratchDir("spl")
        try {
            let splitPath = Path.Combine(scratchDir, "model-00001-of-00003.gguf")
            let singlePath = Path.Combine(scratchDir, "model.gguf")
            File.WriteAllBytes(splitPath, Encoding.UTF8.GetBytes("split shard 1"))
            File.WriteAllBytes(singlePath, Encoding.UTF8.GetBytes("single model"))

            using let splitStream = BoundFileHasher.OpenForModelLoad(splitPath)
            let (splitLoadPath, splitViaFd) = BoundFileHasher.ResolveNativeLoadPath(splitStream, splitPath)
            Assert.Equal(splitPath, splitLoadPath)
            Assert.False(splitViaFd)
            Assert.DoesNotContain("/proc/self/fd/", splitLoadPath)

            using let singleStream = BoundFileHasher.OpenForModelLoad(singlePath)
            let (singleLoadPath, singleViaFd) = BoundFileHasher.ResolveNativeLoadPath(singleStream, singlePath)
            if OperatingSystem.IsLinux() && File.Exists("/proc/self/fd/0") {
                Assert.True(singleViaFd)
                Assert.StartsWith("/proc/self/fd/", singleLoadPath)
            } else {
                Assert.Equal(singlePath, singleLoadPath)
                Assert.False(singleViaFd)
            }
        } finally {
            try {
                if Directory.Exists(scratchDir) {
                    Directory.Delete(scratchDir, true)
                }
            } catch (Exception) { }
        }
    }

    @Fact
    public async func BoundModelFiles_SplitGguf_BindsVerifiesAndHashesAllShardsDeterministically() {
        let scratchDir = MakeShortScratchDir("shd")
        try {
            let shard1 = Path.Combine(scratchDir, "model-00001-of-00002.gguf")
            let shard2 = Path.Combine(scratchDir, "model-00002-of-00002.gguf")
            File.WriteAllBytes(shard1, Encoding.UTF8.GetBytes("shard-one-weights-v1"))
            File.WriteAllBytes(shard2, Encoding.UTF8.GetBytes("shard-two-weights-v1"))

            // 1. Opening either shard resolves both shards in 1..2 order, preserves pathname, and produces
            //    the exact same deterministic combined digest regardless of which shard path was passed.
            var hashInitial = ""
            using let boundFrom1 = BoundModelFiles.OpenForModelLoad(shard1)
            Assert.True(boundFrom1.IsSplit)
            Assert.Equal(2, boundFrom1.ShardCount)
            Assert.Equal(shard1, boundFrom1.NativeLoadPath)
            Assert.False(boundFrom1.LoadedViaFileDescriptor)
            boundFrom1.VerifyAllAfterLoad()
            using let hasher1 = boundFrom1.DetachIntoHasher("TestSplit")
            hashInitial = await hasher1.GetOrComputeHashAsync(CancellationToken.None)
            Assert.Equal(64, hashInitial.Length)
            Assert.False(hasher1.HasOpenStream)

            using let boundFrom2 = BoundModelFiles.OpenForModelLoad(shard2)
            Assert.Equal(2, boundFrom2.ShardCount)
            let hashFrom2 = boundFrom2.ComputeCombinedHashAndDispose(CancellationToken.None)
            Assert.Equal(hashInitial, hashFrom2)

            // 2. Modifying sibling shard 2 changes the combined ModelHash while shard 1 is untouched.
            File.WriteAllBytes(shard2, Encoding.UTF8.GetBytes("shard-two-weights-v2-modified"))
            using let boundModified = BoundModelFiles.OpenForModelLoad(shard1)
            let hashModified = boundModified.ComputeCombinedHashAndDispose(CancellationToken.None)
            Assert.Equal(64, hashModified.Length)
            Assert.NotEqual(hashInitial, hashModified)

            // 3. Replacing sibling shard 2 between open and post-load verify fails VerifyAllAfterLoad
            //    on Unix (and is blocked by FileShare.Read on Windows).
            using let boundMidLoad = BoundModelFiles.OpenForModelLoad(shard1)
            let replacementShard2 = Path.Combine(scratchDir, "replacement-shard2.gguf")
            File.WriteAllBytes(replacementShard2, Encoding.UTF8.GetBytes("swapped-shard-two-mid-load"))
            if !OperatingSystem.IsWindows() {
                File.Move(replacementShard2, shard2, true)
                Assert.Throws[IOException](() -> boundMidLoad.VerifyAllAfterLoad())
            } else {
                Assert.Throws[IOException](() -> File.Delete(shard2))
            }
        } finally {
            try {
                if Directory.Exists(scratchDir) {
                    Directory.Delete(scratchDir, true)
                }
            } catch (Exception) { }
        }
    }
}
