package Cider.Tests

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import Xunit

public class GgufAndSelectiveHeadTests {
    @Fact
    public func GgufWriter_And_GgufFile_ParseSyntheticMetadataVocabularyAndTensors() {
        let ggufBytes = BuildTestSyntheticGguf()
        using let gguf = GgufFile.FromBytes(ggufBytes)

        Assert.Equal(3U, gguf.Version)
        Assert.Equal("qwen3", gguf.GetArchitecture())
        Assert.Equal(32, gguf.GetEmbeddingLength())
        Assert.Equal(10, gguf.GetVocabSize())
        Assert.Equal("cider-synthetic-qwen3", gguf.GetString("general.name"))

        let tokens = gguf.GetStringArray("tokenizer.ggml.tokens")
        Assert.Equal(10, tokens.Length)
        Assert.Equal("<|im_start|>", tokens[0])
        Assert.Equal("<|im_end|>", tokens[1])
        Assert.Equal("<think>", tokens[2])
        Assert.Equal("</think>", tokens[3])
        Assert.Equal("A", tokens[4])
        Assert.Equal("2", tokens[9])

        Assert.True(gguf.HasTensor("token_embd.weight"))
        Assert.True(gguf.HasTensor("output_norm.weight"))
        Assert.True(gguf.HasTensor("output.weight"))

        if let outInfo = gguf.TryGetTensor("output.weight") {
            Assert.Equal(GgmlType.F32, outInfo.Type)
            Assert.Equal(2, outInfo.Dimensions.Length)
            Assert.Equal(32UL, outInfo.Dimensions[0])
            Assert.Equal(10UL, outInfo.Dimensions[1])
            Assert.Equal(1280L, outInfo.ByteLength)
        } else {
            Assert.True(false)
        }

        Assert.Equal(GgmlType.Unknown, GgufFile.IntToGgmlType(999U))
        var threwUnknownType = false
        try {
            let _ = GgufFile.ComputeTensorByteLength([]uint64{32UL}, GgmlType.Unknown)
        } catch (NotSupportedException) {
            threwUnknownType = true
        }
        Assert.True(threwUnknownType)
    }

    @Fact
    public func Qwen3ManagedBackend_LayeredGguf_LoadsHeadGeometryAndScoresWithRopeAndGqa() {
        let tokens = []string{"A", "B"}
        let embdDim = 16
        let vocabSize = tokens.Length

        // Token embeddings: "A" is a +0.25 row and "B" a -0.25 row. Output rows are irrelevant here;
        // the attention weights below are zero so the residual stream passes the embedding through.
        let embdValues = [vocabSize * embdDim]float32
        let rowSigns = []float32{0.25F, -0.25F}
        for r in 0 ... vocabSize {
            for d in 0 ... embdDim {
                embdValues[r * embdDim + d] = rowSigns[r]
            }
        }
        let outValues = [vocabSize * embdDim]float32
        for i in 0 ... outValues.Length {
            outValues[i] = 0.01F
        }

        // Two compact layers with grouped-query geometry: 2 query heads of 16 dims sharing 1 KV head.
        let list = List[GgufSyntheticTensor]()
        list.Add(GgufWriter.CreateF32Tensor("token_embd.weight", []uint64{uint64(vocabSize), uint64(embdDim)}, embdValues))
        list.Add(GgufWriter.CreateF32Tensor("output.weight", []uint64{uint64(vocabSize), uint64(embdDim)}, outValues))
        for blk in 0 ... 2 {
            let prefix = "blk.$blk"
            let qValues = [32 * embdDim]float32
            let kValues = [16 * embdDim]float32
            let vValues = [16 * embdDim]float32
            let oValues = [embdDim * 32]float32
            for i in 0 ... qValues.Length {
                qValues[i] = 0.01F * float32((i % 5) - 2)
            }
            for i in 0 ... kValues.Length {
                kValues[i] = 0.01F * float32((i % 3) - 1)
            }
            list.Add(GgufWriter.CreateF32Tensor("$prefix.attn_q.weight", []uint64{32UL, uint64(embdDim)}, qValues))
            list.Add(GgufWriter.CreateF32Tensor("$prefix.attn_k.weight", []uint64{16UL, uint64(embdDim)}, kValues))
            list.Add(GgufWriter.CreateF32Tensor("$prefix.attn_v.weight", []uint64{16UL, uint64(embdDim)}, vValues))
            list.Add(GgufWriter.CreateF32Tensor("$prefix.attn_output.weight", []uint64{uint64(embdDim), 32UL}, oValues))
        }
        let tensors = [list.Count]GgufSyntheticTensor
        for i in 0 ... list.Count {
            tensors[i] = list[i]
        }

        let headMeta = map[string, uint32]{
            "qwen3.attention.head_count": 2U,
            "qwen3.attention.head_count_kv": 1U
        }
        let ggufBytes = GgufWriter.BuildSyntheticGguf(
            tokens,
            []string{},
            tensors,
            "qwen3",
            embdDim,
            32,
            nil,
            headMeta
        )

        using let backend = Qwen3ManagedBackend.FromBytes(ggufBytes)
        Assert.Equal(2, backend.LoadedLayerCount)

        // With zero V/O projections the residual stream passes the embedding through unchanged,
        // so the normalized hidden state must be the unit-scaled embedding row (+1 for "A", -1 for "B").
        let hiddenA = backend.ComputeNormalizedHiddenState([]int32{0})
        let hiddenB = backend.ComputeNormalizedHiddenState([]int32{1})
        for d in 0 ... embdDim {
            Assert.True(Math.Abs(hiddenA[d] - 1.0F) < 1e-3)
            Assert.True(Math.Abs(hiddenB[d] + 1.0F) < 1e-3)
        }

        // End-to-end decisions on the layered model stay well-formed (probabilities sum to 1).
        let client = DecisionClient(backend, "cider-synthetic-qwen3")
        let req = DecisionRequest.Create(
            "cider-synthetic-qwen3",
            "AB",
            NamedQuestion("route", Question.ChoiceFromKeys("Classify.", "A", "B"))
        )
        let resp = client.Decide(req)
        let ans = resp.GetAnswer("route")
        Assert.NotNull(ans)
        if let ca = ans {
            var total = 0.0
            for _, p in ca.ChoiceProbabilities {
                Assert.True(p >= 0.0)
                total = total + p
            }
            Assert.True(Math.Abs(total - 1.0) < 1e-9)
        }
    }

    @Fact
    public func Qwen3ManagedBackend_LayeredGguf_RejectsInconsistentHeadMetadata() {
        let tokens = []string{"A", "B"}
        let embdDim = 16
        let embdValues = [2 * embdDim]float32
        for i in 0 ... embdValues.Length {
            embdValues[i] = 0.25F
        }
        let qValues = [32 * embdDim]float32
        let kValues = [16 * embdDim]float32
        let oValues = [embdDim * 32]float32

        let tensors = []GgufSyntheticTensor{
            GgufWriter.CreateF32Tensor("token_embd.weight", []uint64{2UL, uint64(embdDim)}, embdValues),
            GgufWriter.CreateF32Tensor("output.weight", []uint64{2UL, uint64(embdDim)}, oValues),
            GgufWriter.CreateF32Tensor("blk.0.attn_q.weight", []uint64{32UL, uint64(embdDim)}, qValues),
            GgufWriter.CreateF32Tensor("blk.0.attn_k.weight", []uint64{16UL, uint64(embdDim)}, kValues),
            GgufWriter.CreateF32Tensor("blk.0.attn_v.weight", []uint64{16UL, uint64(embdDim)}, kValues),
            GgufWriter.CreateF32Tensor("blk.0.attn_output.weight", []uint64{uint64(embdDim), 32UL}, oValues)
        }

        // head_count_kv=2 with a single 16-row K projection is inconsistent and must be rejected
        // instead of silently scoring with a wrong head layout.
        let badMeta = map[string, uint32]{
            "qwen3.attention.head_count": 2U,
            "qwen3.attention.head_count_kv": 2U
        }
        var threw = false
        try {
            let bytes = GgufWriter.BuildSyntheticGguf(tokens, []string{}, tensors, "qwen3", embdDim, 32, nil, badMeta)
            let _ = Qwen3ManagedBackend.FromBytes(bytes)
        } catch (InvalidOperationException) {
            threw = true
        }
        Assert.True(threw)
    }

    @Fact
    public func GgufFile_RejectsOversizedDimensionsOffsetsAndOutOfRangeTensorSpans() {
        let tokens = []string{"A", "B"}
        let dims = []GgufSyntheticTensor{
            GgufWriter.CreateF32Tensor("token_embd.weight", []uint64{1UL, 2UL}, []float32{0.1F, 0.2F})
        }

        // A dimension above Int64.MaxValue must be rejected instead of wrapping negative.
        var threwDim = false
        try {
            let oversized = []GgufSyntheticTensor{
                GgufWriter.CreateF32Tensor("token_embd.weight", []uint64{uint64.MaxValue}, []float32{0.1F})
            }
            let bytes = GgufWriter.BuildSyntheticGguf(tokens, []string{}, oversized)
            let _ = GgufFile.FromBytes(bytes)
        } catch (InvalidDataException) {
            threwDim = true
        }
        Assert.True(threwDim)

        // A tensor whose declared dimensions span past the end of the file must be rejected.
        var threwSpan = false
        try {
            let spanning = []GgufSyntheticTensor{
                GgufWriter.CreateF32Tensor("token_embd.weight", []uint64{uint64(1024), uint64(1024)}, []float32{0.1F, 0.2F})
            }
            let bytes = GgufWriter.BuildSyntheticGguf(tokens, []string{}, spanning)
            let _ = GgufFile.FromBytes(bytes)
        } catch (InvalidDataException) {
            threwSpan = true
        }
        Assert.True(threwSpan)

        // A relative data offset above Int64.MaxValue must be rejected instead of wrapping negative.
        var threwOffset = false
        try {
            using let ms = MemoryStream()
            using let writer = BinaryWriter(ms, System.Text.Encoding.UTF8, true)
            writer.Write(GgufFile.Magic)
            writer.Write(3U)
            writer.Write(1UL) // one tensor
            writer.Write(0UL) // no metadata KV pairs
            writer.Write(uint64(0)) // empty tensor name
            writer.Write(uint32(1)) // one dimension
            writer.Write(uint64(1))
            writer.Write(GgufFile.ToTypeCode(GgmlType.F32))
            writer.Write(uint64.MaxValue) // relative offset beyond int64 range
            writer.Flush()
            let bytes = ms.ToArray()
            let _ = GgufFile.FromBytes(bytes)
        } catch (InvalidDataException) {
            threwOffset = true
        }
        Assert.True(threwOffset)
    }

    @Fact
    public func GgufTokenizer_EncodesSpecialTokens_And_EnforcesSingleTokenLabels() {
        let ggufBytes = BuildTestSyntheticGguf()
        using let gguf = GgufFile.FromBytes(ggufBytes)
        let tokenizer = GgufTokenizer.FromGguf(gguf)

        Assert.Equal(4, tokenizer.ResolveSingleTokenLabel("A"))
        Assert.Equal(5, tokenizer.ResolveSingleTokenLabel("B"))
        Assert.Equal(6, tokenizer.ResolveSingleTokenLabel("C"))
        Assert.Equal(7, tokenizer.ResolveSingleTokenLabel("0"))
        Assert.Equal(8, tokenizer.ResolveSingleTokenLabel("1"))
        Assert.Equal(9, tokenizer.ResolveSingleTokenLabel("2"))

        let encoded = tokenizer.Encode("<|im_start|>A<|im_end|><think></think>B", true)
        Assert.Equal(6, encoded.Length)
        Assert.Equal(0, encoded[0])
        Assert.Equal(4, encoded[1])
        Assert.Equal(1, encoded[2])
        Assert.Equal(2, encoded[3])
        Assert.Equal(3, encoded[4])
        Assert.Equal(5, encoded[5])

        let decoded = tokenizer.Decode(encoded)
        Assert.Equal("<|im_start|>A<|im_end|><think></think>B", decoded)

        var threwMulti = false
        try {
            tokenizer.ResolveSingleTokenLabel("AB")
        } catch (ex DecisionValidationException) {
            threwMulti = true
            Assert.Equal(422, ex.StatusCode)
        }
        Assert.True(threwMulti)

        var threwEmpty = false
        try {
            tokenizer.ResolveSingleTokenLabel("")
        } catch (ex DecisionValidationException) {
            threwEmpty = true
            Assert.Equal(422, ex.StatusCode)
        }
        Assert.True(threwEmpty)

        // Long whitespace-free run (>256 chars) is chunked in linear time and round-trips cleanly
        let longRun = String('A', 600)
        let longIds = tokenizer.Encode(longRun, false)
        Assert.Equal(600, longIds.Length)
        Assert.Equal(longRun, tokenizer.Decode(longIds))
    }

    @Fact
    public func SelectiveLmHead_DotRow_And_ComputeCandidateLogits_MatchAcrossAllQuantizationFormats() {
        let embdDim = 32
        let rowCount = 3
        let weights = [rowCount * embdDim]float32
        let hidden = [embdDim]float32

        for d in 0 ... embdDim {
            hidden[d] = float32((d % 7) - 3) * 0.25F
            weights[d] = float32((d % 5) - 2) * 0.20F
            weights[embdDim + d] = float32(d - 16) * 0.05F
            weights[2 * embdDim + d] = if d % 2 == 0 {
                0.35F
            } else {
                -0.15F
            }
        }

        let expected = [rowCount]float64
        for r in 0 ... rowCount {
            var sum = 0.0
            for d in 0 ... embdDim {
                sum = sum + float64(weights[r * embdDim + d] * hidden[d])
            }
            expected[r] = sum
        }

        let candidateIds = []int32{0, 1, 2}

        let f32Bytes = GgufWriter.EncodeF32(weights)
        let f32Logits = SelectiveLmHead.ComputeCandidateLogits(f32Bytes, embdDim, GgmlType.F32, hidden, candidateIds)

        let f16Bytes = GgufWriter.EncodeF16(weights)
        let f16Logits = SelectiveLmHead.ComputeCandidateLogits(f16Bytes, embdDim, GgmlType.F16, hidden, candidateIds)

        let bf16Bytes = GgufWriter.EncodeBF16(weights)
        let bf16Logits = SelectiveLmHead.ComputeCandidateLogits(bf16Bytes, embdDim, GgmlType.BF16, hidden, candidateIds)

        let q8Bytes = GgufWriter.EncodeQ8_0(weights)
        let q8Logits = SelectiveLmHead.ComputeCandidateLogits(q8Bytes, embdDim, GgmlType.Q8_0, hidden, candidateIds)

        let q4Bytes = GgufWriter.EncodeQ4_0(weights)
        let q4Logits = SelectiveLmHead.ComputeCandidateLogits(q4Bytes, embdDim, GgmlType.Q4_0, hidden, candidateIds)

        for r in 0 ... rowCount {
            Assert.True(Math.Abs(f32Logits[r] - expected[r]) < 1e-5)
            Assert.True(Math.Abs(f16Logits[r] - expected[r]) < 1e-2)
            Assert.True(Math.Abs(bf16Logits[r] - expected[r]) < 2e-2)
            Assert.True(Math.Abs(q8Logits[r] - expected[r]) < 5e-2)
            Assert.True(Math.Abs(q4Logits[r] - expected[r]) < 0.35)
        }
    }

    @Fact
    public func Qwen3ManagedBackend_EvaluatesMultiQuestionRequest_EndToEnd() {
        let ggufBytes = BuildTestSyntheticGguf()
        using let backend = Qwen3ManagedBackend.FromBytes(ggufBytes)
        let client = DecisionClient(backend, "cider-synthetic-qwen3")

        let req = DecisionRequest.Create(
            "cider-synthetic-qwen3",
            "Order #1024 was delivered on time and the customer is delighted.",
            NamedQuestion(
                "sentiment",
                Question.ChoiceFromKeys("Classify sentiment.", "positive", "neutral", "negative")
            ),
            NamedQuestion(
                "satisfaction",
                Question.Score("Rate customer satisfaction.", "Unhappy", "Okay", "Delighted")
            ),
            NamedQuestion("resolved", Question.Noul("Was the order delivered?", "Delivered on time", "Not delivered"))
        )

        let resp = client.Decide(req)
        Assert.Equal("cider-synthetic-qwen3", resp.Model)
        Assert.Equal(3, resp.Answers.Length)
        Assert.Equal(3, resp.Usage.Branches)
        Assert.True(resp.Usage.InputTokens > 0)
        Assert.True(resp.Usage.CachedTokens > 0)
        Assert.True(resp.Usage.MinObservedLabelMass > 0.20)

        let choiceAns = resp.GetAnswer("sentiment")
        Assert.NotNull(choiceAns)
        if let ca = choiceAns {
            Assert.Equal(QuestionKind.Choice, ca.Kind)
            Assert.Equal("positive", ca.SelectedChoice)
            Assert.True(ca.ChoiceProbabilities["positive"] > ca.ChoiceProbabilities["neutral"])
            Assert.True(ca.ChoiceProbabilities["neutral"] > ca.ChoiceProbabilities["negative"])
            Assert.True(ca.Confidence > 0.5)
        }

        let scoreAns = resp.GetAnswer("satisfaction")
        Assert.NotNull(scoreAns)
        if let sa = scoreAns {
            Assert.Equal(QuestionKind.Score, sa.Kind)
            Assert.True(sa.ScoreValue > 1.5)
            Assert.True(sa.ScoreProbabilities["2"] > sa.ScoreProbabilities["1"])
            Assert.True(sa.ScoreProbabilities["1"] > sa.ScoreProbabilities["0"])
        }

        let noulAns = resp.GetAnswer("resolved")
        Assert.NotNull(noulAns)
        if let na = noulAns {
            Assert.Equal(QuestionKind.Noul, na.Kind)
            Assert.True(na.NoulValue > 0.75)
        }

        // Verify Question Independence (Issue #7 item 3):
        // Evaluating each question in an isolated 1-question Decide call yields identical probabilities
        // to the multi-question shared-prefix batch (using PromptPolicy.Tev1 / Decider where system prompt
        // does not embed the sibling question list, or comparing reordered multi-question batches).
        let reqBatchForward = DecisionRequest.Create(
            "cider-synthetic-qwen3",
            "Order #1024 was delivered on time and the customer is delighted.",
            NamedQuestion(
                "sentiment",
                Question.ChoiceFromKeys("Classify sentiment.", "positive", "neutral", "negative")
            ),
            NamedQuestion("resolved", Question.Noul("Was the order delivered?", "Delivered on time", "Not delivered"))
        )
        reqBatchForward.Options.Policy = PromptPolicy.Tev1

        let reqBatchReversed = DecisionRequest.Create(
            "cider-synthetic-qwen3",
            "Order #1024 was delivered on time and the customer is delighted.",
            NamedQuestion("resolved", Question.Noul("Was the order delivered?", "Delivered on time", "Not delivered")),
            NamedQuestion(
                "sentiment",
                Question.ChoiceFromKeys("Classify sentiment.", "positive", "neutral", "negative")
            )
        )
        reqBatchReversed.Options.Policy = PromptPolicy.Tev1

        let reqSingleChoice = DecisionRequest.Create(
            "cider-synthetic-qwen3",
            "Order #1024 was delivered on time and the customer is delighted.",
            NamedQuestion(
                "sentiment",
                Question.ChoiceFromKeys("Classify sentiment.", "positive", "neutral", "negative")
            )
        )
        reqSingleChoice.Options.Policy = PromptPolicy.Tev1

        let respFwd = client.Decide(reqBatchForward)
        let respRev = client.Decide(reqBatchReversed)
        let respSingle = client.Decide(reqSingleChoice)

        let pBatchFwd = respFwd.GetAnswer("sentiment")!!.ChoiceProbabilities["positive"]
        let pBatchRev = respRev.GetAnswer("sentiment")!!.ChoiceProbabilities["positive"]
        let pSingle = respSingle.GetAnswer("sentiment")!!.ChoiceProbabilities["positive"]
        Assert.Equal(pSingle, pBatchFwd, 12)
        Assert.Equal(pSingle, pBatchRev, 12)
    }

    private func BuildTestSyntheticGguf()[]uint8 {
        let tokens = []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "A", "B", "C", "0", "1", "2"}
        let embdDim = 32
        let vocabSize = tokens.Length

        let embdValues = [vocabSize * embdDim]float32
        for i in 0 ... embdValues.Length {
            embdValues[i] = 0.25F
        }

        let normValues = [embdDim]float32
        for d in 0 ... embdDim {
            normValues[d] = 1.0F
        }

        // Row values per token:
        // Special tokens (0..3) get -0.5F so label tokens (4..9) hold almost all probability mass.
        // "A" (4) > "B" (5) > "C" (6), and "2" (9) > "1" (8) > "0" (7).
        let rowScales = []float32{-0.5F, -0.5F, -0.5F, -0.5F, 0.10F, 0.05F, 0.01F, 0.01F, 0.05F, 0.10F}
        let outValues = [vocabSize * embdDim]float32
        for r in 0 ... vocabSize {
            let scale = rowScales[r]
            for d in 0 ... embdDim {
                outValues[r * embdDim + d] = scale
            }
        }

        let dims2d = []uint64{uint64(embdDim), uint64(vocabSize)}
        let dims1d = []uint64{uint64(embdDim)}

        let tensors = []GgufSyntheticTensor{
            GgufWriter.CreateF32Tensor("token_embd.weight", dims2d, embdValues),
            GgufWriter.CreateF32Tensor("output_norm.weight", dims1d, normValues),
            GgufWriter.CreateF32Tensor("output.weight", dims2d, outValues)
        }

        let extras = map[string, string]{"general.name": "cider-synthetic-qwen3"}

        return GgufWriter.BuildSyntheticGguf(tokens, []string{}, tensors, "qwen3", embdDim, 32, extras)
    }
}
