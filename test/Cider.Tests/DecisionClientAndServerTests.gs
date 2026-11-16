package Cider.Tests

import Cider
import Cider.Server
import System
import System.Collections.Generic
import System.IO
import Xunit

public class DecisionClientAndServerTests {
    @Fact
    public func DecisionClient_MultiQuestionFanOut_And_CachedTokensAccounting() {
        let backend = DeterministicLogitBackend()
        backend.SimulatedSharedPrefixTokens = 100
        backend.SimulatedSuffixTokens = 20
        backend.SetQuestionLogits("q_choice", map[string, float64]{"cat": 3.0, "dog": 1.0, "bird": 0.0})
        backend.SetQuestionLogits("q_score", map[string, float64]{"0": 0.0, "1": 1.0, "2": 3.5})
        backend.SetQuestionLogits("q_noul", map[string, float64]{"true": 2.5, "false": 0.5})

        let client = DecisionClient(backend, "jev-latest")
        let req = DecisionRequest.Create(
            "jev-latest",
            "The pet purrs and chases mice.",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("Which animal?", "cat", "dog", "bird")),
            NamedQuestion("q_score", Question.Score("How feline is it?", "Not at all", "Somewhat", "Definitely")),
            NamedQuestion("q_noul", Question.Noul("Is it an indoor pet?", "Yes", "No"))
        )
        req.Options.IncludeRawLogits = true

        let resp = client.Decide(req)
        Assert.Equal(3, resp.Answers.Length)
        Assert.Equal(3, resp.Usage.Branches)
        Assert.Equal(360, resp.Usage.InputTokens)
        Assert.Equal(200, resp.Usage.CachedTokens)

        let choiceAns = resp.GetAnswer("q_choice")
        Assert.NotNull(choiceAns)
        if let ca = choiceAns {
            Assert.Equal("cat", ca.SelectedChoice)
            Assert.NotNull(ca.RawLogits)
        }

        let scoreAns = resp.GetAnswer("q_score")
        Assert.NotNull(scoreAns)
        if let sa = scoreAns {
            Assert.True(sa.ScoreValue > 1.7)
            Assert.Equal("Definitely", sa.ScoreLegend["2"])
        }

        let noulAns = resp.GetAnswer("q_noul")
        Assert.NotNull(noulAns)
        if let na = noulAns {
            Assert.True(na.NoulValue > 0.85)
        }
    }

    @Fact
    public func DecisionClient_TwoPermutations_CancelsFirstSlotPositionBias() {
        let backend = DeterministicLogitBackend()
        backend.PositionBiasFirstSlot = 1.5
        backend.SetQuestionLogits("winner", map[string, float64]{"option_first": 1.0, "option_second": 2.0})

        let client = DecisionClient(backend, "jev-latest")

        let reqSingle = DecisionRequest.Create(
            "jev-latest",
            "Evaluate candidates.",
            NamedQuestion("winner", Question.ChoiceFromKeys("Pick best option", "option_first", "option_second"))
        )
        reqSingle.Options.Permutations = 1
        let respSingle = client.Decide(reqSingle)
        let singleAns = respSingle.Answers[0].Result
        Assert.Equal("option_first", singleAns.SelectedChoice)

        let reqPermuted = DecisionRequest.Create(
            "jev-latest",
            "Evaluate candidates.",
            NamedQuestion("winner", Question.ChoiceFromKeys("Pick best option", "option_first", "option_second"))
        )
        reqPermuted.Options.Permutations = 2
        let respPermuted = client.Decide(reqPermuted)
        let permAns = respPermuted.Answers[0].Result
        Assert.Equal(2, respPermuted.Usage.Branches)
        Assert.Equal("option_second", permAns.SelectedChoice)
        Assert.True(permAns.ChoiceProbabilities["option_second"] > permAns.ChoiceProbabilities["option_first"])
    }

    @Fact
    public func DecisionClient_CyclicNWayPermutations_And_LabelBiases_CancelMultiSlotPositionBias() {
        // Outer slots A (0) and D (3) have a strong +2.0 position bias while middle slots B (1) and C (2) have -1.0.
        // Candidate "c_mid" (initially at index 2, slot C) has the highest true semantic logit (2.4 vs 2.0),
        // but 2-permutation reversal only swaps (0 <-> 3) and (1 <-> 2), so "c_mid" never visits slots A or D!
        let backend = DeterministicLogitBackend()
        backend.SlotPositionBiases = []float64{2.0, -1.0, -1.0, 2.0}
        backend.SetQuestionLogits("q4", map[string, float64]{"a_edge": 2.0, "b_mid": 1.8, "c_mid": 2.4, "d_edge": 1.9})

        let client = DecisionClient(backend, "jev-latest")

        // 1. With Permutations = 1 or Permutations = 2 (reverse only), outer-slot bias makes "a_edge" win falsely
        let reqPerm2 = DecisionRequest.Create(
            "jev-latest",
            "State for 4-way choice",
            NamedQuestion("q4", Question.ChoiceFromKeys("Select best", "a_edge", "b_mid", "c_mid", "d_edge"))
        )
        reqPerm2.Options.Permutations = 2
        let respPerm2 = client.Decide(reqPerm2)
        Assert.Equal(2, respPerm2.Usage.Branches)
        Assert.Equal("a_edge", respPerm2.Answers[0].Result.SelectedChoice)

        // 2. With Permutations = 4 (cyclic N-way rotation), every candidate visits A, B, C, and D once -> "c_mid" wins
        let reqPerm4 = DecisionRequest.Create(
            "jev-latest",
            "State for 4-way choice",
            NamedQuestion("q4", Question.ChoiceFromKeys("Select best", "a_edge", "b_mid", "c_mid", "d_edge"))
        )
        reqPerm4.Options.Permutations = 4
        let respPerm4 = client.Decide(reqPerm4)
        Assert.Equal(4, respPerm4.Usage.Branches)
        Assert.Equal("c_mid", respPerm4.Answers[0].Result.SelectedChoice)

        // 3. With Permutations = 1 + calibrated ChoiceLabelBiases, single-branch scoring also recovers "c_mid"
        let reqBiasedCal = DecisionRequest.Create(
            "jev-latest",
            "State for 4-way choice",
            NamedQuestion("q4", Question.ChoiceFromKeys("Select best", "a_edge", "b_mid", "c_mid", "d_edge"))
        )
        reqBiasedCal.Options.Permutations = 1
        reqBiasedCal.Options.ChoiceLabelBiases = []float64{2.0, -1.0, -1.0, 2.0}
        let respBiasedCal = client.Decide(reqBiasedCal)
        Assert.Equal(1, respBiasedCal.Usage.Branches)
        Assert.Equal("c_mid", respBiasedCal.Answers[0].Result.SelectedChoice)
    }

    @Fact
    public func DecisionClient_LowLabelMass_ThrowsException_And_TryDecideFailsClosed() {
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLabelMass("q1", 0.01)

        let client = DecisionClient(backend, "jev-latest")
        let req = DecisionRequest.Create(
            "jev-latest",
            "Unintelligible state",
            NamedQuestion("q1", Question.ChoiceFromKeys("Pick one", "yes", "no"))
        )
        req.Options.MinLabelMass = 0.05

        var caughtLowMass = false
        try {
            client.Decide(req)
        } catch (ex LowLabelMassException) {
            caughtLowMass = true
            Assert.Equal("q1", ex.QuestionId)
            Assert.Equal(0.01, ex.ObservedMass, 6)
            Assert.Equal(0.05, ex.RequiredMass, 6)
        }
        Assert.True(caughtLowMass)

        let failClosed = client.TryDecide(req)
        Assert.Null(failClosed)
    }

    @Fact
    public func SystemOneServer_Health_Models_And_DecisionEndpoints_ReturnExpectedResponses() {
        let backend = DeterministicLogitBackend()
        backend.SetQuestionLogits("c1", map[string, float64]{"approve": 3.0, "reject": 0.5})
        backend.SetQuestionLogits("s1", map[string, float64]{"0": 0.1, "1": 0.5, "2": 2.5})
        backend.SetQuestionLogits("n1", map[string, float64]{"true": 2.2, "false": 0.2})

        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")

        let (healthStatus, _, healthBody) = server.HandleRawRequest("GET", "/health")
        Assert.Equal(200, healthStatus)
        Assert.Contains("\"status\":\"ok\"", healthBody)

        let (modelsStatus, _, modelsBody) = server.HandleRawRequest("GET", "/v1/models")
        Assert.Equal(200, modelsStatus)
        Assert.Contains("\"jev-1.13.0\"", modelsBody)

        let reqObj = DecisionRequest.Create(
            "jev-latest",
            "Loan application has strong credit history.",
            NamedQuestion("c1", Question.ChoiceFromKeys("Decision?", "approve", "reject")),
            NamedQuestion("s1", Question.Score("Credit quality?", "Poor", "Fair", "Excellent")),
            NamedQuestion("n1", Question.Noul("Is applicant eligible?", "Eligible", "Ineligible"))
        )
        let wireJson = SystemOneHttpBackend.SerializeSystemOneRequest(reqObj)

        let (sysStatus, sysHeaders, sysBody) = server.HandleRawRequest("POST", "/v1/systemone", nil, wireJson)
        Assert.Equal(200, sysStatus)
        Assert.True(sysHeaders.ContainsKey("x-systemone-label-mass"))
        Assert.Equal("3", sysHeaders["x-systemone-branches"])
        Assert.True(sysHeaders.ContainsKey("x-systemone-cached-tokens"))

        let parsedResp = SystemOneHttpBackend.ParseSystemOneResponse(sysBody, reqObj)
        Assert.Equal("jev-1.13.0", parsedResp.Model)
        Assert.Equal("approve", parsedResp.GetAnswer("c1")!!.SelectedChoice)
        Assert.True(parsedResp.GetAnswer("s1")!!.ScoreValue > 1.5)
        Assert.True(parsedResp.GetAnswer("n1")!!.NoulValue > 0.80)

        let (clsStatus, _, clsBody) = server.HandleRawRequest("POST", "/v1/classifier", nil, wireJson)
        Assert.Equal(200, clsStatus)
        Assert.Contains("\"approve\"", clsBody)
    }

    @Fact
    public func SystemOneServer_ErrorContract_MatchesJev113StatusCodes() {
        let backend = DeterministicLogitBackend()
        let client = DecisionClient(backend, "jev-1.13.0")
        using let server = SystemOneServer(client, "jev-1.13.0")
        server.EnforceModelId = true

        // 400 on missing model or unsupported model "jev-9"
        let (sMissingModel, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"state\":\"x\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"
        )
        Assert.Equal(400, sMissingModel)

        let (sJev9, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"model\":\"jev-9\",\"state\":\"x\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"
        )
        Assert.Equal(400, sJev9)

        // 401 on invalid Bearer token when ApiKey is configured
        server.ApiKey = "secret-token-123"
        let (sUnauth, _, _) = server.HandleRawRequest("GET", "/health", "Bearer wrong-token")
        Assert.Equal(401, sUnauth)
        let (sAuthOk, _, _) = server.HandleRawRequest("GET", "/health", "Bearer secret-token-123")
        Assert.Equal(200, sAuthOk)
        server.ApiKey = nil

        // 422 on missing state/questions or unknown question field
        let (sMissingState, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"model\":\"jev-latest\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"
        )
        Assert.Equal(422, sMissingState)

        let (sMissingQuestions, _, _) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"model\":\"jev-latest\",\"state\":\"hello\"}"
        )
        Assert.Equal(422, sMissingQuestions)

        let (sUnknownField, _, unknownBody) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"model\":\"jev-latest\",\"state\":\"hello\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"ok?\",\"bogus\":123}}}"
        )
        Assert.Equal(422, sUnknownField)
        Assert.Contains("Unknown field", unknownBody)

        // 502 on low label mass
        backend.SetQuestionLabelMass("q_low", 0.001)
        let (sLowMass, _, lowMassBody) = server.HandleRawRequest(
            "POST",
            "/v1/systemone",
            nil,
            "{\"model\":\"jev-latest\",\"state\":\"hello\",\"questions\":{\"q_low\":{\"type\":\"noul\",\"instructions\":\"ok?\"}}}"
        )
        Assert.Equal(502, sLowMass)
        Assert.Contains("Low label mass", lowMassBody)
    }

    @Fact
    public func OllamaBlobResolver_ResolvesManifestFromFixtureDirectory() {
        let fixtureRoot = Path.Combine(
            Directory.GetCurrentDirectory(),
            "ollama-fixture-" + Guid.NewGuid().ToString("N")
        )
        try {
            let blobsDir = Path.Combine(fixtureRoot, "blobs")
            let manifestDir = Path.Combine(fixtureRoot, "manifests", "registry.ollama.ai", "library", "qwen3")
            Directory.CreateDirectory(blobsDir)
            Directory.CreateDirectory(manifestDir)

            let digestHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            let expectedBlobPath = Path.Combine(blobsDir, "sha256-" + digestHex)
            File.WriteAllBytes(expectedBlobPath, []uint8{0x47, 0x47, 0x55, 0x46})

            let manifestPath = Path.Combine(manifestDir, "0.6b")
            let manifestJson = "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":\"application/vnd.ollama.image.model\",\"digest\":\"sha256:" +
                digestHex +
                "\",\"size\":4}]}"
            File.WriteAllText(manifestPath, manifestJson)

            let resolved = OllamaBlobResolver.TryResolveGgufPath("qwen3:0.6b", fixtureRoot)
            Assert.NotNull(resolved)
            Assert.Equal(expectedBlobPath, resolved)

            let directResolved = OllamaBlobResolver.TryResolveGgufPath(expectedBlobPath, fixtureRoot)
            Assert.Equal(Path.GetFullPath(expectedBlobPath), directResolved)

            let missing = OllamaBlobResolver.TryResolveGgufPath("nonexistent:latest", fixtureRoot)
            Assert.Null(missing)
        } finally {
            if Directory.Exists(fixtureRoot) {
                Directory.Delete(fixtureRoot, true)
            }
        }

        let defaultRoot = OllamaBlobResolver.GetDefaultModelsRoot()
        Assert.True(defaultRoot.Length > 0)
        if Directory.Exists(defaultRoot) {
            let missingInLocal = OllamaBlobResolver.TryResolveGgufPath(
                "nonexistent-cider-test-model:latest",
                defaultRoot
            )
            Assert.Null(missingInLocal)
        }
    }
}
