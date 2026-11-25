package Cider.Tests

import Cider
import Cider.Server
import System
import System.Collections.Generic
import System.IO
import System.Text
import System.Text.Json
import System.Threading
import System.Threading.Tasks
import Xunit

public class CalibrationWorkflowTests {
    private const HashA string = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    private const HashB string = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"

    // Minimal ILogitBackend that intentionally does NOT implement IModelIdentityProvider.
    private class UnidentifiedBackend : ILogitBackend {
        public func Name() string -> "unidentified"

        public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
            let results = [batch.Branches.Length]BranchLogitResult
            for i in 0 ... batch.Branches.Length {
                let br = batch.Branches[i]
                let logits = [br.Labels.Length]float64
                for k in 0 ... br.Labels.Length {
                    logits[k] = float64(br.Labels.Length - k)
                }
                let r = BranchLogitResult()
                r.QuestionId = br.QuestionId
                r.PermutationIndex = br.PermutationIndex
                r.LabelLogits = logits
                r.ObservedLabelMass = 0.99
                results[i] = r
            }
            let batchRes = BatchScoreResult()
            batchRes.ModelVersion = "unidentified-v1"
            batchRes.BranchResults = results
            return batchRes
        }
    }

    private func CreateScratchDir(name string) string {
        let dir = Path.Combine(AppContext.BaseDirectory, "cal-test-$name-${Guid.NewGuid():N}")
        Directory.CreateDirectory(dir)
        return dir
    }

    private func CleanupDir(dir string) {
        try {
            if Directory.Exists(dir) {
                Directory.Delete(dir, true)
            }
        } catch (Exception) { }
    }

    @Fact
    public func Fit_Save_Load_And_Apply_Reproduces_Choice_Score_And_Noul_Probabilities_Exactly() {
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "cal-unit-v1"
        backend.ModelHash = HashA
        backend.SlotPositionBiases = []float64{0.9, -0.3, -0.6}

        let choiceLogits = map[string, map[string, float64]]{
            "c0": map[string, float64]{"billing": 3.4, "tech": 0.2, "sales": -1.1},
            "c1": map[string, float64]{"billing": 3.8, "tech": 0.6, "sales": -0.9},
            "c2": map[string, float64]{"billing": 2.9, "tech": 1.8, "sales": -0.4},
            "c3": map[string, float64]{"billing": 0.4, "tech": 3.2, "sales": -0.5},
            "c4": map[string, float64]{"billing": -0.2, "tech": 3.6, "sales": 0.3},
            "c5": map[string, float64]{"billing": 1.1, "tech": 1.9, "sales": 0.2},
            "c6": map[string, float64]{"billing": -0.5, "tech": 0.2, "sales": 3.5},
            "c7": map[string, float64]{"billing": 0.1, "tech": -0.3, "sales": 3.1},
            "c8": map[string, float64]{"billing": 1.5, "tech": 0.8, "sales": 1.2}
        }
        let scoreLogits = map[string, map[string, float64]]{
            "s0": map[string, float64]{"0": 3.5, "1": 0.4, "2": -1.2},
            "s1": map[string, float64]{"0": 2.2, "1": 1.3, "2": -0.8},
            "s2": map[string, float64]{"0": 0.2, "1": 3.1, "2": 0.4},
            "s3": map[string, float64]{"0": -0.1, "1": 2.4, "2": 1.5},
            "s4": map[string, float64]{"0": -1.0, "1": 0.5, "2": 3.7},
            "s5": map[string, float64]{"0": -0.4, "1": 1.7, "2": 2.1}
        }
        // Systematically biased positive binary Noul logits (requires Platt bias + temperature)
        let noulLogits = map[string, map[string, float64]]{
            "n0": map[string, float64]{"true": 3.2, "false": 0.0},
            "n1": map[string, float64]{"true": 2.6, "false": 0.0},
            "n2": map[string, float64]{"true": 2.1, "false": 0.0},
            "n3": map[string, float64]{"true": 1.8, "false": 0.0},
            "n4": map[string, float64]{"true": 1.0, "false": 0.0},
            "n5": map[string, float64]{"true": 0.8, "false": 0.0},
            "n6": map[string, float64]{"true": 0.5, "false": 0.0},
            "n7": map[string, float64]{"true": 0.2, "false": 0.0}
        }

        backend.LogitProvider = (qid, state) -> {
            let key = state.TextValue
            if qid == "dept" {
                if choiceLogits.TryGetValue(key, out let m) {
                    return m
                }
            } else if qid == "urg" {
                if scoreLogits.TryGetValue(key, out let m) {
                    return m
                }
            } else if qid == "refund" {
                if noulLogits.TryGetValue(key, out let m) {
                    return m
                }
            }
            return nil
        }

        let choiceQ = Question.Choice(
            "Route the ticket.",
            ChoiceOption("billing", "Billing"),
            ChoiceOption("tech", "Tech"),
            ChoiceOption("sales", "Sales")
        )
        let scoreQ = Question.Score("Rate urgency.", "Low", "Medium", "High")
        let noulQ = Question.Noul("Is a refund requested?")

        let examples = []CalibrationExample{
            CalibrationExample.Choice("dept", "c0", choiceQ, "billing"),
            CalibrationExample.Choice("dept", "c1", choiceQ, "billing"),
            CalibrationExample.Choice("dept", "c2", choiceQ, "tech"),
            CalibrationExample.Choice("dept", "c3", choiceQ, "tech"),
            CalibrationExample.Choice("dept", "c4", choiceQ, "tech"),
            CalibrationExample.Choice("dept", "c5", choiceQ, "billing"),
            CalibrationExample.Choice("dept", "c6", choiceQ, "sales"),
            CalibrationExample.Choice("dept", "c7", choiceQ, "sales"),
            CalibrationExample.Choice("dept", "c8", choiceQ, "sales"),
            CalibrationExample.Score("urg", "s0", scoreQ, 0),
            CalibrationExample.Score("urg", "s1", scoreQ, 1),
            CalibrationExample.Score("urg", "s2", scoreQ, 1),
            CalibrationExample.Score("urg", "s3", scoreQ, 2),
            CalibrationExample.Score("urg", "s4", scoreQ, 2),
            CalibrationExample.Score("urg", "s5", scoreQ, 1),
            CalibrationExample.Noul("refund", "n0", noulQ, true),
            CalibrationExample.Noul("refund", "n1", noulQ, true),
            CalibrationExample.Noul("refund", "n2", noulQ, true),
            CalibrationExample.Noul("refund", "n3", noulQ, true),
            CalibrationExample.Noul("refund", "n4", noulQ, false),
            CalibrationExample.Noul("refund", "n5", noulQ, false),
            CalibrationExample.Noul("refund", "n6", noulQ, false),
            CalibrationExample.Noul("refund", "n7", noulQ, false)
        }

        let fitClient = DecisionClient(backend, "cal-unit-v1")
        let fitOpts = CalibrationFitOptions()
        fitOpts.Policy = PromptPolicy.StateFirstV1
        fitOpts.Layout = PromptLayout.Llama3
        fitOpts.FitLabelBiases = true
        fitOpts.FitNoulBias = true
        fitOpts.Permutations = 1
        fitOpts.TargetSelectiveAccuracy = 0.85

        let detailed = CalibrationWorkflow.FitDetailed(fitClient, examples, fitOpts)
        let profile = detailed.Profile

        Assert.Equal(1, profile.SchemaVersion)
        Assert.Equal(HashA, profile.ModelHash)
        Assert.Equal("llama3", profile.PromptLayout)
        Assert.Equal(PromptPolicy.StateFirstV1, profile.PromptPolicy)
        Assert.Equal(3, profile.Entries.Count)

        let deptEntry = profile.GetEntry("dept")!!
        let urgEntry = profile.GetEntry("urg")!!
        let refundEntry = profile.GetEntry("refund")!!

        Assert.Equal(3, deptEntry.LabelBiases.Length)
        Assert.Equal(3, urgEntry.LabelBiases.Length)
        Assert.Empty(refundEntry.LabelBiases)
        Assert.True(
            refundEntry.NoulLogitBias > 0.5,
            "Expected positive Platt logit bias, got ${refundEntry.NoulLogitBias}"
        )
        Assert.True(refundEntry.Metrics.AccuracyAfter > refundEntry.Metrics.AccuracyBefore)
        Assert.True(refundEntry.Metrics.NllAfter <= refundEntry.Metrics.NllBefore + 1e-9)
        Assert.True(deptEntry.Metrics.NllAfter <= deptEntry.Metrics.NllBefore + 1e-9)
        Assert.True(urgEntry.Metrics.NllAfter <= urgEntry.Metrics.NllBefore + 1e-9)

        // Save to disk, reload from disk, and attach to a fresh DecisionClient
        let scratchDir = CreateScratchDir("roundtrip")
        try {
            let calPath = Path.Combine(scratchDir, "calibration.v1.json")
            profile.SaveToFile(calPath)

            let freshClient = DecisionClient(backend, "cal-unit-v1")
            let loaded = freshClient.LoadCalibration(calPath)
            Assert.Equal(profile.ModelHash, loaded.ModelHash)
            Assert.Equal(profile.PromptLayout, loaded.PromptLayout)
            Assert.Equal(profile.PromptPolicy, loaded.PromptPolicy)

            // Verify Choice probabilities match fitted post-calibration probabilities within 1e-9
            let deptPreds = detailed.QuestionResults["dept"].Predictions
            for i in 0 ... deptPreds.Length {
                let pred = deptPreds[i]
                let ex = examples[pred.ExampleIndex]
                let req = DecisionRequest.Create("cal-unit-v1", ex.State.TextValue, NamedQuestion("dept", choiceQ))
                req.Options.Policy = PromptPolicy.StateFirstV1
                req.Options.Layout = PromptLayout.Llama3
                let ans = freshClient.Decide(req).GetAnswer("dept")!!
                Assert.InRange(Math.Abs(ans.ChoiceProbabilities["billing"] - pred.ProbabilitiesAfter[0]), 0.0, 1e-9)
                Assert.InRange(Math.Abs(ans.ChoiceProbabilities["tech"] - pred.ProbabilitiesAfter[1]), 0.0, 1e-9)
                Assert.InRange(Math.Abs(ans.ChoiceProbabilities["sales"] - pred.ProbabilitiesAfter[2]), 0.0, 1e-9)
            }

            // Verify Score probabilities match fitted post-calibration probabilities within 1e-9
            let urgPreds = detailed.QuestionResults["urg"].Predictions
            for i in 0 ... urgPreds.Length {
                let pred = urgPreds[i]
                let ex = examples[pred.ExampleIndex]
                let req = DecisionRequest.Create("cal-unit-v1", ex.State.TextValue, NamedQuestion("urg", scoreQ))
                req.Options.Policy = PromptPolicy.StateFirstV1
                req.Options.Layout = PromptLayout.Llama3
                let ans = freshClient.Decide(req).GetAnswer("urg")!!
                Assert.InRange(Math.Abs(ans.ScoreProbabilities["0"] - pred.ProbabilitiesAfter[0]), 0.0, 1e-9)
                Assert.InRange(Math.Abs(ans.ScoreProbabilities["1"] - pred.ProbabilitiesAfter[1]), 0.0, 1e-9)
                Assert.InRange(Math.Abs(ans.ScoreProbabilities["2"] - pred.ProbabilitiesAfter[2]), 0.0, 1e-9)
            }

            // Verify Noul probabilities match fitted post-calibration probabilities within 1e-9
            let refundPreds = detailed.QuestionResults["refund"].Predictions
            for i in 0 ... refundPreds.Length {
                let pred = refundPreds[i]
                let ex = examples[pred.ExampleIndex]
                let req = DecisionRequest.Create("cal-unit-v1", ex.State.TextValue, NamedQuestion("refund", noulQ))
                req.Options.Policy = PromptPolicy.StateFirstV1
                req.Options.Layout = PromptLayout.Llama3
                let ans = freshClient.Decide(req).GetAnswer("refund")!!
                Assert.InRange(Math.Abs(ans.NoulValue - pred.ProbabilitiesAfter[0]), 0.0, 1e-9)
            }
        } finally {
            CleanupDir(scratchDir)
        }
    }

    @Fact
    public async func Permuted_Choice_And_Noul_Calibration_Reproduces_Exact_Probabilities_Async() {
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "cal-perm-v1"
        backend.ModelHash = HashA
        backend.PositionBiasFirstSlot = 0.85

        backend.LogitProvider = (qid, state) -> {
            let s = state.TextValue
            if qid == "tri" {
                if s == "a1" {
                    return map[string, float64]{"alpha": 2.8, "beta": 0.4, "gamma": -0.3}
                }
                if s == "b1" {
                    return map[string, float64]{"alpha": 0.5, "beta": 2.6, "gamma": 0.2}
                }
                if s == "c1" {
                    return map[string, float64]{"alpha": -0.2, "beta": 0.6, "gamma": 2.9}
                }
                return map[string, float64]{"alpha": 1.7, "beta": 1.5, "gamma": 0.1}
            }
            if s.StartsWith("yes", StringComparison.Ordinal) {
                return map[string, float64]{"true": 2.4, "false": 0.1}
            }
            return map[string, float64]{"true": 0.9, "false": 0.2}
        }

        let triQ = Question.ChoiceFromKeys("Pick class", "alpha", "beta", "gamma")
        let ynQ = Question.Noul("Is positive?")
        let examples = []CalibrationExample{
            CalibrationExample.Choice("tri", "a1", triQ, "alpha"),
            CalibrationExample.Choice("tri", "b1", triQ, "beta"),
            CalibrationExample.Choice("tri", "c1", triQ, "gamma"),
            CalibrationExample.Choice("tri", "hard", triQ, "beta"),
            CalibrationExample.Noul("yn", "yes-1", ynQ, true),
            CalibrationExample.Noul("yn", "yes-2", ynQ, true),
            CalibrationExample.Noul("yn", "no-1", ynQ, false),
            CalibrationExample.Noul("yn", "no-2", ynQ, false)
        }

        let fitClient = DecisionClient(backend, "cal-perm-v1")
        let opts = CalibrationFitOptions()
        opts.Permutations = 3
        opts.FitLabelBiases = true
        opts.FitNoulBias = true

        let detailed = await CalibrationWorkflow.FitDetailedAsync(fitClient, examples, opts)
        let reloaded = CalibrationProfile.FromJson(detailed.Profile.ToJson())

        // Attach to fresh client and issue requests with default Options.Permutations = 1:
        // DecisionClient must honor entry.Permutations (3 for tri, 2 effective for binary Noul).
        let runClient = DecisionClient(backend, "cal-perm-v1")
        runClient.SetCalibration(reloaded)

        let triPreds = detailed.QuestionResults["tri"].Predictions
        for i in 0 ... triPreds.Length {
            let p = triPreds[i]
            let ex = examples[p.ExampleIndex]
            let req = DecisionRequest.Create("cal-perm-v1", ex.State.TextValue, NamedQuestion("tri", triQ))
            let ans = (await runClient.DecideAsync(req)).GetAnswer("tri")!!
            Assert.InRange(Math.Abs(ans.ChoiceProbabilities["alpha"] - p.ProbabilitiesAfter[0]), 0.0, 1e-9)
            Assert.InRange(Math.Abs(ans.ChoiceProbabilities["beta"] - p.ProbabilitiesAfter[1]), 0.0, 1e-9)
            Assert.InRange(Math.Abs(ans.ChoiceProbabilities["gamma"] - p.ProbabilitiesAfter[2]), 0.0, 1e-9)
        }

        let ynPreds = detailed.QuestionResults["yn"].Predictions
        for i in 0 ... ynPreds.Length {
            let p = ynPreds[i]
            let ex = examples[p.ExampleIndex]
            let req = DecisionRequest.Create("cal-perm-v1", ex.State.TextValue, NamedQuestion("yn", ynQ))
            let ans = (await runClient.DecideAsync(req)).GetAnswer("yn")!!
            Assert.InRange(Math.Abs(ans.NoulValue - p.ProbabilitiesAfter[0]), 0.0, 1e-9)
        }
    }

    @Fact
    public func MultiQuestion_Request_Applies_PerQuestionId_Calibrations_Independently() {
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "multi-q"
        backend.ModelHash = HashA
        backend.SetQuestionLogits("q1", map[string, float64]{"a": 2.0, "b": 0.0})
        backend.SetQuestionLogits("q2", map[string, float64]{"a": 2.0, "b": 0.0})
        backend.SetQuestionLogits("q3", map[string, float64]{"a": 2.0, "b": 0.0})

        let profile = CalibrationProfile()
        profile.ModelHash = HashA
        profile.ModelId = "multi-q"
        profile.PromptLayout = "chatml"
        profile.PromptPolicy = PromptPolicy.StateFirstV1

        let e1 = CalibrationEntry()
        e1.QuestionId = "q1"
        e1.QuestionType = QuestionKind.Choice
        e1.Temperature = 0.5
        profile.SetEntry(e1)

        let e2 = CalibrationEntry()
        e2.QuestionId = "q2"
        e2.QuestionType = QuestionKind.Choice
        e2.Temperature = 4.0
        profile.SetEntry(e2)

        let client = DecisionClient(backend, "multi-q")
        client.SetCalibration(profile)

        let q = Question.ChoiceFromKeys("Pick", "a", "b")
        let req = DecisionRequest.Create(
            "multi-q",
            "shared state",
            NamedQuestion("q1", q),
            NamedQuestion("q2", q),
            NamedQuestion("q3", q)
        )
        req.Options.Policy = PromptPolicy.StateFirstV1
        req.Options.ChoiceTemperature = 1.0

        let resp = client.Decide(req)
        let p1 = resp.GetAnswer("q1")!!.ChoiceProbabilities["a"]
        let p2 = resp.GetAnswer("q2")!!.ChoiceProbabilities["a"]
        let p3 = resp.GetAnswer("q3")!!.ChoiceProbabilities["a"]

        let expected1 = DecisionMath.Softmax([]float64{2.0, 0.0}, 0.5)[0]
        let expected2 = DecisionMath.Softmax([]float64{2.0, 0.0}, 4.0)[0]
        let expected3 = DecisionMath.Softmax([]float64{2.0, 0.0}, 1.0)[0]

        Assert.InRange(Math.Abs(p1 - expected1), 0.0, 1e-12)
        Assert.InRange(Math.Abs(p2 - expected2), 0.0, 1e-12)
        Assert.InRange(Math.Abs(p3 - expected3), 0.0, 1e-12)
        Assert.True(p1 > p3 && p3 > p2)

        // Enabling RequireAllQuestionsCalibrated rejects uncalibrated q3
        req.Options.RequireAllQuestionsCalibrated = true
        let ex = Assert.Throws[CalibrationMismatchException](() -> client.Decide(req))
        Assert.Equal(CalibrationMismatchKind.MissingQuestionEntry, ex.MismatchKind)
        Assert.Equal("q3", ex.QuestionId)
    }

    @Fact
    public func Mismatched_ModelHash_Layout_Policy_QuestionType_BiasLength_And_NoulStrategy_Are_Rejected() {
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "mismatch-v1"
        backend.ModelHash = HashA

        let profile = CalibrationProfile()
        profile.ModelHash = HashA
        profile.ModelId = "mismatch-v1"
        profile.PromptLayout = "chatml"
        profile.PromptPolicy = PromptPolicy.PromptStructureV1

        let choiceEntry = CalibrationEntry()
        choiceEntry.QuestionId = "q_choice"
        choiceEntry.QuestionType = QuestionKind.Choice
        choiceEntry.Temperature = 1.5
        choiceEntry.LabelBiases = []float64{0.2, -0.2}
        profile.SetEntry(choiceEntry)

        let noulEntry = CalibrationEntry()
        noulEntry.QuestionId = "q_noul"
        noulEntry.QuestionType = QuestionKind.Noul
        noulEntry.Temperature = 1.2
        noulEntry.NoulStrategy = NoulScoringMode.BinaryLabels
        profile.SetEntry(noulEntry)

        // 1. Mismatched model_hash on SetCalibration
        let wrongBackend = DeterministicLogitBackend()
        wrongBackend.ModelVersion = "mismatch-v2"
        wrongBackend.ModelHash = HashB
        let wrongClient = DecisionClient(wrongBackend, "mismatch-v2")
        let hashEx = Assert.Throws[CalibrationMismatchException](() -> wrongClient.SetCalibration(profile))
        Assert.Equal(CalibrationMismatchKind.ModelHash, hashEx.MismatchKind)

        // 2. Mismatched model_hash via per-request DecisionOptions.Calibration
        let reqWrongHash = DecisionRequest.Create(
            "mismatch-v2",
            "s",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("Pick", "a", "b"))
        )
        reqWrongHash.Options.Calibration = profile
        let reqHashEx = Assert.Throws[CalibrationMismatchException](() -> wrongClient.Decide(reqWrongHash))
        Assert.Equal(CalibrationMismatchKind.ModelHash, reqHashEx.MismatchKind)

        // 3. Backend without IModelIdentityProvider is fail-closed unless expectedModelHash is supplied
        let unidClient = DecisionClient(UnidentifiedBackend(), "u1")
        let missingIdEx = Assert.Throws[CalibrationMismatchException](() -> unidClient.SetCalibration(profile))
        Assert.Equal(CalibrationMismatchKind.MissingModelIdentity, missingIdEx.MismatchKind)

        let wrongExplicitEx = Assert.Throws[CalibrationMismatchException](
            () -> unidClient.SetCalibration(profile, HashB)
        )
        Assert.Equal(CalibrationMismatchKind.ModelHash, wrongExplicitEx.MismatchKind)

        // Succeeds when caller explicitly asserts matching hash
        unidClient.SetCalibration(profile, HashA)
        let unidResp = unidClient.Decide(
            DecisionRequest.Create("u1", "s", NamedQuestion("q_choice", Question.ChoiceFromKeys("Pick", "a", "b")))
        )
        Assert.NotNull(unidResp.GetAnswer("q_choice"))

        // Attach valid profile to matching backend for remaining structural checks
        let client = DecisionClient(backend, "mismatch-v1")
        client.SetCalibration(profile)

        // 4. Mismatched prompt_policy
        let policyReq = DecisionRequest.Create(
            "mismatch-v1",
            "s",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("Pick", "a", "b"))
        )
        policyReq.Options.Policy = PromptPolicy.StateFirstV1
        let polEx = Assert.Throws[CalibrationMismatchException](() -> client.Decide(policyReq))
        Assert.Equal(CalibrationMismatchKind.PromptPolicy, polEx.MismatchKind)

        // 5. Mismatched prompt_layout
        let layoutReq = DecisionRequest.Create(
            "mismatch-v1",
            "s",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("Pick", "a", "b"))
        )
        layoutReq.Options.Layout = PromptLayout.Gemma
        let layoutEx = Assert.Throws[CalibrationMismatchException](() -> client.Decide(layoutReq))
        Assert.Equal(CalibrationMismatchKind.PromptLayout, layoutEx.MismatchKind)

        // 6. Mismatched question_type (Score evaluated against Choice calibration entry)
        let typeReq = DecisionRequest.Create(
            "mismatch-v1",
            "s",
            NamedQuestion("q_choice", Question.Score("Rate", "Low", "High"))
        )
        let typeEx = Assert.Throws[CalibrationMismatchException](() -> client.Decide(typeReq))
        Assert.Equal(CalibrationMismatchKind.QuestionType, typeEx.MismatchKind)
        Assert.Equal("q_choice", typeEx.QuestionId)

        // 7. Mismatched label_biases length (3 choices vs 2 biases)
        let biasLenReq = DecisionRequest.Create(
            "mismatch-v1",
            "s",
            NamedQuestion("q_choice", Question.ChoiceFromKeys("Pick", "a", "b", "c"))
        )
        let biasLenEx = Assert.Throws[CalibrationMismatchException](() -> client.Decide(biasLenReq))
        Assert.Equal(CalibrationMismatchKind.LabelBiasLength, biasLenEx.MismatchKind)

        // 8. Mismatched noul_strategy
        let stratReq = DecisionRequest.Create("mismatch-v1", "s", NamedQuestion("q_noul", Question.Noul("Yes?")))
        stratReq.Options.NoulMode = NoulScoringMode.RatingTokens1To9
        let stratEx = Assert.Throws[CalibrationMismatchException](() -> client.Decide(stratReq))
        Assert.Equal(CalibrationMismatchKind.NoulStrategy, stratEx.MismatchKind)
    }

    @Fact
    public func Invalid_SchemaVersion_Hash_And_Subnormal_Temperatures_Are_Rejected() {
        let validJson = "{\"schema_version\":1,\"model_hash\":\"$HashA\",\"model_id\":\"m\",\"prompt_layout\":\"chatml\",\"prompt_policy\":\"v1\",\"created_utc\":\"2026-11-24T00:00:00Z\",\"entries\":{\"q\":{\"question_id\":\"q\",\"question_type\":\"choice\",\"temperature\":1.5,\"noul_logit_bias\":0.0,\"noul_strategy\":\"binary\",\"permutations\":1,\"suggested_confidence_threshold\":0.8,\"target_selective_accuracy\":0.9,\"metrics\":{\"sample_count\":10}}}}"
        let parsed = CalibrationProfile.FromJson(validJson)
        Assert.Equal(1.5, parsed.GetEntry("q")!!.Temperature, 12)

        // Unsupported schema_version
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace("\"schema_version\":1", "\"schema_version\":2"))
        )
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace("\"schema_version\":1,", ""))
        )

        // Malformed model_hash (too short, uppercase)
        Assert.Throws[FormatException](() -> CalibrationProfile.FromJson(validJson.Replace(HashA, "deadbeef")))
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace(HashA, HashA.ToUpperInvariant()))
        )

        // Invalid temperatures: zero, negative, subnormal where 1/T overflows
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace("\"temperature\":1.5", "\"temperature\":0.0"))
        )
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace("\"temperature\":1.5", "\"temperature\":-0.5"))
        )
        Assert.Throws[FormatException](
            () -> CalibrationProfile.FromJson(validJson.Replace("\"temperature\":1.5", "\"temperature\":1e-320"))
        )
        Assert.False(CalibrationProfile.IsValidTemperature(Double.Epsilon))
        Assert.False(CalibrationProfile.IsValidTemperature(Double.NaN))
        Assert.False(CalibrationProfile.IsValidTemperature(Double.PositiveInfinity))
        Assert.False(CalibrationProfile.IsValidTemperature(0.0))
        Assert.False(CalibrationProfile.IsValidTemperature(-1.0))

        // Programmatic invalid temperature rejected on ToJson / Validate
        let badProfile = parsed.Clone()
        badProfile.GetEntry("q")!!.Temperature = Double.Epsilon
        Assert.Throws[FormatException](() -> badProfile.ToJson())
    }

    @Fact
    public func SuggestConfidenceThreshold_Finds_Lowest_Qualifying_Threshold_And_Handles_Unachievable_Targets() {
        // Sorted by confidence:
        // 0.55 (false), 0.65 (false), 0.75 (true), 0.85 (true), 0.95 (true)
        // At tau=0.00: 3/5 = 0.60 (cov 1.0)
        // At tau=0.65: 3/4 = 0.75 (cov 0.8)
        // At tau=0.75: 3/3 = 1.00 (cov 0.6)
        let confs = []float64{0.95, 0.55, 0.75, 0.65, 0.85}
        let correct = []bool{true, false, true, false, true}

        let (t90, acc90, cov90) = CalibrationWorkflow.SuggestConfidenceThreshold(confs, correct, 0.90)
        Assert.NotNull(t90)
        Assert.Equal(0.75, t90!!, 12)
        Assert.Equal(1.0, acc90, 12)
        Assert.Equal(0.6, cov90, 12)

        let (t70, acc70, cov70) = CalibrationWorkflow.SuggestConfidenceThreshold(confs, correct, 0.70)
        Assert.NotNull(t70)
        Assert.Equal(0.65, t70!!, 12)
        Assert.Equal(0.75, acc70, 12)
        Assert.Equal(0.8, cov70, 12)

        // Requiring coverage >= 0.8 with target accuracy 0.90 is impossible -> returns nil cleanly
        let (tUnachievable, accNone, covNone) = CalibrationWorkflow.SuggestConfidenceThreshold(
            confs,
            correct,
            0.90,
            0.80
        )
        Assert.Null(tUnachievable)
        Assert.Equal(0.0, accNone, 12)
        Assert.Equal(0.0, covNone, 12)

        // All wrong -> no threshold achieves positive accuracy
        let (tAllWrong, _, _) = CalibrationWorkflow.SuggestConfidenceThreshold(
            []float64{0.9, 0.8},
            []bool{false, false},
            0.50
        )
        Assert.Null(tAllWrong)
    }

    @Fact
    public func CiderServer_Calibrate_Cli_And_Serving_Mode_EndToEnd_And_HashRejection() {
        let scratchDir = CreateScratchDir("cli-e2e")
        try {
            let datasetPath = Path.Combine(scratchDir, "dataset.jsonl")
            let outputPath = Path.Combine(scratchDir, "cal.json")

            // Use the built-in deterministic server questions ("dept", "urg", "refund") with mixed labels
            // so calibration fits non-trivial temperatures > 1.0 and Platt bias != 0.0.
            let lines = []string{
                `{"question_id":"dept","state":"Duplicate invoice charge","question":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Invoices","tech":"Bugs"}},"label":"billing"}`,
                `{"question_id":"dept","state":"Refund invoice #10","question":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Invoices","tech":"Bugs"}},"label":"billing"}`,
                `{"question_id":"dept","state":"API 500 error","question":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Invoices","tech":"Bugs"}},"label":"tech"}`,
                `{"question_id":"urg","state":"Minor typo","question":{"type":"score","instructions":"Rate urgency","criteria":["Low","Med","High"]},"label":1}`,
                `{"question_id":"urg","state":"Prod outage","question":{"type":"score","instructions":"Rate urgency","criteria":["Low","Med","High"]},"label":2}`,
                `{"question_id":"refund","state":"Please refund me","question":{"type":"noul","instructions":"Refund requested?"},"label":true}`,
                `{"question_id":"refund","state":"Just saying thanks","question":{"type":"noul","instructions":"Refund requested?"},"label":false}`
            }
            File.WriteAllText(datasetPath, String.Join("\n", lines), UTF8Encoding(false))

            let stdout = StringWriter()
            let stderr = StringWriter()
            let exitCode = CalibrationCli.Run(
                []string{
                    "--dataset",
                    datasetPath,
                    "--output",
                    outputPath,
                    "--backend",
                    "deterministic",
                    "--model",
                    "det-cal-test",
                    "--policy",
                    "state-first-v1",
                    "--target-selective-accuracy",
                    "0.60"
                },
                stdout,
                stderr
            )

            Assert.Equal(0, exitCode)
            Assert.Equal("", stderr.ToString())
            Assert.True(File.Exists(outputPath))
            let report = stdout.ToString()
            Assert.Contains("Cider Calibration Profile (schema v1)", report)
            Assert.Contains("dept", report)
            Assert.Contains("urg", report)
            Assert.Contains("refund", report)

            let savedProfile = CalibrationProfile.LoadFromFile(outputPath)
            Assert.Equal(3, savedProfile.Entries.Count)
            Assert.Equal(PromptPolicy.StateFirstV1, savedProfile.PromptPolicy)
            Assert.Equal("chatml", savedProfile.PromptLayout)

            // Now simulate cider-server serving mode with --calibration-file
            let serverOpts = ServerCliOptions.Parse(
                []string{
                    "--backend",
                    "deterministic",
                    "--model",
                    "det-cal-test",
                    "--policy",
                    "state-first-v1",
                    "--calibration-file",
                    outputPath
                }
            )
            let detBackend = ServerBackendFactory.CreateDeterministicBackend()
            let client = DecisionClient(detBackend, serverOpts.ServedModel)
            serverOpts.ApplyToDecisionOptions(client.DefaultOptions)
            let loadedCal = serverOpts.LoadAndValidateCalibration(client, detBackend)
            Assert.NotNull(loadedCal)

            using let server = SystemOneServer(client, serverOpts.ServedModel)
            let reqBody = `{"model":"det-cal-test","state":"Duplicate invoice charge","questions":{"dept":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Invoices","tech":"Bugs"}},"refund":{"type":"noul","instructions":"Refund requested?"}}}`
            let (status, _, respBody) = server.HandleRawRequest("POST", "/v1/systemone", nil, reqBody)
            Assert.Equal(200, status)

            using let doc = JsonDocument.Parse(respBody)
            let answers = doc.RootElement.GetProperty("answers")
            let servedBillingProb = answers
                .GetProperty("dept")
                .GetProperty("probabilities")
                .GetProperty("billing")
                .GetDouble()
            let servedRefundProb = answers.GetProperty("refund").GetProperty("noul").GetDouble()

            let deptCal = savedProfile.GetEntry("dept")!!
            let refundCal = savedProfile.GetEntry("refund")!!
            let expectedBillingProb = DecisionMath.Softmax([]float64{2.75, 0.0}, deptCal.Temperature)[0]
            let expectedRefundProb = DecisionMath.NoulFromBinaryLogits(
                2.95,
                0.0,
                refundCal.Temperature,
                refundCal.NoulLogitBias
            )

            Assert.InRange(Math.Abs(servedBillingProb - expectedBillingProb), 0.0, 1e-6)
            Assert.InRange(Math.Abs(servedRefundProb - expectedRefundProb), 0.0, 1e-6)

            // Tampering with model_hash in the calibration file must be rejected at server startup!
            let tamperedPath = Path.Combine(scratchDir, "tampered.json")
            let tampered = savedProfile.Clone()
            tampered.ModelHash = HashB
            tampered.SaveToFile(tamperedPath)

            let tamperedOpts = ServerCliOptions.Parse(
                []string{
                    "--backend",
                    "deterministic",
                    "--model",
                    "det-cal-test",
                    "--policy",
                    "state-first-v1",
                    "--calibration-file",
                    tamperedPath
                }
            )
            let freshClient = DecisionClient(detBackend, tamperedOpts.ServedModel)
            tamperedOpts.ApplyToDecisionOptions(freshClient.DefaultOptions)
            let mismatchEx = Assert.Throws[CalibrationMismatchException](
                () -> tamperedOpts.LoadAndValidateCalibration(freshClient, detBackend)
            )
            Assert.Equal(CalibrationMismatchKind.ModelHash, mismatchEx.MismatchKind)
        } finally {
            CleanupDir(scratchDir)
        }
    }

    @Fact
    public func CalibrationDatasetLoader_Supports_JsonState_Messages_And_Rejects_Malformed_Lines() {
        let jsonl = String.Join(
            "\n",
            []string{
                `{"question_id":"q1","state":{"amount":42,"currency":"USD"},"question":{"type":"choice","instructions":"Tier?","options":["low","high"]},"label":"high"}`,
                `{"question_id":"q2","messages":[{"role":"user","content":"Cancel my subscription"}],"question":{"type":"noul","instructions":"Cancel?"},"label":"true"}`
            }
        )
        let examples = CalibrationDatasetLoader.ParseJsonl(jsonl)
        Assert.Equal(2, examples.Length)
        Assert.Equal(StateKind.JsonText, examples[0].State.Kind)
        Assert.Equal("high", examples[0].ExpectedChoiceKey)
        Assert.Equal(StateKind.Messages, examples[1].State.Kind)
        Assert.Equal(true, examples[1].ExpectedNoul!!)

        // Malformed line reports line number
        let badEx = Assert.Throws[FormatException](
            () -> CalibrationDatasetLoader.ParseJsonl(
                "{\"question_id\":\"q1\",\"state\":\"ok\",\"question\":{\"type\":\"choice\",\"criteria\":[\"a\",\"b\"]},\"label\":123}"
            )
        )
        Assert.Contains("Line 1", badEx.Message)
    }

    @Fact
    public func CalibrateCli_DefaultsToPerRunFenceNonce_And_PreservesExplicitNone() {
        let scratchDir = CreateScratchDir("fence-nonce")
        try {
            let datasetPath = Path.Combine(scratchDir, "ds.jsonl")
            let outDefault = Path.Combine(scratchDir, "cal-default.json")
            let outNone = Path.Combine(scratchDir, "cal-none.json")
            let line = `{"question_id":"dept","state":"Invoice issue","question":{"type":"choice","instructions":"Route","criteria":{"billing":"Billing","tech":"Tech"}},"label":"billing"}`
            File.WriteAllText(datasetPath, line, UTF8Encoding(false))

            // Default CLI run (no --fence-nonce): generates a per-run hex nonce matching serving mode's state fencing
            let defaultBackend = ServerBackendFactory.CreateDeterministicBackend()
            let defaultOut = StringWriter()
            let defaultErr = StringWriter()
            let defaultRc = CalibrationCli.Run(
                []string{"--dataset", datasetPath, "--output", outDefault, "--backend", "deterministic"},
                defaultOut,
                defaultErr,
                defaultBackend
            )
            Assert.Equal(0, defaultRc)
            Assert.NotNull(defaultBackend.LastPlannedBatch)
            let generatedNonce = defaultBackend.LastPlannedBatch!!.FenceNonce
            Assert.True(generatedNonce.Length > 0, "Expected non-empty default fence nonce during CLI calibration")
            Assert.Contains("<state-$generatedNonce>", defaultBackend.LastPlannedBatch!!.SharedPrefix)

            // Explicit --fence-nonce none: keeps state unfenced
            let noneBackend = ServerBackendFactory.CreateDeterministicBackend()
            let noneOut = StringWriter()
            let noneErr = StringWriter()
            let noneRc = CalibrationCli.Run(
                []string{
                    "--dataset",
                    datasetPath,
                    "--output",
                    outNone,
                    "--backend",
                    "deterministic",
                    "--fence-nonce",
                    "none"
                },
                noneOut,
                noneErr,
                noneBackend
            )
            Assert.Equal(0, noneRc)
            Assert.NotNull(noneBackend.LastPlannedBatch)
            Assert.Equal("", noneBackend.LastPlannedBatch!!.FenceNonce)
            Assert.DoesNotContain("<state-", noneBackend.LastPlannedBatch!!.SharedPrefix)
        } finally {
            CleanupDir(scratchDir)
        }
    }

    @Fact
    public func MultiQuestion_PromptStructureV1_WithCalibration_IsRejected_WithIncompatibleMultiQuestionPolicy() {
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "v1-coupled"
        backend.ModelHash = HashA

        let profile = CalibrationProfile()
        profile.ModelHash = HashA
        profile.ModelId = "v1-coupled"
        profile.PromptLayout = "chatml"
        profile.PromptPolicy = PromptPolicy.PromptStructureV1

        let entry = CalibrationEntry()
        entry.QuestionId = "q1"
        entry.QuestionType = QuestionKind.Choice
        entry.Temperature = 1.5
        profile.SetEntry(entry)

        let client = DecisionClient(backend, "v1-coupled")
        client.SetCalibration(profile)

        let q = Question.ChoiceFromKeys("Pick", "a", "b")

        // Single-question PromptStructureV1 succeeds
        let singleReq = DecisionRequest.Create("v1-coupled", "state", NamedQuestion("q1", q))
        singleReq.Options.Policy = PromptPolicy.PromptStructureV1
        Assert.NotNull(client.Decide(singleReq).GetAnswer("q1"))

        // Multi-question PromptStructureV1 is rejected fail-closed directing callers to StateFirstV1
        let multiReq = DecisionRequest.Create("v1-coupled", "state", NamedQuestion("q1", q), NamedQuestion("q2", q))
        multiReq.Options.Policy = PromptPolicy.PromptStructureV1
        let ex = Assert.Throws[CalibrationMismatchException](() -> client.Decide(multiReq))
        Assert.Equal(CalibrationMismatchKind.IncompatibleMultiQuestionPolicy, ex.MismatchKind)
        Assert.Contains("StateFirstV1", ex.Message)
    }

    @Fact
    public func PlattScaling_WithTemperatureBoundsExcludingOne_ClampsInitialTemperatureAndJointlyFitsBias() {
        // Construct binary logits where T=1.0, b=0.0 has lower NLL than T=2.0, b=0.0,
        // while a non-zero bias b at T=2.0 achieves strictly better NLL than (T=2.0, b=0.0).
        // Previously, initializing bestT = 1.0 outside [2.0, 5.0] let the out-of-range incumbent
        // win and get clamped to 2.0 with b=0.0 instead of jointly fitting b inside [2.0, 5.0].
        let trueLogits = []float64{3.2, 2.8, 2.4, 1.9, 1.4, 0.9, 0.4, -0.2}
        let falseLogits = []float64{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
        let outcomes = []bool{true, true, true, true, true, true, false, false}

        let (fitT, fitB) = DecisionMath.FitPlattScaling(trueLogits, falseLogits, outcomes, 2.0, 5.0, 4.0, 40)
        Assert.InRange(fitT, 2.0, 5.0)
        Assert.True(Math.Abs(fitB) > 0.1, "Expected jointly fitted non-zero bias inside [2.0, 5.0], got b=$fitB")

        let nllFitted = EvaluateBinaryNllHelper(trueLogits, falseLogits, outcomes, fitT, fitB)
        let nllClampedZeroBias = EvaluateBinaryNllHelper(trueLogits, falseLogits, outcomes, 2.0, 0.0)
        Assert.True(
            nllFitted < nllClampedZeroBias,
            "Expected jointly fitted ($fitT, $fitB) NLL=$nllFitted < clamped (2.0, 0.0) NLL=$nllClampedZeroBias"
        )

        // Verify the exact same property on permuted CalibrationWorkflow.FitPermutedPlatt with MinTemperature=2.0
        let backend = DeterministicLogitBackend()
        backend.ModelVersion = "bounds-noul"
        backend.ModelHash = HashA
        backend.LogitProvider = (_, state) -> {
            let idx = Int32.Parse(state.TextValue)
            return map[string, float64]{"true": trueLogits[idx], "false": falseLogits[idx]}
        }

        let noulQ = Question.Noul("Is positive?")
        let examples = [outcomes.Length]CalibrationExample
        for i in 0 ... outcomes.Length {
            examples[i] = CalibrationExample.Noul("yn", i.ToString(), noulQ, outcomes[i])
        }

        let client = DecisionClient(backend, "bounds-noul")
        let fitOpts = CalibrationFitOptions()
        fitOpts.Permutations = 2
        fitOpts.FitNoulBias = true
        fitOpts.MinTemperature = 2.0
        fitOpts.MaxTemperature = 5.0

        let profile = CalibrationWorkflow.Fit(client, examples, fitOpts)
        let entry = profile.GetEntry("yn")!!
        Assert.InRange(entry.Temperature, 2.0, 5.0)
        Assert.True(
            Math.Abs(entry.NoulLogitBias) > 0.1,
            "Expected jointly fitted permuted bias inside [2.0, 5.0], got b=${entry.NoulLogitBias}"
        )
        let nllPermFitted = EvaluateBinaryNllHelper(
            trueLogits,
            falseLogits,
            outcomes,
            entry.Temperature,
            entry.NoulLogitBias
        )
        Assert.True(nllPermFitted < nllClampedZeroBias)
    }

    private func EvaluateBinaryNllHelper(
        trueLogits[]float64,
        falseLogits[]float64,
        outcomes[]bool,
        t float64,
        b float64
    ) float64 {
        var sum = 0.0
        for i in 0 ... outcomes.Length {
            let p = DecisionMath.NoulFromBinaryLogits(trueLogits[i], falseLogits[i], t, b)
            let pGold = if outcomes[i] {
                p
            } else {
                1.0 - p
            }
            sum = sum - Math.Log(Math.Clamp(pGold, 1e-15, 1.0))
        }
        return sum / float64(outcomes.Length)
    }

    @Fact
    public func ServerCliOptions_ModelHash_SupportsNonIdentityBackends_And_RejectsMismatch() {
        let scratchDir = CreateScratchDir("server-model-hash")
        try {
            let profile = CalibrationProfile()
            profile.ModelHash = HashA
            profile.ModelId = "unidentified-v1"
            profile.PromptLayout = "chatml"
            profile.PromptPolicy = PromptPolicy.StateFirstV1
            let entry = CalibrationEntry()
            entry.QuestionId = "q1"
            entry.QuestionType = QuestionKind.Choice
            entry.Temperature = 2.2
            profile.SetEntry(entry)

            let calPath = Path.Combine(scratchDir, "cal.json")
            profile.SaveToFile(calPath)

            // 1. Without --model-hash on a non-IModelIdentityProvider backend -> rejected fail-closed
            let unidBackend = UnidentifiedBackend()
            let optsNoHash = ServerCliOptions.Parse(
                []string{"--policy", "state-first-v1", "--calibration-file", calPath}
            )
            let clientNoHash = DecisionClient(unidBackend, "unidentified-v1")
            optsNoHash.ApplyToDecisionOptions(clientNoHash.DefaultOptions)
            let missingEx = Assert.Throws[CalibrationMismatchException](
                () -> optsNoHash.LoadAndValidateCalibration(clientNoHash, unidBackend)
            )
            Assert.Equal(CalibrationMismatchKind.MissingModelIdentity, missingEx.MismatchKind)

            // 2. With matching --model-hash on a non-IModelIdentityProvider backend -> loads and serves calibrated probabilities
            let optsWithHash = ServerCliOptions.Parse(
                []string{"--policy", "state-first-v1", "--calibration-file", calPath, "--model-hash", HashA}
            )
            let clientWithHash = DecisionClient(unidBackend, "unidentified-v1")
            optsWithHash.ApplyToDecisionOptions(clientWithHash.DefaultOptions)
            let loaded = optsWithHash.LoadAndValidateCalibration(clientWithHash, unidBackend)
            Assert.NotNull(loaded)
            Assert.Equal(HashA, clientWithHash.DefaultOptions.ExpectedModelHash)

            using let server = SystemOneServer(clientWithHash, "unidentified-v1")
            let (status, _, body) = server.HandleRawRequest(
                "POST",
                "/v1/systemone",
                nil,
                `{"model":"unidentified-v1","state":"hello","questions":{"q1":{"type":"choice","instructions":"Pick","criteria":{"a":"A","b":"B"}}}}`
            )
            Assert.Equal(200, status)
            using let doc = JsonDocument.Parse(body)
            let probA = doc
                .RootElement
                .GetProperty("answers")
                .GetProperty("q1")
                .GetProperty("probabilities")
                .GetProperty("a")
                .GetDouble()
            let expectedA = DecisionMath.Softmax([]float64{2.0, 1.0}, 2.2)[0]
            Assert.InRange(Math.Abs(probA - expectedA), 0.0, 1e-6)

            // 3. Mismatched --model-hash against calibration file -> rejected
            let optsWrongHash = ServerCliOptions.Parse(
                []string{"--policy", "state-first-v1", "--calibration-file", calPath, "--model-hash", HashB}
            )
            let clientWrongHash = DecisionClient(unidBackend, "unidentified-v1")
            optsWrongHash.ApplyToDecisionOptions(clientWrongHash.DefaultOptions)
            let mismatchEx = Assert.Throws[CalibrationMismatchException](
                () -> optsWrongHash.LoadAndValidateCalibration(clientWrongHash, unidBackend)
            )
            Assert.Equal(CalibrationMismatchKind.ModelHash, mismatchEx.MismatchKind)

            // 4. Mismatched --model-hash against IModelIdentityProvider backend -> rejected
            let detBackend = DeterministicLogitBackend()
            detBackend.ModelHash = HashB
            let clientDet = DecisionClient(detBackend, "det")
            optsWithHash.ApplyToDecisionOptions(clientDet.DefaultOptions)
            let backendMismatchEx = Assert.Throws[CalibrationMismatchException](
                () -> optsWithHash.LoadAndValidateCalibration(clientDet, detBackend)
            )
            Assert.Equal(CalibrationMismatchKind.ModelHash, backendMismatchEx.MismatchKind)
        } finally {
            CleanupDir(scratchDir)
        }
    }

    @Fact
    public func SuggestConfidenceThreshold_LinearSweep_HandlesTiesBoundariesUnachievableAndLargeInputs() {
        // Tied confidences at 0.75: [F, T] together yield 1/2 (0.50); with 0.90 [T] -> 2/3 (0.667) at 0.75,
        // so lowest threshold achieving >= 0.90 is 0.90 (cov 1/3, acc 1.0).
        let tiedConfs = []float64{0.75, 0.90, 0.75}
        let tiedCorrect = []bool{false, true, true}
        let (tTied, accTied, covTied) = CalibrationWorkflow.SuggestConfidenceThreshold(tiedConfs, tiedCorrect, 0.90)
        Assert.NotNull(tTied)
        Assert.Equal(0.90, tTied!!, 12)
        Assert.Equal(1.0, accTied, 12)
        Assert.InRange(Math.Abs(covTied - (1.0 / 3.0)), 0.0, 1e-12)

        // Exact 0.0 baseline when full dataset already meets target
        let (tZero, accZero, covZero) = CalibrationWorkflow.SuggestConfidenceThreshold(
            []float64{0.6, 0.8, 0.9},
            []bool{true, true, true},
            0.95
        )
        Assert.NotNull(tZero)
        Assert.Equal(0.0, tZero!!, 12)
        Assert.Equal(1.0, accZero, 12)
        Assert.Equal(1.0, covZero, 12)

        // Large input (20,000 items, unachievable target) completes rapidly in O(n log n)
        let n = 20000
        let largeConfs = [n]float64
        let largeCorrect = [n]bool
        for i in 0 ... n {
            largeConfs[i] = float64(i) / float64(n)
            largeCorrect[i] = (i % 2) == 0
        }
        let (tLarge, accLarge, covLarge) = CalibrationWorkflow.SuggestConfidenceThreshold(
            largeConfs,
            largeCorrect,
            0.99
        )
        Assert.Null(tLarge)
        Assert.Equal(0.0, accLarge, 12)
        Assert.Equal(0.0, covLarge, 12)

        // NaN and non-finite confidences are rejected immediately instead of hanging
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CalibrationWorkflow.SuggestConfidenceThreshold([]float64{Double.NaN}, []bool{false}, 0.90)
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CalibrationWorkflow.SuggestConfidenceThreshold(
                []float64{0.8, Double.PositiveInfinity},
                []bool{true, false},
                0.90
            )
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CalibrationWorkflow.SuggestConfidenceThreshold(
                []float64{Double.NegativeInfinity},
                []bool{false},
                0.90
            )
        )
    }

    @Fact
    public async func CalibrationWorkflow_Fit_HonorsCancellationDuringFinalizeFitResult() {
        let q = Question.ChoiceFromKeys("Pick", "a", "b")
        let examples = []CalibrationExample{
            CalibrationExample.Choice("q1", "0", q, "a"),
            CalibrationExample.Choice("q1", "1", q, "b")
        }

        // Sync: cancel token on the final example's logit callback so evaluation finishes and FinalizeFitResult observes cancellation
        using let syncCts = CancellationTokenSource()
        let syncBackend = DeterministicLogitBackend()
        syncBackend.ModelHash = HashA
        syncBackend.LogitProvider = (_, state) -> {
            if state.TextValue == "1" {
                syncCts.Cancel()
            }
            return map[string, float64]{"a": 2.0, "b": 0.5}
        }
        let syncClient = DecisionClient(syncBackend, "cancel-sync")
        Assert.Throws[OperationCanceledException](
            () -> CalibrationWorkflow.Fit(syncClient, examples, CalibrationFitOptions(), syncCts.Token)
        )

        // Async: same cancellation boundary during FinalizeFitResult
        using let asyncCts = CancellationTokenSource()
        let asyncBackend = DeterministicLogitBackend()
        asyncBackend.ModelHash = HashA
        asyncBackend.LogitProvider = (_, state) -> {
            if state.TextValue == "1" {
                asyncCts.Cancel()
            }
            return map[string, float64]{"a": 2.0, "b": 0.5}
        }
        let asyncClient = DecisionClient(asyncBackend, "cancel-async")
        await Assert.ThrowsAsync[OperationCanceledException](
            () -> CalibrationWorkflow.FitAsync(asyncClient, examples, CalibrationFitOptions(), asyncCts.Token)
        )
    }

    @Fact
    public func CalibrationDatasetLoader_CanonicalizesObjectChoiceDescriptions_MatchingSystemOneServer() {
        let jsonl = `{"question_id":"dept","state":"Invoice issue","question":{"type":"choice","instructions":"Route","criteria":{"billing":{"z":1,"a":"refund"},"tech":{"b":true,"a":2}}},"label":"billing"}`
        let examples = CalibrationDatasetLoader.ParseJsonl(jsonl)
        Assert.Equal(1, examples.Length)
        let choices = examples[0].Question.Choices
        Assert.Equal(2, choices.Length)
        Assert.Equal("{\"a\":\"refund\",\"z\":1}", choices[0].Description)
        Assert.Equal("{\"a\":2,\"b\":true}", choices[1].Description)

        // Verify byte-for-byte parity with SystemOneServer.TryParseDecisionRequest
        let serverReqJson = `{"model":"m","state":"Invoice issue","questions":{"dept":{"type":"choice","instructions":"Route","criteria":{"billing":{"z":1,"a":"refund"},"tech":{"b":true,"a":2}}}}}`
        let (status, _, parsedReq) = SystemOneServer.TryParseDecisionRequest(serverReqJson)
        Assert.Equal(200, status)
        let serverChoices = parsedReq!!.Questions[0].Definition.Choices
        Assert.Equal(serverChoices[0].Description, choices[0].Description)
        Assert.Equal(serverChoices[1].Description, choices[1].Description)
    }

    @Fact
    public func CalibrationCli_FormatMetricsReport_PreservesRoundTripThresholdPrecision() {
        let preciseThreshold = 0.8451234567890123
        let profile = CalibrationProfile()
        profile.ModelHash = HashA
        profile.ModelId = "prec-v1"
        profile.PromptLayout = "chatml"
        profile.PromptPolicy = PromptPolicy.StateFirstV1

        let entry = CalibrationEntry()
        entry.QuestionId = "q1"
        entry.QuestionType = QuestionKind.Choice
        entry.Temperature = 1.5
        entry.SuggestedConfidenceThreshold = preciseThreshold
        entry.Metrics.SampleCount = 10
        entry.Metrics.SelectiveCoverage = 0.8
        entry.Metrics.AchievedSelectiveAccuracy = 0.95
        profile.SetEntry(entry)

        let report = CalibrationCli.FormatMetricsReport(profile, "cal.json")
        let expectedG17 = preciseThreshold.ToString("G17", System.Globalization.CultureInfo.InvariantCulture)
        Assert.Contains(expectedG17, report)
        Assert.Equal(preciseThreshold, Double.Parse(expectedG17, System.Globalization.CultureInfo.InvariantCulture))
    }

    @Fact
    public func CalibrationFitOptions_RejectsMinTemperatureBelowFitterFloorBeforeEvaluation() {
        var evaluated = false
        let backend = DeterministicLogitBackend()
        backend.ModelHash = HashA
        backend.LogitProvider = (_, _) -> {
            evaluated = true
            return map[string, float64]{"a": 1.0, "b": 0.0}
        }
        let client = DecisionClient(backend, "floor-test")
        let q = Question.ChoiceFromKeys("Pick", "a", "b")
        let examples = []CalibrationExample{CalibrationExample.Choice("q1", "s", q, "a")}

        let opts = CalibrationFitOptions()
        opts.MinTemperature = 1e-5
        opts.MaxTemperature = 2e-5

        Assert.Throws[ArgumentOutOfRangeException](() -> opts.Validate())
        Assert.Throws[ArgumentOutOfRangeException](() -> CalibrationWorkflow.Fit(client, examples, opts))
        Assert.False(evaluated, "Expected validation to reject MinTemperature < 1e-4 before evaluating any examples.")
    }
}
