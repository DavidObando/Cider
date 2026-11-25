package Cider.Tests

import Cider
import Cider.Native
import System
import System.IO
import System.Text
import System.Threading
import Xunit
import Xunit.Abstractions

// Real non-Qwen GGUF integration tests (e.g., Llama 3.2 1B or Gemma 3 270M/1B) gated by CIDER_NON_QWEN_TEST_MODEL.
// Skips cleanly in CI when CIDER_NON_QWEN_TEST_MODEL is unset or libllama is unavailable.
public class LlamaNonQwenLayoutIntegrationTests {
    private let output ITestOutputHelper

    public init(testOutput ITestOutputHelper) {
        output = testOutput
    }

    shared {
        private func ResolveNonQwenModelPath() string? {
            if !LlamaCppInterop.IsAvailable() {
                return nil
            }
            let p = Environment.GetEnvironmentVariable("CIDER_NON_QWEN_TEST_MODEL")
            if let path = p && path.Length > 0 && File.Exists(path) {
                return path
            }
            return nil
        }
    }

    @Fact
    public func NonQwenModel_DetectsLayout_AvoidsDuplicateBos_AndPassesDecisionSuite() {
        guard let modelPath = LlamaNonQwenLayoutIntegrationTests.ResolveNonQwenModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 1024U,
            nBatch: 512U,
            device: LlamaDeviceOptions.Cpu()
        )

        let detected = backend.DetectedPromptLayout
        Assert.NotNull(detected)
        let layout = detected!!
        Assert.NotEqual("chatml", layout.Name)

        output.WriteLine(
            "Loaded non-Qwen model: arch='${backend.Architecture}', detectedLayout='${layout.Name}', vocabAddsBos=${backend.VocabAddsBos}, bosText='${backend.BosTokenText}'"
        )

        // Verify BOS deduplication: tokenizing SharedPrefix never emits two consecutive BOS tokens.
        let probeReq = DecisionRequest.Create(
            "non-qwen-test",
            "Customer was charged twice on invoice #912 and asks for an immediate refund.",
            NamedQuestion(
                "team",
                Question.Choice(
                    "Which team should handle this customer ticket?",
                    ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                    ChoiceOption("technical", "API outages, server errors, and software bugs")
                )
            ),
            NamedQuestion(
                "urgency",
                Question.Score(
                    "How urgent is this customer ticket?",
                    "Low: general inquiry",
                    "Medium: minor inconvenience",
                    "High: duplicate charge, billing error, or outage"
                )
            ),
            NamedQuestion(
                "refund",
                Question.Noul(
                    "Is the customer asking for a refund?",
                    "Customer explicitly asks for money back or a refund",
                    "Customer is not asking for a refund"
                )
            )
        )
        probeReq.Options.Policy = PromptPolicy.StateFirstV1
        probeReq.Options.Layout = layout
        probeReq.Options.Permutations = 2
        probeReq.Options.FenceNonce = "aabbccddeeff0011"
        probeReq.Options.MinLabelMass = 0.05

        let planned = PromptPlanner.Plan(probeReq)
        let prefixTokens = backend.Tokenize(planned.SharedPrefix, planned.AddSpecialPrefixTokens, true)
        Assert.True(prefixTokens.Length > 0)
        if backend.VocabAddsBos && prefixTokens.Length >= 2 {
            // Confirm no duplicate leading BOS token
            Assert.NotEqual(prefixTokens[0], prefixTokens[1])
            // Even if a caller passes addSpecial=true directly on a BOS-prefixed string, ResolveAddSpecial prevents double BOS
            let directTokens = backend.Tokenize(planned.SharedPrefix, true, true)
            Assert.Equal(prefixTokens.Length, directTokens.Length)
            Assert.Equal(prefixTokens[0], directTokens[0])
        }

        // Verify CountPromptTokens matches actual Tokenize counts exactly
        let client = DecisionClient(backend, "non-qwen-test")
        let tokenCount = client.CountPromptTokens(probeReq)
        var expectedSuffixMax = 0
        for b in 0 ... planned.Branches.Length {
            let sLen = backend.Tokenize(planned.Branches[b].QuestionSuffix, false, true).Length
            if sLen > expectedSuffixMax {
                expectedSuffixMax = sLen
            }
        }
        Assert.Equal(prefixTokens.Length, tokenCount.SharedPrefixTokens)
        Assert.Equal(expectedSuffixMax, tokenCount.MaxBranchSuffixTokens)
        Assert.True(tokenCount.FitsContextWindow)

        // 1. ValidateLabels passes for all 3 questions
        client.ValidateLabels(probeReq)

        // 2. Execute full decision suite (Choice + Score + Noul) under StateFirstV1 with Permutations = 2
        let resp = client.Decide(probeReq)
        Assert.Equal(3, resp.Answers.Length)
        let teamAns = resp.GetAnswer("team")!!
        let urgAns = resp.GetAnswer("urgency")!!
        let refAns = resp.GetAnswer("refund")!!

        output.WriteLine(
            "StateFirstV1 (${layout.Name}, perms=2): team=${teamAns.SelectedChoice} (p=${teamAns.TopProbability:F4}, mass=${teamAns.LabelMass:F4}), urgency=${urgAns.ScoreValue:F4} (mass=${urgAns.LabelMass:F4}), refund=${refAns.NoulValue:F4} (mass=${refAns.LabelMass:F4})"
        )

        Assert.Equal("billing", teamAns.SelectedChoice)
        Assert.True(teamAns.LabelMass >= 0.50)
        Assert.True(urgAns.LabelMass >= 0.50)
        Assert.True(refAns.LabelMass >= 0.50)
        Assert.True(refAns.NoulValue > 0.5)

        // 3. Cross-request KV prefix reuse on a different question over the exact same state
        let secondReq = DecisionRequest.Create(
            "non-qwen-test",
            "Customer was charged twice on invoice #912 and asks for an immediate refund.",
            NamedQuestion(
                "escalate",
                Question.Noul("Should this billing issue be escalated to support?", "Yes, billing error", "No")
            )
        )
        secondReq.Options.Policy = PromptPolicy.StateFirstV1
        secondReq.Options.Layout = layout
        secondReq.Options.Permutations = 2
        secondReq.Options.FenceNonce = "aabbccddeeff0011"
        secondReq.Options.MinLabelMass = 0.05

        let secondResp = client.Decide(secondReq)
        Assert.Equal(prefixTokens.Length, backend.LastPrefixTokensReused)
        Assert.Equal(0, backend.LastPrefixTokensEvaluated)
        Assert.True(secondResp.Usage.CachedTokens >= prefixTokens.Length)
        output.WriteLine(
            "Cross-request prefix reuse (${layout.Name}): reused=${backend.LastPrefixTokensReused}, evaluated=${backend.LastPrefixTokensEvaluated}"
        )

        // 4. Auto-detected layout works when Options.Layout is omitted (nil)
        let autoReq = DecisionRequest.Create(
            "non-qwen-test",
            "The API server returned HTTP 500 errors and crashed in production.",
            NamedQuestion(
                "team",
                Question.Choice(
                    "Which team should handle this incident?",
                    ChoiceOption("billing", "Invoices and refunds"),
                    ChoiceOption("technical", "API outages and crashes")
                )
            )
        )
        autoReq.Options.Policy = PromptPolicy.PromptStructureV1
        autoReq.Options.Permutations = 2
        autoReq.Options.MinLabelMass = 0.05
        let autoResp = client.Decide(autoReq)
        Assert.Equal("technical", autoResp.GetAnswer("team")!!.SelectedChoice)
        output.WriteLine(
            "PromptStructureV1 auto-detected (${layout.Name}): team=${autoResp.GetAnswer("team")!!.SelectedChoice} (p=${autoResp.GetAnswer("team")!!.TopProbability:F4}, mass=${autoResp.GetAnswer("team")!!.LabelMass:F4})"
        )

        // 5. State budgeting + KeepHeadAndTail truncation under tight context window
        let longSb = StringBuilder()
        longSb.Append("Customer was charged twice on invoice #912 and demands an immediate billing refund. ")
        for i in 0 ... 250 {
            longSb.Append("Log line $i: routine heartbeat check succeeded with status 200 OK. ")
        }
        longSb.Append("Please refund the duplicate charge on invoice #912 now.")
        let truncReq = DecisionRequest.Create(
            "non-qwen-test",
            longSb.ToString(),
            NamedQuestion(
                "team",
                Question.Choice(
                    "Which team should handle this ticket?",
                    ChoiceOption("billing", "Invoices and refunds"),
                    ChoiceOption("technical", "Outages and bugs")
                )
            )
        )
        truncReq.Options.Policy = PromptPolicy.StateFirstV1
        truncReq.Options.Layout = layout
        truncReq.Options.Permutations = 2
        truncReq.Options.MaxContextTokens = 512
        truncReq.Options.StateTruncation = StateTruncationPolicy.KeepHeadAndTail
        truncReq.Options.MinLabelMass = 0.05
        let truncResp = client.Decide(truncReq)
        Assert.True(truncResp.StateBudget.StateTruncated)
        Assert.True(truncResp.StateBudget.PromptTokensAfterBudgeting <= 512)
        Assert.True(truncResp.GetAnswer("team")!!.LabelMass >= 0.50)

        // 6. Single-token label validation rejects multi-token labels cleanly with InvalidLabelTokenException
        let multiTokenEx = Assert.Throws[InvalidLabelTokenException](
            () -> backend.ResolveLabelTokenIdAtBoundary(
                layout.GetReadoutBoundaryPrefix(layout.ChoicePrefill),
                "QXZ9",
                layout.Name,
                layout.ChoicePrefill
            )
        )
        Assert.Equal(422, multiTokenEx.StatusCode)
        Assert.True(multiTokenEx.ActualTokenCount >= 2)
        output.WriteLine("Rejected multi-token label cleanly: ${multiTokenEx.Message}")

        // 7. Choice > 50 (two-letter labels AA..): either every label is a single distinct token in this vocab
        //    (e.g. Gemma 3's 262K vocab) or Cider rejects the first non-single-token label with InvalidLabelTokenException
        //    (e.g. Llama 3.2's 128K vocab splits "BQ" into ["B", "Q"]).
        let opts60 = [60]ChoiceOption
        for i in 0 ... 60 {
            opts60[i] = ChoiceOption("opt_$i", nil)
        }
        let wideReq = DecisionRequest.Create(
            "non-qwen-test",
            "Pick an option.",
            NamedQuestion("wide", Question.Choice("Pick one option.", opts60))
        )
        wideReq.Options.Layout = layout
        try {
            client.ValidateLabels(wideReq)
            output.WriteLine(
                "Choice(60) two-letter labels all validated as single distinct tokens for layout '${layout.Name}'"
            )
        } catch (wideEx InvalidLabelTokenException) {
            Assert.Equal(422, wideEx.StatusCode)
            Assert.True(
                wideEx.FailureKind == LabelTokenValidationFailure.NotSingleToken ||
                    wideEx.FailureKind == LabelTokenValidationFailure.BoundaryMerge
            )
            output.WriteLine("Choice(60) two-letter label validation rejected cleanly: ${wideEx.Message}")
        }

        // 8. Custom layout without a native special-token separator validates against the full QuestionSuffix
        //    and bypasses the compact boundary cache (zero unbounded cache growth across distinct questions).
        let cacheBefore = backend.BoundaryLabelCacheCount
        let plainLayout = PromptLayout(
            name: "plain-no-special-sep",
            supportsSystemRole: false,
            userPrefix: "USER:\n",
            userSuffix: "\n",
            assistantPrefix: "ASSISTANT:\n",
            controlTokens: []string{"USER:", "ASSISTANT:"}
        )
        for idx in 0 ... 3 {
            let plainReq = DecisionRequest.Create(
                "non-qwen-test",
                "Customer asked for invoice refund #$idx.",
                NamedQuestion("q_$idx", Question.ChoiceFromKeys("Pick team #$idx.", "billing", "tech"))
            )
            plainReq.Options.Layout = plainLayout
            client.ValidateLabels(plainReq)
        }
        Assert.Equal(cacheBefore, backend.BoundaryLabelCacheCount)

        // 9. Oversized boundaryPrefix (> 256 chars) bypasses cache in ResolveLabelTokenIdAtBoundary,
        //    and ValidateBranchLabels honours CancellationToken.
        let longBoundary = String('x', 300) + layout.ChoicePrefill
        let _ = backend.ResolveLabelTokenIdAtBoundary(longBoundary, "A", layout.Name, layout.ChoicePrefill)
        Assert.Equal(cacheBefore, backend.BoundaryLabelCacheCount)

        using let cancelledCts = CancellationTokenSource()
        cancelledCts.Cancel()
        Assert.Throws[OperationCanceledException](
            () -> backend.ValidateBranchLabels(planned.Branches[0], layout.Name, nil, cancelledCts.Token)
        )
    }
}
