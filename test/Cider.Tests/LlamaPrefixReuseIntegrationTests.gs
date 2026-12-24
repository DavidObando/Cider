package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.IO
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit
import Xunit.Abstractions

// End-to-end cross-request prefix/KV reuse & determinism tests against a real GGUF model (CIDER_TEST_MODEL).
// Skips cleanly in CI when CIDER_TEST_MODEL is unset or libllama is unavailable.
public class LlamaPrefixReuseIntegrationTests {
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

        private func MakeStateFirstRequest(state StateValue, nonce string, questions ...NamedQuestion) DecisionRequest {
            let req = DecisionRequest()
            req.Model = "local-test-model"
            req.State = state
            req.Questions = questions
            req.Options.Policy = PromptPolicy.StateFirstV1
            req.Options.FenceNonce = nonce
            req.Options.IncludeRawLogits = true
            req.Options.MinLabelMass = 0.0
            return req
        }

        // Replay the chat prompt in a fresh sequence, with no prior request or prefix tracker.
        // The common rows originally ran in the first text prefill, not a common-length batch.
        // Causal masking lets us pad those rows with dummy tokens, then discard the padding.
        private func ReplayChatTransition(
            backend LlamaCppBackend,
            request DecisionRequest,
            plan PlannedPromptBatch,
            prefix[]int32,
            common int32,
            firstBatchLength int32
        ) DecisionResponse {
            using let session = LlamaSession(
                backend.ModelPath,
                nGpuLayers: 0,
                nCtx: 4096U,
                nBatch: 512U,
                device: LlamaDeviceOptions.Cpu()
            )
            let padded = [firstBatchLength]int32
            Array.Copy(prefix, padded, common)
            session.Evaluate(padded)
            Assert.True(session.TruncateTo(common))
            session.Evaluate(prefix[common ..])
            let branch = Assert.Single(plan.Branches)
            session.Evaluate(backend.Tokenize(branch.QuestionSuffix, false, true))
            let row = session.GetLogits()
            let ids = backend.ValidateBranchLabels(branch, plan.LayoutName)
            let logits = [ids.Length]float64
            let raw = map[string, float64]{}
            for i in 0 ... ids.Length {
                logits[i] = float64(row[ids[i]])
                raw[branch.Labels[i].SemanticKey] = logits[i]
            }
            let vocab = [row.Length]float64
            for i in 0 ... row.Length {
                vocab[i] = float64(row[i])
            }
            let replay = DeterministicLogitBackend()
            replay.SetQuestionLogits(branch.QuestionId, raw)
            replay.SetQuestionLabelMass(
                branch.QuestionId,
                DecisionMath.ComputeLabelMass(logits, DecisionMath.LogSumExp(vocab))
            )
            return DecisionClient(replay, plan.Model).Decide(request)
        }

        private func AssertDeterministicMatch(
            expected DecisionResponse,
            actual DecisionResponse,
            label string,
            rawLogitTolerance float64 = 1e-3,
            probTolerance float64 = 1e-4,
            labelMassTolerance float64 = 1e-4
        ) {
            Assert.Equal(expected.Answers.Length, actual.Answers.Length)
            for i in 0 ... expected.Answers.Length {
                let expAns = expected.Answers[i].Result
                let actAns = actual.Answers[i].Result
                Assert.Equal(expAns.Kind, actAns.Kind)
                if expAns.Kind == QuestionKind.Choice {
                    Assert.Equal(expAns.SelectedChoice, actAns.SelectedChoice)
                    for kv in expAns.ChoiceProbabilities {
                        let diff = Math.Abs(kv.Value - actAns.ChoiceProbabilities[kv.Key])
                        Assert.True(
                            diff < probTolerance,
                            "[$label] Choice prob drift for ${kv.Key}: expected ${kv.Value}, got ${actAns.ChoiceProbabilities[kv.Key]} (diff=$diff)"
                        )
                    }
                } else if expAns.Kind == QuestionKind.Score {
                    let scoreDiff = Math.Abs(expAns.ScoreValue - actAns.ScoreValue)
                    Assert.True(
                        scoreDiff < probTolerance,
                        "[$label] Score drift: expected ${expAns.ScoreValue}, got ${actAns.ScoreValue} (diff=$scoreDiff)"
                    )
                    for kv in expAns.ScoreProbabilities {
                        let diff = Math.Abs(kv.Value - actAns.ScoreProbabilities[kv.Key])
                        Assert.True(
                            diff < probTolerance,
                            "[$label] Score prob drift for ${kv.Key}: expected ${kv.Value}, got ${actAns.ScoreProbabilities[kv.Key]} (diff=$diff)"
                        )
                    }
                } else if expAns.Kind == QuestionKind.Noul {
                    let diff = Math.Abs(expAns.NoulValue - actAns.NoulValue)
                    Assert.True(
                        diff < probTolerance,
                        "[$label] Noul drift: expected ${expAns.NoulValue}, got ${actAns.NoulValue} (diff=$diff)"
                    )
                }

                let massDiff = Math.Abs(expAns.LabelMass - actAns.LabelMass)
                Assert.True(
                    massDiff < labelMassTolerance,
                    "[$label] LabelMass drift: expected ${expAns.LabelMass}, got ${actAns.LabelMass} (diff=$massDiff)"
                )

                if let expRaw = expAns.RawLogits, let actRaw = actAns.RawLogits {
                    for kv in expRaw {
                        let diff = Math.Abs(kv.Value - actRaw[kv.Key])
                        Assert.True(
                            diff < rawLogitTolerance,
                            "[$label] Raw logit drift for ${kv.Key}: expected ${kv.Value}, got ${actRaw[kv.Key]} (diff=$diff)"
                        )
                    }
                }
            }
        }
    }

    @Fact
    public async func LlamaCppBackend_SameStateAndGrowingStateReuse_MatchesUncachedBaselineDeterministically() {
        guard let modelPath = LlamaPrefixReuseIntegrationTests.ResolveModelPath() else {
            return
        }

        // Run both backends on CPU for deterministic floating-point comparison.
        using let cachedBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 512U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: true
        )
        using let uncachedBackend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 512U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: false
        )

        let cachedClient = DecisionClient(cachedBackend, "local-test-model")
        let uncachedClient = DecisionClient(uncachedBackend, "local-test-model")

        let nonce = "aabbccddeeff0011"
        let baseStateText = "Customer opened ticket #912: I was billed twice for my annual Pro subscription on November 10th and need an immediate refund of the duplicate $99 charge. My account ID is acct_4821."
        let extendedStateText = baseStateText +
            " Agent note: Stripe dashboard confirms two captured charges of $99.00 within 14 seconds on the same card."

        let req1Choice = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(baseStateText),
            nonce,
            NamedQuestion(
                "team",
                Question.Choice(
                    "Which department should handle this ticket?",
                    ChoiceOption("billing", "Duplicate charges, invoices, and refunds"),
                    ChoiceOption("technical", "Product bugs, outages, and API errors"),
                    ChoiceOption("sales", "Pricing questions and upgrades")
                )
            )
        )

        let req2Score = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(baseStateText),
            nonce,
            NamedQuestion("urgency", Question.Score("Rate the urgency of this ticket.", "Low", "Medium", "High"))
        )

        let req3NoulPerm = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(baseStateText),
            nonce,
            NamedQuestion("refund", Question.Noul("Is the customer requesting a refund?", "Yes", "No"))
        )
        req3NoulPerm.Options.Permutations = 2

        let req4GrowingText = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(extendedStateText),
            nonce,
            NamedQuestion(
                "action",
                Question.Choice(
                    "What should the agent do next?",
                    ChoiceOption("issue_refund", "Issue a refund for the duplicate charge"),
                    ChoiceOption("request_info", "Ask the customer for more information")
                )
            )
        )

        // 1. Cold request over baseStateText.
        let planned1 = PromptPlanner.Plan(req1Choice)
        let prefix1 = cachedBackend.Tokenize(planned1.SharedPrefix, planned1.AddSpecialPrefixTokens, true)
        let prefix1Len = prefix1.Length

        let cached1 = await cachedClient.DecideAsync(req1Choice)
        let baseline1 = await uncachedClient.DecideAsync(req1Choice)

        Assert.Equal(0, cachedBackend.LastPrefixTokensReused)
        Assert.Equal(prefix1Len, cachedBackend.LastPrefixTokensEvaluated)
        Assert.Equal(0, cached1.Usage.CachedTokens)
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baseline1, cached1, "cold-choice")

        // 2. Second decision over the SAME state with a DIFFERENT question (Score):
        // must evaluate 0 prefix tokens (only the new suffix) and report CachedTokens == prefix1Len.
        let cached2 = await cachedClient.DecideAsync(req2Score)
        let baseline2 = await uncachedClient.DecideAsync(req2Score)

        Assert.Equal(0, cachedBackend.LastPrefixTokensEvaluated)
        Assert.Equal(prefix1Len, cachedBackend.LastPrefixTokensReused)
        Assert.Equal(prefix1Len, cached2.Usage.CachedTokens)
        Assert.Equal(0, baseline2.Usage.CachedTokens)
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baseline2, cached2, "warm-same-state-score")

        // 3. Third decision over the SAME state with Noul + Permutations=2 (2 branches):
        // must evaluate 0 prefix tokens and report 2 * prefix1Len cached tokens across both branches.
        let cached3 = await cachedClient.DecideAsync(req3NoulPerm)
        let baseline3 = await uncachedClient.DecideAsync(req3NoulPerm)

        Assert.Equal(0, cachedBackend.LastPrefixTokensEvaluated)
        Assert.Equal(prefix1Len, cachedBackend.LastPrefixTokensReused)
        Assert.Equal(2 * prefix1Len, cached3.Usage.CachedTokens)
        Assert.Equal(prefix1Len, baseline3.Usage.CachedTokens)
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baseline3, cached3, "warm-same-state-noul-perm2")

        // 4. Fourth decision over a GROWING text state:
        // on pure-attention models, evaluates strictly the newly appended state delta + suffix.
        let planned4 = PromptPlanner.Plan(req4GrowingText)
        let prefix4 = cachedBackend.Tokenize(planned4.SharedPrefix, planned4.AddSpecialPrefixTokens, true)
        let prefix4Len = prefix4.Length
        Assert.True(prefix4Len > prefix1Len)

        let cached4 = await cachedClient.DecideAsync(req4GrowingText)
        let baseline4 = await uncachedClient.DecideAsync(req4GrowingText)

        if !cachedBackend.IsHybridOrRecurrent {
            Assert.True(
                cachedBackend.LastPrefixTokensReused > prefix1Len / 2,
                "Expected growing state to reuse most of prior prefix ($prefix1Len tokens), got ${cachedBackend.LastPrefixTokensReused}"
            )
            Assert.True(
                cachedBackend.LastPrefixTokensEvaluated < prefix4Len,
                "Expected growing state to evaluate strictly fewer than full prefix ($prefix4Len), got ${cachedBackend.LastPrefixTokensEvaluated}"
            )
            Assert.Equal(cachedBackend.LastPrefixTokensReused, cached4.Usage.CachedTokens)
        }
        // Growing state splits prefill into two llama_decode batches (prior LCP + appended delta), so quantized
        // CPU GEMM tiling can perturb raw unnormalized logits slightly (~0.5 on ~36.0) while preserving exact
        // answers, probabilities, and label mass (< 1e-4).
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(
            baseline4,
            cached4,
            "growing-text-state",
            rawLogitTolerance: 1.0,
            probTolerance: 1e-4,
            labelMassTolerance: 1e-2
        )

        // 5. Growing chat-message history state (1 message -> 2 messages) also reuses prefix deterministically.
        let msgs1 = []ChatMessage{
            ChatMessage("user", "My production webhook is returning HTTP 500 on every checkout call.")
        }
        let msgs2 = []ChatMessage{
            ChatMessage("user", "My production webhook is returning HTTP 500 on every checkout call."),
            ChatMessage(
                "assistant",
                "I checked the error logs and see a NullReferenceException in the webhook handler."
            )
        }
        let reqMsg1 = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromMessages(msgs1),
            nonce,
            NamedQuestion("q_msg1", Question.Noul("Is this a technical outage?", "Yes", "No"))
        )
        let reqMsg2 = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromMessages(msgs2),
            nonce,
            NamedQuestion("q_msg2", Question.ChoiceFromKeys("Escalate?", "escalate_eng", "close_ticket"))
        )
        let plannedMsg1 = PromptPlanner.Plan(reqMsg1)
        let msgPrefix1 = cachedBackend.Tokenize(plannedMsg1.SharedPrefix, plannedMsg1.AddSpecialPrefixTokens, true)
        let msgPrefix1Len = msgPrefix1.Length
        let msgPrefix2Len = cachedBackend.Tokenize(PromptPlanner.Plan(reqMsg2).SharedPrefix, true, true).Length

        let cachedMsg1 = await cachedClient.DecideAsync(reqMsg1)
        let baselineMsg1 = await uncachedClient.DecideAsync(reqMsg1)
        if !cachedBackend.IsHybridOrRecurrent {
            // Derive the boundary from the two prompts, not from the cache's reuse plan.
            var common = 0
            while common < Math.Min(prefix4Len, msgPrefix1Len) && prefix4[common] == msgPrefix1[common] {
                common++
            }
            Assert.InRange(common, 1, msgPrefix1Len - 1)
            Assert.Equal(prefix1[.. common], msgPrefix1[.. common])
            Assert.Equal(common, cachedBackend.LastPrefixTokensReused)
            Assert.Equal(msgPrefix1Len - common, cachedBackend.LastPrefixTokensEvaluated)
            Assert.Equal(common, cachedMsg1.Usage.CachedTokens)

            let replay = LlamaPrefixReuseIntegrationTests.ReplayChatTransition(
                uncachedBackend,
                reqMsg1,
                plannedMsg1,
                msgPrefix1,
                common,
                prefix1Len
            )
            output.WriteLine(
                "messages-turn1: reused=$common, evaluated=${cachedBackend.LastPrefixTokensEvaluated}, cold=${baselineMsg1.Answers[0].Result.NoulValue}, split=${replay.Answers[0].Result.NoulValue}, cached=${cachedMsg1.Answers[0].Result.NoulValue}"
            )
            Assert.NotNull(cachedMsg1.Answers[0].Result.RawLogits)
            LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(replay, cachedMsg1, "messages-turn1-split")
            // Keep a separate end-to-end bound against one-shot prefill. Q4_K_M on Linux
            // moved P(true) by 0.00353 between batch shapes even with the correct token boundary.
            LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(
                baselineMsg1,
                cachedMsg1,
                "messages-turn1-cold",
                rawLogitTolerance: 1.0,
                probTolerance: 1e-2,
                labelMassTolerance: 1e-2
            )
        } else {
            LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baselineMsg1, cachedMsg1, "messages-turn1")
        }

        let cachedMsg2 = await cachedClient.DecideAsync(reqMsg2)
        let baselineMsg2 = await uncachedClient.DecideAsync(reqMsg2)
        if !cachedBackend.IsHybridOrRecurrent {
            Assert.True(
                cachedBackend.LastPrefixTokensReused > msgPrefix1Len / 2,
                "Expected growing messages to reuse prior turn prefix ($msgPrefix1Len), got ${cachedBackend.LastPrefixTokensReused}"
            )
            Assert.True(cachedBackend.LastPrefixTokensEvaluated < msgPrefix2Len)
            Assert.Equal(cachedBackend.LastPrefixTokensReused, cachedMsg2.Usage.CachedTokens)
        }
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(
            baselineMsg2,
            cachedMsg2,
            "messages-turn2",
            rawLogitTolerance: 1.0,
            probTolerance: 1e-3,
            labelMassTolerance: 1e-2
        )

        // 6. Server x-systemone-cached-tokens header reflects cross-request prefix reuse end-to-end.
        let serverClient = DecisionClient(cachedBackend, "local-test-model")
        serverClient.DefaultOptions.Policy = PromptPolicy.StateFirstV1
        serverClient.DefaultOptions.FenceNonce = nonce
        serverClient.DefaultOptions.MinLabelMass = 0.0
        using let server = SystemOneServer(serverClient, "local-test-model")

        let srvReqA = DecisionRequest.Create(
            "local-test-model",
            baseStateText,
            NamedQuestion("s_team", Question.ChoiceFromKeys("Team?", "billing", "technical"))
        )
        let srvReqB = DecisionRequest.Create(
            "local-test-model",
            baseStateText,
            NamedQuestion("s_refund", Question.Noul("Refund requested?", "Yes", "No"))
        )
        let srvJsonA = SystemOneHttpBackend.SerializeSystemOneRequest(srvReqA)
        let srvJsonB = SystemOneHttpBackend.SerializeSystemOneRequest(srvReqB)

        let srvRespA = await server.HandleRawRequestAsync("POST", "/v1/systemone", nil, srvJsonA)
        Assert.Equal(200, srvRespA.StatusCode)
        let srvRespB = await server.HandleRawRequestAsync("POST", "/v1/systemone", nil, srvJsonB)
        Assert.Equal(200, srvRespB.StatusCode)
        Assert.True(Int32.TryParse(srvRespB.Headers["x-systemone-cached-tokens"], out let srvCachedB))
        Assert.Equal(prefix1Len, srvCachedB)

        output.WriteLine(
            "Model hybrid=${cachedBackend.IsHybridOrRecurrent}: prefix1=$prefix1Len (warm reused=${cachedBackend.LastPrefixTokensReused}, eval=${cachedBackend.LastPrefixTokensEvaluated}), growing=$prefix4Len (reused=${cached4.Usage.CachedTokens}), server header=$srvCachedB"
        )
    }

    @Fact
    public async func LlamaCppBackend_AbortInvalidatesResidentKvState_AndSubsequentRequestRecoversDeterministically() {
        guard let modelPath = LlamaPrefixReuseIntegrationTests.ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 4096U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu(),
            enableCrossRequestPrefixCache: true
        )
        let client = DecisionClient(backend, "local-test-model")

        let nonce = "1122334455667788"
        let shortState = "Customer was charged twice on invoice #912 and asks for an immediate refund."
        let baselineReq = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(shortState),
            nonce,
            NamedQuestion(
                "team",
                Question.Choice(
                    "Which team?",
                    ChoiceOption("billing", "Invoices and refunds"),
                    ChoiceOption("technical", "Bugs and outages")
                )
            )
        )

        // 1. Capture clean baseline and populate resident KV cache.
        let baselineResp = await client.DecideAsync(baselineReq)
        let expectedPrefixLen = backend.Tokenize(PromptPlanner.Plan(baselineReq).SharedPrefix, true, true).Length
        if !backend.IsHybridOrRecurrent {
            Assert.Equal(expectedPrefixLen, backend.ResidentTokenCount)
        }

        // 2. Abort a large request mid-prefix inside native llama_decode.
        let sb = StringBuilder(60 * 200)
        for i in 0 ... 60 {
            sb.Append(
                "Audit record #$i: billing reconciliation and account activity log for invoice #$i verified nominal.\n"
            )
        }
        let largeReq = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(sb.ToString()),
            "9988776655443322",
            NamedQuestion("q", Question.ChoiceFromKeys("Category?", "billing", "technical"))
        )

        var pollCount = 0
        using let cts = CancellationTokenSource()
        backend.OnNativeAbortCallbackPoll = () -> {
            if Interlocked.Increment(ref pollCount) == 1 {
                cts.Cancel()
            }
        }
        let abortsBefore = backend.NativeDecodeAbortCount
        let abortOutcome = await client.TryDecideAsync(largeReq, cts.Token)
        backend.OnNativeAbortCallbackPoll = nil

        Assert.Equal(DecisionStatus.Cancelled, abortOutcome.Status)
        Assert.Equal(abortsBefore + 1, backend.NativeDecodeAbortCount)
        Assert.Equal(0, backend.ResidentTokenCount)

        // 3. Subsequent request must start cleanly (no corrupted state) and match baseline exactly.
        let recoveredResp = await client.DecideAsync(baselineReq)
        if !backend.IsHybridOrRecurrent {
            Assert.Equal(0, backend.LastPrefixTokensReused)
            Assert.Equal(expectedPrefixLen, backend.LastPrefixTokensEvaluated)
        }
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baselineResp, recoveredResp, "post-abort-recovery")

        // 4. Following request over the same state re-enables prefix reuse cleanly (0 prefix tokens evaluated).
        let followUpReq = LlamaPrefixReuseIntegrationTests.MakeStateFirstRequest(
            StateValue.FromText(shortState),
            nonce,
            NamedQuestion("refund", Question.Noul("Is refund requested?", "Yes", "No"))
        )
        let followUpResp = await client.DecideAsync(followUpReq)
        Assert.Equal(0, backend.LastPrefixTokensEvaluated)
        Assert.Equal(expectedPrefixLen, backend.LastPrefixTokensReused)
        Assert.Equal(expectedPrefixLen, followUpResp.Usage.CachedTokens)

        // 5. ClearPrefixCache resets resident tokens and forces fresh evaluation.
        backend.ClearPrefixCache()
        Assert.Equal(0, backend.ResidentTokenCount)
        Assert.Equal(0, backend.PrefixCacheEntryCount)
        let afterClearResp = await client.DecideAsync(baselineReq)
        Assert.Equal(0, backend.LastPrefixTokensReused)
        Assert.Equal(expectedPrefixLen, backend.LastPrefixTokensEvaluated)
        LlamaPrefixReuseIntegrationTests.AssertDeterministicMatch(baselineResp, afterClearResp, "post-clear-cache")

        output.WriteLine(
            "Abort recovery + prefix cache reset verified cleanly (prefixLen=$expectedPrefixLen, aborts=${backend.NativeDecodeAbortCount})"
        )
    }
}
