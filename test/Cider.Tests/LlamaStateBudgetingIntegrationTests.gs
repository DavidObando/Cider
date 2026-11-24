package Cider.Tests

import Cider
import Cider.Native
import System
import System.IO
import System.Text
import System.Threading.Tasks
import Xunit
import Xunit.Abstractions

// End-to-end state token budgeting and truncation integration tests against a real GGUF model (CIDER_TEST_MODEL).
// Skips cleanly in CI when CIDER_TEST_MODEL is unset or libllama is unavailable.
public class LlamaStateBudgetingIntegrationTests {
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

        private func MakeTicketRequest(
            stateText string,
            policy PromptPolicy = PromptPolicy.StateFirstV1
        ) DecisionRequest {
            let req = DecisionRequest()
            req.Model = "local-test-model"
            req.State = StateValue.FromText(stateText)
            req.Questions = []NamedQuestion{
                NamedQuestion(
                    "team",
                    Question.Choice(
                        "Which team should handle this customer ticket?",
                        ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                        ChoiceOption("technical", "API outages and product bugs")
                    )
                )
            }
            req.Options.Policy = policy
            req.Options.FenceNonce = "deadbeefcafebabe"
            req.Options.MinLabelMass = 0.0
            return req
        }

        private func BuildOversizedState() string {
            let sb = StringBuilder()
            sb.Append("HEAD_CONTEXT: Customer was charged twice on invoice #912 and asks for a billing refund. ")
            for i in 0 ... 220 {
                sb.Append("Audit log line $i: routine system heartbeat check succeeded with status OK. ")
            }
            sb.Append("TAIL_CONTEXT: Please refund the duplicate invoice #912 charge immediately.")
            return sb.ToString()
        }
    }

    @Fact
    public func LlamaCppBackend_CountPromptTokens_MatchesActualLlamaTokenizeCount() {
        guard let modelPath = LlamaStateBudgetingIntegrationTests.ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 512U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu()
        )
        let client = DecisionClient(backend, "local-test-model")

        let req = LlamaStateBudgetingIntegrationTests.MakeTicketRequest(
            "Customer was charged twice on invoice #912 and needs a refund."
        )
        let count = client.CountPromptTokens(req)
        let batch = PromptPlanner.Plan(req)

        let actualPrefixLen = backend.Tokenize(batch.SharedPrefix, true, true).Length
        let actualSuffixLen = backend.Tokenize(batch.Branches[0].QuestionSuffix, false, true).Length

        Assert.Equal(backend.ContextWindowTokens, count.ContextWindowTokens)
        Assert.Equal(512, count.ContextWindowTokens)
        Assert.Equal(actualPrefixLen, count.SharedPrefixTokens)
        Assert.Equal(actualSuffixLen, count.MaxBranchSuffixTokens)
        Assert.Equal(actualPrefixLen + actualSuffixLen, count.MaxTotalTokens)
        Assert.True(count.StateTokens > 0)
        Assert.True(count.FitsContextWindow)

        output.WriteLine(
            "CountPromptTokens exact match: prefix=${count.SharedPrefixTokens}, suffix=${count.MaxBranchSuffixTokens}, total=${count.MaxTotalTokens}/${count.ContextWindowTokens}, state=${count.StateTokens}"
        )
    }

    @Fact
    public async func LlamaCppBackend_OversizedState_UnderReject_ReturnsStateTooLarge_AndSubsequentNormalRequestSucceeds() {
        guard let modelPath = LlamaStateBudgetingIntegrationTests.ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 512U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu()
        )
        let client = DecisionClient(backend, "local-test-model")

        let oversizedReq = LlamaStateBudgetingIntegrationTests.MakeTicketRequest(
            LlamaStateBudgetingIntegrationTests.BuildOversizedState()
        )
        oversizedReq.Options.StateTruncation = StateTruncationPolicy.Reject

        let planned = client.CountPromptTokens(oversizedReq)
        Assert.False(planned.FitsContextWindow)
        Assert.True(planned.MaxTotalTokens > 512)

        // 1. TryDecideOutcome and TryDecideAsync cleanly report DecisionStatus.StateTooLarge without crashing llama_decode.
        let syncOutcome = client.TryDecideOutcome(oversizedReq)
        Assert.Equal(DecisionStatus.StateTooLarge, syncOutcome.Status)
        Assert.True(syncOutcome.IsStateTooLarge)
        let ex = Assert.IsType[StateTooLargeException](syncOutcome.Error)
        Assert.Equal(512, ex.ContextWindowTokens)
        Assert.Equal(planned.MaxTotalTokens, ex.RequiredTokens)

        let asyncOutcome = await client.TryDecideAsync(oversizedReq)
        Assert.Equal(DecisionStatus.StateTooLarge, asyncOutcome.Status)

        // 2. Direct ScoreBatch bypass also throws StateTooLargeException instead of crashing native llama_decode.
        let rawBatch = PromptPlanner.Plan(oversizedReq)
        Assert.Throws[StateTooLargeException](() -> backend.ScoreBatch(rawBatch, oversizedReq))

        // 3. Subsequent normal request on the exact same backend succeeds cleanly.
        let normalReq = LlamaStateBudgetingIntegrationTests.MakeTicketRequest(
            "Customer was charged twice on invoice #912 and needs a billing refund."
        )
        let normalOutcome = await client.TryDecideAsync(normalReq)
        Assert.Equal(DecisionStatus.Succeeded, normalOutcome.Status)
        Assert.NotNull(normalOutcome.Response)
        if let resp = normalOutcome.Response {
            Assert.False(resp.StateBudget.StateTruncated)
            Assert.True(resp.StateBudget.StateTokensUsed > 0)
            Assert.Equal(0, resp.StateBudget.StateTokensDropped)
            Assert.True(resp.GetAnswer("team") != nil)
        }

        output.WriteLine(
            "Rejected ${planned.MaxTotalTokens}-token prompt cleanly (nCtx=512); subsequent normal request succeeded."
        )
    }

    @Fact
    public async func LlamaCppBackend_OversizedState_UnderKeepHeadAndTail_SucceedsWithRealDecode_AndReportsBudget() {
        guard let modelPath = LlamaStateBudgetingIntegrationTests.ResolveModelPath() else {
            return
        }

        using let backend = LlamaCppBackend(
            modelPath,
            nGpuLayers: 0,
            nCtx: 512U,
            nBatch: 256U,
            device: LlamaDeviceOptions.Cpu()
        )
        let client = DecisionClient(backend, "local-test-model")

        let oversizedReq = LlamaStateBudgetingIntegrationTests.MakeTicketRequest(
            LlamaStateBudgetingIntegrationTests.BuildOversizedState()
        )
        oversizedReq.Options.StateTruncation = StateTruncationPolicy.KeepHeadAndTail
        oversizedReq.Options.StateTruncationHeadRatio = 0.5
        oversizedReq.Options.StateTruncationMarker = "\n...[truncated]...\n"

        let planned = client.CountPromptTokens(oversizedReq)
        Assert.False(planned.FitsContextWindow)
        Assert.True(planned.MaxTotalTokens > 1000)

        let outcome = await client.TryDecideAsync(oversizedReq)
        Assert.Equal(DecisionStatus.Succeeded, outcome.Status)
        Assert.NotNull(outcome.Response)
        if let resp = outcome.Response {
            Assert.True(resp.StateBudget.StateTruncated)
            Assert.Equal(512, resp.StateBudget.ContextWindowTokens)
            Assert.Equal(planned.StateTokens, resp.StateBudget.OriginalStateTokens)
            Assert.True(resp.StateBudget.StateTokensUsed > 0)
            Assert.True(resp.StateBudget.StateTokensDropped > 0)
            Assert.Equal(
                resp.StateBudget.OriginalStateTokens,
                resp.StateBudget.StateTokensUsed + resp.StateBudget.StateTokensDropped
            )
            Assert.True(resp.StateBudget.PromptTokensAfterBudgeting <= 512)
            Assert.True(resp.Usage.InputTokens <= 512)
            Assert.True(resp.Usage.InputTokens > 0)
            Assert.Equal("billing", resp.GetAnswer("team")?.SelectedChoice)

            output.WriteLine(
                "Truncated real prompt from ${resp.StateBudget.PromptTokensBeforeTruncation} -> ${resp.StateBudget.PromptTokensAfterBudgeting} tokens (nCtx=512); state used=${resp.StateBudget.StateTokensUsed}, dropped=${resp.StateBudget.StateTokensDropped}, choice=${resp.GetAnswer("team")?.SelectedChoice}"
            )
        }
    }
}
