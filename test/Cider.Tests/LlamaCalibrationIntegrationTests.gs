package Cider.Tests

import Cider
import Cider.Native
import Cider.Server
import System
import System.IO
import System.Threading
import Xunit
import Xunit.Abstractions

// Model-gated native GGUF integration tests for packaged calibration workflow (issue #30, ADR-0018).
// Runs when CIDER_TEST_MODEL points to an existing local GGUF file (e.g. Qwen3-0.6B); skips cleanly in CI.
public class LlamaCalibrationIntegrationTests {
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
    }

    @Fact
    public func LlamaCppBackend_Fit_Save_Reload_Reproduces_Calibrated_Probabilities_And_Rejects_Tampered_Hash() {
        guard let modelPath = ResolveModelPath() else {
            output.WriteLine("Skipping native calibration test: CIDER_TEST_MODEL is unset or missing.")
            return
        }

        let scratchDir = Path.Combine(AppContext.BaseDirectory, "llama-cal-test-${Guid.NewGuid():N}")
        Directory.CreateDirectory(scratchDir)

        try {
            using let backend = LlamaCppBackend(
                modelPath,
                nGpuLayers: 0,
                nCtx: 1024U,
                nBatch: 512U,
                device: LlamaDeviceOptions.ExplicitCpu(),
                explicitConfiguration: true
            )

            // Verify IModelIdentityProvider reuses BoundFileHasher without allocating the embedding context
            let idProvider = backend as IModelIdentityProvider
            Assert.NotNull(idProvider)
            let modelHash = idProvider!!.GetModelHash(CancellationToken.None)
            Assert.True(CalibrationProfile.IsValidSha256Hex(modelHash))
            Assert.Equal(backend.ModelHash, modelHash)
            Assert.False(backend.HasEmbeddingContextAllocated)

            let deptQ = Question.Choice(
                "Which team should handle this customer ticket?",
                ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                ChoiceOption("technical", "API errors, crashes, and service outages")
            )
            let urgQ = Question.Score(
                "How urgent is this customer issue?",
                "Low: general question",
                "Medium: minor inconvenience",
                "High: duplicate charge or production outage"
            )
            let refundQ = Question.Noul(
                "Is the customer asking for a refund?",
                "The customer explicitly asks for money back or a refund.",
                "The customer does not ask for a refund."
            )

            let examples = []CalibrationExample{
                CalibrationExample.Choice(
                    "dept",
                    "I was charged twice on invoice #412 and need a refund.",
                    deptQ,
                    "billing"
                ),
                CalibrationExample.Choice(
                    "dept",
                    "Our webhook endpoint returns HTTP 500 on every call.",
                    deptQ,
                    "technical"
                ),
                CalibrationExample.Choice(
                    "dept",
                    "Please update the VAT number on my monthly receipt.",
                    deptQ,
                    "billing"
                ),
                CalibrationExample.Choice(
                    "dept",
                    "The mobile app crashes immediately after sign-in.",
                    deptQ,
                    "technical"
                ),
                CalibrationExample.Score("urg", "Where can I download last year's PDF receipts?", urgQ, 0),
                CalibrationExample.Score("urg", "The settings page takes a couple seconds to load.", urgQ, 1),
                CalibrationExample.Score("urg", "Production checkout is down for all customers right now!", urgQ, 2),
                CalibrationExample.Noul(
                    "refund",
                    "Please refund my duplicate credit card charge immediately.",
                    refundQ,
                    true
                ),
                CalibrationExample.Noul(
                    "refund",
                    "I want my money back for the accidental subscription renewal.",
                    refundQ,
                    true
                ),
                CalibrationExample.Noul("refund", "How do I invite a second teammate to my workspace?", refundQ, false),
                CalibrationExample.Noul(
                    "refund",
                    "Can you explain the rate limits on the starter plan?",
                    refundQ,
                    false
                )
            }

            let fitClient = DecisionClient(backend, "local-gguf", explicitConfiguration: true)
            let fitOpts = CalibrationFitOptions()
            fitOpts.Policy = PromptPolicy.StateFirstV1
            fitOpts.Permutations = 2
            fitOpts.FitNoulBias = true
            fitOpts.TargetSelectiveAccuracy = 0.80
            fitOpts.FenceNonce = "0123456789abcdef"

            let detailed = CalibrationWorkflow.FitDetailed(fitClient, examples, fitOpts)
            let profile = detailed.Profile

            Assert.Equal(modelHash, profile.ModelHash)
            Assert.Equal(3, profile.Entries.Count)
            output.WriteLine(CalibrationCli.FormatMetricsReport(profile, "<memory>"))

            let calPath = Path.Combine(scratchDir, "qwen-calibration.json")
            profile.SaveToFile(calPath)

            // Reload into a fresh DecisionClient and verify exact probability reproduction
            let freshClient = DecisionClient(backend, "local-gguf", explicitConfiguration: true)
            freshClient.LoadCalibration(calPath)

            let deptPred0 = detailed.QuestionResults["dept"].Predictions[0]
            let deptReq = DecisionRequest.Create(
                "local-gguf",
                examples[deptPred0.ExampleIndex].State.TextValue,
                NamedQuestion("dept", deptQ)
            )
            deptReq.Options.Policy = PromptPolicy.StateFirstV1
            deptReq.Options.FenceNonce = "0123456789abcdef"
            let deptAns = freshClient.Decide(deptReq).GetAnswer("dept")!!
            Assert.InRange(
                Math.Abs(deptAns.ChoiceProbabilities["billing"] - deptPred0.ProbabilitiesAfter[0]),
                0.0,
                1e-9
            )
            Assert.InRange(
                Math.Abs(deptAns.ChoiceProbabilities["technical"] - deptPred0.ProbabilitiesAfter[1]),
                0.0,
                1e-9
            )

            let urgPred2 = detailed.QuestionResults["urg"].Predictions[2]
            let urgReq = DecisionRequest.Create(
                "local-gguf",
                examples[urgPred2.ExampleIndex].State.TextValue,
                NamedQuestion("urg", urgQ)
            )
            urgReq.Options.Policy = PromptPolicy.StateFirstV1
            urgReq.Options.FenceNonce = "0123456789abcdef"
            let urgAns = freshClient.Decide(urgReq).GetAnswer("urg")!!
            Assert.InRange(Math.Abs(urgAns.ScoreProbabilities["0"] - urgPred2.ProbabilitiesAfter[0]), 0.0, 1e-9)
            Assert.InRange(Math.Abs(urgAns.ScoreProbabilities["1"] - urgPred2.ProbabilitiesAfter[1]), 0.0, 1e-9)
            Assert.InRange(Math.Abs(urgAns.ScoreProbabilities["2"] - urgPred2.ProbabilitiesAfter[2]), 0.0, 1e-9)

            let refundPred0 = detailed.QuestionResults["refund"].Predictions[0]
            let refundReq = DecisionRequest.Create(
                "local-gguf",
                examples[refundPred0.ExampleIndex].State.TextValue,
                NamedQuestion("refund", refundQ)
            )
            refundReq.Options.Policy = PromptPolicy.StateFirstV1
            refundReq.Options.FenceNonce = "0123456789abcdef"
            let refundAns = freshClient.Decide(refundReq).GetAnswer("refund")!!
            Assert.InRange(Math.Abs(refundAns.NoulValue - refundPred0.ProbabilitiesAfter[0]), 0.0, 1e-9)

            // Tampering with model_hash must throw CalibrationMismatchException!
            let tampered = profile.Clone()
            let flippedFirst = if modelHash[0] == 'a' {
                "b"
            } else {
                "a"
            }
            tampered.ModelHash = flippedFirst + modelHash[1 ..]
            let tamperedPath = Path.Combine(scratchDir, "tampered-calibration.json")
            tampered.SaveToFile(tamperedPath)

            let rejectClient = DecisionClient(backend, "local-gguf", explicitConfiguration: true)
            let mismatchEx = Assert.Throws[CalibrationMismatchException](
                () -> rejectClient.LoadCalibration(tamperedPath)
            )
            Assert.Equal(CalibrationMismatchKind.ModelHash, mismatchEx.MismatchKind)
        } finally {
            try {
                if Directory.Exists(scratchDir) {
                    Directory.Delete(scratchDir, true)
                }
            } catch (Exception) { }
        }
    }
}
