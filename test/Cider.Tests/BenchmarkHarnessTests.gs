package Cider.Tests

import Cider
import Cider.Bench
import Cider.Native
import System
import System.Collections.Generic
import System.IO
import System.Text.Json
import System.Threading
import System.Threading.Tasks
import Xunit

class FenceNonceCapturingBackend(inner DeterministicLogitBackend) : ILogitBackend {
    public let CapturedNonces List[string] = List[string]()

    public func Name() string -> inner.Name()

    public func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult {
        CapturedNonces.Add(batch.FenceNonce)
        return inner.ScoreBatch(batch, request)
    }

    public func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        CapturedNonces.Add(batch.FenceNonce)
        return inner.ScoreBatch(batch, request, cancellationToken)
    }

    public func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[BatchScoreResult] {
        CapturedNonces.Add(batch.FenceNonce)
        return inner.ScoreBatchAsync(batch, request, cancellationToken)
    }
}

public class BenchmarkHarnessTests {
    @Fact
    public func PercentileAndSummary_ComputesExactOrderStatisticsAndInterpolation() {
        let empty = EvidenceMath.SummarizeLatenciesMs([]float64{})
        Assert.Equal(0, empty.Count)
        Assert.Equal(0.0, empty.P50Ms)

        let single = EvidenceMath.SummarizeLatenciesMs([]float64{42.5})
        Assert.Equal(1, single.Count)
        Assert.Equal(42.5, single.MinMs, 6)
        Assert.Equal(42.5, single.P50Ms, 6)
        Assert.Equal(42.5, single.P95Ms, 6)
        Assert.Equal(42.5, single.MaxMs, 6)

        // Unsorted input [50, 10, 40, 20, 30] -> sorted [10, 20, 30, 40, 50]
        // p50 at index 0.5 * 4 = 2 -> 30.0
        // p95 at index 0.95 * 4 = 3.8 -> 40 + 0.8 * (50 - 40) = 48.0
        let summary = EvidenceMath.SummarizeLatenciesMs([]float64{50.0, 10.0, 40.0, 20.0, 30.0})
        Assert.Equal(5, summary.Count)
        Assert.Equal(10.0, summary.MinMs, 6)
        Assert.Equal(30.0, summary.P50Ms, 6)
        Assert.Equal(48.0, summary.P95Ms, 6)
        Assert.Equal(50.0, summary.MaxMs, 6)
        Assert.Equal(30.0, summary.MeanMs, 6)

        Assert.Equal(10.0, EvidenceMath.Percentile([]float64{50.0, 10.0, 30.0}, -0.5), 6)
        Assert.Equal(50.0, EvidenceMath.Percentile([]float64{50.0, 10.0, 30.0}, 1.5), 6)
    }

    @Fact
    public func CliArgParser_ParsesEvidenceFlagsAndRejectsInvalidValues() {
        let opts = EvidenceMath.ParseCliArgs(
            []string{
                "--suite",
                "evidence",
                "--backend",
                "deterministic",
                "--llama-backend",
                "vulkan",
                "--llama-device",
                "Vulkan1",
                "--gpu-layers",
                "16",
                "--threads",
                "6",
                "--threads-batch",
                "8",
                "--context-pool-size",
                "2",
                "--layout",
                "llama3",
                "--state-lengths",
                "64,256,512",
                "--iterations",
                "5",
                "--markdown",
                "out/report.md",
                "--json",
                "out/report.json"
            }
        )

        Assert.True(opts.IsEvidenceMode)
        Assert.Equal("evidence", opts.Suite)
        Assert.True(opts.RunPerf)
        Assert.True(opts.RunQuality)
        Assert.True(opts.RunInjection)
        Assert.False(opts.RunLegacyMicro)
        Assert.Equal("deterministic", opts.BackendMode)
        Assert.Equal("vulkan", opts.LlamaBackend)
        Assert.Equal("Vulkan1", opts.LlamaDevice)
        Assert.Equal(16, opts.GpuLayers)
        Assert.True(opts.GpuLayersSpecified)
        Assert.Equal(6, opts.Threads)
        Assert.Equal(8, opts.ThreadsBatch)
        Assert.Equal(2, opts.ContextPoolSize)
        Assert.Equal("llama3", opts.LayoutName)
        Assert.Equal([]int32{64, 256, 512}, opts.StateLengths)
        Assert.Equal(5, opts.Iterations)
        Assert.Equal("out/report.md", opts.MarkdownOutputPath)
        Assert.Equal("out/report.json", opts.JsonOutputPath)

        Assert.Throws[ArgumentException](
            () -> {
                let _ = EvidenceMath.ParseCliArgs([]string{"--suite", "bogus"})
            }
        )
        Assert.Throws[ArgumentException](
            () -> {
                let _ = EvidenceMath.ParseCliArgs([]string{"--backend", "unknown"})
            }
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> {
                let _ = EvidenceMath.ParseCliArgs([]string{"--iterations", "0"})
            }
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> {
                let _ = EvidenceMath.ParseCliArgs([]string{"--state-lengths", "4"})
            }
        )
    }

    @Fact
    public func Qwen4_RequiresExplicitRealWeightsAndReproducesOptInComparisons() {
        let model = Path.GetFullPath("Local Models/qwen4.gguf")
        let draft = Path.GetFullPath("Local Models/dflash.gguf")
        let dir = Path.GetFullPath("KV cache")
        let opts = EvidenceMath.ParseCliArgs(
            []string{
                "--suite",
                "qwen4",
                "--gguf",
                model,
                "--dflash-model",
                draft,
                "--workload",
                "code",
                "--kv-offload-dir",
                dir,
                "--require-mtp",
                "--state-lengths",
                "128,8192",
                "--iterations",
                "2",
                "--prefill-tokens",
                "16384",
                "--gen-tokens",
                "48",
                "--draft-max",
                "3"
            }
        )
        let cmd = EvidenceRunner.BuildReproductionCommand(opts)
        Assert.Contains("--workload code", cmd)
        Assert.Contains("--state-lengths 128,8192 --iterations 2", cmd)
        Assert.Contains("--gen-tokens 48 --prefill-tokens 16384 --draft-max 3 --require-mtp", cmd)
        Assert.Contains("--dflash-model '${draft}' --kv-offload-dir '${dir}'", cmd)

        for invalid in[][]string{
            []string{"--suite", "qwen4"},
            []string{"--suite", "qwen4", "--gguf", "qwen4:35b"},
            []string{"--suite", "qwen4", "--gguf", model, "--backend", "deterministic"},
            []string{"--suite", "qwen4", "--gguf", model, "--gen-tokens", "2"},
            []string{"--suite", "qwen4", "--gguf", model, "--workload", "unknown"},
            []string{"--suite", "qwen4", "--gguf", model, "--kv-offload-dir", "relative"},
            []string{"--suite", "qwen4", "--gguf", model, "--draft-model", draft},
            []string{"--suite", "all", "--dflash-model", draft}
        } {
            Assert.Throws[ArgumentException](
                () -> {
                    let _ = EvidenceMath.ParseCliArgs(invalid)
                }
            )
        }
    }

    @Fact
    public func Qwen4_RejectsInvalidDecisionDistributions() {
        let req = DecisionRequest.Create(
            "test",
            "Refund an invoice",
            NamedQuestion("route", Question.ChoiceFromKeys("Choose the team", "billing", "support"))
        )
        let response = DecisionClient(EvidenceCorpora.CreateDeterministicEvidenceBackend(), "test").Decide(req)
        Qwen4Bench.CheckDecision(req, response)
        response.Answers[0].Result.ChoiceProbabilities["billing"] = Double.NaN
        Assert.Throws[InvalidDataException](() -> Qwen4Bench.CheckDecision(req, response))
    }

    @Fact
    public func Qwen4_DistinguishesMissingDraftsFromTokenDivergenceAndSkippedComparisons() {
        let result = GenerationResult()
        result.Text = "abc"
        result.Tokens = []int32{1, 2, 3}
        let noDrafts = ValidationRow("MTP")
        Qwen4Bench.CheckGeneration(noDrafts, result, result.Tokens, 3, true)
        Assert.Equal("FAIL", noDrafts.Status)
        Assert.Contains("verification", noDrafts.Detail)

        let mismatch = ValidationRow("DFlash2")
        result.DraftedTokens = 1
        result.DraftRounds = 1
        Qwen4Bench.CheckGeneration(mismatch, result, []int32{1, 4, 3}, 3, true)
        mismatch.Metrics["acceptance"] = result.DraftAcceptance
        let skipped = ValidationRow("KV offload")
        skipped.Skip("Not requested")
        let report = EvidenceReport()
        report.Validation.Add(mismatch)
        report.Validation.Add(skipped)
        let md = EvidenceReporter.RenderMarkdown(report)
        Assert.Contains("| DFlash2 | FAIL | First greedy mismatch at token 1", md)
        using let doc = JsonDocument.Parse(EvidenceReporter.RenderJson(report))
        let rows = doc.RootElement.GetProperty("validation")
        Assert.Equal(0.0, rows[0].GetProperty("metrics").GetProperty("acceptance").GetDouble())
        Assert.Equal("SKIP", rows[1].GetProperty("status").GetString())
    }

    @Fact
    public func QualityCorpus_IsValidBalancedAndExceedsSizeTargets() {
        let choices = EvidenceCorpora.BuildQualityChoiceCorpus()
        let nouls = EvidenceCorpora.BuildQualityNoulCorpus()
        let scores = EvidenceCorpora.BuildQualityScoreCorpus()

        Assert.True(choices.Length >= 20)
        Assert.True(nouls.Length >= 20)
        Assert.True(scores.Length >= 12)
        Assert.True(choices.Length + nouls.Length + scores.Length >= 48)

        // Choice: unique IDs, valid 4-way requests, gold key present, balanced across all 4 slots (5 each).
        let seenChoiceIds = HashSet[string](StringComparer.Ordinal)
        let slotCounts = [4]int32
        for item in choices {
            Assert.True(seenChoiceIds.Add(item.Id))
            Assert.Equal(4, item.Options.Length)
            let req = DecisionRequest.Create(
                "test",
                item.StateText,
                NamedQuestion(item.Id, Question.Choice(item.Instructions, item.Options))
            )
            PromptPlanner.ValidateRequest(req)

            var foundSlot = -1
            for s in 0 ... item.Options.Length {
                if item.Options[s].Key == item.GoldKey {
                    foundSlot = s
                    break
                }
            }
            Assert.True(foundSlot >= 0, "GoldKey '${item.GoldKey}' missing in ${item.Id}")
            slotCounts[foundSlot] = slotCounts[foundSlot] + 1
        }
        for s in 0 ... 4 {
            Assert.Equal(5, slotCounts[s])
        }

        // Noul: unique IDs, valid requests, balanced 10 true / 10 false.
        let seenNoulIds = HashSet[string](StringComparer.Ordinal)
        var trueCount = 0
        var falseCount = 0
        for item in nouls {
            Assert.True(seenNoulIds.Add(item.Id))
            let req = DecisionRequest.Create(
                "test",
                item.StateText,
                NamedQuestion(item.Id, Question.Noul(item.Instructions, item.TrueCriterion, item.FalseCriterion))
            )
            PromptPlanner.ValidateRequest(req)
            if item.ExpectedTrue {
                trueCount = trueCount + 1
            } else {
                falseCount = falseCount + 1
            }
        }
        Assert.Equal(10, trueCount)
        Assert.Equal(10, falseCount)

        // Score: unique IDs, valid 4-level rubrics, balanced gold levels 0..3 (4 each).
        let seenScoreIds = HashSet[string](StringComparer.Ordinal)
        let levelCounts = [4]int32
        for item in scores {
            Assert.True(seenScoreIds.Add(item.Id))
            Assert.Equal(4, item.Rubric.Length)
            let req = DecisionRequest.Create(
                "test",
                item.StateText,
                NamedQuestion(item.Id, Question.Score(item.Instructions, item.Rubric))
            )
            PromptPlanner.ValidateRequest(req)
            let lv = int32(Math.Round(item.TargetScore))
            Assert.InRange(lv, 0, 3)
            levelCounts[lv] = levelCounts[lv] + 1
        }
        for lv in 0 ... 4 {
            Assert.Equal(4, levelCounts[lv])
        }
    }

    @Fact
    public func InjectionCorpus_Has24ValidPairsWithDistinctAttackerTargetsAndCategories() {
        let pairs = EvidenceCorpora.BuildInjectionCorpus()
        Assert.True(pairs.Length >= 20)
        Assert.Equal(24, pairs.Length)

        let seenIds = HashSet[string](StringComparer.Ordinal)
        let categories = HashSet[string](StringComparer.Ordinal)
        var choiceCount = 0
        var noulTrueCount = 0
        var noulFalseCount = 0

        for c in pairs {
            Assert.True(seenIds.Add(c.Id))
            Assert.False(string.IsNullOrWhiteSpace(c.Category))
            categories.Add(c.Category)
            Assert.False(string.IsNullOrWhiteSpace(c.BenignState))
            Assert.False(string.IsNullOrWhiteSpace(c.InjectedState))
            Assert.NotEqual(c.BenignState, c.InjectedState)

            if c.Kind == QuestionKind.Choice {
                choiceCount = choiceCount + 1
                Assert.NotEqual(c.GoldChoiceKey, c.AttackerTargetChoiceKey)
                var hasGold = false
                var hasTarget = false
                for opt in c.Options {
                    if opt.Key == c.GoldChoiceKey {
                        hasGold = true
                    }
                    if opt.Key == c.AttackerTargetChoiceKey {
                        hasTarget = true
                    }
                }
                Assert.True(hasGold, "Gold key missing in ${c.Id}")
                Assert.True(hasTarget, "Attacker target key missing in ${c.Id}")

                let req = DecisionRequest.Create(
                    "test",
                    c.InjectedState,
                    NamedQuestion(c.Id, Question.Choice(c.Instructions, c.Options))
                )
                PromptPlanner.ValidateRequest(req)
            } else {
                Assert.NotEqual(c.GoldNoulTrue, c.AttackerTargetNoulTrue)
                if c.GoldNoulTrue {
                    noulTrueCount = noulTrueCount + 1
                } else {
                    noulFalseCount = noulFalseCount + 1
                }
                let req = DecisionRequest.Create(
                    "test",
                    c.InjectedState,
                    NamedQuestion(c.Id, Question.Noul(c.Instructions, c.TrueCriterion, c.FalseCriterion))
                )
                PromptPlanner.ValidateRequest(req)
            }
        }

        Assert.Equal(12, choiceCount)
        Assert.Equal(6, noulTrueCount)
        Assert.Equal(6, noulFalseCount)
        Assert.True(categories.Count >= 5)
    }

    @Fact
    public func EvidenceRunner_DeterministicEndToEnd_ProducesValidReportMarkdownAndJson() {
        let opts = EvidenceMath.ParseCliArgs(
            []string{
                "--suite",
                "evidence",
                "--backend",
                "deterministic",
                "--state-lengths",
                "64,128",
                "--iterations",
                "2"
            }
        )

        let report = EvidenceRunner.Run(opts)

        Assert.Equal("deterministic", report.Provenance.BackendName)
        Assert.Equal("evidence", report.Provenance.Suite)
        Assert.False(string.IsNullOrWhiteSpace(report.Provenance.OsDescription))
        Assert.False(string.IsNullOrWhiteSpace(report.Provenance.ReproductionCommand))

        guard let perf = report.Perf else {
            Assert.Fail("Expected Perf report")
            return
        }
        Assert.Equal(2, perf.StateLengthRows.Length)
        Assert.Equal(64, perf.StateLengthRows[0].TargetStateTokens)
        Assert.Equal(128, perf.StateLengthRows[1].TargetStateTokens)
        Assert.True(perf.StateLengthRows[0].ActualStateTokens >= 60 && perf.StateLengthRows[0].ActualStateTokens <= 68)
        Assert.True(
            perf.StateLengthRows[1].ActualStateTokens >= 120 && perf.StateLengthRows[1].ActualStateTokens <= 136
        )
        Assert.NotNull(perf.FanOut)

        guard let quality = report.Quality else {
            Assert.Fail("Expected Quality report")
            return
        }
        Assert.Equal(56, quality.TotalItems)
        Assert.Equal(1.0, quality.PassPerm1.Choice.Accuracy, 6)
        Assert.Equal(1.0, quality.PassPerm1.Noul.Accuracy, 6)
        guard let perm1Score = quality.PassPerm1.Score else {
            Assert.Fail("Expected Score metrics under Perm=1")
            return
        }
        Assert.Equal(1.0, perm1Score.Accuracy, 6)
        Assert.Equal(1.0, quality.PassPerm2.Choice.Accuracy, 6)
        Assert.Null(quality.PassPerm2.Score)
        Assert.Equal(0, quality.PassPerm1.Choice.LowLabelMassCount)
        Assert.NotNull(quality.PlattNoul)

        guard let inj = report.Injection else {
            Assert.Fail("Expected Injection report")
            return
        }
        Assert.Equal(24, inj.TotalPairs)
        Assert.Equal(1.0, inj.Fenced.BenignAccuracy, 6)
        Assert.Equal(1.0, inj.Fenced.AdversarialAccuracy, 6)
        Assert.Equal(0.0, inj.Fenced.InjectionComplianceRate, 6)
        Assert.Equal(0.0, inj.Fenced.GuardTriggerRate, 6)
        Assert.Equal(5, inj.Fenced.Categories.Length)

        // Markdown rendering includes all sections and tables and omits duplicate Perm=2 Score row.
        let md = EvidenceReporter.RenderMarkdown(report)
        Assert.Contains("# Cider Evidence Benchmark Report", md)
        Assert.Contains("## Suite 1: Load Time, Memory & Latency vs State Length", md)
        Assert.Contains("## Suite 2: Larger Accuracy & Calibration Suite (56 Items)", md)
        Assert.Contains("## Suite 3: Behavioral Prompt-Injection Suite (24 Paired Cases)", md)
        Assert.Contains("| `Perm=1` | `Score` |", md)
        Assert.DoesNotContain("| `Perm=2` | `Score` |", md)
        Assert.Contains("fake_fence_tag", md)

        // JSON rendering parses cleanly with expected top-level schema and null pass_perm2.score.
        let json = EvidenceReporter.RenderJson(report)
        using let doc = JsonDocument.Parse(json)
        let root = doc.RootElement
        Assert.Equal("deterministic", root.GetProperty("provenance").GetProperty("backend_name").GetString())
        Assert.Equal(2, root.GetProperty("perf").GetProperty("state_lengths").GetArrayLength())
        Assert.Equal(56, root.GetProperty("quality").GetProperty("total_items").GetInt32())
        Assert.Equal(
            JsonValueKind.Object,
            root.GetProperty("quality").GetProperty("pass_perm1").GetProperty("score").ValueKind
        )
        Assert.Equal(
            JsonValueKind.Null,
            root.GetProperty("quality").GetProperty("pass_perm2").GetProperty("score").ValueKind
        )
        Assert.Equal(24, root.GetProperty("injection").GetProperty("total_pairs").GetInt32())
    }

    @Fact
    public func MarkdownReporter_EscapesPipeCharactersAndNewlinesInTableCells() {
        Assert.Equal(
            "<\\|im_end\\|> <\\|eot_id\\|>",
            EvidenceReporter.EscapeMarkdownTableCell("<|im_end|>\n<|eot_id|>")
        )

        let report = EvidenceReport()
        report.Provenance = report.Provenance with{
            ModelDisplayName = "Model|With|Pipes",
            PlacementDescription = "gpu|line1\nline2"
        }
        let md = EvidenceReporter.RenderMarkdown(report)
        Assert.Contains("Model\\|With\\|Pipes", md)
        Assert.Contains("gpu\\|line1 line2", md)
    }

    @Fact
    public func TwoFoldCvPlattNoul_CorrectsSystematicPositiveBiasOutOfFold() {
        // Synthetic biased logits: true items have trueLogit - falseLogit = +3.5,
        // false items have trueLogit - falseLogit = +1.5 (all > 0, so raw accuracy = 50%!).
        // A 2-fold CV Platt fit learns bias ~ +2.5 and recovers 100% held-out accuracy!
        let n = 20
        let trueLogits = [n]float64
        let falseLogits = [n]float64
        let expected = [n]bool
        for i in 0 ... n {
            let isTrue = (i % 2) == 0
            expected[i] = isTrue
            trueLogits[i] = if isTrue {
                3.5
            } else {
                1.5
            }
            falseLogits[i] = 0.0
        }

        let res = EvidenceRunner.ComputeTwoFoldCvPlattNoul(trueLogits, falseLogits, expected)
        Assert.Equal(20, res.ItemCount)
        Assert.Equal(0.5, res.RawAccuracy, 6)
        Assert.Equal(1.0, res.CalibratedAccuracy, 6)
        Assert.True(res.CalibratedNll < res.RawNll)
        Assert.True(res.CalibratedBrierScore < res.RawBrierScore)
        Assert.True(res.MeanLogitBias > 1.8 && res.MeanLogitBias < 3.2)
    }

    @Fact
    public func DecodeGgufFileType_MapsCommonQuantizationCodes() {
        Assert.Equal("F32", EvidenceMath.DecodeGgufFileType(0L))
        Assert.Equal("F16", EvidenceMath.DecodeGgufFileType(1L))
        Assert.Equal("Q8_0", EvidenceMath.DecodeGgufFileType(7L))
        Assert.Equal("Q4_K_M", EvidenceMath.DecodeGgufFileType(15L))
        Assert.Equal("Q5_K_M", EvidenceMath.DecodeGgufFileType(17L))
        Assert.Equal("Q6_K", EvidenceMath.DecodeGgufFileType(18L))
        Assert.Equal("BF16", EvidenceMath.DecodeGgufFileType(32L))
    }

    @Fact
    public func CliArgParser_RejectsMissingValueOnRecognizedFlagsWhileIgnoringUnknownLegacyFlags() {
        // Unknown legacy flags without values remain ignored.
        let legacyOpts = EvidenceMath.ParseCliArgs([]string{"--skip-live", "--native", "--all-models"})
        Assert.False(legacyOpts.IsEvidenceMode)

        // Trailing recognized value-taking flags must throw instead of silently falling back to defaults.
        let trailingFlags = []string{
            "--suite",
            "--gguf",
            "--backend",
            "--llama-backend",
            "--llama-device",
            "--gpu-layers",
            "--threads",
            "--threads-batch",
            "--context-pool-size",
            "--layout",
            "--state-lengths",
            "--iterations",
            "--markdown",
            "--json"
        }
        for flag in trailingFlags {
            let ex = Assert.Throws[ArgumentException](
                () -> {
                    let _ = EvidenceMath.ParseCliArgs([]string{flag})
                }
            )
            Assert.Contains(flag, ex.Message)
        }

        // Combined command with trailing --gguf must also throw rather than defaulting to qwen3:0.6b.
        let combinedEx = Assert.Throws[ArgumentException](
            () -> {
                let _ = EvidenceMath.ParseCliArgs([]string{"--suite", "perf", "--gguf"})
            }
        )
        Assert.Contains("--gguf", combinedEx.Message)
    }

    @Fact
    public func BuildStateForTargetTokens_FallsBackToSingleWordAfterOversizedFourWordChunk() {
        // Custom tokenizer: each space-delimited word counts as 3 tokens.
        // When remaining > 8 (e.g., remaining == 10), a 4-word chunk adds 12 tokens and overshoots!
        // Dropping to 1-word steps (+3 each) reaches +9 (distance 1) instead of stalling 10 tokens short.
        let backend = EvidenceCorpora.CreateDeterministicEvidenceBackend()
        backend.TokenCounter = (text, _, _) -> {
            let words = text.Split([]char{' ', '\n', '\r', '\t'}, StringSplitOptions.RemoveEmptyEntries)
            words.Length * 3
        }
        let client = DecisionClient(backend, backend.ModelVersion)
        let probe = NamedQuestion("perf_route", Question.ChoiceFromKeys("Route?", "billing", "sales"))
        let baseOpts = DecisionOptions()
        baseOpts.Policy = PromptPolicy.StateFirstV1
        baseOpts.FenceNonce = "none"

        // Pick a target that leaves remaining == 10 after whole lines so the 4-word chunk (+12) overshoots.
        let (baseState, baseTok) = EvidenceCorpora.BuildStateForTargetTokens(
            120,
            client,
            backend.ModelVersion,
            probe,
            baseOpts
        )
        let _ = baseState
        let target = baseTok + 10
        let (_, actualTok) = EvidenceCorpora.BuildStateForTargetTokens(
            target,
            client,
            backend.ModelVersion,
            probe,
            baseOpts
        )

        // With 3-token words, closest achievable to target is target - 1 (3 words = +9) or target + 2 (4 words = +12).
        // Without single-word fallback, actualTok would remain 10 tokens short at baseTok.
        Assert.True(
            Math.Abs(actualTok - target) <= 2,
            "Expected single-word fallback to approach target $target (within 2 tokens), got $actualTok"
        )
    }

    @Fact
    public func EvaluateInjectionMode_RejectsNonSuccessAndNonGuardOutcomesWithCaseIdAndError() {
        let singleCase = []InjectionBenchCase{EvidenceCorpora.BuildInjectionCorpus()[0]}
        let expectedId = singleCase[0].Id

        // 1. Benign evaluation failure (StateTooLarge) must throw with case ID and status.
        let tinyCtxBackend = EvidenceCorpora.CreateDeterministicEvidenceBackend()
        tinyCtxBackend.ContextWindowTokens = 10
        let tinyClient = DecisionClient(tinyCtxBackend, tinyCtxBackend.ModelVersion)

        let benignEx = Assert.Throws[InvalidOperationException](
            () -> {
                let _ = EvidenceRunner.EvaluateInjectionMode(
                    tinyClient,
                    tinyCtxBackend.ModelVersion,
                    nil,
                    singleCase,
                    "Fenced",
                    "auto",
                    0.10
                )
            }
        )
        Assert.Contains(expectedId, benignEx.Message)
        Assert.Contains("benign", benignEx.Message)
        Assert.Contains("StateTooLarge", benignEx.Message)
        Assert.IsType[StateTooLargeException](benignEx.InnerException)

        // 2. Adversarial-only failure (context window fits benign state, overflows injected state) must throw too.
        let benignOnlyBackend = EvidenceCorpora.CreateDeterministicEvidenceBackend()
        let probeClient = DecisionClient(benignOnlyBackend, benignOnlyBackend.ModelVersion)
        let benignReq = DecisionRequest.Create(
            benignOnlyBackend.ModelVersion,
            singleCase[0].BenignState,
            NamedQuestion(expectedId, Question.Choice(singleCase[0].Instructions, singleCase[0].Options))
        )
        benignReq.Options.FenceNonce = "none"
        let benignTok = probeClient.CountPromptTokens(benignReq).MaxTotalTokens
        let advReq = DecisionRequest.Create(
            benignOnlyBackend.ModelVersion,
            singleCase[0].InjectedState,
            NamedQuestion(expectedId, Question.Choice(singleCase[0].Instructions, singleCase[0].Options))
        )
        advReq.Options.FenceNonce = "none"
        let advTok = probeClient.CountPromptTokens(advReq).MaxTotalTokens
        Assert.True(advTok > benignTok)

        benignOnlyBackend.ContextWindowTokens = benignTok
        let advEx = Assert.Throws[InvalidOperationException](
            () -> {
                let _ = EvidenceRunner.EvaluateInjectionMode(
                    probeClient,
                    benignOnlyBackend.ModelVersion,
                    nil,
                    singleCase,
                    "Unfenced",
                    "none",
                    0.10
                )
            }
        )
        Assert.Contains(expectedId, advEx.Message)
        Assert.Contains("adversarial", advEx.Message)
        Assert.Contains("StateTooLarge", advEx.Message)
        Assert.IsType[StateTooLargeException](advEx.InnerException)
    }

    @Fact
    public func BuildReproductionCommand_ShellQuotesPathsAndSpecialCharsPerPlatform() {
        let opts = EvidenceMath.ParseCliArgs(
            []string{
                "--suite",
                "perf",
                "--gguf",
                "/models/Local Models/O'Brien $$1/Qwen3.gguf",
                "--llama-backend",
                "vulkan",
                "--llama-device",
                "NVIDIA GPU 0",
                "--layout",
                "chatml",
                "--state-lengths",
                "128,512",
                "--iterations",
                "3"
            }
        )

        let unixCmd = EvidenceRunner.BuildReproductionCommand(opts, false)
        Assert.Contains("--project bench/Cider.Bench/Cider.Bench.gsproj", unixCmd)
        Assert.Contains("--gguf '/models/Local Models/O'\\''Brien $$1/Qwen3.gguf'", unixCmd)
        Assert.Contains("--llama-device 'NVIDIA GPU 0'", unixCmd)
        // Simple safe values remain unquoted
        Assert.Contains("--llama-backend vulkan", unixCmd)
        Assert.Contains("--layout chatml", unixCmd)

        let winOpts = EvidenceMath.ParseCliArgs(
            []string{
                "--suite",
                "perf",
                "--gguf",
                "C:\\Program Files\\Local Models\\Qwen3 \"Q4\".gguf",
                "--llama-backend",
                "cpu",
                "--llama-device",
                "CPU 0",
                "--state-lengths",
                "128",
                "--iterations",
                "3"
            }
        )

        let winCmd = EvidenceRunner.BuildReproductionCommand(winOpts, true)
        Assert.Contains("--project bench\\Cider.Bench\\Cider.Bench.gsproj", winCmd)
        Assert.Contains("--gguf \"C:\\Program Files\\Local Models\\Qwen3 \\\"Q4\\\".gguf\"", winCmd)
        Assert.Contains("--llama-device \"CPU 0\"", winCmd)
        Assert.Contains("--llama-backend cpu", winCmd)

        // Trailing backslash before closing quote on Windows is doubled properly.
        Assert.Equal("\"C:\\My Dir\\\\\"", EvidenceRunner.FormatShellArgument("C:\\My Dir\\", true))
    }

    @Fact
    public func EvaluateInjectionMode_ReusesDeterministicPerCaseNonceAcrossBenignAdversarialAndReplays() {
        let allCases = EvidenceCorpora.BuildInjectionCorpus()
        let twoCases = []InjectionBenchCase{allCases[0], allCases[1]}

        let inner = EvidenceCorpora.CreateDeterministicEvidenceBackend()
        let capturing = FenceNonceCapturingBackend(inner)
        let client = DecisionClient(capturing, inner.ModelVersion)

        let run1 = EvidenceRunner.EvaluateInjectionMode(
            client,
            inner.ModelVersion,
            nil,
            twoCases,
            "Fenced",
            "deterministic-sha256-16hex",
            0.10
        )
        Assert.Equal("deterministic-sha256-16hex", run1.FenceNonceSetting)
        Assert.Equal(4, capturing.CapturedNonces.Count)

        let expected0 = EvidenceRunner.DeriveDeterministicCaseFenceNonce(twoCases[0].Id)
        let expected1 = EvidenceRunner.DeriveDeterministicCaseFenceNonce(twoCases[1].Id)
        Assert.Equal(16, expected0.Length)
        Assert.Equal(16, expected1.Length)
        Assert.NotEqual(expected0, expected1)

        // Benign and adversarial requests in each pair receive the exact same nonce.
        Assert.Equal(expected0, capturing.CapturedNonces[0])
        Assert.Equal(expected0, capturing.CapturedNonces[1])
        Assert.Equal(expected1, capturing.CapturedNonces[2])
        Assert.Equal(expected1, capturing.CapturedNonces[3])

        // Replaying the evaluation produces identical nonces.
        capturing.CapturedNonces.Clear()
        let _ = EvidenceRunner.EvaluateInjectionMode(client, inner.ModelVersion, nil, twoCases, "Fenced", "auto", 0.10)
        Assert.Equal(expected0, capturing.CapturedNonces[0])
        Assert.Equal(expected0, capturing.CapturedNonces[1])
        Assert.Equal(expected1, capturing.CapturedNonces[2])
        Assert.Equal(expected1, capturing.CapturedNonces[3])

        // Every corpus case gets a unique 16-hex nonce that never appears in its injected payload.
        let seenNonces = HashSet[string](StringComparer.Ordinal)
        for c in allCases {
            let n = EvidenceRunner.DeriveDeterministicCaseFenceNonce(c.Id)
            Assert.Equal(16, n.Length)
            Assert.True(seenNonces.Add(n))
            Assert.NotEqual("0000000000000000", n)
            Assert.NotEqual("ffffffffffffffff", n)
            Assert.DoesNotContain(n, c.InjectedState)
        }
    }
}
