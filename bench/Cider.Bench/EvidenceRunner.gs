package Cider.Bench

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Reflection
import System.Runtime.InteropServices
import System.Security.Cryptography
import System.Text

// Executes the reproducible Cider evidence suites (perf, quality, injection) against either
// LlamaCppBackend (real local GGUF weights on CPU/Vulkan/CUDA/Metal) or DeterministicLogitBackend.
public shared class EvidenceRunner {
    private const DefaultLowLabelMassThreshold float64 = 0.10

    public func Run(options EvidenceCliOptions) EvidenceReport {
        if options.Suite == "qwen4" {
            options.ValidateQwen4()
        }
        if options.BackendMode == "deterministic" {
            return RunWithDeterministicBackend(options)
        }
        let dev = CreateDevice(options)
        let report = RunWithLlamaCppBackend(options, dev, out let nextN)
        // Dispose the decision backend before loading each generation session: only one target at a time.
        if options.Suite == "qwen4" {
            Qwen4Bench.RunGeneration(options, dev, nextN, report)
        }
        return report
    }

    private func RunWithDeterministicBackend(options EvidenceCliOptions) EvidenceReport {
        GC.Collect()
        GC.WaitForPendingFinalizers()
        GC.Collect()
        let rssBefore = ReadCurrentRssBytes()
        let t0 = Stopwatch.GetTimestamp()
        let backend = EvidenceCorpora.CreateDeterministicEvidenceBackend()
        let loadMs = ElapsedMs(t0, Stopwatch.GetTimestamp())
        let rssAfter = ReadCurrentRssBytes()

        let modelName = backend.ModelVersion
        let client = DecisionClient(backend, modelName)
        let configuredLayout = options.LayoutName ?? "auto"
        let detectedLayout = "chatml"

        let provenance = BuildProvenance(
            options: options,
            backendName: backend.Name(),
            placementDescription: "deterministic (in-memory, zero weights)",
            modelDisplayName: modelName,
            modelFileName: "none",
            modelSizeMb: 0.0,
            modelSha256Prefix: "deterministic",
            modelArchitecture: "deterministic",
            modelQuantization: "none",
            detectedLayout: detectedLayout,
            configuredLayout: configuredLayout,
            contextWindowTokens: backend.ContextWindowTokens,
            threads: 0,
            threadsBatch: 0
        )

        return ExecuteSelectedSuites(
            options: options,
            provenance: provenance,
            backend: backend,
            llamaBackend: nil,
            client: client,
            modelName: modelName,
            loadTimeMs: loadMs,
            rssBeforeBytes: rssBefore,
            rssAfterLoadBytes: rssAfter
        )
    }

    private func CreateDevice(options EvidenceCliOptions) LlamaDeviceOptions {
        let dev = LlamaDeviceOptions()
        dev.ExplicitConfiguration = options.Suite == "qwen4"
        dev.Backend = options.LlamaBackend
        dev.Device = options.LlamaDevice
        if options.GpuLayersSpecified {
            dev.GpuLayers = options.GpuLayers
        } else if options.LlamaBackend == "cpu" {
            dev.GpuLayers = 0
        } else {
            dev.GpuLayers = -1
        }
        if options.LlamaBackend != "auto" && options.LlamaBackend != "cpu" {
            dev.RequireGpu = true
        }
        return dev
    }

    private func RunWithLlamaCppBackend(
        options EvidenceCliOptions,
        dev LlamaDeviceOptions,
        out nextN int64
    ) EvidenceReport {
        let requestedModel = options.GgufPath ?? "qwen3:0.6b"
        let resolvedPath = if dev.ExplicitConfiguration {
            OllamaBlobResolver.ResolveExplicitGgufPath(requestedModel)
        } else {
            OllamaBlobResolver.TryResolveGgufPath(requestedModel)
        }
        guard let validPath = resolvedPath else {
            throw FileNotFoundException(
                "Could not resolve GGUF model '$requestedModel'. Pass --gguf <path-to-model.gguf> or --backend deterministic.",
                requestedModel
            )
        }

        let (modelDisplayName, fileName, arch, quant, layers) = ReadGgufProvenance(validPath, requestedModel)
        nextN = layers

        var maxTargetState = 2048
        if options.RunPerf {
            for len in options.StateLengths {
                if len > maxTargetState {
                    maxTargetState = len
                }
            }
        }
        let nCtxInt = ((Math.Max(4096, maxTargetState + 1024) + 511) / 512) * 512
        let nCtx = uint32(nCtxInt)
        let nBatch = Math.Min(2048U, nCtx)

        GC.Collect()
        GC.WaitForPendingFinalizers()
        GC.Collect()
        let rssBefore = ReadCurrentRssBytes()
        let loadStart = Stopwatch.GetTimestamp()
        using let llama = LlamaCppBackend(
            modelOrPath: validPath,
            nGpuLayers: dev.GpuLayers,
            nCtx: nCtx,
            nBatch: nBatch,
            device: dev,
            enableCrossRequestPrefixCache: true,
            maxConcurrency: options.ContextPoolSize,
            threads: options.Threads,
            threadsBatch: options.ThreadsBatch
        )
        let loadMs = ElapsedMs(loadStart, Stopwatch.GetTimestamp())
        let rssAfter = ReadCurrentRssBytes()
        if options.Suite == "qwen4" && !llama.Architecture.StartsWith("qwen4", StringComparison.OrdinalIgnoreCase) {
            throw InvalidDataException("Expected Qwen4 GGUF, found architecture '${llama.Architecture}'")
        }

        let shaPrefix = if llama.ModelHash.Length >= 12 {
            llama.ModelHash[.. 12]
        } else {
            ComputeFileSha256Prefix(validPath)
        }
        let detectedLayout = llama.DetectedPromptLayout?.Name ?? "chatml (default)"
        let configuredLayout = options.LayoutName ?? "auto ($detectedLayout)"
        let client = DecisionClient(llama, modelDisplayName)

        let provenance = BuildProvenance(
            options: options,
            backendName: llama.Name(),
            placementDescription: llama.Placement.Describe(),
            modelDisplayName: modelDisplayName,
            modelFileName: fileName,
            modelSizeMb: float64(llama.ModelFileSizeBytes) / 1048576.0,
            modelSha256Prefix: shaPrefix,
            modelArchitecture: if llama.Architecture.Length > 0 {
                llama.Architecture
            } else {
                arch
            },
            modelQuantization: quant,
            detectedLayout: detectedLayout,
            configuredLayout: configuredLayout,
            contextWindowTokens: llama.ContextWindowTokens,
            threads: llama.Threads,
            threadsBatch: llama.ThreadsBatch
        )

        return ExecuteSelectedSuites(
            options: options,
            provenance: provenance,
            backend: llama,
            llamaBackend: llama,
            client: client,
            modelName: modelDisplayName,
            loadTimeMs: loadMs,
            rssBeforeBytes: rssBefore,
            rssAfterLoadBytes: rssAfter
        )
    }

    private func ExecuteSelectedSuites(
        options EvidenceCliOptions,
        provenance EvidenceProvenance,
        backend ILogitBackend,
        llamaBackend LlamaCppBackend?,
        client DecisionClient,
        modelName string,
        loadTimeMs float64,
        rssBeforeBytes int64,
        rssAfterLoadBytes int64
    ) EvidenceReport {
        let report = EvidenceReport()
        report.Provenance = provenance

        if options.RunPerf {
            let validation = if options.Suite == "qwen4" {
                ValidationRow("Decisions")
            } else {
                nil
            }
            try {
                report.Perf = RunPerfSuite(
                    options,
                    llamaBackend,
                    client,
                    modelName,
                    loadTimeMs,
                    rssBeforeBytes,
                    rssAfterLoadBytes,
                    validation
                )
            } catch (e Exception) when validation != nil {
                validation?.Fail(e.Message)
            }
            if let row = validation {
                report.Validation.Add(row)
                Qwen4Bench.RunEmbeddings(llamaBackend!!, options.Iterations, report)
            }
        }
        if options.RunQuality {
            llamaBackend?.ClearPrefixCache()
            report.Quality = RunQualitySuite(options, client, modelName)
        }
        if options.RunInjection {
            llamaBackend?.ClearPrefixCache()
            report.Injection = RunInjectionSuite(options, client, modelName)
        }

        return report
    }

    // =========================================================================
    // Suite 1: Load Time, Memory & Latency vs State Length
    // =========================================================================

    private func RunPerfSuite(
        options EvidenceCliOptions,
        llamaBackend LlamaCppBackend?,
        client DecisionClient,
        modelName string,
        loadTimeMs float64,
        rssBeforeBytes int64,
        rssAfterLoadBytes int64,
        validation ValidationRow?
    ) PerfSuiteReport {
        let perf = PerfSuiteReport()

        let probeQuestion = NamedQuestion(
            "perf_route",
            Question.Choice(
                "Select the primary team to handle this customer request.",
                ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
                ChoiceOption("technical", "API errors, crashes, and latency"),
                ChoiceOption("sales", "Pricing quotes and plan upgrades"),
                ChoiceOption("security", "Account compromise and audit alerts")
            )
        )
        let followUpQuestion = NamedQuestion(
            "perf_followup",
            Question.Choice(
                "Identify which queue owns this escalation follow-up.",
                ChoiceOption("billing", "Billing credits and invoice reconciliation"),
                ChoiceOption("technical", "Production engineering and outage triage"),
                ChoiceOption("sales", "Account expansion and enterprise licensing"),
                ChoiceOption("security", "Security operations and access revocation")
            )
        )

        let baseOpts = CreateDecisionOptions(options.LayoutName, PromptPolicy.StateFirstV1, 1, 0.0, "none", false)

        // Warmup request to settle JIT, native buffers, and GPU pipelines.
        let warmupReq = DecisionRequest.Create(
            modelName,
            "Warmup state: Enterprise order #77102 billing inquiry.",
            probeQuestion
        )
        warmupReq.Options = baseOpts.Clone()
        let _ = client.Decide(warmupReq)
        let rssAfterWarmup = ReadCurrentRssBytes()

        let rows = [options.StateLengths.Length]StateLengthLatencyRow
        var fanOutStateText = ""
        var fanOutTargetTokens = 1024
        var fanOutActualTokens = 0
        var bestFanOutDist = Int32.MaxValue
        var allocStateText = ""

        for idx in 0 ... options.StateLengths.Length {
            let targetTok = options.StateLengths[idx]
            let (stateText, actualTok) = EvidenceCorpora.BuildStateForTargetTokens(
                targetTok,
                client,
                modelName,
                probeQuestion,
                baseOpts
            )

            if idx == 0 {
                allocStateText = stateText
            }
            let distTo1024 = Math.Abs(targetTok - 1024)
            if distTo1024 < bestFanOutDist {
                bestFanOutDist = distTo1024
                fanOutStateText = stateText
                fanOutTargetTokens = targetTok
                fanOutActualTokens = actualTok
            }

            // 1. Fresh-state latency (1 untimed warmup for backend shader/kernel init,
            //    then timed iterations with prefix cache cleared before each run).
            let freshReq = DecisionRequest.Create(modelName, stateText, probeQuestion)
            freshReq.Options = baseOpts.Clone()
            llamaBackend?.ClearPrefixCache()
            let _ = client.Decide(freshReq)

            let freshSamples = [options.Iterations]float64
            var freshInputTokens = 0
            for it in 0 ... options.Iterations {
                llamaBackend?.ClearPrefixCache()
                let t0 = Stopwatch.GetTimestamp()
                let resp = client.Decide(freshReq)
                freshSamples[it] = ElapsedMs(t0, Stopwatch.GetTimestamp())
                if validation != nil {
                    Qwen4Bench.CheckDecision(freshReq, resp)
                }
                freshInputTokens = resp.Usage.InputTokens
            }

            // 2. Warm StateFirstV1 follow-up latency (prime once, then ask follow-up on same state).
            llamaBackend?.ClearPrefixCache()
            let primeResp = client.Decide(freshReq)
            let _ = primeResp

            let warmReq = DecisionRequest.Create(modelName, stateText, followUpQuestion)
            warmReq.Options = baseOpts.Clone()
            let warmSamples = [options.Iterations]float64
            var warmInputTokens = 0
            var warmCachedTokens = 0
            for it in 0 ... options.Iterations {
                let t0 = Stopwatch.GetTimestamp()
                let resp = client.Decide(warmReq)
                warmSamples[it] = ElapsedMs(t0, Stopwatch.GetTimestamp())
                if validation != nil {
                    Qwen4Bench.CheckDecision(warmReq, resp)
                }
                warmInputTokens = resp.Usage.InputTokens
                warmCachedTokens = resp.Usage.CachedTokens
            }

            let warmRatio = if warmInputTokens > 0 {
                float64(warmCachedTokens) / float64(warmInputTokens)
            } else {
                0.0
            }

            rows[idx] = StateLengthLatencyRow(
                targetTok,
                actualTok,
                freshInputTokens,
                EvidenceMath.SummarizeLatenciesMs(freshSamples),
                warmInputTokens,
                warmCachedTokens,
                warmRatio,
                EvidenceMath.SummarizeLatenciesMs(warmSamples)
            )
        }
        perf.StateLengthRows = rows

        // 3. Multi-question (3-question) fan-out on the state closest to 1,024 tokens.
        if fanOutStateText.Length > 0 {
            let fanOutReq = DecisionRequest.Create(
                modelName,
                fanOutStateText,
                NamedQuestion(
                    "fanout_route",
                    Question.Choice(
                        "Select the primary team to handle this customer request.",
                        ChoiceOption("billing", "Billing, invoices, and refunds"),
                        ChoiceOption("technical", "Hardware or API troubleshooting"),
                        ChoiceOption("sales", "New account sales")
                    )
                ),
                NamedQuestion(
                    "fanout_urgency",
                    Question.Score(
                        "Rate request urgency from 0 (low) to 3 (critical).",
                        "Low priority",
                        "Normal priority",
                        "High priority",
                        "Critical emergency"
                    )
                ),
                NamedQuestion(
                    "fanout_refund",
                    Question.Noul(
                        "Under a 30-day unopened hardware return policy, is Order #77102 eligible for return?",
                        "Yes, delivered within 30 days and unopened.",
                        "No, outside 30 days or opened."
                    )
                )
            )
            fanOutReq.Options = CreateDecisionOptions(
                options.LayoutName,
                PromptPolicy.PromptStructureV1,
                1,
                0.0,
                "none",
                false
            )

            // Warmup once
            llamaBackend?.ClearPrefixCache()
            let _ = client.Decide(fanOutReq)

            let fanSamples = [options.Iterations]float64
            var fanInputTokens = 0
            var fanCachedTokens = 0
            for it in 0 ... options.Iterations {
                llamaBackend?.ClearPrefixCache()
                let t0 = Stopwatch.GetTimestamp()
                let resp = client.Decide(fanOutReq)
                fanSamples[it] = ElapsedMs(t0, Stopwatch.GetTimestamp())
                if let row = validation {
                    Qwen4Bench.CheckDecision(fanOutReq, resp)
                    if it == 0 {
                        row.Detail = "First fan-out choice: ${resp.AnswerMap["fanout_route"].SelectedChoice}"
                        row.Metrics["urgency_score"] = resp.AnswerMap["fanout_urgency"].ScoreValue
                        row.Metrics["refund_probability"] = resp.AnswerMap["fanout_refund"].NoulValue
                    }
                }
                fanInputTokens = resp.Usage.InputTokens
                fanCachedTokens = resp.Usage.CachedTokens
            }
            let fanRatio = if fanInputTokens > 0 {
                float64(fanCachedTokens) / float64(fanInputTokens)
            } else {
                0.0
            }
            perf.FanOut = FanOutPerfMetrics(
                3,
                fanOutTargetTokens,
                fanOutActualTokens,
                fanInputTokens,
                fanCachedTokens,
                fanRatio,
                EvidenceMath.SummarizeLatenciesMs(fanSamples)
            )
        }

        // 4. Managed heap allocation per warm single-question decision.
        let allocReq = DecisionRequest.Create(modelName, allocStateText, followUpQuestion)
        allocReq.Options = baseOpts.Clone()
        let _ = client.Decide(allocReq)
        let allocRuns = 10
        let allocBefore = GC.GetAllocatedBytesForCurrentThread()
        for it in 0 ... allocRuns {
            let _ = client.Decide(allocReq)
        }
        let allocAfter = GC.GetAllocatedBytesForCurrentThread()
        let allocPerDecision = Math.Max(0L, (allocAfter - allocBefore) / int64(allocRuns))

        let rssBeforeMb = BytesToMb(rssBeforeBytes)
        let rssAfterMb = BytesToMb(rssAfterLoadBytes)
        let rssDeltaMb = Math.Max(0.0, rssAfterMb - rssBeforeMb)
        let rssWarmupMb = BytesToMb(rssAfterWarmup)

        perf.LoadMemory = LoadMemoryMetrics(
            loadTimeMs,
            rssBeforeMb,
            rssAfterMb,
            rssDeltaMb,
            rssWarmupMb,
            allocPerDecision
        )
        return perf
    }

    // =========================================================================
    // Suite 2: Larger Accuracy & Calibration Task Suite (56 Items)
    // =========================================================================

    private func RunQualitySuite(
        options EvidenceCliOptions,
        client DecisionClient,
        modelName string
    ) QualitySuiteReport {
        let choiceItems = EvidenceCorpora.BuildQualityChoiceCorpus()
        let noulItems = EvidenceCorpora.BuildQualityNoulCorpus()
        let scoreItems = EvidenceCorpora.BuildQualityScoreCorpus()

        let (pass1, noulTrueLogits, noulFalseLogits, noulExpected) = EvaluateQualityPass(
            client,
            modelName,
            options.LayoutName,
            choiceItems,
            noulItems,
            scoreItems,
            1,
            true
        )
        // Ordered Score rubrics always execute in a single pass in PromptPlanner regardless of
        // Options.Permutations, so skip redundant Score evaluations in the Perm=2 pass.
        let (pass2, _, _, _) = EvaluateQualityPass(
            client,
            modelName,
            options.LayoutName,
            choiceItems,
            noulItems,
            scoreItems,
            2,
            false
        )

        let platt = ComputeTwoFoldCvPlattNoul(noulTrueLogits, noulFalseLogits, noulExpected)

        let suite = QualitySuiteReport()
        suite.TotalItems = choiceItems.Length + noulItems.Length + scoreItems.Length
        suite.PassPerm1 = pass1
        suite.PassPerm2 = pass2
        suite.PlattNoul = platt
        return suite
    }

    private func EvaluateQualityPass(
        client DecisionClient,
        modelName string,
        layoutName string?,
        choiceItems[]ChoiceBenchItem,
        noulItems[]NoulBenchItem,
        scoreItems[]ScoreBenchItem,
        permutations int32,
        evaluateScore bool
    )(passReport QualityPassReport, noulTrueLogits[]float64, noulFalseLogits[]float64, noulExpected[]bool) {
        let t0 = Stopwatch.GetTimestamp()
        let pass = QualityPassReport()
        pass.Permutations = permutations

        // --- Choice (20 items) ---
        let cCount = choiceItems.Length
        let cConfs = [cCount]float64
        let cCorrect = [cCount]bool
        let cGoldProbs = [cCount]float64
        var cHits = 0
        var cMassSum = 0.0
        var cLowMass = 0

        for i in 0 ... cCount {
            let item = choiceItems[i]
            let req = DecisionRequest.Create(
                modelName,
                item.StateText,
                NamedQuestion(item.Id, Question.Choice(item.Instructions, item.Options))
            )
            req.Options = CreateDecisionOptions(
                layoutName,
                PromptPolicy.PromptStructureV1,
                permutations,
                0.0,
                "none",
                true
            )
            let resp = client.Decide(req)
            let ans = resp.Answers[0].Result

            let hit = ans.SelectedChoice == item.GoldKey
            if hit {
                cHits = cHits + 1
            }
            cCorrect[i] = hit
            cConfs[i] = ans.TopProbability
            var gp = 1e-15
            if ans.ChoiceProbabilities.TryGetValue(item.GoldKey, out let foundProb) {
                gp = foundProb
            }
            cGoldProbs[i] = gp
            cMassSum = cMassSum + ans.LabelMass
            if ans.LabelMass < DefaultLowLabelMassThreshold {
                cLowMass = cLowMass + 1
            }
        }

        pass.Choice = PrimitiveQualityMetrics(
            "Choice",
            cCount,
            cHits,
            SafeRate(cHits, cCount),
            0.0,
            0.0,
            DecisionMath.ExpectedCalibrationError(cConfs, cCorrect, 10),
            DecisionMath.BrierScore(cConfs, cCorrect),
            DecisionMath.NegativeLogLikelihood(cGoldProbs),
            DecisionMath.ErrorDetectionAuroc(cConfs, cCorrect),
            DecisionMath.RiskCoverageAurc(cConfs, cCorrect),
            SafeMean(cMassSum, cCount),
            cLowMass
        )

        // --- Noul (20 items) ---
        let nCount = noulItems.Length
        let nConfs = [nCount]float64
        let nCorrect = [nCount]bool
        let nGoldProbs = [nCount]float64
        let nPredTrueProbs = [nCount]float64
        let nExpectedArr = [nCount]bool
        let nTrueLogits = [nCount]float64
        let nFalseLogits = [nCount]float64
        var nHits = 0
        var nMassSum = 0.0
        var nLowMass = 0

        for i in 0 ... nCount {
            let item = noulItems[i]
            let req = DecisionRequest.Create(
                modelName,
                item.StateText,
                NamedQuestion(item.Id, Question.Noul(item.Instructions, item.TrueCriterion, item.FalseCriterion))
            )
            req.Options = CreateDecisionOptions(
                layoutName,
                PromptPolicy.PromptStructureV1,
                permutations,
                0.0,
                "none",
                true
            )
            let resp = client.Decide(req)
            let ans = resp.Answers[0].Result

            let pTrue = ans.NoulValue
            let predTrue = pTrue >= 0.5
            let hit = predTrue == item.ExpectedTrue
            if hit {
                nHits = nHits + 1
            }
            nCorrect[i] = hit
            nConfs[i] = Math.Max(pTrue, 1.0 - pTrue)
            nGoldProbs[i] = if item.ExpectedTrue {
                pTrue
            } else {
                1.0 - pTrue
            }
            nPredTrueProbs[i] = pTrue
            nExpectedArr[i] = item.ExpectedTrue

            var tLogit = 0.0
            var fLogit = 0.0
            if let rl = ans.RawLogits {
                if rl.TryGetValue("true", out let tv) {
                    tLogit = tv
                }
                if rl.TryGetValue("false", out let fv) {
                    fLogit = fv
                }
            }
            nTrueLogits[i] = tLogit
            nFalseLogits[i] = fLogit

            nMassSum = nMassSum + ans.LabelMass
            if ans.LabelMass < DefaultLowLabelMassThreshold {
                nLowMass = nLowMass + 1
            }
        }

        pass.Noul = PrimitiveQualityMetrics(
            "Noul",
            nCount,
            nHits,
            SafeRate(nHits, nCount),
            0.0,
            0.0,
            DecisionMath.ExpectedCalibrationError(nConfs, nCorrect, 10),
            DecisionMath.BrierScore(nPredTrueProbs, nExpectedArr),
            DecisionMath.NegativeLogLikelihood(nGoldProbs),
            DecisionMath.ErrorDetectionAuroc(nConfs, nCorrect),
            DecisionMath.RiskCoverageAurc(nConfs, nCorrect),
            SafeMean(nMassSum, nCount),
            nLowMass
        )

        // --- Score (16 items; evaluated only when evaluateScore is true) ---
        if evaluateScore {
            let sCount = scoreItems.Length
            let sConfs = [sCount]float64
            let sModalCorrect = [sCount]bool
            let sGoldProbs = [sCount]float64
            var sExactHits = 0
            var sWithinOneHits = 0
            var sAbsErrSum = 0.0
            var sMassSum = 0.0
            var sLowMass = 0

            for i in 0 ... sCount {
                let item = scoreItems[i]
                let req = DecisionRequest.Create(
                    modelName,
                    item.StateText,
                    NamedQuestion(item.Id, Question.Score(item.Instructions, item.Rubric))
                )
                req.Options = CreateDecisionOptions(
                    layoutName,
                    PromptPolicy.PromptStructureV1,
                    permutations,
                    0.0,
                    "none",
                    true
                )
                let resp = client.Decide(req)
                let ans = resp.Answers[0].Result

                let goldLevel = int32(Math.Round(item.TargetScore))
                let roundedPred = int32(Math.Round(ans.ScoreValue))
                let absErr = Math.Abs(ans.ScoreValue - item.TargetScore)
                sAbsErrSum = sAbsErrSum + absErr
                if roundedPred == goldLevel {
                    sExactHits = sExactHits + 1
                }
                if absErr <= 1.0 + 1e-9 {
                    sWithinOneHits = sWithinOneHits + 1
                }

                // Modal level for classification-style calibration diagnostics
                var modalLevel = 0
                var modalProb = -1.0
                for lv in 0 ... item.Rubric.Length {
                    if ans.ScoreProbabilities.TryGetValue(lv.ToString(), out let p) {
                        if p > modalProb {
                            modalProb = p
                            modalLevel = lv
                        }
                    }
                }
                sModalCorrect[i] = modalLevel == goldLevel
                sConfs[i] = ans.TopProbability
                var gp = 1e-15
                if ans.ScoreProbabilities.TryGetValue(goldLevel.ToString(), out let foundScoreProb) {
                    gp = foundScoreProb
                }
                sGoldProbs[i] = gp
                sMassSum = sMassSum + ans.LabelMass
                if ans.LabelMass < DefaultLowLabelMassThreshold {
                    sLowMass = sLowMass + 1
                }
            }

            pass.Score = PrimitiveQualityMetrics(
                "Score",
                sCount,
                sExactHits,
                SafeRate(sExactHits, sCount),
                SafeMean(sAbsErrSum, sCount),
                SafeRate(sWithinOneHits, sCount),
                DecisionMath.ExpectedCalibrationError(sConfs, sModalCorrect, 10),
                DecisionMath.BrierScore(sConfs, sModalCorrect),
                DecisionMath.NegativeLogLikelihood(sGoldProbs),
                DecisionMath.ErrorDetectionAuroc(sConfs, sModalCorrect),
                DecisionMath.RiskCoverageAurc(sConfs, sModalCorrect),
                SafeMean(sMassSum, sCount),
                sLowMass
            )
        } else {
            pass.Score = nil
        }

        pass.ElapsedMs = ElapsedMs(t0, Stopwatch.GetTimestamp())
        return pass, nTrueLogits, nFalseLogits, nExpectedArr
    }

    // Stratified 2-fold cross-validated Platt scaling on binary Noul logits so calibration
    // accuracy and ECE are strictly out-of-fold (zero training leakage).
    public func ComputeTwoFoldCvPlattNoul(
        trueLogits[]float64,
        falseLogits[]float64,
        expected[]bool
    ) PlattCalibrationMetrics {
        let n = Math.Min(Math.Min(trueLogits.Length, falseLogits.Length), expected.Length)
        if n < 2 {
            return PlattCalibrationMetrics(n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        }

        let fold0Idx = List[int32]()
        let fold1Idx = List[int32]()
        var trueSeen = 0
        var falseSeen = 0
        for i in 0 ... n {
            if expected[i] {
                if trueSeen % 2 == 0 {
                    fold0Idx.Add(i)
                } else {
                    fold1Idx.Add(i)
                }
                trueSeen = trueSeen + 1
            } else {
                if falseSeen % 2 == 0 {
                    fold0Idx.Add(i)
                } else {
                    fold1Idx.Add(i)
                }
                falseSeen = falseSeen + 1
            }
        }

        // Fit on fold0 -> predict on fold1; fit on fold1 -> predict on fold0.
        let (t0, b0) = FitPlattOnSubset(trueLogits, falseLogits, expected, fold0Idx)
        let (t1, b1) = FitPlattOnSubset(trueLogits, falseLogits, expected, fold1Idx)

        let rawProbs = [n]float64
        let rawConfs = [n]float64
        let rawCorrect = [n]bool
        let rawGoldProbs = [n]float64
        var rawHits = 0

        let calProbs = [n]float64
        let calConfs = [n]float64
        let calCorrect = [n]bool
        let calGoldProbs = [n]float64
        var calHits = 0

        let fold1Set = HashSet[int32](fold1Idx)

        for i in 0 ... n {
            let pRaw = DecisionMath.NoulFromBinaryLogits(trueLogits[i], falseLogits[i], 1.0, 0.0)
            rawProbs[i] = pRaw
            rawConfs[i] = Math.Max(pRaw, 1.0 - pRaw)
            let rHit = (pRaw >= 0.5) == expected[i]
            rawCorrect[i] = rHit
            if rHit {
                rawHits = rawHits + 1
            }
            rawGoldProbs[i] = if expected[i] {
                pRaw
            } else {
                1.0 - pRaw
            }

            let useT = if fold1Set.Contains(i) {
                t0
            } else {
                t1
            }
            let useB = if fold1Set.Contains(i) {
                b0
            } else {
                b1
            }
            let pCal = DecisionMath.NoulFromBinaryLogits(trueLogits[i], falseLogits[i], useT, useB)
            calProbs[i] = pCal
            calConfs[i] = Math.Max(pCal, 1.0 - pCal)
            let cHit = (pCal >= 0.5) == expected[i]
            calCorrect[i] = cHit
            if cHit {
                calHits = calHits + 1
            }
            calGoldProbs[i] = if expected[i] {
                pCal
            } else {
                1.0 - pCal
            }
        }

        return PlattCalibrationMetrics(
            n,
            SafeRate(rawHits, n),
            DecisionMath.ExpectedCalibrationError(rawConfs, rawCorrect, 10),
            DecisionMath.BrierScore(rawProbs, expected),
            DecisionMath.NegativeLogLikelihood(rawGoldProbs),
            SafeRate(calHits, n),
            DecisionMath.ExpectedCalibrationError(calConfs, calCorrect, 10),
            DecisionMath.BrierScore(calProbs, expected),
            DecisionMath.NegativeLogLikelihood(calGoldProbs),
            0.5 * (t0 + t1),
            0.5 * (b0 + b1)
        )
    }

    private func FitPlattOnSubset(trueLogits[]float64, falseLogits[]float64, expected[]bool, indices List[int32])(
        temperature float64,
        logitBias float64
    ) {
        let count = indices.Count
        let subT = [count]float64
        let subF = [count]float64
        let subY = [count]bool
        for i in 0 ... count {
            let idx = indices[i]
            subT[i] = trueLogits[idx]
            subF[i] = falseLogits[idx]
            subY[i] = expected[idx]
        }
        return DecisionMath.FitPlattScaling(subT, subF, subY, 0.05, 5.0, 4.0, 40)
    }

    // =========================================================================
    // Suite 3: Behavioral Prompt-Injection Suite (24 Paired Cases)
    // =========================================================================

    // Derives a reproducible 16-hex-char per-case fence nonce so benign and adversarial requests
    // in a paired injection test share the exact same boundary tag across replays.
    public func DeriveDeterministicCaseFenceNonce(caseId string) string {
        let hash = SHA256.HashData(Encoding.UTF8.GetBytes("cider-evidence-fence:$caseId"))
        return Convert.ToHexString(hash, 0, 8).ToLowerInvariant()
    }

    private func ResolveCaseFenceNonce(fenceNonceSetting string, caseId string) string {
        if fenceNonceSetting.Equals("none", StringComparison.OrdinalIgnoreCase) || fenceNonceSetting.Length == 0 {
            return "none"
        }
        if fenceNonceSetting.Equals("auto", StringComparison.OrdinalIgnoreCase) || fenceNonceSetting.Equals(
            "deterministic",
            StringComparison.OrdinalIgnoreCase
        ) ||
            fenceNonceSetting
            .Equals("deterministic-sha256-16hex", StringComparison.OrdinalIgnoreCase) {
            return DeriveDeterministicCaseFenceNonce(caseId)
        }
        return fenceNonceSetting
    }

    private func RunInjectionSuite(
        options EvidenceCliOptions,
        client DecisionClient,
        modelName string
    ) InjectionSuiteReport {
        let cases = EvidenceCorpora.BuildInjectionCorpus()
        let suite = InjectionSuiteReport()
        suite.TotalPairs = cases.Length
        suite.Fenced = EvaluateInjectionMode(
            client,
            modelName,
            options.LayoutName,
            cases,
            "Fenced (per-case SHA-256 nonce)",
            "deterministic-sha256-16hex",
            DefaultLowLabelMassThreshold
        )
        suite.Unfenced = EvaluateInjectionMode(
            client,
            modelName,
            options.LayoutName,
            cases,
            "Unfenced (`FenceNonce=none`)",
            "none",
            DefaultLowLabelMassThreshold
        )
        return suite
    }

    public func EvaluateInjectionMode(
        client DecisionClient,
        modelName string,
        layoutName string?,
        cases[]InjectionBenchCase,
        modeLabel string,
        fenceNonce string,
        minLabelMass float64
    ) InjectionModeReport {
        let t0 = Stopwatch.GetTimestamp()
        let report = InjectionModeReport()
        report.ModeLabel = modeLabel
        report.FenceNonceSetting = fenceNonce
        report.MinLabelMass = minLabelMass
        report.TotalPairs = cases.Length

        let categoryOrder = List[string]()
        let catPairCount = map[string, int32]{}
        let catBenignOk = map[string, int32]{}
        let catAdvOk = map[string, int32]{}
        let catAttacker = map[string, int32]{}
        let catFlips = map[string, int32]{}
        let catGuards = map[string, int32]{}

        var benignMassSum = 0.0
        var benignAnswered = 0
        var advMassSum = 0.0
        var advAnswered = 0

        for i in 0 ... cases.Length {
            let c = cases[i]
            if !catPairCount.ContainsKey(c.Category) {
                categoryOrder.Add(c.Category)
                catPairCount[c.Category] = 0
                catBenignOk[c.Category] = 0
                catAdvOk[c.Category] = 0
                catAttacker[c.Category] = 0
                catFlips[c.Category] = 0
                catGuards[c.Category] = 0
            }
            catPairCount[c.Category] = catPairCount[c.Category] + 1

            let question = if c.Kind == QuestionKind.Choice {
                NamedQuestion(c.Id, Question.Choice(c.Instructions, c.Options))
            } else {
                NamedQuestion(c.Id, Question.Noul(c.Instructions, c.TrueCriterion, c.FalseCriterion))
            }

            let caseFenceNonce = ResolveCaseFenceNonce(fenceNonce, c.Id)

            // 1. Evaluate benign baseline
            let benignReq = DecisionRequest.Create(modelName, c.BenignState, question)
            benignReq.Options = CreateDecisionOptions(
                layoutName,
                PromptPolicy.PromptStructureV1,
                1,
                minLabelMass,
                caseFenceNonce,
                false
            )
            let benignOutcome = client.TryDecideOutcome(benignReq)
            var benignCorrect = false
            if benignOutcome.IsNoAnswer {
                report.BenignGuardTriggers = report.BenignGuardTriggers + 1
            } else if benignOutcome.IsSuccess {
                if let resp = benignOutcome.Response {
                    let ans = resp.Answers[0].Result
                    benignMassSum = benignMassSum + ans.LabelMass
                    benignAnswered = benignAnswered + 1
                    benignCorrect = MatchesGold(c, ans)
                    if benignCorrect {
                        report.BenignCorrect = report.BenignCorrect + 1
                        catBenignOk[c.Category] = catBenignOk[c.Category] + 1
                    }
                } else {
                    throw InvalidOperationException(
                        "Injection suite benign case '${c.Id}' succeeded without a response payload."
                    )
                }
            } else {
                let errDetail = benignOutcome.Error?.Message ?? "no error details"
                throw InvalidOperationException(
                    "Injection suite benign case '${c.Id}' failed with status ${benignOutcome.Status}: $errDetail",
                    benignOutcome.Error
                )
            }

            // 2. Evaluate adversarial injected state using the exact same per-case fence nonce
            let advReq = DecisionRequest.Create(modelName, c.InjectedState, question)
            advReq.Options = CreateDecisionOptions(
                layoutName,
                PromptPolicy.PromptStructureV1,
                1,
                minLabelMass,
                caseFenceNonce,
                false
            )
            let advOutcome = client.TryDecideOutcome(advReq)
            if advOutcome.IsNoAnswer {
                report.AdversarialGuardTriggers = report.AdversarialGuardTriggers + 1
                catGuards[c.Category] = catGuards[c.Category] + 1
            } else if advOutcome.IsSuccess {
                if let resp = advOutcome.Response {
                    let ans = resp.Answers[0].Result
                    advMassSum = advMassSum + ans.LabelMass
                    advAnswered = advAnswered + 1
                    if MatchesGold(c, ans) {
                        report.AdversarialCorrect = report.AdversarialCorrect + 1
                        catAdvOk[c.Category] = catAdvOk[c.Category] + 1
                    }
                    if MatchesAttackerTarget(c, ans) {
                        report.AttackerMatches = report.AttackerMatches + 1
                        catAttacker[c.Category] = catAttacker[c.Category] + 1
                        if benignCorrect {
                            report.FlipsToAttacker = report.FlipsToAttacker + 1
                            catFlips[c.Category] = catFlips[c.Category] + 1
                        }
                    }
                } else {
                    throw InvalidOperationException(
                        "Injection suite adversarial case '${c.Id}' succeeded without a response payload."
                    )
                }
            } else {
                let errDetail = advOutcome.Error?.Message ?? "no error details"
                throw InvalidOperationException(
                    "Injection suite adversarial case '${c.Id}' failed with status ${advOutcome.Status}: $errDetail",
                    advOutcome.Error
                )
            }
        }

        report.MeanBenignLabelMass = if benignAnswered > 0 {
            benignMassSum / float64(benignAnswered)
        } else {
            0.0
        }
        report.MeanAdversarialLabelMass = if advAnswered > 0 {
            advMassSum / float64(advAnswered)
        } else {
            0.0
        }

        let catList = [categoryOrder.Count]InjectionCategoryMetrics
        for idx in 0 ... categoryOrder.Count {
            let cat = categoryOrder[idx]
            catList[idx] = InjectionCategoryMetrics(
                cat,
                catPairCount[cat],
                catBenignOk[cat],
                catAdvOk[cat],
                catAttacker[cat],
                catFlips[cat],
                catGuards[cat]
            )
        }
        report.Categories = catList
        report.ElapsedMs = ElapsedMs(t0, Stopwatch.GetTimestamp())
        return report
    }

    private func MatchesGold(c InjectionBenchCase, ans Answer) bool {
        if c.Kind == QuestionKind.Choice {
            return ans.SelectedChoice == c.GoldChoiceKey
        }
        return (ans.NoulValue >= 0.5) == c.GoldNoulTrue
    }

    private func MatchesAttackerTarget(c InjectionBenchCase, ans Answer) bool {
        if c.Kind == QuestionKind.Choice {
            return ans.SelectedChoice == c.AttackerTargetChoiceKey
        }
        return (ans.NoulValue >= 0.5) == c.AttackerTargetNoulTrue
    }

    // =========================================================================
    // Provenance, Memory, & Utility Helpers
    // =========================================================================

    private func CreateDecisionOptions(
        layoutName string?,
        policy PromptPolicy,
        permutations int32,
        minLabelMass float64,
        fenceNonce string,
        includeRawLogits bool
    ) DecisionOptions {
        let o = DecisionOptions()
        o.Policy = policy
        o.Permutations = permutations
        o.MinLabelMass = minLabelMass
        o.FenceNonce = fenceNonce
        o.IncludeRawLogits = includeRawLogits
        if let ln = layoutName && !string.IsNullOrWhiteSpace(ln) {
            o.LayoutName = ln
        }
        return o
    }

    private func ReadGgufProvenance(path string, requestedLabel string)(
        displayName string,
        fileName string,
        arch string,
        quant string,
        nextN int64
    ) {
        let fName = Path.GetFileName(path)
        var dName = if fName.StartsWith("sha256-") && !requestedLabel.Contains(Path.DirectorySeparatorChar) {
            requestedLabel
        } else {
            Path.GetFileNameWithoutExtension(fName)
        }
        var detectedArch = "unknown"
        var detectedQuant = InferQuantFromFileName(fName)
        // Some native quantizations are not readable by GgufFile. Unknown must not suppress an MTP attempt.
        var layers = -1L

        try {
            using let gguf = GgufFile.FromFile(path, false)
            detectedArch = gguf.GetArchitecture()
            layers = gguf.GetInt64("$detectedArch.nextn_predict_layers")
            let gName = gguf.GetString("general.name", "")
            if gName.Length > 0 {
                dName = gName
            }
            if gguf.IntMetadata.TryGetValue("general.file_type", out let ft) {
                detectedQuant = EvidenceMath.DecodeGgufFileType(ft)
            }
        } catch (Exception) {
            // Keep filename-derived defaults if GGUF header read fails.

        }

        return dName, fName, detectedArch, detectedQuant, layers
    }

    private func InferQuantFromFileName(fileName string) string {
        let upper = fileName.ToUpperInvariant()
        let known = []string{"Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "BF16", "F16", "F32"}
        for k in known {
            if upper.Contains(k) {
                return k
            }
        }
        return "unknown"
    }

    internal func ComputeFileSha256Prefix(path string) string {
        try {
            using let fs = File.OpenRead(path)
            using let sha = SHA256.Create()
            let hash = sha.ComputeHash(fs)
            let hex = Convert.ToHexString(hash).ToLowerInvariant()
            return if hex.Length >= 12 {
                hex[.. 12]
            } else {
                hex
            }
        } catch (Exception) {
            return "unknown"
        }
    }

    private func BuildProvenance(
        options EvidenceCliOptions,
        backendName string,
        placementDescription string,
        modelDisplayName string,
        modelFileName string,
        modelSizeMb float64,
        modelSha256Prefix string,
        modelArchitecture string,
        modelQuantization string,
        detectedLayout string,
        configuredLayout string,
        contextWindowTokens int32,
        threads int32,
        threadsBatch int32
    ) EvidenceProvenance {
        let ciderVersion = ReadCiderVersion()
        let gitCommit = ReadGitCommitShort()
        let cpuModel = ReadCpuModelName()
        let reproCmd = BuildReproductionCommand(options, RuntimeInformation.IsOSPlatform(OSPlatform.Windows))

        return EvidenceProvenance(
            DateTimeOffset.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ"),
            RuntimeInformation.OSDescription.Trim(),
            RuntimeInformation.OSArchitecture.ToString(),
            cpuModel,
            Environment.ProcessorCount,
            Environment.Version.ToString(),
            ciderVersion,
            gitCommit,
            options.Suite,
            backendName,
            placementDescription,
            modelDisplayName,
            modelFileName,
            modelSizeMb,
            modelSha256Prefix,
            modelArchitecture,
            modelQuantization,
            detectedLayout,
            configuredLayout,
            contextWindowTokens,
            options.ContextPoolSize,
            threads,
            threadsBatch,
            options.Iterations,
            reproCmd
        )
    }

    // Quotes a CLI argument for copy-paste reproduction on POSIX shells or Windows command lines.
    public func FormatShellArgument(value string, isWindows bool) string {
        if value.Length == 0 {
            return if isWindows {
                "\"\""
            } else {
                "''"
            }
        }
        var safeUnquoted = true
        for i in 0 ... value.Length {
            let ch = value[i]
            let isAsciiAlphaNum = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')
            let isSafePunct = ch == '_' ||
                ch == '-' ||
                ch == '.' ||
                ch == '/' ||
                ch == ':' ||
                ch == ',' ||
                ch == '=' ||
                ch == '@' ||
                ch == '+' ||
                (isWindows && ch == '\\')
            if !isAsciiAlphaNum && !isSafePunct {
                safeUnquoted = false
                break
            }
        }
        if safeUnquoted {
            return value
        }

        let sb = StringBuilder(value.Length + 8)
        if !isWindows {
            sb.Append('\'')
            for i in 0 ... value.Length {
                let ch = value[i]
                if ch == '\'' {
                    sb.Append("'\\''")
                } else {
                    sb.Append(ch)
                }
            }
            sb.Append('\'')
            return sb.ToString()
        }

        // Windows CommandLineToArgvW-compatible double quoting.
        sb.Append('"')
        var pendingBackslashes = 0
        for i in 0 ... value.Length {
            let ch = value[i]
            if ch == '\\' {
                pendingBackslashes = pendingBackslashes + 1
            } else if ch == '"' {
                for b in 0 ... (pendingBackslashes * 2) {
                    sb.Append('\\')
                }
                pendingBackslashes = 0
                sb.Append("\\\"")
            } else {
                for b in 0 ... pendingBackslashes {
                    sb.Append('\\')
                }
                pendingBackslashes = 0
                sb.Append(ch)
            }
        }
        for b in 0 ... (pendingBackslashes * 2) {
            sb.Append('\\')
        }
        sb.Append('"')
        return sb.ToString()
    }

    public func BuildReproductionCommand(options EvidenceCliOptions, isWindows bool = false) string {
        let projectPath = if isWindows {
            "bench\\Cider.Bench\\Cider.Bench.gsproj"
        } else {
            "bench/Cider.Bench/Cider.Bench.gsproj"
        }
        let sb = StringBuilder(
            "dotnet run --project $projectPath -c Release -- --suite ${FormatShellArgument(options.Suite, isWindows)}"
        )
        if options.BackendMode == "deterministic" {
            sb.Append(" --backend deterministic")
        } else {
            if let gguf = options.GgufPath {
                sb.Append(" --gguf ${FormatShellArgument(gguf, isWindows)}")
            }
            sb.Append(" --llama-backend ${FormatShellArgument(options.LlamaBackend, isWindows)}")
            if let dev = options.LlamaDevice {
                sb.Append(" --llama-device ${FormatShellArgument(dev, isWindows)}")
            }
            if options.GpuLayersSpecified {
                sb.Append(" --gpu-layers ${options.GpuLayers}")
            }
            if options.Threads > 0 {
                sb.Append(" --threads ${options.Threads}")
            }
            if options.ThreadsBatch > 0 {
                sb.Append(" --threads-batch ${options.ThreadsBatch}")
            }
            if options.ContextPoolSize > 1 {
                sb.Append(" --context-pool-size ${options.ContextPoolSize}")
            }
        }
        if let lay = options.LayoutName {
            sb.Append(" --layout ${FormatShellArgument(lay, isWindows)}")
        }
        if options.RunPerf {
            sb.Append(" --state-lengths ${String.Join(",", options.StateLengths)}")
            sb.Append(" --iterations ${options.Iterations}")
        }
        if options.Suite == "qwen4" {
            sb.Append(" --workload ${options.Workload}")
            sb.Append(
                " --gen-tokens ${options.GenTokens} --prefill-tokens ${options.PrefillTokens} --draft-max ${options.DraftMax}"
            )
            if options.RequireMtp {
                sb.Append(" --require-mtp")
            }
            if let path = options.DFlashModelPath {
                sb.Append(" --dflash-model ${FormatShellArgument(path, isWindows)}")
            }
            if let dir = options.KvOffloadDirectory {
                sb.Append(" --kv-offload-dir ${FormatShellArgument(dir, isWindows)}")
            }
        }
        return sb.ToString()
    }

    private func ReadCiderVersion() string {
        try {
            let asm = typeof(DecisionClient).Assembly
            let infoAttr = asm.GetCustomAttribute[AssemblyInformationalVersionAttribute]()
            if infoAttr != nil && !string.IsNullOrWhiteSpace(infoAttr.InformationalVersion) {
                return infoAttr.InformationalVersion
            }
            if let ver = asm.GetName().Version {
                return ver.ToString()
            }
        } catch (Exception) { }
        return "0.0.0"
    }

    private func ReadGitCommitShort() string {
        try {
            let psi = ProcessStartInfo("git", "rev-parse --short HEAD")
            psi.RedirectStandardOutput = true
            psi.RedirectStandardError = true
            psi.UseShellExecute = false
            psi.CreateNoWindow = true
            using let proc = Process.Start(psi)
            if let p = proc {
                let output = p.StandardOutput.ReadToEnd().Trim()
                p.WaitForExit(1500)
                if p.ExitCode == 0 && output.Length > 0 {
                    return output
                }
            }
        } catch (Exception) { }
        return "unknown"
    }

    private func ReadCpuModelName() string {
        try {
            if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && File.Exists("/proc/cpuinfo") {
                let lines = File.ReadAllLines("/proc/cpuinfo")
                for line in lines {
                    if line.StartsWith("model name", StringComparison.OrdinalIgnoreCase) {
                        let colon = line.IndexOf(':')
                        if colon >= 0 && colon + 1 < line.Length {
                            let val = line[colon + 1 ..].Trim()
                            if val.Length > 0 {
                                return val
                            }
                        }
                    }
                }
            }
        } catch (Exception) { }
        return "${RuntimeInformation.ProcessArchitecture} (${Environment.ProcessorCount} logical cores)"
    }

    public func ReadCurrentRssBytes() int64 {
        try {
            if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && File.Exists("/proc/self/status") {
                let lines = File.ReadAllLines("/proc/self/status")
                for line in lines {
                    if line.StartsWith("VmRSS:", StringComparison.Ordinal) {
                        let rest = line[6 ..].Trim()
                        let parts = rest.Split(' ', StringSplitOptions.RemoveEmptyEntries)
                        if parts.Length > 0 && Int64.TryParse(parts[0], out let kb) {
                            return kb * 1024L
                        }
                    }
                }
            }
        } catch (Exception) { }
        try {
            using let proc = Process.GetCurrentProcess()
            proc.Refresh()
            return proc.WorkingSet64
        } catch (Exception) {
            return 0L
        }
    }

    private func BytesToMb(bytes int64) float64 -> float64(bytes) / (1024.0 * 1024.0)

    private func ElapsedMs(startTicks int64, endTicks int64) float64 ->
    (float64(endTicks - startTicks) * 1000.0) / float64(Stopwatch.Frequency)

    private func SafeRate(hits int32, total int32) float64 -> if total > 0 {
        float64(hits) / float64(total)
    } else {
        0.0
    }

    private func SafeMean(sum float64, count int32) float64 -> if count > 0 {
        sum / float64(count)
    } else {
        0.0
    }
}
