package Cider.Bench

import Cider
import Cider.Native
import System
import System.Diagnostics
import System.IO

public class ValidationRow(name string) {
    public let Name string = name
    public var Status string = "PASS"
    public var Detail string = ""
    public let Metrics map[string, float64] = map[string, float64]{}

    public func Fail(message string) {
        Status = "FAIL"
        Detail = "$Detail $message".Trim()
    }

    public func Skip(message string) {
        Status = "SKIP"
        Detail = message
    }

    public func AddTiming(label string, samples[]float64) {
        let summary = EvidenceMath.SummarizeLatenciesMs(samples)
        if summary.MinMs <= 0.0 || !Double.IsFinite(summary.MaxMs) {
            throw InvalidDataException("Invalid $label duration")
        }
        Metrics["${label}_p50_ms"] = summary.P50Ms
        Metrics["${label}_p95_ms"] = summary.P95Ms
    }
}

public shared class Qwen4Bench {
    private func CheckProbability(p float64) {
        if !Double.IsFinite(p) || p < 0.0 || p > 1.0 {
            throw InvalidDataException("Invalid probability: $p")
        }
    }

    public func CheckDecision(request DecisionRequest, response DecisionResponse) {
        let validInput = response.Usage.InputTokens > 0 && !response.StateBudget.StateTruncated
        if !validInput || response.Answers.Length != request.Questions.Length {
            throw InvalidDataException("Missing decision tokens/answers or truncated state")
        }
        for question in request.Questions {
            let q = question.Definition
            let a = response.GetAnswer(question.Id) ?? throw InvalidDataException("Missing answer: ${question.Id}")
            if a.Kind != q.Kind {
                throw InvalidDataException("Wrong answer kind: ${question.Id}")
            }
            CheckProbability(a.Confidence)
            CheckProbability(a.LabelMass)
            if q.Kind == QuestionKind.Noul {
                CheckProbability(a.NoulValue)
                continue
            }
            let choice = q.Kind == QuestionKind.Choice
            let probs = if choice {
                a.ChoiceProbabilities
            } else {
                a.ScoreProbabilities
            }
            let expected = if choice {
                q.Choices.Length
            } else {
                q.Rubric.Length
            }
            if choice {
                for option in q.Choices {
                    if !probs.ContainsKey(option.Key) {
                        throw InvalidDataException("Missing choice: ${option.Key}")
                    }
                }
                if !probs.ContainsKey(a.SelectedChoice) {
                    throw InvalidDataException("Invalid choice: ${a.SelectedChoice}")
                }
            } else if !Double.IsFinite(a.ScoreValue) || a.ScoreValue < 0.0 || a.ScoreValue > float64(expected - 1) {
                throw InvalidDataException("Invalid score: ${a.ScoreValue}")
            }
            var sum = 0.0
            for p in probs.Values {
                CheckProbability(p)
                sum += p
            }
            if probs.Count != expected || Math.Abs(sum - 1.0) > 0.00001 {
                throw InvalidDataException("Invalid distribution: ${question.Id}")
            }
        }
    }

    internal func RunEmbeddings(backend LlamaCppBackend, iterations int32, report EvidenceReport) {
        let row = ValidationRow("Embeddings")
        report.Validation.Add(row)
        try {
            let texts = []string{"Refund a duplicate invoice.", "Deploy the server update."}
            let warm = backend.Embed(texts)
            let times = [iterations]float64
            let dims = backend.EmbeddingDimensions
            var minCosine = 1.0
            for i in 0 ... iterations {
                let t0 = Stopwatch.GetTimestamp()
                let batch = backend.Embed(texts)
                times[i] = Stopwatch.GetElapsedTime(t0).TotalMilliseconds
                if batch.Embeddings.Length != texts.Length || batch.Dimensions != dims || batch.PromptTokens <= 0 {
                    throw InvalidDataException("Invalid embedding batch shape or token count")
                }
                for k in 0 ... texts.Length {
                    let v = batch.Embeddings[k]
                    let norm = EmbeddingMath.L2Norm(v)
                    if v.Length != dims || !Double.IsFinite(norm) || Math.Abs(norm - 1.0) > 0.0001 {
                        throw InvalidDataException("Invalid embedding $k (dimension ${v.Length}, norm $norm)")
                    }
                    minCosine = Math.Min(minCosine, EmbeddingMath.CosineSimilarity(v, warm.Embeddings[k]))
                }
                row.Metrics["prompt_tokens"] = float64(batch.PromptTokens)
            }
            row.AddTiming("batch", times)
            row.Metrics["dimensions"] = float64(dims)
            row.Metrics["rows_per_second"] = float64(texts.Length) * 1000.0 / row.Metrics["batch_p50_ms"]
            if !Double.IsFinite(minCosine) {
                throw InvalidDataException("Non-finite embedding cosine")
            }
            row.Metrics["min_cosine_vs_warmup"] = minCosine
            if minCosine < 0.999 {
                row.Fail("Embedding repeatability check failed")
            }
        } catch (e Exception) {
            row.Fail(e.Message)
        }
    }

    internal func RunGeneration(
        options EvidenceCliOptions,
        device LlamaDeviceOptions,
        nextN int64,
        report EvidenceReport
    ) {
        let identity = LlamaRuntime.Identity()
        let native = ValidationRow("Native runtime")
        native.Detail = "llama ${identity.LlamaVersion ?? "unknown"} (${identity.LlamaBuild ?? "unknown"}); ggml ${identity.GgmlVersion ?? "unknown"} (${identity.GgmlCommit ?? "unknown"}); ${identity.LlamaLibraryPath ?? "unknown path"}"
        report.Validation.Add(native)
        var reference = []int32{}
        for name in[]string{"Greedy", "MTP", "DFlash2", "KV offload"} {
            let row = ValidationRow(name)
            report.Validation.Add(row)
            try {
                let context = LlamaContextOptions()
                if name == "MTP" {
                    if nextN >= 0L {
                        row.Metrics["nextn_predict_layers"] = float64(nextN)
                    }
                    if nextN == 0L {
                        if options.RequireMtp {
                            row.Fail("GGUF does not advertise a NextN head (--require-mtp)")
                        } else {
                            row.Skip("GGUF does not advertise a NextN head")
                        }
                        continue
                    }
                    context.MtpDraft = true
                    context.MaxDraftTokens = options.DraftMax
                } else if name == "DFlash2" {
                    guard let path = options.DFlashModelPath else {
                        row.Skip("No --dflash-model")
                        continue
                    }
                    context.DFlashModelPath = OllamaBlobResolver.ResolveExplicitGgufPath(path)
                    context.MaxDraftTokens = options.DraftMax
                    row.Detail = "Draft sha256 ${EvidenceRunner.ComputeFileSha256Prefix(path)}; "
                } else if name == "KV offload" {
                    guard let dir = options.KvOffloadDirectory else {
                        row.Skip("No --kv-offload-dir")
                        continue
                    }
                    context.KvOffloadDirectory = dir
                }
                if name != "Greedy" && reference.Length == 0 {
                    row.Skip("No valid greedy baseline")
                    continue
                }
                let tokens = MeasureGeneration(options, device, context, row, reference)
                if name == "Greedy" && row.Status == "PASS" {
                    reference = tokens
                }
            } catch (e Exception) {
                row.Fail(e.Message)
            }
        }
    }

    private func MeasureGeneration(
        options EvidenceCliOptions,
        device LlamaDeviceOptions,
        context LlamaContextOptions,
        row ValidationRow,
        reference[]int32
    )[]int32 {
        let nCtx = Math.Max(4096, options.PrefillTokens + options.GenTokens + 512)
        let m = row.Metrics
        m["rss_before_mib"] = float64(EvidenceRunner.ReadCurrentRssBytes()) / 1048576.0
        let start = Stopwatch.GetTimestamp()
        using let s = LlamaSession(
            options.GgufPath!!,
            nGpuLayers: device.GpuLayers,
            nCtx: uint32(nCtx),
            nThreads: options.Threads,
            threadsBatch: options.ThreadsBatch,
            device: device,
            context: context
        )
        m["load_ms"] = Stopwatch.GetElapsedTime(start).TotalMilliseconds
        row.Detail += "${s.Placement.Describe()}; ${s.ContextSettings.Describe()}"
        var spec SpeculativeOptions? = nil
        if context.MaxDraftTokens > 0 {
            let source ISpeculativeDraftSource = if context.MtpDraft {
                s.MtpDraftSource ?? throw InvalidOperationException("MTP draft source unavailable")
            } else {
                s.DFlashDraftSource ?? throw InvalidOperationException("DFlash2 draft source unavailable")
            }
            spec = SpeculativeOptions(source, options.DraftMax)
            m["draft_max"] = float64(s.MaxDraftTokens)
        }
        let text = if options.Workload == "code" {
            "<|im_start|>user\nImplement binary search in C# over a sorted int array. Return the index or -1. Output only code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        } else {
            SpeculativeBench.DefaultPrompt
        }
        let chat = s.Tokenize(text, true, true)
        let prompt = [options.PrefillTokens + chat.Length]int32
        if options.PrefillTokens > 0 {
            Array.Copy(DecodingBench.FillerTokens(s, options.PrefillTokens), prompt, options.PrefillTokens)
        }
        Array.Copy(chat, 0, prompt, options.PrefillTokens, chat.Length)
        if chat.Length == 0 || prompt.Length + options.GenTokens > s.ContextSize {
            throw InvalidDataException("Empty or oversized prompt")
        }
        m["prompt_tokens"] = float64(prompt.Length)
        SpeculativeBench.GenerateTimed(s, prompt, Math.Min(16, options.GenTokens), spec, out let _)
        m["rss_warm_mib"] = float64(EvidenceRunner.ReadCurrentRssBytes()) / 1048576.0
        let prefill = [options.Iterations]float64
        let decode = [options.Iterations]float64
        var baseline = reference
        var drafted = 0L
        var accepted = 0L
        var rounds = 0L
        for i in 0 ... options.Iterations {
            let r = SpeculativeBench.GenerateTimed(s, prompt, options.GenTokens, spec, out let ms)
            prefill[i] = ms
            decode[i] = r.TotalMs
            if baseline.Length == 0 {
                baseline = r.Tokens
            }
            if row.Status == "PASS" {
                CheckGeneration(row, r, baseline, options.GenTokens, spec != nil)
            }
            if r.Tokens.Length != options.GenTokens {
                return baseline
            }
            drafted += int64(r.DraftedTokens)
            accepted += int64(r.AcceptedDraftTokens)
            rounds += int64(r.DraftRounds)
        }
        row.AddTiming("prefill", prefill)
        row.AddTiming("decode", decode)
        m["output_tokens"] = float64(options.GenTokens)
        m["prefill_tok_s"] = 1000.0 * float64(prompt.Length) / m["prefill_p50_ms"]
        m["decode_tok_s"] = 1000.0 * float64(options.GenTokens) / m["decode_p50_ms"]
        if spec != nil {
            m["rounds"] = float64(rounds)
            m["drafted"] = float64(drafted)
            m["accepted"] = float64(accepted)
            if drafted > 0L {
                m["acceptance"] = float64(accepted) / float64(drafted)
            }
        }
        return baseline
    }

    public func CheckGeneration(
        row ValidationRow,
        result GenerationResult,
        reference[]int32,
        expected int32,
        speculative bool
    ) {
        if result.Tokens.Length != expected || reference.Length != expected || string.IsNullOrWhiteSpace(result.Text) {
            row.Fail("Empty text or unexpected output length: ${result.Tokens.Length}, expected $expected")
            return
        }
        let verified = result.DraftRounds > 0 && result.DraftedTokens >= result.DraftRounds
        let validAccepted = result.AcceptedDraftTokens >= 0 && result.AcceptedDraftTokens <= result.DraftedTokens
        if speculative && (!verified || !validAccepted) {
            row.Fail("Missing or invalid speculative verification counters")
        }
        for i in 0 ... expected {
            if result.Tokens[i] != reference[i] {
                row.Fail("First greedy mismatch at token $i: ${result.Tokens[i]} vs ${reference[i]}")
                return
            }
        }
    }
}
