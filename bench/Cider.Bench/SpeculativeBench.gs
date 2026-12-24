package Cider.Bench

import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics

// Decode rate with and without speculative decoding (ADR-0029), greedy, on one prompt. The prompt is
// evaluated before timing, so the rates are decode-only (like llama-server's "eval" rate).
// Run: dotnet run --project bench/Cider.Bench -c Release -- --speculative <model.gguf> [--draft-max 4]
//      [--gen-tokens 256] [--draft-model <draft.gguf>] [--gpu-layers N] [--llama-backend ...] [--llama-device ...]
// Without --draft-model the model drafts with its own MTP head (it must have one).
public shared class SpeculativeBench {
    internal let DefaultPrompt string = "<|im_start|>user\nWrite a short story about a lighthouse keeper.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    private func Generate(s LlamaSession, prompt[]int32, maxTokens int32, spec SpeculativeOptions?) GenerationResult {
        return GenerateTimed(s, prompt, maxTokens, spec, out let _)
    }

    internal func GenerateTimed(
        s LlamaSession,
        prompt[]int32,
        maxTokens int32,
        spec SpeculativeOptions?,
        out prefillMs float64
    ) GenerationResult {
        s.Clear()
        let t0 = Stopwatch.GetTimestamp()
        s.Evaluate(prompt)
        prefillMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds
        using let sampler = s.CreateSampler(SamplingOptions.Greedy())
        let opts = GenerationOptions()
        opts.MaxTokens = maxTokens
        opts.StopAtEndOfGeneration = false
        opts.Speculative = spec
        return TokenGenerator(s, sampler).Run([]int32{}, opts)
    }

    private func Row(label string, r GenerationResult, reference[]int32) {
        var same = r.Tokens.Length == reference.Length
        var firstDiff = -1
        for i in 0 ... Math.Min(r.Tokens.Length, reference.Length) {
            if r.Tokens[i] != reference[i] {
                same = false
                firstDiff = i
                break
            }
        }
        let tps = float64(r.Tokens.Length) * 1000.0 / Math.Max(1.0, r.TotalMs)
        let acceptance = if r.DraftedTokens > 0 {
            (100.0 * r.DraftAcceptance).ToString("F1") + "%"
        } else {
            "-"
        }
        Console.WriteLine(
            "| $label | ${r.Tokens.Length} | ${r.TotalMs.ToString("F0")} | ${tps.ToString("F1")} | ${r.DraftRounds} | ${r.DraftedTokens} | ${r.AcceptedDraftTokens} | $acceptance | ${if same { "yes" } else { "from token $firstDiff" }} | ${r.EvaluateMs.ToString("F0")} / ${r.DraftMs.ToString("F0")} / ${r.SampleMs.ToString("F0")} |"
        )
    }

    // Where two greedy runs part: the margin by which the run without drafts preferred its token over the other
    // run's, at that step. A small margin means batched and single-token logits differ in the last bits, not
    // that a draft was accepted wrongly.
    private func ExplainDifference(
        plain LlamaSession,
        target LlamaSession,
        prompt[]int32,
        reference[]int32,
        other[]int32
    ) {
        var d = -1
        for i in 0 ... Math.Min(reference.Length, other.Length) {
            if reference[i] != other[i] {
                d = i
                break
            }
        }
        if d < 0 {
            return
        }
        plain.Clear()
        plain.Evaluate(prompt)
        for i in 0 ... d {
            plain.Evaluate([]int32{reference[i]})
        }
        // A copy: GetLogits returns the session's buffer, which the next evaluation overwrites.
        let logits = [plain.VocabSize]float32
        Array.Copy(plain.GetLogits(), logits, logits.Length)
        let mine = reference[d]
        let theirs = other[d]
        let mineLogit = logits[mine].ToString("F4")
        let theirsLogit = logits[theirs].ToString("F4")
        Console.WriteLine(
            "- First difference at output token $d: without drafts $mine (logit $mineLogit), with drafts $theirs (logit $theirsLogit)"
        )
        if d == 0 {
            return
        }
        // Token d at each row k of a verification batch of MaxDraftTokens + 1 tokens (the batch starts at
        // output token d - 1 - k): the row a drafted run took it from is one of them.
        for k in 0 ... target.MaxDraftTokens + 1 {
            if d - 1 - k < 0 {
                break
            }
            target.Clear()
            target.Evaluate(prompt)
            for i in 0 ... d - 1 - k {
                target.Evaluate([]int32{reference[i]})
            }
            let batch = [target.MaxDraftTokens + 1]int32
            for i in 0 ... batch.Length {
                batch[i] = reference[Math.Min(d - 1 - k + i, reference.Length - 1)]
            }
            target.EvaluateForVerification(batch)
            let row = target.GetVerificationLogits(k)
            var maxDiff = 0.0
            var best = 0
            for i in 0 ... row.Length {
                maxDiff = Math.Max(maxDiff, Math.Abs(float64(row[i] - logits[i])))
                if row[i] > row[best] {
                    best = i
                }
            }
            let mineBatch = row[mine].ToString("F4")
            let theirsBatch = row[theirs].ToString("F4")
            let diff = maxDiff.ToString("F4")
            Console.WriteLine(
                "- Row $k of a verification batch: $mine (logit $mineBatch), $theirs (logit $theirsBatch), argmax $best; largest logit difference from the single-token evaluation $diff"
            )
            if k == target.MaxDraftTokens {
                // The same batch through the plain session's ordinary Evaluate: its last row is row k. If it
                // matches the verification row, the difference from the single-token evaluation is libllama's.
                plain.Clear()
                plain.Evaluate(prompt)
                for i in 0 ... d - 1 - k {
                    plain.Evaluate([]int32{reference[i]})
                }
                plain.Evaluate(batch)
                let ordinary = plain.GetLogits()
                var vsRow = 0.0
                var vsSingle = 0.0
                var ordBest = 0
                for i in 0 ... ordinary.Length {
                    vsRow = Math.Max(vsRow, Math.Abs(float64(ordinary[i] - row[i])))
                    vsSingle = Math.Max(vsSingle, Math.Abs(float64(ordinary[i] - logits[i])))
                    if ordinary[i] > ordinary[ordBest] {
                        ordBest = i
                    }
                }
                let a = vsRow.ToString("F4")
                let b = vsSingle.ToString("F4")
                Console.WriteLine(
                    "- Ordinary Evaluate of the same ${batch.Length} tokens, last row: argmax $ordBest; largest difference from verification row $k $a, from the single-token evaluation $b"
                )
            }
        }
    }

    private func Where(p LlamaPlacement) string -> if p.UsesGpu {
        "GPU"
    } else if let reason = p.FallbackReason {
        "CPU ($reason)"
    } else {
        "CPU"
    }

    // The runs without drafts, on a session of their own that is gone before the prepared one loads, so a large
    // model never has two copies in memory.
    private func PlainRuns(modelPath string, device LlamaDeviceOptions, nCtx uint32, text string, genTokens int32)(
        prompt[]int32,
        best GenerationResult,
        reference GenerationResult,
        placement string
    ) {
        using let plain = LlamaSession(modelPath, nGpuLayers: device.GpuLayers, nCtx: nCtx, device: device)
        let prompt = plain.Tokenize(text, true, true)
        SpeculativeBench.Generate(plain, prompt, 16, nil)
        let reference = SpeculativeBench.Generate(plain, prompt, genTokens, nil)
        let reference2 = SpeculativeBench.Generate(plain, prompt, genTokens, nil)
        let best = if reference2.TotalMs < reference.TotalMs {
            reference2
        } else {
            reference
        }
        return (prompt, best, reference, SpeculativeBench.Where(plain.Placement))
    }

    public func Run(
        modelPath string,
        device LlamaDeviceOptions,
        draftMax int32,
        genTokens int32,
        draftModelPath string?,
        promptText string?
    ) {
        Console.WriteLine("## Speculative decoding (greedy, decode only)")
        Console.WriteLine()
        let text = promptText ?? SpeculativeBench.DefaultPrompt
        let nCtx = 4096U
        let context = if draftModelPath == nil {
            LlamaContextOptions.Mtp(draftMax)
        } else {
            let o = LlamaContextOptions()
            o.MaxDraftTokens = draftMax
            o
        }
        let (prompt, best, reference, plainPlacement) = SpeculativeBench.PlainRuns(
            modelPath,
            device,
            nCtx,
            text,
            genTokens
        )
        using let s = LlamaSession(
            modelPath,
            nGpuLayers: device.GpuLayers,
            nCtx: nCtx,
            device: device,
            context: context
        )
        var draftSession LlamaSession? = nil
        try {
            let source ISpeculativeDraftSource = if let dp = draftModelPath {
                let ds = LlamaSession(dp, nGpuLayers: device.GpuLayers, nCtx: nCtx, device: device)
                draftSession = ds
                LlamaDraftModel(ds)
            } else {
                s.MtpDraftSource ?? throw InvalidOperationException("The model has no MTP head; pass --draft-model")
            }
            // Generate evaluates the prompt before Run, so the draft model needs it as its prefix.
            if let dm = source as LlamaDraftModel {
                dm.Prefix = prompt
            }
            Console.WriteLine(
                "- Model: `${System.IO.Path.GetFileName(modelPath)}`, backend `${s.BackendName}`, gpu layers ${device.GpuLayers}, prompt ${prompt.Length} tokens, draft max ${s.MaxDraftTokens}, source ${if draftModelPath == nil { "MTP head" } else { System.IO.Path.GetFileName(draftModelPath) }}"
            )
            let preparedPlacement = SpeculativeBench.Where(s.Placement)
            Console.WriteLine("- Placement: without drafts $plainPlacement, prepared $preparedPlacement")
            if plainPlacement != preparedPlacement {
                Console.WriteLine("- WARNING: the two sessions run on different devices; the rates do not compare")
            }
            Console.WriteLine()
            Console.WriteLine(
                "| Run | Tokens | Decode ms | tok/s | Rounds | Drafted | Accepted | Acceptance | Same tokens | Eval / draft / sample ms |"
            )
            Console.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
            // Warm-up, then each configuration twice; the faster run is reported.
            SpeculativeBench.Generate(s, prompt, 16, SpeculativeOptions(source, draftMax))
            SpeculativeBench.Row("no drafts", best, reference.Tokens)
            // The prepared session (recurrent snapshots, MTP catch-up) without drafting.
            SpeculativeBench.Row(
                "prepared, no drafts",
                SpeculativeBench.Generate(s, prompt, genTokens, nil),
                reference.Tokens
            )
            let a = SpeculativeBench.Generate(s, prompt, genTokens, SpeculativeOptions(source, draftMax))
            let b = SpeculativeBench.Generate(s, prompt, genTokens, SpeculativeOptions(source, draftMax))
            SpeculativeBench.Row(
                "drafts <= $draftMax",
                if b.TotalMs < a.TotalMs {
                    b
                } else {
                    a
                },
                reference.Tokens
            )
            Console.WriteLine()
            // The prepared session also gives the single-token logits (its MTP head does not change them).
            SpeculativeBench.ExplainDifference(s, s, prompt, reference.Tokens, a.Tokens)
        } finally {
            draftSession?.Dispose()
        }
        Console.WriteLine()
    }
}
