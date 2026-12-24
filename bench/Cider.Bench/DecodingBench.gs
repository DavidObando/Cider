package Cider.Bench

import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics

// Measures the generation APIs in Cider.Native: per-token sampling overhead, snapshot/rollback cost
// (seq_rm truncation vs state copy) at several sequence lengths, and end-to-end generation.
// Run: dotnet run --project bench/Cider.Bench -c Release -- --decoding <model.gguf> [--gpu-layers N]
//      [--llama-backend auto|cpu|vulkan|cuda|metal] [--llama-device Vulkan1]
public shared class DecodingBench {
    private func Us(ticks int64) float64 -> float64(ticks) * 1000000.0 / float64(Stopwatch.Frequency)

    private func Median(xs List[float64]) float64 {
        let a = xs.ToArray()
        Array.Sort(a)
        return a[a.Length / 2]
    }

    private func F(v float64) string -> v.ToString("F1")

    // Times Sample+Accept on fixed real logits. Grammar-free samplers only (fixed logits would
    // drive a grammar off its rules).
    private func TimeSampler(session LlamaSession, options SamplingOptions, mask TokenMask?, iterations int32) float64 {
        using let sampler = session.CreateSampler(options)
        let logits = session.GetLogits()
        // Warm up past tiered JIT compilation so the loops run optimized code.
        for i in 0 ... 400 {
            sampler.Accept(sampler.Sample(logits, mask))
        }
        let samples = List[float64]()
        for i in 0 ... iterations {
            let t0 = Stopwatch.GetTimestamp()
            let t = sampler.Sample(logits, mask)
            sampler.Accept(t)
            samples.Add(DecodingBench.Us(Stopwatch.GetTimestamp() - t0))
        }
        return DecodingBench.Median(samples)
    }

    internal func FillerTokens(session LlamaSession, count int32)[]int32 {
        let unit = session.Tokenize(
            "func Add(a int32, b int32) int32 {\n    return a + b\n}\n\nlet total = Add(1, 2)\nConsole.WriteLine(total)\n",
            false,
            false
        )
        if unit.Length == 0 {
            throw InvalidOperationException("Cannot build filler from an empty tokenization")
        }
        let list = List[int32]()
        while list.Count < count {
            list.AddRange(unit)
        }
        return list.GetRange(0, count).ToArray()
    }

    public func Run(modelPath string, device LlamaDeviceOptions) {
        Console.WriteLine("## Decoding APIs (sampler, grammar, snapshot/rollback, generation)")
        Console.WriteLine()
        using let session = LlamaSession(
            modelPath,
            nGpuLayers: device.GpuLayers,
            nCtx: 2048U,
            nBatch: 512U,
            device: device
        )
        Console.WriteLine(
            "- Model: `${System.IO.Path.GetFileName(modelPath)}`, vocab ${session.VocabSize}, n_ctx ${session.ContextSize}, backend `${session.BackendName}`, gpu layers ${device.GpuLayers}, cores ${Environment.ProcessorCount}"
        )
        Console.WriteLine("- Placement: ${session.Placement.Describe()}")
        Console.WriteLine("- Native runtime: `${LlamaRuntime.NativeDirectory()}`")
        Console.WriteLine()

        // --- 1. Per-token sampling overhead on real logits -------------------------------------
        let prompt = session.Tokenize(
            "<|im_start|>user\nWrite a G# function that adds two numbers.<|im_end|>\n<|im_start|>assistant\n",
            false,
            true
        )
        session.Evaluate(prompt)
        let decodeSamples = List[float64]()
        let next = session.Tokenize("func", false, false)
        for i in 0 ... 16 {
            let t0 = Stopwatch.GetTimestamp()
            session.Evaluate(next)
            decodeSamples.Add(DecodingBench.Us(Stopwatch.GetTimestamp() - t0))
        }
        let decodeUs = DecodingBench.Median(decodeSamples)

        let rnd = Random(7)
        let denyList = [1000]int32
        for i in 0 ... 1000 {
            denyList[i] = rnd.Next(session.VocabSize)
        }
        let allowList = [500]int32
        for i in 0 ... 500 {
            allowList[i] = rnd.Next(session.VocabSize)
        }
        let dense = [session.VocabSize]float32
        for i in 0 ... dense.Length {
            dense[i] = if i % 3 == 0 {
                Single.NegativeInfinity
            } else {
                0.0F
            }
        }
        let topkp = SamplingOptions.WithTemperature(0.7F, 1U, topK: 40, topP: 0.95F, minP: 0.05F)
        let fullDist = SamplingOptions.WithTemperature(0.7F, 1U)
        let n = 200
        Console.WriteLine("### Sampling overhead per token (median of $n, fixed logits)")
        Console.WriteLine()
        Console.WriteLine("| Sampler | Mask | us/token |")
        Console.WriteLine("| --- | --- | ---: |")
        Console.WriteLine(
            "| greedy | none | ${DecodingBench.F(DecodingBench.TimeSampler(session, SamplingOptions.Greedy(), nil, n))} |"
        )
        Console.WriteLine(
            "| greedy | deny 1,000 tokens | ${DecodingBench.F(DecodingBench.TimeSampler(session, SamplingOptions.Greedy(), TokenMask.DenyTokens(denyList), n))} |"
        )
        Console.WriteLine(
            "| greedy | allow 500 tokens | ${DecodingBench.F(DecodingBench.TimeSampler(session, SamplingOptions.Greedy(), TokenMask.AllowOnly(allowList), n))} |"
        )
        Console.WriteLine(
            "| greedy | dense bias (1/3 -inf) | ${DecodingBench.F(DecodingBench.TimeSampler(session, SamplingOptions.Greedy(), TokenMask().SetDenseBias(dense), n))} |"
        )
        Console.WriteLine(
            "| top-k 40, top-p 0.95, min-p 0.05, T 0.7 | none | ${DecodingBench.F(DecodingBench.TimeSampler(session, topkp, nil, n))} |"
        )
        Console.WriteLine(
            "| T 0.7 dist (full vocabulary) | none | ${DecodingBench.F(DecodingBench.TimeSampler(session, fullDist, nil, n))} |"
        )
        Console.WriteLine(
            "| top-k 40, top-p 0.95, min-p 0.05, T 0.7 | deny 1,000 tokens | ${DecodingBench.F(DecodingBench.TimeSampler(session, topkp, TokenMask.DenyTokens(denyList), n))} |"
        )
        Console.WriteLine("| (reference) one-token `llama_decode` + logits copy | | ${DecodingBench.F(decodeUs)} |")
        Console.WriteLine()

        // --- 2. Snapshot / rollback cost vs sequence length ------------------------------------
        Console.WriteLine("### Snapshot and rollback cost vs sequence length (median of 9)")
        Console.WriteLine()
        Console.WriteLine(
            "Rollback drops the last 32 tokens. Both strategies then evaluate one pending token to get logits back (\"+ 1 decode\")."
        )
        Console.WriteLine()
        Console.WriteLine(
            "| Tokens | seq_rm (us) | seq_rm + 1 decode (us) | state size (MiB) | state get (us) | state set (us) | state set + 1 decode (us) |"
        )
        Console.WriteLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for len in[]int32{128, 512, 1024, 1800} {
            let filler = DecodingBench.FillerTokens(session, len)
            let rmUs = List[float64]()
            let rmDecUs = List[float64]()
            let getUs = List[float64]()
            let setUs = List[float64]()
            let setDecUs = List[float64]()
            var stateBytes = 0L
            for rep in 0 ... 9 {
                session.Clear()
                session.Evaluate(filler)
                let keep = len - 32

                let t0 = Stopwatch.GetTimestamp()
                session.TruncateTo(keep)
                let t1 = Stopwatch.GetTimestamp()
                session.Evaluate(filler[keep .. keep + 1])
                let t2 = Stopwatch.GetTimestamp()
                rmUs.Add(DecodingBench.Us(t1 - t0))
                rmDecUs.Add(DecodingBench.Us(t2 - t0))

                // State copy: capture at keep, run 32 more tokens, restore.
                session.TruncateTo(keep)
                let t3 = Stopwatch.GetTimestamp()
                let state = session.CaptureState()
                let t4 = Stopwatch.GetTimestamp()
                session.Evaluate(filler[keep ..])
                let t5 = Stopwatch.GetTimestamp()
                session.RestoreState(state)
                let t6 = Stopwatch.GetTimestamp()
                session.Evaluate(filler[keep .. keep + 1])
                let t7 = Stopwatch.GetTimestamp()
                stateBytes = state.SizeBytes
                getUs.Add(DecodingBench.Us(t4 - t3))
                setUs.Add(DecodingBench.Us(t6 - t5))
                setDecUs.Add(DecodingBench.Us(t7 - t5))
            }
            Console.WriteLine(
                "| $len | ${DecodingBench.F(DecodingBench.Median(rmUs))} | ${DecodingBench.F(DecodingBench.Median(rmDecUs))} | ${(float64(stateBytes) / 1048576.0).ToString("F1")} | ${DecodingBench.F(DecodingBench.Median(getUs))} | ${DecodingBench.F(DecodingBench.Median(setUs))} | ${DecodingBench.F(DecodingBench.Median(setDecUs))} |"
            )
        }
        Console.WriteLine()

        // --- 3. End-to-end generation -----------------------------------------------------------
        Console.WriteLine("### End-to-end generation (128 tokens, greedy unless noted)")
        Console.WriteLine()
        Console.WriteLine(
            "| Arm | Tokens kept | Steps | Rollbacks | eval ms/step | sample us/step | checkpoint us/each | total tok/s |"
        )
        Console.WriteLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        let gbnf = "root ::= line+\nline ::= \"let \" [a-z]+ \" = \" [0-9]+ \"\\n\""
        let chat = session.Tokenize(
            "<|im_start|>user\nWrite ten G# bindings, one per line, of the form `let name = number`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
            true
        )
        let arms = []string{
            "unconstrained",
            "grammar (fast path)",
            "grammar (full pass every token)",
            "unconstrained + checkpoint per newline",
            "unconstrained + checkpoint per newline + rollback every 3rd line",
            "T 0.7 top-k 40 + grammar (fast path)"
        }
        for arm in arms {
            session.Clear()
            let opts = if arm.StartsWith("T 0.7") {
                SamplingOptions.WithTemperature(0.7F, 3U, topK: 40)
            } else {
                SamplingOptions.Greedy()
            }
            if arm.Contains("grammar") {
                opts.WithGrammar(gbnf)
                opts.GrammarFastPath = !arm.Contains("full pass")
            }
            using let sampler = session.CreateSampler(opts)
            let gen = TokenGenerator(session, sampler)
            let o = GenerationOptions()
            o.MaxTokens = 128
            o.StopAtEndOfGeneration = false
            o.MaxRollbacks = 1000
            var checkpoints = 0
            var lines = 0
            var lastCp GenerationCheckpoint? = nil
            var banned = false
            let withCheckpoints = arm.Contains("checkpoint")
            let withRollback = arm.Contains("rollback")
            let r = gen.Run(
                chat,
                o,
                step -> {
                    if !withCheckpoints || !step.TextDelta.Contains("\n") {
                        if banned {
                            step.Generator.Mask = nil
                            banned = false
                        }
                        return StepAction.Continue
                    }
                    lines = lines + 1
                    if withRollback && lines % 3 == 0 {
                        if let cp = lastCp {
                            // Simulated compiler rejection: ban the first token of the line and retry.
                            step.Generator.Mask = TokenMask.DenyTokens(
                                step.Generator.OutputTokens()[cp.OutputTokenCount]
                            )
                            banned = true
                            lines = lines + 1
                            return StepAction.RollbackTo(cp)
                        }
                    }
                    lastCp = step.Generator.Checkpoint()
                    checkpoints = checkpoints + 1
                    StepAction.Continue
                }
            )
            let steps = Math.Max(r.Steps, 1)
            let cpUs = if checkpoints > 0 {
                r.CheckpointMs * 1000.0 / float64(checkpoints)
            } else {
                0.0
            }
            let tokS = float64(r.Tokens.Length) / (r.TotalMs / 1000.0)
            Console.WriteLine(
                "| $arm | ${r.Tokens.Length} | ${r.Steps} | ${r.Rollbacks} | ${(r.EvaluateMs / float64(steps)).ToString("F2")} | ${DecodingBench.F(r.SampleMs * 1000.0 / float64(steps))} | ${DecodingBench.F(cpUs)} | ${DecodingBench.F(tokS)} |"
            )
            if arm.Contains("grammar") {
                Console.WriteLine(
                    "|   fast-path hits/misses: ${sampler.FastPathHits}/${sampler.FastPathMisses} | | | | | | | |"
                )
            }
        }
        Console.WriteLine()
    }
}
