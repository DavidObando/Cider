package Cider.Bench

import Cider
import Cider.Native
import System
import System.Collections.Generic
import System.Diagnostics

// Compares one-row-per-native-call embedding with multi-sequence packing (EmbeddingOptions.MaxSequencesPerBatch)
// on a fixed, realistic mix of short and medium texts. Every mode is warmed up first, then modes run in an
// interleaved, rotating order for each round so drift on a shared host affects all modes alike.
// Run: dotnet run --project bench/Cider.Bench -c Release -- --embedding-batch <model.gguf> [--gpu-layers N]
//      [--llama-backend auto|cpu|vulkan|cuda|metal] [--llama-device Vulkan1] [--embedding-rows 32]
//      [--embedding-rounds 15] [--threads N]
public shared class EmbeddingBatchBench {
    private let subjects[]string = []string{
        "The customer was charged twice for the same invoice",
        "A shipment of replacement parts arrived damaged",
        "The quarterly revenue report shows growth in the northern region",
        "Our build pipeline fails intermittently on the integration stage",
        "The patient reported mild headaches after the dosage change",
        "A user cannot reset the password from the mobile application",
        "The warehouse inventory count does not match the system records",
        "The new onboarding flow reduced support tickets last month"
    }

    private let details[]string = []string{
        "and asked for a refund before the end of the billing cycle.",
        "after the carrier changed the delivery route without notice, and the receiving team wants a credit.",
        "although operating costs grew faster than expected because of supplier price increases and overtime.",
        "when several jobs share the same cache directory, which suggests a race in the cleanup step that runs after tests.",
        "so the care team scheduled a follow-up visit and asked for a summary of all medication changes in the past six months.",
        "even after clearing the cache, reinstalling the app, and confirming that the email address on file is correct.",
        "because two pallets were scanned into the wrong bin during the night shift and nobody reconciled the difference before the audit.",
        "while customer satisfaction scores stayed flat, so product managers want to compare cohorts before changing the flow again."
    }

    private func BuildTexts(rows int32, prefix string)[]string {
        let texts = [rows]string
        for i in 0 ... rows {
            let subject = subjects[i % subjects.Length]
            let detail = details[(i * 3 + i / subjects.Length) % details.Length]
            texts[i] = "$prefix$subject $detail"
        }
        return texts
    }

    private func Median(xs List[float64]) float64 {
        let a = xs.ToArray()
        Array.Sort(a)
        return if a.Length % 2 == 1 {
            a[a.Length / 2]
        } else {
            (a[a.Length / 2 - 1] + a[a.Length / 2]) / 2.0
        }
    }

    private func Ms(ticks int64) float64 -> float64(ticks) * 1000.0 / float64(Stopwatch.Frequency)

    private func RunMode(embedder LlamaEmbedder, texts[]string, perRowCalls bool, seqs int32)(
        result EmbeddingBatchResult,
        elapsedMs float64,
        evaluations int32
    ) {
        let opts = EmbeddingOptions()
        opts.MaxSequencesPerBatch = seqs
        if !perRowCalls {
            let t0 = Stopwatch.GetTimestamp()
            let res = embedder.Embed(texts, opts)
            return (res, EmbeddingBatchBench.Ms(Stopwatch.GetTimestamp() - t0), res.NativeEvaluations)
        }
        let vectors = [texts.Length][]float32
        var evaluations = 0
        var promptTokens = 0
        var last EmbeddingBatchResult? = nil
        let t1 = Stopwatch.GetTimestamp()
        for i in 0 ... texts.Length {
            let one = embedder.Embed([]string{texts[i]}, opts)
            vectors[i] = one.Embeddings[0]
            evaluations = evaluations + one.NativeEvaluations
            promptTokens = promptTokens + one.PromptTokens
            last = one
        }
        let elapsed = EmbeddingBatchBench.Ms(Stopwatch.GetTimestamp() - t1)
        let combined = EmbeddingBatchResult()
        combined.Embeddings = vectors
        combined.PromptTokens = promptTokens
        combined.Dimensions = last?.Dimensions ?? 0
        return (combined, elapsed, evaluations)
    }

    public func Run(modelPath string, device LlamaDeviceOptions, rows int32, rounds int32, threads int32) {
        Console.WriteLine("## Multi-sequence embedding batches (issue #50)")
        Console.WriteLine()
        using let embedder = LlamaEmbedder(
            modelPath,
            nGpuLayers: device.GpuLayers,
            nCtx: 2048U,
            nBatch: 2048U,
            threads: threads,
            device: device,
            explicitConfiguration: true
        )
        let texts = EmbeddingBatchBench.BuildTexts(rows, "task: search result | query: ")
        var minTokens = Int32.MaxValue
        var maxTokens = 0
        var totalTokens = 0
        for t in texts {
            let n = embedder.CountTokens(t)
            minTokens = Math.Min(minTokens, n)
            maxTokens = Math.Max(maxTokens, n)
            totalTokens = totalTokens + n
        }
        Console.WriteLine(
            "- Model: `${System.IO.Path.GetFileName(modelPath)}`, dims ${embedder.Dimensions}, n_ctx ${embedder.ContextWindowTokens}, requested backend `${device.Backend}` device `${device.Device ?? "default"}` gpu layers ${device.GpuLayers}, threads ${embedder.Threads}, multi-sequence ${embedder.SupportsMultiSequenceEvaluation}"
        )
        Console.WriteLine("- Placement: ${embedder.Placement.Describe()}")
        Console.WriteLine(
            "- Workload: $rows rows per request, $minTokens..$maxTokens tokens per row ($totalTokens total), $rounds interleaved rounds after one warm-up per mode, median reported"
        )
        Console.WriteLine()

        let names = []string{"per-row calls", "1 seq/eval", "4 seq/eval", "8 seq/eval", "16 seq/eval"}
        let perRow = []bool{true, false, false, false, false}
        let seqs = []int32{1, 1, 4, 8, 16}
        let modeCount = names.Length
        let timings = [modeCount]List[float64]
        // Native evaluation counts and cosine similarity are taken from the timed calls (not the warm-up) so they
        // describe the same execution path as the timings. A mode whose packing changed mid-run, for example after
        // a backend fallback, is reported as a range. Cosines compare against the per-row warm-up vectors; the
        // per-row path evaluates one input per call and never packs.
        let minEvaluations = [modeCount]int32
        let maxEvaluations = [modeCount]int32
        let minCosines = [modeCount]float64
        var perRowReference = EmbeddingBatchResult()
        for m in 0 ... modeCount {
            timings[m] = List[float64]()
            let (warm, _, _) = EmbeddingBatchBench.RunMode(embedder, texts, perRow[m], seqs[m])
            if m == 0 {
                perRowReference = warm
            }
            minEvaluations[m] = Int32.MaxValue
            maxEvaluations[m] = 0
            minCosines[m] = 1.0
        }

        for r in 0 ... rounds {
            for k in 0 ... modeCount {
                let m = (r + k) % modeCount
                let (timed, elapsed, evals) = EmbeddingBatchBench.RunMode(embedder, texts, perRow[m], seqs[m])
                timings[m].Add(elapsed)
                minEvaluations[m] = Math.Min(minEvaluations[m], evals)
                maxEvaluations[m] = Math.Max(maxEvaluations[m], evals)
                for i in 0 ... texts.Length {
                    minCosines[m] = Math.Min(
                        minCosines[m],
                        EmbeddingMath.CosineSimilarity(perRowReference.Embeddings[i], timed.Embeddings[i])
                    )
                }
            }
        }

        let baseline = EmbeddingBatchBench.Median(timings[0])
        Console.WriteLine(
            "| Mode | Native evals | Median ms/request | Rows/s | Speed vs per-row calls | Min cos vs per-row |"
        )
        Console.WriteLine("|---|---:|---:|---:|---:|---:|")
        var countsVaried = false
        for m in 0 ... modeCount {
            let med = EmbeddingBatchBench.Median(timings[m])
            let evalText = if minEvaluations[m] == maxEvaluations[m] {
                "${minEvaluations[m]}"
            } else {
                "${minEvaluations[m]}..${maxEvaluations[m]}"
            }
            if minEvaluations[m] != maxEvaluations[m] {
                countsVaried = true
            }
            let minCos = minCosines[m]
            Console.WriteLine(
                "| ${names[m]} | $evalText | ${med.ToString("F1")} | ${(float64(rows) * 1000.0 / med).ToString("F1")} | ${(baseline / med).ToString("F2")}x | ${minCos.ToString("F6")} |"
            )
        }
        Console.WriteLine()
        if countsVaried {
            Console.WriteLine(
                "WARNING: native evaluation counts changed between timed rounds; medians mix packing levels."
            )
            Console.WriteLine()
        }
    }
}
