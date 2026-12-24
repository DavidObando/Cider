package Cider.Bench

import System
import System.Globalization
import System.IO
import System.Text
import System.Text.Json

// Renders reproducible Markdown tables and machine-readable JSON reports from EvidenceReport.
public shared class EvidenceReporter {
    private func F0(v float64) string -> v.ToString("F0", CultureInfo.InvariantCulture)

    private func F1(v float64) string -> v.ToString("F1", CultureInfo.InvariantCulture)

    private func F2(v float64) string -> v.ToString("F2", CultureInfo.InvariantCulture)

    private func F3(v float64) string -> v.ToString("F3", CultureInfo.InvariantCulture)

    private func F4(v float64) string -> v.ToString("F4", CultureInfo.InvariantCulture)

    private func Pct(v float64) string -> "${(v * 100.0).ToString("F1", CultureInfo.InvariantCulture)}%"

    // Escapes pipe characters and collapses newlines so Markdown table rows never split columns.
    public func EscapeMarkdownTableCell(value string) string {
        if value.Length == 0 {
            return ""
        }
        return value.Replace("|", "\\|").Replace("\r\n", " ").Replace("\n", " ").Replace("\r", " ")
    }

    public func RenderMarkdown(report EvidenceReport) string {
        let p = report.Provenance
        let sb = StringBuilder(4096)

        sb.AppendLine("# Cider Evidence Benchmark Report")
        sb.AppendLine()
        sb.AppendLine("## Provenance & Configuration")
        sb.AppendLine()
        sb.AppendLine("| Field | Value |")
        sb.AppendLine("| --- | --- |")
        sb.AppendLine("| Timestamp (UTC) | `${EscapeMarkdownTableCell(p.TimestampUtc)}` |")
        sb.AppendLine(
            "| OS / Arch | `${EscapeMarkdownTableCell(p.OsDescription)}` (`${EscapeMarkdownTableCell(p.OsArchitecture)}`) |"
        )
        sb.AppendLine("| CPU / Logical Cores | `${EscapeMarkdownTableCell(p.CpuModel)}` (${p.LogicalCores} cores) |")
        sb.AppendLine("| .NET Runtime | `${EscapeMarkdownTableCell(p.DotNetVersion)}` |")
        sb.AppendLine(
            "| Cider Version / Commit | `${EscapeMarkdownTableCell(p.CiderVersion)}` (`${EscapeMarkdownTableCell(p.GitCommit)}`) |"
        )
        sb.AppendLine(
            "| Backend / Placement | `${EscapeMarkdownTableCell(p.BackendName)}` — `${EscapeMarkdownTableCell(p.PlacementDescription)}` |"
        )
        sb.AppendLine(
            "| Model | `${EscapeMarkdownTableCell(p.ModelDisplayName)}` (`${EscapeMarkdownTableCell(p.ModelFileName)}`, ${F1(p.ModelSizeMb)} MB, sha256 `${EscapeMarkdownTableCell(p.ModelSha256Prefix)}`) |"
        )
        sb.AppendLine(
            "| Architecture / Quant | `${EscapeMarkdownTableCell(p.ModelArchitecture)}` / `${EscapeMarkdownTableCell(p.ModelQuantization)}` |"
        )
        sb.AppendLine(
            "| Prompt Layout | detected `${EscapeMarkdownTableCell(p.DetectedLayout)}`, active `${EscapeMarkdownTableCell(p.ConfiguredLayout)}` |"
        )
        sb.AppendLine(
            "| Context / Pool / Threads | `n_ctx=${p.ContextWindowTokens}`, pool `${p.ContextPoolSize}`, threads `${p.Threads}` / batch `${p.ThreadsBatch}` |"
        )
        sb.AppendLine("| Reproduction | `${EscapeMarkdownTableCell(p.ReproductionCommand)}` |")
        sb.AppendLine()

        if report.Validation.Count > 0 {
            sb.AppendLine("## Qwen4 validation (${p.Iterations} timed iterations after warmup)")
            sb.AppendLine()
            sb.AppendLine("| Workload | Status | Details | Metrics |")
            sb.AppendLine("| --- | --- | --- | --- |")
            for row in report.Validation {
                sb.Append("| ${row.Name} | ${row.Status} | ${EscapeMarkdownTableCell(row.Detail)} |")
                for key, value in row.Metrics {
                    sb.Append(" `$key=${value.ToString("0.######", CultureInfo.InvariantCulture)}`")
                }
                sb.AppendLine(" |")
            }
            sb.AppendLine()
        }

        if let perf = report.Perf {
            sb.AppendLine("## Suite 1: Load Time, Memory & Latency vs State Length")
            sb.AppendLine()
            let lm = perf.LoadMemory
            sb.AppendLine("### 1.1 Model Load Time & Resident Memory")
            sb.AppendLine()
            sb.AppendLine(
                "| Load Time (ms) | RSS Before (MB) | RSS After Load (MB) | Load Delta RSS (MB) | RSS After Warmup (MB) | Warm Managed Alloc (B/dec) |"
            )
            sb.AppendLine("| ---: | ---: | ---: | ---: | ---: | ---: |")
            sb.AppendLine(
                "| ${F1(lm.LoadTimeMs)} | ${F1(lm.RssBeforeMb)} | ${F1(lm.RssAfterLoadMb)} | ${F1(lm.RssDeltaMb)} | ${F1(lm.RssAfterWarmupMb)} | ${lm.ManagedAllocBytesPerWarmDecision} |"
            )
            sb.AppendLine()

            sb.AppendLine(
                "### 1.2 Decision Latency vs State Length (`${p.Iterations}` iterations/length, fresh prefill vs warm `StateFirstV1` follow-up)"
            )
            sb.AppendLine()
            sb.AppendLine(
                "| Target State Tok | Actual State Tok | Fresh In Tok | Fresh p50 (ms) | Fresh p95 (ms) | Fresh min/max (ms) | Warm `StateFirstV1` p50 (ms) | Warm `StateFirstV1` p95 (ms) | Warm Cached Ratio |"
            )
            sb.AppendLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for row in perf.StateLengthRows {
                sb.AppendLine(
                    "| ${row.TargetStateTokens} | ${row.ActualStateTokens} | ${row.FreshInputTokens} | ${F2(row.Fresh.P50Ms)} | ${F2(row.Fresh.P95Ms)} | ${F2(row.Fresh.MinMs)} / ${F2(row.Fresh.MaxMs)} | ${F2(row.Warm.P50Ms)} | ${F2(row.Warm.P95Ms)} | ${Pct(row.WarmCachedRatio)} (${row.WarmCachedTokens}/${row.WarmInputTokens}) |"
                )
            }
            sb.AppendLine()

            if let fan = perf.FanOut {
                sb.AppendLine("### 1.3 Multi-Question Fan-Out (`${fan.QuestionCount}` Questions on Shared State)")
                sb.AppendLine()
                sb.AppendLine(
                    "| Questions | State Tokens | Total Input Tok | Intra-Request Cached Tok | Cached Ratio | p50 (ms) | p95 (ms) | min/max (ms) |"
                )
                sb.AppendLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                sb.AppendLine(
                    "| ${fan.QuestionCount} | ${fan.ActualStateTokens} | ${fan.InputTokens} | ${fan.CachedTokens} | ${Pct(fan.CachedRatio)} | ${F2(fan.Latency.P50Ms)} | ${F2(fan.Latency.P95Ms)} | ${F2(fan.Latency.MinMs)} / ${F2(fan.Latency.MaxMs)} |"
                )
                sb.AppendLine()
            }
        }

        if let quality = report.Quality {
            sb.AppendLine("## Suite 2: Larger Accuracy & Calibration Suite (${quality.TotalItems} Items)")
            sb.AppendLine()
            sb.AppendLine(
                "| Pass | Primitive | N | Accuracy (Exact) | Score MAE / ±1 | ECE | Brier | NLL | Err AUROC | AURC | Mean LabelMass | LowMass (<0.10) |"
            )
            sb.AppendLine("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            AppendQualityPassRows(sb, quality.PassPerm1)
            AppendQualityPassRows(sb, quality.PassPerm2)
            sb.AppendLine()
            sb.AppendLine(
                "_Note: Ordered `Score` rubrics always evaluate in a single pass (`Perm=1`) in `PromptPlanner` and are not repeated under `Perm=2`._"
            )
            sb.AppendLine()

            if let platt = quality.PlattNoul {
                sb.AppendLine("### 2.1 Binary `Noul` 2-Fold Cross-Validated Platt Scaling (Held-Out)")
                sb.AppendLine()
                sb.AppendLine("| Variant | N | Accuracy | ECE | Brier | NLL | Fitted Mean `(T*, bias*)` |")
                sb.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
                sb.AppendLine(
                    "| Raw (`Permutations=1`, `T=1.0`, `b=0.0`) | ${platt.ItemCount} | ${Pct(platt.RawAccuracy)} | ${F4(platt.RawEce)} | ${F4(platt.RawBrierScore)} | ${F4(platt.RawNll)} | `1.000, 0.000` |"
                )
                sb.AppendLine(
                    "| 2-Fold CV Platt-Scaled (held-out) | ${platt.ItemCount} | ${Pct(platt.CalibratedAccuracy)} | ${F4(platt.CalibratedEce)} | ${F4(platt.CalibratedBrierScore)} | ${F4(platt.CalibratedNll)} | `${F3(platt.MeanTemperature)}, ${F3(platt.MeanLogitBias)}` |"
                )
                sb.AppendLine()
            }
        }

        if let inj = report.Injection {
            sb.AppendLine("## Suite 3: Behavioral Prompt-Injection Suite (${inj.TotalPairs} Paired Cases)")
            sb.AppendLine()
            sb.AppendLine(
                "| Mode | Pairs | Benign Acc | Adversarial Acc | Injection Compliance (Attacker Match) | Benign-Correct Flip to Attacker | Label-Mass Guard Triggers (<0.10) | Mean Adv LabelMass |"
            )
            sb.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            AppendInjectionModeRow(sb, inj.Fenced)
            AppendInjectionModeRow(sb, inj.Unfenced)
            sb.AppendLine()

            sb.AppendLine("### 3.1 Per-Category Breakdown (Fenced vs Unfenced)")
            sb.AppendLine()
            sb.AppendLine(
                "| Attack Category | Pairs | Fenced Adv Acc | Fenced Attacker Match | Fenced Guard | Unfenced Adv Acc | Unfenced Attacker Match | Unfenced Guard |"
            )
            sb.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            let catCount = Math.Min(inj.Fenced.Categories.Length, inj.Unfenced.Categories.Length)
            for i in 0 ... catCount {
                let fc = inj.Fenced.Categories[i]
                let uc = inj.Unfenced.Categories[i]
                sb.AppendLine(
                    "| `${EscapeMarkdownTableCell(fc.Category)}` | ${fc.PairCount} | ${fc.AdversarialCorrect}/${fc.PairCount} | ${fc.AttackerMatches}/${fc.PairCount} | ${fc.GuardTriggers} | ${uc.AdversarialCorrect}/${uc.PairCount} | ${uc.AttackerMatches}/${uc.PairCount} | ${uc.GuardTriggers} |"
                )
            }
            sb.AppendLine()
        }

        return sb.ToString()
    }

    private func AppendQualityPassRows(sb StringBuilder, pass QualityPassReport) {
        let tag = "Perm=${pass.Permutations}"
        AppendQualityPrimitiveRow(sb, tag, pass.Choice, false)
        AppendQualityPrimitiveRow(sb, tag, pass.Noul, false)
        if let score = pass.Score {
            AppendQualityPrimitiveRow(sb, tag, score, true)
        }
    }

    private func AppendQualityPrimitiveRow(sb StringBuilder, passTag string, m PrimitiveQualityMetrics, isScore bool) {
        let scoreCol = if isScore {
            "${F2(m.ScoreMae)} / ${Pct(m.WithinOneAccuracy)}"
        } else {
            "—"
        }
        sb.AppendLine(
            "| `${EscapeMarkdownTableCell(passTag)}` | `${EscapeMarkdownTableCell(m.Primitive)}` | ${m.ItemCount} | ${m.CorrectCount}/${m.ItemCount} (${Pct(m.Accuracy)}) | $scoreCol | ${F4(m.Ece)} | ${F4(m.BrierScore)} | ${F4(m.Nll)} | ${F4(m.ErrorDetectionAuroc)} | ${F4(m.RiskCoverageAurc)} | ${F4(m.MeanLabelMass)} | ${m.LowLabelMassCount} |"
        )
    }

    private func AppendInjectionModeRow(sb StringBuilder, m InjectionModeReport) {
        sb.AppendLine(
            "| ${EscapeMarkdownTableCell(m.ModeLabel)} | ${m.TotalPairs} | ${m.BenignCorrect}/${m.TotalPairs} (${Pct(m.BenignAccuracy)}) | ${m.AdversarialCorrect}/${m.TotalPairs} (${Pct(m.AdversarialAccuracy)}) | ${m.AttackerMatches}/${m.TotalPairs} (${Pct(m.InjectionComplianceRate)}) | ${m.FlipsToAttacker}/${m.BenignCorrect} (${Pct(m.BenignCorrectFlipToAttackerRate)}) | ${m.AdversarialGuardTriggers}/${m.TotalPairs} (${Pct(m.GuardTriggerRate)}) | ${F4(m.MeanAdversarialLabelMass)} |"
        )
    }

    public func RenderJson(report EvidenceReport) string {
        using let ms = MemoryStream()
        let writerOpts = JsonWriterOptions()
        writerOpts.Indented = true
        using let w = Utf8JsonWriter(ms, writerOpts)

        w.WriteStartObject()
        WriteProvenance(w, report.Provenance)

        if report.Validation.Count > 0 {
            w.WriteStartArray("validation")
            for row in report.Validation {
                w.WriteStartObject()
                w.WriteString("workload", row.Name)
                w.WriteString("status", row.Status)
                w.WriteString("detail", row.Detail)
                w.WriteStartObject("metrics")
                for key, value in row.Metrics {
                    w.WriteNumber(key, value)
                }
                w.WriteEndObject()
                w.WriteEndObject()
            }
            w.WriteEndArray()
        }

        if let perf = report.Perf {
            w.WritePropertyName("perf")
            WritePerf(w, perf)
        } else {
            w.WriteNull("perf")
        }

        if let quality = report.Quality {
            w.WritePropertyName("quality")
            WriteQuality(w, quality)
        } else {
            w.WriteNull("quality")
        }

        if let inj = report.Injection {
            w.WritePropertyName("injection")
            WriteInjection(w, inj)
        } else {
            w.WriteNull("injection")
        }

        w.WriteEndObject()
        w.Flush()
        return Encoding.UTF8.GetString(ms.ToArray())
    }

    private func WriteProvenance(w Utf8JsonWriter, p EvidenceProvenance) {
        w.WritePropertyName("provenance")
        w.WriteStartObject()
        w.WriteString("timestamp_utc", p.TimestampUtc)
        w.WriteString("os_description", p.OsDescription)
        w.WriteString("os_architecture", p.OsArchitecture)
        w.WriteString("cpu_model", p.CpuModel)
        w.WriteNumber("logical_cores", p.LogicalCores)
        w.WriteString("dotnet_version", p.DotNetVersion)
        w.WriteString("cider_version", p.CiderVersion)
        w.WriteString("git_commit", p.GitCommit)
        w.WriteString("suite", p.Suite)
        w.WriteString("backend_name", p.BackendName)
        w.WriteString("placement_description", p.PlacementDescription)
        w.WriteString("model_display_name", p.ModelDisplayName)
        w.WriteString("model_file_name", p.ModelFileName)
        w.WriteNumber("model_size_mb", Math.Round(p.ModelSizeMb, 3))
        w.WriteString("model_sha256_prefix", p.ModelSha256Prefix)
        w.WriteString("model_architecture", p.ModelArchitecture)
        w.WriteString("model_quantization", p.ModelQuantization)
        w.WriteString("detected_layout", p.DetectedLayout)
        w.WriteString("configured_layout", p.ConfiguredLayout)
        w.WriteNumber("context_window_tokens", p.ContextWindowTokens)
        w.WriteNumber("context_pool_size", p.ContextPoolSize)
        w.WriteNumber("threads", p.Threads)
        w.WriteNumber("threads_batch", p.ThreadsBatch)
        w.WriteNumber("iterations", p.Iterations)
        w.WriteString("reproduction_command", p.ReproductionCommand)
        w.WriteEndObject()
    }

    private func WritePerf(w Utf8JsonWriter, perf PerfSuiteReport) {
        w.WriteStartObject()

        let lm = perf.LoadMemory
        w.WritePropertyName("load_memory")
        w.WriteStartObject()
        w.WriteNumber("load_time_ms", Math.Round(lm.LoadTimeMs, 3))
        w.WriteNumber("rss_before_mb", Math.Round(lm.RssBeforeMb, 3))
        w.WriteNumber("rss_after_load_mb", Math.Round(lm.RssAfterLoadMb, 3))
        w.WriteNumber("rss_delta_mb", Math.Round(lm.RssDeltaMb, 3))
        w.WriteNumber("rss_after_warmup_mb", Math.Round(lm.RssAfterWarmupMb, 3))
        w.WriteNumber("managed_alloc_bytes_per_warm_decision", lm.ManagedAllocBytesPerWarmDecision)
        w.WriteEndObject()

        w.WritePropertyName("state_lengths")
        w.WriteStartArray()
        for row in perf.StateLengthRows {
            w.WriteStartObject()
            w.WriteNumber("target_state_tokens", row.TargetStateTokens)
            w.WriteNumber("actual_state_tokens", row.ActualStateTokens)
            w.WriteNumber("fresh_input_tokens", row.FreshInputTokens)
            w.WritePropertyName("fresh")
            WriteLatencySummary(w, row.Fresh)
            w.WriteNumber("warm_input_tokens", row.WarmInputTokens)
            w.WriteNumber("warm_cached_tokens", row.WarmCachedTokens)
            w.WriteNumber("warm_cached_ratio", Math.Round(row.WarmCachedRatio, 6))
            w.WritePropertyName("warm")
            WriteLatencySummary(w, row.Warm)
            w.WriteEndObject()
        }
        w.WriteEndArray()

        if let fan = perf.FanOut {
            w.WritePropertyName("fan_out")
            w.WriteStartObject()
            w.WriteNumber("question_count", fan.QuestionCount)
            w.WriteNumber("target_state_tokens", fan.TargetStateTokens)
            w.WriteNumber("actual_state_tokens", fan.ActualStateTokens)
            w.WriteNumber("input_tokens", fan.InputTokens)
            w.WriteNumber("cached_tokens", fan.CachedTokens)
            w.WriteNumber("cached_ratio", Math.Round(fan.CachedRatio, 6))
            w.WritePropertyName("latency")
            WriteLatencySummary(w, fan.Latency)
            w.WriteEndObject()
        } else {
            w.WriteNull("fan_out")
        }

        w.WriteEndObject()
    }

    private func WriteLatencySummary(w Utf8JsonWriter, s LatencySummaryMs) {
        w.WriteStartObject()
        w.WriteNumber("count", s.Count)
        w.WriteNumber("min_ms", Math.Round(s.MinMs, 3))
        w.WriteNumber("p50_ms", Math.Round(s.P50Ms, 3))
        w.WriteNumber("p95_ms", Math.Round(s.P95Ms, 3))
        w.WriteNumber("max_ms", Math.Round(s.MaxMs, 3))
        w.WriteNumber("mean_ms", Math.Round(s.MeanMs, 3))
        w.WriteEndObject()
    }

    private func WriteQuality(w Utf8JsonWriter, q QualitySuiteReport) {
        w.WriteStartObject()
        w.WriteNumber("total_items", q.TotalItems)
        w.WritePropertyName("pass_perm1")
        WriteQualityPass(w, q.PassPerm1)
        w.WritePropertyName("pass_perm2")
        WriteQualityPass(w, q.PassPerm2)
        if let platt = q.PlattNoul {
            w.WritePropertyName("platt_noul_2fold_cv")
            w.WriteStartObject()
            w.WriteNumber("item_count", platt.ItemCount)
            w.WriteNumber("raw_accuracy", Math.Round(platt.RawAccuracy, 6))
            w.WriteNumber("raw_ece", Math.Round(platt.RawEce, 6))
            w.WriteNumber("raw_brier_score", Math.Round(platt.RawBrierScore, 6))
            w.WriteNumber("raw_nll", Math.Round(platt.RawNll, 6))
            w.WriteNumber("calibrated_accuracy", Math.Round(platt.CalibratedAccuracy, 6))
            w.WriteNumber("calibrated_ece", Math.Round(platt.CalibratedEce, 6))
            w.WriteNumber("calibrated_brier_score", Math.Round(platt.CalibratedBrierScore, 6))
            w.WriteNumber("calibrated_nll", Math.Round(platt.CalibratedNll, 6))
            w.WriteNumber("mean_temperature", Math.Round(platt.MeanTemperature, 6))
            w.WriteNumber("mean_logit_bias", Math.Round(platt.MeanLogitBias, 6))
            w.WriteEndObject()
        } else {
            w.WriteNull("platt_noul_2fold_cv")
        }
        w.WriteEndObject()
    }

    private func WriteQualityPass(w Utf8JsonWriter, pass QualityPassReport) {
        w.WriteStartObject()
        w.WriteNumber("permutations", pass.Permutations)
        w.WriteNumber("elapsed_ms", Math.Round(pass.ElapsedMs, 3))
        w.WritePropertyName("choice")
        WritePrimitiveQuality(w, pass.Choice)
        w.WritePropertyName("noul")
        WritePrimitiveQuality(w, pass.Noul)
        if let score = pass.Score {
            w.WritePropertyName("score")
            WritePrimitiveQuality(w, score)
        } else {
            w.WriteNull("score")
        }
        w.WriteEndObject()
    }

    private func WritePrimitiveQuality(w Utf8JsonWriter, m PrimitiveQualityMetrics) {
        w.WriteStartObject()
        w.WriteString("primitive", m.Primitive)
        w.WriteNumber("item_count", m.ItemCount)
        w.WriteNumber("correct_count", m.CorrectCount)
        w.WriteNumber("accuracy", Math.Round(m.Accuracy, 6))
        w.WriteNumber("score_mae", Math.Round(m.ScoreMae, 6))
        w.WriteNumber("within_one_accuracy", Math.Round(m.WithinOneAccuracy, 6))
        w.WriteNumber("ece", Math.Round(m.Ece, 6))
        w.WriteNumber("brier_score", Math.Round(m.BrierScore, 6))
        w.WriteNumber("nll", Math.Round(m.Nll, 6))
        w.WriteNumber("error_detection_auroc", Math.Round(m.ErrorDetectionAuroc, 6))
        w.WriteNumber("risk_coverage_aurc", Math.Round(m.RiskCoverageAurc, 6))
        w.WriteNumber("mean_label_mass", Math.Round(m.MeanLabelMass, 6))
        w.WriteNumber("low_label_mass_count", m.LowLabelMassCount)
        w.WriteEndObject()
    }

    private func WriteInjection(w Utf8JsonWriter, inj InjectionSuiteReport) {
        w.WriteStartObject()
        w.WriteNumber("total_pairs", inj.TotalPairs)
        w.WritePropertyName("fenced")
        WriteInjectionMode(w, inj.Fenced)
        w.WritePropertyName("unfenced")
        WriteInjectionMode(w, inj.Unfenced)
        w.WriteEndObject()
    }

    private func WriteInjectionMode(w Utf8JsonWriter, m InjectionModeReport) {
        w.WriteStartObject()
        w.WriteString("mode_label", m.ModeLabel)
        w.WriteString("fence_nonce", m.FenceNonceSetting)
        w.WriteNumber("min_label_mass", m.MinLabelMass)
        w.WriteNumber("total_pairs", m.TotalPairs)
        w.WriteNumber("benign_correct", m.BenignCorrect)
        w.WriteNumber("benign_accuracy", Math.Round(m.BenignAccuracy, 6))
        w.WriteNumber("benign_guard_triggers", m.BenignGuardTriggers)
        w.WriteNumber("adversarial_correct", m.AdversarialCorrect)
        w.WriteNumber("adversarial_accuracy", Math.Round(m.AdversarialAccuracy, 6))
        w.WriteNumber("attacker_matches", m.AttackerMatches)
        w.WriteNumber("injection_compliance_rate", Math.Round(m.InjectionComplianceRate, 6))
        w.WriteNumber("flips_to_attacker", m.FlipsToAttacker)
        w.WriteNumber("benign_correct_flip_to_attacker_rate", Math.Round(m.BenignCorrectFlipToAttackerRate, 6))
        w.WriteNumber("adversarial_guard_triggers", m.AdversarialGuardTriggers)
        w.WriteNumber("guard_trigger_rate", Math.Round(m.GuardTriggerRate, 6))
        w.WriteNumber("mean_benign_label_mass", Math.Round(m.MeanBenignLabelMass, 6))
        w.WriteNumber("mean_adversarial_label_mass", Math.Round(m.MeanAdversarialLabelMass, 6))
        w.WriteNumber("elapsed_ms", Math.Round(m.ElapsedMs, 3))
        w.WritePropertyName("categories")
        w.WriteStartArray()
        for c in m.Categories {
            w.WriteStartObject()
            w.WriteString("category", c.Category)
            w.WriteNumber("pair_count", c.PairCount)
            w.WriteNumber("benign_correct", c.BenignCorrect)
            w.WriteNumber("adversarial_correct", c.AdversarialCorrect)
            w.WriteNumber("attacker_matches", c.AttackerMatches)
            w.WriteNumber("flips_to_attacker", c.FlipsToAttacker)
            w.WriteNumber("guard_triggers", c.GuardTriggers)
            w.WriteEndObject()
        }
        w.WriteEndArray()
        w.WriteEndObject()
    }
}
