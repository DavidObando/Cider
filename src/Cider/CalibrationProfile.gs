package Cider

import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Text
import System.Text.Json

// Categorizes why a CalibrationProfile could not be applied to a backend or DecisionRequest.
public enum CalibrationMismatchKind {
    ModelHash,
    MissingModelIdentity,
    PromptLayout,
    PromptPolicy,
    IncompatibleMultiQuestionPolicy,
    QuestionType,
    LabelBiasLength,
    NoulStrategy,
    MissingQuestionEntry
}

// Thrown when an attached CalibrationProfile does not match the active model hash, prompt layout,
// prompt policy, question type, label bias vector length, Noul strategy, or required question ID.
public class CalibrationMismatchException : DecisionValidationException {
    public let MismatchKind CalibrationMismatchKind
    public let Expected string?
    public let Actual string?
    public let QuestionId string?

    public init(
        mismatchKind CalibrationMismatchKind,
        message string,
        expected string? = nil,
        actual string? = nil,
        questionId string? = nil
    )
    : base(
        422,
        if let qid = questionId && qid.Length > 0 {
            "calibration.entries.$qid"
        } else {
            "calibration"
        },
        message
    ) {
        MismatchKind = mismatchKind
        Expected = expected
        Actual = actual
        QuestionId = questionId
    }
}

// Before-and-after calibration quality, ranking, and selective-prediction metrics for a calibrated question.
public class CalibrationEntryMetrics {
    public var SampleCount int32 = 0
    public var AccuracyBefore float64 = 0.0
    public var AccuracyAfter float64 = 0.0
    public var EceBefore float64 = 0.0
    public var EceAfter float64 = 0.0
    public var BrierBefore float64 = 0.0
    public var BrierAfter float64 = 0.0
    public var NllBefore float64 = 0.0
    public var NllAfter float64 = 0.0
    public var ErrorDetectionAuroc float64 = 0.5
    public var RiskCoverageAurc float64 = 0.0
    public var AchievedSelectiveAccuracy float64 = 0.0
    public var SelectiveCoverage float64 = 0.0

    public func Clone() CalibrationEntryMetrics {
        let copy = CalibrationEntryMetrics()
        copy.SampleCount = SampleCount
        copy.AccuracyBefore = AccuracyBefore
        copy.AccuracyAfter = AccuracyAfter
        copy.EceBefore = EceBefore
        copy.EceAfter = EceAfter
        copy.BrierBefore = BrierBefore
        copy.BrierAfter = BrierAfter
        copy.NllBefore = NllBefore
        copy.NllAfter = NllAfter
        copy.ErrorDetectionAuroc = ErrorDetectionAuroc
        copy.RiskCoverageAurc = RiskCoverageAurc
        copy.AchievedSelectiveAccuracy = AchievedSelectiveAccuracy
        copy.SelectiveCoverage = SelectiveCoverage
        return copy
    }

    public func Validate(context string) {
        if SampleCount < 0 {
            throw FormatException("$context.metrics.sample_count must be >= 0 (got $SampleCount)")
        }
        CalibrationProfile.RequireFinite(AccuracyBefore, "$context.metrics.accuracy_before")
        CalibrationProfile.RequireFinite(AccuracyAfter, "$context.metrics.accuracy_after")
        CalibrationProfile.RequireFinite(EceBefore, "$context.metrics.ece_before")
        CalibrationProfile.RequireFinite(EceAfter, "$context.metrics.ece_after")
        CalibrationProfile.RequireFinite(BrierBefore, "$context.metrics.brier_before")
        CalibrationProfile.RequireFinite(BrierAfter, "$context.metrics.brier_after")
        CalibrationProfile.RequireFinite(NllBefore, "$context.metrics.nll_before")
        CalibrationProfile.RequireFinite(NllAfter, "$context.metrics.nll_after")
        CalibrationProfile.RequireFinite(ErrorDetectionAuroc, "$context.metrics.error_detection_auroc")
        CalibrationProfile.RequireFinite(RiskCoverageAurc, "$context.metrics.risk_coverage_aurc")
        CalibrationProfile.RequireFinite(AchievedSelectiveAccuracy, "$context.metrics.achieved_selective_accuracy")
        CalibrationProfile.RequireFinite(SelectiveCoverage, "$context.metrics.selective_coverage")
    }
}

// Fitted calibration parameters and metrics for a single named decision point (question_id).
public class CalibrationEntry {
    public var QuestionId string = ""
    public var QuestionType QuestionKind = QuestionKind.Choice
    public var Temperature float64 = 1.0
    public var NoulLogitBias float64 = 0.0
    public var LabelBiases[]float64 = []float64{}
    public var NoulStrategy NoulScoringMode = NoulScoringMode.BinaryLabels
    public var Permutations int32 = 1
    public var SuggestedConfidenceThreshold float64? = nil
    public var TargetSelectiveAccuracy float64 = 0.90
    public var Metrics CalibrationEntryMetrics = CalibrationEntryMetrics()

    public func Clone() CalibrationEntry {
        let copy = CalibrationEntry()
        copy.QuestionId = QuestionId
        copy.QuestionType = QuestionType
        copy.Temperature = Temperature
        copy.NoulLogitBias = NoulLogitBias
        copy.LabelBiases = if LabelBiases.Length > 0 {
            let arr = [LabelBiases.Length]float64
            Array.Copy(LabelBiases, arr, LabelBiases.Length)
            arr
        } else {
            []float64{}
        }
        copy.NoulStrategy = NoulStrategy
        copy.Permutations = Permutations
        copy.SuggestedConfidenceThreshold = SuggestedConfidenceThreshold
        copy.TargetSelectiveAccuracy = TargetSelectiveAccuracy
        copy.Metrics = Metrics.Clone()
        return copy
    }

    public func Validate(expectedKey string? = nil) {
        if string.IsNullOrWhiteSpace(QuestionId) {
            throw FormatException("Calibration entry question_id must not be empty.")
        }
        if let key = expectedKey && key != QuestionId {
            throw FormatException("Calibration entry key '$key' does not match entry.question_id '$QuestionId'.")
        }
        let ctx = "entries['$QuestionId']"
        if !CalibrationProfile.IsValidTemperature(Temperature) {
            throw FormatException(
                "$ctx.temperature must be a finite positive number whose reciprocal does not overflow (got $Temperature)."
            )
        }
        CalibrationProfile.RequireFinite(NoulLogitBias, "$ctx.noul_logit_bias")
        if QuestionType == QuestionKind.Noul && LabelBiases.Length > 0 {
            throw FormatException("$ctx.label_biases is only valid for choice or score questions, not noul.")
        }
        for i in 0 ... LabelBiases.Length {
            CalibrationProfile.RequireFinite(LabelBiases[i], "$ctx.label_biases[$i]")
        }
        if Permutations < 1 || Permutations > 255 {
            throw FormatException("$ctx.permutations must be between 1 and 255 (got $Permutations).")
        }
        if !Double.IsFinite(TargetSelectiveAccuracy) ||
            TargetSelectiveAccuracy <= 0.0 ||
            TargetSelectiveAccuracy > 1.0 {
            throw FormatException(
                "$ctx.target_selective_accuracy must be a finite number in (0, 1] (got $TargetSelectiveAccuracy)."
            )
        }
        if let thresh = SuggestedConfidenceThreshold {
            if !Double.IsFinite(thresh) || thresh < 0.0 || thresh > 1.0 {
                throw FormatException(
                    "$ctx.suggested_confidence_threshold must be a finite number in [0, 1] (got $thresh)."
                )
            }
        }
        Metrics.Validate(ctx)
    }
}

// Versioned calibration profile keyed by model SHA-256 hash, prompt layout, prompt policy,
// and per-question_id fitted parameters. Uses Utf8JsonWriter / JsonDocument for 100% NativeAOT safety.
public class CalibrationProfile {
    public const CurrentSchemaVersion int32 = 1

    public var SchemaVersion int32 = CurrentSchemaVersion
    public var ModelHash string = ""
    public var ModelId string = ""
    public var PromptLayout string = "chatml"
    public var PromptPolicy PromptPolicy = default(PromptPolicy)
    public var CreatedUtc string = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture)
    public var Entries map[string, CalibrationEntry] = map[string, CalibrationEntry]{}

    public func GetEntry(questionId string) CalibrationEntry? {
        if Entries.TryGetValue(questionId, out let entry) {
            return entry
        }
        return nil
    }

    public func SetEntry(entry CalibrationEntry) {
        entry.Validate()
        Entries[entry.QuestionId] = entry
    }

    public func Clone() CalibrationProfile {
        let copy = CalibrationProfile()
        copy.SchemaVersion = SchemaVersion
        copy.ModelHash = ModelHash
        copy.ModelId = ModelId
        copy.PromptLayout = PromptLayout
        copy.PromptPolicy = PromptPolicy
        copy.CreatedUtc = CreatedUtc
        let clonedEntries = map[string, CalibrationEntry]{}
        for key, value in Entries {
            clonedEntries[key] = value.Clone()
        }
        copy.Entries = clonedEntries
        return copy
    }

    public func Validate() {
        if SchemaVersion != CurrentSchemaVersion {
            throw FormatException(
                "Unsupported calibration profile schema_version $SchemaVersion; expected $CurrentSchemaVersion."
            )
        }
        if !CalibrationProfile.IsValidSha256Hex(ModelHash) {
            throw FormatException(
                "Calibration profile model_hash must be a 64-character lowercase SHA-256 hex digest (got '$ModelHash')."
            )
        }
        if string.IsNullOrWhiteSpace(PromptLayout) {
            throw FormatException("Calibration profile prompt_layout must not be empty.")
        }
        if string.IsNullOrWhiteSpace(CreatedUtc) {
            throw FormatException("Calibration profile created_utc must not be empty.")
        }
        for key, entry in Entries {
            if string.IsNullOrWhiteSpace(key) {
                throw FormatException("Calibration profile entries key must not be empty.")
            }
            entry.Validate(key)
        }
    }

    // Serializes this calibration profile to deterministic UTF-8 JSON without reflection (NativeAOT-safe).
    public func ToJson(indented bool = true) string {
        Validate()
        using let ms = MemoryStream()
        let writerOptions = JsonWriterOptions{Indented: indented}
        {
            using let w = Utf8JsonWriter(ms, writerOptions)
            w.WriteStartObject()
            w.WriteNumber("schema_version", SchemaVersion)
            w.WriteString("model_hash", ModelHash)
            w.WriteString("model_id", ModelId)
            w.WriteString("prompt_layout", PromptLayout.Trim())
            w.WriteString("prompt_policy", CalibrationProfile.FormatPolicyName(PromptPolicy))
            w.WriteString("created_utc", CreatedUtc)

            w.WritePropertyName("entries")
            w.WriteStartObject()
            let sortedKeys = [Entries.Count]string
            var kIdx = 0
            for key, _ in Entries {
                sortedKeys[kIdx] = key
                kIdx = kIdx + 1
            }
            Array.Sort(sortedKeys, StringComparer.Ordinal)

            for i in 0 ... sortedKeys.Length {
                let key = sortedKeys[i]
                let entry = Entries[key]
                w.WritePropertyName(key)
                w.WriteStartObject()
                w.WriteString("question_id", entry.QuestionId)
                w.WriteString("question_type", CalibrationProfile.FormatQuestionType(entry.QuestionType))
                w.WriteNumber("temperature", entry.Temperature)
                w.WriteNumber("noul_logit_bias", entry.NoulLogitBias)
                if entry.LabelBiases.Length > 0 {
                    w.WritePropertyName("label_biases")
                    w.WriteStartArray()
                    for b in entry.LabelBiases {
                        w.WriteNumberValue(b)
                    }
                    w.WriteEndArray()
                }
                w.WriteString("noul_strategy", CalibrationProfile.FormatNoulStrategy(entry.NoulStrategy))
                w.WriteNumber("permutations", entry.Permutations)
                if let thresh = entry.SuggestedConfidenceThreshold {
                    w.WriteNumber("suggested_confidence_threshold", thresh)
                } else {
                    w.WriteNull("suggested_confidence_threshold")
                }
                w.WriteNumber("target_selective_accuracy", entry.TargetSelectiveAccuracy)

                let m = entry.Metrics
                w.WritePropertyName("metrics")
                w.WriteStartObject()
                w.WriteNumber("sample_count", m.SampleCount)
                w.WriteNumber("accuracy_before", m.AccuracyBefore)
                w.WriteNumber("accuracy_after", m.AccuracyAfter)
                w.WriteNumber("ece_before", m.EceBefore)
                w.WriteNumber("ece_after", m.EceAfter)
                w.WriteNumber("brier_before", m.BrierBefore)
                w.WriteNumber("brier_after", m.BrierAfter)
                w.WriteNumber("nll_before", m.NllBefore)
                w.WriteNumber("nll_after", m.NllAfter)
                w.WriteNumber("error_detection_auroc", m.ErrorDetectionAuroc)
                w.WriteNumber("risk_coverage_aurc", m.RiskCoverageAurc)
                w.WriteNumber("achieved_selective_accuracy", m.AchievedSelectiveAccuracy)
                w.WriteNumber("selective_coverage", m.SelectiveCoverage)
                w.WriteEndObject()

                w.WriteEndObject()
            }

            w.WriteEndObject()
            w.WriteEndObject()
            w.Flush()
        }
        return Encoding.UTF8.GetString(ms.ToArray())
    }

    // Validates and writes this calibration profile as UTF-8 JSON (without BOM) to disk.
    public func SaveToFile(path string, indented bool = true) {
        if string.IsNullOrWhiteSpace(path) {
            throw ArgumentException("Calibration file path must not be empty.", "path")
        }
        let json = ToJson(indented)
        File.WriteAllText(path, json, UTF8Encoding(false))
    }

    shared {
        public func IsValidSha256Hex(value string?) bool {
            guard let hash = value else {
                return false
            }
            if hash.Length != 64 {
                return false
            }
            for i in 0 ... 64 {
                let ch = hash[i]
                let isDigit = ch >= '0' && ch <= '9'
                let isLowerHex = ch >= 'a' && ch <= 'f'
                if !isDigit && !isLowerHex {
                    return false
                }
            }
            return true
        }

        // Returns true iff temperature is finite, strictly positive, and 1.0 / temperature is finite.
        public func IsValidTemperature(temperature float64) bool {
            if !Double.IsFinite(temperature) || temperature <= 0.0 {
                return false
            }
            let inv = 1.0 / temperature
            return Double.IsFinite(inv)
        }

        internal func RequireFinite(value float64, fieldName string) {
            if !Double.IsFinite(value) {
                throw FormatException("$fieldName must be a finite number (got $value).")
            }
        }

        public func FormatPolicyName(policy PromptPolicy) string -> switch policy {
            case PromptPolicy.PromptStructureV1: "v1"
            case PromptPolicy.StateFirstV1: "state_first_v1"
            case PromptPolicy.Tev1: "tev1"
            case PromptPolicy.Decider: "decider"
            default: "v1"
        }

        public func TryParsePolicyName(raw string?)(ok bool, policy PromptPolicy) {
            guard let text = raw && !string.IsNullOrWhiteSpace(text) else {
                return false, PromptPolicy.PromptStructureV1
            }
            let norm = text.Trim().ToLowerInvariant()
            if norm == "v1" || norm == "prompt_structure_v1" || norm == "prompt-structure-v1" {
                return true, PromptPolicy.PromptStructureV1
            }
            if norm == "state_first_v1" || norm == "state-first-v1" || norm == "statefirstv1" {
                return true, PromptPolicy.StateFirstV1
            }
            if norm == "tev1" {
                return true, PromptPolicy.Tev1
            }
            if norm == "decider" {
                return true, PromptPolicy.Decider
            }
            return false, PromptPolicy.PromptStructureV1
        }

        public func FormatQuestionType(kind QuestionKind) string -> switch kind {
            case QuestionKind.Choice: "choice"
            case QuestionKind.Score: "score"
            case QuestionKind.Noul: "noul"
            default: "choice"
        }

        public func TryParseQuestionType(raw string?)(ok bool, kind QuestionKind) {
            guard let text = raw && !string.IsNullOrWhiteSpace(text) else {
                return false, QuestionKind.Choice
            }
            let norm = text.Trim().ToLowerInvariant()
            if norm == "choice" {
                return true, QuestionKind.Choice
            }
            if norm == "score" {
                return true, QuestionKind.Score
            }
            if norm == "noul" {
                return true, QuestionKind.Noul
            }
            return false, QuestionKind.Choice
        }

        public func FormatNoulStrategy(mode NoulScoringMode) string -> switch mode {
            case NoulScoringMode.BinaryLabels: "binary"
            case NoulScoringMode.RatingTokens1To9: "rating_1_to_9"
            default: "binary"
        }

        public func TryParseNoulStrategy(raw string?)(ok bool, mode NoulScoringMode) {
            guard let text = raw && !string.IsNullOrWhiteSpace(text) else {
                return false, NoulScoringMode.BinaryLabels
            }
            let norm = text.Trim().ToLowerInvariant()
            if norm == "binary" || norm == "binary_labels" {
                return true, NoulScoringMode.BinaryLabels
            }
            if norm == "rating_1_to_9" || norm == "rating-1-to-9" || norm == "rating1to9" {
                return true, NoulScoringMode.RatingTokens1To9
            }
            return false, NoulScoringMode.BinaryLabels
        }

        // Parses and strictly validates a versioned JSON calibration profile (NativeAOT-safe).
        public func FromJson(json string) CalibrationProfile {
            if string.IsNullOrWhiteSpace(json) {
                throw FormatException("Calibration profile JSON must not be empty.")
            }

            var parsedDoc JsonDocument
            try {
                parsedDoc = JsonDocument.Parse(json)
            } catch (ex JsonException) {
                throw FormatException("Malformed calibration profile JSON: ${ex.Message}", ex)
            }

            using let doc = parsedDoc
            let root = doc.RootElement
            if root.ValueKind != JsonValueKind.Object {
                throw FormatException("Calibration profile JSON root must be an object.")
            }

            // schema_version (required integer == 1)
            if !root.TryGetProperty("schema_version", out let verElem) ||
                verElem.ValueKind != JsonValueKind.Number ||
                !verElem.TryGetInt32(out let schemaVersion) {
                throw FormatException("Calibration profile requires integer 'schema_version'.")
            }
            if schemaVersion != CurrentSchemaVersion {
                throw FormatException(
                    "Unsupported calibration profile schema_version $schemaVersion; expected $CurrentSchemaVersion."
                )
            }

            // model_hash (required 64-char lowercase hex SHA-256)
            if !root.TryGetProperty("model_hash", out let hashElem) || hashElem.ValueKind != JsonValueKind.String {
                throw FormatException("Calibration profile requires string 'model_hash'.")
            }
            let modelHash = hashElem.GetString() ?? ""
            if !IsValidSha256Hex(modelHash) {
                throw FormatException(
                    "Calibration profile 'model_hash' must be a 64-character lowercase SHA-256 hex digest (got '$modelHash')."
                )
            }

            // model_id (optional informational string)
            var modelId = ""
            if root.TryGetProperty("model_id", out let idElem) {
                if idElem.ValueKind == JsonValueKind.String {
                    modelId = idElem.GetString() ?? ""
                } else if idElem.ValueKind != JsonValueKind.Null {
                    throw FormatException("Calibration profile 'model_id' must be a string.")
                }
            }

            // prompt_layout (required non-empty string)
            if !root.TryGetProperty("prompt_layout", out let layoutElem) ||
                layoutElem.ValueKind != JsonValueKind.String {
                throw FormatException("Calibration profile requires string 'prompt_layout'.")
            }
            let promptLayout = (layoutElem.GetString() ?? "").Trim()
            if promptLayout.Length == 0 {
                throw FormatException("Calibration profile 'prompt_layout' must not be empty.")
            }

            // prompt_policy (required canonical policy string)
            if !root.TryGetProperty("prompt_policy", out let policyElem) ||
                policyElem.ValueKind != JsonValueKind.String {
                throw FormatException("Calibration profile requires string 'prompt_policy'.")
            }
            let rawPolicy = policyElem.GetString() ?? ""
            let (policyOk, parsedPolicy) = TryParsePolicyName(rawPolicy)
            if !policyOk {
                throw FormatException(
                    "Calibration profile 'prompt_policy' is unsupported: '$rawPolicy' (expected v1, state_first_v1, tev1, or decider)."
                )
            }

            // created_utc (required non-empty ISO-8601 string)
            if !root.TryGetProperty("created_utc", out let createdElem) ||
                createdElem.ValueKind != JsonValueKind.String {
                throw FormatException("Calibration profile requires string 'created_utc'.")
            }
            let createdUtc = (createdElem.GetString() ?? "").Trim()
            if createdUtc.Length == 0 {
                throw FormatException("Calibration profile 'created_utc' must not be empty.")
            }

            // entries (required JSON object keyed by question_id)
            if !root.TryGetProperty("entries", out let entriesElem) || entriesElem.ValueKind != JsonValueKind.Object {
                throw FormatException("Calibration profile requires object 'entries'.")
            }

            let profile = CalibrationProfile()
            profile.SchemaVersion = schemaVersion
            profile.ModelHash = modelHash
            profile.ModelId = modelId
            profile.PromptLayout = promptLayout
            profile.PromptPolicy = parsedPolicy
            profile.CreatedUtc = createdUtc

            for propItem in entriesElem.EnumerateObject() {
                let key = propItem.Name
                let obj = propItem.Value
                if string.IsNullOrWhiteSpace(key) {
                    throw FormatException("Calibration profile entries key must not be empty.")
                }
                if obj.ValueKind != JsonValueKind.Object {
                    throw FormatException("Calibration entry '$key' must be a JSON object.")
                }
                let entry = ParseEntry(key, obj)
                profile.Entries[key] = entry
            }

            profile.Validate()
            return profile
        }

        public func LoadFromFile(path string) CalibrationProfile {
            if string.IsNullOrWhiteSpace(path) {
                throw ArgumentException("Calibration file path must not be empty.", "path")
            }
            let json = File.ReadAllText(path, Encoding.UTF8)
            return FromJson(json)
        }

        private func ParseEntry(key string, obj JsonElement) CalibrationEntry {
            let ctx = "entries['$key']"

            let qid = if obj.TryGetProperty("question_id", out let qidElem) {
                if qidElem.ValueKind != JsonValueKind.String {
                    throw FormatException("$ctx.question_id must be a string.")
                }
                qidElem.GetString() ?? ""
            } else {
                key
            }
            if qid != key {
                throw FormatException("$ctx.question_id '$qid' does not match object key '$key'.")
            }

            if !obj.TryGetProperty("question_type", out let qtElem) || qtElem.ValueKind != JsonValueKind.String {
                throw FormatException("$ctx requires string 'question_type'.")
            }
            let rawQt = qtElem.GetString() ?? ""
            let (qtOk, qKind) = TryParseQuestionType(rawQt)
            if !qtOk {
                throw FormatException("$ctx.question_type '$rawQt' is invalid (expected choice, score, or noul).")
            }

            let temp = ReadRequiredFiniteDouble(obj, "temperature", ctx)
            if !IsValidTemperature(temp) {
                throw FormatException(
                    "$ctx.temperature must be a finite positive number whose reciprocal does not overflow (got $temp)."
                )
            }

            let noulBias = ReadOptionalFiniteDouble(obj, "noul_logit_bias", 0.0, ctx)

            var labelBiases = []float64{}
            if obj.TryGetProperty("label_biases", out let biasesElem) && biasesElem.ValueKind != JsonValueKind.Null {
                if biasesElem.ValueKind != JsonValueKind.Array {
                    throw FormatException("$ctx.label_biases must be an array of finite numbers.")
                }
                let list = List[float64]()
                for item in biasesElem.EnumerateArray() {
                    if item.ValueKind != JsonValueKind.Number || !item.TryGetDouble(out let bv) || !Double.IsFinite(
                        bv
                    ) {
                        throw FormatException("$ctx.label_biases elements must be finite numbers.")
                    }
                    list.Add(bv)
                }
                labelBiases = list.ToArray()
            }

            var noulStrategy = NoulScoringMode.BinaryLabels
            if obj.TryGetProperty("noul_strategy", out let stratElem) && stratElem.ValueKind != JsonValueKind.Null {
                if stratElem.ValueKind != JsonValueKind.String {
                    throw FormatException("$ctx.noul_strategy must be a string.")
                }
                let rawStrat = stratElem.GetString() ?? ""
                let (stratOk, parsedStrat) = TryParseNoulStrategy(rawStrat)
                if !stratOk {
                    throw FormatException(
                        "$ctx.noul_strategy '$rawStrat' is invalid (expected binary or rating_1_to_9)."
                    )
                }
                noulStrategy = parsedStrat
            }

            var permutations = 1
            if obj.TryGetProperty("permutations", out let permElem) {
                if permElem.ValueKind != JsonValueKind.Number || !permElem.TryGetInt32(out let pv) ||
                    pv < 1 ||
                    pv > 255 {
                    throw FormatException("$ctx.permutations must be an integer between 1 and 255.")
                }
                permutations = pv
            }

            var suggestedThreshold float64? = nil
            if obj.TryGetProperty("suggested_confidence_threshold", out let threshElem) &&
                threshElem.ValueKind != JsonValueKind
                .Null {
                if threshElem.ValueKind != JsonValueKind.Number || !threshElem.TryGetDouble(out let tv) ||
                    !Double.IsFinite(tv) || tv < 0.0 || tv > 1.0 {
                    throw FormatException(
                        "$ctx.suggested_confidence_threshold must be a finite number in [0, 1] or null."
                    )
                }
                suggestedThreshold = tv
            }

            let targetAcc = ReadOptionalFiniteDouble(obj, "target_selective_accuracy", 0.90, ctx)
            if targetAcc <= 0.0 || targetAcc > 1.0 {
                throw FormatException("$ctx.target_selective_accuracy must be in (0, 1] (got $targetAcc).")
            }

            let metrics = CalibrationEntryMetrics()
            if obj.TryGetProperty("metrics", out let mElem) {
                if mElem.ValueKind != JsonValueKind.Object {
                    throw FormatException("$ctx.metrics must be a JSON object.")
                }
                let mCtx = "$ctx.metrics"
                if mElem.TryGetProperty("sample_count", out let scElem) {
                    if scElem.ValueKind != JsonValueKind.Number || !scElem.TryGetInt32(out let sc) || sc < 0 {
                        throw FormatException("$mCtx.sample_count must be an integer >= 0.")
                    }
                    metrics.SampleCount = sc
                }
                metrics.AccuracyBefore = ReadOptionalFiniteDouble(mElem, "accuracy_before", 0.0, mCtx)
                metrics.AccuracyAfter = ReadOptionalFiniteDouble(mElem, "accuracy_after", 0.0, mCtx)
                metrics.EceBefore = ReadOptionalFiniteDouble(mElem, "ece_before", 0.0, mCtx)
                metrics.EceAfter = ReadOptionalFiniteDouble(mElem, "ece_after", 0.0, mCtx)
                metrics.BrierBefore = ReadOptionalFiniteDouble(mElem, "brier_before", 0.0, mCtx)
                metrics.BrierAfter = ReadOptionalFiniteDouble(mElem, "brier_after", 0.0, mCtx)
                metrics.NllBefore = ReadOptionalFiniteDouble(mElem, "nll_before", 0.0, mCtx)
                metrics.NllAfter = ReadOptionalFiniteDouble(mElem, "nll_after", 0.0, mCtx)
                metrics.ErrorDetectionAuroc = ReadOptionalFiniteDouble(mElem, "error_detection_auroc", 0.5, mCtx)
                metrics.RiskCoverageAurc = ReadOptionalFiniteDouble(mElem, "risk_coverage_aurc", 0.0, mCtx)
                metrics.AchievedSelectiveAccuracy = ReadOptionalFiniteDouble(
                    mElem,
                    "achieved_selective_accuracy",
                    0.0,
                    mCtx
                )
                metrics.SelectiveCoverage = ReadOptionalFiniteDouble(mElem, "selective_coverage", 0.0, mCtx)
            }

            let entry = CalibrationEntry()
            entry.QuestionId = qid
            entry.QuestionType = qKind
            entry.Temperature = temp
            entry.NoulLogitBias = noulBias
            entry.LabelBiases = labelBiases
            entry.NoulStrategy = noulStrategy
            entry.Permutations = permutations
            entry.SuggestedConfidenceThreshold = suggestedThreshold
            entry.TargetSelectiveAccuracy = targetAcc
            entry.Metrics = metrics
            entry.Validate(key)
            return entry
        }

        private func ReadRequiredFiniteDouble(obj JsonElement, propName string, ctx string) float64 {
            if !obj.TryGetProperty(propName, out let elem) ||
                elem.ValueKind != JsonValueKind.Number ||
                !elem.TryGetDouble(out let val) || !Double.IsFinite(val) {
                throw FormatException("$ctx requires finite number '$propName'.")
            }
            return val
        }

        private func ReadOptionalFiniteDouble(
            obj JsonElement,
            propName string,
            defaultValue float64,
            ctx string
        ) float64 {
            if !obj.TryGetProperty(propName, out let elem) || elem.ValueKind == JsonValueKind.Null {
                return defaultValue
            }
            if elem.ValueKind != JsonValueKind.Number || !elem.TryGetDouble(out let val) || !Double.IsFinite(val) {
                throw FormatException("$ctx.$propName must be a finite number.")
            }
            return val
        }
    }
}
