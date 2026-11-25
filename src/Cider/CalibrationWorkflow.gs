package Cider

import System
import System.Collections.Generic
import System.Globalization
import System.Threading
import System.Threading.Tasks

// Single labeled calibration example targeting a specific named decision point (QuestionId).
public class CalibrationExample {
    public var QuestionId string = ""
    public var State StateValue = StateValue.FromText("")
    public var Question Question = Question()
    public var ExpectedChoiceKey string? = nil
    public var ExpectedScoreIndex int32? = nil
    public var ExpectedNoul bool? = nil

    shared {
        public func Choice(
            questionId string,
            state StateValue,
            question Question,
            expectedChoiceKey string
        ) CalibrationExample {
            let ex = CalibrationExample()
            ex.QuestionId = questionId
            ex.State = state
            ex.Question = question
            ex.ExpectedChoiceKey = expectedChoiceKey
            return ex
        }

        public func Choice(
            questionId string,
            stateText string,
            question Question,
            expectedChoiceKey string
        ) CalibrationExample -> Choice(questionId, StateValue.FromText(stateText), question, expectedChoiceKey)

        public func Score(
            questionId string,
            state StateValue,
            question Question,
            expectedScoreIndex int32
        ) CalibrationExample {
            let ex = CalibrationExample()
            ex.QuestionId = questionId
            ex.State = state
            ex.Question = question
            ex.ExpectedScoreIndex = expectedScoreIndex
            return ex
        }

        public func Score(
            questionId string,
            stateText string,
            question Question,
            expectedScoreIndex int32
        ) CalibrationExample -> Score(questionId, StateValue.FromText(stateText), question, expectedScoreIndex)

        public func Noul(questionId string, state StateValue, question Question, expectedNoul bool) CalibrationExample {
            let ex = CalibrationExample()
            ex.QuestionId = questionId
            ex.State = state
            ex.Question = question
            ex.ExpectedNoul = expectedNoul
            return ex
        }

        public func Noul(
            questionId string,
            stateText string,
            question Question,
            expectedNoul bool
        ) CalibrationExample -> Noul(questionId, StateValue.FromText(stateText), question, expectedNoul)
    }
}

// Options controlling calibration fitting, parameter estimation, and selective-accuracy threshold selection.
public class CalibrationFitOptions {
    // Lower temperature floor enforced by DecisionMath.FitTemperature / FitPlattScaling and permuted fitters.
    public const MinAllowedTemperature float64 = 1e-4

    public var TargetSelectiveAccuracy float64 = 0.90
    public var MinSelectiveCoverage float64 = 0.0
    public var FitLabelBiases bool = false
    public var FitNoulBias bool = true
    public var Permutations int32 = 1
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
    public var Layout PromptLayout? = nil
    public var NoulStrategy NoulScoringMode = NoulScoringMode.BinaryLabels
    public var ModelHash string? = nil
    public var ModelId string? = nil
    public var FenceNonce string? = nil
    public var StateTruncation StateTruncationPolicy = StateTruncationPolicy.Reject
    public var StateTruncationHeadRatio float64 = 0.5
    public var MaxContextTokens int32? = nil
    public var MinTemperature float64 = 0.05
    public var MaxTemperature float64 = 5.0
    public var MaxAbsNoulBias float64 = 4.0
    public var GridSteps int32 = 100
    public var PlattGridSteps int32 = 40
    public var EceBins int32 = 10

    public func Validate() {
        if !Double.IsFinite(TargetSelectiveAccuracy) ||
            TargetSelectiveAccuracy <= 0.0 ||
            TargetSelectiveAccuracy > 1.0 {
            throw ArgumentOutOfRangeException(
                "TargetSelectiveAccuracy",
                TargetSelectiveAccuracy,
                "TargetSelectiveAccuracy must be in (0, 1]."
            )
        }
        if !Double.IsFinite(MinSelectiveCoverage) || MinSelectiveCoverage < 0.0 || MinSelectiveCoverage > 1.0 {
            throw ArgumentOutOfRangeException(
                "MinSelectiveCoverage",
                MinSelectiveCoverage,
                "MinSelectiveCoverage must be in [0, 1]."
            )
        }
        if Permutations < 1 || Permutations > 255 {
            throw ArgumentOutOfRangeException("Permutations", Permutations, "Permutations must be in [1, 255].")
        }
        if !CalibrationProfile.IsValidTemperature(MinTemperature) || MinTemperature < MinAllowedTemperature {
            throw ArgumentOutOfRangeException(
                "MinTemperature",
                MinTemperature,
                "MinTemperature must be finite and >= $MinAllowedTemperature."
            )
        }
        if !CalibrationProfile.IsValidTemperature(MaxTemperature) || MaxTemperature < MinTemperature {
            throw ArgumentOutOfRangeException(
                "MaxTemperature",
                MaxTemperature,
                "MaxTemperature must be finite and >= MinTemperature."
            )
        }
        if !Double.IsFinite(MaxAbsNoulBias) || MaxAbsNoulBias <= 0.0 {
            throw ArgumentOutOfRangeException("MaxAbsNoulBias", MaxAbsNoulBias, "MaxAbsNoulBias must be > 0.")
        }
        if let mh = ModelHash && mh.Length > 0 && !CalibrationProfile.IsValidSha256Hex(mh) {
            throw ArgumentException(
                "ModelHash must be a 64-character lowercase SHA-256 hex digest (got '$mh').",
                "ModelHash"
            )
        }
    }
}

// Per-example before-and-after probability predictions captured during calibration fitting.
public class CalibrationExamplePrediction {
    public let ExampleIndex int32
    public let ProbabilitiesBefore[]float64
    public let ProbabilitiesAfter[]float64
    public let ConfidenceBefore float64
    public let ConfidenceAfter float64
    public let CorrectBefore bool
    public let CorrectAfter bool

    public init(
        exampleIndex int32,
        probabilitiesBefore[]float64,
        probabilitiesAfter[]float64,
        confidenceBefore float64,
        confidenceAfter float64,
        correctBefore bool,
        correctAfter bool
    ) {
        ExampleIndex = exampleIndex
        ProbabilitiesBefore = probabilitiesBefore
        ProbabilitiesAfter = probabilitiesAfter
        ConfidenceBefore = confidenceBefore
        ConfidenceAfter = confidenceAfter
        CorrectBefore = correctBefore
        CorrectAfter = correctAfter
    }
}

// Detailed per-question fit result combining the serializable CalibrationEntry and per-example predictions.
public class CalibrationQuestionFitResult {
    public let Entry CalibrationEntry
    public let Predictions[]CalibrationExamplePrediction

    public init(entry CalibrationEntry, predictions[]CalibrationExamplePrediction) {
        Entry = entry
        Predictions = predictions
    }
}

// Full output of CalibrationWorkflow.FitDetailed / FitDetailedAsync.
public class CalibrationFitResult {
    public let Profile CalibrationProfile
    public let QuestionResults map[string, CalibrationQuestionFitResult]

    public init(profile CalibrationProfile, questionResults map[string, CalibrationQuestionFitResult]) {
        Profile = profile
        QuestionResults = questionResults
    }
}

internal class EvaluatedCalibrationSample {
    public let ExampleIndex int32
    public let Example CalibrationExample
    public let Branches[]PlannedQuestionBranch
    public let Results[]BranchLogitResult

    public init(
        exampleIndex int32,
        example CalibrationExample,
        branches[]PlannedQuestionBranch,
        results[]BranchLogitResult
    ) {
        ExampleIndex = exampleIndex
        Example = example
        Branches = branches
        Results = results
    }
}

// Packaged calibration fitting workflow: evaluates labeled examples with uncalibrated logits,
// fits per-question temperature / Platt scaling / label-prior biases via DecisionMath,
// computes before/after calibration and selective-prediction metrics, and emits a versioned CalibrationProfile.
public shared class CalibrationWorkflow {
    // Fits a versioned CalibrationProfile synchronously from labeled examples.
    public func Fit(
        client DecisionClient,
        examples[]CalibrationExample,
        options CalibrationFitOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CalibrationProfile {
        return FitDetailed(client, examples, options, cancellationToken).Profile
    }

    // Fits a versioned CalibrationProfile asynchronously from labeled examples.
    public async func FitAsync(
        client DecisionClient,
        examples[]CalibrationExample,
        options CalibrationFitOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CalibrationProfile {
        let detailed = await FitDetailedAsync(client, examples, options, cancellationToken).ConfigureAwait(false)
        return detailed.Profile
    }

    // Fits a CalibrationProfile synchronously and returns both the profile and per-example predictions.
    public func FitDetailed(
        client DecisionClient,
        examples[]CalibrationExample,
        options CalibrationFitOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CalibrationFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let opts = options ?? CalibrationFitOptions()
        opts.Validate()
        ValidateExamples(examples)

        let (modelHash, modelId) = ResolveModelIdentity(client, opts, cancellationToken)
        let evalOptions = BuildUncalibratedOptions(opts)
        let effectiveLayoutName = client.ResolveEffectiveLayoutName(evalOptions)
        let groups = GroupExamplesByQuestionId(examples)

        let evaluatedGroups = map[string, List[EvaluatedCalibrationSample]]{}
        for qid, indexedExamples in groups {
            let samples = List[EvaluatedCalibrationSample]()
            for item in indexedExamples {
                cancellationToken.ThrowIfCancellationRequested()
                let req = BuildExampleRequest(modelId, item.Example, evalOptions)
                let rawEval = EvaluateExampleSync(client, req, opts.Permutations, cancellationToken)
                samples.Add(ExtractEvaluatedSample(item.Index, item.Example, rawEval))
            }
            evaluatedGroups[qid] = samples
        }

        return FinalizeFitResult(
            modelHash,
            modelId,
            effectiveLayoutName,
            opts,
            groups,
            evaluatedGroups,
            cancellationToken
        )
    }

    // Fits a CalibrationProfile asynchronously and returns both the profile and per-example predictions.
    public async func FitDetailedAsync(
        client DecisionClient,
        examples[]CalibrationExample,
        options CalibrationFitOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CalibrationFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let opts = options ?? CalibrationFitOptions()
        opts.Validate()
        ValidateExamples(examples)

        let (modelHash, modelId) = await ResolveModelIdentityAsync(client, opts, cancellationToken).ConfigureAwait(
            false
        )
        let evalOptions = BuildUncalibratedOptions(opts)
        let effectiveLayoutName = client.ResolveEffectiveLayoutName(evalOptions)
        let groups = GroupExamplesByQuestionId(examples)

        let evaluatedGroups = map[string, List[EvaluatedCalibrationSample]]{}
        for qid, indexedExamples in groups {
            let samples = List[EvaluatedCalibrationSample]()
            for item in indexedExamples {
                cancellationToken.ThrowIfCancellationRequested()
                let req = BuildExampleRequest(modelId, item.Example, evalOptions)
                let rawEval = await EvaluateExampleAsync(
                    client,
                    req,
                    opts.Permutations,
                    cancellationToken
                ).ConfigureAwait(false)
                samples.Add(ExtractEvaluatedSample(item.Index, item.Example, rawEval))
            }
            evaluatedGroups[qid] = samples
        }

        return FinalizeFitResult(
            modelHash,
            modelId,
            effectiveLayoutName,
            opts,
            groups,
            evaluatedGroups,
            cancellationToken
        )
    }

    // Scans candidate TopProbability thresholds in ascending order in O(n log n) time to find the lowest
    // threshold achieving selectiveAccuracy >= targetSelectiveAccuracy with coverage > 0 and
    // coverage >= minSelectiveCoverage. Returns (nil, 0.0, 0.0) when no candidate threshold meets the target.
    public func SuggestConfidenceThreshold(
        confidences[]float64,
        correct[]bool,
        targetSelectiveAccuracy float64,
        minSelectiveCoverage float64 = 0.0,
        cancellationToken CancellationToken = default(CancellationToken)
    )(threshold float64?, achievedSelectiveAccuracy float64, selectiveCoverage float64) {
        cancellationToken.ThrowIfCancellationRequested()
        let n = Math.Min(confidences.Length, correct.Length)
        if n == 0 {
            return nil, 0.0, 0.0
        }

        let sortedConfs = [n]float64
        let sortedCorrect = [n]bool
        var totalCorrect = 0
        for i in 0 ... n {
            let rawConf = confidences[i]
            if !Double.IsFinite(rawConf) {
                throw ArgumentOutOfRangeException(
                    "confidences",
                    rawConf,
                    "Confidence at index $i must be a finite number (got $rawConf)."
                )
            }
            sortedConfs[i] = Math.Clamp(rawConf, 0.0, 1.0)
            let ok = correct[i]
            sortedCorrect[i] = ok
            if ok {
                totalCorrect = totalCorrect + 1
            }
        }
        cancellationToken.ThrowIfCancellationRequested()

        // First check threshold = 0.0 (all samples accepted, coverage = 1.0).
        let fullAcc = float64(totalCorrect) / float64(n)
        if 1.0 + 1e-12 >= minSelectiveCoverage && fullAcc + 1e-12 >= targetSelectiveAccuracy {
            return 0.0, fullAcc, 1.0
        }

        Array.Sort[float64, bool](sortedConfs, sortedCorrect)
        cancellationToken.ThrowIfCancellationRequested()

        // Sweep ascending unique confidence thresholds: at groupStart, every item in [groupStart..n)
        // has confidence >= tau and every item in [0..groupStart) has confidence < tau.
        var remainingCorrect = totalCorrect
        var idx = 0
        while idx < n {
            if (idx & 1023) == 0 {
                cancellationToken.ThrowIfCancellationRequested()
            }
            let tau = sortedConfs[idx]
            let accepted = n - idx
            let cov = float64(accepted) / float64(n)
            let acc = float64(remainingCorrect) / float64(accepted)
            if cov > 0.0 && cov + 1e-12 >= minSelectiveCoverage && acc + 1e-12 >= targetSelectiveAccuracy {
                return tau, acc, cov
            }
            // Drop the current sample and any samples tied at tau before advancing to the next strictly higher threshold.
            do {
                if sortedCorrect[idx] {
                    remainingCorrect = remainingCorrect - 1
                }
                idx = idx + 1
            } while idx < n && sortedConfs[idx] == tau
        }

        cancellationToken.ThrowIfCancellationRequested()
        return nil, 0.0, 0.0
    }

    private data class IndexedExample(Index int32, Example CalibrationExample)

    private func ValidateExamples(examples[]CalibrationExample) {
        if examples.Length == 0 {
            throw ArgumentException("Calibration requires at least one labeled example.", "examples")
        }
        for i in 0 ... examples.Length {
            let ex = examples[i]
            if string.IsNullOrWhiteSpace(ex.QuestionId) {
                throw ArgumentException("Example at index $i has an empty QuestionId.", "examples")
            }
            let q = ex.Question
            if q.Kind == QuestionKind.Choice {
                guard let goldKey = ex.ExpectedChoiceKey && !string.IsNullOrWhiteSpace(goldKey) else {
                    throw ArgumentException(
                        "Choice example at index $i (question '${ex.QuestionId}') requires ExpectedChoiceKey.",
                        "examples"
                    )
                }
                var found = false
                for opt in q.Choices {
                    if opt.Key == goldKey {
                        found = true
                        break
                    }
                }
                if !found {
                    throw ArgumentException(
                        "Choice example at index $i (question '${ex.QuestionId}') has ExpectedChoiceKey '$goldKey' not present in Question.Choices.",
                        "examples"
                    )
                }
            } else if q.Kind == QuestionKind.Score {
                guard let goldScore = ex.ExpectedScoreIndex else {
                    throw ArgumentException(
                        "Score example at index $i (question '${ex.QuestionId}') requires ExpectedScoreIndex.",
                        "examples"
                    )
                }
                if goldScore < 0 || goldScore >= q.Rubric.Length {
                    throw ArgumentException(
                        "Score example at index $i (question '${ex.QuestionId}') has ExpectedScoreIndex $goldScore outside [0, ${q.Rubric.Length - 1}].",
                        "examples"
                    )
                }
            } else {
                if ex.ExpectedNoul == nil {
                    throw ArgumentException(
                        "Noul example at index $i (question '${ex.QuestionId}') requires ExpectedNoul.",
                        "examples"
                    )
                }
            }
        }
    }

    private func GroupExamplesByQuestionId(examples[]CalibrationExample) map[string, List[IndexedExample]] {
        let groups = map[string, List[IndexedExample]]{}
        let kinds = map[string, QuestionKind]{}
        for i in 0 ... examples.Length {
            let ex = examples[i]
            if kinds.TryGetValue(ex.QuestionId, out let existingKind) {
                if existingKind != ex.Question.Kind {
                    throw ArgumentException(
                        "Question '${ex.QuestionId}' has mixed question kinds ($existingKind vs ${ex.Question.Kind}).",
                        "examples"
                    )
                }
            } else {
                kinds[ex.QuestionId] = ex.Question.Kind
            }
            if !groups.TryGetValue(ex.QuestionId, out let list) {
                let newList = List[IndexedExample]()
                groups[ex.QuestionId] = newList
                newList.Add(IndexedExample(i, ex))
            } else {
                list.Add(IndexedExample(i, ex))
            }
        }
        return groups
    }

    private func ResolveModelIdentity(
        client DecisionClient,
        opts CalibrationFitOptions,
        cancellationToken CancellationToken
    )(modelHash string, modelId string) {
        if client.Backend is IModelIdentityProvider idProvider {
            let backendHash = idProvider.GetModelHash(cancellationToken)
            if !CalibrationProfile.IsValidSha256Hex(backendHash) {
                throw FormatException(
                    "Backend '${client.Backend.Name()}' returned invalid SHA-256 model hash '$backendHash'."
                )
            }
            if let explicitHash = opts.ModelHash && explicitHash.Length > 0 && !string.Equals(
                explicitHash,
                backendHash,
                StringComparison.Ordinal
            ) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "CalibrationFitOptions.ModelHash '$explicitHash' does not match active backend model_hash '$backendHash'.",
                    explicitHash,
                    backendHash
                )
            }
            let resolvedId = ResolveModelIdString(opts.ModelId, idProvider.ModelIdentifier, client.DefaultModel)
            return backendHash, resolvedId
        }

        if let explicitHash = opts.ModelHash && explicitHash.Length > 0 {
            let resolvedId = ResolveModelIdString(opts.ModelId, nil, client.DefaultModel)
            return explicitHash, resolvedId
        }

        throw CalibrationMismatchException(
            CalibrationMismatchKind.MissingModelIdentity,
            "Backend '${client.Backend.Name()}' does not implement IModelIdentityProvider; set CalibrationFitOptions.ModelHash explicitly to produce a versioned CalibrationProfile.",
            nil,
            nil
        )
    }

    private async func ResolveModelIdentityAsync(
        client DecisionClient,
        opts CalibrationFitOptions,
        cancellationToken CancellationToken
    )(modelHash string, modelId string) {
        if client.Backend is IModelIdentityProvider idProvider {
            let backendHash = await idProvider.GetModelHashAsync(cancellationToken).ConfigureAwait(false)
            if !CalibrationProfile.IsValidSha256Hex(backendHash) {
                throw FormatException(
                    "Backend '${client.Backend.Name()}' returned invalid SHA-256 model hash '$backendHash'."
                )
            }
            if let explicitHash = opts.ModelHash && explicitHash.Length > 0 && !string.Equals(
                explicitHash,
                backendHash,
                StringComparison.Ordinal
            ) {
                throw CalibrationMismatchException(
                    CalibrationMismatchKind.ModelHash,
                    "CalibrationFitOptions.ModelHash '$explicitHash' does not match active backend model_hash '$backendHash'.",
                    explicitHash,
                    backendHash
                )
            }
            let resolvedId = ResolveModelIdString(opts.ModelId, idProvider.ModelIdentifier, client.DefaultModel)
            return backendHash, resolvedId
        }

        if let explicitHash = opts.ModelHash && explicitHash.Length > 0 {
            let resolvedId = ResolveModelIdString(opts.ModelId, nil, client.DefaultModel)
            return explicitHash, resolvedId
        }

        throw CalibrationMismatchException(
            CalibrationMismatchKind.MissingModelIdentity,
            "Backend '${client.Backend.Name()}' does not implement IModelIdentityProvider; set CalibrationFitOptions.ModelHash explicitly to produce a versioned CalibrationProfile.",
            nil,
            nil
        )
    }

    private func ResolveModelIdString(explicitId string?, backendId string?, defaultModel string) string {
        if let exp = explicitId && !string.IsNullOrWhiteSpace(exp) {
            return exp.Trim()
        }
        if let bid = backendId && !string.IsNullOrWhiteSpace(bid) {
            return bid.Trim()
        }
        if !string.IsNullOrWhiteSpace(defaultModel) {
            return defaultModel.Trim()
        }
        return "unknown"
    }

    private func BuildUncalibratedOptions(opts CalibrationFitOptions) DecisionOptions {
        let d = DecisionOptions()
        d.ChoiceTemperature = 1.0
        d.ScoreTemperature = 1.0
        d.NoulTemperature = 1.0
        d.ChoiceLabelBiases = []float64{}
        d.ScoreLabelBiases = []float64{}
        d.NoulLogitBias = 0.0
        d.MinLabelMass = 0.0
        d.Permutations = opts.Permutations
        d.Policy = opts.Policy
        d.Layout = opts.Layout
        d.NoulMode = opts.NoulStrategy
        d.IncludeRawLogits = true
        d.FenceNonce = opts.FenceNonce
        d.StateTruncation = opts.StateTruncation
        d.StateTruncationHeadRatio = opts.StateTruncationHeadRatio
        d.MaxContextTokens = opts.MaxContextTokens
        return d
    }

    private func BuildExampleRequest(
        modelId string,
        example CalibrationExample,
        evalOptions DecisionOptions
    ) DecisionRequest {
        let req = DecisionRequest()
        req.Model = modelId
        req.State = example.State
        req.Questions = []NamedQuestion{NamedQuestion(example.QuestionId, example.Question)}
        req.Options = evalOptions.Clone()
        return req
    }

    private func EvaluateExampleSync(
        client DecisionClient,
        req DecisionRequest,
        permutations int32,
        cancellationToken CancellationToken
    ) RawBranchEvaluation {
        if client.Backend is SystemOneHttpBackend {
            throw NotSupportedException(
                "CalibrationWorkflow requires raw branch logits from a local backend (LlamaCppBackend, DeterministicLogitBackend, Qwen3ManagedBackend, or OllamaRawBackend); SystemOneHttpBackend passthrough is not supported."
            )
        }
        return client.EvaluateRawBranches(req, cancellationToken)
    }

    private async func EvaluateExampleAsync(
        client DecisionClient,
        req DecisionRequest,
        permutations int32,
        cancellationToken CancellationToken
    ) RawBranchEvaluation {
        if client.Backend is SystemOneHttpBackend {
            throw NotSupportedException(
                "CalibrationWorkflow requires raw branch logits from a local backend (LlamaCppBackend, DeterministicLogitBackend, Qwen3ManagedBackend, or OllamaRawBackend); SystemOneHttpBackend passthrough is not supported."
            )
        }
        return await client.EvaluateRawBranchesAsync(req, cancellationToken).ConfigureAwait(false)
    }

    private func ExtractEvaluatedSample(
        exampleIndex int32,
        example CalibrationExample,
        rawEval RawBranchEvaluation
    ) EvaluatedCalibrationSample {
        let qBranches = List[PlannedQuestionBranch]()
        let qResults = List[BranchLogitResult]()
        let batch = rawEval.Batch
        let scoreResult = rawEval.ScoreResult

        for bIdx in 0 ... batch.Branches.Length {
            let b = batch.Branches[bIdx]
            if b.QuestionId == example.QuestionId {
                qBranches.Add(b)
                var matched BranchLogitResult? = nil
                for rIdx in 0 ... scoreResult.BranchResults.Length {
                    let r = scoreResult.BranchResults[rIdx]
                    if r.QuestionId == example.QuestionId && r.PermutationIndex == b.PermutationIndex {
                        matched = r
                        break
                    }
                }
                if let m = matched {
                    qResults.Add(m)
                } else if bIdx < scoreResult.BranchResults.Length {
                    qResults.Add(scoreResult.BranchResults[bIdx])
                }
            }
        }

        if qBranches.Count == 0 || qResults.Count == 0 {
            throw InvalidOperationException(
                "Backend returned no branch logit results for calibration example $exampleIndex (question '${example.QuestionId}')."
            )
        }

        return EvaluatedCalibrationSample(exampleIndex, example, qBranches.ToArray(), qResults.ToArray())
    }

    private func FinalizeFitResult(
        modelHash string,
        modelId string,
        effectiveLayoutName string,
        opts CalibrationFitOptions,
        groups map[string, List[IndexedExample]],
        evaluatedGroups map[string, List[EvaluatedCalibrationSample]],
        cancellationToken CancellationToken
    ) CalibrationFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let profile = CalibrationProfile()
        profile.SchemaVersion = CalibrationProfile.CurrentSchemaVersion
        profile.ModelHash = modelHash
        profile.ModelId = modelId
        profile.PromptLayout = effectiveLayoutName
        profile.PromptPolicy = opts.Policy
        profile.CreatedUtc = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture)

        let questionResults = map[string, CalibrationQuestionFitResult]{}
        let sortedQids = [evaluatedGroups.Count]string
        var qIdx = 0
        for qid, _ in evaluatedGroups {
            sortedQids[qIdx] = qid
            qIdx = qIdx + 1
        }
        Array.Sort(sortedQids, StringComparer.Ordinal)

        for i in 0 ... sortedQids.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let qid = sortedQids[i]
            let samples = evaluatedGroups[qid]
            let kind = samples[0].Example.Question.Kind
            let qRes = if kind == QuestionKind.Choice {
                FitChoiceQuestion(qid, samples, opts, cancellationToken)
            } else if kind == QuestionKind.Score {
                FitScoreQuestion(qid, samples, opts, cancellationToken)
            } else {
                FitNoulQuestion(qid, samples, opts, cancellationToken)
            }
            profile.Entries[qid] = qRes.Entry
            questionResults[qid] = qRes
        }

        cancellationToken.ThrowIfCancellationRequested()
        profile.Validate()
        cancellationToken.ThrowIfCancellationRequested()
        return CalibrationFitResult(profile, questionResults)
    }

    private func FitChoiceQuestion(
        questionId string,
        samples List[EvaluatedCalibrationSample],
        opts CalibrationFitOptions,
        cancellationToken CancellationToken
    ) CalibrationQuestionFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let count = samples.Count
        let goldIndices = [count]int32
        var maxBranches = 1
        let expectedOptionCount = samples[0].Example.Question.Choices.Length

        for i in 0 ... count {
            let s = samples[i]
            let choices = s.Example.Question.Choices
            if opts.FitLabelBiases && choices.Length != expectedOptionCount {
                throw ArgumentException(
                    "Choice question '$questionId' has varying option counts ($expectedOptionCount vs ${choices.Length}); FitLabelBiases requires uniform option counts."
                )
            }
            let goldKey = s.Example.ExpectedChoiceKey!!
            var foundIdx = -1
            for k in 0 ... choices.Length {
                if choices[k].Key == goldKey {
                    foundIdx = k
                    break
                }
            }
            goldIndices[i] = foundIdx
            if s.Branches.Length > maxBranches {
                maxBranches = s.Branches.Length
            }
        }

        // Optional slot label-prior bias estimation across all evaluated branches.
        var labelBiases = []float64{}
        if opts.FitLabelBiases {
            let slotRows = List[[]float64]()
            for i in 0 ... count {
                let s = samples[i]
                let permCount = Math.Min(s.Branches.Length, s.Results.Length)
                for p in 0 ... permCount {
                    slotRows.Add(s.Results[p].LabelLogits)
                }
            }
            labelBiases = DecisionMath.EstimateLabelPriorBias(slotRows.ToArray())
        }

        let optBiases[]?float64 = if labelBiases.Length > 0 {
            labelBiases
        } else {
            nil
        }

        // Fit temperature minimizing exact post-averaging multiclass NLL.
        cancellationToken.ThrowIfCancellationRequested()
        let fittedTemp = if maxBranches == 1 && !cancellationToken.CanBeCanceled {
            let debiasedRows = [count][]float64
            for i in 0 ... count {
                let raw = samples[i].Results[0].LabelLogits
                let row = [raw.Length]float64
                for k in 0 ... raw.Length {
                    let b = if let lb = optBiases && k < lb.Length {
                        lb[k]
                    } else {
                        0.0
                    }
                    row[k] = raw[k] - b
                }
                debiasedRows[i] = row
            }
            DecisionMath.FitTemperature(
                debiasedRows,
                goldIndices,
                opts.MinTemperature,
                opts.MaxTemperature,
                opts.GridSteps
            )
        } else {
            FitTemperatureViaObjective(
                opts.MinTemperature,
                opts.MaxTemperature,
                opts.GridSteps,
                t -> EvaluateMulticlassSampleNll(samples, goldIndices, true, t, optBiases),
                cancellationToken
            )
        }

        // Compute before (T=1.0, no biases) and after (fittedTemp, labelBiases) predictions & metrics.
        let confsBefore = [count]float64
        let correctBefore = [count]bool
        let goldProbsBefore = [count]float64
        let confsAfter = [count]float64
        let correctAfter = [count]bool
        let goldProbsAfter = [count]float64
        let predictions = [count]CalibrationExamplePrediction
        var hitsBefore = 0
        var hitsAfter = 0

        for i in 0 ... count {
            let s = samples[i]
            let goldIdx = goldIndices[i]

            let probsBefore = ComputeChoiceProbabilities(s, 1.0, nil)
            let (winBefore, topBefore) = DecisionMath.TopProbability(probsBefore)
            let okBefore = winBefore == goldIdx
            if okBefore {
                hitsBefore = hitsBefore + 1
            }
            confsBefore[i] = topBefore
            correctBefore[i] = okBefore
            goldProbsBefore[i] = probsBefore[goldIdx]

            let probsAfter = ComputeChoiceProbabilities(s, fittedTemp, optBiases)
            let (winAfter, topAfter) = DecisionMath.TopProbability(probsAfter)
            let okAfter = winAfter == goldIdx
            if okAfter {
                hitsAfter = hitsAfter + 1
            }
            confsAfter[i] = topAfter
            correctAfter[i] = okAfter
            goldProbsAfter[i] = probsAfter[goldIdx]

            predictions[i] = CalibrationExamplePrediction(
                s.ExampleIndex,
                probsBefore,
                probsAfter,
                topBefore,
                topAfter,
                okBefore,
                okAfter
            )
        }

        let (thresh, selAcc, selCov) = SuggestConfidenceThreshold(
            confsAfter,
            correctAfter,
            opts.TargetSelectiveAccuracy,
            opts.MinSelectiveCoverage,
            cancellationToken
        )

        cancellationToken.ThrowIfCancellationRequested()
        let metrics = CalibrationEntryMetrics()
        metrics.SampleCount = count
        metrics.AccuracyBefore = float64(hitsBefore) / float64(count)
        metrics.AccuracyAfter = float64(hitsAfter) / float64(count)
        metrics.EceBefore = DecisionMath.ExpectedCalibrationError(confsBefore, correctBefore, opts.EceBins)
        metrics.EceAfter = DecisionMath.ExpectedCalibrationError(confsAfter, correctAfter, opts.EceBins)
        metrics.BrierBefore = DecisionMath.BrierScore(confsBefore, correctBefore)
        metrics.BrierAfter = DecisionMath.BrierScore(confsAfter, correctAfter)
        metrics.NllBefore = DecisionMath.NegativeLogLikelihood(goldProbsBefore)
        metrics.NllAfter = DecisionMath.NegativeLogLikelihood(goldProbsAfter)
        metrics.ErrorDetectionAuroc = DecisionMath.ErrorDetectionAuroc(confsAfter, correctAfter)
        metrics.RiskCoverageAurc = DecisionMath.RiskCoverageAurc(confsAfter, correctAfter)
        metrics.AchievedSelectiveAccuracy = selAcc
        metrics.SelectiveCoverage = selCov

        let entry = CalibrationEntry()
        entry.QuestionId = questionId
        entry.QuestionType = QuestionKind.Choice
        entry.Temperature = fittedTemp
        entry.NoulLogitBias = 0.0
        entry.LabelBiases = labelBiases
        entry.NoulStrategy = opts.NoulStrategy
        entry.Permutations = opts.Permutations
        entry.SuggestedConfidenceThreshold = thresh
        entry.TargetSelectiveAccuracy = opts.TargetSelectiveAccuracy
        entry.Metrics = metrics
        return CalibrationQuestionFitResult(entry, predictions)
    }

    private func FitScoreQuestion(
        questionId string,
        samples List[EvaluatedCalibrationSample],
        opts CalibrationFitOptions,
        cancellationToken CancellationToken
    ) CalibrationQuestionFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let count = samples.Count
        let goldIndices = [count]int32
        var maxBranches = 1
        let expectedRubricCount = samples[0].Example.Question.Rubric.Length

        for i in 0 ... count {
            let s = samples[i]
            let rubric = s.Example.Question.Rubric
            if opts.FitLabelBiases && rubric.Length != expectedRubricCount {
                throw ArgumentException(
                    "Score question '$questionId' has varying rubric lengths ($expectedRubricCount vs ${rubric.Length}); FitLabelBiases requires uniform rubric lengths."
                )
            }
            goldIndices[i] = s.Example.ExpectedScoreIndex!!
            if s.Branches.Length > maxBranches {
                maxBranches = s.Branches.Length
            }
        }

        var labelBiases = []float64{}
        if opts.FitLabelBiases {
            let slotRows = List[[]float64]()
            for i in 0 ... count {
                let s = samples[i]
                let permCount = Math.Min(s.Branches.Length, s.Results.Length)
                for p in 0 ... permCount {
                    slotRows.Add(s.Results[p].LabelLogits)
                }
            }
            labelBiases = DecisionMath.EstimateLabelPriorBias(slotRows.ToArray())
        }

        let optBiases[]?float64 = if labelBiases.Length > 0 {
            labelBiases
        } else {
            nil
        }

        cancellationToken.ThrowIfCancellationRequested()
        let fittedTemp = if maxBranches == 1 && !cancellationToken.CanBeCanceled {
            let debiasedRows = [count][]float64
            for i in 0 ... count {
                let raw = samples[i].Results[0].LabelLogits
                let row = [raw.Length]float64
                for k in 0 ... raw.Length {
                    let b = if let lb = optBiases && k < lb.Length {
                        lb[k]
                    } else {
                        0.0
                    }
                    row[k] = raw[k] - b
                }
                debiasedRows[i] = row
            }
            DecisionMath.FitTemperature(
                debiasedRows,
                goldIndices,
                opts.MinTemperature,
                opts.MaxTemperature,
                opts.GridSteps
            )
        } else {
            FitTemperatureViaObjective(
                opts.MinTemperature,
                opts.MaxTemperature,
                opts.GridSteps,
                t -> EvaluateMulticlassSampleNll(samples, goldIndices, false, t, optBiases),
                cancellationToken
            )
        }

        let confsBefore = [count]float64
        let correctBefore = [count]bool
        let goldProbsBefore = [count]float64
        let confsAfter = [count]float64
        let correctAfter = [count]bool
        let goldProbsAfter = [count]float64
        let predictions = [count]CalibrationExamplePrediction
        var hitsBefore = 0
        var hitsAfter = 0

        for i in 0 ... count {
            let s = samples[i]
            let goldIdx = goldIndices[i]

            let probsBefore = ComputeScoreProbabilities(s, 1.0, nil)
            let (winBefore, topBefore) = DecisionMath.TopProbability(probsBefore)
            let okBefore = winBefore == goldIdx
            if okBefore {
                hitsBefore = hitsBefore + 1
            }
            confsBefore[i] = topBefore
            correctBefore[i] = okBefore
            goldProbsBefore[i] = probsBefore[goldIdx]

            let probsAfter = ComputeScoreProbabilities(s, fittedTemp, optBiases)
            let (winAfter, topAfter) = DecisionMath.TopProbability(probsAfter)
            let okAfter = winAfter == goldIdx
            if okAfter {
                hitsAfter = hitsAfter + 1
            }
            confsAfter[i] = topAfter
            correctAfter[i] = okAfter
            goldProbsAfter[i] = probsAfter[goldIdx]

            predictions[i] = CalibrationExamplePrediction(
                s.ExampleIndex,
                probsBefore,
                probsAfter,
                topBefore,
                topAfter,
                okBefore,
                okAfter
            )
        }

        let (thresh, selAcc, selCov) = SuggestConfidenceThreshold(
            confsAfter,
            correctAfter,
            opts.TargetSelectiveAccuracy,
            opts.MinSelectiveCoverage,
            cancellationToken
        )

        cancellationToken.ThrowIfCancellationRequested()
        let metrics = CalibrationEntryMetrics()
        metrics.SampleCount = count
        metrics.AccuracyBefore = float64(hitsBefore) / float64(count)
        metrics.AccuracyAfter = float64(hitsAfter) / float64(count)
        metrics.EceBefore = DecisionMath.ExpectedCalibrationError(confsBefore, correctBefore, opts.EceBins)
        metrics.EceAfter = DecisionMath.ExpectedCalibrationError(confsAfter, correctAfter, opts.EceBins)
        metrics.BrierBefore = DecisionMath.BrierScore(confsBefore, correctBefore)
        metrics.BrierAfter = DecisionMath.BrierScore(confsAfter, correctAfter)
        metrics.NllBefore = DecisionMath.NegativeLogLikelihood(goldProbsBefore)
        metrics.NllAfter = DecisionMath.NegativeLogLikelihood(goldProbsAfter)
        metrics.ErrorDetectionAuroc = DecisionMath.ErrorDetectionAuroc(confsAfter, correctAfter)
        metrics.RiskCoverageAurc = DecisionMath.RiskCoverageAurc(confsAfter, correctAfter)
        metrics.AchievedSelectiveAccuracy = selAcc
        metrics.SelectiveCoverage = selCov

        let entry = CalibrationEntry()
        entry.QuestionId = questionId
        entry.QuestionType = QuestionKind.Score
        entry.Temperature = fittedTemp
        entry.NoulLogitBias = 0.0
        entry.LabelBiases = labelBiases
        entry.NoulStrategy = opts.NoulStrategy
        entry.Permutations = opts.Permutations
        entry.SuggestedConfidenceThreshold = thresh
        entry.TargetSelectiveAccuracy = opts.TargetSelectiveAccuracy
        entry.Metrics = metrics
        return CalibrationQuestionFitResult(entry, predictions)
    }

    private func FitNoulQuestion(
        questionId string,
        samples List[EvaluatedCalibrationSample],
        opts CalibrationFitOptions,
        cancellationToken CancellationToken
    ) CalibrationQuestionFitResult {
        cancellationToken.ThrowIfCancellationRequested()
        let count = samples.Count
        let expected = [count]bool
        for i in 0 ... count {
            expected[i] = samples[i].Example.ExpectedNoul!!
        }

        var fittedTemp = 1.0
        var fittedBias = 0.0

        if opts.NoulStrategy == NoulScoringMode.RatingTokens1To9 {
            fittedTemp = FitTemperatureViaObjective(
                opts.MinTemperature,
                opts.MaxTemperature,
                opts.GridSteps,
                t -> EvaluateRatingNoulNll(samples, expected, t),
                cancellationToken
            )
            fittedBias = 0.0
        } else {
            let fwdTrue = [count]float64
            let fwdFalse = [count]float64
            let revTrue = [count]float64
            let revFalse = [count]float64
            let hasReverse = [count]bool
            var anyReverse = false

            for i in 0 ... count {
                let s = samples[i]
                let (ft, ff) = ExtractBinaryNoulLogits(s.Branches[0], s.Results[0])
                fwdTrue[i] = ft
                fwdFalse[i] = ff
                if s.Branches.Length >= 2 && s.Results.Length >= 2 {
                    let (rt, rf) = ExtractBinaryNoulLogits(s.Branches[1], s.Results[1])
                    revTrue[i] = rt
                    revFalse[i] = rf
                    hasReverse[i] = true
                    anyReverse = true
                } else {
                    hasReverse[i] = false
                }
            }

            cancellationToken.ThrowIfCancellationRequested()
            if !anyReverse && !cancellationToken.CanBeCanceled {
                if opts.FitNoulBias {
                    let (t, b) = DecisionMath.FitPlattScaling(
                        fwdTrue,
                        fwdFalse,
                        expected,
                        opts.MinTemperature,
                        opts.MaxTemperature,
                        opts.MaxAbsNoulBias,
                        opts.PlattGridSteps
                    )
                    fittedTemp = t
                    fittedBias = b
                } else {
                    let rows = [count][]float64
                    let goldIndices = [count]int32
                    for i in 0 ... count {
                        rows[i] = []float64{fwdTrue[i], fwdFalse[i]}
                        goldIndices[i] = if expected[i] {
                            0
                        } else {
                            1
                        }
                    }
                    fittedTemp = DecisionMath.FitTemperature(
                        rows,
                        goldIndices,
                        opts.MinTemperature,
                        opts.MaxTemperature,
                        opts.GridSteps
                    )
                    fittedBias = 0.0
                }
            } else if opts.FitNoulBias {
                let (t, b) = FitPermutedPlatt(
                    fwdTrue,
                    fwdFalse,
                    revTrue,
                    revFalse,
                    hasReverse,
                    expected,
                    opts.MinTemperature,
                    opts.MaxTemperature,
                    opts.MaxAbsNoulBias,
                    opts.PlattGridSteps,
                    cancellationToken
                )
                fittedTemp = t
                fittedBias = b
            } else {
                fittedTemp = FitTemperatureViaObjective(
                    opts.MinTemperature,
                    opts.MaxTemperature,
                    opts.GridSteps,
                    t -> EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, t, 0.0),
                    cancellationToken
                )
                fittedBias = 0.0
            }
        }

        let pBeforeArr = [count]float64
        let confsBefore = [count]float64
        let correctBefore = [count]bool
        let goldProbsBefore = [count]float64
        let pAfterArr = [count]float64
        let confsAfter = [count]float64
        let correctAfter = [count]bool
        let goldProbsAfter = [count]float64
        let predictions = [count]CalibrationExamplePrediction
        var hitsBefore = 0
        var hitsAfter = 0

        for i in 0 ... count {
            let s = samples[i]
            let y = expected[i]

            let pBefore = ComputeNoulProbability(s, opts.NoulStrategy, 1.0, 0.0)
            let okBefore = (pBefore >= 0.5) == y
            if okBefore {
                hitsBefore = hitsBefore + 1
            }
            let confBefore = Math.Max(pBefore, 1.0 - pBefore)
            pBeforeArr[i] = pBefore
            confsBefore[i] = confBefore
            correctBefore[i] = okBefore
            goldProbsBefore[i] = if y {
                pBefore
            } else {
                1.0 - pBefore
            }

            let pAfter = ComputeNoulProbability(s, opts.NoulStrategy, fittedTemp, fittedBias)
            let okAfter = (pAfter >= 0.5) == y
            if okAfter {
                hitsAfter = hitsAfter + 1
            }
            let confAfter = Math.Max(pAfter, 1.0 - pAfter)
            pAfterArr[i] = pAfter
            confsAfter[i] = confAfter
            correctAfter[i] = okAfter
            goldProbsAfter[i] = if y {
                pAfter
            } else {
                1.0 - pAfter
            }

            predictions[i] = CalibrationExamplePrediction(
                s.ExampleIndex,
                []float64{pBefore, 1.0 - pBefore},
                []float64{pAfter, 1.0 - pAfter},
                confBefore,
                confAfter,
                okBefore,
                okAfter
            )
        }

        let (thresh, selAcc, selCov) = SuggestConfidenceThreshold(
            confsAfter,
            correctAfter,
            opts.TargetSelectiveAccuracy,
            opts.MinSelectiveCoverage,
            cancellationToken
        )

        cancellationToken.ThrowIfCancellationRequested()
        let metrics = CalibrationEntryMetrics()
        metrics.SampleCount = count
        metrics.AccuracyBefore = float64(hitsBefore) / float64(count)
        metrics.AccuracyAfter = float64(hitsAfter) / float64(count)
        metrics.EceBefore = DecisionMath.ExpectedCalibrationError(confsBefore, correctBefore, opts.EceBins)
        metrics.EceAfter = DecisionMath.ExpectedCalibrationError(confsAfter, correctAfter, opts.EceBins)
        metrics.BrierBefore = DecisionMath.BrierScore(pBeforeArr, expected)
        metrics.BrierAfter = DecisionMath.BrierScore(pAfterArr, expected)
        metrics.NllBefore = DecisionMath.NegativeLogLikelihood(goldProbsBefore)
        metrics.NllAfter = DecisionMath.NegativeLogLikelihood(goldProbsAfter)
        metrics.ErrorDetectionAuroc = DecisionMath.ErrorDetectionAuroc(confsAfter, correctAfter)
        metrics.RiskCoverageAurc = DecisionMath.RiskCoverageAurc(confsAfter, correctAfter)
        metrics.AchievedSelectiveAccuracy = selAcc
        metrics.SelectiveCoverage = selCov

        let entry = CalibrationEntry()
        entry.QuestionId = questionId
        entry.QuestionType = QuestionKind.Noul
        entry.Temperature = fittedTemp
        entry.NoulLogitBias = fittedBias
        entry.LabelBiases = []float64{}
        entry.NoulStrategy = opts.NoulStrategy
        entry.Permutations = opts.Permutations
        entry.SuggestedConfidenceThreshold = thresh
        entry.TargetSelectiveAccuracy = opts.TargetSelectiveAccuracy
        entry.Metrics = metrics
        return CalibrationQuestionFitResult(entry, predictions)
    }

    // Mirrors DecisionClient.BuildAnswer for Choice identically (per-branch SoftmaxWithBias + semantic averaging).
    private func ComputeChoiceProbabilities(
        sample EvaluatedCalibrationSample,
        temperature float64,
        labelBiases[]?float64
    )[]float64 {
        let choices = sample.Example.Question.Choices
        let n = choices.Length
        let keyToIndex = map[string, int32]{}
        for i in 0 ... n {
            keyToIndex[choices[i].Key] = i
        }
        let accum = [n]float64
        let permCount = Math.Min(sample.Branches.Length, sample.Results.Length)
        for pIdx in 0 ... permCount {
            let br = sample.Branches[pIdx]
            let rs = sample.Results[pIdx]
            let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, temperature, labelBiases)
            let len = Math.Min(br.Labels.Length, probs.Length)
            for i in 0 ... len {
                let semKey = br.Labels[i].SemanticKey
                if keyToIndex.TryGetValue(semKey, out let origIdx) {
                    accum[origIdx] = accum[origIdx] + probs[i]
                }
            }
        }
        var sumProb = 0.0
        for i in 0 ... n {
            accum[i] = accum[i] / float64(permCount)
            sumProb = sumProb + accum[i]
        }
        if sumProb > 0.0 {
            for i in 0 ... n {
                accum[i] = accum[i] / sumProb
            }
        }
        return accum
    }

    // Mirrors DecisionClient.BuildAnswer for Score identically (per-branch SoftmaxWithBias + semantic averaging).
    private func ComputeScoreProbabilities(
        sample EvaluatedCalibrationSample,
        temperature float64,
        labelBiases[]?float64
    )[]float64 {
        let n = sample.Example.Question.Rubric.Length
        let accum = [n]float64
        let permCount = Math.Min(sample.Branches.Length, sample.Results.Length)
        for pIdx in 0 ... permCount {
            let br = sample.Branches[pIdx]
            let rs = sample.Results[pIdx]
            let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, temperature, labelBiases)
            let len = Math.Min(br.Labels.Length, probs.Length)
            for i in 0 ... len {
                let semKey = br.Labels[i].SemanticKey
                if Int32.TryParse(semKey, out let levelIdx) && levelIdx >= 0 && levelIdx < n {
                    accum[levelIdx] = accum[levelIdx] + probs[i]
                }
            }
        }
        var sumProb = 0.0
        for i in 0 ... n {
            accum[i] = accum[i] / float64(permCount)
            sumProb = sumProb + accum[i]
        }
        if sumProb > 0.0 {
            for i in 0 ... n {
                accum[i] = accum[i] / sumProb
            }
        }
        return accum
    }

    // Mirrors DecisionClient.BuildAnswer for Noul identically.
    private func ComputeNoulProbability(
        sample EvaluatedCalibrationSample,
        strategy NoulScoringMode,
        temperature float64,
        logitBias float64
    ) float64 {
        if strategy == NoulScoringMode.RatingTokens1To9 {
            return DecisionMath.NoulFromRatingDigits(sample.Results[0].LabelLogits, temperature)
        }
        let (fwdTrue, fwdFalse) = ExtractBinaryNoulLogits(sample.Branches[0], sample.Results[0])
        if sample.Branches.Length >= 2 && sample.Results.Length >= 2 {
            let (revTrue, revFalse) = ExtractBinaryNoulLogits(sample.Branches[1], sample.Results[1])
            return DecisionMath.NoulFromPermutedLogits(fwdTrue, fwdFalse, revTrue, revFalse, temperature, logitBias)
        }
        return DecisionMath.NoulFromBinaryLogits(fwdTrue, fwdFalse, temperature, logitBias)
    }

    private func ExtractBinaryNoulLogits(branch PlannedQuestionBranch, result BranchLogitResult)(
        trueLogit float64,
        falseLogit float64
    ) {
        var tLogit = 0.0
        var fLogit = 0.0
        let len = Math.Min(branch.Labels.Length, result.LabelLogits.Length)
        for i in 0 ... len {
            if branch.Labels[i].SemanticKey == "true" {
                tLogit = result.LabelLogits[i]
            } else if branch.Labels[i].SemanticKey == "false" {
                fLogit = result.LabelLogits[i]
            }
        }
        return tLogit, fLogit
    }

    private func EvaluateMulticlassSampleNll(
        samples List[EvaluatedCalibrationSample],
        goldIndices[]int32,
        isChoice bool,
        temperature float64,
        labelBiases[]?float64
    ) float64 {
        let n = samples.Count
        if n == 0 {
            return 0.0
        }
        var sumNll = 0.0
        for i in 0 ... n {
            let probs = if isChoice {
                ComputeChoiceProbabilities(samples[i], temperature, labelBiases)
            } else {
                ComputeScoreProbabilities(samples[i], temperature, labelBiases)
            }
            let pGold = Math.Clamp(probs[goldIndices[i]], 1e-15, 1.0)
            sumNll = sumNll - Math.Log(pGold)
        }
        return sumNll / float64(n)
    }

    private func EvaluateRatingNoulNll(
        samples List[EvaluatedCalibrationSample],
        expected[]bool,
        temperature float64
    ) float64 {
        let n = samples.Count
        if n == 0 {
            return 0.0
        }
        var sumNll = 0.0
        for i in 0 ... n {
            let pTrue = DecisionMath.NoulFromRatingDigits(samples[i].Results[0].LabelLogits, temperature)
            let pGold = if expected[i] {
                pTrue
            } else {
                1.0 - pTrue
            }
            sumNll = sumNll - Math.Log(Math.Clamp(pGold, 1e-15, 1.0))
        }
        return sumNll / float64(n)
    }

    private func EvaluatePermutedNoulNll(
        fwdTrue[]float64,
        fwdFalse[]float64,
        revTrue[]float64,
        revFalse[]float64,
        hasReverse[]bool,
        expected[]bool,
        temperature float64,
        logitBias float64
    ) float64 {
        let n = expected.Length
        if n == 0 {
            return 0.0
        }
        var sumNll = 0.0
        for i in 0 ... n {
            let pTrue = if hasReverse[i] {
                DecisionMath.NoulFromPermutedLogits(
                    fwdTrue[i],
                    fwdFalse[i],
                    revTrue[i],
                    revFalse[i],
                    temperature,
                    logitBias
                )
            } else {
                DecisionMath.NoulFromBinaryLogits(fwdTrue[i], fwdFalse[i], temperature, logitBias)
            }
            let pGold = if expected[i] {
                pTrue
            } else {
                1.0 - pTrue
            }
            sumNll = sumNll - Math.Log(Math.Clamp(pGold, 1e-15, 1.0))
        }
        return sumNll / float64(n)
    }

    private func FitTemperatureViaObjective(
        minTemp float64,
        maxTemp float64,
        steps int32,
        objective(float64) -> float64,
        cancellationToken CancellationToken
    ) float64 {
        cancellationToken.ThrowIfCancellationRequested()
        let lo = if minTemp > 1e-4 {
            minTemp
        } else {
            1e-4
        }
        let hi = if maxTemp > lo {
            maxTemp
        } else {
            lo
        }
        if hi <= lo {
            return lo
        }
        let gridSteps = if steps > 2 {
            steps
        } else {
            20
        }
        var bestK = 0
        var bestTemp = lo
        var bestNll = objective(lo)
        for k in 1 ... gridSteps + 1 {
            cancellationToken.ThrowIfCancellationRequested()
            let t = lo + (hi - lo) * (float64(k) / float64(gridSteps))
            let nll = objective(t)
            if nll < bestNll {
                bestNll = nll
                bestTemp = t
                bestK = k
            }
        }

        let leftK = if bestK > 0 {
            bestK - 1
        } else {
            0
        }
        let rightK = if bestK < gridSteps {
            bestK + 1
        } else {
            gridSteps
        }
        var a = lo + (hi - lo) * (float64(leftK) / float64(gridSteps))
        var b = lo + (hi - lo) * (float64(rightK) / float64(gridSteps))
        let invPhi = (Math.Sqrt(5.0) - 1.0) / 2.0
        var c = b - invPhi * (b - a)
        var d = a + invPhi * (b - a)
        var fc = objective(c)
        var fd = objective(d)
        for iter in 0 ... 32 {
            cancellationToken.ThrowIfCancellationRequested()
            if fc < fd {
                b = d
                d = c
                fd = fc
                c = b - invPhi * (b - a)
                fc = objective(c)
            } else {
                a = c
                c = d
                fc = fd
                d = a + invPhi * (b - a)
                fd = objective(d)
            }
        }
        cancellationToken.ThrowIfCancellationRequested()
        let mid = 0.5 * (a + b)
        if objective(mid) < bestNll {
            bestTemp = mid
        }
        return Math.Clamp(bestTemp, lo, hi)
    }

    private func FitPermutedPlatt(
        fwdTrue[]float64,
        fwdFalse[]float64,
        revTrue[]float64,
        revFalse[]float64,
        hasReverse[]bool,
        expected[]bool,
        minTemp float64,
        maxTemp float64,
        maxAbsBias float64,
        steps int32,
        cancellationToken CancellationToken
    )(temperature float64, logitBias float64) {
        cancellationToken.ThrowIfCancellationRequested()
        let loT = if minTemp > 1e-4 {
            minTemp
        } else {
            1e-4
        }
        let hiT = if maxTemp > loT {
            maxTemp
        } else {
            loT
        }
        let absB = if maxAbsBias > 0.0 {
            maxAbsBias
        } else {
            4.0
        }
        let gridSteps = if steps > 4 {
            steps
        } else {
            20
        }

        var bestT = Math.Clamp(1.0, loT, hiT)
        var bestB = 0.0
        var bestNll = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, bestT, bestB)

        for tIdx in 0 ... gridSteps + 1 {
            cancellationToken.ThrowIfCancellationRequested()
            let t = loT + (hiT - loT) * (float64(tIdx) / float64(gridSteps))
            for bIdx in 0 ... gridSteps + 1 {
                let b = -absB + (2.0 * absB) * (float64(bIdx) / float64(gridSteps))
                let nll = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, t, b)
                if nll < bestNll {
                    bestNll = nll
                    bestT = t
                    bestB = b
                }
            }
        }

        let invPhi = (Math.Sqrt(5.0) - 1.0) / 2.0
        let stepT = (hiT - loT) / float64(gridSteps)
        let stepB = (2.0 * absB) / float64(gridSteps)

        for pass in 0 ... 3 {
            cancellationToken.ThrowIfCancellationRequested()
            var ba = Math.Max(-absB, bestB - stepB)
            var bb = Math.Min(absB, bestB + stepB)
            var bc = bb - invPhi * (bb - ba)
            var bd = ba + invPhi * (bb - ba)
            var fbc = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, bestT, bc)
            var fbd = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, bestT, bd)
            for iter in 0 ... 20 {
                cancellationToken.ThrowIfCancellationRequested()
                if fbc < fbd {
                    bb = bd
                    bd = bc
                    fbd = fbc
                    bc = bb - invPhi * (bb - ba)
                    fbc = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, bestT, bc)
                } else {
                    ba = bc
                    bc = bd
                    fbc = fbd
                    bd = ba + invPhi * (bb - ba)
                    fbd = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, bestT, bd)
                }
            }
            let midB = 0.5 * (ba + bb)
            let midBNll = EvaluatePermutedNoulNll(
                fwdTrue,
                fwdFalse,
                revTrue,
                revFalse,
                hasReverse,
                expected,
                bestT,
                midB
            )
            if midBNll < bestNll {
                bestNll = midBNll
                bestB = midB
            }

            var ta = Math.Max(loT, bestT - stepT)
            var tb = Math.Min(hiT, bestT + stepT)
            var tc = tb - invPhi * (tb - ta)
            var td = ta + invPhi * (tb - ta)
            var ftc = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, tc, bestB)
            var ftd = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, td, bestB)
            for iter in 0 ... 20 {
                cancellationToken.ThrowIfCancellationRequested()
                if ftc < ftd {
                    tb = td
                    td = tc
                    ftd = ftc
                    tc = tb - invPhi * (tb - ta)
                    ftc = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, tc, bestB)
                } else {
                    ta = tc
                    tc = td
                    ftc = ftd
                    td = ta + invPhi * (tb - ta)
                    ftd = EvaluatePermutedNoulNll(fwdTrue, fwdFalse, revTrue, revFalse, hasReverse, expected, td, bestB)
                }
            }
            let midT = 0.5 * (ta + tb)
            let midTNll = EvaluatePermutedNoulNll(
                fwdTrue,
                fwdFalse,
                revTrue,
                revFalse,
                hasReverse,
                expected,
                midT,
                bestB
            )
            if midTNll < bestNll {
                bestNll = midTNll
                bestT = midT
            }
        }

        return Math.Clamp(bestT, loT, hiT), Math.Clamp(bestB, -absB, absB)
    }
}
