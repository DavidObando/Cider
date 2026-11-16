package Cider

import System
import System.Collections.Generic

// High-level orchestrator that validates requests, plans shared-prefix prompt branches,
// invokes an ILogitBackend, applies temperature calibration & permutation averaging,
// and returns strongly typed System One answers.
public class DecisionClient {
    private let backend ILogitBackend
    public var DefaultModel string = "jev-latest"
    public var DefaultOptions DecisionOptions = DecisionOptions()

    public init(logitBackend ILogitBackend, defaultModel string = "jev-latest") {
        backend = logitBackend
        DefaultModel = defaultModel
    }

    public prop Backend ILogitBackend -> backend

    // Evaluates a DecisionRequest and returns calibrated probabilities and confidences.
    public func Decide(request DecisionRequest) DecisionResponse {
        let batch = PromptPlanner.Plan(request)
        let scoreResult = backend.ScoreBatch(batch, request)

        let qCount = request.Questions.Length
        let namedAnswers = [qCount]NamedAnswer
        let answerMap = map[string, Answer]{}
        var minLabelMass = 1.0

        for qIdx in 0 ... qCount {
            let nq = request.Questions[qIdx]
            let q = nq.Definition

            // Collect branches belonging to this question
            let qBranches = List[PlannedQuestionBranch]()
            let qResults = List[BranchLogitResult]()
            for bIdx in 0 ... batch.Branches.Length {
                let b = batch.Branches[bIdx]
                if b.QuestionId == nq.Id {
                    qBranches.Add(b)
                    // Find matching result by QuestionId and PermutationIndex
                    var matched BranchLogitResult? = nil
                    for rIdx in 0 ... scoreResult.BranchResults.Length {
                        let r = scoreResult.BranchResults[rIdx]
                        if r.QuestionId == nq.Id && r.PermutationIndex == b.PermutationIndex {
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

            if qResults.Count == 0 {
                throw DecisionValidationException(
                    500,
                    "questions.${nq.Id}",
                    "Backend returned no logit results for question '${nq.Id}'"
                )
            }

            var questionMinMass = 1.0
            for rIdx in 0 ... qResults.Count {
                let mass = qResults[rIdx].ObservedLabelMass
                if mass < questionMinMass {
                    questionMinMass = mass
                }
                if mass < minLabelMass {
                    minLabelMass = mass
                }
                if mass < request.Options.MinLabelMass {
                    throw LowLabelMassException(nq.Id, mass, request.Options.MinLabelMass)
                }
            }

            let answer = BuildAnswer(q, qBranches, qResults, request.Options, questionMinMass)
            namedAnswers[qIdx] = NamedAnswer(nq.Id, answer)
            answerMap[nq.Id] = answer
        }

        let resolvedModel = if scoreResult.ModelVersion.Length > 0 {
            scoreResult.ModelVersion
        } else {
            request.Model
        }

        let resp = DecisionResponse()
        resp.Model = resolvedModel
        resp.Answers = namedAnswers
        resp.AnswerMap = answerMap
        resp.Usage = DecisionUsage(
            scoreResult.TotalInputTokens,
            0,
            scoreResult.TotalCachedTokens,
            batch.Branches.Length,
            minLabelMass
        )
        return resp
    }

    // Fail-closed evaluation: returns nil on any validation, label-mass, or backend error.
    public func TryDecide(request DecisionRequest) DecisionResponse? {
        try {
            return Decide(request)
        } catch (Exception) {
            return nil
        }
    }

    public func DecideChoice(stateText string, instructions string, options ...ChoiceOption) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("choice", Question.Choice(instructions, options))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result
    }

    public func DecideScore(stateText string, instructions string, levels ...string) Answer {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("score", Question.Score(instructions, levels))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result
    }

    public func DecideNoul(
        stateText string,
        instructions string,
        trueCriterion string? = nil,
        falseCriterion string? = nil
    ) float64 {
        let req = DecisionRequest.Create(
            DefaultModel,
            stateText,
            NamedQuestion("noul", Question.Noul(instructions, trueCriterion, falseCriterion))
        )
        req.Options = DefaultOptions
        let resp = Decide(req)
        return resp.Answers[0].Result.NoulValue
    }

    private func BuildAnswer(
        q Question,
        branches List[PlannedQuestionBranch],
        results List[BranchLogitResult],
        options DecisionOptions,
        labelMass float64
    ) Answer {
        var rawLogitsMap map[string, float64]? = nil
        if options.IncludeRawLogits && branches.Count > 0 && results.Count > 0 {
            let rm = map[string, float64]{}
            let b0 = branches[0]
            let r0 = results[0]
            let count = Math.Min(b0.Labels.Length, r0.LabelLogits.Length)
            for i in 0 ... count {
                rm[b0.Labels[i].SemanticKey] = r0.LabelLogits[i]
            }
            rawLogitsMap = rm
        }

        if q.Kind == QuestionKind.Choice {
            let n = q.Choices.Length
            let keyToIndex = map[string, int32]{}
            let orderKeys = [n]string
            for i in 0 ... n {
                let k = q.Choices[i].Key
                keyToIndex[k] = i
                orderKeys[i] = k
            }

            let accumProbs = [n]float64
            let permCount = Math.Min(branches.Count, results.Count)
            let choiceBiases[]?float64 = if options.ChoiceLabelBiases.Length > 0 {
                options.ChoiceLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, options.ChoiceTemperature, choiceBiases)
                let len = Math.Min(br.Labels.Length, probs.Length)
                for i in 0 ... len {
                    let semKey = br.Labels[i].SemanticKey
                    if keyToIndex.TryGetValue(semKey, out let origIdx) {
                        accumProbs[origIdx] = accumProbs[origIdx] + probs[i]
                    }
                }
            }

            var sumProb = 0.0
            for i in 0 ... n {
                accumProbs[i] = accumProbs[i] / float64(permCount)
                sumProb = sumProb + accumProbs[i]
            }
            if sumProb > 0.0 {
                for i in 0 ... n {
                    accumProbs[i] = accumProbs[i] / sumProb
                }
            }

            let (winIdx, topProb) = DecisionMath.TopProbability(accumProbs)
            let probMap = map[string, float64]{}
            for i in 0 ... n {
                probMap[orderKeys[i]] = accumProbs[i]
            }

            let ans = Answer()
            ans.Kind = QuestionKind.Choice
            ans.SelectedChoice = orderKeys[winIdx]
            ans.ChoiceProbabilities = probMap
            ans.ChoiceOrder = orderKeys
            ans.TopProbability = topProb
            ans.Confidence = DecisionMath.ChoiceConfidence(topProb, n)
            ans.EntropyConfidence = DecisionMath.EntropyConfidence(accumProbs)
            ans.LabelMass = labelMass
            ans.RawLogits = rawLogitsMap
            return ans
        }

        if q.Kind == QuestionKind.Score {
            let n = q.Rubric.Length
            let accumProbs = [n]float64
            let permCount = Math.Min(branches.Count, results.Count)
            let scoreBiases[]?float64 = if options.ScoreLabelBiases.Length > 0 {
                options.ScoreLabelBiases
            } else {
                nil
            }
            for pIdx in 0 ... permCount {
                let br = branches[pIdx]
                let rs = results[pIdx]
                let probs = DecisionMath.SoftmaxWithBias(rs.LabelLogits, options.ScoreTemperature, scoreBiases)
                let len = Math.Min(br.Labels.Length, probs.Length)
                for i in 0 ... len {
                    let semKey = br.Labels[i].SemanticKey
                    if Int32.TryParse(semKey, out let levelIdx) && levelIdx >= 0 && levelIdx < n {
                        accumProbs[levelIdx] = accumProbs[levelIdx] + probs[i]
                    }
                }
            }

            var sumProb = 0.0
            for i in 0 ... n {
                accumProbs[i] = accumProbs[i] / float64(permCount)
                sumProb = sumProb + accumProbs[i]
            }
            if sumProb > 0.0 {
                for i in 0 ... n {
                    accumProbs[i] = accumProbs[i] / sumProb
                }
            }

            let (_, topProb) = DecisionMath.TopProbability(accumProbs)
            let probMap = map[string, float64]{}
            let legendMap = map[string, string]{}
            for i in 0 ... n {
                let k = i.ToString()
                probMap[k] = accumProbs[i]
                legendMap[k] = q.Rubric[i]
            }

            let ans = Answer()
            ans.Kind = QuestionKind.Score
            ans.ScoreValue = DecisionMath.ExpectedScore(accumProbs)
            ans.ScoreProbabilities = probMap
            ans.ScoreLegend = legendMap
            ans.TopProbability = topProb
            ans.Confidence = DecisionMath.ScoreConfidence(accumProbs)
            ans.EntropyConfidence = DecisionMath.EntropyConfidence(accumProbs)
            ans.LabelMass = labelMass
            ans.RawLogits = rawLogitsMap
            return ans
        }

        // Noul
        var noulProb = 0.5
        if options.NoulMode == NoulScoringMode.RatingTokens1To9 {
            noulProb = DecisionMath.NoulFromRatingDigits(results[0].LabelLogits, options.NoulTemperature)
        } else {
            let (fwdTrue, fwdFalse) = ExtractBinaryNoulLogits(branches[0], results[0])
            if branches.Count >= 2 && results.Count >= 2 {
                let (revTrue, revFalse) = ExtractBinaryNoulLogits(branches[1], results[1])
                noulProb = DecisionMath.NoulFromPermutedLogits(
                    fwdTrue,
                    fwdFalse,
                    revTrue,
                    revFalse,
                    options.NoulTemperature,
                    options.NoulLogitBias
                )
            } else {
                noulProb = DecisionMath.NoulFromBinaryLogits(
                    fwdTrue,
                    fwdFalse,
                    options.NoulTemperature,
                    options.NoulLogitBias
                )
            }
        }

        let topNoulProb = Math.Max(noulProb, 1.0 - noulProb)
        let binaryProbs = []float64{noulProb, 1.0 - noulProb}

        let ans = Answer()
        ans.Kind = QuestionKind.Noul
        ans.NoulValue = noulProb
        ans.TopProbability = topNoulProb
        ans.Confidence = DecisionMath.ChoiceConfidence(topNoulProb, 2)
        ans.EntropyConfidence = DecisionMath.EntropyConfidence(binaryProbs)
        ans.LabelMass = labelMass
        ans.RawLogits = rawLogitsMap
        return ans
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
}
