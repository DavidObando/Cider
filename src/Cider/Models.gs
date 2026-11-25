package Cider

import System
import System.Collections.Generic

// Prompt layout policy used to render State + Questions into token sequences.
public enum PromptPolicy {
    PromptStructureV1,
    Tev1,
    Decider,
    StateFirstV1
}

// Scoring mode for binary Noul questions.
public enum NoulScoringMode {
    BinaryLabels,
    RatingTokens1To9
}

// Truncation policy applied to the rendered state section when a planned prompt exceeds the context window.
public enum StateTruncationPolicy {
    Reject,
    KeepHeadAndTail,
    KeepHead,
    KeepTail
}

// Role + text message for chat-history state inputs.
public data class ChatMessage(Role string, Content string)

// Kind of state context supplied to a System One decision request.
public enum StateKind {
    Text,
    JsonText,
    Messages
}

// Represents the shared context (plain string, canonical JSON object/array text, or chat messages)
// evaluated across all questions in a decision request.
public class StateValue {
    public var Kind StateKind = StateKind.Text
    public var TextValue string = ""
    public var Messages[]ChatMessage = []ChatMessage{}

    shared {
        public func FromText(text string) StateValue {
            let s = StateValue()
            s.Kind = StateKind.Text
            s.TextValue = text
            return s
        }

        public func FromJson(json string) StateValue {
            let s = StateValue()
            s.Kind = StateKind.JsonText
            s.TextValue = json
            return s
        }

        public func FromMessages(messages[]ChatMessage) StateValue {
            let s = StateValue()
            s.Kind = StateKind.Messages
            s.Messages = messages
            return s
        }
    }
}

// Candidate option entry in a Choice question, preserving declaration order.
public data class ChoiceOption(Key string, Description string? = nil)

// Question definition for Choice, Score, or Noul judgments.
public class Question {
    public var Kind QuestionKind = QuestionKind.Choice
    public var Instructions string = ""

    // For Choice: ordered candidate options (2..255).
    public var Choices[]ChoiceOption = []ChoiceOption{}

    // For Score: ordered rubric level descriptions from lowest (0) to highest (N-1).
    public var Rubric[]string = []string{}

    // For Noul: optional criteria describing what qualifies as true vs false.
    public var TrueCriterion string? = nil
    public var FalseCriterion string? = nil

    shared {
        public func Choice(instructions string, options ...ChoiceOption) Question {
            let q = Question()
            q.Kind = QuestionKind.Choice
            q.Instructions = instructions
            q.Choices = options
            return q
        }

        public func ChoiceFromKeys(instructions string, keys ...string) Question {
            let opts = [keys.Length]ChoiceOption
            for i in 0 ... keys.Length {
                opts[i] = ChoiceOption(keys[i], nil)
            }
            let q = Question()
            q.Kind = QuestionKind.Choice
            q.Instructions = instructions
            q.Choices = opts
            return q
        }

        public func Score(instructions string, levels ...string) Question {
            let q = Question()
            q.Kind = QuestionKind.Score
            q.Instructions = instructions
            q.Rubric = levels
            return q
        }

        public func Noul(instructions string, trueCriterion string? = nil, falseCriterion string? = nil) Question {
            let q = Question()
            q.Kind = QuestionKind.Noul
            q.Instructions = instructions
            q.TrueCriterion = trueCriterion
            q.FalseCriterion = falseCriterion
            return q
        }
    }
}

// Named question entry preserving request declaration order.
public data class NamedQuestion(Id string, Definition Question)

// Per-request or per-client calibration and execution options.
public class DecisionOptions {
    public var ChoiceTemperature float64 = 1.0
    public var ScoreTemperature float64 = 1.0
    public var NoulTemperature float64 = 1.0
    public var ChoiceLabelBiases[]float64 = []float64{}
    public var ScoreLabelBiases[]float64 = []float64{}
    public var NoulLogitBias float64 = 0.0
    public var MinLabelMass float64 = 0.10
    public var Permutations int32 = 1
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
    private var layout PromptLayout? = nil
    private var explicitLayoutKey string? = nil
    public var NoulMode NoulScoringMode = NoulScoringMode.BinaryLabels
    public var IncludeRawLogits bool = false
    public var FenceNonce string? = nil
    // Optional relative timeout budget for a decision. Nil or Timeout.InfiniteTimeSpan means unbounded.
    public var Timeout TimeSpan? = nil
    // Optional absolute UTC deadline for a decision. If both Timeout and Deadline are set, the earlier one applies.
    public var Deadline DateTimeOffset? = nil
    // Policy applied when the planned prompt exceeds the context window (default Reject).
    public var StateTruncation StateTruncationPolicy = StateTruncationPolicy.Reject
    // Fraction of the state token budget assigned to the head when StateTruncation is KeepHeadAndTail (default 0.5).
    public var StateTruncationHeadRatio float64 = 0.5
    // Marker inserted where state tokens were dropped during truncation.
    public var StateTruncationMarker string = "\n...[truncated]...\n"
    // Optional caller-specified context window ceiling in tokens (takes the smaller of this and the backend's window).
    public var MaxContextTokens int32? = nil
    // Optional versioned calibration profile applied per-question_id by DecisionClient.
    public var Calibration CalibrationProfile? = nil
    // When true and Calibration is active, reject any question_id missing from the calibration profile.
    public var RequireAllQuestionsCalibrated bool = false
    // Optional explicit 64-char SHA-256 hex model hash asserted by the caller when using a CalibrationProfile
    // with a backend that does not implement IModelIdentityProvider.
    public var ExpectedModelHash string? = nil

    // Optional model-family prompt layout (e.g. PromptLayout.Llama3, PromptLayout.Gemma, or custom).
    // When nil, backends implementing IPromptLayoutProvider use their detected layout, else PromptLayout.ChatML.
    public prop Layout PromptLayout? {
        get -> layout
        set {
            layout = value
            explicitLayoutKey = nil
        }
    }

    // Convenience accessor to get or set Layout by registered name (setting nil/empty or "auto" clears Layout).
    // Preserves the exact registered key/alias used to resolve Layout for CLI and HTTP wire transport.
    public prop LayoutName string? {
        get -> explicitLayoutKey ?? layout?.Name
        set {
            if let raw = value && !string.IsNullOrWhiteSpace(raw) {
                let trimmed = raw.Trim()
                if trimmed.Equals("auto", StringComparison.OrdinalIgnoreCase) {
                    layout = nil
                    explicitLayoutKey = nil
                } else {
                    layout = PromptLayoutRegistry.Get(trimmed)
                    explicitLayoutKey = trimmed
                }
            } else {
                layout = nil
                explicitLayoutKey = nil
            }
        }
    }

    // Returns a copy of this DecisionOptions instance preserving every configuration field and registered layout key.
    public func Clone() DecisionOptions {
        let copy = DecisionOptions()
        copy.ChoiceTemperature = ChoiceTemperature
        copy.ScoreTemperature = ScoreTemperature
        copy.NoulTemperature = NoulTemperature
        copy.ChoiceLabelBiases = if ChoiceLabelBiases.Length > 0 {
            let arr = [ChoiceLabelBiases.Length]float64
            Array.Copy(ChoiceLabelBiases, arr, ChoiceLabelBiases.Length)
            arr
        } else {
            []float64{}
        }
        copy.ScoreLabelBiases = if ScoreLabelBiases.Length > 0 {
            let arr = [ScoreLabelBiases.Length]float64
            Array.Copy(ScoreLabelBiases, arr, ScoreLabelBiases.Length)
            arr
        } else {
            []float64{}
        }
        copy.NoulLogitBias = NoulLogitBias
        copy.MinLabelMass = MinLabelMass
        copy.Permutations = Permutations
        copy.Policy = Policy
        copy.layout = layout
        copy.explicitLayoutKey = explicitLayoutKey
        copy.NoulMode = NoulMode
        copy.IncludeRawLogits = IncludeRawLogits
        copy.FenceNonce = FenceNonce
        copy.Timeout = Timeout
        copy.Deadline = Deadline
        copy.StateTruncation = StateTruncation
        copy.StateTruncationHeadRatio = StateTruncationHeadRatio
        copy.StateTruncationMarker = StateTruncationMarker
        copy.MaxContextTokens = MaxContextTokens
        copy.Calibration = Calibration
        copy.RequireAllQuestionsCalibrated = RequireAllQuestionsCalibrated
        copy.ExpectedModelHash = ExpectedModelHash
        return copy
    }
}

// A complete System One decision request.
public class DecisionRequest {
    private var model string = "jev-latest"
    internal var HasExplicitModel bool = false

    public prop Model string {
        get -> model
        set {
            model = value
            HasExplicitModel = !string.IsNullOrWhiteSpace(value)
        }
    }
    public var State StateValue = StateValue.FromText("")
    public var Questions[]NamedQuestion = []NamedQuestion{}
    public var Options DecisionOptions = DecisionOptions()

    shared {
        public func Create(model string, stateText string, questions ...NamedQuestion) DecisionRequest {
            let req = DecisionRequest()
            req.Model = model
            req.State = StateValue.FromText(stateText)
            req.Questions = questions
            return req
        }
    }
}

// Strongly typed answer for Choice, Score, or Noul questions.
public class Answer {
    public var Kind QuestionKind = QuestionKind.Choice

    // Choice result fields
    public var SelectedChoice string = ""
    public var ChoiceProbabilities map[string, float64] = map[string, float64]{}
    public var ChoiceOrder[]string = []string{}

    // Score result fields
    public var ScoreValue float64 = 0.0
    public var ScoreProbabilities map[string, float64] = map[string, float64]{}
    public var ScoreLegend map[string, string] = map[string, string]{}

    // Noul result field (probability in [0, 1])
    public var NoulValue float64 = 0.0

    // Shared confidence & diagnostic metrics
    public var Confidence float64 = 0.0
    public var EntropyConfidence float64 = 0.0
    public var TopProbability float64 = 0.0
    public var LabelMass float64 = 1.0
    public var RawLogits map[string, float64]? = nil
}

// Token and cache accounting for a decision request.
public data class DecisionUsage(
    InputTokens int32,
    OutputTokens int32 = 0,
    CachedTokens int32 = 0,
    Branches int32 = 1,
    MinObservedLabelMass float64 = 1.0
)

// Token count breakdown for a planned System One decision prompt against a context window.
// When DecisionOptions.FenceNonce is "auto", callers can assign ResolvedFenceNonce back into
// DecisionOptions.FenceNonce to guarantee exact preflight-to-execution token parity.
public data class PromptTokenCount(
    ContextWindowTokens int32,
    SharedPrefixTokens int32,
    MaxBranchSuffixTokens int32,
    MaxTotalTokens int32,
    FixedOverheadTokens int32,
    StateTokens int32,
    AvailableStateTokens int32,
    BranchCount int32,
    FitsContextWindow bool,
    ResolvedFenceNonce string = ""
)

// State token budgeting and truncation summary reported on DecisionResponse.
public data class StateBudgetInfo(
    ContextWindowTokens int32 = 0,
    OriginalStateTokens int32 = 0,
    StateTokensUsed int32 = 0,
    StateTokensDropped int32 = 0,
    StateTruncated bool = false,
    Policy StateTruncationPolicy = StateTruncationPolicy.Reject,
    PromptTokensBeforeTruncation int32 = 0,
    PromptTokensAfterBudgeting int32 = 0
)

// Named answer entry preserving question declaration order.
public data class NamedAnswer(Id string, Result Answer)

// Complete System One decision response.
public class DecisionResponse {
    public var Model string = ""
    public var Answers[]NamedAnswer = []NamedAnswer{}
    public var AnswerMap map[string, Answer] = map[string, Answer]{}
    public var Usage DecisionUsage = DecisionUsage(0, 0, 0, 1, 1.0)
    public var StateBudget StateBudgetInfo = StateBudgetInfo()

    public func GetAnswer(id string) Answer? {
        if AnswerMap.TryGetValue(id, out let ans) {
            return ans
        }
        return nil
    }
}

// Validation error detail item matching TypeSafe Jev 422/400 error responses.
public data class ValidationErrorDetail(Path string, Message string)

// Thrown when a DecisionRequest violates System One schema or semantic constraints (HTTP 400 / 422).
public open class DecisionValidationException : Exception {
    public var StatusCode int32 = 422
    public var Details[]ValidationErrorDetail = []ValidationErrorDetail{}

    public init(statusCode int32, path string, message string) : base(message) {
        StatusCode = statusCode
        Details = []ValidationErrorDetail{ValidationErrorDetail(path, message)}
    }

    public init(statusCode int32, details[]ValidationErrorDetail, message string) : base(message) {
        StatusCode = statusCode
        Details = details
    }
}

// Specific reason a candidate answer label failed single-token readout-boundary validation.
public enum LabelTokenValidationFailure {
    EmptyLabel,
    NotSingleToken,
    BoundaryMerge,
    DuplicateTokenId,
    OutOfVocabRange
}

// Thrown when a candidate answer label does not map to a single distinct vocabulary token at the
// assistant prefill readout boundary (e.g., splits into 2+ tokens, produces 0 tokens, merges with
// the preceding prefill token, or collides with another candidate's token ID).
public class InvalidLabelTokenException : DecisionValidationException {
    public let LabelToken string
    public let FailureKind LabelTokenValidationFailure
    public let ActualTokenCount int32
    public let ActualTokenIds[]int32
    public let ActualTokenPieces[]string
    public let Prefill string
    public let LayoutName string
    public let ModelName string

    public init(
        labelToken string,
        failureKind LabelTokenValidationFailure,
        actualTokenCount int32,
        actualTokenIds[]?int32 = nil,
        actualTokenPieces[]?string = nil,
        prefill string = "",
        layoutName string = "",
        modelName string = "",
        message string? = nil
    )
    : base(
        422,
        if labelToken.Length > 0 {
            "labels.$labelToken"
        } else {
            "labels"
        },
        message ?? "Invalid label token '$labelToken': $failureKind (actual tokens: $actualTokenCount)"
    ) {
        LabelToken = labelToken
        FailureKind = failureKind
        ActualTokenCount = actualTokenCount
        ActualTokenIds = actualTokenIds ?? []int32{}
        ActualTokenPieces = actualTokenPieces ?? []string{}
        Prefill = prefill
        LayoutName = layoutName
        ModelName = modelName
    }
}

// Thrown when the probability mass on permitted answer labels falls below MinLabelMass (HTTP 502).
public class LowLabelMassException : Exception {
    public var QuestionId string = ""
    public var ObservedMass float64 = 0.0
    public var RequiredMass float64 = 0.0

    public init(questionId string, observedMass float64, requiredMass float64)
    : base("Question '$questionId' label mass $observedMass fell below minimum $requiredMass") {
        QuestionId = questionId
        ObservedMass = observedMass
        RequiredMass = requiredMass
    }
}

// Thrown when a decision exceeds its configured Timeout or Deadline before completing.
public class DecisionDeadlineExceededException : TimeoutException {
    public var Budget TimeSpan? = nil
    public var Deadline DateTimeOffset? = nil

    public init(message string, budget TimeSpan? = nil, deadline DateTimeOffset? = nil, innerException Exception? = nil)
    : base(message, innerException) {
        Budget = budget
        Deadline = deadline
    }
}

// Thrown when a planned decision prompt exceeds the effective context window and cannot be truncated to fit.
public class StateTooLargeException : Exception {
    public var ContextWindowTokens int32 = 0
    public var RequiredTokens int32 = 0
    public var OriginalStateTokens int32 = 0
    public var AvailableStateTokens int32 = 0

    public init(
        contextWindowTokens int32,
        requiredTokens int32,
        originalStateTokens int32 = 0,
        availableStateTokens int32 = 0,
        message string? = nil
    )
    : base(
        message ??
            "Decision prompt requires $requiredTokens tokens, exceeding context window of $contextWindowTokens tokens (state: $originalStateTokens tokens, available for state: $availableStateTokens tokens)"
    ) {
        ContextWindowTokens = contextWindowTokens
        RequiredTokens = requiredTokens
        OriginalStateTokens = originalStateTokens
        AvailableStateTokens = availableStateTokens
    }
}

// Structured classification for non-throwing DecisionClient evaluation results.
public enum DecisionStatus {
    Succeeded,
    Cancelled,
    DeadlineExceeded,
    NoAnswer,
    Failed,
    StateTooLarge
}

// Outcome returned by TryDecideAsync and TryDecideOutcome that distinguishes caller cancellation,
// deadline expiration, insufficient label mass (NoAnswer), context-window overflow (StateTooLarge),
// and other failures.
public class DecisionOutcome {
    public let Status DecisionStatus
    public let Response DecisionResponse?
    public let Error Exception?
    public let Elapsed TimeSpan

    public init(
        status DecisionStatus,
        response DecisionResponse? = nil,
        error Exception? = nil,
        elapsed TimeSpan = default(TimeSpan)
    ) {
        Status = status
        Response = response
        Error = error
        Elapsed = elapsed
    }

    public prop IsSuccess bool -> Status == DecisionStatus.Succeeded && Response != nil
    public prop IsCancelled bool -> Status == DecisionStatus.Cancelled
    public prop IsDeadlineExceeded bool -> Status == DecisionStatus.DeadlineExceeded
    public prop IsNoAnswer bool -> Status == DecisionStatus.NoAnswer
    public prop IsFailed bool -> Status == DecisionStatus.Failed
    public prop IsStateTooLarge bool -> Status == DecisionStatus.StateTooLarge
    public prop StateBudget StateBudgetInfo? -> Response?.StateBudget

    shared {
        public func Succeeded(response DecisionResponse, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.Succeeded, response, nil, elapsed)

        public func Cancelled(error Exception? = nil, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.Cancelled, nil, error, elapsed)

        public func DeadlineExceeded(error Exception? = nil, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.DeadlineExceeded, nil, error, elapsed)

        public func NoAnswer(error LowLabelMassException, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.NoAnswer, nil, error, elapsed)

        public func StateTooLarge(error StateTooLargeException, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.StateTooLarge, nil, error, elapsed)

        public func Failed(error Exception, elapsed TimeSpan = default(TimeSpan)) DecisionOutcome ->
        DecisionOutcome(DecisionStatus.Failed, nil, error, elapsed)
    }
}
