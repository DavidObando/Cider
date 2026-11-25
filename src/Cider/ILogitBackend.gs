package Cider

import System
import System.Threading
import System.Threading.Tasks

// Mapping between a single-token model label (e.g., "A", "B", "0", "1") and the public semantic key.
public data class LabelBinding(LabelToken string, SemanticKey string, Description string? = nil)

// One rendered scoring branch for a question (or one permutation of a question).
public class PlannedQuestionBranch {
    public var QuestionId string = ""
    public var Kind QuestionKind = QuestionKind.Choice
    public var PermutationIndex int32 = 0
    public var PermutationShift int32 = 0
    public var ReversedOrder bool = false
    public var SharedPrefix string = ""
    public var QuestionSuffix string = ""
    public var AssistantPrefill string = ""
    // Compact readout boundary context (turn transition + assistant prefill) used for single-token label validation.
    public var BoundaryPrefix string = ""
    public var FullPrompt string = ""
    public var Labels[]LabelBinding = []LabelBinding{}
}

// A complete planned batch of scoring branches sharing a common state prefix.
public class PlannedPromptBatch {
    public var Model string = ""
    public var Policy PromptPolicy = PromptPolicy.PromptStructureV1
    public var LayoutName string = "chatml"
    // True when the backend should pass add_special=true when tokenizing SharedPrefix; false when SharedPrefix already begins with the layout's BOS token.
    public var AddSpecialPrefixTokens bool = true
    public var FenceNonce string = ""
    public var SharedPrefix string = ""
    public var Branches[]PlannedQuestionBranch = []PlannedQuestionBranch{}
    // Optional per-call effective UTC deadline computed by DecisionClient without mutating request.Options.
    public var EffectiveDeadline DateTimeOffset? = nil
}

// Raw logit readout for a single PlannedQuestionBranch returned by an ILogitBackend.
public class BranchLogitResult {
    public var QuestionId string = ""
    public var PermutationIndex int32 = 0
    // Logits ordered 1-to-1 with PlannedQuestionBranch.Labels
    public var LabelLogits[]float64 = []float64{}
    // Optional full-vocabulary log-sum-exp (or observed label probability sum) for LabelMass calculation
    public var ObservedLabelMass float64 = 1.0
    public var InputTokens int32 = 0
    public var CachedTokens int32 = 0
}

// Result of scoring a PlannedPromptBatch across an execution backend.
public class BatchScoreResult {
    public var ModelVersion string = ""
    public var BranchResults[]BranchLogitResult = []BranchLogitResult{}
    public var TotalInputTokens int32 = 0
    public var TotalCachedTokens int32 = 0
    // Optional state budget reported by a remote backend (e.g. SystemOneHttpBackend diagnostic headers).
    public var StateBudget StateBudgetInfo? = nil
}

// Optional token-counting and context-window capability implemented by tokenizer-backed ILogitBackends.
public interface ITokenCountingBackend {
    // Maximum context window in tokens supported by the backend, or 0 when unknown/unbounded.
    prop ContextWindowTokens int32 {
        get;
    }

    // Counts exact tokens for the given text using the backend's tokenizer.
    func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32;
}

// Optional capability implemented by model-backed ILogitBackends that can detect a default PromptLayout
// from GGUF metadata (tokenizer.chat_template / general.architecture).
public interface IPromptLayoutProvider {
    prop DetectedPromptLayout PromptLayout? {
        get;
    }
}

// Optional capability implemented by tokenizer-backed ILogitBackends that can validate all candidate
// answer labels against the readout prefill boundary before running inference.
public interface ILabelTokenValidatingBackend {
    func ValidateLabelTokens(batch PlannedPromptBatch);
}

internal shared class ModelIdentityProviderDefaults {
    public func GetModelHashAsync(provider IModelIdentityProvider, cancellationToken CancellationToken) Task[string] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[string](cancellationToken)
        }
        return Task.Run(() -> provider.GetModelHash(cancellationToken))
    }
}

// Optional capability implemented by backends that can report a stable model identifier and
// cryptographic 64-character lowercase SHA-256 hex digest of the loaded model weights.
public interface IModelIdentityProvider {
    prop ModelIdentifier string {
        get;
    }

    func GetModelHash(cancellationToken CancellationToken = default(CancellationToken)) string;

    func GetModelHashAsync(cancellationToken CancellationToken = default(CancellationToken)) Task[string] {
        return ModelIdentityProviderDefaults.GetModelHashAsync(this, cancellationToken)
    }
}

internal shared class LogitBackendDefaults {
    public func ScoreBatchAsync(
        backend ILogitBackend,
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) Task[BatchScoreResult] {
        if cancellationToken.IsCancellationRequested {
            return Task.FromCanceled[BatchScoreResult](cancellationToken)
        }
        return Task.Run(() -> backend.ScoreBatch(batch, request, cancellationToken))
    }
}

// Low-level execution backend contract that evaluates planned prompt branches and returns label logits.
public interface ILogitBackend {
    func Name() string;

    func ScoreBatch(batch PlannedPromptBatch, request DecisionRequest) BatchScoreResult;

    func ScoreBatch(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken
    ) BatchScoreResult {
        cancellationToken.ThrowIfCancellationRequested()
        return ScoreBatch(batch, request)
    }

    func ScoreBatchAsync(
        batch PlannedPromptBatch,
        request DecisionRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[BatchScoreResult] {
        return LogitBackendDefaults.ScoreBatchAsync(this, batch, request, cancellationToken)
    }
}
