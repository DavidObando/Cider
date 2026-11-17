package Cider.Native

import System

// Sampling settings for LlamaSampler. Temperature <= 0 selects greedy decoding (top-k, top-p,
// min-p and seed are then ignored). Otherwise the chain is top-k -> top-p -> min-p -> temperature
// -> dist(seed), matching llama.cpp's default order. A nil Seed draws a random seed.
// Grammar is GBNF text; when set, only tokens the grammar accepts can be sampled.
public class SamplingOptions {
    public var Temperature float32 = 0.0F
    public var TopK int32 = 0
    public var TopP float32 = 1.0F
    public var MinP float32 = 0.0F
    public var Seed uint32? = nil
    public var Grammar string? = nil
    public var GrammarRoot string = "root"

    // With a grammar: sample unconstrained first and run the full-vocabulary grammar pass only when
    // the token is rejected (llama.cpp's common_sampler strategy). Greedy results are identical;
    // dist results follow the same distribution when no top-k/top-p truncation applies.
    public var GrammarFastPath bool = true

    shared {
        public func Greedy() SamplingOptions -> SamplingOptions()

        public func WithTemperature(
            temperature float32,
            seed uint32? = nil,
            topK int32 = 0,
            topP float32 = 1.0F,
            minP float32 = 0.0F
        ) SamplingOptions {
            let o = SamplingOptions()
            o.Temperature = temperature
            o.Seed = seed
            o.TopK = topK
            o.TopP = topP
            o.MinP = minP
            return o
        }
    }

    public prop IsGreedy bool -> Temperature <= 0.0F

    public func WithGrammar(gbnf string, root string = "root") SamplingOptions {
        Grammar = gbnf
        GrammarRoot = root
        return this
    }

    // Throws ArgumentException for out-of-range settings.
    public func Validate() {
        if Single.IsNaN(Temperature) {
            throw ArgumentException("Temperature must be a number", "Temperature")
        }
        if TopK < 0 {
            throw ArgumentException("TopK must be >= 0 (0 disables it)", "TopK")
        }
        if !(TopP > 0.0F && TopP <= 1.0F) {
            throw ArgumentException("TopP must be in (0, 1]", "TopP")
        }
        if !(MinP >= 0.0F && MinP < 1.0F) {
            throw ArgumentException("MinP must be in [0, 1)", "MinP")
        }
        if let g = Grammar {
            if GrammarRoot.Length == 0 {
                throw ArgumentException("GrammarRoot must not be empty", "GrammarRoot")
            }
            if g.Trim().Length == 0 {
                throw ArgumentException("Grammar must not be blank; use nil for no grammar", "Grammar")
            }
        }
    }
}
