package Cider.Native

import System
import System.Collections.Generic

// A logit mask and bias applied to the raw logits before any sampler runs (including the grammar).
// Combine an allow list, a deny list, sparse additive biases and a dense additive bias vector.
// A token is a candidate when it is allowed, not denied, and its biased logit is not -infinity.
// Build a mask once and reuse it across steps; the deny flags are compiled per vocabulary size.
public class TokenMask {
    private var allowed[]?int32 = nil
    private let denied HashSet[int32] = HashSet[int32]()
    private let biases Dictionary[int32, float32] = Dictionary[int32, float32]()
    private var denseBias[]?float32 = nil
    private var compiledVocab int32 = -1
    private var deniedFlags[]?bool = nil

    shared {
        // Only these tokens may be sampled.
        public func AllowOnly(tokens ...int32) TokenMask -> TokenMask().Allow(tokens)

        // These tokens may never be sampled.
        public func DenyTokens(tokens ...int32) TokenMask -> TokenMask().Deny(tokens)
    }

    // Restricts sampling to the given tokens. Calling it again intersects with the previous list.
    public func Allow(tokens[]int32) TokenMask {
        let set = SortedSet[int32](tokens)
        if let previous = allowed {
            set.IntersectWith(previous)
        }
        let list = [set.Count]int32
        set.CopyTo(list)
        allowed = list
        return this
    }

    public func Deny(tokens[]int32) TokenMask {
        for t in tokens {
            denied.Add(t)
        }
        deniedFlags = nil
        compiledVocab = -1
        return this
    }

    // Adds bias to one token's logit. Float32.NegativeInfinity removes the token.
    public func AddBias(token int32, bias float32) TokenMask {
        if biases.TryGetValue(token, out let current) {
            biases[token] = current + bias
        } else {
            biases[token] = bias
        }
        return this
    }

    // Adds a dense bias vector (one entry per vocabulary token). Entries of -infinity remove tokens.
    public func SetDenseBias(bias[]float32) TokenMask {
        denseBias = bias
        return this
    }

    public prop AllowList[]?int32 -> allowed
    public prop DeniedCount int32 -> denied.Count
    public prop BiasCount int32 -> biases.Count
    public prop HasDenseBias bool -> denseBias != nil

    // True when this mask leaves raw logits unchanged.
    public prop IsEmpty bool -> allowed == nil && denied.Count == 0 && biases.Count == 0 && denseBias == nil

    // The biased logit for a token, or -infinity when the mask removes it.
    public func Adjust(token int32, logit float32) float32 {
        if let list = allowed {
            if Array.BinarySearch(list, token) < 0 {
                return Single.NegativeInfinity
            }
        }
        if denied.Contains(token) {
            return Single.NegativeInfinity
        }
        var value = logit
        if let dense = denseBias {
            if token >= 0 && token < dense.Length {
                value = value + dense[token]
            }
        }
        if biases.TryGetValue(token, out let b) {
            value = value + b
        }
        return value
    }

    public func IsAllowed(token int32) bool -> !Single.IsNegativeInfinity(Adjust(token, 0.0F))

    // Dense deny flags for a vocabulary, cached until the deny list changes. Nil when nothing is denied.
    public func DeniedFlags(vocabSize int32)[]?bool {
        if denied.Count == 0 {
            return nil
        }
        if compiledVocab == vocabSize {
            if let cached = deniedFlags {
                return cached
            }
        }
        let flags = [vocabSize]bool
        for t in denied {
            if t >= 0 && t < vocabSize {
                flags[t] = true
            }
        }
        deniedFlags = flags
        compiledVocab = vocabSize
        return flags
    }

    public func DenseBias()[]?float32 -> denseBias

    public func SparseBiases() Dictionary[int32, float32] -> biases

    // Writes the masked, biased logits into ids/values and returns the candidate count.
    // ids and values must hold at least logits.Length entries.
    public func Apply(logits[]float32, ids[]int32, values[]float32) int32 {
        var n = 0
        if let list = allowed {
            for t in list {
                if t >= 0 && t < logits.Length {
                    let v = Adjust(t, logits[t])
                    if !Single.IsNegativeInfinity(v) {
                        ids[n] = t
                        values[n] = v
                        n = n + 1
                    }
                }
            }
            return n
        }
        let deny = DeniedFlags(logits.Length)
        let dense = denseBias
        for t in 0 ... logits.Length {
            if let d = deny {
                if d[t] {
                    continue
                }
            }
            var v = logits[t]
            if let db = dense {
                if t < db.Length {
                    v = v + db[t]
                }
            }
            if biases.Count > 0 && biases.TryGetValue(t, out let b) {
                v = v + b
            }
            if !Single.IsNegativeInfinity(v) {
                ids[n] = t
                values[n] = v
                n = n + 1
            }
        }
        return n
    }
}
