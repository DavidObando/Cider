package Cider.Native

import System
import System.Runtime.InteropServices

// Picks tokens from next-token logits. Sample does not change sampler state; Accept commits the
// chosen token (advancing grammar and RNG-free history). CaptureState/RestoreState save and restore
// the state that must follow the KV cache on rollback (the grammar), and return nil when stateless.
public interface ITokenSampler : IDisposable {
    // Returns the sampled token, or -1 when the mask and grammar leave no admissible token.
    func Sample(logits[]float32, mask TokenMask?) int32;

    func Accept(token int32);

    func CaptureState() IDisposable?;

    func RestoreState(state IDisposable?);
}

// Owned copy of a native llama_sampler, freed on Dispose.
public class NativeSamplerState : IDisposable {
    private var handle nint

    public init(handle nint) {
        this.handle = handle
    }

    public prop Handle nint -> handle

    public func Dispose() {
        if handle != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_free(handle)
            handle = IntPtr.Zero
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }
}

// Token sampler backed by llama.cpp's sampler chain. Each step fills a pinned llama_token_data array
// from the logits, applying the TokenMask while filling, then runs the grammar sampler (if any) and
// the selection chain (greedy, or top-k/top-p/min-p/temperature/dist). The grammar is kept apart
// from the selection chain so that rollback restores grammar state but not the RNG: a retry after
// rollback draws a fresh sample instead of replaying the rejected one.
public class LlamaSampler : ITokenSampler {
    private let options SamplingOptions
    private let vocabPtr nint
    private let nVocab int32
    private var chain nint = IntPtr.Zero
    private var grammar nint = IntPtr.Zero
    private let candidates[]LlamaTokenData
    private let candidatesPtr nint
    private let single[]LlamaTokenData
    private let singlePtr nint
    private var disposed bool = false

    // vocab is the llama_vocab pointer; it is required only when options.Grammar is set.
    public init(options SamplingOptions, vocabSize int32, vocab nint) {
        options.Validate()
        if vocabSize <= 0 {
            throw ArgumentException("vocabSize must be positive", "vocabSize")
        }
        if !LlamaCppInterop.IsAvailable() {
            throw InvalidOperationException("libllama native library is not available on this machine")
        }
        LlamaCppInterop.EnsureBackendInitialized()
        this.options = options
        vocabPtr = vocab
        nVocab = vocabSize
        candidates = GC.AllocateArray[LlamaTokenData](vocabSize, pinned: true)
        candidatesPtr = Marshal.UnsafeAddrOfPinnedArrayElement(candidates, 0)
        single = GC.AllocateArray[LlamaTokenData](1, pinned: true)
        singlePtr = Marshal.UnsafeAddrOfPinnedArrayElement(single, 0)

        var chainParams = LlamaCppInterop.llama_sampler_chain_default_params()
        chainParams.no_perf = uint8(1)
        chain = LlamaCppInterop.llama_sampler_chain_init(chainParams)
        if options.IsGreedy {
            LlamaCppInterop.llama_sampler_chain_add(chain, LlamaCppInterop.llama_sampler_init_greedy())
        } else {
            if options.TopK > 0 {
                LlamaCppInterop.llama_sampler_chain_add(chain, LlamaCppInterop.llama_sampler_init_top_k(options.TopK))
            }
            if options.TopP < 1.0F {
                LlamaCppInterop.llama_sampler_chain_add(
                    chain,
                    LlamaCppInterop.llama_sampler_init_top_p(options.TopP, nuint(1))
                )
            }
            if options.MinP > 0.0F {
                LlamaCppInterop.llama_sampler_chain_add(
                    chain,
                    LlamaCppInterop.llama_sampler_init_min_p(options.MinP, nuint(1))
                )
            }
            LlamaCppInterop.llama_sampler_chain_add(chain, LlamaCppInterop.llama_sampler_init_temp(options.Temperature))
            let seed = options.Seed ?? LlamaCppInterop.LLAMA_DEFAULT_SEED
            LlamaCppInterop.llama_sampler_chain_add(chain, LlamaCppInterop.llama_sampler_init_dist(seed))
        }

        if let gbnf = options.Grammar {
            if vocab == IntPtr.Zero {
                LlamaCppInterop.llama_sampler_free(chain)
                chain = IntPtr.Zero
                throw ArgumentException("A grammar needs the model vocabulary (vocab pointer)", "vocab")
            }
            grammar = LlamaSampler.CreateGrammar(vocab, gbnf, options.GrammarRoot)
            if grammar == IntPtr.Zero {
                LlamaCppInterop.llama_sampler_free(chain)
                chain = IntPtr.Zero
                throw ArgumentException("GBNF grammar failed to parse (root '${options.GrammarRoot}')", "Grammar")
            }
        }
    }

    shared {
        // A sampler without a vocabulary (no grammar support), e.g. for logits that do not come from a model.
        public func WithoutVocabulary(options SamplingOptions, vocabSize int32) LlamaSampler ->
        LlamaSampler(options, vocabSize, IntPtr.Zero)

        private func CreateGrammar(vocab nint, gbnf string, root string) nint {
            let gPtr = Marshal.StringToCoTaskMemUTF8(gbnf)
            let rPtr = Marshal.StringToCoTaskMemUTF8(root)
            try {
                return LlamaCppInterop.llama_sampler_init_grammar(vocab, gPtr, rPtr)
            } finally {
                Marshal.FreeCoTaskMem(gPtr)
                Marshal.FreeCoTaskMem(rPtr)
            }
        }
    }

    public prop Options SamplingOptions -> options
    public prop VocabSize int32 -> nVocab
    public prop HasGrammar bool -> grammar != IntPtr.Zero

    // Seed actually used by the dist sampler (LLAMA_DEFAULT_SEED for greedy).
    public prop Seed uint32 -> LlamaCppInterop.llama_sampler_get_seed(chain)

    // Counters for the grammar fast path: how often the unconstrained pick was accepted or rejected.
    public var FastPathHits int64 = 0
    public var FastPathMisses int64 = 0

    public func Sample(logits[]float32, mask TokenMask?) int32 {
        EnsureNotDisposed()
        if logits.Length < nVocab {
            throw ArgumentException("logits has ${logits.Length} entries; expected $nVocab", "logits")
        }
        var n = Fill(logits, mask)
        if n == 0 {
            return -1
        }
        if grammar == IntPtr.Zero {
            return SelectFrom(n)
        }
        if options.GrammarFastPath {
            let first = SelectFrom(n)
            if first >= 0 && GrammarAllows(first) {
                FastPathHits = FastPathHits + 1
                return first
            }
            FastPathMisses = FastPathMisses + 1
            n = Fill(logits, mask)
        }
        n = ApplyGrammar(n)
        if n == 0 {
            return -1
        }
        return SelectFrom(n)
    }

    public func Accept(token int32) {
        EnsureNotDisposed()
        if grammar != IntPtr.Zero {
            // llama.cpp throws across the C ABI (aborting the process) when the grammar rejects an accepted token.
            if !GrammarAllows(token) {
                throw InvalidOperationException("Token $token is not allowed by the grammar in its current state")
            }
            LlamaCppInterop.llama_sampler_accept(grammar, token)
        }
        LlamaCppInterop.llama_sampler_accept(chain, token)
    }

    // True when the grammar (if any) admits token as the next token.
    public func GrammarAllows(token int32) bool {
        if grammar == IntPtr.Zero {
            return true
        }
        single[0].id = token
        single[0].logit = 0.0F
        single[0].p = 0.0F
        var arr = default(LlamaTokenDataArray)
        arr.data = singlePtr
        arr.size = nuint(1)
        arr.selected = -1L
        LlamaCppInterop.llama_sampler_apply(grammar, ref arr)
        return !Single.IsNegativeInfinity(single[0].logit)
    }

    // Clones the grammar state (nil without a grammar). The caller owns the result.
    public func CaptureState() IDisposable? {
        if grammar == IntPtr.Zero {
            return nil
        }
        return NativeSamplerState(LlamaCppInterop.llama_sampler_clone(grammar))
    }

    // Restores grammar state from a capture. The capture stays valid and can be restored again.
    public func RestoreState(state IDisposable?) {
        EnsureNotDisposed()
        if let s = state as NativeSamplerState {
            if s.Handle == IntPtr.Zero {
                throw ObjectDisposedException("NativeSamplerState")
            }
            let restored = LlamaCppInterop.llama_sampler_clone(s.Handle)
            if grammar != IntPtr.Zero {
                LlamaCppInterop.llama_sampler_free(grammar)
            }
            grammar = restored
        }
    }

    // Resets grammar and selection state (the grammar returns to its root rule).
    public func Reset() {
        EnsureNotDisposed()
        if grammar != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_reset(grammar)
        }
        LlamaCppInterop.llama_sampler_reset(chain)
    }

    private func Fill(logits[]float32, mask TokenMask?) int32 {
        guard let m = mask else {
            for t in 0 ... nVocab {
                candidates[t].id = t
                candidates[t].logit = logits[t]
                candidates[t].p = 0.0F
            }
            return nVocab
        }
        if m.IsEmpty {
            return Fill(logits, nil)
        }
        var n = 0
        if let list = m.AllowList {
            for t in list {
                if t >= 0 && t < nVocab {
                    let v = m.Adjust(t, logits[t])
                    if !Single.IsNegativeInfinity(v) {
                        candidates[n].id = t
                        candidates[n].logit = v
                        candidates[n].p = 0.0F
                        n = n + 1
                    }
                }
            }
            return n
        }
        let deny = m.DeniedFlags(nVocab)
        let dense = m.DenseBias()
        let sparse = m.SparseBiases()
        let hasSparse = sparse.Count > 0
        for t in 0 ... nVocab {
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
            if hasSparse && sparse.TryGetValue(t, out let b) {
                v = v + b
            }
            if !Single.IsNegativeInfinity(v) {
                candidates[n].id = t
                candidates[n].logit = v
                candidates[n].p = 0.0F
                n = n + 1
            }
        }
        return n
    }

    // Runs the grammar over the first n candidates and compacts away the rejected ones.
    private func ApplyGrammar(n int32) int32 {
        var arr = default(LlamaTokenDataArray)
        arr.data = candidatesPtr
        arr.size = nuint(n)
        arr.selected = -1L
        LlamaCppInterop.llama_sampler_apply(grammar, ref arr)
        if arr.data != candidatesPtr {
            throw InvalidOperationException("grammar sampler replaced the candidate buffer")
        }
        let size = int32(arr.size)
        var kept = 0
        for i in 0 ... size {
            if !Single.IsNegativeInfinity(candidates[i].logit) {
                if kept != i {
                    candidates[kept] = candidates[i]
                }
                kept = kept + 1
            }
        }
        return kept
    }

    // Runs the selection chain over the first n candidates and returns the selected token id.
    private func SelectFrom(n int32) int32 {
        var arr = default(LlamaTokenDataArray)
        arr.data = candidatesPtr
        arr.size = nuint(n)
        arr.selected = -1L
        arr.sorted = uint8(0)
        LlamaCppInterop.llama_sampler_apply(chain, ref arr)
        if arr.selected < 0L || arr.selected >= int64(arr.size) || arr.data == IntPtr.Zero {
            return -1
        }
        // Samplers may reorder or replace the array; read the selected entry through the returned pointer.
        let offset = int32(arr.selected) * 12
        let id = Marshal.ReadInt32(arr.data, offset)
        let logitBits = Marshal.ReadInt32(arr.data, offset + 4)
        if Single.IsNegativeInfinity(BitConverter.Int32BitsToSingle(logitBits)) {
            return -1
        }
        return id
    }

    private func EnsureNotDisposed() {
        if disposed {
            throw ObjectDisposedException("LlamaSampler")
        }
    }

    public func (IDisposable) Dispose() {
        Dispose()
    }

    public func Dispose() {
        if disposed {
            return
        }
        disposed = true
        if grammar != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_free(grammar)
            grammar = IntPtr.Zero
        }
        if chain != IntPtr.Zero {
            LlamaCppInterop.llama_sampler_free(chain)
            chain = IntPtr.Zero
        }
    }
}
