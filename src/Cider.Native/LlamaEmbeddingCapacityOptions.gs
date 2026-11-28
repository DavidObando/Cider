package Cider.Native

// Allocation-time options for a standalone embedder, separate from per-request packing and per-input nCtx.
public class LlamaEmbeddingCapacityOptions {
    // Zero preserves the legacy allocation. Nonzero requests this total native context/batch/microbatch capacity.
    // Must be >= the resolved nCtx and <= MaxTotalTokens. Currently expanded allocation is supported only for
    // audited gemma-embedding2 models without context-dependent RoPE scaling; other models retain legacy capacity.
    public var TotalTokens uint32 = 0U

    shared {
        public const MaxTotalTokens uint32 = 16384U
    }
}
