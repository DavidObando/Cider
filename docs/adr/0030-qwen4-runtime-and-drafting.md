# ADR-0030: Pin llama.cpp b13696 and support Qwen4 DFlash2 and sparse KV offload

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Packaging / Native decoding / Benchmarks
- **Related**: [Design section 8](../DESIGN.md#8-generation-apis-for-constrained-and-checked-decoding-cidernative), [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md), [ADR-0015](0015-linux-musl-runtimes-and-explicit-cuda-loading.md), [ADR-0023](0023-llama-cpp-v1-1-1-runtime-upgrade-and-soname-1-abi.md), [ADR-0028](0028-llama-session-context-options.md), [ADR-0029](0029-speculative-decoding-in-token-generator.md), #92, [upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13696)

## Context

The `qwen4exp` architecture produces a normal embedding per token but carries a wider hidden state
across its hyper-connection streams for multi-token prediction (MTP). Using one width for both can
abort embedding extraction. The upstream [width fix](https://github.com/ggml-org/llama.cpp/pull/34462),
[Qwen4 DFlash2 taps](https://github.com/ggml-org/llama.cpp/pull/33695), Metal expert kernels and
[sparse cache mapping](https://github.com/ggml-org/llama.cpp/pull/34174) landed after v1.2.0.
They require a newer native ABI and a separate draft implementation.

## Decision

Pin build **b13696** (`6530e17ae042d7220bd28ae911a00053c9dca426`, ggml 1.3.0,
backend API 3, SONAME 1). Verify the five upstream archives and the source archive for the two
musl builds. [Upstream retired Intel Mac binaries](https://github.com/ggml-org/llama.cpp/pull/34402);
stop publishing and bundling `osx-x64`. Keep `osx-arm64`, both Windows architectures and all four
Linux targets. Keep the two-stage NuGet publication gate.

The 64-bit `llama_context_params` is now 184 bytes. `kv_offload_dir` at offset 128 shifts
`abort_callback` to 136 and `ctx_other` to 176. Use `llama_model_n_embd_nextn` for MTP and
`llama_model_n_embd_out` for embeddings. Require the NextN export before native initialization;
this excludes the old pin, but is not a general ABI version check. Deploy the exact paired runtime.

`LlamaContextOptions.KvOffloadDirectory` opts into native file-backed sparse K/V on Linux or macOS.
It must be an absolute existing directory. Keep its UTF-8 pointer valid through target and MTP
context initialization; libllama copies it. `LlamaContextSettings.KvOffloadDirectory` reports the
configured directory. Unsupported models must not silently run unoffloaded.

`LlamaContextOptions.DFlashModelPath` selects a separate DFlash2 GGUF by absolute path and requires
`MaxDraftTokens > 0` and `MtpDraft = false`. Expose `LlamaSession.DFlashDraftSource` through the
existing `ISpeculativeDraftSource` contract. Limit this path to `qwen4exp`: other architectures may
abort in native graph construction when asked for a missing layer input. Validate the selector,
vocabulary, layer indices and widths. Respect `dflash.target_feature_tap`; for older files identifying
Qwen4 as their base model without this key, use the mixed attention input. The tap switch in
`llama-ext.h` uses C++ linkage; pin the two exported ABI names with the runtime.

Inject evaluated target rows into the child's own cache in layer order, on-device when supported,
otherwise via host memory. Predict one anchor plus masks, walk the top-k selector lattice greedily,
and discard the speculative suffix. Bound each proposal by the trained block minus one, remaining
context, the run limit and session capacity. Only the existing target sampler can accept tokens.
Rewind the draft alongside the target. A full snapshot may restore its draft cache only in its
originating session; otherwise skip drafting until cleared. Dispose the child before its parent.

Add an opt-in [benchmark](../BENCHMARKS.md) `--suite qwen4` with `--require-mtp`, `--draft-max`,
`--workload story|code`, `--gen-tokens`, `--prefill-tokens`, `--dflash-model` and `--kv-offload-dir`. Use a local GGUF,
not a deterministic substitute. Record checks and measurements as `validation` rows in JSON and
Markdown, report skipped arms explicitly, and exit nonzero on failed checks. Run one target at a time.
Report `LlamaCppBackend.ModelFileSizeBytes` from all bound shard snapshots, not just shard one.

## Consequences

- **Positive:** Embeddings and drafting use their own correct widths. Applications can try an
  external feature-based predictor or trade memory for disk access without changing sampling policy.
- **Negative:** Intel Macs lose new runtime packages. The additional model, feature extraction and
  mapped storage can cost time or memory. Neither drafting nor offloading promises a speedup.
- **Neutral:** Defaults remain unoffloaded and non-speculative. Native interop consumers must rebuild
  against this layout. Batched verification can differ from single-token evaluation near a tie;
  the benchmark reports even these differences.

## Alternatives considered

- Staying on stable v1.2.0 misses the embedding correction and the two requested capabilities.
- Keeping an older Intel archive would mix incompatible ABIs. A private Intel build adds a third
  source-build target without an upstream binary to compare against.
- Using a conventional `LlamaDraftModel` cannot supply intermediate target features or interpret
  a DFlash2 selector. Delegating generation to `llama-server` would lose per-token host control.
