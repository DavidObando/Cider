# ADR-0027: Normalize the sliding-window cache layout on capture

- **Status**: Accepted
- **Date**: 2026-12-14
- **Phase**: Native decoding
- **Related**: issue #88; [ADR-0021](0021-partial-hybrid-sequence-snapshots.md); [ADR-0022](0022-release-generation-checkpoints.md)

## Context

On models with sliding-window attention (SWA), the next-token logits after `LlamaSession.RestoreState`
differed from the logits after the capture. On Inkling 2 Mini (`inkling2_loop`), the difference was 0.29 on
CUDA and 0.0085 on Vulkan, for both partial and full restores. A rewound continuation could diverge from the
original (#88). Pure-attention and hybrid models without SWA (`qwen35`, `qwen4exp`) restored exactly.

The sequence state is not lossy. libllama's SWA cache writes only the cells inside the window, and a restore
places them again from the start of the cache. The restored sequence has the same KV values and positions,
but the cells sit at different indices and the attended length (`n_kv`, padded to 256) is shorter. Flash
attention, and the other attention kernels on some backends, reduce over the cells in chunks, so the order of
the floating-point reductions depends on the layout. The result differs in the last bits, and large models
amplify that difference.

A llama.cpp b12977 build with test fixtures confirmed this:

- The fixture models were `inkling2`, `inkling2_loop` and `gemma3` with random weights.
- The first compute node to differ after a restore is the layer's `FLASH_ATTN_EXT`: 512 KV cells before the
  restore, 256 after.
- The same fixtures through Cider's bundled runtime differ on the CPU and on Vulkan.
- A `swa_full=false` cache differs in the same way.

Cider ships the official llama.cpp binaries, so libllama cannot be changed here.

## Decision

On a model with SWA (`llama_model_n_swa > 0`), `LlamaSession.CaptureState` normalizes the live layout:

- After reading the state, it writes the partial (sliding-window and recurrent) part straight back into the
  live sequence, with `llama_state_seq_set_data_ext(PARTIAL_ONLY)`.
- A partial capture writes back the data it just read. A full capture first reads the partial part.

The round trip changes no KV value or position. It only gives the SWA cache the layout that every later
restore of this capture produces. Decoding after a restore therefore repeats decoding after the capture
exactly, for partial and full states, for repeated restores, and for rewinds to an earlier checkpoint after
later captures. Prefix lineage and outstanding partial checkpoints stay valid: the round trip is not a
`RestoreState`, so it does not reset lineage.

`LlamaSession.NormalizeOnCapture` defaults to `HasSlidingWindowAttention` and can be turned off. Models
without SWA are unaffected. `LlamaSession.SlidingWindow` exposes the window size.

After the round trip, or after any restore, the SWA cache holds only the captured window, not the history
before it. On a model with SWA, `TruncateTo` therefore refuses (returns `false`) a truncation whose next
token would attend to positions the SWA cache no longer holds. libllama keeps a sequence's positions
contiguous from `llama_memory_seq_pos_min`, so the check is llama-server's: truncating to `p` needs
`pos_min < max(0, p - n_swa + 2)`, or `pos_min == 0` (a cache that still starts at position 0 holds every
earlier position, as llama-server's checkpoint search also accepts). Before this change, such a truncation
after a restore succeeded and decoded without that history.

The tests run on two random-weight fixtures committed under `test/Cider.Tests/Fixtures`: a hybrid
`inkling2` (1.4 MB) and a pure-attention `gemma3` (0.9 MB). On them the restore tests fail without
normalization on the CPU, so CI exercises them.

## Consequences

- Rewinds on SWA models are exact. Constrained generation can reject a statement, roll back and resample from
  the same logits.
- A capture is no longer numerically transparent on SWA models. After a capture, the session differs in the
  last bits from a session that never captured, and on Inkling 2 Mini that can grow into a different greedy
  continuation. A replica that has to match a rewinding session should capture at the same positions (it can
  drop the states) and decode in the same chunks.
- Each capture on an SWA model costs an extra host-to-device write of the partial state. A full capture also
  costs an extra read. The partial state is the window cells of the SWA layers plus any recurrent state, not
  the whole KV cache.
- On a pure-attention SWA model, a capture limits truncation: after it, a sequence can only be truncated
  back to the capture point or later. To go further back, restore an earlier state.
  `TokenGenerator`'s `Truncate` checkpoints take no state copies, so the limit does not affect them. If a
  host captures state itself and a truncation then fails, the generator throws instead of decoding
  without the history.
- Non-SWA models keep their behavior and cost.
- Verification:
  - Done: the random-weight fixtures on CPU, Vulkan and CUDA.
  - Follow-up for #88 (2026-12-24): trained `inkling2_loop` on Apple M5 Max Metal, b13696,
    [Inkling 2 Mini UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1),
    `n_ctx=16384`, `n_swa=1024`. With a 15,000-token prefix followed by a short prompt, both
    partial restores and the full restore reproduced the next-token logits and 64 greedy tokens
    exactly. The later partial checkpoint also matched the uninterrupted continuation.
    Set `CIDER_TEST_INKLING_MODEL` to that GGUF and run `dotnet test Cider.slnx -c Release
    --filter FullyQualifiedName~Inkling2Loop_LongPrompt` to repeat the check.

## Alternatives considered

- **Restore into the original layout:** Rejected, because libllama's state reader places cells and the
  wrapper cannot choose their indices.
- **Report SWA models as having inexact rewinds:** Rejected as the only remedy. Hosts would lose rollback on
  these models, while a layout round trip makes rewinds exact.
- **Disable flash attention for SWA models:** Rejected. It is slower and does not cover every backend: the
  CPU path differs too.
- **`swa_full=false`:** Rejected. The window-sized cache shows the same difference.
- **Normalize only where truncation is not used (hybrid models):** Rejected. State-copy rewinds on
  pure-attention SWA models would stay inexact, and a plain restore already drops the earlier history.
  With the truncation check, that loss becomes an explicit refusal.
- **Normalize through `RestoreState(full)`:** Rejected, because a full restore resets prefix lineage and
  would invalidate outstanding partial checkpoints.
