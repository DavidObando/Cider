# ADR-0029: Speculative decoding in TokenGenerator

- **Status**: Accepted
- **Date**: 2026-12-15
- **Phase**: Native decoding
- **Related**: issue #89; [ADR-0021](0021-partial-hybrid-sequence-snapshots.md); [ADR-0027](0027-normalize-sliding-window-layout-on-capture.md); [ADR-0028](0028-llama-session-context-options.md); [ADR-0030](0030-qwen4-runtime-and-drafting.md)

## Context

`TokenGenerator` decodes one token per target evaluation. llama-server decodes faster on models with an MTP
(NextN) head, such as Qwen3.5, by letting the head draft a few tokens and verifying them in one batch
(`--spec-type draft-mtp`). Hosts that compare with llama-server, such as Oats on a 27B Qwen, could not match
its decode rate.

Speculative decoding in Cider has to keep what `TokenGenerator` offers:

- the run's sampler, with its grammar, and a `Mask` that the callback may change at any token;
- a callback for every token, which can stop, take checkpoints and roll back;
- hybrid models, whose recurrent state cannot be truncated.

libllama b12977 provides the pieces llama-server uses:

- `llama_model_params.load_mtp` and contexts of type `LLAMA_CONTEXT_TYPE_MTP`;
- `llama_set_embeddings_nextn` / `llama_get_embeddings_nextn_ith` for the target's hidden state h, and
  `llama_batch_ext_set_embd_state` to feed it to the head;
- `n_rs_seq`, which keeps that many recurrent-state snapshots so that `llama_memory_seq_rm` can roll a
  hybrid model back a few positions;
- backend sampling (`llama_set_sampler`), which samples in the graph and reads back one token.

## Decision

**Verification.** `GenerationOptions.Speculative` names an `ISpeculativeDraftSource` and a draft length.

- When one token is pending, the generator asks the source for a draft and evaluates the pending token and
  the draft in one batch (`ISpeculativeTarget.EvaluateForVerification`).
- It then samples from the logits after each token, in order, with the run's sampler and `Mask`, and calls
  the callback for each sampled token, as without drafts.
- A draft token is kept while it equals the sampled token (sample and match). At the first difference, the
  rest of the draft is dropped with `TrimVerified`, and the sampled token becomes the pending token.
- The tokens are therefore the ones the target alone would sample, with any sampler, including seeded
  stochastic ones: each token draws from the sampler once, as before. The exception is that libllama's
  batched and single-token logits differ (see Exactness below).
- Logits rows are copied to the host only when sampled.
- Drafts are bounded by the target's `MaxDraftTokens` and remaining context, the remaining `MaxTokens`
  and `MaxSteps`, and the target's vocabulary. A run that fits without drafts therefore fits with them.
- An exception inside a draft, for example from the callback, leaves the target as it would without
  drafts: the tokens before the current one evaluated, the current one pending.

**Settling.** While a draft is being consumed, the target holds tokens that have not been confirmed yet.

- `Checkpoint()`, a rollback, `Stop`, the end of generation and the end of the run first drop them.
- So checkpoints, the session position after `Run`, and the pending last token are what they would be
  without drafts.
- A checkpoint therefore ends the current draft. The next step drafts again.

**Target.** `LlamaSession` implements `ISpeculativeTarget` when `LlamaContextOptions.MaxDraftTokens` is
above 0, up to 16.

- The context keeps `MaxDraftTokens` recurrent snapshots (`n_rs_seq`), so `TrimVerified` rolls a hybrid model
  back with `llama_memory_seq_rm` within the last verification.
- `MaxDraftTokens` is reported, after being capped by the batch size and the context's `n_rs_seq`.

**MTP drafting.** `LlamaContextOptions.MtpDraft` follows llama.cpp's draft-mtp in its single-head mode
(qwen35).

- The session loads the MTP layers and creates a second context of type MTP on the same model. Creation
  fails on a model without an MTP head, or when the head would share the target's cache.
- After every target decode, the session decodes the same tokens into the MTP context, each paired with
  the target's h of the token before (catch-up). It keeps the last h as the input for the next token.
- `LlamaSession.MtpDraftSource` drafts greedily from that input, chaining the head's own h, and removes
  its drafts from the MTP cache afterwards.
- The head samples on the backend when it can, so a step reads back one token instead of the
  vocabulary's logits. With `LlamaMtpDraftSource.MinProbability > 0`, it samples on the host.
- The target writes its h rows to a device buffer and the catch-up reads them there (llama.cpp's
  `dev_rows`). Only the pending row comes to the host. Without that buffer, the rows are copied as before.

**State.**

- Truncation, `TrimVerified`, `Clear` and restores follow on the MTP context.
- Within the last batch, the head's input after a trim is known from that batch's h rows.
- A truncation checkpoint keeps the head's input (`CaptureDraftState`).
- A partial `SequenceState` keeps the input. A full one also keeps the MTP cache, so drafting goes on after
  a restore.
- A full state captured without MTP leaves MTP drafting off until `Clear()`. Drafts are verified, so this
  costs only speed.

**Draft models.** `LlamaDraftModel` drafts with a separate session on a model with the same vocabulary
(llama.cpp's draft-simple).

- A run's history covers only the tokens it evaluates. `Prefix` gives the tokens the target held before,
  such as a prompt evaluated before `Run`.

- It mirrors the target sequence by truncating to the common prefix, so it must support truncation.
- Draft tokens outside the target's vocabulary are cut.

`GenerationResult` reports `DraftRounds`, `DraftedTokens`, `AcceptedDraftTokens`, `DraftAcceptance` and
`DraftMs`. A draft token counts as accepted when it matches the sampled token, even if the callback then
ends the draft, for example with a checkpoint. `Cider.Bench --speculative` compares decode rates with and
without drafts.

## Consequences

**Speed.** On Qwen3.5-0.8B Q8_0, greedy, 256 tokens, drafts of up to 4, the story prompt llama.cpp's
measurement used (acceptance 25-26%, as in llama.cpp):

| Backend | Cider, no drafts | Cider, MTP drafts | llama-server, no drafts | llama-server, draft-mtp |
| --- | ---: | ---: | ---: | ---: |
| CUDA (RTX 4060 laptop, locally built module) | 210 tok/s | 138 (132-149) tok/s | 212 tok/s | 160 (154-161) tok/s |
| Vulkan (same GPU, bundled runtime) | 193 tok/s | 54 (53-78) tok/s | 193 tok/s | 88 (84-135) tok/s |
| CPU (i7-13800H) | 39.5 tok/s | 20.9 tok/s | 43.1 tok/s | 23.4 tok/s |

- llama-server is the same release (b12977), with `--spec-type draft-mtp --spec-draft-n-max 4`.
- GPU rows: the median (range) of three rounds that alternate the two programs, both pinned to the
  P-cores. Each figure is the faster of two runs. The CPU row is a single round, not pinned, with one
  llama-server run.
- Rates without drafts agree within 2% between runs. Rates with drafts vary between runs for both
  programs, and together: the round in which llama-server drafted at 135 tok/s on Vulkan is the one where
  Cider drafted at 78. Single Cider runs on CUDA reached 162 tok/s.
- **Cider drafts more slowly than llama-server:** about 86% of its rate on CUDA and 60% on Vulkan. Both
  decode the same batches per round (one verification, one catch-up, one step per draft token), with the
  same synchronizations, so the gap is overhead around those decodes. Its source was not found. On a
  larger model the target's verification takes a larger share of each round, so the gap should matter
  less, but that was not measured.
- On this small model and prompt, drafting is a loss in llama-server too. On a code prompt, the CPU reaches
  71% acceptance and 1.22x the plain decode rate.
- Follow-up for #89 (2026-12-24, b13696, Apple M5 Max Metal): `Cider.Bench --speculative
  qwen3.8:27b-q8_0 --llama-backend metal --gpu-layers -1 --draft-max 4 --gen-tokens 128` measured
  12.7 tok/s without drafting and 20.9 tok/s with MTP. All 128 greedy tokens matched. The b13696
  `llama-server` binary, same weights, 22-token story prompt, one slot, 4,096 context, 512 batch
  and microbatch, `--spec-type draft-mtp --spec-draft-n-max 4`, reached 19.4 tok/s. Both accepted
  78/190 proposals. These are the faster of two runs per mode after warmup, excluding prefill.
  This shows comparable throughput on this host, not a CUDA comparison or a guaranteed speedup.

**Exactness.**

- On the CPU, greedy runs with and without MTP drafts gave the same 96 and 256 tokens.
- Batched kernels round differently from single-token ones:
  - on the CPU with some quantized models: up to 0.99 between a batch of 5 and a single token on Qwen3 0.6B
    Q4_K_M;
  - on CUDA and Vulkan, where logits differ by up to 0.22 on Qwen3.5-0.8B Q8_0.
- So a greedy run can part from one without drafts at a near tie: margins of 0.014 and 0.27 on the CPU
  (Qwen3 0.6B Q4_K_M), 0.10 on CUDA and 0.017 on Vulkan were observed. The drafted run then follows the
  verification batch's argmax; the bench checks that the batch row the token came from gives it.
- llama.cpp's speculative decoding has the same property. On the runs above, llama-server's output with
  draft-mtp parts from its output without drafts on CUDA and Vulkan, and is identical on the CPU.
- A verification row equals an ordinary batched `Evaluate` of the same tokens exactly, so the difference is
  libllama's. The real-model tests accept a difference only where the drafted token is the argmax of a
  verification row that can have produced it; a wrongly accepted draft fails that check.

**Other effects.**

- `n_rs_seq` makes a hybrid context keep `MaxDraftTokens` extra recurrent states. The MTP context adds a KV
  cache for the head's layer and a compute buffer.
- Drafting is opt-in, both per session (context options) and per run (`Speculative`). Existing callers are
  unaffected.

## Alternatives considered

- **Rejection sampling with draft probabilities:** Rejected for now. Sample and match is exact for any
  sampler and keeps the grammar and mask semantics. llama.cpp also defaults to it (`probabilistic = false`).
- **Copy the target's h rows to the host for the catch-up:** Kept only as the fallback. The device rows
  are what llama.cpp uses; on this laptop the difference was within the run-to-run variation.
- **Checkpoints that keep a draft going:** Rejected. A checkpoint would have to describe a position inside an
  unconfirmed draft. Settling first keeps every checkpoint as it is without drafts, at the cost of one draft
  per checkpoint.
- **Drafting from the `IDecodingEngine` interface only:** Rejected. Verification needs logits for every
  token of a batch and a rollback that works on hybrid models, which `IDecodingEngine` does not offer.
  Hence the separate `ISpeculativeTarget`.
