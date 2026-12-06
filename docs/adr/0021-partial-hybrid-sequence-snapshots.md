# ADR-0021: Partial snapshots for hybrid sequence rollback

- **Status**: Accepted
- **Date**: 2026-12-06
- **Phase**: Native decoding
- **Related**: issue #81; [ADR-0005](0005-constrained-and-checked-decoding-layer.md); [ADR-0009](0009-cross-request-prefix-reuse-and-state-first-layout.md)

## Context

Hybrid models need a saved recurrent state to roll back, but copying their entire attention KV
cache at each checkpoint grows with context length. llama.cpp can save partial state, including
recurrent and sliding-window state, while leaving ordinary attention KV in the live context.

## Decision

Keep `LlamaSession.CaptureState()` as a full, self-contained snapshot. Add an explicit
`SequenceStatePart.PartialOnly` overload and retain the part on the returned `SequenceState`.
`TokenGenerator` uses partial state for `StateCopy` on hybrid/recurrent `LlamaSession` instances;
other decoding engines and pure-attention state copies keep their existing behavior.

A partial snapshot belongs to its original session and requires the captured prefix to remain
intact. Track prefix lineage as tokens are evaluated and rewound; reject cross-session, cleared,
branched, or otherwise stale snapshots before mutating native state. Full restores conservatively
invalidate earlier partial lineage. On partial restore, first restore the native partial state,
then remove attention positions at and after the checkpoint. Clear the sequence if a native
restore or suffix removal fails.

## Consequences

Frequent hybrid checkpoints no longer copy ordinary attention KV, and repeated rollback remains
available while the prefix survives. Partial states are not independent persistent snapshots and
cannot be transferred to another session. Prefix tracking costs memory proportional to the
context length; a full snapshot remains available when portability is needed.

## Alternatives considered

- **Remove the suffix before restoring recurrent state:** Rejected because hybrid
  `llama_memory_seq_rm` can reject the operation before touching attention KV.
- **Trust the position alone:** Rejected because a different branch can have the same position.
- **Change `IDecodingEngine`:** Rejected to preserve existing engine implementations and binaries.
