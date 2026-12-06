# ADR-0022: Release generation checkpoints early

- **Status**: Accepted
- **Date**: 2026-12-06
- **Phase**: Native decoding
- **Related**: issue #82; [ADR-0005](0005-constrained-and-checked-decoding-layer.md); [ADR-0021](0021-partial-hybrid-sequence-snapshots.md)

## Context

Generation callbacks can retain many state-copy checkpoints while accepting earlier output. Waiting
until `Run` ends to release their host state makes memory grow with checkpoints that are no longer
needed.

## Decision

`GenerationCheckpoint.Dispose()` invalidates the checkpoint, drops its sequence-state reference,
and disposes its sampler state exactly once. Restoring a disposed or otherwise invalidated
checkpoint throws. Rollback and run cleanup use the same idempotent disposal path, and remaining
checkpoints are still released automatically when the run ends.

## Consequences

Hosts can release large state copies as soon as their rollback window advances. `StateBytes`
becomes zero and `IsInvalidated` becomes true immediately. The generator may retain the small
checkpoint wrapper until its run ends, but it no longer retains the released native-state copy.

## Alternatives considered

- **Release only at the end of `Run`:** Rejected because the host cannot bound memory during a run.
- **Add a separate generator release API:** Rejected because checkpoint disposal already expresses
  ownership and supports existing `IDisposable` usage.
