# Contributing to Cider

Thank you for contributing to Cider.

## Prerequisites

- .NET 10 SDK (pinned in [`global.json`](global.json))
- `Gsharp.NET.Sdk` (restored automatically via NuGet)

## Build and test

```sh
dotnet build Cider.slnx
dotnet test Cider.slnx
```

If you change NativeAOT-sensitive code or native interop, also verify `test/Cider.AotSmoke`.

## Architecture Decision Records (ADRs)

Important changes must include an ADR in [`docs/adr/`](docs/adr/) in the **same pull request**.

### When to add or update an ADR

Write a new ADR when a change introduces or alters any of the following:

- Architecture, module boundaries, or execution paths (for example, native vs. managed engines, caching, or concurrency models)
- Public APIs, wire protocols, CLI flags, or file formats
- Bundled native runtime versions, SONAMEs, ABI structs, or packaging layout
- Security boundaries, input validation invariants, resource caps, or fail-closed error behavior
- Mathematical definitions, calibration contracts, or budgeting/truncation invariants
- Any non-obvious trade-off that future contributors or agents need to know

You do **not** need an ADR for routine bug fixes, test-only additions, documentation typos, or internal refactors and optimizations that preserve existing contracts and invariants.

### How to write an ADR

1. Copy [`docs/adr/0000-template.md`](docs/adr/0000-template.md).
2. Name the file `docs/adr/NNNN-short-kebab-title.md` using the next sequential number.
3. Fill in **Status**, **Date**, **Phase**, **Related** (issues, PRs, `docs/DESIGN.md` sections, and related ADRs), **Context**, **Decision**, **Consequences**, and **Alternatives considered**.
4. Keep the decision concrete and concise. Record what changed, why, what trade-offs it creates, and what alternatives were rejected.
5. If your change replaces an earlier ADR, update the earlier ADR's status to `Superseded by ADR-NNNN` and link both documents. If it refines an earlier ADR without replacing it, link the earlier ADR in **Related** and explain the refinement.

## Pull request checklist

- [ ] Code builds cleanly with `dotnet build Cider.slnx`
- [ ] Focused tests cover new or changed behavior and `dotnet test Cider.slnx` passes
- [ ] An ADR is added or updated in `docs/adr/` when the change meets the ADR criteria above
- [ ] Directly related documentation (`README.md`, package READMEs, `docs/DESIGN.md`) is updated if affected
