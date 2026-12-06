# Copilot Instructions for Cider

This repository implements **Cider**, a System One decision engine for .NET written in G#.

## Required ADR policy

Before finishing any PR or change set, check whether the change needs an Architecture Decision Record (ADR) under `docs/adr/`.

**Require an ADR in the same PR** when the change does any of the following:

- Adds or changes architecture, execution backends, caching, concurrency, or lifecycle rules
- Adds or changes public APIs, server wire contracts, CLI flags, or file formats
- Upgrades bundled `llama.cpp` / `ggml` runtimes, SONAMEs, P/Invoke ABI structs, or packaging layout
- Adds or changes security controls, parser validation rules, resource limits, or fail-closed behaviors
- Changes mathematical formulas, calibration contracts, or token-budgeting/truncation invariants
- Makes a non-obvious engineering trade-off that future contributors must preserve

**Do not add an ADR** for routine bug fixes, test-only changes, or internal refactors/optimizations that keep existing contracts and invariants unchanged.

### Writing an ADR

1. Check the highest existing number in `docs/adr/` and create `docs/adr/NNNN-short-kebab-title.md` using [`docs/adr/0000-template.md`](../docs/adr/0000-template.md).
2. State the context, concrete decision, consequences (positive/negative/neutral), and rejected alternatives.
3. Link related issues, PRs, `docs/DESIGN.md` sections, and related ADRs in the `Related` header.
4. If the change replaces a previous ADR, mark the old ADR `Superseded by ADR-NNNN`. If it narrows or extends an earlier ADR, cross-link it in `Related`.

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the full contributor workflow and PR checklist.

## Build and verification

- Build: `dotnet build Cider.slnx`
- Test: `dotnet test Cider.slnx`
- Preserve NativeAOT compatibility (`IsAotCompatible=true`, no reflection-based JSON, blittable P/Invoke structs) and `ExplicitConfiguration` guarantees.
