# ADR-0020: Identify the loaded native runtime

- **Status**: Accepted
- **Date**: 2026-12-06
- **Phase**: Native runtime
- **Related**: issue #80; [ADR-0003](0003-per-rid-native-runtime-packages-and-two-stage-publish.md); [ADR-0014](0014-native-aot-compatibility.md)

## Context

The managed package's expected llama.cpp release does not identify a runtime supplied by the host.
Persistent caches need the version and commit reported by the loaded native libraries, as well as
the paths of the actual core libraries and registered backend modules.

## Decision

Expose a `LlamaRuntime.Identity()` snapshot. Read `llama_version`, `ggml_version`, and `ggml_commit`
from the loaded libraries where those exports exist. Report the expected release separately. A
known llama.cpp build tag can be inferred from the ggml commit; an unknown or missing commit does
not become the expected tag by default. This inference is not proof that independently supplied
llama and ggml binaries were built together.

The Alpine runtime build records the commit of its pinned source archive in ggml, since a source
tarball has no Git metadata. Older Alpine packages without that information remain unknown.

Resolve library paths from addresses in the loaded modules using the operating-system loader.
Prefer symbols from libllama's dependency graph over unrelated neighboring library files.
Resolve registry accessors from the same loaded dependencies, using loaded DLL handles on Windows.
Report registered backend names with their module paths, not every candidate file in a directory.
Use `nil` for information the runtime or operating system cannot provide. Identity is a snapshot:
capture it again after loading more backends. The implementation uses NativeAOT-compatible interop.

## Consequences

Hosts can distinguish known bundled and older runtimes without trusting the managed package
version. Custom builds, replaced files, and missing exports require the host to decide whether
the available identity is sufficient for persistence; paths and source commits are not binary
hashes. The known-build mapping must be maintained as bundled releases change.

## Alternatives considered

- **Report only the expected release:** Rejected because hosts can load a different native runtime.
- **Enumerate library files on disk:** Rejected because candidates need not be loaded or registered.
- **Guess unknown build tags:** Rejected because the native version exports do not contain the
  llama.cpp `bNNNNN` tag.
