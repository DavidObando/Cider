# Cider

[![build](https://github.com/DavidObando/Cider/actions/workflows/build.yml/badge.svg)](https://github.com/DavidObando/Cider/actions/workflows/build.yml)
[![Cider.NET](https://img.shields.io/nuget/v/Cider.NET.svg?label=Cider.NET)](https://www.nuget.org/packages/Cider.NET/)
[![Cider.Native](https://img.shields.io/nuget/v/Cider.Native.svg?label=Cider.Native)](https://www.nuget.org/packages/Cider.Native/)
[![Cider.Server](https://img.shields.io/nuget/v/Cider.Server.svg?label=Cider.Server)](https://www.nuget.org/packages/Cider.Server/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A low-level System One decision model library for .NET, written in [G#](https://github.com/DavidObando/gsharp).**

Cider brings [Jev](https://typesafe.ai/)-style bounded probabilistic decisions (`Choice`, `Score`, and `Noul`) to .NET using small **Qwen** models (`0.6B`–`4B`, plus `27B` teacher support) running **in-process via direct GGUF weight loading** or **via Ollama / SystemOne HTTP endpoints**.

Instead of generating and parsing free-form text token by token, Cider performs a **single prefill forward pass**, reuses shared context prefixes across questions, and reads the next-token logits directly over permitted option labels to return calibrated probability distributions and confidence scores in milliseconds.

## TL;DR

Spin up a local, Jev-compatible `/v1/systemone` decision server backed by a small Qwen model (`Qwen3-0.6B`) loaded directly in-process via `libllama`, and query all three decision primitives (`choice`, `score`, and `noul`) in a single request:

```sh
# 1. Install the server tool
dotnet tool install --global Cider.Server

# 2. Pull the small Qwen3-0.6B model via Ollama
ollama pull qwen3:0.6b

# 3. Start the server in-process using the local Ollama GGUF blob
cider-server --port 8080 --backend llamacpp --gguf qwen3:0.6b --model qwen3:0.6b
```

Then in another terminal, send a structured decision request to `POST /v1/systemone`:

```sh
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3:0.6b",
    "state": "Hi, I was charged twice on invoice #912 and my Stripe webhook is returning HTTP 500. Please refund the duplicate charge ASAP.",
    "questions": {
      "department": {
        "type": "choice",
        "instructions": "Which team should handle this ticket first?",
        "criteria": {
          "billing": "Invoices, duplicate charges, and refunds",
          "technical": "API errors, webhooks, and outages",
          "sales": "Pricing and plan upgrades"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "How urgent is this customer request?",
        "criteria": [
          "Low: general question, no impact",
          "Medium: minor issue or billing inquiry",
          "High: time-sensitive billing or production error"
        ]
      },
      "refund_requested": {
        "type": "noul",
        "instructions": "Is the customer explicitly asking for a refund?",
        "criteria": {
          "true": "Customer asks for money back or a refund",
          "false": "No refund is requested"
        }
      }
    }
  }' | jq .
```

## NuGet Packages

| Package | Description |
| --- | --- |
| [`Cider.NET`](https://www.nuget.org/packages/Cider.NET/) | Core System One library (`DecisionClient`, `Choice`, `Score`, `Noul`, `PromptPlanner`, `DecisionMath`, `CalibrationWorkflow`, `CalibrationProfile`, `IModelIdentityProvider`, `IEmbeddingBackend`, `EmbeddingMath`, `OllamaRawBackend`, `SystemOneHttpBackend`, `OllamaBlobResolver`). |
| [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/) | In-process GGUF v3 parser, byte-level BPE tokenizer, $K$-row `SelectiveLmHead`, `Qwen3ManagedBackend`, `LlamaCppBackend` (decisions + isolated embeddings), and standalone `LlamaEmbedder` (CPU, Metal, Vulkan; CUDA when supplied). Reference the matching `Cider.Native.Runtime.<rid>` package too. |
| `Cider.Native.Runtime.<rid>` | Prebuilt native `llama.cpp` (`v0.9.0`) shared libraries for `linux-x64` (Vulkan), `linux-arm64`, `win-x64` (Vulkan), `win-arm64`, `osx-x64`, and `osx-arm64` (Metal). |
| [`Cider.Server`](https://www.nuget.org/packages/Cider.Server/) | `cider-server` `.NET` tool serving a drop-in Jev-compatible `POST /v1/systemone`, `POST /v1/classifier`, and OpenAI-compatible `POST /v1/embeddings` HTTP/IPC endpoint. |

```sh
dotnet add package Cider.NET
dotnet add package Cider.Native
dotnet tool install --global Cider.Server
```

## NativeAOT Compatibility

Both **`Cider.NET`** and **`Cider.Native`** are marked `<IsAotCompatible>true</IsAotCompatible>` (emitting `IsTrimmable=True` and `IsAotCompatible=True` assembly metadata) and are safe to embed in-process inside NativeAOT hosts (`<PublishAot>true</PublishAot>`) across Linux, Windows, and macOS (`x64` and `arm64`):

- Zero reflection-based JSON serialization (`JsonDocument` / `CanonicalJson` only) and zero `IL2xxx`/`IL3xxx` trim or AOT warnings across all types in both libraries.
- Pure blittable `@StructLayout(LayoutKind.Sequential)` P/Invoke interop, statically rooted unmanaged callbacks, and `NativeLibrary.SetDllImportResolver` + `AppContext.BaseDirectory` resolution.
- Verified in CI on `ubuntu-latest`, `windows-latest`, and `macos-latest` via [`test/Cider.AotSmoke`](test/Cider.AotSmoke) (publishing with `PublishAot=true`, rooting both libraries in full, treating all `IL2xxx`/`IL3xxx` diagnostics as errors, and asserting exact JIT/NativeAOT decision parity). See [ADR-0014](docs/adr/0014-native-aot-compatibility.md).

## Benchmarks & Empirical Evidence

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for reproducible cross-platform measurements (load time, RSS memory, fresh vs. warm `StateFirstV1` latency across `128–2,048` token states, 56-item accuracy/calibration, and 24-pair behavioral prompt-injection testing) on Linux x64 Vulkan GPU, Linux x64 CPU-only, and Apple M5 Max Metal, reproducible with one command:

```sh
dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release -- \
  --suite evidence --gguf <model.gguf> --llama-backend vulkan
```

## Design Document & ADRs

See **[`docs/DESIGN.md`](docs/DESIGN.md)** for the full architecture and engineering specification, and **[`docs/adr/`](docs/adr/)** for the Architecture Decision Records (starting from [`0000-template.md`](docs/adr/0000-template.md)). `docs/DESIGN.md` covers:

- Mathematical formulation of the `Choice`, `Score`, and `Noul` primitives and Jev 1.13 confidence equations
- Small Qwen model investigation (`Qwen3-0.6B/1.7B/4B`, `Qwen3.5`, `Tev1-0.8B/4B`, `Mapika/decider-2b/4b`, and local `qwen3.8:27b`), including empirical findings on pure-attention vs. hybrid SSM (`qwen35`) prefix caching
- Low-level G# execution backends (direct GGUF / `libllama` Metal/Vulkan/CPU/CUDA in-process engine, selective LM-head projection, and Ollama `/api/generate` raw prefill logprob readout)
- Target performance SLOs and legacy Apple M5 Max 12-question measurements (`11.7 ms` p50 via Ollama HTTP, `33.4 ms` p50 via in-process `llamacpp-metal`, `38,000×` selective LM-head speedup) — see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for current cross-platform load time, CPU vs. Vulkan scaling, 56-item accuracy, and behavioral injection evidence
- Four-tier test and benchmark battery for mathematical invariants, calibration (ECE/Brier), latency, and adversarial state-injection resistance

## Building, Testing & Packing

Requires the .NET 10 SDK and `Gsharp.NET.Sdk` `0.5.698` (pinned in [`global.json`](global.json)):

```sh
dotnet build Cider.slnx
dotnet test Cider.slnx
dotnet pack Cider.slnx -c Release
```

## License

Cider is open source under the [MIT License](LICENSE).
