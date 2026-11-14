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

# 2. (Optional) Download a small Qwen3-0.6B GGUF via curl, hf, or ollama:
curl -L -o qwen3-0.6b.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
# Or with Hugging Face CLI: hf download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf --local-dir .
# Or if already pulled in Ollama (`ollama pull qwen3:0.6b`), pass `--gguf qwen3:0.6b` directly

# 3. Start the server in-process using the GGUF weights (or `--gguf qwen3:0.6b`)
cider-server --port 8080 --backend llamacpp --gguf qwen3-0.6b.gguf --model qwen3:0.6b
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
| [`Cider.NET`](https://www.nuget.org/packages/Cider.NET/) | Core System One library (`DecisionClient`, `Choice`, `Score`, `Noul`, `PromptPlanner`, `DecisionMath`, `OllamaRawBackend`, `SystemOneHttpBackend`, `OllamaBlobResolver`). |
| [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/) | In-process GGUF v3 parser, byte-level BPE tokenizer, $K$-row `SelectiveLmHead`, `Qwen3ManagedBackend`, and `LlamaCppBackend` (Metal/CPU P/Invoke). Automatically restores the matching `Cider.Native.Runtime.<rid>` package. |
| `Cider.Native.Runtime.<rid>` | Prebuilt native `llama.cpp` (`v0.9.0`) shared libraries for `linux-x64`, `linux-arm64`, `win-x64`, `win-arm64`, `osx-x64`, and `osx-arm64` (Metal). |
| [`Cider.Server`](https://www.nuget.org/packages/Cider.Server/) | `cider-server` `.NET` tool serving a drop-in Jev-compatible `POST /v1/systemone` & `POST /v1/classifier` HTTP endpoint. |

```sh
dotnet add package Cider.NET
dotnet add package Cider.Native
dotnet tool install --global Cider.Server
```

## Design Document

See **[`docs/DESIGN.md`](docs/DESIGN.md)** for the full architecture and engineering specification, including:

- Mathematical formulation of the `Choice`, `Score`, and `Noul` primitives and Jev 1.13 confidence equations
- Small Qwen model investigation (`Qwen3-0.6B/1.7B/4B`, `Qwen3.5`, `Tev1-0.8B/4B`, `Mapika/decider-2b/4b`, and local `qwen3.8:27b`), including empirical findings on pure-attention vs. hybrid SSM (`qwen35`) prefix caching
- Low-level G# execution backends (direct GGUF / `libllama` Metal in-process engine, selective LM-head projection, and Ollama `/api/generate` raw prefill logprob readout)
- Target performance SLOs and measured Apple M5 Max benchmark results (`11.7 ms` p50 single decision, `38,000×` selective LM-head speedup)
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
