# Cider

**A low-level System One decision model library for .NET, written in [G#](https://github.com/DavidObando/gsharp).**

Cider brings [Jev](https://typesafe.ai/)-style bounded probabilistic decisions (`Choice`, `Score`, and `Noul`) to .NET using small **Qwen** models (`0.6B`–`4B`, plus `27B` teacher support) running **in-process via direct GGUF weight loading** or **via Ollama / SystemOne HTTP endpoints**.

Instead of generating and parsing free-form text token by token, Cider performs a **single prefill forward pass**, reuses shared context prefixes across questions, and reads the next-token logits directly over permitted option labels to return calibrated probability distributions and confidence scores in milliseconds.

## Design Document

See **[`docs/DESIGN.md`](docs/DESIGN.md)** for the full architecture and engineering specification, including:

- Mathematical formulation of the `Choice`, `Score`, and `Noul` primitives and Jev 1.13 confidence equations
- Small Qwen model investigation (`Qwen3-0.6B/1.7B/4B`, `Qwen3.5`, `Tev1-0.8B/4B`, `Mapika/decider-2b/4b`, and local `qwen3.8:27b`), including empirical findings on pure-attention vs. hybrid SSM (`qwen35`) prefix caching
- Low-level G# execution backends (direct GGUF / `libllama` Metal in-process engine, selective LM-head projection, and Ollama `/api/generate` raw prefill logprob readout)
- Target performance SLOs on Apple M5 Max (64 GB Unified Memory)
- Four-tier test and benchmark battery for mathematical invariants, calibration (ECE/Brier), latency, and adversarial state-injection resistance

## Building & Testing

Requires the .NET 10 SDK and `Gsharp.NET.Sdk` `0.5.460-g21e3f30fa3` (pinned in [`global.json`](global.json)):

```sh
dotnet build Cider.slnx
dotnet test Cider.slnx
```
