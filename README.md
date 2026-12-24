# Cider

[![build](https://github.com/DavidObando/Cider/actions/workflows/build.yml/badge.svg)](https://github.com/DavidObando/Cider/actions/workflows/build.yml)
[![Cider.NET](https://img.shields.io/nuget/v/Cider.NET.svg?label=Cider.NET)](https://www.nuget.org/packages/Cider.NET/)
[![Cider.Native](https://img.shields.io/nuget/v/Cider.Native.svg?label=Cider.Native)](https://www.nuget.org/packages/Cider.Native/)
[![Cider.Server](https://img.shields.io/nuget/v/Cider.Server.svg?label=Cider.Server)](https://www.nuget.org/packages/Cider.Server/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Programmable local AI inference for .NET.**

Cider lets your application read probabilities, generate text, and compute embeddings directly from local models.
Run GGUF models in your own process with `llama.cpp`, on CPU or GPU, without starting an inference server.

| What do you need? | Use | What you get |
| --- | --- | --- |
| [Decide](#decide) which team should handle a ticket | `DecisionClient` | A choice, score, or binary probability without generating text |
| [Generate](#generate) a structured value from the ticket | `TokenGenerator` | Text you can constrain, inspect, and revise as the model writes it |
| [Embed](#embed) the ticket and help articles | `IEmbeddingBackend` | Vectors you can compare for semantic similarity |

## Why Cider?

Your code controls how much work the model does. If the valid answers are known, read their probabilities
directly. If the model needs to write something, you can [reject a continuation and rewind](#controlled-generation)
without starting over.

You can also combine all three operations. For example, embed tool descriptions to shortlist candidates,
decide which tool fits the request, then generate its arguments under a grammar. Your application owns
the shortlist, confidence threshold, validation, and whether to call the tool.

Cider is written in [G#](https://github.com/DavidObando/gsharp). Both libraries support
[NativeAOT and trimming](docs/adr/0014-native-aot-compatibility.md).

## Quick start

Use a .NET 10 console project. Install `Cider.Native` and the **matching version** of the
[runtime package for your platform](src/Cider.Native.Runtime/README.md). This example uses Linux x64
(glibc); substitute `osx-arm64` for Apple silicon or `win-x64` for Windows x64.

```sh
dotnet new console -n CiderDemo
cd CiderDemo
dotnet add package Cider.Native
dotnet add package Cider.Native.Runtime.linux-x64
ollama pull qwen3:0.6b
```

Cider reads the downloaded weights directly. Ollama need not be running during inference.
If you already have a compatible GGUF file, skip the pull and replace the model tag with its path.

Paste **one** C# example into `Program.cs` and run `dotnet run`, or see the
[equivalent G# examples](src/Cider.Native/README.md#quick-start-g).

### Decide

When the answer is one of a fixed set, ask a System One question instead of prompting for a string to parse.

```csharp
using System;
using Cider;
using Cider.Native;

using var backend = new LlamaCppBackend("qwen3:0.6b");
var client = new DecisionClient(backend, "qwen3:0.6b");
var answer = client.DecideChoice(
    "Please refund the duplicate charge on invoice #912.",
    "Which team should handle this ticket?",
    new ChoiceOption("billing", "Invoices, duplicate charges, and refunds"),
    new ChoiceOption("technical", "API errors and outages"));

Console.WriteLine($"{answer.SelectedChoice} (confidence: {answer.Confidence:F2})");
```

### Generate

Here the invoice number isn't known in advance. A grammar limits the output to `invoice=` followed
by digits and a newline. It enforces the format; your application can check the number against the ticket.

```csharp
using System;
using Cider.Native;

using var session = new LlamaSession("qwen3:0.6b");
var grammar = "root ::= \"invoice=\" [0-9]+ \"\\n\"";
using var sampler = session.CreateSampler(SamplingOptions.Greedy().WithGrammar(grammar));
var prompt = session.Tokenize("Extract the invoice number: I was charged twice for invoice #912.\n");
var result = new TokenGenerator(session, sampler).Run(prompt, new GenerationOptions { MaxTokens = 32 });

Console.WriteLine($"{result.Reason}: {result.Text}");
```

### Embed

Compare the ticket with a help article using cosine similarity. The vectors come back in input order.

```csharp
using System;
using Cider;
using Cider.Native;

using var embedder = new LlamaEmbedder("qwen3:0.6b");
var batch = embedder.Embed(["I was charged twice.", "How to dispute a duplicate charge"]);
var vectors = batch.Embeddings;
Console.WriteLine(EmbeddingMath.CosineSimilarity(vectors[0], vectors[1]));
```

## Controlled generation

A grammar can say which variable names are legal, but only your program knows which names are already
in scope. This example simulates a name collision by rejecting the first candidate. With Qwen3's
single-digit tokens, the application can checkpoint after `let v` and retry just the digit.

```csharp
using System;
using Cider.Native;

using var session = new LlamaSession("qwen3:0.6b");
var grammar = "root ::= \"let v\" [0-9] \" = 42\"";
using var sampler = session.CreateSampler(SamplingOptions.Greedy().WithGrammar(grammar));
var generator = new TokenGenerator(session, sampler);
var prompt = session.Tokenize("Bind 42 to a variable named v followed by one digit.\n");
GenerationCheckpoint? prefix = null;
string? rejected = null;

var result = generator.Run(prompt, new GenerationOptions { MaxTokens = 24, MaxRollbacks = 1 }, step =>
{
    if (generator.Text == "let v")
        prefix = generator.Checkpoint();
    else if (prefix != null && rejected == null)
    {
        rejected = generator.Text;
        generator.Mask = TokenMask.DenyTokens(step.Token);
        return StepAction.RollbackTo(prefix);
    }
    else
        generator.Mask = null;

    return StepAction.Continue;
});

Console.WriteLine($"Rejected: {rejected}. Result: {result.Text}. Rollbacks: {result.Rollbacks}");
```

Rollback restores the model sequence, grammar, and buffered output. Changing the mask prevents greedy
sampling from repeating the rejected choice. If you stream `step.TextDelta` to another system, buffer
unvalidated text there too: rollback cannot recall bytes you've already sent.

See the [native generation guide](src/Cider.Native/README.md#generation-checkpoints) for snapshots and
[speculative decoding](src/Cider.Native/README.md#speculative-decoding) with an MTP head, a smaller model,
or a [Qwen4 DFlash2 draft](src/Cider.Native/README.md#qwen4-dflash2-and-sparse-kv-offload).

## System One decisions

`Choice` selects among named options, `Score` evaluates an ordered rubric, and `Noul` estimates the
probability of a yes/no condition. You can [ask all three about the same state](src/Cider/README.md#quick-start-g).
The native backend can reuse the shared prompt prefix and reads next-token logits over permitted labels
for each question. This path never generates an answer token by token.

Confidence describes the model's distribution, not how often it will be right. Use labeled examples to
[fit a calibration profile](docs/adr/0018-packaged-calibration-workflow-and-file-format.md) for your model
and questions before choosing a threshold for automatic routing.

## Embeddings

`LlamaCppBackend.Embed` reuses decision model weights in a separate context so embedding a batch won't
disturb cached decision prefixes. For retrieval, try a dedicated embedding GGUF with `LlamaEmbedder`.
Check `batch.Provenance` before comparing stored vectors: it records the model ID and hash, pooling,
normalization, and dimensions. [Batch options](docs/adr/0019-multi-sequence-embedding-batches-and-per-row-tokens.md)
let compatible models evaluate several inputs in one native call.

## Running models

The native APIs accept a GGUF path or a local Ollama tag. For decisions, Cider can detect
[prompt layouts](docs/adr/0016-non-qwen-prompt-layouts-and-label-validation.md) for Qwen, Llama 3,
Gemma, Phi-3, and Mistral. `LlamaSession` takes the prompt tokens you supply, including any chat template.

The [native runtimes](src/Cider.Native.Runtime/README.md) support Linux (glibc and musl) and Windows on
x64 and Arm64, plus macOS on Apple silicon. Metal is bundled for Apple silicon and Vulkan for Linux glibc x64
and Windows x64. See [device selection](src/Cider.Native/README.md#gpu-backends) for CPU-only execution
or a user-supplied CUDA backend.

## NuGet packages

| Package | When to use it |
| --- | --- |
| [Cider.NET](https://www.nuget.org/packages/Cider.NET/) | Core decision APIs, calibration, embedding interfaces, vector math, and decision clients for Ollama or SystemOne HTTP endpoints. |
| [Cider.Native](https://www.nuget.org/packages/Cider.Native/) | In-process decisions, generation, and embeddings. Includes a dependency on `Cider.NET`. |
| [Cider.Native.Runtime.&lt;rid&gt;](src/Cider.Native.Runtime/README.md) | Add one matching `llama.cpp` runtime package for each deployment platform. |
| [Cider.Server](https://www.nuget.org/packages/Cider.Server/) | Optional .NET tool with bundled native runtimes for serving decisions and embeddings. |

## Serving decisions and embeddings

For clients in another process or language, start the server with the model from the quick start:

```sh
dotnet tool install --global Cider.Server
cider-server --port 8080 --backend llamacpp --gguf qwen3:0.6b --model qwen3:0.6b
```

Use the Jev-compatible `POST /v1/systemone` or `POST /v1/classifier` for decisions and the
OpenAI-compatible `POST /v1/embeddings` for embeddings. **Generation is in-process only.**
See the [three-question request](src/Cider.Server/README.md#ask-three-questions-in-one-request)
and [server guide](src/Cider.Server/README.md) for HTTP, Unix sockets, and Windows named pipes.

## Performance

Measure the operation your application uses. The [benchmark report](docs/BENCHMARKS.md) covers
decision latency, accuracy, calibration, and embedding batch throughput. The
[speculative decoding measurements](docs/adr/0029-speculative-decoding-in-token-generator.md#consequences)
show why drafting can help one prompt and slow down another.

From a source checkout, replace `model.gguf` with a model suited to each benchmark:

```sh
dotnet run --project bench/Cider.Bench -c Release -- --suite evidence --gguf model.gguf
dotnet run --project bench/Cider.Bench -c Release -- --decoding model.gguf
dotnet run --project bench/Cider.Bench -c Release -- --embedding-batch model.gguf
dotnet run --project bench/Cider.Bench -c Release -- --suite qwen4 --gguf /models/Qwen4-35B-A3B.gguf
```

## Architecture and contributing

Start with [the three inference primitives](docs/adr/0007-stateless-primitives-boundary-embeddings-and-vdm-scope.md),
the [design document](docs/DESIGN.md), and the [architecture decisions](docs/adr/).
See [CONTRIBUTING.md](CONTRIBUTING.md) for prerequisites and the contributor workflow.

```sh
dotnet build Cider.slnx
dotnet test Cider.slnx
dotnet pack Cider.slnx -c Release
```

## License

Cider is open source under the [MIT License](LICENSE).
