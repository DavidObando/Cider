# Cider.Native

**In-process GGUF v3 weight loader, selective $K$-row LM-head engine, and `libllama` Metal/CPU backend for [`Cider.NET`](https://www.nuget.org/packages/Cider.NET/).**

`Cider.Native` runs System One decisions (`Choice`, `Score`, `Noul`) directly in-process from `.gguf` files or local Ollama model blobs (`~/.ollama/models/blobs/`) without requiring an external inference server.

## Installation

```sh
dotnet add package Cider.Native
```

## Key Components

- **`LlamaCppBackend`**: Direct `@DllImport("llama")` P/Invoke backend supporting Apple Metal 4 GPU offload (`nGpuLayers = -1`) and CPU execution. Evaluates the shared `System + State` prefix once on `seq_id = 0` and reuses/branches prefix KV and recurrent SSM states (`llama_memory_seq_rm` / `llama_state_seq_get_data_ext`) across all question suffixes.
- **`SelectiveLmHead`**: Projects the final normalized hidden state $h_{\text{last}} \in \mathbb{R}^d$ **only** against the $K \le 255$ permitted option token rows (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) rather than all `151,936` vocabulary rows (~`38,000×` output-head speedup).
- **`GgufFile` & `GgufTokenizer`**: Zero-dependency memory-mapped GGUF v2/v3 parser and byte-level BPE tokenizer with Qwen ChatML special-token support.
- **`Qwen3ManagedBackend`**: Pure managed G# GGUF execution backend powered by `SelectiveLmHead`.

## Quick Start (G#)

```gsharp
package Demo

import Cider
import Cider.Native
import System

// Resolves local Ollama GGUF blob for "qwen3:0.6b" automatically without needing `ollama serve`
using let backend = LlamaCppBackend("qwen3:0.6b", nGpuLayers: -1)
let client = DecisionClient(backend, "qwen3:0.6b")

let pRefund = client.DecideNoul(
    "Returns are allowed within 30 days. Purchase was 12 days ago.",
    "Is this purchase eligible for a return?"
)
Console.WriteLine("P(eligible) = $pRefund")
```

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
