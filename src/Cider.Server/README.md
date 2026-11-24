# Cider.Server

**Drop-in Jev-compatible `POST /v1/systemone` and `POST /v1/classifier` HTTP server tool for .NET, powered by [`Cider.NET`](https://www.nuget.org/packages/Cider.NET/) and [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/).**

## Installation

Install as a global `.NET` tool:

```sh
dotnet tool install --global Cider.Server
```

The tool includes native llama.cpp libraries for Linux, Windows, and macOS on x64 and ARM64.
The `llamacpp` backend uses the bundled runtime; no separate llama.cpp installation is required.

Source builds also stage the selected RID runtime and copy it to the server output directory.
The first build needs network access to download the native archive; later builds reuse it.

## Usage

```sh
# (Optional) Download a small Qwen3-0.6B GGUF file directly (or pass an Ollama tag like `qwen3:0.6b`)
curl -L -o qwen3-0.6b.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf

# Start the /v1/systemone server in-process using the GGUF weights
cider-server --port 8080 --backend llamacpp --gguf qwen3-0.6b.gguf --model qwen3:0.6b

# Or run a self-contained deterministic smoke test
cider-server --self-test

# Check native library loading and initialization, then run the deterministic smoke test (no model needed)
cider-server --self-test --backend llamacpp
```

GPU selection (llama.cpp backend): `--gpu-layers N` (default `-1`, all), `--llama-backend auto|cpu|vulkan|cuda|metal`,
`--llama-device Vulkan1`, `--require-gpu` (fail instead of falling back to the CPU), and `--list-devices` to print the
loaded backends and devices. The startup banner prints where the model was placed.

Prompt policy & cross-request prefix cache: `--policy v1|state-first-v1|tev1|decider` (use `state-first-v1` to share
the evaluated `System + State` KV prefix across consecutive requests with different questions), `--fence-nonce process|<hex>|auto`,
`--no-prefix-cache`, `--prefix-cache-entries N`, and `--prefix-cache-max-mb N`.

Context window, concurrency, thread control & state budgeting: `--context-size N` (alias `--n-ctx N`, default `8192`
for `llamacpp`), `--context-pool-size N` (alias `--concurrency N`, default `1`, must be `>= 1` — allocates `N`
independent single-sequence `llama_context` slots sharing one loaded model for concurrent decisions), `--threads N` and
`--threads-batch N` (`llamacpp` backend only, `>= 1` when specified — maps to llama.cpp `n_threads` / `n_threads_batch`
per context slot; omitted uses llama.cpp's default or pool-divided budget, and effective counts appear in the startup
banner), `--state-truncation reject|middle|head|tail` (default `reject`), and `--state-truncation-head-ratio <0..1>`
(default `0.5`). Pass `--help` / `-h` to print all CLI flags.

## Endpoints & Wire Contract

- `POST /v1/systemone` and `POST /v1/classifier`: Evaluates `choice`, `score`, and `noul` questions over a shared `state` or `messages` payload.
- `GET /v1/models`: Returns the served model inventory in OpenAI list format.
- `GET /health`: Health probe returning `{"status":"ok","model":"..."}`.
- **Diagnostic Headers**: `x-systemone-label-mass`, `x-systemone-branches`, `x-systemone-cached-tokens`, `x-systemone-state-tokens-used`, `x-systemone-state-tokens-dropped`, `x-systemone-state-truncated`, `x-systemone-state-truncation-policy`, and `x-systemone-context-window-tokens` (when bounded).
- **Error Semantics**: Returns Jev 1.13-compatible `400` / `422` validation `detail` arrays, `401` on invalid Bearer token, `413` (`code: "state_too_large"` with token budget counts) when the planned prompt exceeds the context window under `reject` (or fixed overhead exceeds the window), `499` on cancelled requests, `502` on low label mass, `504` when a request exceeds `--request-timeout-ms` or the `X-SystemOne-Timeout-Ms` header, and `529` (`Retry-After: 1`) when concurrent requests exceed `--max-inflight`.

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
