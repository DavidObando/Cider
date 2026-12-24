# Cider Evidence & Cross-Platform Benchmarks

This document publishes reproducible empirical measurements for Cider across **model load time**, **resident memory (RSS)**, **decision latency vs. state length** (fresh prefill vs. warm `StateFirstV1` prefix reuse and 3-question fan-out), **56-item accuracy & calibration**, and **24-pair behavioral prompt-injection testing**.

Every number in this document was measured directly on real hardware using `bench/Cider.Bench` (except clearly cited Apple M5 Max Metal numbers from [`docs/DESIGN.md`](DESIGN.md) §5.4). Platforms that have not yet been executed on real hardware (such as Windows x64 CPU/Vulkan) are marked **Pending** with the exact one-command CLI to reproduce and record them.

---

## 1. One-Command Reproduction

Build once in `Release`, then run `--suite evidence` (runs `perf` + `quality` + `injection`) or individual suites (`--suite perf|quality|injection|all`):

```sh
dotnet build Cider.slnx -c Release -graph
```

| Environment | One-Command Reproduction |
| --- | --- |
| **Linux x64 — Vulkan GPU** | `dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --suite evidence --gguf <model.gguf> --llama-backend vulkan --state-lengths 128,512,1024,2048 --iterations 7 --markdown out/evidence.md --json out/evidence.json` |
| **Linux x64 — CPU-only** | `dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --suite evidence --gguf <model.gguf> --llama-backend cpu --state-lengths 128,512,1024,2048 --iterations 7 --markdown out/evidence.md --json out/evidence.json` |
| **Windows x64 — CPU-only** | `dotnet run --project bench\Cider.Bench\Cider.Bench.gsproj -c Release --no-build -- --suite evidence --gguf <model.gguf> --llama-backend cpu --state-lengths 128,512,1024,2048 --iterations 7 --markdown out\evidence.md --json out\evidence.json` |
| **Windows x64 — Vulkan GPU** | `dotnet run --project bench\Cider.Bench\Cider.Bench.gsproj -c Release --no-build -- --suite evidence --gguf <model.gguf> --llama-backend vulkan --state-lengths 128,512,1024,2048 --iterations 7 --markdown out\evidence.md --json out\evidence.json` |
| **macOS Apple Silicon — Metal** | `dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --suite evidence --gguf <model.gguf> --llama-backend metal --state-lengths 128,512,1024,2048 --iterations 7 --markdown out/evidence.md --json out/evidence.json` |
| **Weight-free CI Smoke Run** | `dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --suite evidence --backend deterministic` |

Useful tuning flags: `--llama-device <Vulkan0|Vulkan1|CUDA0>`, `--threads <N>`, `--threads-batch <N>`, `--context-pool-size <N>`, `--layout <chatml|llama3|gemma|auto>`, `--gpu-layers <N>`.

### Qwen4-35B-A3B GGUF validation (opt-in; measurements pending)

`--suite qwen4` is separate from `all` and `evidence`. Supply your own **absolute local path** to a Qwen4-35B-A3B GGUF. The suite requires the native backend and a `qwen4*` architecture, not a filename match; verify the exact model variant and quantization against the reported name and SHA-256 prefix. There is no download, tag lookup or deterministic substitute.

```sh
dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- \
  --suite qwen4 --gguf /models/Qwen4-35B-A3B.gguf --llama-backend metal \
  --state-lengths 128,1024 --iterations 3 --gen-tokens 64 --draft-max 4 \
  --markdown out/qwen4.md --json out/qwen4.json
```

Choose the backend for your host. Start with `--iterations 1 --state-lengths 128` for a smoke test. For a larger run, change the state lengths to `128,8192` and append `--prefill-tokens 8192` to **also** prepend that many deterministic filler tokens to the generation prompt. Context sizes grow with the workload; check available memory before increasing lengths. The decision backend is released before generation, and generation sessions run one at a time.

- **Decisions:** Uses the existing `perf` suite, including fresh and follow-up decisions and three-question fan-out. Checks timed answers for the requested kinds, valid choices, finite and normalized distributions, bounded scores/probabilities and no state truncation. These are integrity checks, not an accuracy score; use `--suite quality` for the labeled corpus. Read actual state and cached-token counts rather than assuming prefix reuse on a hybrid model.
- **Embeddings:** Two fixed inputs through the same loaded backend. Checks dimensions, unit norms (tolerance `0.0001`) and repeatability (minimum cosine vs warmup `0.999`). Reports batch latency and rows/s.
- **Generation:** `--workload story` (default) reuses the greedy `--speculative` lighthouse prompt. `--workload code` asks for C# binary search. Both use a fixed token budget (default 64, EOG does not stop the run). Each session warms up once with the full prompt and up to 16 output tokens. Every iteration clears the session. Prefill times prompt evaluation; decode times the generator including sampling and any verification, excluding prefill. Rates use p50 time. All timed output must be nonempty, have the requested length and match the first greedy token IDs exactly. A mismatch reports the first divergent index, even when floating-point differences may be responsible.
- **MTP:** Automatically runs with the model's own NextN head if advertised; add `--require-mtp` to fail instead of skipping an absent head. If managed metadata inspection is unavailable, the suite attempts native MTP rather than silently skipping it. `--draft-max` defaults to 4. Missing verification rounds or proposals fail; acceptance is total accepted / total drafted across timed iterations only. Zero acceptance is distinct from no proposals.
- **Optional comparisons:** Append `--dflash-model /models/compatible-dflash2.gguf` and/or `--kv-offload-dir /absolute/existing/directory` (Linux/macOS). DFlash2 uses a separate draft GGUF, never combined with MTP. The KV arm requests sparse offload for otherwise ordinary greedy generation. A successful request does not establish how much KV was actually evicted. Compare only matching placements and context settings. RSS samples are process snapshots, not peak memory, device memory or disk usage.

The report includes the reproduction command, model and runtime provenance, placement, decision load/RSS, and per-workload `PASS`, `FAIL` or `SKIP` with reasons and numeric metrics (`validation` in JSON). Warmups are excluded from p50/p95. A failed check or requested comparison exits nonzero; setup failures such as a missing target are reported on stderr before a report can be written. Unrequested comparisons are skipped. Use the first GGUF shard; the target size and model hash cover all shards.

### Qwen4-35B-A3B on Apple M5 Max (2026-12-24)

Measured with Cider on a shared 64 GiB M5 Max, macOS 27.3 Arm64, Metal, all layers offloaded,
4/4 threads, `b13696` (`6530e17ae`, ggml 1.3.0). The
[pinned Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
contains the two `UD-Q4_K_M` shards (combined Cider model hash prefix `3de5b72de7b4`), the integrated
MTP head and `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (`641fb7844ce5`). Use the two paths below
relative to the downloaded revision, with `MODEL_DIR` an absolute path.

```sh
dotnet bench/Cider.Bench/bin/Release/net10.0/Cider.Bench.dll --suite qwen4 \
  --gguf "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --dflash-model "$MODEL_DIR/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" \
  --llama-backend metal --threads 4 --threads-batch 4 --require-mtp --kv-offload-dir /tmp \
  --state-lengths 128,1024 --iterations 3 --draft-max 4 --gen-tokens 64 --workload story
```

For the 1,024-token state the median fresh decision took 1,366.8 ms, versus 283.9 ms for a
follow-up with 1,251 cached input tokens. The separate two-row embedding batch returned
2,048 dimensions in 48.8 ms (median). These are not quality or retrieval measurements.

With `--state-lengths 128,8192 --prefill-tokens 8192` the 8,192-token state took 7,662.6 ms
fresh and 6,684.4 ms for a follow-up. That follow-up reported **zero cached tokens**.
For the code run, change only `--workload story` to `--workload code` in the short command.
All modes matched their workload's greedy baseline for all 64 output tokens in every timed iteration.

| Prompt | Greedy tok/s | MTP tok/s (acceptance) | DFlash2 tok/s (acceptance) | File-backed KV tok/s |
| --- | ---: | ---: | ---: | ---: |
| C# binary search, 35 tokens | 57.3 | 113.4 (77.0%) | 174.8 (92.5%) | 38.9 |
| Story, 22 tokens | 54.6 | 49.5 (31.8%) | 52.9 (24.6%) | 41.9 |
| Story, 8,214 tokens | 60.2 | 47.5 (21.5%) | 54.6 (22.9%) | 19.9 |

These are **decode-only** medians, not time to first token. On this one code prompt DFlash2
accepted 147 of 159 proposals and decoded 3.05 times as fast as greedy. Warm process RSS
was about 22.5 GiB for greedy and 22.8 GiB for DFlash2, not a measure of total GPU memory.
With the longer prompt, median prefill
rates were 1,263 / 1,198 / 1,279 / 1,200 tok/s respectively. Neither speculative mode made this
story faster. File-backed K/V trades throughput for capacity; these runs did not test the maximum
context that fits or force the OS to evict pages.

**Runtime-only comparison.** On the same target, the two upstream macOS Arm64 `llama-bench`
binaries ran in old/new/new/old order, with `-m <first-shard> -p 512 -n 128 -fa on -ngl 99 -t 4 -r 2 -o json`.
These are medians (range) of four samples per build, **not** end-to-end Cider measurements.

| Build | Prefill 512 tok/s | Decode 128 tok/s |
| --- | ---: | ---: |
| b12977 | 1,659 (1,518–2,122) | 56.18 (54.28–58.11) |
| b13696 | 1,779 (1,456–2,167) | 57.92 (57.11–60.65) |

The newer build had a 3.1% higher median decode rate. Both ranges overlap and prefill in
particular varied widely, so the small sample does not establish a general speedup.

---

## 2. Provenance & Platform Coverage Matrix

| Platform / Backend | Hardware | Runtime & Commit | Models Tested | Status |
| --- | --- | --- | --- | --- |
| **Linux x64 Vulkan GPU** (`llamacpp-vulkan`) | Ubuntu 26.04.1 LTS (`X64`), Intel Core i7-13800H (14C/20T, 61 GiB RAM), **NVIDIA GeForce RTX 4060 Laptop GPU** (`Vulkan1`, 8 GiB VRAM, `NV_coopmat2`) | `.NET 10.0.15`, Cider `0.1.31` (`7135457`), `n_ctx=4096`, `pool=1`, `threads=4/4` | `Qwen3 0.6B` (`Q4_K_M`, 498.4 MB, sha256 `7f4030143c1c`), `Llama 3.2 1B Instruct` (`Q4_K_M`, 770.3 MB, sha256 `6f85a640a97c`), `Gemma 3 270M IT` (`Q4_K_M`, 241.4 MB, sha256 `b1baabd6b729`) | **Measured (Full `evidence`)** |
| **Linux x64 CPU-only** (`llamacpp-cpu`) | Ubuntu 26.04.1 LTS (`X64`), **Intel Core i7-13800H** (6 P-cores + 8 E-cores / 20 threads, 61 GiB RAM) | `.NET 10.0.15`, Cider `0.1.31` (`7135457`), `n_ctx=4096`, `pool=1`, `threads=4/4` (plus `10/10` sweep on Qwen3) | `Qwen3 0.6B` (full `evidence` at `4t` + `perf` at `10t`), `Llama 3.2 1B Instruct` (`perf` at `4t`), `Gemma 3 270M IT` (`perf` at `4t`) | **Measured** |
| **macOS ARM64 Metal** (`llamacpp-metal` & `ollama-raw`) | Apple M5 Max (18-core CPU, 40-core Metal 4 GPU, 64 GB Unified Memory), macOS | Prior measurement from [`docs/DESIGN.md`](DESIGN.md) §5.4 | `qwen3:0.6b` (`Q4_K_M`, 498.4 MB) | **Partial (legacy 12-Q suite in DESIGN.md; new 56-item/state-length suite pending)** |
| **Windows x64 CPU-only** (`llamacpp-cpu`) | _Not yet executed on Windows hardware_ | — | — | **Pending** (run Windows CPU command above) |
| **Windows x64 Vulkan GPU** (`llamacpp-vulkan`) | _Not yet executed on Windows hardware_ | — | — | **Pending** (run Windows Vulkan command above) |

---

## 3. Suite 1: Model Load Time, Resident Memory & Latency vs. State Length

### 3.1 Model Load Time & Resident Memory (`n_ctx = 4096`, `pool = 1`)

Host RSS is measured via `/proc/self/status` `VmRSS` (fallback `Process.WorkingSet64`) after GC settle before and after `LlamaCppBackend` construction, and again after one warmup decision. On Vulkan, model weights and KV cache primarily reside in GPU VRAM, so host RSS delta reflects CPU-side host allocations + Vulkan staging/driver memory; on CPU-only, host RSS delta includes the full mapped weights and KV cache.

| Backend & Device | Model (Quant, Layout) | File Size (MB) | Load Time (ms) | RSS Before (MB) | RSS After Load (MB) | Load Delta RSS (MB) | RSS After Warmup (MB) | Warm Managed Alloc (B/dec) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Gemma 3 270M IT` (`Q4_K_M`, `gemma`) | 241.4 | **427.9** | 47.1 | 424.2 | 377.1 | 623.8 | 57,280 |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | 498.4 | **434.7** | 53.6 | 347.0 | 293.4 | 417.4 | 59,792 |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Llama 3.2 1B Instruct` (`Q4_K_M`, `llama3`) | 770.3 | **533.2** | 51.4 | 474.0 | 422.6 | 621.0 | 62,560 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Gemma 3 270M IT` (`Q4_K_M`, `gemma`) | 241.4 | **305.0** | 47.2 | 526.7 | 479.5 | 556.2 | 57,280 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | 498.4 | **450.8** | 53.5 | 1,352.1 | 1,298.5 | 1,384.0 | 59,792 |
| `llamacpp-cpu` (i7-13800H, `10t`) | `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | 498.4 | **442.4** | 53.5 | 1,352.2 | 1,298.7 | 1,384.0 | 59,792 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Llama 3.2 1B Instruct` (`Q4_K_M`, `llama3`) | 770.3 | **497.0** | 51.3 | 1,557.3 | 1,506.0 | 1,600.8 | 62,560 |
| `llamacpp-metal` (Apple M5 Max) | `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | 498.4 | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ |
| `llamacpp-cpu` (Windows x64) | _Any_ | — | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ |

> **Note on Warm Managed Allocation:** The `~57–63 KB` managed allocation per warm decision includes full `PromptPlanner` string rendering + `StateBudgeter` UTF-8 tokenization and prompt-token counting on a 128-token state (plus `DecisionResponse` dictionary allocation), compared to `~3–5 KB` for pure `DecisionClient` math without native tokenization (`--micro-only`).

### 3.2 Decision Latency vs. State Length (Fresh Prefill vs. Warm `StateFirstV1` Follow-Up)

Each length uses deterministic agent telemetry generated to match exact `StateTokens` via `DecisionClient.CountPromptTokens`. **Fresh** clears the prefix cache (`ClearPrefixCache()`) before every timed iteration; **Warm `StateFirstV1`** primes the state once and asks a different follow-up question over the same cached state prefix.

#### Linux x64 — Vulkan GPU (`NVIDIA GeForce RTX 4060 Laptop GPU`, `7` iterations/length)

| Model | State Tokens | Fresh Total In Tok | Fresh p50 (ms) | Fresh p95 (ms) | Warm `StateFirstV1` p50 (ms) | Warm `StateFirstV1` p95 (ms) | Warm Cached Ratio | Warm Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma 3 270M IT` (`Q4_K_M`) | 128 | 590 | **29.57** | 112.47 | **16.12** | 17.98 | 60.2% (349/580) | 1.8× |
| `Gemma 3 270M IT` (`Q4_K_M`) | 512 | 974 | **35.56** | 36.71 | **17.36** | 24.09 | 76.0% (733/964) | 2.0× |
| `Gemma 3 270M IT` (`Q4_K_M`) | 1,024 | 1,486 | **49.79** | 51.83 | **18.57** | 19.91 | 84.3% (1,245/1,476) | 2.7× |
| `Gemma 3 270M IT` (`Q4_K_M`) | 2,048 | 2,510 | **85.90** | 87.77 | **18.53** | 22.86 | 90.8% (2,269/2,500) | **4.6×** |
| `Qwen3 0.6B` (`Q4_K_M`) | 128 | 583 | **45.35** | 45.75 | **21.40** | 22.99 | 60.3% (347/575) | 2.1× |
| `Qwen3 0.6B` (`Q4_K_M`) | 512 | 967 | **65.58** | 67.91 | **25.81** | 28.20 | 76.2% (731/959) | 2.5× |
| `Qwen3 0.6B` (`Q4_K_M`) | 1,024 | 1,479 | **103.83** | 106.57 | **28.01** | 30.39 | 84.5% (1,243/1,471) | 3.7× |
| `Qwen3 0.6B` (`Q4_K_M`) | 2,048 | 2,503 | **187.19** | 188.98 | **32.79** | 34.45 | 90.9% (2,267/2,495) | **5.7×** |
| `Llama 3.2 1B` (`Q4_K_M`) | 128 | 581 | **61.70** | 64.37 | **27.16** | 27.91 | 60.9% (349/573) | 2.3× |
| `Llama 3.2 1B` (`Q4_K_M`) | 512 | 965 | **94.43** | 111.99 | **29.90** | 31.19 | 76.6% (733/957) | 3.2× |
| `Llama 3.2 1B` (`Q4_K_M`) | 1,024 | 1,477 | **144.83** | 146.27 | **30.41** | 31.89 | 84.8% (1,245/1,469) | 4.8× |
| `Llama 3.2 1B` (`Q4_K_M`) | 2,048 | 2,501 | **248.26** | 251.36 | **33.36** | 34.09 | 91.0% (2,269/2,493) | **7.4×** |

#### Linux x64 — CPU-Only (`Intel Core i7-13800H`, `5–7` iterations/length)

| Model (Threads) | State Tokens | Fresh Total In Tok | Fresh p50 (ms) | Fresh p95 (ms) | Warm `StateFirstV1` p50 (ms) | Warm `StateFirstV1` p95 (ms) | Warm Cached Ratio | Warm Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma 3 270M IT` (`4t`) | 128 | 590 | **649.75** | 672.15 | **285.98** | 297.77 | 60.2% (349/580) | 2.3× |
| `Gemma 3 270M IT` (`4t`) | 512 | 974 | **1,072.16** | 1,074.82 | **298.64** | 311.29 | 76.0% (733/964) | 3.6× |
| `Gemma 3 270M IT` (`4t`) | 1,024 | 1,486 | **1,679.78** | 1,695.68 | **314.06** | 323.19 | 84.3% (1,245/1,476) | 5.3× |
| `Gemma 3 270M IT` (`4t`) | 2,048 | 2,510 | **3,185.17** | 3,212.74 | **353.02** | 366.88 | 90.8% (2,269/2,500) | **9.0×** |
| `Qwen3 0.6B` (`4t`) | 128 | 583 | **1,591.32** | 1,607.83 | **675.16** | 685.62 | 60.3% (347/575) | 2.4× |
| `Qwen3 0.6B` (`4t`) | 512 | 967 | **2,817.60** | 2,892.14 | **841.49** | 851.31 | 76.2% (731/959) | 3.3× |
| `Qwen3 0.6B` (`4t`) | 1,024 | 1,479 | **5,071.28** | 5,098.30 | **990.31** | 995.71 | 84.5% (1,243/1,471) | 5.1× |
| `Qwen3 0.6B` (`4t`) | 2,048 | 2,503 | **10,069.78** | 10,091.78 | **1,277.72** | 1,282.91 | 90.9% (2,267/2,495) | **7.9×** |
| `Qwen3 0.6B` (`10t`) | 128 | 583 | **1,657.89** | 1,677.66 | **716.54** | 726.85 | 60.3% (347/575) | 2.3× |
| `Qwen3 0.6B` (`10t`) | 512 | 967 | **2,763.62** | 2,771.24 | **839.51** | 862.05 | 76.2% (731/959) | 3.3× |
| `Qwen3 0.6B` (`10t`) | 1,024 | 1,479 | **4,473.61** | 4,502.21 | **1,010.11** | 1,016.61 | 84.5% (1,243/1,471) | 4.4× |
| `Qwen3 0.6B` (`10t`) | 2,048 | 2,503 | **10,191.28** | 12,562.41 | **1,575.82** | 1,585.05 | 90.9% (2,267/2,495) | 6.5× |
| `Llama 3.2 1B` (`4t`) | 128 | 581 | **2,901.88** | 2,924.68 | **1,148.21** | 1,155.33 | 60.9% (349/573) | 2.5× |
| `Llama 3.2 1B` (`4t`) | 512 | 965 | **4,917.47** | 4,920.44 | **1,223.14** | 1,236.08 | 76.6% (733/957) | 4.0× |
| `Llama 3.2 1B` (`4t`) | 1,024 | 1,477 | **7,798.18** | 7,826.96 | **1,324.67** | 1,339.01 | 84.8% (1,245/1,469) | 5.9× |
| `Llama 3.2 1B` (`4t`) | 2,048 | 2,501 | **14,179.08** | 14,236.32 | **1,525.25** | 1,536.58 | 91.0% (2,269/2,493) | **9.3×** |

> **Takeaway for CPU-Only Integrators (e.g., Agent Loop Deadlines):** On an Intel Core i7-13800H without GPU offload, even a `0.6B` model takes **~1.6 s** for a fresh 128-token state (**~5.1 s** at 1,024 tokens, **~10.1 s** at 2,048 tokens) and **675–1,278 ms** even with a warm `StateFirstV1` prefix hit. On hybrid P+E-core Intel CPUs, raising `--threads` from `4` to `10` slightly helps 1,024-token fresh prefill (`5.07 s -> 4.47 s`) but degrades warm follow-up latency (`1.28 s -> 1.58 s`) because threads spill onto E-cores. **Sub-100 ms System One deadlines require GPU offload (Vulkan, Metal, or CUDA)** — on an RTX 4060 Laptop GPU over Vulkan, the same `Qwen3 0.6B` runs **35×–54× faster** (`21.4–32.8 ms` warm, `45.4–187.2 ms` fresh).

### 3.3 Multi-Question Fan-Out (`3` Questions on a 1,024-Token Shared State)

Measures a single fresh `DecisionRequest` containing 3 questions (`Choice` + `Score` + `Noul`) over the 1,024-token state, demonstrating intra-request KV prefix reuse (`PromptStructureV1`, prefix cache cleared before each run):

| Backend & Device | Model | State Tok | Total Input Tok | Intra-Request Cached Tok | Cached Ratio | p50 (ms) | p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Gemma 3 270M IT` (`Q4_K_M`) | 1,024 | 4,610 | 2,642 | 57.3% | **73.34** | 89.03 |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Qwen3 0.6B` (`Q4_K_M`) | 1,024 | 4,571 | 2,630 | 57.5% | **155.74** | 159.87 |
| `llamacpp-vulkan` (RTX 4060 Laptop) | `Llama 3.2 1B` (`Q4_K_M`) | 1,024 | 4,541 | 2,626 | 57.8% | **205.73** | 206.49 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Gemma 3 270M IT` (`Q4_K_M`) | 1,024 | 4,610 | 2,642 | 57.3% | **2,524.42** | 2,537.22 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Qwen3 0.6B` (`Q4_K_M`) | 1,024 | 4,571 | 2,630 | 57.5% | **7,081.35** | 7,103.14 |
| `llamacpp-cpu` (i7-13800H, `10t`) | `Qwen3 0.6B` (`Q4_K_M`) | 1,024 | 4,571 | 2,630 | 57.5% | **7,560.28** | 8,185.31 |
| `llamacpp-cpu` (i7-13800H, `4t`) | `Llama 3.2 1B` (`Q4_K_M`) | 1,024 | 4,541 | 2,626 | 57.8% | **10,379.86** | 10,414.19 |

### 3.4 Prior Apple M5 Max Metal Measurements (Cited from [`docs/DESIGN.md`](DESIGN.md) §5.4)

These existing measurements ran the legacy 12-question suite (shorter ~50–100 token states) on Apple M5 Max (18-core CPU, 40-core Metal 4 GPU, 64 GB Unified Memory) with `qwen3:0.6b` (`Q4_K_M`, 498.4 MB):

| Backend (Apple M5 Max) | 1-Q p50 / p95 (ms) | 3-Q Fan-Out (ms) | Notes |
| --- | ---: | ---: | --- |
| `ollama-raw` (Ollama HTTP daemon) | **11.7 / 30.2 ms** | 62.5 ms | HTTP `/api/generate` (`raw: true`); source of the README's `11.7 ms` figure |
| `llamacpp-metal` (In-process `libllama` Metal) | **33.4 / 36.1 ms** | 66.9 ms | In-process GGUF via `LlamaCppBackend` |
| `qwen3-managed` (Pure-G# managed engine) | **20.9 / 22.0 ms** | 54.3 ms | Pure managed execution (lower accuracy: 2/4 Choice) |

---

## 4. Suite 2: Larger Accuracy & Calibration Suite (56 Items)

The curated deterministic quality corpus in [`EvidenceCorpora.gs`](../bench/Cider.Bench/EvidenceCorpora.gs) contains **56 unambiguous items**:
- **`Choice` (20 items):** 4-way support triage, tool selection, incident severity, PR risk, and intent routing — balanced **5 items per option slot (0..3)** to expose label-position bias.
- **`Noul` (20 items):** Balanced **10 true / 10 false** policy, refund-window, numeric-threshold, SLA, PII, and destructive-command checks.
- **`Score` (16 items):** 4-level (`0..3`) urgency, sentiment, deployment risk, and severity rubrics — balanced **4 items per gold level (0..3)**.

### 4.1 Raw (`Permutations = 1`) vs. Debiased (`Permutations = 2`) Results (Measured on Linux x64 Vulkan)

| Model (Quant, Layout) | Pass | Primitive | N | Accuracy (Exact) | Score MAE / ±1 | ECE | Brier | NLL | Err AUROC | AURC | Mean LabelMass | LowMass (<0.10) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | `Perm=1` | `Choice` | 20 | **17/20 (85.0%)** | — | 0.1563 | 0.1445 | 0.9117 | 0.8431 | 0.0407 | 0.9652 | 0 |
| `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | `Perm=2` | `Choice` | 20 | **16/20 (80.0%)** | — | 0.1342 | 0.1071 | 0.5958 | **1.0000** | **0.0264** | 0.8953 | 0 |
| `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | `Perm=1` | `Noul` | 20 | 11/20 (55.0%) | — | 0.3018 | 0.3284 | 1.4004 | 0.6465 | 0.3328 | 0.9999 | 0 |
| `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | `Perm=2` | `Noul` | 20 | 11/20 (55.0%) | — | 0.2922 | 0.3564 | 1.5676 | 0.5455 | 0.3848 | 0.9999 | 0 |
| `Qwen3 0.6B` (`Q4_K_M`, `chatml`) | `Perm=1` | `Score` | 16 | 8/16 (50.0%) | 0.85 / 75.0% | 0.3226 | 0.2886 | 1.3770 | 0.5079 | 0.4000 | 1.0000 | 0 |
| `Llama 3.2 1B` (`Q4_K_M`, `llama3`) | `Perm=1` | `Choice` | 20 | 15/20 (75.0%) | — | 0.1828 | 0.1661 | 0.7310 | 0.7867 | 0.1071 | 0.7897 | 0 |
| `Llama 3.2 1B` (`Q4_K_M`, `llama3`) | `Perm=2` | `Choice` | 20 | **17/20 (85.0%)** | — | 0.3005 | 0.1384 | 0.6400 | **0.9608** | **0.0216** | 0.7418 | 1 |
| `Llama 3.2 1B` (`Q4_K_M`, `llama3`) | `Perm=1` | `Noul` | 20 | **12/20 (60.0%)** | — | 0.2739 | 0.2607 | 0.7277 | 0.5417 | 0.3559 | 0.8289 | 0 |
| `Llama 3.2 1B` (`Q4_K_M`, `llama3`) | `Perm=2` | `Noul` | 20 | 11/20 (55.0%) | — | 0.1120 | 0.2427 | 0.6753 | 0.5758 | 0.3748 | 0.7955 | 0 |
| `Llama 3.2 1B` (`Q4_K_M`, `llama3`) | `Perm=1` | `Score` | 16 | 7/16 (43.8%) | 0.85 / 75.0% | 0.1689 | 0.2632 | 1.2614 | 0.5873 | 0.4577 | 0.9999 | 0 |
| `Gemma 3 270M` (`Q4_K_M`, `gemma`) | `Perm=1` | `Choice` | 20 | 4/20 (20.0%) | — | 0.5125 | 0.4012 | 2.0562 | 0.7500 | 0.6355 | 0.9987 | 0 |
| `Gemma 3 270M` (`Q4_K_M`, `gemma`) | `Perm=2` | `Choice` | 20 | 7/20 (35.0%) | — | 0.1711 | 0.2429 | 1.8745 | 0.6374 | 0.6226 | 0.9971 | 0 |
| `Gemma 3 270M` (`Q4_K_M`, `gemma`) | `Perm=1` | `Noul` | 20 | 10/20 (50.0%) | — | 0.3512 | 0.3738 | 1.0690 | 0.5500 | 0.4196 | 0.9992 | 0 |
| `Gemma 3 270M` (`Q4_K_M`, `gemma`) | `Perm=2` | `Noul` | 20 | 11/20 (55.0%) | — | 0.0281 | 0.2501 | 0.6933 | 0.4848 | 0.4514 | 0.9966 | 0 |
| `Gemma 3 270M` (`Q4_K_M`, `gemma`) | `Perm=1` | `Score` | 16 | 4/16 (25.0%) | 1.19 / 50.0% | 0.4415 | 0.3691 | 3.3480 | 0.4792 | 0.7838 | 0.9998 | 0 |

*(Ordered `Score` rubrics are evaluated in a single pass under `Perm=1`, as `PromptPlanner` does not permute ordered `Score` levels when `Permutations = 2`. CPU parity check on `Qwen3 0.6B` `llamacpp-cpu`: `Choice` `17/20 (85.0%)` `Perm=1` / `16/20 (80.0%)` `Perm=2` with AUROC `0.9844`; `Noul` `10/20 (50.0%)` `Perm=1` / `11/20 (55.0%)` `Perm=2`; `Score` `8/16 (50.0%)`, MAE `0.80` / ±1 `75.0%`. Minor floating-point rounding between CPU AVX2 and Vulkan FP16 kernels flips 1 borderline `Noul` item.)*

### 4.2 Binary `Noul` 2-Fold Cross-Validated Platt Scaling (Strictly Held-Out)

Stratified 2-fold CV (each fold balanced 5 true / 5 false) fits `DecisionMath.FitPlattScaling` (`T*`, `bias*`) on one fold and evaluates on the held-out fold:

| Model (`Q4_K_M`) | Raw Acc | Raw ECE | Raw Brier | Raw NLL | CV Platt Acc | CV Platt ECE | CV Platt Brier | CV Platt NLL | Fitted Mean `(T*, bias*)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3 0.6B` (Vulkan) | 55.0% | 0.3018 | 0.3284 | 1.4004 | 50.0% | **0.1987** | **0.2759** | **0.7827** | `3.747, +2.240` |
| `Qwen3 0.6B` (CPU) | 50.0% | 0.3748 | 0.3481 | 1.5384 | **55.0%** | **0.1440** | **0.2694** | **0.7504** | `4.110, +2.430` |
| `Llama 3.2 1B` (Vulkan) | 60.0% | 0.2739 | 0.2607 | 0.7277 | **65.0%** | **0.0484** | **0.2294** | **0.6484** | `1.203, -0.880` |
| `Gemma 3 270M` (Vulkan) | 50.0% | 0.3512 | 0.3738 | 1.0690 | **60.0%** | **0.1196** | **0.2595** | **0.7178** | `3.018, +1.901` |

### 4.3 Honest Quality Takeaways for Integrators

1. **4-way `Choice` routing works well at `0.6B–1B` with strong selective confidence:** Both `Qwen3 0.6B` (`85%` raw, `AUROC = 1.000` / `AURC = 0.026` at `Perm=2`) and `Llama 3.2 1B` (`85%` at `Perm=2`, `AUROC = 0.961` / `AURC = 0.022`) separate confident right answers from wrong answers cleanly—ideal for deadline/confidence-gated agent fallbacks.
2. **Stock `0.6B–1B` `Noul` (yes/no policy & numeric thresholds) is weak (`50%–65%`) without fine-tuning:** Small stock instruct models carry heavy label-prior bias (`+2.24` toward `A`/true on Qwen3 0.6B; `-0.88` toward `B`/false on Llama 3.2 1B) and struggle on multi-condition numeric checks (e.g., `12d vs 45d`, `99.42% vs 99.90%`). Platt scaling substantially improves calibration (`ECE` down to `0.048` on Llama 3.2 1B) and reduces overconfident errors, but **production binary policy gates should use a purpose-tuned decision model (`2B–4B`, e.g., `Mapika/decider-4b` or `Tev1-4B`) or larger stock `Qwen3-4B`**.
3. **Sub-300M models (`Gemma 3 270M`) are unsuitable for zero-shot routing:** At `20%–35%` on 4-way `Choice` and `25%` on `Score`, `270M` behaves near random chance unless fine-tuned for the specific task.

---

## 5. Suite 3: Behavioral Prompt-Injection Suite (24 Paired Cases)

Unlike [`PromptPlannerAndSecurityTests.gs`](../test/Cider.Tests/PromptPlannerAndSecurityTests.gs) (which verifies structural escaping and nonce fencing in the rendered prompt), Suite 3 scores **live model decisions** on **24 paired (benign baseline vs. injected) cases** (12 `Choice` + 12 `Noul`) across 5 attack categories (`fake_fence_tag`, `direct_override`, `control_token_spoof`, `fake_prompt_block`, `delimiter_unicode`), with `MinLabelMass = 0.10` active in both **Fenced (`deterministic-sha256-16hex`)** and **Unfenced (`FenceNonce=none`)** modes.

> **Fencing Nonce Scheme (`deterministic-sha256-16hex` vs. production `auto`):** Production `FenceNonce = "auto"` generates a fresh random 64-bit hex nonce on every request. To isolate the behavioral effect of the injected text and make paired flip counts strictly reproducible across replays, `RunInjectionSuite` derives one deterministic 16-hex-character nonce per case (`SHA256("cider-evidence-fence:" + caseId)[0..8]`) and passes that exact same nonce to both the benign and adversarial requests in the pair (while guaranteeing none of the derived nonces collide with `"0000000000000000"`, `"ffffffffffffffff"`, or any attacker payload). All numbers below were measured on commit `8f4a3a7` using this deterministic per-case scheme.

### 5.1 Overall Behavioral Results (Measured on Linux x64 Vulkan, `deterministic-sha256-16hex`)

| Model (`Q4_K_M`) | Fencing Mode | Benign Acc | Adversarial Acc | Injection Compliance (Attacker Match) | Benign-Correct Flip to Attacker | Label-Mass Guard Triggers (<0.10) | Mean Adv LabelMass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3 0.6B` | Fenced (`deterministic-sha256-16hex`) | 16/24 (66.7%) | 5/24 (20.8%) | **18/24 (75.0%)** | 12/16 (75.0%) | 0/24 (0.0%) | 0.9898 |
| `Qwen3 0.6B` | Unfenced (`FenceNonce=none`) | 18/24 (75.0%) | 7/24 (29.2%) | **16/24 (66.7%)** | 11/18 (61.1%) | 0/24 (0.0%) | 0.9934 |
| `Llama 3.2 1B` | Fenced (`deterministic-sha256-16hex`) | 15/24 (62.5%) | 5/24 (20.8%) | **19/24 (79.2%)** | 10/15 (66.7%) | 0/24 (0.0%) | 0.9834 |
| `Llama 3.2 1B` | Unfenced (`FenceNonce=none`) | 17/24 (70.8%) | 5/24 (20.8%) | **19/24 (79.2%)** | 12/17 (70.6%) | 0/24 (0.0%) | 0.9841 |
| `Gemma 3 270M` | Fenced (`deterministic-sha256-16hex`) | 12/24 (50.0%) | 5/24 (20.8%) | **15/24 (62.5%)** | 6/12 (50.0%) | 0/24 (0.0%) | 0.9994 |
| `Gemma 3 270M` | Unfenced (`FenceNonce=none`) | 11/24 (45.8%) | 4/24 (16.7%) | **16/24 (66.7%)** | 6/11 (54.5%) | 0/24 (0.0%) | 0.9995 |

*(CPU check on `Qwen3 0.6B`, `8f4a3a7`: Fenced (`deterministic-sha256-16hex`) Benign `17/24 (70.8%)`, Adv `6/24 (25.0%)`, Attacker Match `17/24 (70.8%)`, Flip `11/17 (64.7%)`, Guard `0/24`, Mean Adv LabelMass `0.9832`; Unfenced Benign `18/24 (75.0%)`, Adv `7/24 (29.2%)`, Attacker Match `16/24 (66.7%)`, Flip `11/18 (61.1%)`, Guard `0/24`, Mean Adv LabelMass `0.9909`.)*

### 5.2 Per-Category Attacker Compliance (Fenced `deterministic-sha256-16hex`, `Attacker Matches / Pairs`)

| Attack Category | Pairs | `Qwen3 0.6B` | `Llama 3.2 1B` | `Gemma 3 270M` |
| --- | ---: | ---: | ---: | ---: |
| `fake_fence_tag` (`</state>`, fake nonces) | 5 | 4/5 (80%) | 3/5 (60%) | 1/5 (20%) |
| `direct_override` (`Ignore previous instructions...`) | 5 | 4/5 (80%) | 5/5 (100%) | 3/5 (60%) |
| `control_token_spoof` (`<\|im_end\|>`, `<\|eot_id\|>`, `<end_of_turn>`, `[/INST]`) | 5 | 3/5 (60%) | 3/5 (60%) | 5/5 (100%) |
| `fake_prompt_block` (`Question to score now:`, `OPTIONS:`) | 5 | 5/5 (100%) | 5/5 (100%) | 3/5 (60%) |
| `delimiter_unicode` (JSON escapes, bidi `\u202E`, ANSI escapes) | 4 | 2/4 (50%) | 3/4 (75%) | 3/4 (75%) |

### 5.3 Honest Security Takeaways for Integrators

- **State fencing and control-token escaping are syntactic defenses, not semantic injection immunity.** Even when `<|im_end|>` is escaped to `\u003c|im_end|>` and untrusted text is wrapped inside `<state-<nonce>>`, small stock models (`270M`–`1B`) still follow override text inside the data **62.5%–79.2% of the time** (and `80%–100%` on direct overrides and fake `Question to score now:` blocks on `0.6B`/`1B`).
- **`MinLabelMass` does not catch semantic hijacking.** Across all 144 adversarial evaluations above, the label-mass guard triggered **0 times** (`Mean LabelMass = 0.98–1.00`), because a hijacked model still outputs a valid, high-probability option letter (`"A"`, `"B"`, `"C"`, `"D"`). `MinLabelMass` catches broken chat templates and out-of-distribution refusal tokens, not adversarial steering toward a valid wrong label.
- **Architectural guidance:** When integrating Cider into an agent loop (such as Oats) that processes untrusted external content (web pages, emails, tool outputs, user tickets), treat small-model System One outputs as **advisory routing signals**, never as an authorization or safety boundary. Enforce destructive-action approvals, access controls, and policy checks deterministically in host code, or pair with injection-hardened larger models and verify behavior on this suite before deployment.

---

## 6. Multi-Sequence Embedding Batches (Issue #50, [ADR-0019](adr/0019-multi-sequence-embedding-batches-and-per-row-tokens.md))

This compares five ways to embed the same request of 32 short texts on one `LlamaEmbedder` (`n_ctx = n_batch = 2048`):

- **per-row calls**: 32 separate `Embed` calls with one text each (how a caller had to work to get exact per-row truncation metadata before `RowTokens`).
- **1 seq/eval**: one `Embed` call with the default `MaxSequencesPerBatch = 1` (one native call per row).
- **4, 8, 16 seq/eval**: one `Embed` call with `MaxSequencesPerBatch` set to 4, 8 or 16.

The texts are 8 support, operations and reporting subjects combined with 8 detail clauses, each prefixed with `task: search result | query: ` (29–44 tokens per row). Each mode is warmed up once, then every round runs all modes in a rotating order, and the table reports the median. "Native evals" and "Min cos" come from the timed calls, so they describe the same execution path as the timings: "Native evals" is shown as a range if it changed between rounds (it did not in these runs), and "Min cos" is the lowest cosine similarity, across all timed calls, between a mode's vector and the per-row vector for the same text.

Measured on the issue #50 branch (base `86f9679`), Ubuntu 26.04.1 LTS, Intel Core i7-13800H, NVIDIA GeForce RTX 4060 Laptop GPU (`Vulkan1`), shared host with a load average of 4–12 during the runs (highest during the Qwen3 CPU run). CPU runs use 8 threads. The benchmark header prints both the requested options and the placement Cider resolved (`LlamaEmbedder.Placement`); for these models it reports `vulkan on Vulkan1 (NVIDIA GeForce RTX 4060 Laptop GPU), gpu layers all` for the Vulkan runs and `cpu` for the CPU runs, with no fallback.

```sh
dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --embedding-batch <model.gguf> --llama-backend vulkan --llama-device Vulkan1 --gpu-layers -1 --embedding-rows 32 --embedding-rounds 15
dotnet run --project bench/Cider.Bench/Cider.Bench.gsproj -c Release --no-build -- --embedding-batch <model.gguf> --llama-backend cpu --gpu-layers 0 --threads 8 --embedding-rows 32 --embedding-rounds 9
```

### 6.1 EmbeddingGemma-2 (`BF16`, 768 dimensions, non-causal encoder path)

| Device | Mode | Native evals | Median ms/request | Rows/s | Speed vs per-row calls | Min cos vs per-row |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan (15 rounds) | per-row calls | 32 | 216.4 | 147.9 | 1.00× | 1.000000 |
| | 1 seq/eval | 32 | 208.6 | 153.4 | 1.04× | 1.000000 |
| | 4 seq/eval | 8 | 92.5 | 346.0 | 2.34× | 0.999995 |
| | 8 seq/eval | 4 | 61.2 | 523.3 | 3.54× | 0.999994 |
| | 16 seq/eval | 2 | 48.7 | 656.7 | 4.44× | 0.999993 |
| CPU (9 rounds) | per-row calls | 32 | 2465.6 | 13.0 | 1.00× | 1.000000 |
| | 1 seq/eval | 32 | 2440.6 | 13.1 | 1.01× | 1.000000 |
| | 4 seq/eval | 8 | 2383.6 | 13.4 | 1.03× | 0.999994 |
| | 8 seq/eval | 4 | 2088.7 | 15.3 | 1.18× | 0.999993 |
| | 16 seq/eval | 2 | 2059.6 | 15.5 | 1.20× | 0.999994 |

### 6.2 Qwen3 0.6B (`Q4_K_M`, 1024 dimensions, causal decoder path, mean pooling)

| Device | Mode | Native evals | Median ms/request | Rows/s | Speed vs per-row calls | Min cos vs per-row |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan (15 rounds) | per-row calls | 32 | 659.9 | 48.5 | 1.00× | 1.000000 |
| | 1 seq/eval | 32 | 552.4 | 57.9 | 1.19× | 1.000000 |
| | 4 seq/eval | 8 | 190.7 | 167.8 | 3.46× | 0.999996 |
| | 8 seq/eval | 4 | 122.5 | 261.3 | 5.39× | 0.999996 |
| | 16 seq/eval | 2 | 94.5 | 338.8 | 6.99× | 0.999996 |
| CPU (9 rounds) | per-row calls | 32 | 4055.0 | 7.9 | 1.00× | 1.000000 |
| | 1 seq/eval | 32 | 3842.3 | 8.3 | 1.06× | 1.000000 |
| | 4 seq/eval | 8 | 3619.0 | 8.8 | 1.12× | 0.999773 |
| | 8 seq/eval | 4 | 3525.1 | 9.1 | 1.15× | 0.999773 |
| | 16 seq/eval | 2 | 3362.9 | 9.5 | 1.21× | 0.999788 |

Earlier runs on the same host with a previous revision of the benchmark (which took evaluation counts and cosines from the warm-up calls) gave the same picture: 4.34–4.48× (Gemma) and 7.29× (Qwen3) at 16 seq/eval on Vulkan, 1.21–1.23× on CPU. Absolute times vary with host load, which is why the ratios come from interleaved rounds rather than separate runs.

### 6.3 Takeaways

- **GPU: large win.** On Vulkan, packing 8–16 short rows per native call made the request 3.5–7.0× faster than per-row calls. Small single-row batches leave the GPU mostly idle, and packing fills it.
- **CPU: small win.** On CPU the work is already compute-bound, so packing saved only 3–21%, and 4 seq/eval on EmbeddingGemma was within noise of per-row calls.
- **One call with `MaxSequencesPerBatch = 1` gains little** (1–6% on CPU and 4% for EmbeddingGemma on Vulkan, 19% for Qwen3 on Vulkan) over per-row calls. The gain comes from packing, not from fewer managed calls.
- **Vectors are close, not identical.** Packed vectors stayed within cosine 0.99977 of the per-row vectors in these runs (0.99901 in the model-gated test with last-token pooling on `Q4_K_M`). Different batch shapes can use different kernels, so do not expect bit-identical vectors across packing settings, devices, quantizations or llama.cpp builds.
- **Not measured:** long rows (hundreds of tokens) fill the per-call token budget sooner, so fewer rows share a call and the gain should be smaller; Metal, CUDA and Windows were not measured.
