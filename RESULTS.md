# Results: MeshFit estimate against a real run

Everything below was run on one laptop on 2026-12-10. Numbers are copied from the tool output and are not rounded, except where a line says it is derived.

## Machine

| | |
|---|---|
| Model | MacBook Pro 16 inch, 2021 (MacBookPro18,1) |
| Chip | Apple M1 Pro, 10 core CPU (8 performance, 2 efficiency), 16 core GPU, Metal 4 |
| Memory | 16 GB unified (`sysctl -n hw.memsize` = 17179869184 bytes) |
| macOS | 26.5.1 (25F80) |
| Homebrew | 7.0.20 |

```
$ sysctl -n machdep.cpu.brand_string
Apple M1 Pro
$ sysctl -n hw.memsize
17179869184
```

## Software

| Tool | Version | Installed with |
|---|---|---|
| llama.cpp | build 12977 (commit 1579b0254), ggml 1.2.0 | `brew install llama.cpp` |
| Mesh LLM | 0.80.0 | `brew install Mesh-LLM/tap/mesh-llm` |

## Model file

| | |
|---|---|
| Model | Qwen3 8B, Q4_K_M GGUF, official Qwen repository |
| Source | https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf |
| Size | 5027783488 bytes |
| SHA-256 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` (matches the hash Hugging Face publishes for the file) |

```bash
curl -L -o Qwen3-8B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
shasum -a 256 Qwen3-8B-Q4_K_M.gguf
```

## 1. llama-bench, three runs

Command, run three times back to back with nothing else heavy running:

```bash
llama-bench -m Qwen3-8B-Q4_K_M.gguf -p 512 -n 128
```

llama-bench offloaded the model to the GPU (backend `BLAS,MTL`) with its default settings and 8 threads.

### Raw output

Run 1:

```
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           pp512 |        236.61 ± 6.80 |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           tg128 |         24.26 ± 0.68 |

build: 1579b0254 (12977)
```

Run 2:

```
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           pp512 |        251.91 ± 1.65 |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           tg128 |         25.47 ± 0.20 |

build: 1579b0254 (12977)
```

Run 3:

```
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           pp512 |        254.61 ± 0.29 |
| qwen3 8B Q4_K - Medium         |   4.68 GiB |     8.19 B | BLAS,MTL   |       8 |           tg128 |         25.33 ± 0.16 |

build: 1579b0254 (12977)
```

### Summary

| Run | pp512 (t/s) | tg128 (t/s) |
|---|---|---|
| 1 | 236.61 ± 6.80 | 24.26 ± 0.68 |
| 2 | 251.91 ± 1.65 | 25.47 ± 0.20 |
| 3 | 254.61 ± 0.29 | 25.33 ± 0.16 |
| **Median** | **251.91** | **25.33** |

The median of each column is the middle of the three printed values. The two medians come from different runs (pp512 from run 2, tg128 from run 3). Run 1 was a little slower on both tests, which is consistent with a cold first run.

## 2. Measured against estimated

MeshFit's preset for this machine: 10.7 GB usable for models (two thirds of 16 GB), 200 GB/s memory bandwidth (Apple's published figure for M1 Pro).

| | Generation (tok/s) |
|---|---|
| MeshFit estimate: 200 × 0.6 ÷ (8.2 × 4.85 ÷ 8) | 24.14 (derived) |
| llama-bench tg128, median of 3 | 25.33 |
| Gap (measured minus estimate, as a share of the estimate) | +4.9% (derived) |

On this one machine and model, the estimate was 4.9% below the measured speed. This is a single data point; it does not show the formula holds for other chips or model sizes.

Prompt processing (251.91 t/s for pp512) is not estimated by MeshFit, because it is limited by compute rather than memory bandwidth.

The 30B A3B model was not benchmarked, because this machine has 16 GB of memory.

## 3. mesh-llm gpus

```bash
mesh-llm gpus
```

Exit code 0. Output as printed:

```
🖥️ GPU 0
  Name: Apple M1 Pro
  Stable ID: metal:0
  Backend device: MTL0
  VRAM: 12 GB
  Bandwidth: unavailable
  Unified memory: yes

📡 Advertised to the mesh
  Total device memory: 12.7 GB
  Driver reserved: 0.0 GB
  Configured reserve: 2.1 GB (built-in default)
  Usable for mesh placement: 10.6 GB
  System RAM: 17.2 GB
  Host RAM offload: off (0.0 GB more for the local fit with `gpu.host_ram_offload = true`, never advertised)
  A `serve --max-vram` ceiling would lower the usable share further.
ggml_metal_pso_cache_flush: failed to serialize pipeline cache: Error Domain=MTLBinaryArchiveDomain Code=3 "Nothing to serialize" UserInfo={NSLocalizedDescription=Nothing to serialize}
```

MeshFit's preset (10.7 GB) and Mesh LLM's "Usable for mesh placement" figure (10.6 GB) differ by 0.1 GB on this machine.

Notes on this output, also in the issue draft:

- `VRAM: 12 GB` in the GPU block and `Total device memory: 12.7 GB` in the mesh block appear to describe the same budget with different rounding.
- `System RAM: 17.2 GB` is 16 GiB, which is 17.2 GB in decimal units (17179869184 bytes). It is the same memory as the 16 GB in the machine specs above, not a second figure.
- `Bandwidth: unavailable` on Apple Silicon.
- The last line, `ggml_metal_pso_cache_flush: failed to serialize pipeline cache ... "Nothing to serialize"`, is printed although the command succeeds.

## 4. Mesh LLM serving the same file

Start command. I passed the absolute path of the file downloaded above to `--model`, so the same file was used for both tests:

```bash
mesh-llm serve --model /path/to/Qwen3-8B-Q4_K_M.gguf
```

The API answered on `http://localhost:9337` about 29 seconds after start. `GET /v1/models` listed the model as `local-gguf/sha256-d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.

Note: a plain `serve` created a mesh and printed an invite token to the terminal, although no `--publish` or `--join` flag was given. The log in `bench/mesh-serve.redacted.log` has the mesh id and invite token removed. In a later check (same command, 2026-12-10), `lsof -nP -a -p <pid> -i` showed an established HTTPS connection to `2a01:4f8:1c1c:695b::1`, which is the address `euc1-1.relay.michaelneale.mesh-llm.iroh.link` (one of the built-in iroh relays) resolves to. `serve --help` lists `--local-model-only` for serving without mesh networking.

### One test request

```bash
curl -s -o mesh-response.json \
  -w 'http_code=%{http_code} time_total=%{time_total}s time_starttransfer=%{time_starttransfer}s\n' \
  -H 'Content-Type: application/json' -d @mesh-request.json \
  http://localhost:9337/v1/chat/completions
```

Request body (`bench/mesh-request.json`):

```json
{
  "model": "local-gguf/sha256-d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
  "messages": [
    {
      "role": "user",
      "content": "In three sentences, explain why running an AI model on computers a team already owns can keep their data private."
    }
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false
}
```

curl timing:

```
http_code=200 time_total=4.897261s time_starttransfer=4.890129s
```

Response fields (full response in `bench/mesh-response.json`):

| Field | Value |
|---|---|
| finish_reason | stop |
| usage.prompt_tokens | 34 |
| usage.completion_tokens | 63 |
| timings.prompt_ms | 1266.8803340000002 |
| timings.predicted_ms | 2929.5319590000004 |
| timings.predicted_per_second | 21.505141736533616 |
| timings.prompt_per_second | 26.83757817334624 |

Answer text:

> Running an AI model on computers a team already owns allows them to keep their data private because they control the hardware and software environment. This setup prevents third-party cloud services from accessing or storing sensitive information. By using existing infrastructure, the team maintains full oversight and security of their data throughout the AI development and training processes.

Generation through the API (21.51 tok/s, from `predicted_per_second`) was lower than llama-bench tg128 (25.33 tok/s) on the same file. These measure different things: one cold request with chat templating and a 63 token answer, against a synthetic 128 token generation benchmark. One request is a smoke test, not a benchmark.

### Live answer in the demo video (separate run)

The demo video shows a second, separate request made through Mesh LLM's web console (Chat page) on 2026-12-10, after one warm-up request. Prompt: "Why run AI on computers a team already owns? One sentence." The console's stats line read `16 tok · 17.4 tok/s · TTFT 1668ms`. A crop of that frame is in `bench/video-chat-stats.png`.

| | API test request | Live answer in the video |
|---|---|---|
| Path | `/v1/chat/completions`, curl | Web console Chat page |
| Start | cold (first request after start) | warm (after a warm-up request) |
| Tokens out | 63 | 16 |
| Generation | 21.51 tok/s | 17.4 tok/s |
| Time | 4.90 s end to end | 1.7 s to first token |
| Source | `bench/mesh-response.json`, `bench/mesh-timing.txt` | `bench/video-chat-stats.png` |

The two differ because the prompt, the answer length and the start state differ, and a 16 token answer gives a noisy rate. Neither replaces llama-bench.

## Reproduce on your own M1 Pro

```bash
brew install llama.cpp
brew install Mesh-LLM/tap/mesh-llm

curl -L -o Qwen3-8B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
shasum -a 256 Qwen3-8B-Q4_K_M.gguf   # expect d98cdcbd...5745785

for i in 1 2 3; do llama-bench -m Qwen3-8B-Q4_K_M.gguf -p 512 -n 128; done

mesh-llm gpus
mesh-llm serve --model "$PWD/Qwen3-8B-Q4_K_M.gguf"
# in another terminal, once the API is up:
curl -s http://localhost:9337/v1/models
curl -s -H 'Content-Type: application/json' -d @bench/mesh-request.json \
  http://localhost:9337/v1/chat/completions
```

Replace the `model` value in `mesh-request.json` with the id `/v1/models` returns. Close other GPU heavy apps first; results vary with temperature, power source and background load. These runs were on mains power.
