# MeshFit

**Live demo: [meshfit.sjapathway.workers.dev](https://meshfit.sjapathway.workers.dev)**

**Demo video: [meshfit.sjapathway.workers.dev/demo](https://meshfit.sjapathway.workers.dev/demo/)**

MeshFit answers the first question a team asks before running an open AI model on its own hardware: will the model I want actually run on the computers I already have? You pick your machines, a model, a quantisation level and a context length. MeshFit shows whether it fits, how it would be split across machines, an estimated speed, what stays private and what it costs a month, with every formula on the page and a real benchmark to check the estimate against.

It is an independent concept I built for my application to General Inference. It is not an official General Inference product.

![MeshFit in light mode](docs/screenshot-light.png)

## Why I built it for General Inference

General Inference turns the computers a team already owns into one AI system. The capability is unfamiliar to most people, and the first thing they need to know is whether it will work on their machines. I wanted a screen that answers that on the first try, explains why, and then proves the explanation with measurements instead of asking to be trusted.

To check the idea against the real stack, I installed Mesh LLM on my own laptop, read what it detects on Apple Silicon, and served a model through its OpenAI compatible API. The usable memory figure Mesh LLM reports (10.6 GB on my machine) is the number MeshFit would read instead of a preset. The details are in [RESULTS.md](RESULTS.md).

## What is on the page

1. **Fit.** One memory column per machine. The model fills them, striped by layer, with the KV cache shown separately. The verdict panel says whether it runs on one machine, across several, or not yet, and why.
2. **Speed.** The same answer streams at the estimated rate, at my measured rate, and at human reading speed, so the number has a feel.
3. **Maths.** Every figure on the page comes from the lines in this section.
4. **Cost.** Electricity for your machines against renting the same tokens. The prices are editable examples.
5. **Evidence.** The estimate next to a real llama-bench run on my MacBook Pro M1 Pro, with the raw output of all three runs.
6. **Mesh LLM.** The output of `mesh-llm gpus` on my laptop, one API test request through Mesh LLM (21.51 tok/s), the separate live answer shown in the demo video (17.4 tok/s, labelled as a different run), and a sketch of how MeshFit could plug into it.
7. **Built.** What the project shows, with each card pointing at its evidence on the page.

A separate page at `/demo/` plays a two minute walkthrough in my own voice, with burned-in subtitles and clickable chapters.

![Evidence section with the raw llama-bench output](docs/screenshot-evidence.png)

## How the estimates are calculated

All sizes are in decimal GB. Constants are in `public/index.html`: `EFF = 0.6`, `OVH = 0.5`, `HOP = 0.003`.

**Weights**

```
weights_GB = parameters_in_billions × bits_per_weight ÷ 8
```

Bits per weight: Q4_K_M 4.85, Q5_K_M 5.7, Q8_0 8.5, F16 16.

**KV cache (conversation memory)**

```
kv_GB = 2 × layers × kv_heads × head_dim × context_tokens × 2 bytes ÷ 1e9
```

The first 2 is keys plus values. The last 2 bytes assumes an F16 cache.

**Total memory needed**

```
need_GB = weights_GB + kv_GB + 0.5 GB runtime overhead
```

**Memory available per machine.** A preset per machine. For Apple Silicon it is the share macOS lets the GPU use: about two thirds of RAM at 16 GB (10.7 GB), about 75% at 32 GB and above. For discrete GPUs it is the card's VRAM.

**Placement**

- *Solo:* if one machine has enough memory, the fastest of those (by bandwidth) runs it alone.
- *Mixture of experts:* each machine keeps a shared core (15% of the weights) plus an equal slice of the experts.
- *Layer pipeline:* otherwise layers are assigned in order to machines sorted by bandwidth, as many as fit on each.

**Speed.** Token generation on these machines is mostly limited by memory bandwidth, because every generated token reads the active weights once.

```
solo or experts:  tok/s = bandwidth_GBps × 0.6 ÷ active_weights_GB
pipeline:         tok/s = 1 ÷ ( Σ shard_GB ÷ (bandwidth_GBps × 0.6) + hops × 3 ms )
```

For dense models the active weights are all the weights. For mixture of experts models they are the active parameters only.

**Check against a real run.** For Qwen3 8B Q4_K_M on my M1 Pro (200 GB/s), the formula gives 200 × 0.6 ÷ 4.97 = 24.1 tok/s. llama-bench measured 25.33 tok/s (median of 3), so the estimate was 4.9% below the real speed on this one machine and model.

## Known limits of the estimates

- **One measured data point.** The 0.6 efficiency factor was not fitted; it happened to land within 5% on one M1 Pro with one 8B model. Other chips, larger models and other runtimes can be further off.
- **Prompt processing is not modelled.** It is compute bound, not bandwidth bound. The page shows my measured prompt speed but does not estimate it.
- **Hardware figures are typical public specs**, not detected. Bandwidth and usable memory vary by configuration, OS version and what else is running.
- **The KV cache formula ignores** cache quantisation, sliding window attention and per runtime buffers beyond the flat 0.5 GB.
- **Pipeline speed** assumes a fixed 3 ms per network hop and ignores batching, network bandwidth and overlap between machines.
- **The mixture of experts split** uses a fixed 15% shared core for every MoE model, which is an approximation.
- **Cost** counts electricity at a constant wattage per machine and ignores the price of hardware you already own.
- **Fit is not quality.** A model that fits at Q4 can still answer worse than at Q8.

## Run it locally

The site is two static HTML pages with no build step and no runtime dependencies.

```bash
git clone https://github.com/sja-thedude/meshfit.git
cd meshfit
npx wrangler dev        # serves ./public at http://localhost:8787
```

Opening `public/index.html` straight in a browser also works.

## Deploy

```bash
npx wrangler login      # once
npx wrangler deploy     # uploads ./public as static assets
```

`wrangler.jsonc` names the Worker `meshfit` and serves `./public` as static assets. A small Worker in `src/worker.js` runs only for `/media/*` and adds HTTP Range responses, so the demo video can seek to a chapter before it has fully downloaded.

### Environment variables

| Name | Needed | What it does |
|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID` | Optional | Picks the Cloudflare account when your login has more than one |

See `.env.example`. The page itself needs no keys or secrets.

## Reproduce the benchmark

The exact commands, versions and raw output are in [RESULTS.md](RESULTS.md). In short, on an Apple Silicon Mac:

```bash
brew install llama.cpp
curl -L -o Qwen3-8B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
llama-bench -m Qwen3-8B-Q4_K_M.gguf -p 512 -n 128   # run three times, take the median
```

## Stack

- Two static HTML pages (`/` and `/demo/`): hand written HTML, CSS and JavaScript, no framework, no build
- Sofia Sans Condensed, Instrument Sans and JetBrains Mono from Google Fonts
- Cloudflare Workers static assets for hosting
- llama.cpp `llama-bench` and Mesh LLM for the measurements
- Playwright with Chrome for layout and console checks at 390 px and 1440 px, light and dark
- The demo video is rendered frame by frame on a virtual clock (Chrome DevTools Protocol plus ffmpeg), so playback is smooth regardless of machine load; captions are drawn in the page during capture

## Design notes

- Light and dark themes with re-picked colours, following the system setting by default, with a toggle in the header
- Phone first: no horizontal scroll at 390 px, tap targets of at least 44 px
- Keyed rendering, so memory columns animate to their new level instead of being redrawn
- All motion is switched off under `prefers-reduced-motion`
- Keyboard navigable with visible focus rings; illustrations have text alternatives

| Dark | Phone |
|---|---|
| ![MeshFit in dark mode](docs/screenshot-dark.png) | ![MeshFit on a phone](docs/screenshot-phone.png) |

## Author

Built by SJA (Syeda Juveria Afreen). [LinkedIn](https://www.linkedin.com/in/sja-thedude) · [sja.sjapathway.com](https://sja.sjapathway.com) · [GitHub](https://github.com/sja-thedude)

## Licence

MIT. See [LICENSE](LICENSE).
