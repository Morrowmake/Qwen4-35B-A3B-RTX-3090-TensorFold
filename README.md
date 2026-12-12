<h1 align="center">Qwen4-35B-A3B (FITQ 3.20 bpw) on 1× RTX 3090 (24 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>1× 24 GB</code> RTX 3090 (<code>sm_86</code>) · TensorFold 1.3.10</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

<p align="center">
  <img src=".github/sparkdash-qwen4-35b-a3b-3p20bpw-rtx3090.webp" alt="Qwen4-35B-A3B 3.20 bpw sparkDash Benchmark on 1× RTX 3090 (24 GB, 350 W stock)" width="100%" />
</p>

Dockerized serving recipe for **[`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake)** (`v1.0.2`, `36.215 GB` on disk; **`13.922 GiB` text GPU weights** + `~20.5 GB` host-RAM n-gram PLE table) with the standalone **[`Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake)** drafter (`522.6 MB`, `8.00 bpw` `plain8` unrotated) on a `24 GB` NVIDIA RTX 3090 using **TensorFold 1.3.10** (`2866350d5c` + [`patches/`](patches/)).

> **Have a `64 GB` GPU (`CMP 170HX` / `A100`)?** See [`Morrowmake/Qwen4-35B-A3B-CMP-170HX-TensorFold`](https://github.com/Morrowmake/Qwen4-35B-A3B-CMP-170HX-TensorFold) (`5.00 bpw`, `44.19 GB` disk / `21.35 GiB` GPU weights).
>
> **Hardware status:** Hardware testing and tuning cover **NVIDIA Ampere (`sm_80` / `sm_86`)** only. Newer NVIDIA GPUs (`sm_89` / `sm_120` / `sm_121`) and Apple Silicon (`Metal`) are not yet hardware-tested or tuned.

---

## Quick Start

```bash
git clone https://github.com/Morrowmake/Qwen4-35B-A3B-RTX-3090-TensorFold.git
cd Qwen4-35B-A3B-RTX-3090-TensorFold
./start.sh
```

On the first run, `./start.sh` automatically runs `./scripts/prepare.sh` to:
1. Build `tensorfold-fitq:2866350-sm86` from pinned upstream TensorFold (`2866350d5c4230832e5f2807f9e78d6172056275`) + [`patches/`](patches/) (`0001-fitq-qwen4-cuda.patch`, `0002-qwen4-sampler-and-gdn-optimizations.patch`, `0003-qwen4-cuda-vision.patch`, `0004-qwen4-oct-sparse-prefill-causal-mask.patch`, `0005-fitq-page-release.patch`, and `0006-qwen4-int8-kv-ikc-ring.patch`) using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model, companion tokenizer/config files, and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set), link `model.fitq` and `drafter.fitq`, and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch the container on `GPU 0` (`1 × 256K` context, `int8` KV, `1.35 GiB` auto GPU prompt cache, DFlash2, CUDA vision enabled), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

Stop cleanly with `./stop.sh`. Preview the Docker command without launching via `DRY_RUN=1 ./start.sh`.

```bash
curl -s http://127.0.0.1:8000/v1/models

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 512
}'
```

---

## Updating

```bash
git pull && ./start.sh restart
```

`./start.sh restart` automatically detects patch changes, skips re-downloading and re-verifying already-checked weights, reuses cached CUDA/Zig Docker layers (and BuildKit Zig cache), rebuilds only the patched engine, and restarts the server cleanly.

---

## Requirements

- Linux host with Docker and the NVIDIA Container Toolkit (`--gpus`)
- `1× 24 GB` NVIDIA GPU (`RTX 3090` / `sm_86`)
- `>= 15 GB` free disk under Docker root for the image build + `~37 GB` for checkpoints
- `>= 28 GiB` free host RAM (`HOST_MEM_FLOOR_GIB=28`) — `Qwen4-35B-A3B` streams its `~20.5 GB` 8-bit n-gram PLE table from host RAM without occupying GPU VRAM

---

## Presets & VRAM Sizing (`24 GB` GPU)

After `13.922 GiB` text GPU weights, the `0.49 GiB` standalone DFlash2 drafter (`8.00 bpw` `plain8` unrotated), `1.52 GiB` (`1,552 MiB` measured) Qwen4 ViT vision tower + scratch (`VISION=1`, default; pass `VISION=0` for text-only to reclaim `~1.52 GiB` for extra prompt cache), runtime scratch, and the `1 GiB` VRAM reserve (`~20.5 GB` of the checkpoint is the 8-bit n-gram PLE table streamed from host RAM), TensorFold pre-allocates `PARALLEL × CONTEXT` upfront and assigns leftover VRAM to the auto-sized GPU prompt cache. With `--kv-cache int8` (default), KV storage across the 10 full-attention layers is `13,600 B/tok` (`~13.0 MiB / 1K tokens`) plus `~64 MiB` of fixed Gated DeltaNet/conv/PLE state per stream.

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Measured VRAM (`VISION=1`) | Auto GPU Prompt Cache (`VISION=1`) | Headroom Below `24 GiB` |
|---|---|---|---:|---:|---:|
| **`1 × 256K` `int8` KV *(default)*** | `./start.sh` | `1 × 256K` (`CONTEXT=266240`) | `21.19 GiB` *(20.91 GiB idle; 19.89 GiB text-only)* | `1.35 GiB` *(3.15 GiB `VISION=0`)* | `2.81 GiB` |
| **`4 × 96K` `int8` KV** | `PARALLEL=4 CONTEXT=98304 ./start.sh restart` | `4 × 96K` (`384K` total KV tokens) | `22.29 GiB` *(21.69 GiB text-only)* | auto *(1.69 GiB `VISION=0`)* | `1.71 GiB` |

---

## Quality Evaluation (Published Checkpoint Fidelity)

**`v1.0.2` upgrade (`fitq v1.0.2`, current `main`):** Re-quantized with `fitq v1.0.2`, cutting forward KL by **`-43.63%`** (`0.082501 → 0.046506`) across **`84 / 84`** held-out documents (`eval_v4`: `72×4K + 12×16K`), raising Top-1 agreement from `91.18% → 93.26%`, cutting high-confidence flips (`p ≥ 0.90`) from `424 → 178`, lowering `Δ PPL` from `+2.25% → +0.82%`, and reducing file size by **`-11.55 MB`** (`13.922 GiB` text GPU weights; prior weights preserved at Hugging Face tag `v1.0.1`).

Earlier `v1.0.1` baseline measured against exact BF16 `Qwen/Qwen4-35B-A3B` with INT8 dynamic activations (batch size 16):

| Evaluation Set | Scored Tokens | Forward KL | BF16 Self-Noise | vs. BF16 Self-Noise | Top-1 | Top-5 | Confident Flips (`p ≥ 0.90`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out self-generated replies (`48` conversations) | `41,389` | `0.117471` | `0.022522` | `5.22×` | `90.76%` | `99.27%` | `0.682%` |
| Built-in `fitq eval` benchmark (`48` documents) | `32,102` | `0.095096` | `0.015097` | `6.30×` | `89.48%` | `99.13%` | `0.254%` |

### Served End-to-End Verification (`TensorFold 1.3.10`, `int8` KV + `8.00 bpw` DFlash2)

Measured live through the served OpenAI API (`--kv-cache int8`, FP32 Gated DeltaNet state, live `8.00 bpw` `plain8` DFlash2 drafter, `xgrammar`, model-card sampling `temperature=0.6`, `top_p=0.95`, `top_k=20`, thinking on):

| Benchmark | Result | Details |
|---|---|---|
| **`GSM8K-Platinum`** (`1,209` items) | **`98.84%`** (`1,195 / 1,209`) | `0` token-cap hits, `0` loops (`p = 0.27` vs. `5.00 bpw`) |
| **Long-Context (`16K / 64K / 128K`)** (`180` probes) | **`100.0%`** (`180 / 180`) | `RULER` Multi-Key + 5-Hop Variable Tracking + Zero-Overlap `NoLiMa` (`60/60` at `16K`, `60/60` at `64K`, `60/60` at `128K`, `0` loops) |
| **`IFEval`** (`541` prompts / `834` instructions) | **`76.89%`** / **`82.97%`** *(strict)* | Official Google checker, thinking on (`80.96%` prompt / `85.97%` instruction loose; `p = 0.75` / `0.92` vs. `5.00 bpw`) |
| **100-Prompt Loop / JSON Canary** | **`1.0` loop / 100** | **`100%` valid JSON** on all EOS-completed schema prompts (`36 / 36`) |

Across all paired comparisons against the flagship [`5.00 bpw` checkpoint](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake), McNemar exact tests show no statistically significant difference (`p ≥ 0.27` on every suite).

---

## Performance (`1× RTX 3090`, `24 GB`, Stock `350 W`, `3.20 bpw`, `--kv-cache int8`, DFlash2)

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`, `3.15 GiB` auto GPU prompt cache, `19.89 GiB` peak VRAM)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K` | `4,148` | `10,194.9` | `0.44 s` |
| `8K` | `8,240` | `9,630.8` | `0.89 s` |
| `16K` | `16,431` | `9,116.9` | `1.83 s` |
| `32K` | `32,817` | `8,692.4` | `3.81 s` |
| `64K` | `65,584` | `8,166.9` | `8.06 s` |
| `128K` | `131,121` | `7,547.7` | `17.40 s` |
| `256K` | `262,193` | `6,580.4` | `39.88 s` |

### `sparkDash DecodeBench` (`C1–C4` at `96K`, `--context 98304 --parallel 4 --kv-cache int8`, DFlash2, `1.69 GiB` auto GPU prompt cache, `21.69 GiB` peak VRAM)
`21 / 21` streams OK (`0` failures; `temperature 0.7`, `top-k 20`, `max_tokens 400`, thinking off):

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1` | `263.4 tok/s` *(263.4)* | `550.7 tok/s` *(550.7)* | `683.0 tok/s` *(683.0)* |
| `2` | `448.1 tok/s` *(228.7)* | `854.8 tok/s` *(440.9)* | `1,111.7 tok/s` *(568.6)* |
| `4` | `640.9 tok/s` *(173.0)* | `1,145.4 tok/s` *(324.1)* | `1,663.1 tok/s` *(436.1)* |

### Kernel Optimizations (`patches/0002-qwen4-sampler-and-gdn-optimizations.patch`)

Six Ampere (`sm_80` / `sm_86`) CUDA optimizations layered cleanly on top of `0001-fitq-qwen4-cuda.patch` (`0 B` register spills across all new `sm_86` kernels; `203/203` host unit tests pass):
1. **Sliced top-k sampler wiring (`cuda_draw.zig`)** + **1-pass `uint4` pigeonhole `slice_top` (`sample_slices.cuh`)**
2. **Unified 512-thread preloaded-state multi-row GDN (`qwen4_kv8.cu`, `cuda_gdn.zig`)**
3. **16-row eighth-block narrow `plain8` decode (`fitq_narrow.cuh`, `fitq_dec.cu`, `fitq_p5.zig`, `fitq.zig`)**
4. **Fused MoE FP32 mix + HC writeback + RMSNorm (`qwen4_hc.cu`, `cuda_hc.zig`, `cuda_fitq.zig`, `cuda_gpu.zig`)**
5. **Direct-register & Split-K BF16 `hc.down` + `shared.down` (`qwen4_projection.cu`, `cuda_gpu.zig`)**

Interleaved `A1 -> B1 -> A2 -> B2` verification on a stock `350 W` `1× RTX 3090` (`sm_86`, `--context 98304 --parallel 4 --kv-cache int8 --thinking`, `8.00 bpw` DFlash2, `256` completion tokens, `3` reps/cell/leg; `8/8` exactness pass across math, JSON, `4K` needle, and code):

| Cell | Stock (`0001`) `ms/round` | Optimized (`0001 + 0002`) `ms/round` | Round-Time Speedup | Aggregate Throughput (`0001` → `0001 + 0002`) |
|---|---:|---:|---:|---:|
| `T=0.7, top_k=20, C=1` | `10.89 ms` | `10.54 ms` | **`+3.28%`** (`-0.35 ms`) | `366.1 → 379.3 tok/s` (**`+3.62%`**) |
| `T=0.7, top_k=20, C=4` | `20.08 ms` | `19.83 ms` | **`+1.30%`** (`-0.25 ms`) | `675.1 → 689.4 tok/s` (**`+2.12%`**) |
| `T=0.0, C=1` | `10.39 ms` | `10.26 ms` | **`+1.26%`** (`-0.13 ms`) | `10.53 → 10.22 ms/rnd` (`+3.03%`), `366.4 → 368.1 tok/s` *(12-prompt greedy mean)* |
| `T=0.0, C=4` | `20.06 ms` | `19.46 ms` | **`+3.07%`** (`-0.60 ms`) | `740.1 → 742.0 tok/s` (**`+0.25%`**) |

### Memory & Context Optimizations (`patches/0005` & `patches/0006`, contributed by `@nvmmonkey`)

Two lossless patches on top of `0001`–`0004` that drastically cut host RSS on `~30 GB` RAM machines and reclaim `int8` KV VRAM without changing any model weights or outputs:
1. **[`0005-fitq-page-release.patch`](patches/0005-fitq-page-release.patch):** Releases host pages of GPU-uploaded FITQ records after load-time `pread` integrity hashing and device upload, keeping only the host-read PLE n-gram table and embedding mapped (`MADV_RANDOM`). Host process RSS after load drops from **`34.19 GiB → 0.79 GiB`** (`-97.7%`). Optional environment flags (forwarded automatically by `./start.sh`): `TF_FITQ_RELEASE=0` (keep all pages mapped), `TF_FITQ_HASH_READ=mmap` (hash through mapping), `TF_FITQ_HASH_DROP=gpu` (drop GPU-bound pages during hashing), `TF_FITQ_PREFETCH=1` (opt-in background `pread` prefetch of host-read records when `MemAvailable` allows, cleanly joined on shutdown).
2. **[`0006-qwen4-int8-kv-ikc-ring.patch`](patches/0006-qwen4-int8-kv-ikc-ring.patch):** Stores the `--kv-cache int8` raw BF16 indexer key cache (`IKC`) in a lossless `8,192`-row ring (`pos & 8191`, ring-aware pooling for both text and `0003` M-RoPE vision paths, prompt-cache tag `qwen4-i8kv-ikr8192-v1`; BF16 KV unchanged). Cuts default `1 × 256K` (`VISION=1`, `1.35 GiB` prompt cache) VRAM by **`-640 MiB`** (`21,544 → 20,904 MiB`, `3.67 GiB` headroom below `24 GiB`), and fits **`2 × 327K`** (`23,502 MiB` / `22.95 GiB`) or **`1 × 655K`** (`23,696 MiB` / `23.14 GiB`) under `24 GiB` in text-only (`VISION=0`) mode (`PARALLEL=2 CONTEXT=327680 VISION=0 ./start.sh restart` or `CONTEXT=655360 VISION=0 ./start.sh restart`). Bit-identical outputs verified past `8,192` tokens across cold prefill, snapshot save/restore, and live CUDA vision (`compute-sanitizer` `0/0/0`).

---

## Configuration & Environment Overrides

All settings live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `GPU_ID` | `0` | Host GPU index passed to Docker `--gpus device=$GPU_ID` |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Listen address and port |
| `CONTEXT` / `PARALLEL` | `266240` / `1` | Window length and concurrent stream slots |
| `KV_DTYPE` | `int8` | Global KV cache precision (`int8` or `bf16`) |
| `DRAFTS` | `1` | `1` enables DFlash2 (`--drafter`), `0` passes `--no-drafts` |
| `THINKING` / `REASONING_EFFORT` | `1` / *(unset)* | Thinking mode toggle and effort override |
| `VISION` / `VISION_URLS` | `1` / `0` | Enable Qwen4 CUDA vision (`--vision`, `--vision-urls`; pass `VISION=0` for text-only, reclaiming `~1.52 GiB`) |
| `VISION_MAX_IMAGES` / `VISION_IMAGE_TOKENS` | *(unset)* | Optional per-request image count and per-image token cap (`--vision-max-images`, `--vision-image-tokens`) |
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `HOST_MEM_FLOOR_GIB` | `28` | Pre-flight host RAM floor in GiB (for `~20.5 GB` host-RAM PLE table) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB (raise to `2`–`3` if GPU drives a desktop) |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

### Operational Notes
- **Prompt cache on multi-turn vs identical retries:** The automatic GPU prompt cache reuses the full cached prefix on follow-up turns that extend a conversation, while an exact byte-identical retry of the same prompt (such as a `max_tokens=1` benchmark probe) logs `cache=ends_inside` and re-prefills.
- **Native (non-Docker) builds:** If building `tensorfold-native` directly without Docker, place the 4 pinned Qwen4 Ultra release tokenizer assets under `../share/tensorfold/tokenizers/qwen4-ultra/` beside the binary (see [`scripts/prepare.sh`](scripts/prepare.sh)), and run `scripts/fetch.sh drafter "$DRAFTER_DIR"` separately if fetching checkpoints manually.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — [`0001-fitq-qwen4-cuda.patch`](patches/0001-fitq-qwen4-cuda.patch), [`0002-qwen4-sampler-and-gdn-optimizations.patch`](patches/0002-qwen4-sampler-and-gdn-optimizations.patch), [`0003-qwen4-cuda-vision.patch`](patches/0003-qwen4-cuda-vision.patch), [`0004-qwen4-oct-sparse-prefill-causal-mask.patch`](patches/0004-qwen4-oct-sparse-prefill-causal-mask.patch) (causal mask fix in `int8` KV sparse oct prefill past `2,048` tokens, `@nvmmonkey`), [`0005-fitq-page-release.patch`](patches/0005-fitq-page-release.patch) (host page release for GPU-uploaded FITQ records, `@nvmmonkey`), and [`0006-qwen4-int8-kv-ikc-ring.patch`](patches/0006-qwen4-int8-kv-ikc-ring.patch) (lossless `8,192`-row `int8` KV IKC ring, `@nvmmonkey`) applied on top of pinned upstream TensorFold `1.3.10` (`2866350d5c`)
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
