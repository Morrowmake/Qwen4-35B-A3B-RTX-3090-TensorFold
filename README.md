<h1 align="center">Qwen4-35B-A3B (FITQ 3.20 bpw) on 1× RTX 3090 (24 GB)</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a> · <code>1× 24 GB</code> RTX 3090 (<code>sm_86</code>) · TensorFold 1.3.10</sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="https://github.com/Morrowmake/fitq" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/FITQ%20Format-Spec%20%26%20Vectors-D97706?style=for-the-badge" alt="FITQ Format Specification" height="28" /></a>
</p>

> **[PENDING FINAL BENCHMARKS]** — Final `sparkDash` hero card and optimized `PrefillBench` / `DecodeBench` speed tables will be added once Ampere kernel tuning and final patch export are complete.

Dockerized serving recipe for **[`Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-FITQ-3.20bpw-Morrowmake)** (`36.23 GB` on disk; **`13.93 GiB` text GPU weights** + `~20.5 GB` host-RAM n-gram PLE table) with the standalone **[`Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake`](https://huggingface.co/Morrowmake/Qwen4-35B-A3B-DFlash2-FITQ-8.00bpw-Morrowmake)** drafter (`522.6 MB`, `8.00 bpw` `plain8` unrotated) on a `24 GB` NVIDIA RTX 3090 using **TensorFold 1.3.10** (`2866350d5c` + [`patches/`](patches/)).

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
1. Build `tensorfold-fitq:2866350-sm86` from pinned upstream TensorFold (`2866350d5c4230832e5f2807f9e78d6172056275`) + [`patches/`](patches/) using pinned Zig `0.17.0` and `libtfgrammar.so` (`xgrammar v0.2.8`).
2. Download the model, companion tokenizer/config files, and DFlash2 drafter into `$HOME/models/hf/` via resumable `curl` (`HF_TOKEN` is sent if set), link `model.fitq` and `drafter.fitq`, and verify `FITQ` magic bytes and pinned SHA-256 checksums.
3. Validate serving flags, launch the container on `GPU 0` (`1 × 256K` context, `int8` KV, DFlash2), wait for `/health`, and run a live `/v1/chat/completions` smoke test.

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

After `13.93 GiB` text GPU weights, the `0.49 GiB` standalone DFlash2 drafter (`8.00 bpw` `plain8` unrotated; `+38 MiB` live VRAM over `6.00 bpw`, still comfortably `< 24 GiB`), runtime scratch, and the `1 GiB` VRAM reserve (`~20.5 GB` of the checkpoint is the 8-bit n-gram PLE table streamed from host RAM), a `24 GB` RTX 3090 has **`~8 GiB` free** for active KV streams and the GPU prompt cache. With `--kv-cache int8` (default), KV storage across the 10 full-attention layers is `13,600 B/tok` (`~13.0 MiB / 1K tokens`) plus `~64 MiB` of fixed Gated DeltaNet/conv/PLE state per stream.

| Preset | Command | Active Streams (`PARALLEL × CONTEXT`) | Est. KV + State |
|---|---|---|---:|
| **`1 × 256K` `int8` KV *(default)*** | `./start.sh` | `1 × 256K` (`CONTEXT=266240`) | `~3.44 GiB` |
| **`4 × 128K` `int8` KV** | `PARALLEL=4 CONTEXT=131072 ./start.sh restart` | `4 × 128K` (`512K` total KV tokens) | `~6.9 GiB` |
| **`8 × 64K` `int8` KV** | `PARALLEL=8 CONTEXT=65536 ./start.sh restart` | `8 × 64K` (`512K` total KV tokens) | `~7.1 GiB` |
| **`16 × 16K` `int8` KV** | `PARALLEL=16 CONTEXT=16384 ./start.sh restart` | `16 × 16K` (`256K` total KV tokens) | `~4.3 GiB` |

---

## Quality Evaluation (Published Checkpoint Fidelity)

Measured against exact BF16 `Qwen/Qwen4-35B-A3B` with INT8 dynamic activations (batch size 16):

| Evaluation Set | Scored Tokens | Forward KL | BF16 Self-Noise | vs. BF16 Self-Noise | Top-1 | Top-5 | Confident Flips (`p ≥ 0.90`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Held-out self-generated replies (`48` conversations) | `41,389` | `0.117471` | `0.022522` | `5.22×` | `90.76%` | `99.27%` | `0.682%` |
| Built-in `fitq eval` benchmark (`48` documents) | `32,102` | `0.095096` | `0.015097` | `6.30×` | `89.48%` | `99.13%` | `0.254%` |

---

## Performance (`1× RTX 3090`, `24 GB`, `3.20 bpw`, `--kv-cache int8`, DFlash2)

> **[PENDING FINAL BENCHMARKS]**

### `sparkDash PrefillBench` (`4K–256K`, `--context 266240 --parallel 1`)

| Context | Actual Prompt Tokens | Prefill Speed (tok/s) | Median TTFT |
|---|---:|---:|---:|
| `4K`–`256K` | `[PENDING FINAL BENCHMARKS]` | `[PENDING FINAL BENCHMARKS]` | `[PENDING FINAL BENCHMARKS]` |

### `sparkDash DecodeBench` (`C1–C16`, `--kv-cache int8`, DFlash2)

| Concurrency | Prose — Aggregate *(Mean / user)* | Code — Aggregate *(Mean / user)* | Structured — Aggregate *(Mean / user)* |
|---:|---:|---:|---:|
| `1`–`16` | `[PENDING FINAL BENCHMARKS]` | `[PENDING FINAL BENCHMARKS]` | `[PENDING FINAL BENCHMARKS]` |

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
| `PROMPT_CACHE_GIB` | *(auto)* | Cap GPU prompt cache size in GiB |
| `HOST_MEM_FLOOR_GIB` | `28` | Pre-flight host RAM floor in GiB (for `~20.5 GB` host-RAM PLE table) |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `1` | VRAM reserve in GiB (raise to `2`–`3` if GPU drives a desktop) |
| `TENSORFOLD_API_KEY` | *(unset)* | Optional bearer token for the API (passed into container by name only) |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for `scripts/fetch.sh` |
| `MODEL_DIR` / `DRAFTER_DIR` | `$HOME/models/hf/...` | Local checkpoint directories |

Extra CLI arguments passed to `./start.sh` are appended to `tensorfold-native serve` after the defaults.

---

## Layout & Licence

- [`start.sh`](start.sh) / [`stop.sh`](stop.sh) — Container lifecycle, pre-flight checks, smoke test, and graceful shutdown
- [`scripts/`](scripts/) — [`config.sh`](scripts/config.sh), [`prepare.sh`](scripts/prepare.sh), [`fetch.sh`](scripts/fetch.sh), [`banner.sh`](scripts/banner.sh)
- [`patches/`](patches/) — Patch series applied on top of pinned upstream TensorFold `1.3.10` (`2866350d5c`) *(placeholder until final patch export)*
- **Licence:** Apache License 2.0 (`Copyright 2026 Morrowmake`, see [`LICENSE`](LICENSE)).
