<p align="center">
  <img src="docs/assets/bitloom-logo.jpg" alt="BitLoom Logo" width="120" style="border-radius: 22px;" />
</p>

<h1 align="center">BitLoom</h1>

<p align="center">
  <strong>English</strong> | <a href="README_ZH.md">中文</a>
</p>

<p align="center">
  <strong>Run larger models on the GPU you already own.</strong><br/>
  Calibration-free weight compression and fused GPU inference engine for <strong>vLLM 0.35.0</strong> — no calibration dataset, no local CUDA compilation.<br/>
  Fits <strong>Qwen4-35B-A3B Gold</strong> (256E MoE, <code>23.77 GiB</code> GPU + <code>19.07 GiB</code> Diamond FP8 PLE) on a single <strong>32 GB SM120</strong> at full <strong>128K</strong> with native <strong>FULL CUDA Graphs</strong> (<strong>228.4 tok/s B1</strong>, <strong>+36.4% vs NVFP4</strong> · <strong>657.7 B8</strong> · <strong>8/8 PASS</strong>). Shrinks <strong>SenseNova-Loop-9B Gold</strong> to <strong>7.07 GiB</strong> resident (smaller than 4-bit NVFP4, <strong>2.48×–3.43× lower KL</strong>), sweeping NVFP4 on <code>1× SM120</code> (<strong>643.3 tok/s B8</strong> · <strong>62.6 ms TTFT</strong> · <strong>257.8 tok/s B1+DFlash2</strong>) and unlocking <strong>128K / 64K+DFlash2</strong> on <code>1× SM86 (20 GB)</code> where BF16 OOMs. Also proven on <strong>Gemma 4 31B-it Gold</strong> (<code>20.55 GiB</code>, smaller than NVFP4, <code>2× SM86 TP=2</code> <strong>8/8 VQA PASS</strong>) and <strong>Gemma 4 26B</strong> (Gold/Silver, <strong>111/111 PASS</strong> across 3 architectures, <strong>845.8 tok/s B8</strong> on <code>2× SM86</code>).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Open--Core)-blue.svg" alt="License"/></a>
  <a href="benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md"><img src="https://img.shields.io/badge/SenseNova--Loop--9B-643.3%20B8%20%7C%20257.8%20B1%2BDF2-brightgreen.svg" alt="SenseNova-Loop-9B E2E"/></a>
  <a href="benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md"><img src="https://img.shields.io/badge/Qwen4--35B--A3B%20128K-228.4%20B1%20%7C%20FULL%20Graph-38BDF8.svg" alt="Qwen4-35B-A3B 128K"/></a>
  <a href="docker/README.md"><img src="https://img.shields.io/badge/vLLM%200.35.0-7%20Ext%20%7C%2030%20Ops%20%7C%20SM80--120-76B900.svg" alt="Multi-SM"/></a>
</p>

<p align="center">
  <a href="https://aiatechco.com/bitloom.html">Website</a> ·
  <a href="#pick-a-model-for-your-gpu">Pick by VRAM</a> ·
  <a href="#quick-start-one-command-no-local-compilation">Quick Start</a> ·
  <a href="#prebuilt-weights-modelscope">ModelScope Weights</a> ·
  <a href="#2-head-to-head-benchmarks-bitloom-vs-nvfp4-vs-bf16">Benchmarks</a> ·
  <a href="docker/README.md">Docker Guide</a>
</p>

![BitLoom Launch Hero](docs/assets/hero-bitloom.jpg)

---

## Pick a Model for Your GPU

| Your GPU VRAM | Recommended First Run | Larger / Advanced Option | Verification Status |
| :--- | :--- | :--- | :--- |
| **16 GB** | **SenseNova-Loop-9B Gold** (`7.86 GiB` disk / `7.07 GiB` resident) | **Qwen3.5-4B Gold** (`3.84 GiB` compact dense) | Capacity recommendation (no 16 GB online benchmark yet) |
| **20 GB · `SM86`** | **SenseNova-Loop-9B Gold** (`7.07 GiB`, `128K` bare / `64K + DFlash2 Diamond`) | **Gemma 4 26B Silver** (`15.69 GiB`, short context) | `SenseNova-Loop-9B Gold` verified on `1× SM86` (`147.1K KV` bare; `119.9 B1` / `77.7K KV` w/ DFlash2; BF16 OOMs) |
| **24 GB · `SM89`** | **SenseNova-Loop-9B Gold** (`7.07 GiB` resident) | **Gemma 4 26B Gold** (`17.54 GiB`) · **Hy-MT3-30B Gold** (`19.36 GiB`) | Compile audit & Roofline projection only (no live `SM89` card E2E yet) |
| **32 GB · `SM120`** | **Qwen4-35B-A3B Gold** (`228.4 B1` / `657.7 B8`, `128K`, `FULL` Graphs) · **SenseNova-Loop-9B Gold** (`643.3 B8` / `257.8 B1+DF2`) · **Gemma 4 26B Gold** (`17.54 GiB`, `MTP=2`, `128K`, multimodal) | **Gemma 4 31B-it Gold** (`20.55 GiB`, fits single `32 GB`, no live `1× SM120` run yet) | First 3 verified live on `1× SM120` (`Qwen4-35B` `228.4 B1` `+36.4%` vs NVFP4 & `8/8 PASS` @ `128K`; `SenseNova-Loop-9B` sweeps NVFP4); `Gemma 4 31B-it Gold` verified on `2× SM86` (capacity fit on `32 GB`) |
| **2× 20 GB · `SM86`** | **Gemma 4 26B Silver / Gold** (`15.69 / 17.54 GiB`, `EP=2 + MTP=2`) | **Gemma 4 31B-it Gold** (`20.55 GiB`, `TP=2 + MTP=2`, *pure dense: Gold + `TP=2` only, no `Silver`/`EP=2`*) | All verified on `2× SM86`: `31B Gold` (`5.18 s` load, `40.9K KV`, `8/8 VQA PASS`, `90–127 tok/s`, `83.71%` MTP=2 α); `26B Silver` `845.8 B8` / `463.8K KV`, `Gold` `832.3 B8` / `398.7K KV`, `29/29 PASS` |

> **Honest memory & runtime boundaries:**
> - **Weight size ≠ total runtime VRAM.** KV cache, CUDA Graphs, multimodal vision encoders, and speculative draft models all require additional VRAM.
> - **`Gemma 4 31B-it` is pure dense:** Use **BitLoom Gold** (`20.55 GiB`, `-1.15 GiB` smaller than 4-bit NVFP4 `21.70 GiB`) with **`TP=2`** on `2× 20 GB`; `Silver` and `EP=2` are MoE-only and do not apply to 31B.
> - **`SenseNova-Loop-9B` upstream multimodal & batching boundary:** Upstream vLLM PR `#64832` currently serves `SenseNova-Loop-9B` in **text-only mode** (live image probes return `HTTP 400: is not a multimodal model`; `model.visual.*` weights are preserved in the checkpoint awaiting upstream vision wiring). `DFlash2 Diamond` targets `B=1` interactive acceleration (`+15.3%..+17.4%`); for high-concurrency `B ≥ 4`, run bare `BitLoom Gold` (`643.3 tok/s B8`).
> - **`Qwen4-35B-A3B` Diamond FP8 PLE & upstream `DFlash2` boundary:** Upgraded to **`19.07 GiB` Diamond FP8 Host PLE** (`31.57 dB` SQNR, `-20.5 GB` vs BF16), unlocking native `Qwen4ExpPLEFp8EmbeddingMethod` + **`FULL` CUDA Graphs** on `1× SM120 (32 GB VRAM + 62 GiB RAM)` at **`228.4 B1 Code` (`+36.4%` vs RadixArk NVFP4) / `657.7 B8` / `8/8 PASS` @ `128K`**. Upstream vLLM `0.35.0` `Qwen4Exp` does not yet expose an external `DFlash2` proposer (`NotImplementedError`).
> - **`VLLM_BITLOOM_AUTO_KV=fill`** automatically sizes KV cache to fill remaining VRAM; it is designed for dedicated GPUs (or the last service started on a shared GPU) and cannot guarantee zero-OOM under arbitrary concurrent workloads.
> - **`SM89`** passes full zero-spill compilation audits across all kernels, but end-to-end live serving numbers on `SM89` hardware are not yet measured.

---

## Prerequisites

Before running the precompiled container, confirm your host meets these 4 hard requirements:

- **GPU Architecture (`SM80+`)**: `SM80 / SM86 / SM89 / SM90 / SM120` (precompiled fatbin covers all 5 architectures; `SM < 80` is unsupported).
- **Host NVIDIA Driver supporting CUDA 13.0**: Linux driver **`>= 580`** (required by `NVIDIA_REQUIRE_CUDA="cuda>=13.0"` in the runtime image).
- **NVIDIA Container Toolkit**: installed and verified with `docker run --gpus ...`.
- **Disk Headroom**: enough space for the precompiled runtime image plus the model cache volume (`bitloom-cache`). On the first run, wait for the weight download to complete and `GET /health` to return `200` before sending requests; subsequent runs reuse the cache volume and boot in seconds.

## Quick Start (One Command, No Local Compilation)

Pull the precompiled multi-architecture runtime image (`ghcr.io/zji996/vllm-bitloom:v0.35.0`, `vLLM 0.35.0`, zero `nvcc`, 7 precompiled extensions / 30 ops across `SM80–SM120`) and start **`SenseNova-Loop-9B Gold`** (`7.86 GiB` disk / `7.07 GiB` resident; subsequent boots start immediately from the cache volume):

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e HF_HOME=/cache/huggingface \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold \
  --served-model-name bitloom \
  --quantization bitloom \
  --trust-remote-code \
  --max-model-len 32768 \
  --max-num-seqs 8
```

Verify in a second terminal:

```bash
curl -fsS http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitloom","messages":[{"role":"user","content":"Hello! Introduce yourself in two sentences."}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

Optional **`+ DFlash2 Diamond`** (`0-ULP`, `1.42 GiB` draft) for `B=1` interactive acceleration (`257.8 tok/s` on `1× SM120`, `119.9 tok/s` on `1× SM86`): append `--speculative-config '{"method":"dflash","model":"kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond","num_speculative_tokens":7}'` (or mount local paths — see [Docker Guide](docker/README.md)).

- **Model Hub Selection (Important for Users Outside Mainland China)**: All **11 official `kuohao/*-BitLoom-*` repositories are currently hosted on ModelScope**. In mainland China, `BITLOOM_HUB=auto` selects ModelScope automatically. **Outside mainland China (or if the `3.0s` probe times out), pass `-e BITLOOM_HUB=modelscope` explicitly** to avoid falling back to Hugging Face (`404`). Local directory paths (e.g. `serve /models/active`) skip hub probing automatically unless `--speculative-config` references a remote repo ID.
- **Thinking Mode on `SenseNova-Loop-9B`**: Thinking mode is enabled by default, so short `max_tokens` can truncate inside `<think>`. Keep `"chat_template_kwargs":{"enable_thinking":false}` for quick smoke tests, or remove it and raise `max_tokens` for deep reasoning.
- **More Deployment Recipes**: See [Docker Guide](docker/README.md) for `SenseNova-Loop-9B + DFlash2 Diamond`, `Qwen4-35B-A3B Gold + RAM PLE`, `Gemma 4 31B-it Gold` (`TP=2 + MTP=2`), `Gemma 4 26B` (`MTP=2` / `EP=2`), offline air-gapped serving, and `docker compose` templates.

### Pack Your Own BF16 Weights (Calibration-Free CLI)

> **GPU-Accelerated Packing on the Public Repo:** Even though the public Open-Core repository omits proprietary CUDA sources (`csrc/`), the offline packer supports **pure-PyTorch GPU acceleration**. Install with `uv sync --extra gpu` for fast GPU packing (plain `uv sync` installs pure-CPU NumPy only — fine for small models, but slow for `9B`–`31B` checkpoints).

```bash
# Recommended: pure-PyTorch GPU acceleration (works directly on the public Open-Core repo)
uv sync --extra gpu
# Or CPU-only minimal install (small models / CI):
# uv sync

# 1. BitLoom Gold — default flagship tier for both Dense and MoE models
uv run --no-sync bitloom pack-gold /path/to/bf16-model \
  --output-dir /path/to/model-BitLoom-Gold

# 2. BitLoom Silver — MoE-only compact tier (fixed-width lut4_silver routed experts; Dense & Shared MLP stay Gold)
uv run --no-sync bitloom pack-silver /path/to/bf16-moe-model \
  --output-dir /path/to/model-BitLoom-Silver

# 3. Inspect raw weights or verify a packed BitLoom checkpoint (prints JSON; optional --output-md / --output-json)
uv run --no-sync bitloom inspect /path/to/model-BitLoom-Gold
```

> **Three Clean Tiers (Zero Menu Bloat):**
> - **BitLoom Gold** *(Default Flagship)* — Fixed-width `Selectable E4M3 LUT5` (`~5.1 bpw`, `27.0–27.5 dB`). Use for all Dense models and as the accuracy-first default for MoE models.
> - **BitLoom Silver** *(MoE Compact Tier)* — Fixed-width `lut4_silver` on routed MoE experts (`4.34375 bpw` payload+selector, zero variable-length escape stream, zero `K=704` padding), while keeping Dense/Shared MLP at **Gold** and critical experts at BF16. Pure-dense models are intentionally refused and guided to `bitloom pack-gold`.
> - **BitLoom Diamond** *(Lossless / FP8 Ceiling)* — Bit-exact `0-ULP` preservation relative to native source dtypes (`bitmap_bf16` for embeddings/draft heads/critical experts, `qat_mxfp4` for native ≤4-bit QAT weights, and `bitmap_fp8` for native FP8 weights or `31.8 dB` high-fidelity BF16-to-FP8 layers).

---

## Prebuilt Weights (ModelScope)

All **11 official `kuohao/*-BitLoom-*` repositories** are hosted on ModelScope. Users outside mainland China should pass `-e BITLOOM_HUB=modelscope` when pulling directly from Docker.

| Status | ModelScope Repository | Tier | Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Ready** | [`kuohao/Qwen4-35B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-BitLoom-Gold) | Gold | `44.27 GiB` (`25.19` GPU + `19.07` PLE) | **Flagship #1**: 256E MoE + Diamond FP8 Host PLE (`23.77 GiB` resident, **`228.4 B1` / `657.7 B8`**, `128K` `FULL` Graphs on `1× SM120`; see [Docker Guide](docker/README.md#22-qwen4-35b-a3b-gold--diamond-fp8-host-ple-1-sm120-32-gb-128k-full-cuda-graphs)) |
| **Weights Ready (Pending vLLM)** | [`kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond) | Diamond | `0.62 GiB` | 0-ULP DFlash2 draft head for Qwen4-35B *(weights published; awaiting upstream vLLM `Qwen4Exp` proposer wiring)* |
| **Ready** | [`kuohao/SenseNova-Loop-9B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/SenseNova-Loop-9B-BitLoom-Gold) | Gold | `7.86 GiB` (`7.07` GPU) | **Recommended First Run**: 56-step looped hybrid (`-5.1%` smaller than NVFP4, text-only in vLLM PR `#64832`) |
| **Ready** | [`kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond) | Diamond | `1.42 GiB` | 0-ULP DFlash2 draft head (`257.8 tok/s` B1 on `1× SM120`, `119.9 tok/s` on `1× SM86`) |
| **Ready** | [`kuohao/gemma-4-31B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-31B-it-BitLoom-Gold) | Gold | `20.55 GiB` | 60-layer pure-dense multimodal (`-1.15 GiB` smaller than NVFP4, `2× SM86 TP=2` `8/8 VQA PASS`) |
| **Ready** | [`kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond) | Diamond | `0.67 GiB` | 100% 0-ULP `MTP=2` draft head for Gemma 4 31B (`83.71%` combined Text+VQA α) |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Gold) | Gold | `17.54 GiB` | 128E Multimodal MoE (3-arch `111/111 PASS`) |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Silver`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Silver) | Silver | `15.69 GiB` | Fixed-width MoE Silver (`lut4_silver`, `845.8 B8` / `463.8K KV` on `2× SM86`) |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond) | Diamond | `0.59 GiB` | 0-ULP `MTP=2` draft head for Gemma 4 26B |
| **Ready** | [`kuohao/Hy-MT3-30B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Hy-MT3-30B-A3B-BitLoom-Gold) | Gold | `19.36 GiB` | 30B Sparse MoE |
| **Ready** | [`kuohao/Qwen3.5-4B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen3.5-4B-BitLoom-Gold) | Gold | `3.84 GiB` | Compact dense reference (`1,855 B8` on `1× SM120`) |

---

## 1. Packed Weight Footprint: BitLoom vs BF16 & Native QAT4

![BitLoom Flagship Packed Weights](docs/assets/weights-bf16-vs-bitloom.jpg)

| Flagship Model | **BitLoom (Measured)** | **Native Baseline** | **Compression & Fidelity** |
| :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B** *(256E MoE + Host PLE)* | **Gold `25.19 GiB` GPU** (`23.77 GiB` resident) + **`19.07 GiB` FP8 PLE** (`44.27 GiB` total) | `63.92 GiB` GPU + `38.15 GiB` PLE | **`2.54×` GPU & `2.00×` PLE shrink** · `27.18 dB` MoE W2 / `31.57 dB` FP8 PLE · **single `32 GB SM120` `128K` `FULL` Graphs `228.4 B1` (`+36.4%` vs NVFP4) `8/8 PASS`** |
| **SenseNova-Loop-9B** *(56-Step Looped Hybrid)* | **Gold `7.86 GiB` disk** (`7.01` text / `7.07` vLLM resident)<br/>**+ DFlash2 Diamond `1.42 GiB`** (`8.62 GiB` combined) | `17.54 GiB` BF16 (`16.69` text)<br/>*(NVFP4: `8.28 GiB` disk / `9.91 GiB` resident)* | **Smaller than 4-bit NVFP4 (`-5.1%` disk / `-2.84 GiB` VRAM)** · `27.49 dB` · `KL 0.0720` (**`2.48×–3.43×` lower vs NVFP4**), `tech_zh` Top-1 **`+12.54 pp`** |
| **Gemma 4 31B-it** *(60L Pure-Dense Multimodal)* | **Gold `20.55 GiB`** (`5.13 bpw` backbone)<br/>**+ Assistant Diamond `0.67 GiB`** (`0-ULP`) | `58.25 GiB` BF16<br/>*(NVFP4: `21.70 GiB`)* | **`2.83×` shrink · `-1.15 GiB` (`-5.3%`) smaller than 4-bit NVFP4** · `27.43 dB` backbone SQNR + `0-ULP` tied throat · *Dense uses Gold directly* |
| **Gemma 4 26B-A4B-it** *(128E Multimodal MoE)* | **Gold `17.54 GiB`** (`5.09 bpw` lossy)<br/>**Silver `15.69 GiB`** (`4.34 bpw` MoE / `4.42 bpw` lossy) | `48.07 GiB` BF16<br/>*(NVFP4: `15.29 GiB`)* | **`2.74×–3.06×` shrink** · Gold `KL 0.0326` (`4.52×` < W4A4); fixed-width Silver `KL 0.0364` (`2.27×` < W4A16) · **`29/29 PASS`** |
| **Hy-MT3-30B-A3B** *(30B Sparse MoE)* | **Gold `19.36 GiB`** (`5.09 bpw` lossy) | `55.66 GiB` BF16 | **`2.89×` smaller** · `27.54 dB` dense / `27.21 dB` MoE W2 · fits a **single `24 GB` GPU** |
| **Qwen3.5-4B** *(Compact Dense Reference)* | **Gold `3.84 GiB`** (`5.14 bpw` dense) | `8.68 GiB` BF16<br/>*(NVFP4: `4.86 GiB`)* | **`-21.1%` smaller than NVFP4** · `27.52 dB` · `6.68×` lower KL vs W4A4 (`96.37%` Top-1) · *Dense uses Gold directly* |
| **DeepSeek-V4.1-Flash-1214** *(763B QAT4 · Capacity)* | **Diamond `447.76 GiB`** (`274.55` GPU + `173.22` Engram) | `475.24 GiB` Official MXFP4 QAT (`286.41` GPU + `188.83` Engram) | **`-27.48 GiB` (`-5.78%`) 100% 0-ULP lossless** (`0` lossy layers, `481/481` SHA-256 OK, [Inventory](benchmarks/results/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.md)) |
| **MTP / DFlash2 Speculative Drafts** | **Diamond `1.42`** / **`0.67`** / **`0.62`** / **`0.59 GiB`** | `1.80` / `0.87` / `0.81` / `0.78 GiB` BF16 | **`1.27×–1.31×` smaller · 100% 0-ULP bit-exact** (`bitmap_bf16`, zero acceptance loss) |

---

## 2. Head-to-Head Benchmarks: BitLoom vs NVFP4 vs BF16

![BitLoom vs NVFP4 vs BF16 3-Architecture Showdown](docs/assets/bench-bf16-nvfp4-bitloom.jpg)

| Model · Benchmark Anchor | **BitLoom Gold & MoE Silver (Measured)** | **NVFP4 (`4-bit`)** | **BF16 Master** | **Measured Verdict ([Qwen4 FP8 PLE E2E](benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md) · [SenseNova Acc](benchmarks/results/2026-12-16-sensenova-loop-9b-pack-accuracy.md) / [E2E](benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md) · [Gemma 4 31B](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md) · [Gold 3-Arch](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver E2E](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md))** |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B · `1× SM120 (32 GB)` (`128K`)** | **Gold (`Diamond FP8` PLE + `FULL`)**: **`23.77 GiB` GPU** · **`181.9K KV`** · **`8/8 PASS`**<br/>**`228.4 B1`** · **`350.6 B4`** · **`657.7 B8`** · **`39.8 s`** load *(up from `22.3 B1` `PIECEWISE`)* | `RadixArk NVFP4`: `23.13 GiB` · `209.3K KV` · `8/8`<br/>`167.4 B1` · `382.5 B4` · `680.6 B8` *(`FP8` PLE + `FULL`)* | OOM (`63.9 > 32 GB`) | **`228.4 B1 Code` (`+36.4%` faster than NVFP4, `10.23×` vs legacy PIECEWISE) · `657.7 B8` · `15.0×` faster load · `8/8 PASS` @ `128K`** with zero manual workarounds |
| **SenseNova-Loop-9B · Exact Full-Vocab Accuracy** | **Gold**: **`KL 0.0720` · `Top-1 93.03%` · `27.49 dB`** (`7.86 GiB`) | W4A16 `0.1788 / 88.9%`<br/>W4A4 `0.2474 / 86.4%` *(`8.28 GiB`)* | `0.0000 / 100%`<br/>*(`PPL 5.01`, `17.54 GiB`)* | **Cuts KL `2.48×` vs W4A16 (`3.43×` vs W4A4), leads `tech_zh` Top-1 by `+12.54 pp`, and is smaller than NVFP4** |
| **SenseNova-Loop-9B · `1× SM120 (32 GB)` (`128K`)** | **Gold**: **`338.7 B4` · `643.3 B8` · `62.6 ms TTFT` · `357.8K KV` · `7/8`**<br/>**+DFlash2 Diamond**: **`257.8 B1 Code`** · `65.5 ms` · `267.0K KV` | Bare: `322.3 B4` · `612.0 B8` · `89.8 ms` · `340.1K` · `6/8`<br/>+DF2: `219.5 B1 Code` · `90.6 ms` · `236.4K` | Bare: `50.2 B1` · `343.6 B8` · `223.4K`<br/>+DF2: `143.8 B1 Code` | **Bare Gold sweeps NVFP4 W4A4 (`+5.1%` B4/B8, `1.44×` faster TTFT, `+17.7K` KV, `7/8` vs `6/8`); `+DFlash2 Diamond` hits `257.8 B1` (`+17.4%` vs NVFP4+DF2, `1.79×` BF16+DF2)** *(text-only via PR `#64832`; use bare Gold for `B ≥ 4`)* |
| **SenseNova-Loop-9B · `1× SM86 (20 GB)`** | **Gold**: **`128K` (`147.1K KV`)** · `98.6 ms TTFT` · `7/8`<br/>**+DFlash2 Diamond**: **`64K` (`77.7K KV`)** · **`119.9 B1 Code`** | Bare: `128K` (`136.6K KV`) · `119.3 ms` · `7/8`<br/>+DF2: **`32K` (`42.4K KV`)** · `103.9 B1 Code` | **OOM** (`~26.5 > 20 GB`) | **BF16 OOMs; Gold unlocks full `128K`, and `Gold + DFlash2 Diamond` unlocks `64K` (`+83.4%` KV) & `+15.3%` faster B1 Code over NVFP4+DF2** |
| **Gemma 4 31B-it · `2× SM86 (TP=2, MTP=2)`** *(60L Pure-Dense)* | **Gold + Diamond**: **`20.55 GiB`** · **`5.18 s`** load · **`40.9K KV`** · **`90–127 tok/s`** (`112.8` sustained `1024px` VQA) · **`83.71%`** MTP α · **`4/4 + 8/8 VQA PASS`** | `21.70 GiB` *(no live `2× SM86` run yet)* | OOM (`58.3 > 40 GB`) | **Smaller than 4-bit NVFP4 (`-1.15 GiB`) with `27.43 dB` backbone SQNR & `0-ULP` throat/draft; boots in `5.18 s` on `2× SM86 (TP=2)` with `100%` VQA pass** ([Report](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md)) |
| **Gemma 4 26B · `2× SM86 (EP=2, MTP=2)` & Accuracy** | **Silver**: **`845.8 B8` · `463.8K KV` · `KL 0.0364` · `29/29`** (`15.69 GiB`)<br/>**Gold**: **`832.3 B8` · `398.7K KV` · `KL 0.0326` · `29/29`** (`17.54 GiB`) | `818.1 B8` · `380.5K KV` · `28/29`<br/>W4A16 `KL 0.0828` / W4A4 `0.1473` | OOM (`48.1 > 40 GB`) | **Both Gold and fixed-width Silver beat NVFP4 across throughput, KV (`+21.9%`), accuracy (`2.27×–4.52×` lower KL), and `29/29 PASS` (3-arch `111/111 PASS`)** |
| **Qwen3.5-4B · `1× SM120` & Exact Accuracy** *(Compact Dense)* | **Gold**: **`1,855 B8` · `18.6 ms TTFT` · `724K KV` · `KL 0.0166`** (`3.84 GiB`) | `1,717 B8` · `38.9 ms` · `639K`<br/>W4A4 `KL 0.1111` (`4.86 GiB`) | `915 B8` · `38.4 ms` · `501K` (`8.68 GiB`) | **Compact dense sweep over NVFP4: `+8.0%` B8, `2.09×` faster TTFT, `+13.4%` KV, `6.68×` lower KL, `-21.1%` smaller** |

---

## 3. Architecture: Decompress in Registers, Zero HBM Writeback

![BitLoom Architecture](docs/assets/arch-bitloom.jpg)

| BitLoom Tier / Component | Mechanism | Fidelity & Bitwidth | Engineering Guarantee |
| :--- | :--- | :---: | :--- |
| **BitLoom Diamond** *(Lossless / FP8 Ceiling)* | `bitmap_bf16` · `bitmap_fp8` · `qat_mxfp4` | `12.1` / `7.2` / `4.09 bpw` · **0-ULP / `31.8 dB`** | **Never double-quantizes ≤4-bit QAT**; protects sensitive layers (262K vocab, MTP/DFlash2 draft heads, critical MoE experts, native FP8 & Video DiT) |
| **BitLoom Gold** *(Default Flagship)* | `Selectable E4M3 LUT5` (fixed-stride tiles + `256 B` SMEM codebook) | **`5.09–5.14 bpw`** · **`27.0–27.5 dB`** | Zero variable-length escape stream, zero `K`-padding waste; **decompressed in registers directly into BF16 / FP8 Tensor Cores with zero HBM writeback** |
| **BitLoom Silver** *(MoE Compact Tier)* | `lut4_silver` (`64×8` E4M3 codebook, fixed-stride `N16×K64`) + Gold Dense/Shared MLP | **`4.34375 bpw` MoE** · **`KL 0.0364`** | Cuts Gemma 4 26B to `15.69 GiB` (`-1.85 GiB` vs Gold), zero `K=704` padding, **`+16.3%`–`+21.9%` KV headroom**; Dense & Shared MLP stay Gold |
| **Precompiled Multi-Arch Runtime** | 7 Extensions / 30 Ops · `<2 ms` Probe · `Auto-KV=fill` | Multi-SM Fatbin (`SM80–120`) | Zero-spill kernels (`105/105` Gold + `69/69` Silver), auto BF16 vs A-FP8 prefill probe, automatic KV sizing, RAM→Optane PLE/Engram offload |

---

## 4. Production Workloads & Technical Documentation

![BitLoom Production Workloads](docs/assets/scenarios-bitloom.jpg)

| Production Workload | BitLoom Highlight | Specifications & Benchmark Archive |
| :--- | :--- | :--- |
| **Dense, Looped & MoE Serving** | `Qwen4-35B-A3B` hits `228.4 B1` (`+36.4%` vs NVFP4) with `FULL` Graphs on `1× SM120` (`8/8 PASS`); `SenseNova-Loop-9B` sweeps NVFP4 (`643.3 B8` · `257.8 B1+DF2`); `Gemma 4 31B-it` (`20.55 GiB`) & `Gemma 4 26B` (`845.8 B8` / `463.8K KV`) verified on `2× SM86` | [Qwen4-35B FP8 PLE E2E](benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md) · [SenseNova-Loop-9B Acc](benchmarks/results/2026-12-16-sensenova-loop-9b-pack-accuracy.md) · [SenseNova-Loop-9B E2E](benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md) · [Gemma 4 31B](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md) · [Gold 3-Arch](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [MoE Silver E2E](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md) |
| **Format Math & Zero-Spill Kernels** | `lut5_sel` + `lut4_silver` + `bitmap_bf16` + `bitmap_fp8` + `qat_mxfp4` (`0 B` spill/stack across `SM80–SM120`, up to `89.1%` SM86 DRAM peak) | [Precision Matrix](docs/reference/quant-precision-matrix.md) · [Format Spec](docs/reference/format-spec.md) · [Math Audit](docs/reference/quant-math-audit-2026-12.md) · [Interactive Explainer](docs/explainers/quant-format.html) |
| **Diamond 0-ULP QAT4 & Video DiT** | `DeepSeek-V4.1-Flash-1214` `475.2 → 447.8 GiB` (100% 0-ULP); `MiniMax-H3` DiT `40.1 → 0.72 GB` (`44.0 TFLOPS`) | [DeepSeek-V4.1-1214 Inventory](benchmarks/results/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.md) · [QAT4 Benchmarks](benchmarks/results/2026-12-13-w080-qat-mxfp4-bench.md) · [DiT Extension](docs/reference/dit-extension.md) · [Speech Extension](docs/reference/speech-extension.md) · [Full Benchmark Index](benchmarks/README.md) |
| **Auto-KV, Tiered Offload & Docker** | Automatic `Auto-KV=fill`, RAM→Optane PLE offload, precompiled 7-extension / 30-op multi-SM runtime image (`ghcr.io/zji996/vllm-bitloom:v0.35.0`) | [Docker Guide](docker/README.md) · [Auto-KV Sizing](docs/reference/auto-kv-sizing.md) · [RAM→Optane Cache](docs/reference/engram-and-cache-architecture.md) · [Open-Core & Design](docs/DESIGN.md) |
