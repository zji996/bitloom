<p align="center">
  <img src="docs/assets/bitloom-logo.jpg" alt="BitLoom Logo" width="120" style="border-radius: 22px;" />
</p>

<h1 align="center">BitLoom</h1>

<p align="center">
  <strong>English</strong> | <a href="README_ZH.md">中文</a>
</p>

<p align="center">
  <strong>Run larger models on the GPU you already own.</strong><br/>
  Calibration-free weight compression and fused GPU inference engine for <strong>vLLM</strong> — no calibration dataset, no local CUDA compilation.<br/>
  Shrinks <strong>Gemma 4 26B</strong> from <strong>48.07 GiB</strong> to <strong>17.54 GiB (Gold)</strong> or <strong>15.69 GiB (MoE Silver)</strong>. On single-GPU SM120, dense <strong>Qwen3.5-4B Gold</strong> beats NVFP4 on every measured metric (<strong>1,855 tok/s B8</strong> · <strong>18.6 ms TTFT</strong> · <strong>6.68× lower KL</strong>). On <strong>2× SM86</strong>, both Gemma 4 26B <strong>Gold</strong> and fixed-width <strong>Silver</strong> beat NVFP4 across throughput, KV capacity, and accuracy (<strong>845.8 tok/s B8</strong> · <strong>463.8K KV</strong> · <strong>29/29 PASS</strong>).
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Open--Core)-blue.svg" alt="License"/></a>
  <a href="benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md"><img src="https://img.shields.io/badge/3--Arch%20E2E-111%2F111%20PASS-brightgreen.svg" alt="111/111 PASS"/></a>
  <a href="benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md"><img src="https://img.shields.io/badge/MoE%20Silver%202xSM86-845.8%20tok%2Fs%20%7C%2029%2F29-38BDF8.svg" alt="MoE Silver E2E"/></a>
  <a href="docker/README.md"><img src="https://img.shields.io/badge/vLLM%200.34.0-SM80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120-76B900.svg" alt="Multi-SM"/></a>
</p>

<p align="center">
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
| **16 GB** | **Qwen3.5-4B Gold** (`3.84 GiB` weights) | Start with `8K–32K` context | Capacity recommendation (no 16 GB online benchmark yet) |
| **20 GB · `SM86`** | **Qwen3.5-4B Gold** (`3.84 GiB` weights) | **Gemma 4 26B Silver** (`15.69 GiB`, short context) | `Qwen3.5-4B Gold` verified on `1× SM86` (`154 B1` / `916 B8` / `371K KV`) |
| **24 GB · `SM89`** | **Qwen3.5-4B Gold** (`3.84 GiB` weights) | **Gemma 4 26B Gold** (`17.54 GiB`) · **Hy-MT3-30B Gold** (`19.36 GiB`) | Compile audit & Roofline projection only (no live `SM89` card E2E yet) |
| **32 GB · `SM120`** | **Gemma 4 26B Gold** (`17.54 GiB`, `MTP=2`, `128K`) | **Qwen4-35B-A3B Gold** (`25.19 GiB` GPU + host RAM PLE) | `Qwen3.5-4B Gold` & `Gemma 4 26B Gold` verified on `1× SM120` |
| **2× 20 GB · `SM86`** | **Gemma 4 26B Silver** (`15.69 GiB`, `EP=2 + MTP=2`) | **Gemma 4 26B Gold** (`17.54 GiB`, `EP=2 + MTP=2`) | Both verified on `2× SM86` (Silver `845.8 B8` / `463.8K KV`; Gold `832.3 B8` / `398.7K KV`) |

> **Honest memory & runtime boundaries:**
> - **Weight size ≠ total runtime VRAM.** KV cache, CUDA Graphs, multimodal vision encoders, and MTP draft models all require additional VRAM.
> - **`VLLM_BITLOOM_AUTO_KV=fill`** automatically sizes KV cache to fill remaining VRAM; it is designed for dedicated GPUs (or the last service started on a shared GPU) and cannot guarantee zero-OOM under arbitrary concurrent workloads.
> - **`SM89`** passes full zero-spill compilation audits across all kernels, but end-to-end live serving numbers on `SM89` hardware are not yet measured.

---

## Quick Start (One Command, No Local Compilation)

Pull the precompiled multi-architecture runtime image (`ghcr.io/zji996/vllm-bitloom:v0.34.0`, zero `nvcc`, 7 precompiled extensions / 30 ops across `SM80–SM120`) and start **`Qwen3.5-4B Gold`** (`~4.12 GB` initial download; subsequent boots start immediately from the cache volume):

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e HF_HOME=/cache/huggingface \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.34.0 \
  serve kuohao/Qwen3.5-4B-BitLoom-Gold \
  --served-model-name bitloom \
  --quantization bitloom \
  --max-model-len 8192 \
  --max-num-seqs 4
```

Verify in a second terminal:

```bash
curl -fsS http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitloom","messages":[{"role":"user","content":"Hello! Introduce yourself in two sentences."}],"max_tokens":128}'
```

- **Automatic Hub Selection**: `BITLOOM_HUB=auto` detects ModelScope reachability for fast mainland China downloads and falls back silently to Hugging Face otherwise. When you pass an existing local directory (e.g. `serve /models/active`), hub probing is skipped automatically.
- **More Deployment Recipes**: See [Docker Guide](docker/README.md) for Gemma 4 26B minimal vs `MTP=2` leaderboard recipes, dual-GPU `EP=2`/`TP=2`, offline air-gapped serving, and `docker compose` templates.

### Pack Your Own BF16 Weights (Calibration-Free CLI)

```bash
uv sync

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

| Status | ModelScope Repository | Tier | Size | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Ready** | [`kuohao/Qwen3.5-4B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen3.5-4B-BitLoom-Gold) | Gold | `3.84 GiB` | Recommended first run (Dense) |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Gold) | Gold | `17.54 GiB` | 128E Multimodal MoE |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond) | Diamond | `0.59 GiB` | 0-ULP `MTP=2` draft head for Gemma 4 26B |
| **Ready** | [`kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond) | Diamond | `0.62 GiB` | 0-ULP DFlash2 draft head for Qwen4-35B |
| **Ready** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Silver`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Silver) | Silver | `15.69 GiB` | Fixed-width MoE Silver (`lut4_silver`) |
| **Ready** | [`kuohao/Hy-MT3-30B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Hy-MT3-30B-A3B-BitLoom-Gold) | Gold | `19.36 GiB` | 30B Sparse MoE |
| **Ready** | [`kuohao/Qwen4-35B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-BitLoom-Gold) | Gold | `25.19 GiB` + PLE | 256E MoE + host RAM/Optane PLE |

---

## 1. Packed Weight Footprint: BitLoom vs BF16 & Native QAT4

![BitLoom Flagship Packed Weights](docs/assets/weights-bf16-vs-bitloom.jpg)

| Flagship Model | **BitLoom (Measured)** | **Native Baseline** | **Compression & Fidelity** |
| :--- | :---: | :---: | :--- |
| **Gemma 4 26B-A4B-it** *(128E Multimodal MoE)* | **Gold `17.54 GiB`** (`5.09 bpw` lossy)<br/>**Silver `15.69 GiB`** (`4.34 bpw` MoE / `4.42 bpw` lossy) | `48.07 GiB` BF16<br/>*(NVFP4: `15.29 GiB`)* | **`2.74×–3.06×` shrink** · Gold `KL 0.0326` (`4.52×` < W4A4); fixed-width Silver `KL 0.0364` (`2.27×` < W4A16) · **`29/29 PASS`** |
| **Qwen4-35B-A3B** *(256E MoE + Host PLE)* | **Gold `25.19 GiB` GPU** + `38.15 GiB` PLE | `63.92 GiB` GPU + `38.15 GiB` PLE | **`2.54×` GPU shrink** · `27.18 dB` MoE W2 / `26.69 dB` dense · fits a **single `32 GB` GPU** via RAM→Optane PLE |
| **Hy-MT3-30B-A3B** *(30B Sparse MoE)* | **Gold `19.36 GiB`** (`5.09 bpw` lossy) | `55.66 GiB` BF16 | **`2.89×` smaller** · `27.54 dB` dense / `27.21 dB` MoE W2 · fits a **single `24 GB` GPU** |
| **Qwen3.5-4B** *(Dense 248L Hybrid)* | **Gold `3.84 GiB`** (`5.14 bpw` dense) | `8.68 GiB` BF16<br/>*(NVFP4: `4.86 GiB`)* | **`-21.1%` smaller than NVFP4** · `27.52 dB` · `6.68×` lower KL vs W4A4 (`96.37%` Top-1) · *Dense uses Gold directly* |
| **DeepSeek-V4.1-Flash-1017** *(763B QAT4 · Capacity)* | **Diamond `447.76 GiB`** (`274.55` GPU + `173.22` Engram) | `475.24 GiB` Official MXFP4 QAT (`286.41` GPU + `188.83` Engram) | **`-27.48 GiB` (`-5.78%`) 100% 0-ULP lossless** (`0` lossy layers, `481/481` SHA-256 OK, [Benchmark Archive](benchmarks/README.md)) |
| **MTP / DFlash2 Speculative Drafts** | **Diamond `0.59 GiB`** / **`0.62 GiB`** | `0.78 GiB` / `0.81 GiB` BF16 | **`1.31×` smaller · 100% 0-ULP bit-exact** (`bitmap_bf16`, zero acceptance loss) |

---

## 2. Head-to-Head Benchmarks: BitLoom vs NVFP4 vs BF16

![BitLoom vs NVFP4 vs BF16 3-Architecture Showdown](docs/assets/bench-bf16-nvfp4-bitloom.jpg)

| Model · Benchmark Anchor | **BitLoom Gold & MoE Silver (Measured)** | **NVFP4 (`4-bit`)** | **BF16 Master** | **Measured Verdict ([Gold 3-Arch](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver E2E](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md))** |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen3.5-4B · Exact Full-Vocab Accuracy** | **Gold**: **`PPL 4.39` · `KL 0.0166` · `Top-1 96.37%`** (`3.84 GiB`) | W4A16 `0.0567 / 92.3%`<br/>W4A4 `0.1111 / 89.1%` *(`4.86 GiB`)* | `4.37 / 0.000 / 100%`<br/>*(`8.68 GiB`)* | **Gold cuts KL `6.68×` vs W4A4 (`3.41×` vs W4A16) while being `-21.1%` smaller than NVFP4** |
| **Qwen3.5-4B · `1× SM120 (32 GB)`** | **Gold**: **`289 B1` · `1,009 B4` · `1,855 B8` · `18.6 ms TTFT` · `724K KV` · `8/8`** | `278 B1` · `916 B4` · `1,717 B8` · `38.9 ms` · `639K KV` | `166 B1` · `547 B4` · `915 B8` · `38.4 ms` · `501K KV` | **Dense sweep over NVFP4: `+4.0%` B1, `+10.1%` B4, `+8.0%` B8, `2.09×` faster TTFT, `+13.4%` KV** |
| **Qwen3.5-4B · `1× SM86` & `1× SM80`** | **SM86 Gold**: **`154 B1` · `916 B8` · `28.1 ms TTFT` · `371K KV`**<br/>**SM80 Gold**: **`145 B1` · `967 B8` · `52.4 ms TTFT` · `956K KV`** | SM86 `151 B1` · `922 B8` · `60.5 ms` · `358K`<br/>SM80 `182 B1` · `1,060 B8` · `73.2 ms` · `890K` | SM86 `72 B1` · `501 B8` · `215K`<br/>SM80 `112 B1` · `769 B8` · `702K` | **Beats NVFP4 on SM86 B1/TTFT (`2.15×` faster)/KV; fastest TTFT & largest KV on SM80** |
| **Gemma 4 26B · Exact Model-Turn Accuracy** | **Gold**: **`KL 0.0326` · `Top-1 95.79%`** (`17.54 GiB`)<br/>**Silver**: **`KL 0.0364` · `Top-1 95.29%`** (`15.69 GiB`) | W4A16 `0.0828 / 93.3%`<br/>W4A4 `0.1473 / 90.8%` *(`15.29 GiB`)* | `0.0000 / 100%`<br/>*(`PPL 6.94`, `48.07 GiB`)* | **Gold cuts KL `4.52×` vs W4A4 (`2.54×` vs W4A16); fixed-width Silver cuts KL `2.27×` vs W4A16 (`4.04×` vs W4A4)** |
| **Gemma 4 26B · `2× SM86 (EP=2, MTP=2)`** | **Silver**: **`295 B1` · `605 B4` · `845.8 B8` · `319 VQA` · `463.8K KV` · `29/29`**<br/>**Gold**: **`299 B1` · `583 B4` · `832.3 B8` · `318 VQA` · `398.7K KV` · `29/29`** | `292 B1` · `606 B4` · `818.1 B8` · `319 VQA` · `380.5K KV` · `28/29` *(1 fail)* | OOM (`48.1 > 40 GB`) | **Both Gold and fixed-width Silver beat NVFP4 on throughput, KV capacity, and accuracy — Silver sets the `845.8 B8` & `463.8K KV` (`+21.9%` vs NVFP4) record** |
| **Gemma 4 26B · `1× SM120` & `1× SM80` (`MTP=2`)** | **SM120 Gold**: **`303 B1` · `748 B4` · `1,340 B8` · `35.4 ms` · `336K KV` · `29/29`**<br/>**SM80 Gold**: **`219 B1` · `499 B4` · `771 B8` · `40.6 ms` · `632K KV` · `29/29`** | SM120 `379 B1` · `1,664 B8` · `331K` · `28/29`<br/>SM80 `301 B1` · `1,134 B8` · `602K` · `28/29` | OOM (`48.1 > 32/40 GB`) | **Where NVFP4 wins throughput on SM120/SM80 MoE, BitLoom Gold wins accuracy (`2.54×–4.52×` lower KL), highest MTP α (`67.3%` / `68.7%`), larger KV, and `29/29 PASS` (NVFP4: 28/29, 1 fail)** |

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
| **Dense & Multimodal MoE Serving** | `Qwen3.5-4B` beats NVFP4 across every SM120 metric (`1,855 B8` · `18.6 ms TTFT`); `Gemma 4 26B` Gold & fixed-width Silver beat NVFP4 on `2× SM86` (`845.8 B8` / `463.8K KV` / `29/29 PASS`) | [3-Arch Gold Showdown](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [MoE Silver E2E Report](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md) · [Gold CUDA Microbench](benchmarks/results/2026-12-14-lut5-sel-gate2-cuda-bench.md) · [Silver CUDA Microbench](benchmarks/results/2026-12-15-lut4-silver-gate2-cuda-bench.md) |
| **Format Math & Zero-Spill Kernels** | `lut5_sel` + `lut4_silver` + `bitmap_bf16` + `bitmap_fp8` + `qat_mxfp4` (`0 B` spill/stack across `SM80–SM120`, up to `89.1%` SM86 DRAM peak) | [Precision Matrix](docs/reference/quant-precision-matrix.md) · [Format Spec](docs/reference/format-spec.md) · [Math Audit](docs/reference/quant-math-audit-2026-12.md) · [Interactive Explainer](docs/explainers/quant-format.html) |
| **Diamond 0-ULP QAT4 & Video DiT** | `DeepSeek-V4.1-Flash-1017` `475.2 → 447.8 GiB` (100% 0-ULP); `MiniMax-H3` DiT `40.1 → 0.72 GB` (`44.0 TFLOPS`) | [QAT4 Benchmarks](benchmarks/results/2026-12-13-w080-qat-mxfp4-bench.md) · [DiT Extension](docs/reference/dit-extension.md) · [Speech Extension](docs/reference/speech-extension.md) · [Full Benchmark Index](benchmarks/README.md) |
| **Auto-KV, Tiered Offload & Docker** | Automatic `Auto-KV=fill`, RAM→Optane PLE offload, precompiled 7-extension / 30-op multi-SM runtime image (`ghcr.io/zji996/vllm-bitloom:v0.34.0`) | [Docker Guide](docker/README.md) · [Auto-KV Sizing](docs/reference/auto-kv-sizing.md) · [RAM→Optane Cache](docs/reference/engram-and-cache-architecture.md) · [Open-Core & Design](docs/DESIGN.md) |
