---
license: other
license_name: gemma
license_link: https://ai.google.dev/gemma/terms
base_model:
  - google/gemma-4-26B-A4B-it
  - google/gemma-4-26B-A4B-it-assistant
pipeline_tag: image-text-to-text
library_name: vllm
tags:
  - bitloom
  - bitloom-gold
  - bitloom-v2
  - gemma4
  - moe
  - mtp
  - quantization
  - wxa16
  - vllm
  - multimodal
---

# Gemma 4 26B-A4B-it — BitLoom Gold v2 (`18.84 GB` / `17.54 GiB` · `5.60 bpw`, Near-Lossless)

**One single-pass Format v2 (`"0.2"`) quantized checkpoint (`18.84 GB` / `17.54 GiB`, down `2.86×` from `50.44 GB` BF16, Dense SQNR `26.32 dB`) paired with the 0-ULP `gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2` draft head (`0.64 GB` / `0.59 GiB`, `12.16 bpw`) — running across Ampere (`SM80`/`SM86`), Ada (`SM89`), Hopper (`SM90`), and Blackwell (`SM120`) with 100% 0-Byte Register Spill, near-lossless 262k-vocab accuracy, `29/29 (100% PASS)` functional & VQA parity, and `Auto-KV=fill` exact VRAM utilization.**

Built with **[BitLoom v2](https://github.com/bitloom/bitloom)** (`vllm-bitloom` on upstream `vLLM 0.34.0` V1 Engine) using three single-pass orthogonal primitives (zero double-quantization, zero calibration overfitting):

| Layer Group | BitLoom Gold v2 Primitive (`format_version="0.2"`) | Effective Width | Purpose |
| :--- | :--- | :---: | :--- |
| Backbone linear & 124 MoE routed experts | `escape_int7_v2` (4/5/6-bit dynamic + 64-block paged `u14+2b` + nonlinear RD `gamma=1.5` + SINQ) | `~4.95 bpw` | Single-point Pareto-optimal backbone with zero Hadamard rotation & `0B` spill |
| Per-layer `m ≤ 4` MoE Super Experts | Native BF16 (0-ULP, CUDA-Graph-safe predicate early-exit) | `16.0 bpw` | Eliminates MoE outlier collapse on coding & multilingual tasks |
| Tied `embed_tokens` / `lm_head` (262k vocab) | `bitmap_bf16` (0-ULP bit-exact lossless) | `12.16 bpw` | Preserves 100% logit distribution & avoids 262k vocab collapse |
| `Gemma4MTP` (`assistant-BitLoom-Gold-v2`, `MTP=2`) | `bitmap_bf16` (100% 0-ULP lossless companion checkpoint) | `12.16 bpw` (`0.64 GB`) | Zero draft quantization error → maximizes `MTP=2` acceptance |
| Vision Tower, Router & Norms (`<1%` control plane) | Native BF16 / FP32 | `16.0 bpw` | Zero multimodal encoder degradation |
| **BitLoom Gold v2 Checkpoint (Current)** | **Format v2 (`"0.2"`)** | **`5.60 bpw` (`18.84 GB` / `17.54 GiB`)** | **`2.86×` smaller than BF16 (`50.44 GB`), Dense SQNR `26.32 dB`** |
| *BitLoom Gold v1 Baseline (Archived Reference)* | *Format v1 (`"0.1"`)* | *`5.856 bpw` (`18.46 GB` weight payload)* | *Reference E2E baseline below (`21.2242` PPL, `+0.0044` ΔPPL, `29/29 PASS`)* |

---

## Benchmark Summary: BitLoom Gold vs RedHatAI NVFP4

All end-to-end serving numbers below were measured on fresh cold-prefix `vLLM 0.34.0` V1 servers (`FULL_AND_PIECEWISE` CUDA Graph, `--max-model-len 131072`, `MTP=2`, `VLLM_BITLOOM_AUTO_KV=fill`). Full structured logs live in the [Full Showdown Report](../benchmarks/results/2026-12-12-bitloom-gold-vs-nvfp4-full-showdown.md) and [Format v2 3D MoE E2E Report](../benchmarks/results/2026-12-13-w086-gold-v2-moe-e2e.md).

### 1. Accuracy & End-to-End Quality (262,144 Full-Vocab + 29-Task Regression)

| Metric | BF16 Teacher | **BitLoom Gold (`5.856 bpw` E2E · v2 `5.60 bpw` / `26.32 dB`)** | NVFP4 `W4A16` (SM86) | NVFP4 `W4A4` (SM120) |
| :--- | :---: | :---: | :---: | :---: |
| **5-Domain Full-Vocab PPL** (`5,166 tok`) | `21.2198` | **`21.2242`** | `25.0273` | `27.8663` |
| **ΔPPL vs BF16** | `0.0000` | **`+0.0044`** | `+3.8075` (`865×` worse) | `+6.6465` (**`1,511×` worse**) |
| **KL(BF16 ‖ Q) Mean / P95** | `0.0000 / 0.0000` | **`0.4537 / 2.4263`** | `0.7315 / 3.6749` | `0.9134 / 4.3397` (`2.01×`) |
| **Top-1 Token Match** | `100.00%` | **`82.56%`** | `78.03%` | `74.47%` |
| **Chinese Tech PPL** (`tech_zh`) | `458.04` | **`458.87`** (0 drift) | `1,154.76` (`2.52×` collapse) | `689.92` (`+50.6%`) |
| **29-Task E2E Suite** (`13` Thinking/Tools + `8` Code/16K-NIAH + `8` VQA) | — | **`29/29 (100% PASS)`** | `28/29` (`code_lru` `SyntaxError`) | `29/29` (offline ΔPPL `+6.65`) |
| **Multimodal VQA `MTP=2` Acceptance `α`** | — | **`97.96%`** | `94.25%` (`-3.71 pp`) | `86.19%` (**`-11.77 pp`**) |

### 2. Throughput & Physical KV Cache Capacity (`SM120` 32 GiB & Dual `SM86` 20 GiB)

| Workload (`128K + MTP=2`) | **BitLoom Gold · 1× `SM120` 32 GiB (`TP=1`)** | NVFP4 `W4A4` · 1× `SM120` | **BitLoom Gold · 2× `SM86` 20 GiB (`EP=2 / TP=2`)** | NVFP4 `W4A16` · 2× `SM86` |
| :--- | :---: | :---: | :---: | :---: |
| **`B=1` Code Decode** (`tok/s` / TPOT) | **`303.68`** (`3.29 ms`, `92.5%`) | `328.15` (`3.05 ms`) | **`225.95`** (`EP=2`, `4.43 ms`) / `220.79` (`TP=2`) | `292.24` (`3.42 ms`) |
| **`B=1` Prose Decode** (`tok/s` / TPOT) | **`270.60`** (`3.70 ms`, `96.9%`) | `279.40` (`3.58 ms`) | **`205.29`** (`TP=2`, `4.87 ms`, `79.5%`) | `258.29` (`3.87 ms`) |
| **`B=4` / `B=8` Batched** (`e2e tok/s`) | **`711.44 / 1,104.03`** | `833.47 / 1,510.09` | **`435.43 / 654.19`** (`TP=2`) | `606.05 / 863.95` |
| **`B=16` High Concurrency** (`e2e tok/s`) | **`1,659`** | — | **`935.7`** (`TP=2`) | — |
| **8-Task Multimodal VQA Mean** (`tok/s` / TTFT) | **`346.93`** (`171.8 ms`, **beats NVFP4**) | `341.59` (`213.2 ms`) | **`254.97`** (`TP=2`) / `245.39` (`EP=2`) | `322.25` |
| **`1024×1024` Sustained VQA** (`tok/s` / TTFT) | **`301.79`** (`48.4 ms`, **beats NVFP4**) | `299.98` (`51.0 ms`) | **`222.51`** (`TP=2`, `4.49 ms`) | `286.62` (`3.49 ms`) |
| **Committed KV Cache** (`@ 128K` multiplier) | **`315,482` tok (`2.41×`)** (`2.00×` vs `0.90`) | `~210k–240k` (native `0.90`) | **`439,296` tok (`3.35×`, `EP=2`, `+15%` vs NVFP4)** / `374,241` (`TP=2`) | `381,936` tok (`2.91×`, native `0.90`) |
| **Worst-Case Mixed Storm Stress** | **12-way storm + 107K NIAH: 0 OOM** (`550 MiB` margin) | — | **10-way storm + 58K NIAH: 0 OOM** (`516 MiB` margin) | — |

> **Adaptive Cross-Gen Dispatch & v2 0-Spill**: On `SM120`, BitLoom's `<2 ms` startup micro-probe (`0.738 ms`, `R = t_bf16 / t_fp8 = 3.058× ≥ 2.8`) automatically engages `A-FP8` fused Prefill for `M ≥ 48` (up to `6.39×` faster dense projections) while keeping `M < 48` Decode strictly lossless `WxA16`. All 25 `torch.ops.bitloom.*` operators — including all 56 `escape_int7_v2_moe_gemm` kernel entries — compile with **100% `0B/0B` register spill** across `sm_86`, `sm_89`, and `sm_120`.

---

## One-Command Docker Launch (`bitloom/vllm-bitloom:v2`)

No local `nvcc` compilation needed: `bitloom/vllm-bitloom:v2` (and pinned tag `:v0.34.0-v2`; legacy Format v1 tag `bitloom/vllm-bitloom:v0.34.0` remains compatible) ships precompiled 5-SM fatbins (`sm_80;sm_86;sm_89;sm_90;sm_120`, zero `csrc/`, `+140.9 MiB` delta, `140.6 ms` cold load) and the 14-file pure-Python `vllm-bitloom` surgical overlay on top of `vllm/vllm-openai:v0.34.0`.

### Single GPU (32 GiB+ `SM120` / `SM89` / `SM90` · `TP=1 + MTP=2 + 128K + Auto-KV=fill`)

```bash
docker run --rm -d --name gemma4-26b-gold-v2 \
  --gpus '"device=0"' --ipc=host --shm-size=16g -p 8000:8000 \
  -v /path/to/gemma-4-26B-A4B-it-BitLoom-Gold-v2:/models/active:ro \
  -v /path/to/gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2:/models/assistant:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  bitloom/vllm-bitloom:v2 \
  serve /models/active \
    --served-model-name gemma-4-26b-a4b-bitloom-gold-v2 \
    --quantization bitloom --tensor-parallel-size 1 \
    --max-model-len 131072 --max-num-seqs 16 \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --enable-prefix-caching \
    --speculative-config '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}'
```

### Dual GPU (2× 20 GiB `SM86` / 2× 24 GiB · `EP=2 + MTP=2 + 128K + Auto-KV=fill`)

```bash
docker run --rm -d --name gemma4-26b-gold-v2-ep2 \
  --gpus '"device=0,1"' --ipc=host --shm-size=16g -p 8000:8000 \
  -v /path/to/gemma-4-26B-A4B-it-BitLoom-Gold-v2:/models/active:ro \
  -v /path/to/gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2:/models/assistant:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  -e VLLM_BITLOOM_GEMMA4_OVERLAP=fused_ar \
  bitloom/vllm-bitloom:v2 \
  serve /models/active \
    --served-model-name gemma-4-26b-a4b-bitloom-gold-v2 \
    --quantization bitloom --tensor-parallel-size 2 --enable-expert-parallel \
    --max-model-len 131072 --max-num-seqs 16 \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --enable-prefix-caching \
    --speculative-config '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}'
```

Or launch directly with [`docker/compose.gemma4-gold.yml`](../docker/compose.gemma4-gold.yml):

```bash
MODEL_DIR=/path/to/gemma-4-26B-A4B-it-BitLoom-Gold-v2 \
  docker compose -f docker/compose.gemma4-gold.yml --profile single-gpu up -d
# Dual-GPU EP=2 profile:
MODEL_DIR=/path/to/gemma-4-26B-A4B-it-BitLoom-Gold-v2 \
  docker compose -f docker/compose.gemma4-gold.yml --profile dual-gpu-ep2 up -d
```

### Smoke Test (OpenAI-Compatible API)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-26b-a4b-bitloom-gold-v2",
    "messages": [{"role": "user", "content": "Implement an O(1) thread-safe LRU cache in Python."}],
    "temperature": 0.0,
    "max_tokens": 512
  }'
```

---

## Licensing & Attribution

- **Model Weights**: Derived from `google/gemma-4-26B-A4B-it` and `google/gemma-4-26B-A4B-it-assistant`; subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- **BitLoom Open-Core Runtime**: The BitLoom format specification (`bitloom-core`), calibration-free packer (`bitloom-packer`), vLLM plugin (`bitloom-vllm`), and benchmarks are released under **Apache-2.0**. Official precompiled multi-SM CUDA fatbin binaries inside `bitloom/vllm-bitloom` are free for community and personal use; commercial kernel integration or redistribution requires a BitLoom commercial license. See [`docs/reference/open-core-release.md`](../docs/reference/open-core-release.md).
