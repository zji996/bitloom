# Qwen4-35B-A3B BitLoom Gold — Diamond FP8 Host PLE + Native `FULL` CUDA Graph Showdown (`1× SM120 32 GB`)

**Date:** 2026-12-17  
**Scope:** End-to-end live `vllm 0.35.0` online serving evaluation of upgraded **`Qwen4-35B-A3B-BitLoom-Gold` (`Diamond FP8` Host PLE + `FULL` CUDA Graphs)** (`25.19 GiB` GPU + `19.07 GiB` FP8 Host PLE = **`44.27 GiB / 47.53 GB`** total) vs historical **`BitLoom Gold` (`0-ULP bitmap_bf16` RAM PLE + `PIECEWISE`)** and **`RadixArk/Qwen4-35B-A3B-NVFP4`** on **`1× SM120 (32 GB VRAM, 62 GiB Host RAM)`**.  
**Runtime Image:** `bitloom/vllm-bitloom:v0.35.0` (zero code mounts, zero manual `qwen4_moe` symlinks, `VLLM_BITLOOM_AUTO_KV=fill`, `vllm 0.35.0`, `transformers 5.25.1`).  
**Anti-APC Discipline:** Unique UUID prefix per throughput request + Prometheus `/metrics` delta asserting **`apc_prefix_cache_hits_delta == 0`**.  
**Raw Data Archive:** [`benchmarks/data/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e.json`](../data/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e.json) (baseline reference: [`benchmarks/data/2026-12-16-qwen4-35b-a3b-e2e.json`](../data/2026-12-16-qwen4-35b-a3b-e2e.json))

---

## 1. Executive Verdict — `10.23×` B1 Speedup & `+36.4%` Ahead of NVFP4

1. **Diamond FP8 Host PLE Halves PLE Footprint (`38.15 → 19.07 GiB`, `-20.48 GB`) with `31.57 dB` SQNR:**
   - All 128 Host PLE N-gram shards (`[1250028, 128]`) are quantized in two streaming passes to `F8_E4M3` (`float8_e4m3fn`) with a single global `F32 [1]` `weight_scale = 0.005126953125` (`max_abs = 2.296875 / 448.0`), achieving **`31.5674 dB`** weighted SQNR (`min shard = 31.5650 dB`, `max shard = 31.5693 dB`, `max_abs_err = 0.078125`).
   - All 6 GPU-resident shards (`25.19 GiB` `lut5_sel` + `0-ULP bitmap_bf16` throat + 160 BF16 Super Experts) are **reused byte-for-byte (100% identical SHA-256)**; total checkpoint disk footprint drops from `63.34 GiB` (`68.0 GB`) to **`44.27 GiB` (`47.53 GB`)** across 11 shards (all `<= 4.7 GiB`).
2. **Zero-Hack Native `Qwen4ExpPLEFp8EmbeddingMethod` + `FULL` CUDA Graphs (`11/11`, `0.13 GiB`):**
   - Setting `text_config["ple_embedding_dtype"] = "float8_e4m3fn"` activates vLLM `0.35.0`'s native `Qwen4ExpPLEFp8EmbeddingMethod` (`weight_device=cpu, pinned=True`) with **zero overlay patches**, **zero `VLLM_BITLOOM_ENGRAM_TIER` overrides**, **zero `PIECEWISE` restriction**, and **zero manual `qwen4_moe` config symlinks** (resolved natively by `v0.35.0` alias registration).
   - Weight load time drops **`15.0×`** from `598.75 s` to **`39.82 s`** (`23.77 GiB` GPU resident, `29,767 MiB` total VRAM, `181,935` KV tokens / `1.39× @ 128K`, `37 GiB` Host RAM used / `24 GiB` available).
3. **`B1` Jumps `10.23×` to `228.44 tok/s` (`+36.4%` Faster Than RadixArk NVFP4), `B8` Jumps `4.11×` to `657.67 tok/s`, `8/8 PASS`:**
   - Cold-prefix anti-APC (`apc_prefix_cache_hits_delta == 0`) **`B1 Code`** reaches **`228.44 tok/s`** (`10.23×` vs legacy `22.32 tok/s` PIECEWISE; **`+36.4%` faster** than `RadixArk NVFP4`'s `167.43 tok/s`) and **`B1 Prose`** reaches **`227.20 tok/s`** (**`+35.7%`** vs NVFP4 `167.39 tok/s`).
   - **`B4`** jumps **`4.43×`** (`79.20 → 350.56 tok/s`, `87.64 tok/s/stream`), **`B8`** jumps **`4.11×`** (`160.16 → 657.67 tok/s`, `82.21 tok/s/stream`, within `3.4%` of NVFP4's `680.59 tok/s`), and steady-state **`TTFT p50`** drops to **`79.1 ms`** (`77.9 ms` Prose).
   - Full **8/8 (`100%`) Business + Long-Context NIAH Regression PASS** (Code, Math, Strict JSON, Tool Call, ZH Tech, EN→ZH Translation, 4.2K NIAH, and 26.9K NIAH exact passkey recall).

---

## 2. Footprint, Load Time & Memory Ledger (`1× SM120 32 GB VRAM` + `62 GiB Host RAM`)

| Configuration | Disk Size (`GiB`) | Load Time (`s`) | GPU Weights (`GiB`) | Total VRAM (`MiB`) | Host RAM Used / Avail | GPU KV Cache (`GiB` / Tokens) | 128K Concurrency | PLE Mode & CUDA Graphs | APC Hits Δ | Regression |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **BF16 Master** *(reference)* | `102.07` | — | `63.92` (**OOM 32 GB**) | — | `38.15 GiB` PLE | — | — | Unquantized BF16 | — | — |
| **BitLoom Gold (Legacy `bitmap_bf16` PLE)** | `63.34` | `598.75` | `23.79` | `29,775` | `37 GiB` / `25 GiB` | `6.64` / `191,717` | `1.46×` | `0-ULP bitmap_bf16` RAM PLE (`~29 GiB`) + `PIECEWISE` | **`0`** | **`8/8 PASS`** |
| **BitLoom Gold (`Diamond FP8` PLE · New)** | **`44.27`** | **`39.82`** | `23.77` | `29,767` | `37 GiB` / `24 GiB` | `6.56` / `181,935` | `1.39×` | **Native `Qwen4ExpPLEFp8EmbeddingMethod` (`19.07 GiB` pinned) + `FULL` (`0.13 GiB`)** | **`0`** | **`8/8 PASS`** |
| **RadixArk NVFP4** *(baseline)* | `44.0` | `420.79` | `23.13` | `29,767` | `37 GiB` / `24 GiB` | `7.27` / `209,323` | `1.60×` | Native `FP8` pinned PLE (`~19 GiB`) + `FULL` (`0.11 GiB`) | **`0`** | **`8/8 PASS`** |

---

## 3. Cold-Prefix Anti-APC Throughput & TTFT (`1× SM120 32 GB`, `max_model_len=131072`)

| Configuration | B1 Code (`tok/s`) | B1 Prose (`tok/s`) | B1 Code TTFT `p50 / mean / p95` (`ms`) | B1 Prose TTFT `p50 / mean` (`ms`) | B4 Total (`tok/s`, per-stream) | B8 Total (`tok/s`, per-stream) | Regression |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BitLoom Gold (`bitmap_bf16` PLE + `PIECEWISE`)** | `22.32` | `22.37` | `110.2 / 119.4 / 140.5` | `124.9 / 184.1` | `79.20` (`19.80`) | `160.16` (`20.02`) | **`8/8 PASS`** |
| **BitLoom Gold (`Diamond FP8` PLE + `FULL` · New)** | **`228.44`** *(**`10.23×`** / **`+36.4%` vs NVFP4**)* | **`227.20`** *(**`10.16×`** / **`+35.7%` vs NVFP4**)* | `79.1 / 108.7 / 168.8`* | **`77.9 / 75.7`** | **`350.56`** (`87.64`, `4.43×`) | **`657.67`** (`82.21`, `4.11×`) | **`8/8 PASS`** |
| **RadixArk NVFP4 (`FP8` PLE + `FULL`)** | `167.43` | `167.39` | `67.9 / 76.4 / 95.1` | `68.7 / 75.8` | `382.46` (`95.62`) | `680.59` (`85.07`) | **`8/8 PASS`** |

*\*Trial 1 of `b1_code` included one-time cold Triton JIT warmup (`168.8 ms`), while steady-state trials 2–3 settled at `79.1 ms` / `78.1 ms` (and `b1_prose` at `70.8–78.3 ms`).*

---

## 4. Honest Boundaries & Reproducibility Notes

1. **Upstream `Qwen4Exp` `DFlash2` Speculative Decoding:** Remains gated by upstream vLLM `0.35.0` (`NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`). `Qwen4-35B-A3B-Dflash2-BitLoom-Diamond` (`0.62 GiB`, 0-ULP) is ready as soon as upstream wires the proposer.
2. **Exact Launch Command (Zero Manual Overrides):**
   ```bash
   docker run --rm -d --name qwen4-35b-gold --gpus all --ipc=host --shm-size=16g \
     -p 8000:8000 -e VLLM_BITLOOM_AUTO_KV=fill \
     ghcr.io/zji996/vllm-bitloom:v0.35.0 \
     serve kuohao/Qwen4-35B-A3B-BitLoom-Gold \
       --served-model-name qwen4-35b-gold \
       --quantization bitloom --trust-remote-code \
       --max-model-len 131072 --max-num-seqs 64 \
       --engram-config '{"cpu_offload": true}'
   ```
3. **VQA Scope:** Live 8-item VQA rendering was not run in this window (no `Pillow` in the benchmark client environment); all 8 text/code/JSON/tool/translation/4.2K+26.9K NIAH tasks passed `8/8 (100%)`.
