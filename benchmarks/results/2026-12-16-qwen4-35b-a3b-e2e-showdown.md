# Qwen4-35B-A3B (+ RAM PLE & DFlash2) End-to-End Online Serving Showdown (`1× SM120 32 GB`)

**Date:** 2026-12-16  
**Scope:** End-to-end live `vllm 0.35.0` online serving showdown of **`Qwen4-35B-A3B-BitLoom-Gold`** (`25.19 GiB` GPU + `38.15 GiB` Host PLE) vs **`RadixArk/Qwen4-35B-A3B-NVFP4`** (`44 GB` disk, FP8 Host PLE) and **`Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`** (`0.62 GiB` 0-ULP) on **`1× SM120 (32 GB VRAM, 62 GiB Host RAM)`**.  
**Runtime Image:** `bitloom/vllm-bitloom:v0.35.0` (zero code mounts, `VLLM_BITLOOM_AUTO_KV=fill`, `vllm 0.35.0`, `transformers 5.25.1`).  
**Anti-APC Discipline:** Unique UUID prefix per throughput request + Prometheus `/metrics` delta asserting **`apc_prefix_cache_hits_delta == 0`**.  
**Raw Data Archive:** [`benchmarks/data/2026-12-16-qwen4-35b-a3b-e2e.json`](../data/2026-12-16-qwen4-35b-a3b-e2e.json)

---

## 1. Executive Verdict & Honest Engineering Findings

1. **Both `BitLoom Gold` and `RadixArk NVFP4` Boot Full `128K` Context & Pass `8/8` (`100%`) Business + 16K NIAH Regression on `1× SM120 (32 GB)`:**
   - **`Qwen4-35B-A3B-BitLoom-Gold`** (`LUT5_sel g=32` Dense / `g=64` MoE + `0-ULP bitmap_bf16` throat + `0-ULP bitmap_bf16` RAM PLE) boots cleanly at `max_model_len=131072` with **`23.79 GiB`** GPU resident weights (`29,775 MiB` total VRAM used), **`6.64 GiB` (`191,717` tokens, `1.46×` @ 128K)** GPU KV cache, **`37 GiB`** Host RAM used, **`apc_prefix_cache_hits_delta == 0`**, and **`8/8 (100%)` PASS** across Code, Math, JSON, Tool Call, 2.5K NIAH, and 16K NIAH!
   - **`RadixArk/Qwen4-35B-A3B-NVFP4`** boots cleanly at `max_model_len=131072` with **`23.13 GiB`** GPU resident weights (`29,767 MiB` total VRAM used), **`7.27 GiB` (`209,323` tokens, `1.60×` @ 128K)** GPU KV cache, **`37 GiB`** Host RAM used, **`apc_prefix_cache_hits_delta == 0`**, and **`8/8 (100%)` PASS**.
2. **Honest Throughput Gap Root-Cause — `PIECEWISE` + CPU-Decoded `bitmap_bf16` PLE vs `FULL` CUDA Graphs + Pinned `FP8` PLE:**
   - On a **`62 GiB` RAM host**, unquantized `38.15 GiB` BF16 PLE failed `cuMemHostAlloc` (`CUDA_ERROR_OUT_OF_MEMORY`). Enabling `VLLM_BITLOOM_ENGRAM_TIER=ram` + `VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1` compressed the 0-ULP PLE table to `~29 GiB` RAM and booted cleanly, **but** required `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'` (disabling FULL CUDA graphs) and synchronous CPU `bitmap_bf16` row decoding per step — capping `BitLoom Gold` at **`22.32 tok/s` B1 / `160.16 tok/s` B8** (`110.2 ms` TTFT).
   - By contrast, `RadixArk/Qwen4-35B-A3B-NVFP4` stores PLE in **`FP8` (`Qwen4ExpPLEFp8EmbeddingMethod`, `~19 GiB` pinned RAM)**, allowing **native `FULL` CUDA graphs (`0.11 GiB`)** and direct GPU DMA prefetch — reaching **`167.43 tok/s` B1 / `680.59 tok/s` B8** (`67.9 ms` TTFT).
   - **Direct Actionable Engineering Takeaway:** Compressing `Qwen4-35B-A3B-BitLoom-Gold`'s Host PLE table to **`FP8` / `bitmap_fp8`** (`~19 GiB` pinned RAM) so it fits natively inside `cuMemHostAlloc` with **`FULL` CUDA graphs** is the single highest-ROI optimization to unlock `150+ tok/s` B1 / `650+ tok/s` B8 for `BitLoom Gold` on 64 GB hosts!
3. **Upstream vLLM `0.35.0` `Qwen4Exp` Speculative Decoding Boundary (`+ DFlash2`):**
   - Both **`BitLoom Gold + DFlash2 Diamond`** and **`RadixArk NVFP4 + DFlash2 Diamond`** exited immediately on startup with upstream vLLM `0.35.0`'s explicit guard:
     > `NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`
   - `Qwen4-35B-A3B-Dflash2-BitLoom-Diamond` (`0.62 GiB`, 47/47 linears verified 0-ULP `max_abs_err == 0.0`) already loads and executes cleanly via `bitloom_vllm`'s offline `bitmap_bf16` loader, awaiting upstream `Qwen4Exp` DFlash2 wiring.

---

## 2. Footprint, Memory & KV Cache Ledger (`1× SM120 32 GB VRAM` + `62 GiB Host RAM`)

| Configuration | Max Context | GPU Weights (`GiB`) | Total VRAM (`MiB`) | Host RAM Used / Avail | GPU KV Cache (`GiB` / Tokens) | 128K Concurrency | PLE Mode & CUDA Graphs | APC Hits Δ | Regression |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **BF16 Master** *(reference)* | — | `63.92` (**OOM 32 GB**) | — | `38.15 GiB` PLE | — | — | Unquantized BF16 | — | — |
| **BitLoom Gold** (bare) | **`131,072`** | `23.79` | `29,775` | `37 GiB` / `25 GiB` | `6.64` / `191,717` | `1.46×` | `0-ULP bitmap_bf16` RAM PLE (`~29 GiB`) + `PIECEWISE` | **`0`** | **`8/8 PASS`** |
| **BitLoom Gold + DFlash2 Diamond** | — | — | — | — | — | — | Blocked: vLLM `0.35.0` `Qwen4Exp` `NotImplementedError` | — | — |
| **RadixArk NVFP4** (bare) | **`131,072`** | **`23.13`** | `29,767` | `37 GiB` / `24 GiB` | **`7.27` / `209,323`** | **`1.60×`** | Native `FP8` pinned PLE (`~19 GiB`) + `FULL` (`0.11 GiB`) | **`0`** | **`8/8 PASS`** |
| **RadixArk NVFP4 + DFlash2 Diamond** | — | — | — | — | — | — | Blocked: vLLM `0.35.0` `Qwen4Exp` `NotImplementedError` | — | — |

---

## 3. Cold-Prefix Anti-APC Throughput & TTFT (`1× SM120 32 GB`, `max_model_len=131072`)

| Configuration | Endpoint | B1 Code (`tok/s`) | B1 Prose (`tok/s`) | B1 Code TTFT `p50 / mean / p95` (`ms`) | B4 Total (`tok/s`, per-stream) | B8 Total (`tok/s`, per-stream) | Regression |
|---|---|---:|---:|---:|---:|---:|---:|
| **BitLoom Gold** (`bitmap_bf16` PLE + `PIECEWISE`) | `/v1/chat/completions` | `22.32` | `22.37` | `110.2 / 111.7 / 114.9` | `79.20` (`19.80`) | `160.16` (`20.02`) | **`8/8 PASS`** |
| **RadixArk NVFP4** (`FP8` pinned PLE + `FULL`) | `/v1/completions`* | **`167.43`** | **`167.39`** | **`67.9 / 71.1 / 78.6`** | **`382.46`** (`95.62`) | **`680.59`** (`85.07`) | **`8/8 PASS`** |

*\*Both checkpoints were evaluated with identical ChatML framing (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`) and identical anti-APC UUID prompts. `RadixArk/Qwen4-35B-A3B-NVFP4`'s bundled `tokenization_qwen4.py` neither defines a default `chat_template` nor accepts `--chat-template` (raising `TypeError: unsupported apply_chat_template arguments: chat_template`), so it was evaluated via ChatML-framed `/v1/completions`.*

---

## 4. Honest Boundaries & Compatibility Notes

1. **`transformers 5.25.1` `model_type` Alias (`qwen4_moe` → `qwen4_exp`):**
   - Both `Qwen4-35B-A3B-BitLoom-Gold` and `RadixArk/Qwen4-35B-A3B-NVFP4` ship `config.json` with `"model_type": "qwen4_moe"`, whereas `transformers 5.25.1` registers `"qwen4_exp"` (`qwen4_exp_text`, `qwen4_exp_vision`). Both checkpoints were served identically using a zero-copy symlinked directory with `"qwen4_moe*"` aliased to `"qwen4_exp*"` (zero code mount, zero weight modification).
2. **`62 GiB` Host RAM & `cuMemHostAlloc` Pinned Limit:**
   - Unquantized `38.15 GiB` BF16 PLE exceeded `cuMemHostAlloc` on the `62 GiB` host (`CUDA_ERROR_OUT_OF_MEMORY`). `VLLM_BITLOOM_ENGRAM_TIER=ram` + `VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1` enabled 0-ULP boot in `~29 GiB` RAM, at the cost of `PIECEWISE` CUDA graphs and CPU row decoding.
3. **VQA & Offline Full-Vocab KL Scope:**
   - Live 8-item VQA rendering requires `Pillow` (`PIL`) in the client `.venv` (not installed in the lightweight benchmark `.venv`); text 8/8 regression (Code, Math, JSON, Tool Call, 2.5K NIAH, 16K NIAH) ran in full and passed `8/8` on both models.
   - Offline full-vocabulary BF16-teacher KL divergence for the `102 GiB` `Qwen4-35B-A3B` master was not re-run in this serving window (historical dense SQNR `26.42 dB` archived in [`benchmarks/results/2026-12-13-gold-v2-weights-inventory.md`](2026-12-13-gold-v2-weights-inventory.md)).
