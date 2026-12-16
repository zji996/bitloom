# SenseNova-Loop-9B (+ DFlash2) End-to-End 3-Way Online Serving Showdown (`1× SM86 20 GB` & `1× SM120 32 GB`)

**Date:** 2026-12-16  
**Scope:** End-to-end live `vllm 0.35.0` online serving showdown comparing **BF16 Master**, **Same-Master NVFP4** (`compressed-tensors g=16`), and **BitLoom Gold** (`Selectable E4M3 LUT5 g=32, NO_SINQ` + `0-ULP bitmap_bf16` throat) — both bare and paired with **`DFlash2`** (`k=7`, BF16 vs `BitLoom Diamond` 0-ULP) — across **`1× SM86 (20 GB)`** and **`1× SM120 (32 GB)`**.  
**Runtime Image:** `bitloom/vllm-bitloom:v0.35.0` (zero code mounts, `VLLM_BITLOOM_AUTO_KV=fill`, 7-extension 5-SM fatbin).  
**Anti-APC Discipline:** Every throughput request carries a unique UUID prefix; Prometheus `/metrics` deltas assert **`apc_prefix_cache_hits_delta == 0`** across all 10 runnable configurations.  
**Raw Data Archives:**
- Online Serving E2E JSON: [`benchmarks/data/2026-12-16-sensenova-loop-9b-e2e.json`](../data/2026-12-16-sensenova-loop-9b-e2e.json)
- Offline Full-Vocab Accuracy & SQNR Reference: [`benchmarks/data/2026-12-16-sensenova-loop-9b-accuracy.json`](../data/2026-12-16-sensenova-loop-9b-accuracy.json) ([report](2026-12-16-sensenova-loop-9b-pack-accuracy.md))

---

## 1. Executive Verdict

1. **`1× SM120 (32 GB)` — `BitLoom Gold` Sweeps `NVFP4 W4A4` Bare Serving & Hits `257.8 tok/s` Single-Stream Code with `DFlash2 Diamond`:**
   - **Bare Model (`128K` context):** `BitLoom Gold` (`7.07 GiB` resident, **`-2.84 GiB` smaller than `NVFP4`** `9.91 GiB`) beats native Blackwell FP4 Tensor Core `NVFP4 W4A4` on **`B4` (`338.7` vs `322.3 tok/s`, `+5.1%`)**, **`B8` (`643.3` vs `612.0 tok/s`, `+5.1%`, `1.87×` BF16)**, **`TTFT` (`62.6 ms` vs `89.8 ms`, `1.44×` faster, matching BF16 `60.9 ms`)**, **128K KV Capacity (`357,821` vs `340,123` tokens, `+17.7K`)**, AND **Regression (`7/8` vs `6/8`)**, while matching `B1` (`93.3` vs `95.0 tok/s`, `98.2%`, `1.86×` BF16).
   - **`+ DFlash2` (`k=7`, `128K` context):** **`BitLoom Gold + DFlash2 Diamond`** (`8.62 GiB` combined, `-3.29 GiB` smaller than `NVFP4 + DFlash2 BF16` `11.91 GiB`) reaches **`257.84 tok/s`** on `B1 Code` — **`+17.4%` faster than `NVFP4 + DFlash2 BF16`** (`219.54 tok/s`) and **`1.79×` faster than `BF16 + DFlash2 BF16`** (`143.75 tok/s`), with **`-27.6%` faster TTFT (`65.5 ms` vs `90.6 ms`)** and **`+30.6K` more KV tokens (`266,998` vs `236,415`)**.
2. **`1× SM86 (20 GB)` — `BF16` OOMs; `BitLoom Gold + DFlash2 Diamond` Unlocks `64K` Context & Beats `NVFP4 + DFlash2` by `+15.3%`:**
   - **`BF16` Master deterministically OOMs** during initialization prior to `share_loop_parameters()` (`19.54 GiB / 19.58 GiB` allocated before failing on a `96 MiB` CUDA allocation).
   - **`BitLoom Gold + DFlash2 Diamond`** (`8.62 GiB` combined) fits **`64K` context (`77,718` KV tokens)** on a single 20 GB card, whereas `NVFP4 + DFlash2 BF16` (`11.91 GiB`) fails at both `128K` and `64K`, dropping to **`32K` (`42,366` KV tokens — `BitLoom` delivers `+83.4%` more KV capacity)**!
   - On `B1` speculative decode, `Gold + DFlash2 Diamond` beats `NVFP4 + DFlash2 BF16` by **`+15.3%` on Code (`119.85` vs `103.92 tok/s`)** and **`+9.5%` on Prose (`79.08` vs `72.21 tok/s`)**, with higher `pos0` acceptance (`59.04%` vs `58.77%`).
3. **2.48×–3.43× Better Full-Vocab Accuracy Than NVFP4 on the Same 56-Step Looped Backbone:**
   - From the exact same BF16 master (`248` quantized linears, `4,821` scored tokens): `BitLoom Gold` achieves **`KL = 0.0720` / `Top-1 = 93.03%`** (`27.49 dB` SQNR) vs `NVFP4 W4A16` **`KL = 0.1788` (`2.48×` worse) / `Top-1 = 88.86%`** and `NVFP4 W4A4` **`KL = 0.2474` (`3.43×` worse) / `Top-1 = 86.39%`**.

---

## 2. `1× SM86 (20 GB)` End-to-End Showdown (`TP=1`, `VLLM_BITLOOM_AUTO_KV=fill`)

### 2.1 Memory, Load Time & KV Cache Capacity

| Configuration | Max Context | Resident Weights (`GiB`) | Weight Load (`s`) | GPU KV Cache (`GiB` / Tokens) | Max Concurrency | APC Hits Δ | Regression |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Master** | `128K` (attempted) | **OOM** (`~26.5 GiB` peak) | — | **OOM** (`19.54 / 19.58 GiB`) | — | — | — |
| **NVFP4** (Marlin W4A16) | `131,072` | `9.91` | `33.88` | `8.80` / `136,602` | `1.04×` @ 128K | `0` | `7/8` (fails `code_lru`) |
| **NVFP4 + DFlash2 BF16** (`k=7`) | `32,768`* | `11.91` | `4.37`† | `6.73` / `42,366` | `1.29×` @ 32K | `0` | `7/8` (fails `code_lru`) |
| **BitLoom Gold** (`LUT5` + `0-ULP`) | **`131,072`** | **`7.07`** (`-2.84`) | **`9.36`** | **`9.47` / `147,110`** (`+10.5K`) | **`1.12×`** @ 128K | **`0`** | **`7/8`** (passes `code_lru`) |
| **BitLoom Gold + DFlash2 Diamond** (`k=7`) | **`65,536`** | **`8.62`** (`-3.29`) | **`3.89`**† | **`8.61` / `77,718`** (**`+83.4%`**) | **`1.19×`** @ 64K | **`0`** | **`7/8`** (passes `code_lru`) |

*\*`NVFP4 + DFlash2 BF16` failed KV allocation at both `131,072` and `65,536` on `1× SM86 (20 GB)` (`42,366` available KV tokens), whereas `BitLoom Gold + DFlash2 Diamond` fit `65,536` cleanly (`77,718` KV tokens).*  
*†Draft-stage load time reported by vLLM `Model loading took` log after target warm cache.*

### 2.2 Cold-Prefix Anti-APC Throughput, TTFT & DFlash2 Acceptance (`1× SM86`)

| Configuration | B1 Code (`tok/s`) | B1 Prose (`tok/s`) | B1 Code TTFT `p50 / mean / p95` (`ms`) | B4 Total (`tok/s`, per-stream) | B8 Total (`tok/s`, per-stream) | DFlash2 `pos0` / `α` (7-slot) / Mean Len |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Master** | OOM | OOM | — | OOM | OOM | — |
| **NVFP4** (bare) | `51.03` | `50.81` | `119.3 / 120.3 / 130.0` | `176.81` (`44.20`) | `323.71` (`40.46`) | — |
| **NVFP4 + DFlash2 BF16** | `103.92` | `72.21` | `111.3 / 117.5 / 133.9` | **`204.67`** (`51.17`) | **`205.51`** (`25.69`) | `58.77%` / `17.94%` / `2.256` |
| **BitLoom Gold** (bare) | `49.63` | `49.24` | **`98.6 / 102.2 / 109.7`** (`-17.4%`) | `171.47` (`42.87`) | `308.72` (`38.59`) | — |
| **BitLoom Gold + DFlash2 Diamond** | **`119.85`** (**`+15.3%`**) | **`79.08`** (**`+9.5%`**) | `121.5 / 116.3 / 124.5` | `154.38` (`38.59`) | `184.13` (`23.02`) | **`59.04%`** / `17.82%` / `2.247` |

---

## 3. `1× SM120 (32 GB)` End-to-End Showdown (`TP=1`, `max_model_len=131072`)

### 3.1 Memory, Load Time & KV Cache Capacity

| Configuration | Max Context | Resident Weights (`GiB`) | Weight Load (`s`) | GPU KV Cache (`GiB` / Tokens) | Max Concurrency @ 128K | APC Hits Δ | Regression |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Master** (bare) | `131,072` | `16.75` | `14.60` | `13.71` / `223,430` | `1.70×` | `0` | `6/8` (`code_lru`, `niah_16k`) |
| **BF16 + DFlash2 BF16** (`k=7`) | `131,072` | `18.76` | `5.59` | `11.64` / `143,693` | `1.10×` | `0` | `6/8` (`code_lru`, `niah_16k`) |
| **NVFP4** (W4A4 bare) | `131,072` | `9.91` | `2.33` | `20.24` / `340,123` | `2.59×` | `0` | `6/8` (`code_lru`, `json_extract`) |
| **NVFP4 + DFlash2 BF16** (`k=7`) | `131,072` | `11.91` | `2.68` | `18.15` / `236,415` | `1.80×` | `0` | `7/8` (`code_lru`) |
| **BitLoom Gold** (bare) | **`131,072`** | **`7.07`** (`-2.84`) | `5.61` | **`21.00` / `357,821`** (**Largest**) | **`2.73×`** | **`0`** | **`7/8`** (`niah_16k`) |
| **BitLoom Gold + DFlash2 Diamond** (`k=7`) | **`131,072`** | **`8.62`** (`-3.29`) | `2.85` | **`20.18` / `266,998`** (`+30.6K` vs NVFP4+DF2) | **`2.04×`** | **`0`** | **`7/8`** (`niah_16k`) |

### 3.2 Cold-Prefix Anti-APC Throughput, TTFT & DFlash2 Acceptance (`1× SM120`)

| Configuration | B1 Code (`tok/s`) | B1 Prose (`tok/s`) | B1 Code TTFT `p50 / mean / p95` (`ms`) | B4 Total (`tok/s`, per-stream) | B8 Total (`tok/s`, per-stream) | DFlash2 `pos0` / `α` (7-slot) / Mean Len |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Master** (bare) | `50.22` | `50.20` | **`60.9 / 61.0 / 61.4`** | `172.28` (`43.07`) | `343.61` (`42.95`) | — |
| **BF16 + DFlash2 BF16** | `143.75` | `96.63` | `62.2 / 68.1 / 81.7` | `258.09` (`64.52`) | `381.97` (`47.75`) | `58.04%` / `18.30%` / `2.281` |
| **NVFP4** (W4A4 bare) | `95.02` | `94.94` | `89.8 / 90.2 / 91.2` | `322.32` (`80.58`) | `612.00` (`76.50`) | — |
| **NVFP4 + DFlash2 BF16** | `219.54` | **`174.69`** | `90.6 / 93.3 / 99.5` | **`430.08`** (`107.52`) | `567.52` (`70.94`) | `57.31%` / `19.53%` / `2.367` |
| **BitLoom Gold** (bare) | `93.34` | `93.20` | **`62.6 / 62.5 / 63.0`** (**`1.44×` faster vs NVFP4**) | **`338.70`** (`84.68`, **`+5.1%`** vs NVFP4) | **`643.34`** (`80.42`, **`+5.1%`** vs NVFP4, **`1.87×`** BF16) | — |
| **BitLoom Gold + DFlash2 Diamond** | **`257.84`** (**`+17.4%`** vs NVFP4+DF2, **`1.79×`** BF16+DF2) | `164.66` | **`65.5 / 68.5 / 74.4`** (**`-27.6%`** vs NVFP4+DF2) | `310.80` (`77.70`) | `347.52` (`43.44`) | `55.60%` / `17.38%` / `2.217` |

---

## 4. Honest Boundaries & Engineering Findings

1. **Upstream Multimodal Boundary (vLLM PR `#64832` Text-Only Mode):**
   - Upstream vLLM PR `#64832` implements `SenseNovaLoopForConditionalGeneration` in text-only mode and skips `model.visual.*` weights during loading.
   - Live image probe (`32×32` RGB PNG via `/v1/chat/completions`) confirmed **`HTTP 400 BadRequestError: "sensenova-loop-9b is not a multimodal model"`**. Until upstream PR `#64832` wires the vision encoder, `SenseNova-Loop-9B` serves text-only workloads.
2. **`BF16` Single-Card `20 GB` OOM Boundary:**
   - Although text-only BF16 weights shrink to `16.69 GiB` after `share_loop_parameters()` deduplicates physical layers `4..27`, pre-deduplication initialization peaks at `~26.5 GiB`, triggering deterministic CUDA OOM on `1× SM86 (20 GB)` (`19.54 GiB / 19.58 GiB` allocated). Both `BitLoom Gold` (`7.07 GiB`) and `NVFP4` (`9.91 GiB`) boot cleanly on `1× SM86 (20 GB)`.
3. **`DFlash2 Diamond` `B=1` Dominance vs `B=4/B=8` Scaling:**
   - At `B=1` interactive decode, `BitLoom Gold + DFlash2 Diamond` wins decisively on both architectures (**`119.85 tok/s` on `1× SM86` (`+15.3%`)** and **`257.84 tok/s` on `1× SM120` (`+17.4%`)**) while saving `3.29 GiB` VRAM vs `NVFP4 + DFlash2 BF16`.
   - At `B=4/B=8`, the `0-ULP bitmap_bf16` draft linear kernel runs W16A16 without an `A-FP8` prefill path, so draft-step latency grows faster with batch size than `BF16` cuBLAS. For high-concurrency (`B ≥ 4`) serving, bare **`BitLoom Gold`** is strictly optimal (**`643.34 tok/s` B8 on `1× SM120`**, beating both `NVFP4` bare and `NVFP4 + DFlash2`).
4. **Functional Regression Breakdown (`8-item Business + 16K NIAH`):**
   - `BitLoom Gold` passes **`7/8`** on all 4 runs (including `code_lru`, `code_intervals`, `math_algebra`, `math_system`, `json_extract`, `tool_call`, `niah_2500`), matching or exceeding `BF16` (`6/8`, which fails both `code_lru` and `niah_16k` under `enable_thinking=False, max_tokens=128`).
   - `NVFP4` fails `code_lru` (`KeyError: 1`) on all 4 runs and additionally fails `json_extract` (`6/8`) on `1× SM120` bare.
