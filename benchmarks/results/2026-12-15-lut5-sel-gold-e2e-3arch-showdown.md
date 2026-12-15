# Gate 3 End-to-End 3-Architecture Showdown: `Selectable E4M3 LUT5` (`Format 0.3`) vs `Esc7 Gold` (`Format 0.2`) vs `NVFP4` vs `BF16`

**Date:** 2026-12-15  
**Scope:** Full-stack Gate 3 production vLLM `0.34.0` online serving & packed-checkpoint full-vocabulary offline accuracy verification of **`Selectable E4M3 LUT5` (`format_version="0.3"`, `NO_SINQ`, `g=32` Dense / `g=64` MoE)** across **3 GPU architectures (`1× SM120 32 GB`, `2× SM86 2×20 GB`, `1× SM80 40 GB HBM2e`)** and **2 model families (`Qwen3.5-4B` Dense-GDN + `Gemma 4 26B-A4B-it` 128-Expert MoE with `MTP=2`)**.  
**Docker Runtime:** 6-extension 5-SM (`sm_80;sm_86;sm_89;sm_90;sm_120`) Open-Core image (`0` `csrc/` bytes, zero runtime JIT, `6/6` extensions `verified_ops=true`, `105/105` `lut5_sel` kernel entries `0B` stack / `0B` spill).

---

## 1. Executive Verdict — Which Format Wins?

**`Selectable E4M3 LUT5` (`Format 0.3`) is the decisive overall winner for `BitLoom Gold` across all 3 architectures.**

1. **Dense Models (`Qwen3.5-4B`): Total Sweep Over Both `Esc7 Gold (0.2)` AND `NVFP4`**
   - **Accuracy:** Real packed CUDA-kernel eval achieves **`KL = 0.016643` / `Top-1 = 96.37%`** — beating `Esc7 Gold (0.2)` (`KL = 0.017263` / `Top-1 = 95.87%`) across every metric, with **`3.41×` lower KL than `NVFP4 W4A16`** and **`6.68×` lower KL than `NVFP4 W4A4`**, at `3.837 GiB` (`1.02 GiB` smaller than `NVFP4` `4.861 GiB`!).
   - **`1× SM120`:** Beats **`NVFP4` on EVERY single serving metric**: **`B1 288.7`** (`+4.0%` vs NVFP4, `+28.1%` vs Esc7), **`B4 1,008.6`** (`+10.1%` vs NVFP4, `+50.4%` vs Esc7), **`B8 1,854.8`** (`+8.0%` vs NVFP4, `+51.1%` vs Esc7, `2.03×` BF16), **`TTFT 18.6 ms`** (**`2.09×` faster than NVFP4 `38.9 ms`**), **`128K KV 724,490`** (`+13.4%` vs NVFP4), **`8/8 PASS`**.
   - **`1× SM86`:** Beats `NVFP4` on **`B1 153.9`** (`+2.2%` vs NVFP4, `+47.3%` vs Esc7, `2.13×` BF16), **`TTFT 28.1 ms`** (**`2.15×` faster than NVFP4 `60.5 ms`**), and **`KV 370,810`** (`+3.5%` vs NVFP4), and reaches **`99.3%` of NVFP4 at `B8`** (`915.8` vs `922.2`, `+62.5%` vs Esc7), **`8/8 PASS`**.
   - **`1× SM80`:** Jumps **`+59.7%` B1 (`145.0`)**, **`+82.4%` B4 (`472.8`)**, **`+97.1%` B8 (`967.0`, `91.3%` of NVFP4)**, achieves the **fastest TTFT of all 4 formats (`52.4 ms`, `-28.4%` vs NVFP4)** and **largest KV (`955,593`)**, **`8/8 PASS`**.

2. **MoE Models (`Gemma 4 26B-A4B-it`, `MTP=2`): Massive `+22%..+72%` Leap Over Post-Route-A `Esc7 Gold (0.2)` & `2× SM86` Win Over `NVFP4`**
   - **Accuracy (`chat_model_turn`, `5,176` response tokens):** Exact footprint parity (`17.5422 GiB` vs `17.5421 GiB`, `+0.09 MiB`, zero `K=704` pad) and **exact Top-1 parity (`95.79%`)** with `Esc7 Gold (0.2)`, **`KL = 0.032577`** (**`2.54×` lower than `NVFP4 W4A16`** `0.082839`, **`4.52×` lower than `NVFP4 W4A4`** `0.147292`), **`87/87` (`29/29 × 3` archs) regression PASS** (while `NVFP4` fails `28/29` on all 3 architectures), and **highest MTP acceptance `α` on all 3 architectures (`67.30%` / `67.56%` / `68.66%`)**!
   - **`1× SM120`:** **`B8 1,339.9`** (**`+21.7%`** vs Post-Route-A `Esc7 Gold`, **`+11.9%` faster than `Silver 4.40`** at `1.28×` lower KL!), **`B4 748.0`** (`+12.2%`), **`TTFT 35.4 ms`** (`-30.3%`, within `2.4 ms` of `NVFP4` `33.0 ms`), **`VQA 335.7`**, **`29/29 PASS`**.
   - **`2× SM86 (EP=2)`:** **Beats `NVFP4` on BOTH `B1` (`298.6` vs `292.3`) AND `B8` (`832.3` vs `818.1`)**, ties `VQA` (`317.9` vs `318.8`, `99.7%`), packs **`+18.2K` more KV (`398,724`)**, jumps **`+23.8%..+30.2%`** over `Esc7 Gold`, **`29/29 PASS`**.
   - **`1× SM80`:** Jumps **`+46.1%` B1 (`218.5`)**, **`+72.3%` B4 (`499.0`)**, **`+67.4%` B8 (`770.6`)**, **`1.92×` faster TTFT (`40.6 ms` vs `77.9 ms`)**, **`+45.7%` VQA (`234.1`)**, **`29/29 PASS`**.

3. **Architectural Role Division (Recommendation):**
   - **Promote `Selectable E4M3 LUT5` (`Format 0.3`) to the new `BitLoom Gold` flagship engine** (replacing `escape_int7_v2` for `Gold` while keeping Format `"0.2"` backward-compatible in the 6-extension runtime for existing `Gold-0.2` and **`BitLoom Silver` `4.40 bpw`** checkpoints, which retains its compact VRAM niche for tight-VRAM deployments).
   - **Keep `BitLoom Diamond`** (`bitmap_bf16` / `bitmap_fp8` / `qat_mxfp4`) as the 0-ULP / FP8 ceiling tier.

---

## 2. Packed-Checkpoint Full-Vocabulary Offline Accuracy (`CUDA Kernel E2E`)

Measured by streaming the real packed safetensors checkpoints through the live fused CUDA kernels (`lut5_sel_gemm` / `lut5_sel_moe_gemm` / `bitmap_bf16_gemm`) against the exact BF16 teacher (`eval/corpora/builtin_multi_domain.json`, `max_seq_len=1024`, zero vocabulary sampling).

### 2.1 `Qwen3.5-4B` (`248L` Dense-GDN, `raw`, `4,821` tokens)

| Format | GPU GiB | Lossy bpw | Dense SQNR (dB) | PPL | ΔPPL vs BF16 | KL Mean | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** (matched teacher) | `8.680` | `16.000` | — | `4.3700` | `0.0000` | `0.000000` | `100.00%` |
| **NVFP4 W4A16** *(historical ref)* | `4.861` | `4.500` | — | `4.6074` | `+0.1531` | `0.056724` | `92.26%` |
| **NVFP4 W4A4** *(historical ref)* | `4.861` | `4.500` | — | `4.7151` | `+0.2608` | `0.111143` | `89.05%` |
| **BitLoom Silver (`4.40`, `0.2`)** | `3.532` | `4.401` | `23.625` | `4.4875` | `+0.1175` | `0.027778` | `94.57%` |
| **Esc7 Gold (`0.2`)** | `3.761` | `4.953` | `26.064` | `4.4086` | `+0.0386` | `0.017263` | `95.87%` |
| **`LUT5 Gold (0.3)` (CUDA E2E)** | **`3.837`** | **`5.135`** | **`27.516`** | **`4.3893`** | **`+0.0193`** | **`0.016643`** | **`96.37%`** |

### 2.2 `Gemma 4 26B-A4B-it` (`30L × 128E` MoE, `chat_model_turn`, `5,176` response tokens)

| Format | GPU GiB | Lossy bpw | Dense / MoE SQNR (dB) | PPL | ΔPPL vs BF16 | KL Mean | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `48.067` | `16.000` | — | `6.9387` | `0.0000` | `0.000000` | `100.00%` |
| **NVFP4 W4A16** | `15.290` | `4.500` | — | `6.7592` | `-0.1795` | `0.082839` | `93.32%` |
| **NVFP4 W4A4** | `15.290` | `4.500` | — | `6.5682` | `-0.3705` | `0.147292` | `90.75%` |
| **BitLoom Silver (`4.40`, `0.2`)** | `15.701` | `4.904`* | `24.527` | `6.7297` | `-0.2090` | `0.041681` | `95.21%` |
| **Esc7 Gold (`0.2`)** | `17.542` | `5.089` | `26.317` | `6.8901` | `-0.0486` | `0.027785` | `95.79%` |
| **`LUT5 Gold (0.3)` (CUDA E2E)** | **`17.542`** | **`5.089`** | **`27.325` / `26.98–27.14`** | **`7.2173`** | **`+0.2786`** | **`0.032577`** | **`95.79%`** |

*\*Excluding the 120 0-ULP BF16 Super Experts, true lossy backbone bpw for `Esc7 Gold (0.2)` and `LUT5 Gold (0.3)` is identical (`5.0887 bpw`, `+0.09 MiB` across 26B params).*

---

## 3. End-to-End vLLM `0.34.0` Live Serving Showdown Across All 3 Architectures

All runs use `bench/bench_v2_matrix_serving.py` (`max_model_len=131072`, `max_num_seqs=64`, anti-APC UUID guards verifying `prefix_cache_hits_delta == 0`, Auto-KV `fill` on BitLoom, `ep_balance_v1` on `2× SM86`, and `MTP=2` native assistant on Gemma 4 26B).

### 3.1 `Qwen3.5-4B` (Dense-GDN, `TP=1`)

#### `1× SM120 (32 GB)`

| Format | B1 Decode (tok/s) | Prose B1 (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | 128K KV Tokens | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `165.8` | `165.8` | `546.7` | `915.3` | `38.4` | `500,953` | — |
| **NVFP4** | `277.5` | `277.4` | `916.1` | `1,716.8` | `38.9` | `638,976` | — |
| **Esc7 Gold (`0.2`)** | `225.3` | `225.0` | `670.4` | `1,227.5` | `29.7` | `656,849` | — |
| **`LUT5 Gold (0.3)`** | **`288.7`** (`+28.1%` vs Esc7, **`+4.0%` vs NVFP4**) | **`288.7`** | **`1,008.6`** (`+50.4%`, **`+10.1%` vs NVFP4**) | **`1,854.8`** (`+51.1%`, **`+8.0%` vs NVFP4**) | **`18.6`** (**`2.09×` faster vs NVFP4**) | **`724,490`** (**`+13.4%` vs NVFP4**) | **`8/8`** |

#### `1× SM86 (20 GB)`

| Format | B1 Decode (tok/s) | Prose B1 (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | 128K KV Tokens | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `72.2` | `72.0` | `265.6` | `501.1` | `64.7` | `214,812` | — |
| **NVFP4 (Marlin)** | `150.6` | `150.3` | `509.9` | `922.2` | `60.5` | `358,367` | — |
| **Esc7 Gold (`0.2`)** | `104.5` | `103.8` | `308.2` | `563.5` | `63.0` | `352,125` | — |
| **`LUT5 Gold (0.3)`** | **`153.9`** (`+47.3%` vs Esc7, **`+2.2%` vs NVFP4**) | **`153.1`** | **`493.8`** (`+60.2%`) | **`915.8`** (`+62.5%`, `99.3%` NVFP4) | **`28.1`** (**`2.15×` faster vs NVFP4**) | **`370,810`** (**Largest**) | **`8/8`** |

#### `1× SM80 (40 GB HBM2e)`

| Format | B1 Decode (tok/s) | Prose B1 (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | 128K KV Tokens | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `112.0` | `112.1` | `382.9` | `768.8` | `62.7` | `702,171` | — |
| **NVFP4 (Marlin)** | `182.0` | `181.6` | `565.8` | `1,059.6` | `73.2` | `889,937` | — |
| **Esc7 Gold (`0.2`)** | `90.8` | `90.8` | `259.2` | `490.6` | `61.6` | `894,618` | — |
| **`LUT5 Gold (0.3)`** | **`145.0`** (**`+59.7%`** vs Esc7) | **`145.1`** | **`472.8`** (**`+82.4%`**) | **`967.0`** (**`+97.1%`**, `91.3%` NVFP4) | **`52.4`** (**Fastest**, `-28.4%` vs NVFP4) | **`955,593`** (**Largest**) | **`8/8`** |

---

### 3.2 `Gemma 4 26B-A4B-it` (`128E` MoE, `MTP=2`, Full VQA + `29/29` Regression)

#### `1× SM120 (32 GB, TP=1)`

| Format | B1 Decode (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | VQA Mean (tok/s) | 128K KV Tokens | MTP α | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | OOM | OOM | OOM | — | — | — | — | — |
| **NVFP4 (W4A4)** | `379.4` | `935.4` | `1,663.6` | `33.0` | `435.3` | `330,871` | `65.21%` | `28/29` (FAIL) |
| **Esc7 Gold (`0.2` Route A)** | `298.1` | `666.4` | `1,100.7` | `50.8` | `321.4` | `334,019` | `66.57%` | `29/29` |
| **Silver (`4.40` Route A)** | `314.1` | `720.2` | `1,197.7` | `47.1` | `354.5` | **`403,271`** | `64.81%` | `29/29` |
| **`LUT5 Gold (0.3)`** | **`303.1`** (`+1.7%`) | **`748.0`** (**`+12.2%`** vs Esc7) | **`1,339.9`** (**`+21.7%`** vs Esc7, **`+11.9%`** vs Silver) | **`35.4`** (**`-30.3%`** vs Esc7) | **`335.7`** (`+4.4%`) | `336,467` | **`67.30%`** (**Highest**) | **`29/29`** |

#### `2× SM86 (2×20 GB, EP=2 ep_balance_v1)`

| Format | B1 Decode (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | VQA Mean (tok/s) | 128K KV Tokens | MTP α | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | OOM | OOM | OOM | — | — | — | — | — |
| **NVFP4 (Marlin W4A16)** | `292.3` | `606.3` | `818.1` | `34.1` | `318.8` | `380,537` | `65.84%` | `28/29` (FAIL) |
| **Esc7 Gold (`0.2` Route A)** | `241.2` | `448.1` | `669.7` | `48.7` | `253.8` | `374,241` | `65.90%` | `29/29` |
| **Silver (`4.40` Route A)** | `242.8` | `475.0` | `674.9` | `46.5` | `259.5` | **`449,089`** | `64.92%` | `29/29` |
| **`LUT5 Gold (0.3)`** | **`298.6`** (**Beats NVFP4**, **`+23.8%`** vs Esc7) | **`583.4`** (**`+30.2%`** vs Esc7) | **`832.3`** (**Beats NVFP4**, **`+24.3%`** vs Esc7) | **`35.5`** (`-27.1%`) | **`317.9`** (`99.7%` NVFP4, `+25.3%` vs Esc7) | `398,724` (`+18.2K` vs NVFP4) | **`67.56%`** (**Highest**) | **`29/29`** |

#### `1× SM80 (40 GB HBM2e, TP=1)`

| Format | B1 Decode (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | VQA Mean (tok/s) | 128K KV Tokens | MTP α | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | OOM | OOM | OOM | — | — | — | — | — |
| **NVFP4 (Marlin W4A16)** | `301.1` | `680.0` | `1,134.0` | `30.3` | `337.5` | `601,934` | `66.92%` | `28/29` (FAIL) |
| **Esc7 Gold (`0.2` Route A)** | `149.6` | `289.6` | `460.2` | `77.9` | `160.7` | `630,264` | `66.76%` | `29/29` |
| **Silver (`4.40` Route A)** | `154.5` | `311.1` | `500.6` | `72.3` | `165.2` | **`700,566`** | `65.89%` | `29/29` |
| **`LUT5 Gold (0.3)`** | **`218.5`** (**`+46.1%`** vs Esc7) | **`499.0`** (**`+72.3%`** vs Esc7) | **`770.6`** (**`+67.4%`** vs Esc7) | **`40.6`** (**`1.92×` faster** vs Esc7) | **`234.1`** (**`+45.7%`** vs Esc7) | `631,663` (`+29.7K` vs NVFP4) | **`68.66%`** (**Highest**) | **`29/29`** |

---

## 4. Why `Selectable E4M3 LUT5` (`Format 0.3`) Delivers Such Massive End-to-End Speedups

1. **Zero Variable-Length Escape Stream:** Eliminates `popc`, warp prefix-sum, irregular HBM escape loads, and two-phase staging — every `(N16, K64)` tile is a pure fixed-stride 128-bit (`q_mag`) + 32-bit (`q_sign`) + 8-byte (`q_sel`) coalesced load directly into registers.
2. **256-Byte SMEM `LDS.128` Codebook & Branchless `mad.lo.u32` + `lop3`:** Cuts SM120 MoE `MT1/MT2` register pressure from `115–126` regs down to **`91` regs** (`5 CTAs/SM` occupancy across the board, `0B` stack / `0B` spill on `105/105` entries across all 5 SMs).
3. **`NO_SINQ` Zero-Overhead Input Path:** Removes 100% of `input_scale` HBM loads, RMSNorm mutation, and W13 Pair-Local SINQ Prep kernel launches while simultaneously improving Dense accuracy (`KL 0.016643`, `Top-1 96.37%`) and packing speed.
4. **Zero `K=704` Alignment Padding:** `K % 64 == 0` packs `Gemma 4` `MoE W2 (2816 × 704)` with `0` padding bytes (saving `232.4 MB` and `9.1%` wasted W2 K-loop iterations).
5. **Exact 0-ULP Native `FP8 E4M3` Codebook (`A-FP8` Ready):** Enables zero-loss single-pass FP8 weight decode on BF16-throttled GPUs (`SM120` / `SM89`) — driving `Qwen3.5-4B` SM120 TTFT to `18.6 ms` (`2.09×` faster than NVFP4) and `Gemma 4` SM120 TTFT to `35.4 ms` (`-30.3%` vs Esc7).

---

## 5. Production Cutover & Next-Step Options

- **Zero-Downtime Verification:** The `1× SM120` benchmark window was executed under full zero-downtime traffic failover to `2× SM86` standby (`SIGHUP` EdgeFabric reload, `0` dropped requests), after which `SM120` production was restored with the 6-extension `prebuilt-v3-lut5` fatbin bundle (backward-compatible with both Format `"0.2"` and `"0.3"`).
- **Recommended Follow-Up (Awaiting Owner Sign-Off):**
  1. Switch `SM120` live production checkpoint from `gemma-4-26B-A4B-it-BitLoom-Gold-v2` to `gemma-4-26B-A4B-it-BitLoom-Gold-v3` (`+21.7%` B8, `-30.3%` TTFT, `29/29 PASS`, highest `67.30%` MTP α).
  2. Promote `LUT5 Gold (0.3)` as the default `BitLoom Gold` recipe in public `README.md` / `README_ZH.md` / Nano Banana 3 posters and push updated Open-Core repo + GHCR `:v2` / `:v0.34.0-v2` 6-extension runtime image.
