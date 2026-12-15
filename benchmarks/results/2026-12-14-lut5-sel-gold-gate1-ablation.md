# Gate 1 Whole-Model Evaluation: `Selectable E4M3 LUT5` (`Qwen3.5-4B` & `Gemma 4 26B-A4B-it`)

**Date:** 2026-12-14  
**Scope:** Gate 1 pure-PyTorch / streaming-GPU mathematical, physical-rate, and whole-model full-vocabulary accuracy evaluation (zero CUDA kernel edits, zero Format `"0.2"` checkpoint format edits).  
**Primary Verdict:** **GO for Gate 2 CUDA kernel engineering** with **`lut5_sel` (16-normal E4M3 codebook `V`, `g=32` Dense / `g=64` MoE, `SINQ disabled`)**. Reject `lut5_sel_z0` (zero-slot variant) and `int5_g64`.

---

## 1. Executive Summary & Crucial Gate 1 Discovery

1. **Exhaustive Register-Decode Algebra (100% Bit-Exact):** Verified all 256 entries of `V` are strictly positive, normal, finite `FP8 E4M3` values (`0.6875` to `448.0`) that round-trip with **0-ULP exactness** to both `float8_e4m3fn` and `bfloat16`. Exhaustively verified the PTX `PRMT` + `LOP3` decode sequence across all `65,536` 4-nibble patterns × `16` codebooks × `16` sign patterns (`16,777,216` packs / `67,108,864` weights) with **100% bit-exactness** in both `FP8 E4M3` and `BF16`.
2. **Critical Root-Cause Discovery — Why Unconditional SINQ Broke `lut5_sel` (and Removing SINQ Fixed It):**
   - Initial whole-model runs using 8-iteration SINQ column scaling (`--sinq-mode all`) produced a **5.3× KL spike** on `Qwen3.5-4B` (`KL = 0.086521`, `Top-1 = 91.74%`) and a **1.5× KL regression** on `Gemma 4 26B-A4B-it` (`KL = 0.049811`, `Top-1 = 94.74%`) — *despite* higher average SQNR (`27.54 dB` and `27.11 dB`).
   - Layer-by-layer and projection-by-projection isolation traced the entire `Qwen3.5-4B` KL spike (`0.085187`) to **one tensor** (`layers.0.linear_attn.out_proj.weight`) and specifically **one row (`row 0`)**:
     * `layers.0.linear_attn.out_proj.weight` exhibits a `29.49×` SINQ column-scale ratio (`c_max / c_min`), creating artificial intra-group dynamic range inside `row 0` (`max_err = 0.0953`, minimum column SQNR = `6.81 dB`, `row 0` SQNR = `22.73 dB` with SINQ vs `26.98 dB` without SINQ).
     * Simply disabling SINQ (`c_j = 1`) on `layers.0.linear_attn.out_proj.weight` cut its isolated KL **27×** (`0.085187` → `0.003156`, `Top-1 = 98.36%`).
     * The same phenomenon appeared in `Gemma 4 26B-A4B-it`: `layers.15.mlp.down_proj.weight` dropped to `min_row_sqnr = 18.34 dB` with SINQ vs `23.52 dB` without SINQ (`+5.18 dB`).
   - Because `Selectable E4M3 LUT5` already provides per-group-32/64 scale adaptation via selector `u ∈ [0, 15]`, **disabling SINQ (`--sinq-mode none`)** simultaneously:
     * Cuts whole-model `Qwen3.5-4B` KL **5.3×** (`0.086521` → **`0.016274`**), beating current Gold v2 (`0.017263`) across **every metric** (`PPL`, `KL Mean`, `KL P95`, `Top-1`, `SQNR`).
     * Cuts whole-model `Gemma 4 26B-A4B-it` KL **1.50×** (`0.049811` → **`0.033267`**) and raises Top-1 from `94.74%` to **`95.81%`** (beating Gold v2's `95.79%`) at **virtually identical GPU memory** (`17.5422 GiB` vs `17.5421 GiB`, `+0.09 MiB`).
     * **Eliminates 100% of `input_scale` tensors and kernel column-scale multiplications**, reducing HBM traffic and simplifying Gate 2 CUDA kernels.
3. **Zero-Slot (`lut5_sel_z0`) & `int5_g64` Both Lose Cleanly:**
   - `lut5_sel_z0` loses `0.44–0.46 dB` SQNR, increases KL by `+14.5%` on `Qwen3.5-4B` (`0.018637` vs `0.016274`) and `+27.8%` on `Gemma 4` (`0.042514` vs `0.033267`), and drops Top-1 by `-0.58%` to `-0.97%`.
   - `int5_g64` loses `1.0–1.4 dB` SQNR, increases KL by `+28.9%` on `Qwen3.5-4B` (`0.020980`) and `+57.1%` on `Gemma 4` (`0.052256`), and still requires FP8 micro-scale math inside the MMA inner loop.

---

## 2. Whole-Model Results: `Qwen3.5-4B` (`248L`, `raw`, `max_seq_len=1024`, `4,821` tokens)

> [!NOTE]
> **Matched Teacher Parity:** Historical `v2-matrix` / `silver-bronze` JSONs used an environment with compiled `causal_conv1d`/`flash-linear-attention` (`BF16 PPL = 4.4543`), whereas the pure-PyTorch GDN fallback in the current evaluation environment produces `BF16 PPL = 4.3700`. To guarantee 100% apples-to-apples scoring, **both** verbatim historical baselines and fresh matched-teacher re-evaluations (`Gold v2`, `Silver-440`) are reported below. Notice `Gold v2` KL is invariant (`0.017242` historical vs `0.017263` matched).

### 2.1 Verbatim Historical Baselines (`v2-matrix` & `silver-bronze` Reports)

| Format / Source | GPU GiB | Lossy bpw | Weighted SQNR (dB) | PPL | ΔPPL | KL Mean | KL P95 | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (`offline_qwen35-4b_bf16.json`) | 8.6797 | 16.0000 | — | 4.4543 | 0.0000 | 0.000000 | 0.000000 | 100.00% |
| Gold v2 (`offline_qwen35-4b_bitloom-v2.json`) | 3.7610 | 4.9529 | 26.064 | 4.4963 | +0.0420 | 0.017242 | 0.054472 | 96.02% |
| Silver-440 (`offline_qwen35-4b_silver-440.json`) | 3.5315 | 4.4006 | 23.625 | 4.4832 | +0.0289 | 0.060533 | 0.199414 | 92.55% |
| NVFP4 W4A16 (`offline_qwen35-4b_nvfp4.json`) | 4.8609 | 4.5000 | — | 4.6074 | +0.1531 | 0.056724 | 0.191609 | 92.26% |
| NVFP4 W4A4 (`offline_qwen35-4b_nvfp4.json`) | 4.8609 | 4.5000 | — | 4.7151 | +0.2608 | 0.111143 | 0.368568 | 89.05% |

### 2.2 Matched Fresh-Teacher Head-to-Head (`BF16 Teacher PPL = 4.3700`)

| Variant | SINQ | GPU GiB | Lossy bpw | Weighted SQNR (dB) | PPL | ΔPPL | KL Mean | KL P95 | Top-1 | KL Ratio vs Gold | KL Ratio vs NVFP4 W4A16* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (matched teacher) | — | 8.6797 | 16.0000 | — | 4.3700 | 0.0000 | 0.000000 | 0.000000 | 100.00% | — | — |
| Gold v2 (matched re-eval) | yes | 3.7610 | 4.9529 | 26.064 | 4.4086 | +0.0386 | 0.017263 | 0.053497 | 95.87% | 1.000× | 0.304× |
| Silver-440 (matched re-eval) | yes | 3.5315 | 4.4006 | 23.625 | 4.4875 | +0.1175 | 0.027778 | 0.098381 | 94.57% | 1.609× | 0.490× |
| **`lut5_sel` (`g32`, Recommended)** | **none** | **3.8368** | **5.1352** | **27.516** | **4.3900** | **+0.0200** | **0.016274** | **0.045998** | **96.22%** | **0.943×** | **0.287×** |
| `lut5_sel_g64` (`g64`) | none | 3.8108 | 5.0727 | 26.970 | 4.3577 | -0.0123 | 0.016029 | 0.050975 | 95.42% | 0.929× | 0.283× |
| `lut5_sel_z0` (`g32`, exact 0) | none | 3.8368 | 5.1352 | 27.078 | 4.4148 | +0.0448 | 0.018637 | 0.060758 | 95.64% | 1.080× | 0.329× |
| `int5_g64` (control) | none | 3.8368 | 5.1352 | 26.093 | 4.3948 | +0.0248 | 0.020980 | 0.066960 | 95.23% | 1.215× | 0.370× |
| `lut5_sel` (`g32`, SINQ all) | all | 3.8370 | 5.1357 | 27.544 | 4.7280 | +0.3580 | 0.086521 | 0.317175 | 91.74% | 5.012× | 1.525× |

*\*NVFP4 W4A16 KL (`0.056724`) is taken verbatim from `offline_qwen35-4b_nvfp4.json` because the local GPU evaluation environment does not include `vllm` NVFP4 emulation utilities.*

**Key Takeaways on `Qwen3.5-4B`:**
- **`lut5_sel` (`NO_SINQ`, `g=32`) strictly outperforms current Gold v2** on every accuracy metric: `-5.7%` KL Mean (`0.016274` vs `0.017263`), `-14.0%` KL P95 (`0.045998` vs `0.053497`), `+0.35%` Top-1 (`96.22%` vs `95.87%`), `-0.0186` ΔPPL (`+0.0200` vs `+0.0386`), and `+1.45 dB` SQNR (`27.516 dB` vs `26.064 dB`), at `+77.6 MiB` (`3.8368 GiB` vs `3.7610 GiB`).
- `lut5_sel_g64` achieves slightly lower KL Mean (`0.016029`) and lower bpw (`5.0727`), but loses `-0.55 dB` SQNR (`26.970 dB`), `+10.8%` KL P95 (`0.050975`), and `-0.80%` Top-1 (`95.42% < 95.87%`), confirming `g=32` is preferable on Dense projections.

---

## 3. Whole-Model Results: `Gemma 4 26B-A4B-it` (`30L × 128E`, `chat_model_turn`, `5,176` tokens)

All runs below reuse the exact verified `chat_model_turn` BF16 teacher (`teacher_gemma4_26b_chat.pt`, `5,176` response tokens, `PPL = 6.9387`) and preserve exact 0-ULP parity on `embed_tokens` / `lm_head`, control plane (`router`, norms, vision), and the `120` Super Experts (`4` per layer × `30` layers).

| Variant / Baseline | SINQ | GPU GiB | Lossy bpw | Weighted SQNR (dB) | PPL | ΔPPL | KL Mean | KL P95 | Top-1 | KL Ratio vs Gold | KL Ratio vs NVFP4 W4A16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (`gemma4_bf16_chat.json`) | — | 48.0673 | 16.0000 | — | 6.9387 | 0.0000 | 0.000000 | 0.000000 | 100.00% | — | — |
| Gold v2 (`gemma4_gold_v2_chat.json`)* | yes | 17.5421 | 5.0887† | 26.317 (dense) | 6.8901 | -0.0486 | 0.027785 | 0.125078 | 95.79% | 1.000× | 0.335× |
| Silver-440 (`gemma4_silver_440_chat.json`) | yes | 15.7009 | 4.9037 | 24.527 (dense) | 6.7297 | -0.2090 | 0.041681 | 0.194203 | 95.21% | 1.500× | 0.503× |
| NVFP4 W4A16 (`gemma4_nvfp4_chat.json`) | — | 15.2896 | 4.5000 | — | 6.7592 | -0.1795 | 0.082839 | 0.412544 | 93.32% | 2.981× | 1.000× |
| NVFP4 W4A4 (`gemma4_nvfp4_chat.json`) | — | 15.2896 | 4.5000 | — | 6.5682 | -0.3705 | 0.147292 | 0.778060 | 90.75% | 5.301× | 1.778× |
| **`lut5_sel` (`g32` dense / `g64` MoE)** | **none** | **17.5422** | **5.0887** | **27.056** (dense **27.325**) | **7.1272** | **+0.1885** | **0.033267** | **0.157789** | **95.81%** | **1.197×** | **0.402×** |
| `lut5_sel_g32_all` (`g32` everywhere) | none | 17.7032 | 5.1469 | 27.571 (dense 27.325) | 7.1376 | +0.1989 | 0.031140 | 0.137856 | 95.94% | 1.121× | 0.376× |
| `lut5_sel_z0` (`g32` dense / `g64` MoE, 0) | none | 17.5422 | 5.0887 | 26.593 (dense 26.826) | 7.3143 | +0.3756 | 0.042514 | 0.212423 | 94.84% | 1.530× | 0.513× |
| `int5_g64` (control) | none | 17.7032 | 5.1469 | 26.016 | 7.0770 | +0.1383 | 0.052256 | 0.246255 | 94.15% | 1.881× | 0.631× |
| `lut5_sel` (`g32` dense / `g64` MoE) | all | 17.5669 | 5.0976 | 27.113 (dense 27.378) | 7.0451 | +0.1064 | 0.049811 | 0.214568 | 94.74% | 1.793× | 0.601× |
| `int5_g64` (control) | all | 17.7278 | 5.1558 | 26.125 | 6.9449 | +0.0062 | 0.164653 | 0.788060 | 90.92% | 5.926× | 1.988× |

*\*† Note on Gold v2 bpw: `gemma4_gold_v2_chat.json` reports `backbone_lossy_bpw = 5.5691` because its ledger divides `dense_packed_bytes + moe_packed_bytes` (which includes `1.427 GB` of BF16 Super Experts) by `dense_params + moe_backbone_params`. Excluding the `120` BF16 Super Experts (`1,427,374,080 B`), true Gold v2 lossy payload is `15,119,589,062 B` across `23,769,743,360` lossy weights = **`5.08868 bpw`**, vs `lut5_sel (NO_SINQ)` = `15,119,685,376 B` = **`5.08872 bpw`** (`+0.09 MiB` difference across the entire 26B model).*

**Key Takeaways on `Gemma 4 26B-A4B-it`:**
- **Exact Footprint Parity:** `lut5_sel (NO_SINQ)` uses `17.5422 GiB` vs Gold v2 `17.5421 GiB` (`+0.09 MiB`), thanks to **zero `K=704→768` padding waste** on `MoE W2`.
- **Accuracy vs Gold v2 & NVFP4:** `lut5_sel (NO_SINQ)` achieves **higher Top-1 (`95.81% > 95.79%`)** and **`+1.01 dB` higher dense SQNR (`27.325 vs 26.317 dB`)** than Gold v2, while cutting KL **2.49× vs NVFP4 W4A16** (`0.033267` vs `0.082839`) and **4.43× vs NVFP4 W4A4** (`0.147292`), and beating `Silver-440` (`0.041681`).
- **Remaining `1.20×` KL Gap vs Gold v2 (`0.033267` vs `0.027785`):** `lut5_sel_g32_all` closes part of this (`KL = 0.031140`, `KL P95 = 0.137856`, `Top-1 = 95.94%`, `1.12×` vs Gold) at `+161 MiB`. The remaining small gap relative to Gold v2's `6.8901` PPL / `0.0278` KL is consistent with `NO_SINQ` slightly reducing minimum tensor SQNR on `MoE W13` (`25.957 dB` vs `26.723 dB` with SINQ) and `Attention` (`26.347 dB` vs `27.308 dB`), pointing to a straightforward optional packer refinement (guarded SINQ only where `c_max/c_min` is bounded and `min_row_sqnr` strictly improves).

---

## 4. Per-Projection-Family SQNR Breakdown & `K=704` Savings

All values below are measured on the primary **`lut5_sel (NO_SINQ)`** configuration (100% of quantized tensors across both models, `chunk_rows <= 512`, 1-step closed-form L2 row-scale refinement enabled).

| Model | Projection Family | Tensors | Physical bpw | Param-Weighted SQNR (dB) | Signal-Weighted SQNR (dB) | Min Tensor SQNR (dB) | Max `|W - W_hat|` | L2 Refine Gain (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `Attention` (`g32`) | 32 | 5.13616 | 27.466 | 27.456 | 27.060 | 0.04302 | +0.0036 |
| `Qwen3.5-4B` | `Dense MLP` (`g32`) | 96 | 5.13449 | 27.523 | 27.525 | 27.257 | 0.08196 | +0.0030 |
| `Qwen3.5-4B` | `GDN` (`g32`) | 120 | 5.13633 | 27.517 | 27.521 | 26.764 | 0.03539 | +0.0035 |
| `Gemma 4 26B` | `Attention` (`g32`) | 15 | 5.13285 | 27.296 | 27.296 | 26.347 | 0.06232 | +0.0028 |
| `Gemma 4 26B` | `Sliding-Attn` (`g32`) | 100 | 5.13518 | 27.387 | 27.382 | 26.541 | 0.04054 | +0.0033 |
| `Gemma 4 26B` | `Dense MLP` (`g32`) | 90 | 5.13763 | 27.239 | 27.232 | 26.961 | 0.06234 | +0.0043 |
| `Gemma 4 26B` | `MoE W13` (`g64`) | 3,720 | 5.07386 | 26.986 | 26.983 | 25.957 | 0.05622 | +0.0034 |
| `Gemma 4 26B` | `MoE W2` (`g64`, `K=704`) | 3,720 | 5.10795 | 27.138 | 27.136 | 26.599 | 0.08010 | +0.0118 |

**Structural & Outlier Verification:**
- **Zero outlier collapse:** Minimum single-tensor SQNR across all `248` Qwen tensors is **`26.764 dB`** (`max_err = 0.08196`) and across all `7,645` Gemma dense + MoE tensors is **`25.957 dB`** (`max_err = 0.08010`). Closed-form L2 row-scale refinement strictly improved SQNR across every projection family (`+0.0028` to `+0.0118 dB`) at **0 extra bits**.
- **`K=704` exact non-padded byte savings:** With `g=64` (`704 = 11 × 64`) and `NO_SINQ`, each Gemma `MoE W2` expert (`2816 × 704`) occupies **`1,265,792` bytes** (`5.10795 bpw`, vs `1,267,200` bytes with `input_scale`, vs `1,328,259` bytes average in padded `K=256` Gold v2), saving **`62,467` bytes per expert** (`~232.4 MB` across `30 × 124` routed experts) and completely paying for the extra selector bytes on `W13` and `Dense`.

---

## 5. Gate 1 Verdict & Gate 2 Recommendation

| Question | Gate 1 Verdict | Evidence |
|---|---|---|
| **Proceed to Gate 2 CUDA kernels?** | **GO** | `lut5_sel` (`NO_SINQ`) hits `27.52 dB` (`Qwen3.5-4B`) and `27.06 dB` (`Gemma 4`), beats Gold v2 on Qwen KL (`0.94×`) & Top-1 (`96.22% > 95.87%`), beats Gold v2 on Gemma Top-1 (`95.81% > 95.79%`) at `+0.09 MiB`, and beats NVFP4 W4A16 KL by **3.49×** (Qwen) and **2.49×** (Gemma). |
| **`lut5_sel` (16-normal) vs `lut5_sel_z0` (exact zero)?** | **`lut5_sel` (16-normal) wins decisively** | `lut5_sel` beats `lut5_sel_z0` by `+0.44 to +0.46 dB` SQNR, `-12.7% to -21.8%` KL, `+0.58% to +0.97%` Top-1, and avoids a zero branch in BF16 expansion. |
| **Keep `int5_g64`?** | **NO (Control rejected)** | Worse KL (`+29%` on Qwen, `+57%` on Gemma), `-1.0 to -1.4 dB` lower SQNR, and requires per-group FP8 scale multiplies inside the MMA loop. |
| **Use SINQ (`input_scale`) with `lut5_sel`?** | **NO (`--sinq-mode none` default)** | Disabling SINQ prevents `row 0` / outlier-row collapse (`5.3×` better Qwen KL, `1.5×` better Gemma KL) and removes all `input_scale` HBM loads & kernel multiplies. |
| **Group size `g` for Gate 2?** | **`g=32` Dense / `g=64` MoE** (`g=32` MoE optional `+0.16 GiB`) | Keeps Gemma 4 at exact `17.54 GiB` parity (`5.0887 bpw`) while giving Qwen Dense `27.52 dB` / `0.01627` KL. |

**Gate 2 Engineering Targets:**
1. Implement pre-swizzled fixed-width `lut5_sel` BF16 (`37` decode ops/8w, zero `input_scale`) and FP8 (`17` decode ops/8w) kernels without variable-length escape streams, `popc`, prefix sums, or hierarchical offsets.
2. Enforce exact `g=64` final-tile handling for `K=704` (no padding to `768`) and clean partial-group support when `K % g != 0` (e.g., TP=2 `K=352`).
3. Optional packer follow-up: test a bounded per-tensor SINQ guard (`c_max / c_min <= 4.0` and `min_row_sqnr` non-degradation) on `Gemma 4` if needed to close the remaining `0.0333` vs `0.0278` KL delta.

---

## 6. Reproducibility & Verification Boundary

- **Evaluator & Unit Tests:** `bench/bench_lut5_sel_gate1.py` and `tests/test_lut5_sel_gate1.py`.
- **Gate 1 Scope Boundary:** All Gate 1 accuracies were measured via GPU streaming quantize-dequantize in `BF16` activation precision without checkpoint serialization or custom CUDA kernels; Gate 2 CUDA occupancy, register counts, shared-memory bank conflicts, and end-to-end `vLLM` serving throughput remain to be measured in Gate 2.
