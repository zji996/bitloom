# Gate 1 Whole-Model Evaluation: `64-Profile Shared-Selector E4M3 LUT4` (Fixed-Width BitLoom Silver Candidate)

**Date:** 2026-12-15  
**Scope:** Gate 1 pure-PyTorch / streaming-GPU algebraic, physical-rate, and whole-model full-vocabulary KL/PPL/Top-1 evaluation (zero edits under `packages/`, zero Format `"0.2"` checkpoint changes).  
**Gate 1 Verdict:**
- **Unified Dense + MoE Silver Replacement (`Qwen ≤ 0.028` & `Gemma ≤ 0.042`):** **NO-GO** — `Qwen3.5-4B` (`lut4_ind6` on Dense) hits `KL = 0.047597` (`0.047065` with all 48 GDN `in_proj_a/b` protected), failing the hard `≤ 0.028` threshold (`1.71×` worse than current variable-length `Silver-440`'s `0.027778`).
- **MoE Routed-Expert Silver (`Dense + Shared MLP = LUT5 Gold`, `Super Experts = BF16`, `Routed MoE = lut4_shared11`):** **CONDITIONAL GO** — `Gemma 4 26B-A4B-it` (`gemma_lut4_shared11_densegold`) achieves **`KL = 0.037646`** (`≤ 0.042`), **`Top-1 = 95.31%`**, and **`15.6910 GiB`** (`≤ 15.7009 GiB`), strictly beating current `Silver-440` (`KL = 0.041681`, `Top-1 = 95.21%`, `15.7009 GiB`) on every metric while cutting KL **2.20× vs `NVFP4 W4A16`** and **3.91× vs `NVFP4 W4A4`**, with zero variable-length escape stream.

---

## 1. Executive Summary & Algebraic Verification

1. **512-Byte `64 × 8` E4M3 Codebook `V` Verified:**
   - Decoded length strictly `512` bytes, SHA-256 = `c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb`.
   - All `512` entries are strictly positive, finite, normal `FP8 E4M3` values (`0x38` = `1.0` to `0x76` = `224.0`), strictly increasing within every profile row, and **0-ULP exact** across `FP8 E4M3 ↔ BF16 ↔ FP32` for both `+` and `-` signs.
2. **Exhaustive `16,777,216`-Weight Branchless PRMT+LOP3 Decode (100% Bit-Exact):**
   - Verified across all `64` profiles × `65,536` 4-nibble patterns (`4,194,304` packs = `16,777,216` weights) that:
     - FP8 path: `j = n & 0x7777`, `mag = PRMT(Vlo, Vhi, j)`, `mask = PRMT(0x80808080, 0x80808080, n)`, `sign = (mask << 1) & 0x80808080`, `fp8 = mag | sign` is **100% bit-exact**.
     - BF16 path: split low/high-byte `PRMT(Blo0, Blo1, j)` and `PRMT(Bhi0, Bhi1, j) | sign` followed by byte-interleave (`0x5140` / `0x7362`) is **100% bit-exact** against `f32_to_bf16(decode_e4m3(fp8))`.
3. **Exact MMA-Interleaved `g=16` Rate Accounting (`NO_SINQ`, Zero `K`-to-256 Padding):**
   - Each `K32` splits into `Group A = K[0:8] + K[16:24]` and `Group B = K[8:16] + K[24:32]` (matching `lut5_sel_ckpt._HALF_COL_MAP`).
   - `lut4_ind6`: `48 B` selectors per `N16 × K64` tile (`4.375 bpw` payload+sel); `lut4_shared11`: `44 B` selectors per `N16 × K64` tile (`4.34375 bpw` payload+sel, exact zero padding on Gemma `MoE W2` `K = 704 = 22 × 32`).
4. **Sharp Architecture Split Between Dense (`Qwen3.5-4B`) and MoE (`Gemma 4 26B-A4B-it`):**
   - On **`Gemma 4 26B-A4B-it`**, protecting the small Dense + Shared MLP backbone (`~9.6%` of lossy params) with `LUT5 Gold (g=32)` and quantizing all `3,720 × 2` routed MoE expert tensors with `lut4_shared11` delivers **`KL = 0.037646`** (`-9.7%` vs `Silver-440`), **`KL P95 = 0.172708`** (`-11.1%`), **`Top-1 = 95.31%`** (`+0.10%`), **`Min Tensor SQNR = 22.996 dB`**, and **`15.6910 GiB`** (`-10.1 MiB` vs `Silver-440`). Furthermore, 1-bit parity sharing (`lut4_shared11`) incurs **zero KL penalty** vs independent 6-bit selectors (`lut4_ind6` `KL = 0.038999`, `+82.4 MiB`).
   - On **`Qwen3.5-4B`** (100% Dense + recurrent GDN), `qwen_lut4_ind6_l0gold` achieves `23.839 dB` SQNR (`+0.214 dB` higher weight-space SQNR than `Silver-440`'s `23.625 dB`), yet produces **`KL = 0.047597`** (`1.71×` higher KL than `Silver-440`'s `0.027778`). Projection-family isolation proves this excess KL is **additive across all three dense families** (GDN `-0.0159`, Dense MLP `-0.0106`, Attention `-0.0035`), not a localized single-layer spike: even protecting an entire projection family (`+89.4 MiB` GDN or `+202.4 MiB` Dense MLP) cannot reach `≤ 0.028`.

---

## 2. Whole-Model Results: `Qwen3.5-4B` (`248L`, `raw`, `max_seq_len=1024`, `4,821` tokens)

All newly measured runs reuse the exact matched fresh BF16 teacher (`PPL = 4.3700`, `4,821` tokens, corpus SHA-256 prefix `78cc03902976`), matching the `2026-12-14` `lut5_sel` Gate 1 protocol.

| Variant / Baseline | GPU GiB | Lossy bpw | Weighted SQNR (dB) | Min Tensor SQNR (dB) | Max `\|W - W_hat\|` | PPL | ΔPPL | KL Mean | KL P95 | Top-1 | Gate (`≤ 0.028`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BF16 (matched teacher) | 8.6797 | 16.0000 | — | — | — | 4.3700 | 0.0000 | 0.000000 | 0.000000 | 100.00% | Ref |
| Gold (`LUT5 NO_SINQ`, `g32`) | 3.8368 | 5.1352 | 27.516 | 26.764 | 0.08196 | 4.3900 | +0.0200 | 0.016274 | 0.045998 | 96.22% | Ref |
| Silver-440 (`escape_int7_v2`, matched) | 3.5315 | 4.4006 | 23.625 | — | — | 4.4875 | +0.1175 | 0.027778 | 0.098381 | 94.57% | Ref |
| NVFP4 W4A16 (verbatim historical)* | 4.8609 | 4.5000 | — | — | — | 4.6074 | +0.1531 | 0.056724 | 0.191609 | 92.26% | Ref |
| NVFP4 W4A4 (verbatim historical)* | 4.8609 | 4.5000 | — | — | — | 4.7151 | +0.2608 | 0.111143 | 0.368568 | 89.05% | Ref |
| **`qwen_lut4_ind6_l0gold` (Primary)** | **3.5261** | **4.3874** | **23.839** | **21.140** | **0.18129** | **4.4699** | **+0.0999** | **0.047597** | **0.140504** | **93.28%** | **FAIL** |
| `qwen_lut4_ind6_all` (no L0 Gold) | 3.5251 | 4.3852 | 23.828 | 21.140 | 0.18129 | 4.4562 | +0.0862 | 0.050537 | 0.159141 | 93.15% | FAIL |
| `qwen_lut4_ind6_l0` + Top-3 GDN `in_proj_a` Gold (`+0.021 MiB`) | 3.5261 | 4.3874 | 23.840 | 21.734 | 0.18129 | 4.4699 | +0.0999 | 0.047578 | 0.140302 | 93.47% | FAIL |
| `qwen_lut4_ind6_l0` + All 48 GDN `in_proj_a/b` Gold (`+0.35 MiB`) | 3.5264 | 4.3882 | 23.845 | 22.120 | 0.18129 | 4.4554 | +0.0854 | 0.047065 | 0.131287 | 93.15% | FAIL |
| *Diag:* `l0gold` + All 32 `Attention` Gold (`+26.2 MiB`) | 3.5517 | 4.4491 | 24.150 | 21.140 | 0.16677 | 4.4406 | +0.0706 | 0.044138 | 0.130181 | 93.63% | Diag |
| *Diag:* `l0gold` + All 120 `GDN` Gold (`+89.4 MiB`) | 3.6134 | 4.5975 | 24.882 | 22.120 | 0.18129 | 4.4605 | +0.0905 | 0.031742 | 0.091314 | 94.32% | Diag |
| *Diag:* `l0gold` + All 96 `Dense MLP` Gold (`+202.4 MiB`) | 3.7238 | 4.8633 | 26.163 | 21.140 | 0.18129 | 4.4398 | +0.0698 | 0.036957 | 0.108861 | 94.21% | Diag |

*\*NVFP4 W4A16/W4A4 rows are quoted verbatim from `benchmarks/results/2026-12-14-lut5-sel-gold-gate1-ablation.md` (measured against the `4.4543` BF16 teacher).*

**Key Takeaways on `Qwen3.5-4B`:**
- **L0 Protection Effect:** Protecting `layers.0.linear_attn.out_proj.weight` (`[2560, 4096]`, `+1.00 MiB`) reduced KL by `-0.002940` (`0.050537 → 0.047597`, `-5.8%`) and KL P95 by `-0.018637` (`0.159141 → 0.140504`).
- **Lightweight GDN Protection Ablations:** The 19 lowest-SQNR tensors (`21.14–22.18 dB`) were all tiny `[32, 2560]` GDN control gates (`in_proj_a`/`in_proj_b`, `0.007 MiB` each to upgrade to Gold). Upgrading Top-3 (`+0.021 MiB`) raised `Min SQNR` to `21.734 dB` (`+0.59 dB`) and `Top-1` to `93.47%` (`+0.19%`) with negligible KL change (`-0.000019`); upgrading all 48 `in_proj_a/b` (`+0.35 MiB`, `3.5264 GiB`) raised `Min SQNR` to `22.120 dB` and lowered KL P95 to `0.131287` (`-6.6%`), but KL Mean remained `0.047065`.
- **Root Cause of `0.0476` KL vs `Silver-440` (`0.0278`):** Family isolation shows the excess KL above Gold (`0.0476 - 0.0163 = 0.0313`) decomposes cleanly and additively across all three families (`GDN: 0.0159 [53%]`, `Dense MLP: 0.0106 [35%]`, `Attention: 0.0035 [12%]`; sum `0.0300`). Unlike `Silver-440` (which pairs fine near-zero resolution + exact `0` + 6-bit escape tails with SINQ column equalization), 3-bit magnitude `LUT4` (`8` positive levels, minimum codeword `1.0–2.5 × RMS/16`, no zero slot, `NO_SINQ`) creates a model-wide output-space noise floor on 100%-dense recurrent/GDN layers despite slightly higher raw weight SQNR (`23.84 dB` vs `23.63 dB`).
- **Comparison vs NVFP4:** `qwen_lut4_ind6_l0gold` still beats `NVFP4 W4A16` by `-16.1%` KL (`0.047597` vs `0.056724`), `+1.02%` Top-1 (`93.28%` vs `92.26%`), and `-1.335 GiB` VRAM (`3.5261` vs `4.8609 GiB`), and beats `NVFP4 W4A4` by `2.34×` lower KL.

---

## 3. Whole-Model Results: `Gemma 4 26B-A4B-it` (`30L × 128E`, `chat_model_turn`, `5,176` tokens)

All runs reuse the exact verified `chat_model_turn` BF16 teacher (`PPL = 6.9387`, `5,176` response tokens, `<bos>` & assistant turn masking identical to historical baselines) and preserve 0-ULP parity on `embed_tokens` / `lm_head`, control plane, and all `120` Super Experts (`4` per layer × `30` layers).

| Variant / Baseline | GPU GiB | Lossy bpw | Weighted SQNR (dB) | Min Tensor SQNR (dB) | Max `\|W - W_hat\|` | PPL | ΔPPL | KL Mean | KL P95 | Top-1 | Gate (`≤ 0.042`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BF16 (matched teacher) | 48.0673 | 16.0000 | — | — | — | 6.9387 | 0.0000 | 0.000000 | 0.000000 | 100.00% | Ref |
| Gold (`LUT5 NO_SINQ`, `g32/g64`) | 17.5422 | 5.0887 | 27.056 | 25.957 | 0.08010 | 7.1272 | +0.1885 | 0.033267 | 0.157789 | 95.81% | Ref |
| Silver-440 (`escape_int7_v2`) | 15.7009 | 4.9037* | 24.527 (dense) | — | — | 6.7297 | -0.2090 | 0.041681 | 0.194203 | 95.21% | Ref |
| NVFP4 W4A16 | 15.2896 | 4.5000 | — | — | — | 6.7592 | -0.1795 | 0.082839 | 0.412544 | 93.32% | Ref |
| NVFP4 W4A4 | 15.2896 | 4.5000 | — | — | — | 6.5682 | -0.3705 | 0.147292 | 0.778060 | 90.75% | Ref |
| **`gemma_lut4_shared11_densegold` (Primary)** | **15.6910** | **4.4197** | **24.075** | **22.996** | **0.19079** | **7.0908** | **+0.1521** | **0.037646** | **0.172708** | **95.31%** | **PASS** |
| `gemma_lut4_ind6_densegold` (Control, `+82.4 MiB`) | 15.7715 | 4.4488 | 24.201 | 23.124 | 0.18406 | 7.1948 | +0.2561 | 0.038999 | 0.176763 | 95.17% | PASS (over Silver GiB) |

*\*Historical `Silver-440` ledger reports `backbone_lossy_bpw = 4.9037` including Super Expert bytes in the numerator; physical GPU footprint is directly comparable at `15.7009 GiB` vs `15.6910 GiB`.*

**Key Takeaways on `Gemma 4 26B-A4B-it`:**
- **Strictly Dominates Current Variable-Length `Silver-440`:** `gemma_lut4_shared11_densegold` uses **`10.1 MiB` less GPU memory** (`15.6910` vs `15.7009 GiB`), cuts **KL Mean by `-9.7%`** (`0.037646` vs `0.041681`), cuts **KL P95 by `-11.1%`** (`0.172708` vs `0.194203`), raises **Top-1 by `+0.10%`** (`95.31%` vs `95.21%`), and achieves smaller `|ΔPPL|` (`+0.1521` vs `-0.2090`) — all with **fixed-width 4.34375 bpw payload+sel** and zero escape stream!
- **Dominates NVFP4:** Beats `NVFP4 W4A16` by **`2.20×` lower KL** (`0.037646` vs `0.082839`), **`2.39×` lower KL P95**, and **`+1.99%` Top-1** (`95.31%` vs `93.32%`), and beats `NVFP4 W4A4` by **`3.91×` lower KL** and **`+4.56%` Top-1**.
- **Zero Cost from 1-Bit Parity Sharing (`shared11` vs `ind6`):** Comparing `gemma_lut4_shared11_densegold` (`15.6910 GiB`, `4.3665 bpw` MoE) against `gemma_lut4_ind6_densegold` (`15.7715 GiB`, `4.3977 bpw` MoE, `+82.4 MiB`), `ind6` raises raw weight SQNR by `+0.126 dB` (`24.201` vs `24.075 dB`), yet `shared11` achieves equal-or-better whole-model accuracy (`KL 0.037646` vs `0.038999`, `KL P95 0.172708` vs `0.176763`, `Top-1 95.31%` vs `95.17%`, `ΔPPL +0.1521` vs `+0.2561`). Sharing 1 parity bit per `K32` block is essentially free on MoE routed experts while saving `82.4 MiB`.
- **Within `1.13×` KL of Full `LUT5 Gold` at `-1.85 GiB` VRAM:** Dropping routed MoE experts from `LUT5 Gold` (`17.5422 GiB`, `KL = 0.033267`) to `lut4_shared11` (`15.6910 GiB`, `KL = 0.037646`) saves **`1,895.55 MiB`** (`-10.6%` total VRAM) for only `+0.004379` KL (`-0.50%` Top-1).

---

## 4. Per-Projection-Family Breakdown (Primary Candidates)

All values below are measured over 100% of quantized tensors in the two primary candidates (`qwen_lut4_ind6_l0gold` and `gemma_lut4_shared11_densegold`), with 1-step closed-form L2 row-scale refinement enabled.

| Model / Preset | Projection Family | Mode (Gold / LUT4) | Tensors | Physical bpw | Param-Weighted SQNR (dB) | Signal-Weighted SQNR (dB) | Min Tensor SQNR (dB) | Max `\|W - W_hat\|` | L2 Refine Gain (dB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` (`l0gold`) | `Attention` | `lut4_ind6` (`0 / 32`) | 32 | 4.38616 | 23.686 | 23.665 | 22.120 | 0.18129 | +0.0023 |
| `Qwen3.5-4B` (`l0gold`) | `Dense MLP` | `lut4_ind6` (`0 / 96`) | 96 | 4.38449 | 23.861 | 23.858 | 23.417 | 0.16677 | +0.0019 |
| `Qwen3.5-4B` (`l0gold`) | `GDN` | `lut4_ind6` (`1 / 119`) | 120 | 4.39411 | 23.836 | 23.817 | 21.140 | 0.12838 | +0.0021 |
| `Gemma 4 26B` (`shared11`) | `Attention` | `lut5_gold` (`15 / 0`) | 15 | 5.13285 | 27.296 | 27.296 | 26.347 | 0.06232 | +0.0028 |
| `Gemma 4 26B` (`shared11`) | `Sliding-Attn` | `lut5_gold` (`100 / 0`) | 100 | 5.13518 | 27.387 | 27.382 | 26.541 | 0.04054 | +0.0033 |
| `Gemma 4 26B` (`shared11`) | `Dense MLP` | `lut5_gold` (`90 / 0`) | 90 | 5.13763 | 27.239 | 27.232 | 26.961 | 0.06234 | +0.0043 |
| `Gemma 4 26B` (`shared11`) | `MoE W13` | `lut4_shared11` (`0 / 3720`) | 3,720 | 4.35511 | 23.803 | 23.801 | 22.996 | 0.19079 | +0.0019 |
| `Gemma 4 26B` (`shared11`) | `MoE W2` (`K=704`) | `lut4_shared11` (`0 / 3720`) | 3,720 | 4.38920 | 23.893 | 23.892 | 23.487 | 0.18344 | +0.0070 |

**Structural Observations:**
- **All 64 LUT4 Profiles Utilized:** Every LUT4-quantized family across both models actively selects all `64/64` profiles (`top-1` profile share `3.3–4.6%`), confirming well-balanced codebook utilization with zero dead profiles.
- **No Outlier Collapse on Gemma 4 MoE:** Minimum single-tensor SQNR across all `7,440` routed expert matrices is **`22.996 dB`** (`MoE W13`) and **`23.487 dB`** (`MoE W2`), with `K = 704 = 22 × 32` packing cleanly into `4.3892 bpw` (`1,087,680 B` per `W2` expert, zero padding waste).
- **L2 Refinement Monotonicity:** 1-step closed-form L2 row-scale refinement strictly improves SQNR on every projection family (`+0.0019` to `+0.0070 dB`) at 0 extra bits.

---

## 5. Gate 1 GO / NO-GO Decision Table

| Criterion | Hard Threshold | Measured Result | Verdict |
|---|---|---|---|
| Codebook SHA-256 + 0-ULP + `16,777,216` PRMT+LOP3 bit-exact | 100% exact FP8 & BF16 | 100% bit-exact (`4,194,304` packs / `16,777,216` weights) | **PASS** |
| `Gemma 4 26B` (`gemma_lut4_shared11_densegold`) Accuracy & VRAM | `KL ≤ 0.042`, `< NVFP4`, `≤ 15.701 GiB` | `KL = 0.037646`, `Top-1 = 95.31%`, `15.6910 GiB` (beats `Silver-440` & `NVFP4`) | **PASS (GO for MoE Silver)** |
| `Qwen3.5-4B` (`qwen_lut4_ind6_l0gold`) Accuracy & VRAM | `KL ≤ 0.028`, `< NVFP4`, `≤ 3.532 GiB` | `KL = 0.047597` (`0.047065` w/ 48 GDN gates), `3.5261 GiB` (beats `NVFP4`, fails `≤ 0.028`) | **FAIL (NO-GO for Dense Silver)** |
| **Overall Unified Gate 1 Verdict** | Both models pass | MoE passes cleanly; Dense fails `≤ 0.028` by `+70%` | **NO-GO (Unified) / CONDITIONAL GO (MoE-Only Silver)** |

**Recommended Next Steps:**
1. **Do not promote `lut4_ind6 (NO_SINQ)` as a Dense Silver replacement:** keep `LUT5 Gold` (or existing `Silver-440` where compact Dense VRAM is mandatory) for 100%-Dense / GDN models unless a Dense-capable ~4.4-bpw primitive resolves the near-zero/activation-weighted KL gap (`0.0476` vs `0.0278`).
2. **Approve `lut4_shared11` strictly as the MoE Routed-Expert Silver primitive** (`Dense + Shared MLP = LUT5 Gold`, `Super Experts = BF16`, `Routed MoE = lut4_shared11`), where it already outperforms `Silver-440` on `Gemma 4 26B` (`-9.7%` KL, `-11.1%` P95, `+0.10%` Top-1, `-10.1 MiB` VRAM) with zero variable-length escape streams and 100% bit-exact branchless `PRMT+LOP3` decode.

---

## 6. Reproducibility & Verification Boundary

- **Evaluator & Unit Tests:** [bench_lut4_shared_silver_gate1.py](../../bench/bench_lut4_shared_silver_gate1.py) and [test_lut4_shared_silver_gate1.py](../../tests/test_lut4_shared_silver_gate1.py).
- **Gate 1 Scope Boundary:** All accuracies were measured via GPU streaming quantize-dequantize in `BF16` activation precision without checkpoint serialization, `packages/` production edits, or custom CUDA kernels; Gate 2 MoE kernel occupancy, register pressure, shared-memory bank conflicts, and end-to-end `vLLM` serving throughput remain outside Gate 1 scope.
