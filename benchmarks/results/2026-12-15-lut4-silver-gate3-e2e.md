# Gate 3 End-to-End Verification: Fixed-Width MoE `BitLoom Silver` (`lut4_silver`, Format `0.3`) on `Gemma 4 26B-A4B-it`

**Date:** 2026-12-15  
**Scope:** Full-stack Gate 3 verification of `W144` fixed-width MoE Silver (`lut4_silver`, `format_version="0.3"`, `4.34375 bpw` payload+sel / `556 B` per `N16×K64` tile, globally shared `512 B` `64×8` positive-normal FP8 E4M3 codebook, `NO_SINQ`, zero `K=704` padding) on **`google/gemma-4-26B-A4B-it`** (`30L × 128E` MoE, `H=2816`, `I=704`):
1. Production `bitloom pack-silver` packing & `bitloom inspect` / `pack_manifest.json` physical ledger verification;
2. Real packed-checkpoint CUDA-kernel (`lut5_sel` + `lut4_silver` + `bitmap_bf16`) full-vocabulary offline accuracy evaluation against the matched BF16 teacher (`chat_model_turn`, `5,176` response tokens);
3. Local **`2× RTX 3080 20GB (2× SM86)`** live **`vLLM 0.34.0`** serving showdown (`EP=2 ep_balance_v1` + `MTP=2` + `Auto-KV fill` + CUDA Graphs + `8-item VQA` + `29/29` functional/tool-call/16K-NIAH regression + live Chinese chat/code/tool-call verification).

---

## 1. Executive Verdict

**Fixed-width `BitLoom Silver` (`lut4_silver`, Format `0.3`) passes every Gate 3 check on the first run with zero kernel/serving bugs, beating legacy `Silver (4.40, 0.2)` on EVERY dimension and setting new `2× SM86` records in `B8` throughput (`845.8 tok/s`), `VQA` throughput (`319.1 tok/s`), `MTP α` (`68.61%`), and `128K KV` capacity (`463,779` tokens):**

- **VRAM & Physical Footprint:** **`15.6910 GiB`** (`16,848,077,980 B`) GPU-resident weight footprint — strictly smaller than legacy `Silver 4.40` (`15.701 GiB`, `-10.2 MiB`) and **`1.851 GiB` smaller than `LUT5 Gold` (`17.542 GiB`)**, with **`0` variable-length `escape_int7_v2` tensors** and **`0` `K=704` alignment padding bytes** (`w2_q_nib` shape `[124, 176, 11, 32, 4]`, `11 × 64 = 704`).
- **Full-Vocabulary CUDA Accuracy (`chat_model_turn`, `5,176` tokens):** **`PPL = 7.0490` (`ΔPPL = +0.1103`)**, **`KL Mean = 0.036447`**, **`KL P95 = 0.170531`**, **`Top-1 = 95.29%`** — matching/beating Gate 1 streaming QDQ (`KL = 0.037646`, `KL P95 = 0.172708`, `Top-1 = 95.31%`, aided by the 120 0-ULP BF16 Super Experts preserved by `pack-silver`), cutting KL by **`-12.56%`** vs legacy `Silver 4.40` (`0.041681`) and **`2.27×` lower KL** than `NVFP4 W4A16` (`0.082839`).
- **Live `2× SM86` `vLLM 0.34.0` Serving (`EP=2 + MTP=2 + Auto-KV fill`):**
  - **`B8 E2E = 845.79 tok/s`** (**fastest of all formats**: **`+1.6%` vs `LUT5 Gold` `832.3`**, **`+3.4%` vs `NVFP4` `818.1`**, **`+25.3%` vs legacy `Silver 4.40` `674.9`**);
  - **`B4 E2E = 604.46 tok/s`** (**`+3.6%` vs `LUT5 Gold` `583.4`**, **`+27.3%` vs legacy `Silver 4.40` `475.0`**, `99.7%` of `NVFP4` `606.3`);
  - **`B1 Code = 294.64 tok/s`** (**beats `NVFP4` `292.3`**, **`+21.4%` vs legacy `Silver 4.40` `242.8`**, `98.7%` of `LUT5 Gold` `298.6`), **`B1 Prose = 258.85 tok/s`** (beats `LUT5 Gold` `256.9`), **`TTFT = 35.74 ms`** (`-23.1%` vs legacy Silver `46.5 ms`);
  - **`VQA 8-Item Mean = 319.07 tok/s`** (**fastest of all formats**), **`MTP α = 68.61%`** (**highest of all formats**);
  - **Per-GPU Loaded Memory = `9.39 GiB` (`-0.93 GiB/GPU` vs Gold `10.32 GiB`) → `463,779` 128K KV tokens (`3.54×` 128K concurrency, `+65,055` / `+16.3%` vs Gold, `+83,242` / `+21.9%` vs NVFP4)**;
  - **Regression & Quality:** **`29/29 PASS`** (`8/8` VQA + `13/13` Thinking & Tool Calls + `8/8` Code/Math/JSON/16K NIAH, while `NVFP4` fails `28/29`) + **`3/3 PASS`** live Chinese technical chat / Chinese-commented Python code / Chinese `tool_calls` smoke test.

---

## 2. Production Packing & Physical Ledger (`bitloom pack-silver` + `bitloom inspect`)

Packed from BF16 source `google/gemma-4-26B-A4B-it` on a single RTX 3080 (`--device cuda:0`) in `14m 35s` with `2,739.97 MiB` peak GPU memory, producing 4 safetensors shards (`4.2G + 4.2G + 4.3G + 3.1G`, `max_shard_size_gb=5.0`).

### 2.1 `pack_manifest.json` Key Metadata

| Field | Value |
|---|---|
| `format_version` / `tier` / `silver_version` | `"0.3"` / `"silver"` / `"3.0"` |
| `recipe` | `"bitloom_silver_v3_lut4_shared11"` |
| `moe_primitive` / `dense_primitive` | `"lut4_silver"` (`k_group=64`, `logical_bits=4`) / `"lut5_sel"` (`g=32`, `logical_bits=5`) |
| `use_sinq` / `online_packing` / `lm_head_bitmap_bf16` | `false` / `false` / `true` |
| `max_super_experts` | `4` (`120` BF16 Super Experts total across `30` MoE layers; exact ID match with Gold v3) |
| `lut4_codebook_sha256` | `c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb` |
| `lut5_codebook_sha256` | `59518580953da4f2711488269f44ddad4dc26cb2367e8c6a556d4bf68abe2609` |
| `packed_moe_layers` / `packed_dense_layers` / `packed_bitmap_embed_layers` | `30` / `205` / `1` |
| `moe_w13_weighted_sqnr_db` / `moe_w2_weighted_sqnr_db` / `moe_w2_min_sqnr_db` | `23.801 dB` / `23.893 dB` / `23.855 dB` |
| `dense_weighted_sqnr_db` | `27.325 dB` (exact parity with `LUT5 Gold`) |
| `lut4_silver_effective_bpw` / `lossy_bpw` / `effective_packed_bpw` | `4.3665` (incl. `row_scale`) / `4.4197` / `4.9733` |
| `gpu_resident_bytes` (`GiB`) | `16,848,077,980 B` (**`15.6910 GiB`**) |
| `compression_ratio_vs_bf16` (manifest packed vs orig / full GPU vs BF16) | `3.2172×` (packed subset) / `3.0634×` (full GPU weights vs `48.067 GiB` BF16) |

### 2.2 Per-Primitive Byte Breakdown (`bitloom inspect`)

| Primitive / Group | Tensors | Bytes | GiB | Share | Notes |
|---|---:|---:|---:|---:|---|
| **`lut4_silver`** (Routed MoE Backbone) | `180` | `12,075,655,680` | `11.2463` | `71.67%` | `22,124,298,240` params (`124/128` experts × `30L`); `w13_q_nib (124, 88, 44, 32, 4)`, `w2_q_nib (124, 176, 11, 32, 4)`, `w2_q_sel (124, 176, 11, 11)` — **0 `K=704` pad** |
| **`bf16_super_experts`** (0-ULP BF16) | `60` | `1,427,374,080` | `1.3293` | `8.47%` | `713,687,040` params (`4/128` Super Experts × `30L`) |
| **`lut5_sel`** (Gold Dense & Shared MLP) | `820` | `1,056,299,520` | `0.9838` | `6.27%` | `1,645,445,120` params (`205` layers, `g=32`, `27.325 dB` SQNR) |
| **`bitmap_bf16_fp8`** (0-ULP Vocab) | `5` | `1,120,132,096` | `1.0432` | `6.65%` | `embed_tokens` + tied `lm_head` (`0-ULP` lossless) |
| **`passthrough`** (Vision / Norm / Router) | `747` | `1,168,616,604` | `1.0884` | `6.94%` | Multimodal vision tower + control plane in native BF16/FP32 |
| **`escape_int7_v2`** (Legacy Variable-Length) | **`0`** | **`0`** | **`0.0000`** | **`0.00%`** | Verified zero `.main_plane` / `.escape_values` tensors |
| **Total GPU-Resident Checkpoint** | **`1,812`** | **`16,848,077,980`** | **`15.6910`** | **`100.00%`** | Disk total `15.6912 GiB` (`16.8483 GB`) across 4 shards |

---

## 3. Packed-Checkpoint Full-Vocabulary Offline Accuracy (`CUDA Kernel E2E`)

Evaluated with `bench/bench_v2_matrix_accuracy.py --model gemma4-26b --format bitloom-v3 --eval-mode chat_model_turn` streaming the real packed safetensors checkpoint through the live fused CUDA kernels (`lut5_sel_gemm` + `lut4_silver_moe_gemm` + `bitmap_bf16`) against the exact cached BF16 teacher (`eval/corpora/builtin_multi_domain.json`, `corpus_sha256=78cc0390...`, `max_seq_len=1024`, `scored_token_starts=[20, 24]`, `5,176` response tokens, `<bos>` + `chat_model_turn`, zero vocabulary sampling).

### 3.1 Cross-Format Comparison (`Gemma 4 26B-A4B-it`, `chat_model_turn`)

| Format | GPU GiB | PPL | ΔPPL vs BF16 | KL Mean | KL P95 | Top-1 Match |
|---|---:|---:|---:|---:|---:|---:|
| **BF16** (matched teacher) | `48.067` | `6.9387` | `0.0000` | `0.000000` | `0.000000` | `100.00%` |
| **NVFP4 W4A4** | `15.290` | `6.5682` | `-0.3705` | `0.147292` | — | `90.75%` |
| **NVFP4 W4A16** | `15.290` | `6.7592` | `-0.1795` | `0.082839` | — | `93.32%` |
| **Legacy Silver (`4.40`, `0.2`)** | `15.701` | `6.7297` | `-0.2090` | `0.041681` | — | `95.21%` |
| **Gate 1 `lut4_shared11` QDQ** *(streaming ref)* | `~15.69` | — | — | `0.037646` | `0.172708` | `95.31%` |
| **`LUT4 Silver (0.3)` (Real Packed CUDA E2E)** | **`15.691`** | **`7.0490`** | **`+0.1103`** | **`0.036447`** | **`0.170531`** | **`95.29%`** |
| **`LUT5 Gold (0.3)` (Real Packed CUDA E2E)** | `17.542` | `7.2173` | `+0.2786` | `0.032577` | `0.156389` | `95.79%` |
| **Esc7 Gold (`0.2`)** | `17.542` | `6.8901` | `-0.0486` | `0.027785` | — | `95.79%` |

*Note: Real packed CUDA E2E achieves `-0.001199` lower KL (`0.036447` vs `0.037646`) and `-0.002177` lower KL P95 (`0.170531` vs `0.172708`) than Gate 1 streaming QDQ because the production `pack-silver` pipeline retains 120 sensitivity-probed Super Experts in 0-ULP BF16.*

### 3.2 Per-Domain Full-Vocabulary Breakdown (`LUT4 Silver (0.3)` vs `LUT5 Gold (0.3)`)

| Domain | Tokens | Silver PPL | Silver KL Mean | Silver KL P95 | Silver Top-1 | Gold KL Mean | Gold Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `json_tool_call` | `1,092` | `5.3041` | `0.024636` | `0.151298` | **`96.79%`** | `0.019532` | `96.70%` |
| `math_reasoning` | `1,283` | `6.4623` | **`0.030301`** | **`0.142138`** | **`96.80%`** | `0.032136` | `96.65%` |
| `python_code` | `1,920` | `2.8046` | `0.029467` | `0.108539` | `97.19%` | `0.027913` | `97.50%` |
| `tech_en` | `301` | `159.1647` | `0.084419` | `0.342049` | `85.71%` | `0.065184` | `90.37%` |
| `tech_zh` | `580` | `61.1875` | `0.070492` | `0.244265` | `87.76%` | `0.056633` | `89.31%` |
| **Overall** | **`5,176`** | **`7.0490`** | **`0.036447`** | **`0.170531`** | **`95.29%`** | `0.032577` | `95.79%` |

---

## 4. Local `2× SM86` Live `vLLM 0.34.0` Serving Showdown

Executed inside an isolated temporary container based on `bitloom/vllm-bitloom:v3-lut5` (`torch 2.14.0+cu130`, `vLLM 0.34.0`, zero tag mutation) with all 7 extensions (including `lut4_silver`, `4,287.6 KiB`, `verified=True`) precompiled for `sm_86` via `scripts/build_fatbin_cache.py --archs sm_86` and mounted via `BITLOOM_PREBUILT_KERNELS_DIR`.

**Exact Same-Methodology Configuration as `benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md` (`2× SM86`):**
- Hardware: `2× NVIDIA GeForce RTX 3080 20GB` (`2× SM86`, `40 GiB` total VRAM);
- Serving flags: `TP=2` + `EP=2 (ep_balance_v1)` (`VLLM_BITLOOM_GEMMA4_MOE_EP=1`, `BITLOOM_EP_BALANCE_PLAN=<model_dir>/ep_balance_plan.json`), `MTP=2` native assistant (`gemma-4-26B-A4B-it-assistant`), `VLLM_BITLOOM_AUTO_KV=fill`, `max_model_len=131072`, `max_num_seqs=64`, CUDA Graphs enabled (`FULL_AND_PIECEWISE`), `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`;
- Anti-APC guard verified `apc_prefix_cache_hits_delta == 0` across all throughput trials (`b1_code`, `b1_prose`, `b4`, `b8`).

### 4.1 `2× SM86 (2×20 GB, EP=2 ep_balance_v1, MTP=2)` Head-to-Head Table

| Format | GPU Weight (GiB) | B1 Code (tok/s) | B1 Prose (tok/s) | B4 E2E (tok/s) | B8 E2E (tok/s) | TTFT (ms) | VQA Mean (tok/s) | 128K KV Tokens | MTP α | Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `48.067` | OOM | OOM | OOM | OOM | — | — | — | — | — |
| **NVFP4 (Marlin W4A16)** | `15.290` | `292.3` | — | `606.3` | `818.1` | `34.1` | `318.8` | `380,537` | `65.84%` | `28/29` (FAIL) |
| **Esc7 Gold (`0.2` Route A)** | `17.542` | `241.2` | — | `448.1` | `669.7` | `48.7` | `253.8` | `374,241` | `65.90%` | `29/29` |
| **Legacy Silver (`4.40` Route A)** | `15.701` | `242.8` | — | `475.0` | `674.9` | `46.5` | `259.5` | `449,089` | `64.92%` | `29/29` |
| **`LUT5 Gold (0.3)`** | `17.542` | **`298.6`** | `256.9` | `583.4` | `832.3` | `35.5` | `317.9` | `398,724` | `67.56%` | `29/29` |
| **`LUT4 Silver (0.3)` (This Run)** | **`15.691`** | **`294.6`** (`+21.4%` vs old Silver, beats NVFP4) | **`258.9`** (beats Gold) | **`604.5`** (`+3.6%` vs Gold, `+27.3%` vs old Silver) | **`845.8`** (**Fastest**: `+1.6%` vs Gold, `+3.4%` vs NVFP4, `+25.3%` vs old Silver) | **`35.7`** (`-23.1%` vs old Silver) | **`319.1`** (**Fastest**) | **`463,779`** (**Largest**: `3.54×` 128K, `+65.1K` vs Gold, `+83.2K` vs NVFP4) | **`68.61%`** (**Highest**) | **`29/29`** |

### 4.2 Detailed Per-Case Telemetry & Startup Diagnostics

- **Symmetric EP=2 Model Load:** `Worker_TP0: 9.39 GiB (29.02 s)`, `Worker_TP1: 9.39 GiB (29.04 s)` (`-0.93 GiB/GPU` vs `LUT5 Gold` `10.32 GiB/GPU`).
- **Auto-KV (`fill`) & CUDA Graphs:** Auto-KV extended KV cache to `5,304` blocks (`9.55 GiB` total KV cache → **`463,779` tokens**, `3.54×` 128K concurrency). CUDA Graph capture completed cleanly in `9.0 s` (`FULL 27/27`, `prefill PIECEWISE 46/46`, `prefill FULL 27/27`, `decode FULL 21/21`, zero fallback, zero graph errors).
- **Throughput Breakdown (all `prefix_cache_hits_delta = 0`):**
  - `b1_code`: `decode 294.64 tok/s`, `e2e 283.17 tok/s`, `TTFT 35.74 ms`, `MTP α = 80.61%` (`pos0 87.41%`, `pos1 73.81%`, `mean_accepted_len = 2.6122`);
  - `b1_prose`: `decode 258.85 tok/s`, `e2e 250.25 tok/s`, `TTFT 37.86 ms`, `MTP α = 68.36%` (`mean_accepted_len = 2.3673`);
  - `b4`: `e2e 604.46 tok/s`, `MTP α = 65.20%` (`mean_accepted_len = 2.3041`);
  - `b8`: `e2e 845.79 tok/s`, `MTP α = 66.40%` (`mean_accepted_len = 2.3280`);
  - `vqa_8item`: `8/8 PASS`, `mean decode 319.07 tok/s` (`median 322.72 tok/s`), `MTP α = 95.62%` (`mean_accepted_len = 2.9124`); sustained `1024×1024` VQA (`192` output tokens × `3` trials): `285.66 tok/s`, `TTFT 54.72 ms`, `MTP α = 81.51%`.

### 4.3 Functional Regression (`29/29 PASS`) & Live Chinese/Code/Tool-Call Verification (`3/3 PASS`)

1. **Multimodal VQA (`8/8 PASS`):** `ocr_receipt`, `ocr_code_traceback`, `chart_bar_math`, `chart_line_trend`, `spatial_geometry`, `multi_image_diff`, `vision_thinking_tool`, `highres_1024_detail` — all `1.0` score with valid JSON/field extraction.
2. **Thinking & Tool Calling (`13/13 PASS`):** `thinking_off`, `thinking_on`, `thinking_default`, `reasoning_effort_medium`, `thinking_on_stream`, `tool_auto`, `tool_roundtrip`, `tool_required`, `tool_none`, `tool_named`, `thinking_plus_tool`, `tool_auto_stream`, `tool_parallel` (parallel `get_weather` + `get_time`).
3. **Business / Code / Math / Long-Context (`8/8 PASS`):** `code_lru` (`6/6` assertions), `code_intervals` (`4/4` assertions), `math_algebra` (`425`), `math_system` (`X=24, Y=22`), `json_extract` (`6/6` fields), `tool_call` (`6/6` fields), `niah_2500`, `niah_16k` (`18,136` prompt tokens, exact needle+port recall).
4. **Live Chinese Generation & Tool-Call Smoke (`3/3 PASS`):** Verified clean UTF-8 Chinese technical prose (`MoE EP=2` 3-point analysis, `249` tokens), Python `quicksort` with idiomatic Chinese comments (`256` tokens), and Chinese `tool_calls` (`get_weather({"city": "上海"})`), with zero garbled tokens, zero `NaN`, and zero CUDA Graph instability.

---

## 5. Companion Tooling Updates

- [`bench/bench_v2_matrix_accuracy.py`](../../bench/bench_v2_matrix_accuracy.py): Extended `validate_bitloom_v3_checkpoint`, `v2_suffixes`, and `_patch_v2_layer` to validate and dispatch `FormatPrimitive.LUT4_SILVER` MoE checkpoints via `register_offline_lut4_silver_moe_parameters` / `finalize_offline_lut4_silver_moe_weights`.
- [`bench/bench_v2_matrix_serving.py`](../../bench/bench_v2_matrix_serving.py): Added `lut4_silver` to `check_startup_log_v2_guard` fused-kernel detection regex.
- [`tests/test_v2_3model_bench_scripts.py`](../../tests/test_v2_3model_bench_scripts.py): Added `test_format_v3_guard_accepts_lut4_silver_and_rejects_incomplete` covering valid/incomplete Format `0.3` `lut4_silver` verification and startup guard matching.
