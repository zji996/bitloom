# SenseNova-Loop-9B Family: Versionless BitLoom Gold + DFlash2 Diamond Pack, Same-Master NVFP4 Accuracy Showdown & `1× SM86 (20 GB)` Serving Smoke

**Date:** 2026-12-16  
**Scope:** End-to-end production packaging, bit-exact 0-ULP verification, same-master NVFP4 reference export, live CUDA-kernel full-vocabulary 3-way accuracy showdown (`BF16` vs `NVFP4 W4A16/W4A4` vs `BitLoom Gold`), `vllm-plugin` offline `bitmap_bf16` + `lut5_sel` zero-leak runtime fixes, and single-card `1× SM86 (20 GB)` serving smoke verification of **`SenseNova-Loop-9B-BitLoom-Gold` + `SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`**.  
**Release Repos & Runtime:** `kuohao/SenseNova-Loop-9B-BitLoom-Gold`, `kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`, unified container `ghcr.io/zji996/vllm-bitloom:v0.35.0` (`vllm 0.35.0`, `transformers 5.25.1`).  
**Raw Data Archive:** [`benchmarks/data/2026-12-16-sensenova-loop-9b-accuracy.json`](../data/2026-12-16-sensenova-loop-9b-accuracy.json)

---

## 1. Executive Verdict

1. **Smaller Than 4-bit NVFP4 While Crushing Its Accuracy on a 56-Step Looped Architecture:**
   - `SenseNova-Loop-9B` executes physical layers `4..27` twice (`56` virtual transformer steps) with `FP32` multi-stream `MHCRouter` (`mhc_attn` / `mhc_ffn`) and hybrid GatedDeltaNet + Full Attention, magnifying per-layer quantization noise across 56 steps.
   - Across the exact same `248` linear layers from the identical BF16 master (`eval/corpora/builtin_multi_domain.json`, `4,821` scored tokens, full `248,320`-vocab exact scoring), **BitLoom Gold (`Selectable E4M3 LUT5 g=32, NO_SINQ` + `0-ULP bitmap_bf16` throat)** delivers:
     - **`2.481×` lower KL divergence than `NVFP4 W4A16`** (`0.072044` vs `0.178761`, `KL P95` **`3.247×` lower**: `0.170671` vs `0.554171`), and **`+4.17 pp` higher Top-1 agreement** (`93.03%` vs `88.86%`; Chinese `tech_zh` Top-1 **`+12.54 pp`**: `89.27%` vs `76.73%`!).
     - **`3.434×` lower KL divergence than `NVFP4 W4A4`** (`0.072044` vs `0.247378`, `KL P95` **`4.967×` lower**: `0.170671` vs `0.847761`), and **`+6.64 pp` higher Top-1 agreement** (`93.03%` vs `86.39%`).
     - **`+7.02 dB` higher weighted weight SQNR** across all `248` quantized linears (**`27.489 dB`** vs `20.469 dB`; lowest layer **`26.512 dB`** vs `20.431 dB`).
     - **Smaller GPU footprint than 4-bit NVFP4**: **`7.856 GiB`** vs `8.277 GiB` (apples-to-apples VLM w/o MTP, **`-0.421 GiB` / `-5.1%`**) and **`7.006 GiB`** vs `7.427 GiB` (pure text-only, **`-0.421 GiB` / `-5.7%`**), because 0-ULP `bitmap_bf16` compresses `embed_tokens` + `lm_head` from `3.789 GiB` to `2.860 GiB` (`-0.930 GiB` lossless savings!).
2. **100% 0-ULP Bit-Exact Verification (`DFlash2 Diamond` & Gold Throat):**
   - `SenseNova-Loop-9B-DFlash2-BitLoom-Diamond` shrinks `1.802 GiB` BF16 to **`1.424 GiB`** (`1.266×` overall, `1.319×` on packed linears, `12.13 bpw`). Note: actual source weights contain **46** packable 2D linear layers (`fc` + 5 layers × 9 projections; plus 3 `candidate_selector.*` 2D control tensors, 10 3D `base_kernel` tensors, and 22 1D norms = 81 tensors total, rather than 51). Every single one of the **46/46** `bitmap_bf16` tensors unpacked via GPU `unpack_bitmap_bf16_from_gpu` verified **`max_abs_err == 0.0`** (`uint16` bit-exact), and all **35/35** passthrough tensors are byte-identical.
   - All **10/10** `bitmap_bf16` tensors inside `SenseNova-Loop-9B-BitLoom-Gold` (`embed_tokens`, `lm_head`, and 8 `mtp.*` linears) verified **`max_abs_err == 0.0`**, and all **97/97** `mhc_attn` / `mhc_ffn` / `loop_gate` tensors remain exact `FP32`.
3. **Single-Card `1× SM86 (20 GB)` Direct Boot (`BF16` OOMs; `Gold + DFlash2 Diamond` Fits With `8.61 GiB` KV):**
   - Fixed two pre-existing `packages/vllm-plugin` runtime gaps discovered during smoke testing: (a) implemented offline `FormatPrimitive.BITMAP_BF16_FP8` linear weight loading (`_linear_bitmap_bf16.py`, supporting single, `QKVParallelLinear`, `MergedColumnParallelLinear`, `RowParallelLinear`, TP sharding — verified on both `SenseNova-Loop-9B-DFlash2-BitLoom-Diamond` and `Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`), and (b) eliminated a **`5.95 GiB`** `lut5_sel` staging closure/parameter leak after `SenseNovaLoopModel.share_loop_parameters()`, dropping target-only allocated VRAM from `13.02 GiB` to **`7.069 GiB`**.
   - On `1× SM86 (20 GB)`, **`SenseNova-Loop-9B-BitLoom-Gold` + `SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`** boots cleanly in `3.87 s` weight-load time (`8.62 GiB` combined resident weights), leaves **`8.61 GiB` (`61,233` tokens)** GPU KV cache with full CUDA Graphs captured, and achieves **`75.16%` pos-0 acceptance**, **`3.588` mean accepted tokens/step** (`k=7`), and **`85.2–151.4 tok/s`** single-stream decode across Chinese, Python code, reasoning, and JSON prompts.

---

## 2. Exact Footprint & Compression Ledger (BF16 vs Same-Master NVFP4 vs BitLoom Gold + DFlash2 Diamond)

All byte totals are computed directly from safetensors tensor data offsets (excluding header overhead; safetensors disk size differs by `< 0.0003 GiB`).

| Checkpoint / Component | Tensors | Total Disk (`GiB`) | Total Tensors (`GiB`) | VLM w/o MTP (`GiB`) | Pure Text-Only (`GiB`) | Backbone `248L` (`GiB`) | `embed` + `lm_head` (`GiB`) | `visual` (`GiB`) | `mtp.*` (`GiB`) | Control & Norms (`GiB`) | Shrink vs BF16 (w/o MTP / Text) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Master** (`SenseNova-Loop-9B`) | 872 | `17.9921` | `17.9920` | `17.5389` | `16.6895` | `12.8867` | `3.7891` | `0.8494` | `0.4532` | `0.0137` | `1.00×` / `1.00×` |
| **NVFP4 Ref** (`compressed-tensors g=16`) | 1,600 | `8.2767` | `8.2765` | `8.2765` | `7.4272` | `3.6244` (`4.500 bpw`) | `3.7891` (BF16) | `0.8494` | `0.0000`* | `0.0137` | `-52.81%` / `-55.50%` |
| **BitLoom Gold** (`LUT5_sel g=32` + `0-ULP`) | 1,656 | **`8.2030`** | **`8.2028`** | **`7.8557`** | **`7.0063`** | **`4.1331`** (`5.132 bpw`) | **`2.8595`** (`0-ULP`) | `0.8494` | **`0.3472`** (`0-ULP`) | `0.0137` | **`-55.21%` / `-58.02%`** |
| **DFlash2 BF16** (`SenseNova-Loop-9B-DFlash2`) | 81 | `1.8017` | `1.8017` | — | `1.8017` | — | — | — | — | — | `1.00×` |
| **DFlash2 Diamond** (`--all-bitmap-bf16`) | 265 | **`1.4236`** | **`1.4236`** | — | **`1.4236`** | — | — | — | — | — | **`-20.98%` (`1.266×`, `12.13 bpw`)** |
| **Combined Target + DFlash2** | — | `9.6266` | `9.6264` | **`9.2793`** | **`8.4299`** | — | — | — | — | — | BF16 `19.34` / `18.49 GiB` (**OOM 20 GB**) |

*\*`SenseNovaLoopForConditionalGeneration._keys_to_ignore_on_load_unexpected = [r"^mtp\."]` omits `mtp.safetensors` during HF NVFP4 export; even INCLUDING its `0.3472 GiB` 0-ULP `mtp.*` head, `BitLoom Gold` (`8.2028 GiB`) is STILL smaller than `NVFP4` (`8.2765 GiB`), and `-0.4208 GiB` smaller apples-to-apples without MTP.*

---

## 3. Weight Reconstruction SQNR & Full-Vocabulary Offline Accuracy Showdown

### 3.1 Per-Layer Weight Reconstruction Fidelity (`248` Identical Linear Layers, Live CUDA Dequant vs BF16 Master)

| Format | Quantized Linears | Backbone `bpw` | Weighted SQNR (`dB`) | Min-Layer SQNR (`dB`) | Min-SQNR Layer | Max Abs Error | Max-Err Layer |
|---|---:|---:|---:|---:|---|---:|---|
| **BitLoom Gold (`lut5_sel g=32`)** | `248` | `5.1316` | **`27.489`** | **`26.512`** | `layers.29.linear_attn.in_proj_a.weight` | `0.150391` | `layers.10.mlp.down_proj.weight` |
| **NVFP4 (`compressed-tensors g=16`)** | `248` | `4.5000` | `20.469` | `20.431` | `layers.0.linear_attn.in_proj_b.weight` | `0.140625` | `layers.1.linear_attn.out_proj.weight` |
| **Gold Advantage** | Same `248` | `+0.632` | **`+7.020 dB`** | **`+6.081 dB`** | — | — | — |

### 3.2 Full-Vocabulary 3-Way Accuracy (`eval/corpora/builtin_multi_domain.json`, `raw`, `max_seq_len=1024`, `4,821` Tokens, 56-Step Loop)

Evaluated via `bench/bench_v2_matrix_accuracy.py --model sensenova-loop-9b` streaming the real packed checkpoints through live CUDA `lut5_sel_gemm` + `bitmap_bf16_gemm` and `break_fp4_bytes` / `ref_nvfp4_quant` against the exact cached BF16 teacher (`corpus_sha256: e3078916...`):

| Format | VLM w/o MTP (`GiB`) | Text-Only (`GiB`) | PPL | ΔPPL vs BF16 | KL Mean | KL P95 | Top-1 Match | KL Ratio vs Gold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Teacher** | `17.539` | `16.690` | `5.0143` | `0.0000` | `0.000000` | `0.000000` | `100.00%` | — |
| **BitLoom Gold (CUDA `lut5_sel` + `bitmap_bf16`)** | **`7.856`** | **`7.006`** | `5.1813` | `+0.1670` | **`0.072044`** | **`0.170671`** | **`93.03%`** | **`1.00×`** |
| **NVFP4 W4A16** (same master) | `8.277` | `7.427` | `4.9448` | `-0.0695` | `0.178761` | `0.554171` | `88.86%` (`-4.17 pp`) | **`2.481×` worse** (`3.247×` P95) |
| **NVFP4 W4A4** (same master) | `8.277` | `7.427` | `4.8269` | `-0.1874` | `0.247378` | `0.847761` | `86.39%` (`-6.64 pp`) | **`3.434×` worse** (`4.967×` P95) |

### 3.3 Per-Domain Breakdown (`BitLoom Gold` vs `NVFP4 W4A16`)

| Domain | Tokens | BF16 PPL | Gold PPL | Gold KL Mean | Gold KL P95 | Gold Top-1 | NVFP4 W4A16 KL Mean | NVFP4 W4A16 Top-1 | Gold Top-1 Lead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `python_code` | 1,685 | `1.8706` | `1.8839` | **`0.012621`** | **`0.063882`** | **`97.15%`** | `0.034274` (`2.72×`) | `95.85%` | `+1.30 pp` |
| `math_reasoning` | 1,271 | `3.6491` | `3.6925` | **`0.038806`** | **`0.124346`** | **`93.86%`** | `0.084181` (`2.17×`) | `91.50%` | `+2.36 pp` |
| `json_tool_call` | 1,020 | `7.7455` | `8.8076` | **`0.224634`** | **`0.921901`** | **`88.14%`** | `0.529326` (`2.36×`) | `83.14%` | `+5.00 pp` |
| `tech_zh` | 550 | `34.4365` | `34.1517` | **`0.065034`** | **`0.191320`** | **`89.27%`** | `0.215201` (`3.31×`) | `76.73%` | **`+12.54 pp`** |
| `tech_en` | 295 | `33.7162` | `34.2323` | **`0.040140`** | **`0.120444`** | **`89.83%`** | `0.131480` (`3.28×`) | `80.00%` | **`+9.83 pp`** |

---

## 4. `vllm-plugin` Fixes & `1× SM86 (20 GB)` Live Serving Smoke Verification

### 4.1 Runtime Fixes Landed in `packages/vllm-plugin`
1. **Offline `bitmap_bf16` Linear Weight Loader** (`packages/vllm-plugin/src/bitloom_vllm/_linear_bitmap_bf16.py`, wired in `linear.py` & `_linear_packing.py`):
   - Registers offline `nn.Parameter` placeholders (`sign_mant`, `exp_bitmap`, `exp_dict`, `escape_exps`, `block_escape_offsets`) for `FormatPrimitive.BITMAP_BF16_FP8` (`logical_bits=16`), merges `QKVParallelLinear` (`q`/`k`/`v`) and `MergedColumnParallelLinear` (`gate`/`up`) into a single contiguous `BitmapBf16GpuWeight` with shifted `block_escape_offsets` for one-kernel fused `bitmap_bf16_gemm`, and supports TP row/K-slicing.
   - Verified end-to-end on both `SenseNova-Loop-9B-DFlash2-BitLoom-Diamond` (live vLLM server) and `Qwen4-35B-A3B-Dflash2-BitLoom-Diamond` (real CUDA safetensors load + fused GEMM).
2. **`5.95 GiB` `lut5_sel` Staging Leak Elimination** (`_linear_lut5.py:cleanup_offline_lut5_parameters`, defensively mirrored in `weight_loader.py`, `_weight_loader_qat.py`, `_linear_embedding.py`):
   - Placeholder `nn.Parameter.weight_loader` closures captured `OfflineLut5LoadState` -> `_Lut5SlotStaging` -> GPU tensors; explicitly clearing `slot` tensor fields, `state.slots`, `param.weight_loader`, and `param.data` immediately reclaimed **`5.9512 GiB`** after `SenseNovaLoopModel.share_loop_parameters()` (target-only allocated VRAM: `13.0200 GiB` → **`7.0688 GiB`**).

### 4.2 Single-Card `1× SM86 (20 GB)` Live Serving Smoke Results
- **Command:** `vllm serve SenseNova-Loop-9B-BitLoom-Gold --quantization bitloom --trust-remote-code --max-model-len 32768 --max-num-seqs 64 --speculative-config '{"method":"dflash","model":"SenseNova-Loop-9B-DFlash2-BitLoom-Diamond","num_speculative_tokens":7}'` (`VLLM_BITLOOM_AUTO_KV=fill`).
- **Memory & KV Budget (`1× SM86 20 GB`, `19.58 GiB` total):**
  - Combined Target (`BitLoom Gold`, `266` `BitLoomLinearMethod` + `2` `BitLoomEmbeddingMethod`) + Draft (`DFlash2 Diamond`, `31` `BitLoomLinearMethod` + `2` `BitLoomEmbeddingMethod`) load: **`8.62 GiB` in `3.87 s`**.
  - Available GPU KV cache: **`8.61 GiB` (`61,233` tokens, `1.87×` concurrency at `32K` context)** with full target + DFlash2 CUDA Graphs (`1.46 GiB`) captured.
- **Measured `DFlash2 Diamond` Speculative Acceptance (`k=7`, `306` drafts / `2,142` draft tokens):**
  - Accepted draft tokens: **`792 / 2,142` (`36.97%` token-level acceptance across all 7 slots)**
  - Position-0 acceptance (`α₀`): **`75.16%`** (`pos0..6`: `75.16%`, `58.17%`, `42.81%`, `31.37%`, `22.55%`, `16.01%`, `12.75%`)
  - **Mean accepted length:** **`3.588` tokens/step** (`1 + 792/306`)
- **Single-Stream Prompt Smoke Runs (`temperature=0.0`, `max_tokens=384`):**
  - `zh_explain` (Chinese KV Cache explanation): `243` tok in `2.85 s` (**`85.21 tok/s`**, `finish=stop`, accurate concise Chinese answer)
  - `python_code` (`merge_intervals` implementation): `384` tok in `3.12 s` (**`123.26 tok/s`**, clean structured reasoning + typed Python code)
  - `zh_reasoning` (pipe filling algebra): `384` tok in `2.54 s` (**`151.42 tok/s`**, clean step-by-step derivation)
  - `en_json` (strict JSON output): `85` tok in `0.84 s` (**`100.88 tok/s`**, `finish=stop`, valid raw JSON)
- **Post-Test Cleanup:** Temporary smoke container removed; both `SM86 (20 GB)` GPUs confirmed back at `1 MiB / 0%`.
