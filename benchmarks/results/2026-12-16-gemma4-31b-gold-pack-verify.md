# Gemma 4 31B-it Family: Versionless BitLoom Gold + Assistant BitLoom Diamond Pack, 0-ULP Verification & `2× SM86 (2×20 GB)` E2E Smoke

**Date:** 2026-12-16  
**Scope:** End-to-end production packaging from official BF16 masters (`google/gemma-4-31B-it` & `google/gemma-4-31B-it-assistant`), full 0-ULP GPU bit-exactness verification, passthrough byte-identity verification, `2× SM86 (2×20 GB, TP=2)` live vLLM serving smoke + 8-item deterministic multimodal VQA regression, and SMR release archive with `SHA256SUMS`.  
**Release Repos & Runtime:** `kuohao/gemma-4-31B-it-BitLoom-Gold`, `kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond`, unified container `bitloom/vllm-bitloom:v0.35.0` (`vllm 0.35.0`).  
**Raw Data Archive:** [`benchmarks/data/2026-12-16-gemma4-31b-gold-pack.json`](../data/2026-12-16-gemma4-31b-gold-pack.json)

---

## 1. Executive Verdict

1. **Smaller Than 4-bit NVFP4 With `27.427 dB` Backbone SQNR and 0-ULP Tied Throat:**
   - `gemma-4-31B-it-BitLoom-Gold` (`Selectable E4M3 LUT5 g=32, NO_SINQ` + `0-ULP bitmap_bf16` throat + native BF16 Vision Tower) packs the `58.251 GiB` BF16 master into **`20.551 GiB`** GPU-resident weights (`2.834×` shrink, `-64.7%`).
   - Compared against `RedHatAI/gemma-4-31B-it-NVFP4` (`21.70 GiB`), **BitLoom Gold is `-1.15 GiB` (`-5.3%`) smaller** while keeping the `embed_tokens` / tied `lm_head` throat at **0-ULP lossless** (`1.987 GiB` vs `2.625 GiB` BF16, `-0.638 GiB` lossless savings) and delivering **`27.427 dB`** weighted SQNR across all `410` text-backbone linear layers (lowest layer **`26.937 dB`**).
2. **100% 0-ULP Bit-Exact Verification (`Gold` Throat + `Assistant Diamond`):**
   - `gemma-4-31B-it-BitLoom-Gold`: `model.language_model.embed_tokens.weight` (`[262144, 5376]`) verified via GPU `unpack_bitmap_bf16_from_gpu` to **`max_abs_err == 0.0`** (`uint16` bit-identical); all **`777/777`** passthrough tensors (`vision_tower`, `embed_vision`, norms, `layer_scalar`) verified byte-identical.
   - `gemma-4-31B-it-assistant-BitLoom-Diamond` (`--all-bitmap-bf16`): shrinks `0.875 GiB` BF16 to **`0.666 GiB`** (`1.312×` shrink, `12.192 bpw`). All **`23/23`** `bitmap_bf16` tensors (`embed_tokens`, `pre_projection`, `post_projection`, 4 layers × 5 projections) verified **`max_abs_err == 0.0`** (`uint16` bit-identical), and all **`25/25`** passthrough 1D tensors are byte-identical.
3. **Direct `2× SM86 (2×20 GB, TP=2)` Live Serving (`4/4` Text + `8/8` VQA PASS at `90–127 tok/s`):**
   - Boots cleanly in **`5.18 s`** (`3.44 s` target + `0.01 s` draft weights; `11.55 / 11.56 GiB` per card; `9 s` CUDA Graph capture at `0.80 GiB`/card) with **`40,881` GPU KV cache tokens** (`1.25×` concurrency at `32,768` context; up to `55,808` max feasible context).
   - Passes **`4/4`** text smoke prompts (`90.3–113.3 tok/s`) and **`8/8 (100%)`** deterministic multimodal VQA regression tests (`119.5–127.1 tok/s`; `1024×1024` sustained `192`-tok decode **`112.78 tok/s`**, `TPOT 8.87 ms`).
   - Paired `MTP=2` (`Assistant Diamond`) achieves **`72.33%`** text token acceptance (`2.447` tok/step) and **`83.71%`** combined Text+VQA token acceptance (`pos-0: 89.09%`, `pos-1: 78.33%`, **`2.674`** mean accepted tokens/step).

---

## 2. Routing Audit & Exact Footprint Ledger

Dry-run routing audit confirmed `bitloom pack-gold` handles Dense-only `Gemma4ForConditionalGeneration` (`enable_moe_block=False`, `audio_config=None`, `vision_config` 27L, `tie_word_embeddings=True`) with zero routing leaks:

- **410 Dense Text Linear Layers (`lut5_sel g=32, NO_SINQ`):** `180` MLP (`60 × {gate,up,down}_proj`) + `230` Attention (`60 q_proj + 60 k_proj + 50 v_proj + 60 o_proj`; 10 full-attention layers use `attention_k_eq_v=True`).
- **1 Throat Layer (`0-ULP bitmap_bf16 k_group=256`):** `model.language_model.embed_tokens.weight` (`[262144, 5376]`, tied `lm_head`).
- **777 Passthrough Tensors (Native BF16):** `191` 2D vision weights (`vision_tower` + `embed_vision`), `1` 3D `position_embedding_table`, and `585` 1D norms / `layer_scalar` / `std_*`.

| Checkpoint / Component | Tensors | Safetensors Disk (`GiB`) | GPU-Resident (`GiB`) | Backbone `bpw` | Effective Packed `bpw` | Shrink vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Master** (`google/gemma-4-31B-it`) | 1,188 | `58.2508` | `58.2506` | `16.000` | `16.000` | `1.000×` |
| **NVFP4 Ref** (`RedHatAI/gemma-4-31B-it-NVFP4`) | — | `21.70` | `21.70` | `~4.50` | — | `2.684×` |
| **BitLoom Gold** (`gemma-4-31B-it-BitLoom-Gold`) | 2,422 | **`20.5515`** | **`20.5512`** | **`5.1296`** | **`5.4502`** | **`2.8344×`** (`-1.15 GiB` vs NVFP4) |
| **Assistant BF16** (`google/gemma-4-31B-it-assistant`) | 48 | `0.8745` | `0.8745` | `16.000` | `16.000` | `1.000×` |
| **Assistant Diamond** (`--all-bitmap-bf16`) | 140 | **`0.6664`** | **`0.6664`** | — | **`12.1922`** | **`1.3123×`** (100% 0-ULP) |

---

## 3. Weight Reconstruction SQNR & 0-ULP Proof

| Layer Group | Count | Params | Packed Size (`GiB`) | `bpw` | Weighted SQNR (`dB`) | Min SQNR (`dB`) | Min-SQNR Layer |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dense MLP (`lut5_sel g=32`)** | `180` | `20,808,990,720` | `12.4261` | `5.1295` | **`27.431`** | `27.116` | `layers.0.mlp.down_proj.weight` |
| **Dense Attention (`lut5_sel g=32`)** | `230` | `8,477,736,960` | `5.0630` | `5.1300` | **`27.417`** | `26.937` | `layers.28.self_attn.v_proj.weight` |
| **All Backbone `lut5_sel` Total** | **`410`** | **`29,286,727,680`** | **`17.4891`** | **`5.1296`** | **`27.427`** | **`26.937`** | Max: `27.590 dB` (`layers.52.self_attn.v_proj.weight`) |
| **Gold Throat (`bitmap_bf16`)** | `1` | `1,409,286,144` | `1.9873` | `12.1128` | **`∞` (`0-ULP`)** | **`∞`** | `max_abs_err == 0.0`, `uint16` bit-exact |
| **Assistant Diamond (`bitmap_bf16`)** | `23` | `469,499,904` | `0.6664` | `12.1922` | **`∞` (`0-ULP`)** | **`∞`** | `23/23` `max_abs_err == 0.0`, `25/25` PT exact |

---

## 4. `2× SM86 (2×20 GB, TP=2)` Live Serving & Multimodal VQA Smoke

- **Command:** `bitloom/vllm-bitloom:v0.35.0 serve /models/active --quantization bitloom --tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 32 --limit-mm-per-prompt '{"image":16}' --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --speculative-config '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}'` (`VLLM_BITLOOM_AUTO_KV=fill`).
- **Startup & Memory Ledger:** Target weights `3.44 s`, Assistant Diamond `0.01 s`, total model load **`5.18 s`** (`11.55 GiB` TP0 / `11.56 GiB` TP1 = `23.11 GiB` dual-GPU total), CUDA Graph capture `9 s` (`0.80 GiB`/card), post-graph GPU KV cache **`40,881` tokens** (`1.25×` @ `32K`; `18,711 MiB / 20,480 MiB` steady VRAM per card).

### 4.1 Text Smoke (`4/4 PASS`, `temperature=0.0`)

| Prompt ID | Pass | Completion Tokens | Elapsed (`s`) | Decode (`tok/s`) | Finish Reason |
|---|:---:|---:|---:|---:|:---:|
| `zh_explain` (Chinese KV Cache) | PASS | 111 | `1.229` | **`90.31`** | `stop` |
| `en_explain` (English quantization) | PASS | 155 | `1.675` | **`92.56`** | `stop` |
| `python_code` (`merge_intervals`) | PASS | 194 | `1.712` | **`113.30`** | `stop` |
| `strict_json` (Raw JSON schema) | PASS | 44 | `0.450` | **`97.67`** | `stop` |

### 4.2 Deterministic Multimodal VQA Regression (`8/8 PASS`, `100%`)

| # | Sample ID | Pass | Prompt Tok | Out Tok | TTFT (`ms`) | Decode (`tok/s`) | Sample MTP `α` |
|---:|---|:---:|---:|---:|---:|---:|---:|
| 1 | `ocr_receipt` | PASS | 329 | 46 | `398.4` | **`126.9`** | `1.0000` |
| 2 | `ocr_code_traceback` | PASS | 321 | 35 | `390.7` | **`119.5`** | `0.9583` |
| 3 | `chart_bar_math` | PASS | 409 | 79 | `441.1` | **`127.1`** | `1.0000` |
| 4 | `chart_line_trend` | PASS | 387 | 63 | `433.3` | **`125.0`** | `1.0000` |
| 5 | `spatial_geometry` | PASS | 371 | 65 | `406.2` | **`123.4`** | `1.0000` |
| 6 | `multi_image_diff` | PASS | 629 | 74 | `1156.3` | **`120.2`** | `0.9800` |
| 7 | `vision_thinking_tool` | PASS | 427 | 176 | `478.5` | **`124.6`** | `0.9426` |
| 8 | `highres_1024_detail` | PASS | 355 | 46 | `417.6` | **`126.6`** | `1.0000` |
| — | `1024×1024 sustained 192t` | PASS | — | 192 | `91.9` | **`112.78`** | `0.8174` (`2.635` tok/step) |

- **MTP=2 Speculative Acceptance (`/metrics`):**
  - Text-only (`206` drafts / `412` draft tokens): **`72.33%`** (`pos-0: 79.13%`, `pos-1: 65.53%`), **`2.447`** mean accepted tokens/step.
  - Combined Text + VQA (`623` drafts / `1,246` draft tokens): **`83.71%`** (`pos-0: 89.09%`, `pos-1: 78.33%`), **`2.674`** mean accepted tokens/step.

---

## 5. Release Archive & Post-Test Cleanup

- Both versionless release directories (including `README.md` Model Cards and `SHA256SUMS`) archived to the internal release storage and verified `sha256sum -c SHA256SUMS` 100% PASS:
  - `gemma-4-31B-it-BitLoom-Gold` (`16/16` files OK)
  - `gemma-4-31B-it-assistant-BitLoom-Diamond` (`9/9` files OK)
- Local NVMe staging cache cleaned after archive verification; smoke container removed and both `RTX 3080 20GB` GPUs confirmed back at `1 MiB / 0%`.
