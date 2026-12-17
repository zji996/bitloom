# DeepSeek-V4.1-Flash-1214 — BitLoom Diamond 100% 0-ULP Lossless Capacity Inventory

> **Date**: 2026-12-17 · **Scope**: **Capacity & 0-ULP Bit-Exactness Audit (Zero Performance Claims)**  
> **Source**: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`48` safetensors shards, `96,085` tensors, `config.json` byte-identical to `1017`)  
> **Format**: BitLoom Diamond (`format_version="0.2"`, `gold_version="2.0"`, `recipe="deepseek-v41-lossless"`, `lossless_transcode=true`, `zero_double_quant=true`)

---

## 1. Zero Double-Quantization Principle in Action

`DeepSeek-V4.1-Flash-1214` (`763.06B` total parameters across `566.45B` GPU-resident weights and `196.61B` host-offloaded Engram tables) is released officially in **4-bit MXFP4 QAT + FP8 E4M3 + BF16**.

Under BitLoom Principle #1 (**Never Double-Quantize ≤4-bit**), BitLoom Diamond assigns **`0` lossy layers** (`packed_escape_int7_layers = 0`) and applies three strictly **0-ULP bit-exact lossless** transcoders:

1. **`qat_mxfp4_v2`** (`47,232` MoE & MTP experts, `557.17B` params) — Top-7 UE8M0 block-scale dictionary encoding (`4.0939 bpw`), eliminating Blackwell-only MXFP4 lock-in and enabling universal single-pass `WxA16` fused decoding across `SM80 / SM86 / SM89 / SM90 / SM120`.
2. **`bitmap_fp8`** (`355` GPU attention/shared-expert layers + `2` giant host Engram embedding tables across `386` chunks) — 0-ULP lossless FP8 E4M3 exponent-bitmap compression (`7.2617 bpw` GPU / `7.5677 bpw` Engram).
3. **`bitmap_bf16_v2`** (`135` BF16 throat layers: embeddings, LM head, vision tower, aligner) — 0-ULP lossless BF16 exponent-bitmap + 2-tier dictionary compression (`10.9831 bpw`, `1.457×` shrink).

---

## 2. Exact Measured Byte-Level Capacity Breakdown

All numbers below are exact tensor-byte measurements from `pack_manifest.json` (`474` output safetensors shards = `88` GPU-resident + `386` host-offloaded Engram shards, `481/481` `SHA256SUMS` verified `OK`, machine-readable summary in [`2026-12-17-deepseek-v41-flash-1214-diamond-inventory.json`](../data/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.json)):

| Partition / Primitive | Layers / Tensors | Parameters | Official QAT Source | **BitLoom Diamond (100% 0-ULP)** | Effective bpw | Pure Lossless Savings | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qat_mxfp4_v2`** *(MoE + MTP Experts)* | `47,232` | `557.17B` | `296.00 GB` (`275.67 GiB`) | **`285.13 GB` (`265.55 GiB`)** | **`4.0939 bpw`** | `-10.87 GB` (`-3.67%`) | `1.038×` |
| **`bitmap_fp8`** *(GPU Attn + Shared)* | `355` | `7.40B` | `7.41 GB` (`6.90 GiB`) | **`6.72 GB` (`6.26 GiB`)** | **`7.2617 bpw`** | `-0.69 GB` (`-9.32%`) | `1.103×` |
| **`bitmap_bf16_v2`** *(Throat / Vision)* | `135` | `1.88B` | `3.75 GB` (`3.49 GiB`) | **`2.57 GB` (`2.40 GiB`)** | **`10.9831 bpw`** | `-1.18 GB` (`-31.36%`) | `1.457×` |
| **Passthrough** *(Norm / Router / `hc_*`)* | `772` | — | `0.37 GB` (`0.35 GiB`) | `0.37 GB` (`0.35 GiB`) | Native | `0.00 GB` | `1.000×` |
| **Subtotal: GPU-Resident** | **`48,494`** *(88 shards)* | **`566.45B`** | **`307.53 GB` (`286.41 GiB`)** | **`294.79 GB` (`274.55 GiB`)** | **0-ULP** | **`-12.74 GB` (`-11.86 GiB` / `-4.14%`)** | **`1.043×`** |
| **`bitmap_fp8`** *(Host Engram `L1` + `L14`)* | `2` *(386 chunks)* | `196.61B` | `202.76 GB` (`188.83 GiB`) | **`185.99 GB` (`173.22 GiB`)** | **`7.5677 bpw`** | **`-16.77 GB` (`-15.62 GiB` / `-8.27%`)** | **`1.090×`** |
| **Grand Total (`0` Lossy Layers)** | **`48,496` units (`474` shards)** | **`763.06B`** | **`510.29 GB` (`475.24 GiB`)** | **`480.78 GB` (`447.76 GiB`)** | **100% 0-ULP** | **`-29.50 GB` (`-27.48 GiB` / `-5.78%`)** | **`1.061×`** |

*(Total on-disk safetensors file footprint including headers: `480.81 GB` / `447.79 GiB` vs `510.30 GB` / `475.25 GiB` official safetensors.)*

---

## 3. Verification & Key Takeaways

1. **Zero Accuracy Risk (`37/37` Cross-Primitive 0-ULP Bit-Exact Roundtrip PASS)**: `packed_escape_int7_layers = 0`. Cross-primitive roundtrip spot-checks against the official `1214` safetensors (`qat_mxfp4_v2` `9/9`, `bitmap_fp8` GPU `7/7`, `bitmap_fp8` Engram `L1`/`L14` chunks `6/6`, `bitmap_bf16_v2` including `embed`/`head` `8/8`, `passthrough` `7/7`) reconstructed every bit identically (`0` bit mismatches).
2. **Full Archive Integrity (`481/481` `SHA256SUMS` OK)**: All `474` output safetensors shards plus `7` JSON manifests/configs/tokenizer files passed `sha256sum -c SHA256SUMS` with zero errors.
3. **Pure CPU Streaming Pack**: Packed end-to-end with `--resume` streaming directly on CPU (`peak_gpu_memory_mib = 0`), requiring zero GPU memory during offline conversion.
4. **Double Benefit on Giant Host Engram Tables**: Losslessly shrinking the two `98.3B`-param FP8 Engram tables (`L1` + `L14`) by **`-16.77 GB` (`-15.62 GiB` / `-8.27%`)** directly lowers Host RAM / Optane footprint under BitLoom's RAM→Optane tiered Engram offload architecture.
