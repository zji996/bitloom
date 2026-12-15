# DeepSeek-V4.1-Flash-1017 — BitLoom Gold v2 0-ULP Lossless Capacity Inventory

> **Date**: 2026-12-14 · **Scope**: **Capacity-Only Audit (Zero Performance Claims)**  
> **Format**: BitLoom Format v2 (`format_version="0.2"`, `gold_version="2.0"`, `recipe="deepseek-v41-lossless"`, `lossless_transcode=true`, `zero_double_quant=true`)

---

## 1. Zero Double-Quantization Principle in Action

`DeepSeek-V4.1-Flash-1017` (`763.06B` total parameters across `566.45B` GPU-resident weights and `196.61B` host-offloaded Engram tables) is released officially in **4-bit MXFP4 QAT + FP8 E4M3 + BF16**.

Under BitLoom Gold Principle #1 (**Never Double-Quantize ≤4-bit**), BitLoom assigns **`0` lossy `escape_int7_v2` layers** and applies three strictly **0-ULP bit-exact lossless** transcoders:

1. **`qat_mxfp4_v2`** (`47,232` MoE & MTP experts, `557.17B` params) — Top-7 UE8M0 block-scale dictionary encoding (`4.0939 bpw`), eliminating Blackwell-only MXFP4 lock-in and enabling universal single-pass `WxA16` fused decoding across `SM80 / SM86 / SM89 / SM90 / SM120`.
2. **`bitmap_fp8`** (`355` GPU attention/shared-expert layers + `2` giant host Engram embedding tables) — 0-ULP lossless FP8 E4M3 exponent-bitmap compression (`7.2537 bpw` GPU / `7.5677 bpw` Engram).
3. **`bitmap_bf16_v2`** (`135` BF16 throat layers: embeddings, LM head, vision tower, aligner) — 0-ULP lossless BF16 exponent-bitmap + 2-tier dictionary compression (`10.9818 bpw`, `1.457×` shrink).

---

## 2. Exact Measured Byte-Level Capacity Breakdown

All numbers below are exact tensor-byte measurements from `pack_manifest.json` (`474` output safetensors shards, `481/481` `SHA256SUMS` verified `OK`):

| Partition / Primitive | Layers / Tensors | Parameters | Official QAT Source | **BitLoom Gold v2 (0-ULP)** | Effective bpw | Pure Lossless Savings | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qat_mxfp4_v2`** *(MoE + MTP Experts)* | `47,232` | `557.17B` | `296.00 GB` (`275.67 GiB`) | **`285.13 GB` (`265.55 GiB`)** | **`4.0939 bpw`** | `-10.87 GB` (`-3.67%`) | `1.038×` |
| **`bitmap_fp8`** *(GPU Attn + Shared)* | `355` | `7.40B` | `7.41 GB` (`6.90 GiB`) | **`6.71 GB` (`6.25 GiB`)** | **`7.2537 bpw`** | `-0.70 GB` (`-9.42%`) | `1.104×` |
| **`bitmap_bf16_v2`** *(Throat / Vision)* | `135` | `1.88B` | `3.75 GB` (`3.49 GiB`) | **`2.57 GB` (`2.40 GiB`)** | **`10.9818 bpw`** | `-1.18 GB` (`-31.36%`) | `1.457×` |
| **Passthrough** *(Norm / Router / `hc_*`)* | `772` | — | `0.37 GB` (`0.35 GiB`) | `0.37 GB` (`0.35 GiB`) | Native | `0.00 GB` | `1.000×` |
| **Subtotal: GPU-Resident** | **`48,494`** | **`566.45B`** | **`307.53 GB` (`286.41 GiB`)** | **`294.79 GB` (`274.55 GiB`)** | **0-ULP** | **`-12.74 GB` (`-11.87 GiB` / `-4.14%`)** | **`1.043×`** |
| **`bitmap_fp8`** *(Host Engram `L1` + `L14`)* | `2` *(386 chunks)* | `196.61B` | `202.76 GB` (`188.83 GiB`) | **`185.99 GB` (`173.22 GiB`)** | **`7.5677 bpw`** | **`-16.77 GB` (`-15.62 GiB` / `-8.27%`)** | **`1.090×`** |
| **Grand Total (`0` Lossy Layers)** | **`48,496` units (`474` shards)** | **`763.06B`** | **`510.29 GB` (`475.24 GiB`)** | **`480.77 GB` (`447.76 GiB`)** | **100% 0-ULP** | **`-29.51 GB` (`-27.48 GiB` / `-5.78%`)** | **`1.061×`** |

*(Total on-disk safetensors file footprint including headers: `480.80 GB` / `447.78 GiB`; total archive including JSON manifests/tokenizer: `480.86 GB` / `447.83 GiB` vs `510.30 GB` / `475.25 GiB` official safetensors.)*

---

## 3. Key Takeaways

1. **Zero Accuracy Risk**: `packed_escape_int7_layers = 0` — every single weight bit across all `763.06B` parameters reconstructs with **0-ULP bit-exact identity** to the official QAT release.
2. **Double Benefit on Giant Host Engram Tables**: Losslessly shrinking the two `98.3B`-param FP8 Engram tables by **`-16.77 GB` (`-8.27%`)** directly lowers Host RAM / Optane footprint under BitLoom's RAM→Optane tiered Engram offload architecture.
3. **Pure CPU Streaming Pack**: Packed end-to-end with `--resume` streaming directly on CPU (`peak_gpu_memory_mib = 0`), requiring zero GPU memory during offline conversion.
