# BitLoom Bronze (`escape_int3`) — Gate 2 Fused CUDA Kernel Prototype & Real-GPU Validation

> **Date**: 2026-12-14 · **Status**: **Gate 2 PASS** — 44/44 CUDA kernel entry points verified **0B/0B register spill** across `sm_80 / sm_86 / sm_89 / sm_120`, full numerical parity (`M ∈ {1..256}`, `K ∈ {256..9216}`, `k_group ∈ {64, 128, 256}`, `ER ∈ {0%, 16%, 100%}`, SINQ `input_scale`, FP8 register decode), real SM86 microbenchmarks, and real-GPU full-vocab `Qwen3.5-4B` accuracy proof completed.

---

## 1. Kernel Architecture & Physical Layout

BitLoom Bronze (`escape_int3`) implements the Gate 1 frozen **Scheme A 3-Word SWAR + B1 3/4/5/6-bit FP8-E4M3 Tail** primitive as a standalone single-path `WxA16` (BF16 Tensor Core / FP32 accumulation, zero HBM intermediate writeback, zero Hadamard rotation) CUDA extension under `packages/kernels/csrc/escape_int3/`:

- **Scheme A 3-Word SWAR Main Plane (`3.00 bpw`)**: Packs 32 weights into `3 × uint32` (`96 bits`), bit-for-bit identical to the Gate 1 algebraic specification (`{-3, -2, -1, 0, +1, +2, +3}` inner values, `-4` sentinel). Unpacks 32 weights to 4 biased 8-nibble `uint32` words (`u ^ 4 ∈ [0..7]`) in **13 PTX instructions** via fused `lop3.b32 (0xF2)`, absorbing the magic-bias XOR and reducing SWAR escape detection (`nibble == 0`) to 4 PTX instructions with fused pair-`popc`.
- **Nested B1 Tail Stream (`w ∈ {3, 4, 5, 6}`, 2-Instruction LUT-Free ALU Isomorphism)**:
  - Reuses Format v2 `HierarchicalOffsets` (`64 blocks/page`, `uint32 page_bases` + `uint16 (mode << 14) | local_byte_offset`, max local offset `63 × 192 = 12,096 <= 16,383`, strictly overflow-free; `pad4(L)` 4-byte zero guard).
  - B1 positive tail codebook `{4..15, 16..30 (step 2), 32..60 (step 4), 64..88 (step 8)}` satisfies an exact 2-instruction ALU isomorphism for both FP8-E4M3 (`fp8 = (neg << 7) | (0x48 + j + min(j, 4))`) and 0-ULP IEEE-754 FP32/BF16 (`f32_bits = (neg << 31) | (0x3C000000 + (fp8_mag << 20))`, lower 20 bits strictly zero).
  - Hot BF16/FP32 loop uses a single 5-PTX predicated patch macro (`BITLOOM_PATCH_ESC3_B1`, sentinel `0xC0800000`) with zero mode branching across all 4 tail widths.
  - Optional FP8 register-unpack path (`escape_int3_dequant_fp8`) verifies bit-exact `prmt.b32` main-plane decode (`6.25 PTX/8w`) + zero-LUT B1 ALU tail patching.
- **First-Class `k_group = 256` & Compact `k_group = 64` Fast Paths**: Dedicated `cp.async.cg` decode (`M = 1`) and zero-transpose `mma.sync.m16n8k16` Tensor Core (`M >= 2`, `M_TILES ∈ {1, 2, 3, 4}`) kernels for both `k_group = 256` (`24 uint32 / block`) and `k_group = 64` (`6 uint32 / block`, 32-lane warp prefetch for narrow-`K` MoE `K = 704`), plus a general fallback kernel for arbitrary `M, N, K` and `k_group % 32 == 0`.
- **Zero-Unpack `TP = 2 / 4` Slicing**: Both N-parallel (row) and K-parallel (K-block aligned) slicing operate directly on packed byte buffers without decoding.

---

## 2. Multi-Generation `ptxas -v` Zero-Spill Audit

Compiled `packages/kernels/csrc/escape_int3/escape_int3_cuda.cu` with CUDA `13.2` (`-O3 -std=c++20 -Xptxas=-v`) across all four target generations:

| Architecture | Audited Kernels | Register Range | Max Spill Stores | Max Spill Loads | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`sm_80`** | `44` | `18 .. 128` | **`0 B`** | **`0 B`** | **PASS** |
| **`sm_86`** | `44` | `18 .. 128` | **`0 B`** | **`0 B`** | **PASS** |
| **`sm_89`** | `44` | `18 .. 128` | **`0 B`** | **`0 B`** | **PASS** |
| **`sm_120`** | `44` | `16 .. 168` | **`0 B`** | **`0 B`** | **PASS** |

---

## 3. SM86 Real-GPU Microbenchmark (`cuBLAS BF16` vs `Gold v2` vs `Silver` vs `Bronze`)

**Protocol**: Single `SM86 20 GiB GPU (760 GB/s)`, CUDA event median over `100` iterations (`20` warmup) with a `64 MiB` L2 cache flush before every timed call. Effective bandwidth counts total weight + activation + output bytes transferred (`(W_bytes + X_bytes + Y_bytes) / latency`).

### 3.1 `2560 × 9216` (`4B MLP down_proj`)

| `M` | cuBLAS BF16 (`16.0 bpw`) | Gold v2 (`4.97 bpw`) | Silver (`4.41 bpw`) | **Bronze 3.65 (`3.68 bpw`)** | **Bronze 3.80 (`3.83 bpw`)** | Bronze 3.65 BW | Bronze 3.65 vs cuBLAS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `82.9 µs` | `45.2 µs` (`1.83×`) | `44.0 µs` (`1.88×`) | **`46.1 µs`** | `47.1 µs` | `235.8 GB/s` | **`1.80×`** |
| **`8`** | `84.0 µs` | `60.4 µs` (`1.39×`) | `59.4 µs` (`1.41×`) | **`70.7 µs`** | `70.7 µs` | `156.1 GB/s` | **`1.19×`** |
| **`24`** | `82.9 µs` | `89.1 µs` (`0.93×`) | `85.0 µs` (`0.98×`) | **`92.2 µs`** | `93.2 µs` | `123.8 GB/s` | `0.90×` |
| **`64`** | `87.0 µs` | `170.0 µs` (`0.51×`) | `165.7 µs` (`0.53×`) | **`197.6 µs`** | `195.6 µs` | `62.5 GB/s` | `0.44×` |
| **`128`** | `94.2 µs` | `345.5 µs` (`0.27×`) | `342.0 µs` (`0.28×`) | **`320.5 µs`** (`1.08×` vs Gold) | `321.5 µs` | `43.2 GB/s` | `0.29×` |

### 3.2 `4096 × 14336` (`8B MLP down_proj`)

| `M` | cuBLAS BF16 (`16.0 bpw`) | Gold v2 (`4.97 bpw`) | Silver (`4.41 bpw`) | **Bronze 3.65 (`3.68 bpw`)** | **Bronze 3.80 (`3.83 bpw`)** | Bronze 3.65 BW | Bronze 3.65 vs cuBLAS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `182.3 µs` | `94.3 µs` (`1.93×`) | `92.2 µs` (`1.98×`) | **`97.3 µs`** | `98.3 µs` | **`277.8 GB/s`** | **`1.87×`** |
| **`8`** | `177.2 µs` | `117.8 µs` (`1.50×`) | `105.5 µs` (`1.68×`) | **`118.8 µs`** | `118.8 µs` | `229.7 GB/s` | **`1.49×`** |
| **`24`** | `176.1 µs` | `166.9 µs` (`1.06×`) | `159.7 µs` (`1.10×`) | **`157.7 µs`** (**beats all**) | `160.8 µs` | `176.7 GB/s` | **`1.12×`** |
| **`64`** | `177.2 µs` | `454.7 µs` (`0.39×`) | `438.3 µs` (`0.40×`) | **`360.4 µs`** (**`1.26×` vs Gold**) | `360.4 µs` | `81.4 GB/s` | `0.49×` |
| **`128`** | `192.5 µs` | `939.0 µs` (`0.21×`) | `887.8 µs` (`0.22×`) | **`725.0 µs`** (**`1.30×` vs Gold**) | `734.2 µs` | `43.7 GB/s` | `0.27×` |

### 3.3 `2816 × 704` (`MoE narrow-K down_proj`, `k_group = 256` vs Compact `k_group = 64`)

| `M` | cuBLAS BF16 | Gold v2 (`5.01 bpw`) | Silver (`4.48 bpw`) | Bronze `k256` (`3.67 bpw`) | **Bronze `k64` (`3.70 bpw`)** | `k64` BW | `k64` vs cuBLAS / Gold |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `12.3 µs` | `10.2 µs` (`1.20×`) | `10.2 µs` (`1.20×`) | `9.2 µs` | **`9.2 µs`** | `100.4 GB/s` | **`1.33×` / `1.11×`** |
| **`8`** | `12.3 µs` | `13.3 µs` (`0.92×`) | `13.3 µs` (`0.92×`) | `14.3 µs` | **`11.3 µs`** | `86.5 GB/s` | **`1.09×` / `1.18×`** |
| **`24`** | `13.3 µs` | `19.5 µs` (`0.68×`) | `19.5 µs` (`0.68×`) | `21.5 µs` | **`13.8 µs`** | `78.6 GB/s` | **`0.96×` / `1.41×`** |
| **`64`** | `13.3 µs` | `30.7 µs` (`0.43×`) | `30.7 µs` (`0.43×`) | `26.6 µs` | **`26.6 µs`** | `51.4 GB/s` | `0.50×` / **`1.15×`** |
| **`128`** | `13.3 µs` | `49.2 µs` (`0.27×`) | `48.1 µs` (`0.28×`) | `48.0 µs` | **`39.9 µs`** | `45.5 GB/s` | `0.33×` / **`1.23×`** |

### Key Microbenchmark Findings
1. **Single-Token Decode (`M = 1`)**: Bronze achieves **`1.80×–1.87×` speedup vs cuBLAS BF16** on large MLP projections (`46.1 µs` on `2560×9216`, `97.3 µs` on `4096×14336`) and **`1.33×`** on narrow-`K` MoE `2816×704`, staying within `2–3%` of Gold v2 while cutting dense weight HBM footprint by **`-26%`**.
2. **Compact `k_group = 64` Kernel on `K = 704`**: Eliminates `K = 704 → 768` padding waste and unlocks 32-lane warp prefetching, beating Gold v2 by **`1.11×–1.41×`** across every batch size `M ∈ {1, 8, 24, 64, 128}` and beating cuBLAS BF16 at both `M = 1` (`1.33×`) and `M = 8` (`1.09×`).
3. **Large-Batch `M = 64, 128` (`M_TILES = 4`)**: Using `M_TILES = 4` (`32` tokens/CTA, `<= 128 regs`) beats Gold v2 (`M_TILES = 3`) by **`1.26×–1.30×`** on `4096×14336` and **`1.15×–1.23×`** on `2816×704` (while keeping `0B/0B` spill on all 4 SM generations).
4. **A/B Verification (`3× LDG.E.32` vs `1× LDG.E.128 + shfl`)**: Direct `3× __ldcs` (`uint32`) outperformed `1× uint4 + 3× shfl.up` by `2–9 µs` at `M = 1, 8, 24` because L1 coalesces the 96-byte block into 3 sectors without warp-shuffle critical-path latency.

---

## 4. Real-GPU `Qwen3.5-4B` Full-Vocab End-to-End Accuracy Verification

Evaluated all **248** dense language-model linear projections (`3,569,090,560` params) of real `Qwen3.5-4B` on GPU via streaming layer forward executing the live fused **`escape_int3_gemm`** CUDA kernel, scored in exact FP64 full-vocab logits on `builtin_multi_domain_v1` (`10` samples, `4,821` predicted tokens, `max_seq_len = 1024`) against the exact BF16 teacher hidden cache (with 0-ULP `bitmap_bf16_v2` throat layers + passthrough control tensors = `1.703 GiB` fixed non-backbone):

| Tier / Format (`Qwen3.5-4B`) | Dense bpw | GPU Footprint | Dense SQNR | **PPL** | **ΔPPL vs BF16** | **KL Mean** | **KL P95** | **Top-1 Match** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Master** | `16.00` | `8.680 GiB` | `∞` | `4.4543` | `+0.0000` | `0.0000` | `0.0000` | `100.00%` |
| **BitLoom Gold v2** | `4.95` | `3.761 GiB` | `26.06 dB` | `4.4963` | `+0.0420` | `0.0172` | `0.0545` | `96.02%` |
| **BitLoom Silver (`4.40`)** | `4.40` | `3.531 GiB` (`-27.4%` vs NVFP4) | `23.63 dB` | `4.4832` | `+0.0289` | `0.0605` | — | `92.55%` |
| **BitLoom Silver-Tight (`4.25`)** | `4.25` | `3.469 GiB` (`-28.6%` vs NVFP4) | `22.38 dB` | `4.4895` | `+0.0352` | `0.0663` | — | `91.89%` |
| **BitLoom Bronze (`3.80`, uniform)** | **`3.80`** | **`3.282 GiB`** (**`-32.5%`** vs NVFP4) | `19.40 dB` | **`4.6245`** | **`+0.1702`** | **`0.0881`** | `0.3163` | **`90.60%`** |
| **BitLoom Bronze (`3.65`, uniform)** | **`3.65`** | **`3.220 GiB`** (**`-33.8%`** vs NVFP4) | `18.76 dB` | **`4.7307`** | `+0.2764` | **`0.0971`** | `0.3484` | **`89.88%`** |
| **NVFP4 (W4A16 Marlin)** | `4.50` | `4.861 GiB` | — | `4.6074` | `+0.1531` | `0.0567` | — | `92.26%` |
| **NVFP4 (W4A4 Native)** | `4.50` | `4.861 GiB` | — | `4.7151` | `+0.2608` | `0.1111` | — | `89.00%` |

### Key End-to-End Accuracy Findings
- **Bronze `3.80 bpw` (`3.282 GiB`) beats NVFP4 W4A4 Native (`4.861 GiB`) on EVERY metric** — `-0.0906` lower PPL (`4.6245` vs `4.7151`), `-20.7%` lower KL (`0.0881` vs `0.1111`), and `+1.60%` higher Top-1 Match (`90.60%` vs `89.00%`) while consuming **`1.579 GiB` (`-32.5%`) less GPU VRAM**.
- **Bronze `3.65 bpw` (`3.220 GiB`, `-33.8%` vs NVFP4)** still beats NVFP4 W4A4 Native on both KL Mean (`0.0971` vs `0.1111`) and Top-1 Match (`89.88%` vs `89.00%`).
- **Additional Headroom**: This Gate 2 run applied uniform per-layer target bpw (`18.76–19.40 dB`); integrating Gate 1's cross-layer convex-hull RD water-filling + Full-Attention protection (`+0.8–1.0 dB` SQNR) in the Gate 3 offline packer will further close the gap to NVFP4 W4A16 (`4.6074`) at `3.28 GiB`.

---

## 5. Verification Summary

- **CPU unit & codec gate**: `uv run --no-sync pytest tests/test_escape_int3_cuda.py` — PASS (Scheme A bit-exact parity vs algebraic reference, exhaustive 64-entry B1 ALU isomorphism for FP8/FP32/BF16, `k_group ∈ {64, 128, 256}`, `TP = 2/4` zero-unpack slicing, `pad4` guard).
- **SM86 CUDA numerical parity & 4-SM `ptxas` audit**: Executed all 7 tests in `tests/test_escape_int3_cuda.py` on GPU (`cos >= 0.99999`, `max_ulp <= 2` across `M ∈ {1, 2, 3, 8, 16, 24, 32, 64, 128, 256}` × `K ∈ {256, 704, 2560, 4096, 9216}`, `ER ∈ {0%, 16%, 100%}`, SINQ `input_scale`, Split-K, general fallback, bit-exact FP8 register decode, and `0B/0B` spill on `sm_80 / sm_86 / sm_89 / sm_120`).
- **Static & sanitization gate**: `./scripts/check.sh` — 0 violations, 0 errors.
