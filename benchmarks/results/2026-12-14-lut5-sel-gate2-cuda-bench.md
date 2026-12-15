# Selectable E4M3 LUT5 — Gate 2 Pre-Swizzled CUDA Microkernels & 5-SM `ptxas` Audit

> **Date**: 2026-12-14 · **Verdict**: **GATE 2 GO** — `105/105` CUDA entry kernels + all `__noinline__` helpers verified **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads** across all 5 target architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`), **`91` regs/thread (`5 CTAs/SM`)** on `SM120` Grouped MoE `MT1`/`MT2`, **`1.588×` geomean (`1.231×–2.10×`)** Dense speedup and **`1.557×` geomean (`1.481×–1.66×`)** Gemma 4 MoE `W13 + W2` speedup vs post-Route-A `escape_int7_v2` on `SM86`, saturating up to **`89.1%` (`676.8 GB/s`)** of `SM86` peak DRAM bandwidth.

---

## 1. Kernel Architecture & Physical Pre-Swizzled Contract

Built as a standalone, isolated experimental CUDA extension under `packages/kernels/csrc/lut5_sel/` without touching production Format `"0.2"` ABI or `escape_int6` kernels:

- **Global 256-Byte Positive-Normal FP8 E4M3 Codebook `V`**: `16 × 16` byte table identical to Gate 1, 16-byte aligned into `16 × uint4` rows so one codebook row loads in a single `LDS.128` instruction, amortized across `g = 32` (Dense) or `g = 64` (MoE) weights (`2–4` `m16n8k16` MMA steps per row load).
- **Pre-Swizzled `(N16, K64)` Fixed-Stride Streams (`ZERO input_scales`, `ZERO K=704 pad`)**:
  - `q_mag`: `uint32 [..., num_n16, num_k64, 32, 4]` (`512 B` / warp = `4` contiguous `128 B` cachelines via `LDG.128`).
  - `q_sign`: `uint32 [..., num_n16, num_k64, 32]` (`128 B` / warp = `1` contiguous `128 B` cacheline via `LDG.32`).
  - `q_sel`: `uint8 [..., num_n16, num_k64, 8]` (`g = 64`, `8 B` / warp) or `[..., num_n16, num_k64, 8, 2]` (`g = 32`, `16 B` / warp).
  - `row_scale`: `float32 [..., N]` applied in epilogue.
  - Native `K = 704 = 11 × 64` with **0 padding bytes** (eliminating `escape_int7_v2`'s `704 → 768` padding overhead) and **0 `input_scale` tensors** (eliminating `W13` Pair-Local SINQ Prep launches and `linear_attn.out_proj` input scaling).
  - Zero-unpack EP (expert-dim) and TP (`N16`-aligned row-block) sliceable.
- **Unified Register-Level Decode Algebra (0-ULP Exact, Zero Branches, Zero Shuffles)**:
  - **FP8 E4M3 (`17` PTX / 8w)**: `and.b32(0x7777)` + `3× prmt.b32` + `lop3.b32(0xD8)` + `mul.lo.u32(0x10204080)` + `lop3.b32(0xF8)`. Feeds native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` on `SM >= 89` (and pass-by-value `float4` zero-stack emulation on `SM < 89`).
  - **Packed `BF16x2` (`27` PTX / 8w)**: Exploits strictly positive-normal E4M3 magnitudes (bit 7 == 0) to fuse `((m << 4) + 0x3C00)` into a single packed `mad.lo.u32(..., 16, 0x3C003C00)` per pair after `prmt.b32(0x4140 / 0x4342)`, followed by sign expansion via `mul.lo.u32` + `lop3.b32(0xF8)`. Feeds zero-transpose `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly with zero runtime lane shuffles or prefix sums.
- **Four Dense Kernels + Grouped MoE Kernel**:
  - `M = 1` Decode GEMV (`lut5_sel_decode_m1_kernel`), `M = 2..24` Small-M Zero-Transpose TC (`lut5_sel_tc_smallm_kernel`), `M >= 25` Direct-Register BF16 Prefill TC (`lut5_sel_prefill_tc_kernel`, double-buffered `cp.async.cg` `smem_A` with `SA_STRIDE = 80` for 0-way `LDS.64` bank conflicts, zero `smem_B`), Direct-Register `A-FP8` Prefill TC (`lut5_sel_afp8_prefill_tc_kernel`), and 1-to-1 `blockIdx.y` Grouped MoE TC (`lut5_sel_moe_grouped_tc_kernel`, `MT1`/`MT2`/`MT4`, reusing BitLoom's 5-tensor prebuilt groups).

---

## 2. 5-SM `ptxas -v` Register, Stack-Frame & Zero-Spill Audit

Compiled `packages/kernels/csrc/lut5_sel/lut5_sel_cuda.cu` (`-O3 -std=c++20 --ptxas-options=-v`) across all 5 target generations (verified identically under both CUDA `13.2` host toolkit and the CUDA `13.5` container toolchain):

| Target SM | Entry Kernels | `__noinline__` Helpers | Entry Reg Range | MoE `MT1/MT2` Max Regs (`SMEM` / All) | MoE `MT1/MT2` Residency (`128T`) | Stack Frame | Spill Stores / Loads | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sm_80`** | `105` | `4` *(SM<89 FP8 emu)* | `27 .. 164` | **`79`** / `79` | `6 CTAs/SM` (`37.5%`) | **`0 B`** | **`0 B / 0 B`** | **PASS** |
| **`sm_86`** | `105` | `4` *(SM<89 FP8 emu)* | `27 .. 149` | **`79`** / `79` | **`6 CTAs/SM` (`50.0%`)** | **`0 B`** | **`0 B / 0 B`** | **PASS** |
| **`sm_89`** | `105` | `0` *(native FP8 TC)* | `27 .. 113` | **`79`** / `79` | **`6 CTAs/SM` (`50.0%`)** | **`0 B`** | **`0 B / 0 B`** | **PASS** |
| **`sm_90`** | `105` | `0` *(native FP8 TC)* | `29 .. 132` | **`70`** / `70` | **`7 CTAs/SM` (`43.8%`)** | **`0 B`** | **`0 B / 0 B`** | **PASS** |
| **`sm_120`** | `105` | `0` *(native FP8 TC)* | `31 .. 128` | **`91`** / `96` | **`5 CTAs/SM` (`41.7%`)** | **`0 B`** | **`0 B / 0 B`** | **PASS** |

- **SM120 Residency Win**: Removing variable-length escape streams, prefix sums, and `input_scales` reduces `SM120` Grouped MoE `MT1`/`MT2` register pressure from `115–126 regs` (`escape_int7_v2`, `4 CTAs/SM`) down to **`87–91 regs`** (`SMEM` default, `96 regs` max across all variants), cleanly unlocking **`5 CTAs/SM`** on `SM120` with **`0 B` spill and `0 B` stack** across every kernel and helper.

---

## 3. Codebook Acquisition A/B (`SMEM LDS.128` vs `__ldg` L1 Cache)

Directly A/B tested on `SM86` (`256 B` `__shared__ uint4 s_lut[16]` vs `__ldg(&kLut5E4M3Gmem[u])`) under identical L2-flushed timing:

- At `M = 1`, `SMEM` and `__ldg` tie (`33.8` vs `33.8 µs` on `2560×9216`, `30.7` vs `30.7 µs` on `9216×2560`).
- At `M = 8..256` and Grouped MoE, **`SMEM LDS.128` consistently wins by `+2%` to `+20%`** (e.g., `42.0` vs `50.2 µs` at `M = 24` on `2560×9216`, `20.5` vs `24.6 µs` on `2560×4096`, `463.9` vs `469.9 µs` on MoE `W13 P = 768`) while also using `5` fewer registers on `SM120` (`91` vs `96` regs), because `s_lut` avoids L1 cache contention with activation and weight loads. **`SMEM LDS.128` (`lut_mode=0`) is selected as the default.**

---

## 4. SM86 Dense Head-to-Head Microbenchmark (`g = 32`)

**Protocol**: Single `SM86 (20 GiB, 760 GB/s peak)`, `64 MiB` L2 cache flush before every timed call, CUDA event median over `50` iterations (`15` warmup). `escape_int7_v2` uses post-Route-A kernels with realistic Gold mode distribution (`p4=25% / p5=45% / p6=30%`, `ER=18%`, including SINQ `input_scale` on `linear_attn.out_proj`); `lut5_sel` uses `NO_SINQ` (`5.125 bpw + row_scale`).

| Shape (`Qwen3.5-4B` / Dense) | `M` | `lut5_sel` (`SMEM`) | `lut5_sel` (`__ldg`) | `escape_int7_v2` (Route A) | **`lut5_sel` vs `Esc7v2`** | `cuBLAS BF16` | vs `cuBLAS` | `lut5_sel` Eff. BW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp.down_proj` (`2560×9216`) | `1` | **`33.8 µs`** | `33.8 µs` | `43.0 µs` | **`1.27×`** | `83.8 µs` | **`2.48×`** | `448.3 GB/s` (`59.0%`) |
| `mlp.down_proj` (`2560×9216`) | `8` | **`32.8 µs`** | `33.8 µs` | `57.3 µs` | **`1.75×`** | `84.0 µs` | **`2.56×`** | `467.3 GB/s` (`61.5%`) |
| `mlp.down_proj` (`2560×9216`) | `24` | **`42.0 µs`** | `50.2 µs` | `82.9 µs` | **`1.98×`** | `84.0 µs` | **`2.00×`** | `373.7 GB/s` (`49.2%`) |
| `mlp.down_proj` (`2560×9216`) | `128` | **`129.0 µs`** | `132.1 µs` | `191.5 µs` | **`1.48×`** | `97.3 µs` | `0.75×` | `140.6 GB/s` (`18.5%`) |
| `mlp.down_proj` (`2560×9216`) | `256` | **`234.5 µs`** | `238.6 µs` | `338.9 µs` | **`1.45×`** | `140.3 µs` | `0.60×` | `90.2 GB/s` (`11.9%`) |
| `mlp.gate_proj` (`9216×2560`) | `1` | **`30.7 µs`** | `30.7 µs` | `44.0 µs` | **`1.43×`** | `80.4 µs` | **`2.62×`** | `494.0 GB/s` (`65.0%`) |
| `mlp.gate_proj` (`9216×2560`) | `8` | **`32.8 µs`** | `34.8 µs` | `50.2 µs` | **`1.53×`** | `76.8 µs` | **`2.34×`** | `468.1 GB/s` (`61.6%`) |
| `mlp.gate_proj` (`9216×2560`) | `24` | **`38.9 µs`** | `45.1 µs` | `56.3 µs` | **`1.45×`** | `86.0 µs` | **`2.21×`** | `403.9 GB/s` (`53.1%`) |
| `mlp.gate_proj` (`9216×2560`) | `128` | **`104.5 µs`** | `105.5 µs` | `184.3 µs` | **`1.76×`** | `101.4 µs` | `0.97×` | `173.9 GB/s` (`22.9%`) |
| `mlp.gate_proj` (`9216×2560`) | `256` | **`175.1 µs`** | `192.5 µs` | `309.2 µs` | **`1.77×`** | `196.6 µs` | **`1.12×`** | `121.0 GB/s` (`15.9%`) |
| `linear_attn.out_proj` (`2560×4096`)* | `1` | **`17.4 µs`** | `17.4 µs` | `23.6 µs` | **`1.35×`** | `42.4 µs` | **`2.43×`** | `387.2 GB/s` (`51.0%`) |
| `linear_attn.out_proj` (`2560×4096`)* | `8` | **`18.4 µs`** | `19.5 µs` | `26.6 µs` | **`1.44×`** | `41.0 µs` | **`2.22×`** | `370.8 GB/s` (`48.8%`) |
| `linear_attn.out_proj` (`2560×4096`)* | `24` | **`20.5 µs`** | `24.6 µs` | `43.0 µs` | **`2.10×`** | `41.0 µs` | **`2.00×`** | `344.1 GB/s` (`45.3%`) |
| `linear_attn.out_proj` (`2560×4096`)* | `128` | **`56.3 µs`** | `58.4 µs` | `107.5 µs` | **`1.91×`** | `49.1 µs` | `0.87×` | `149.7 GB/s` (`19.7%`) |
| `dense_8192x4096` (`8192×4096`) | `1` | **`39.9 µs`** | `39.9 µs` | `49.1 µs` | **`1.23×`** | `106.5 µs` | **`2.67×`** | `539.7 GB/s` (`71.0%`) |
| `dense_8192x4096` (`8192×4096`) | `8` | **`38.9 µs`** | `39.9 µs` | `59.4 µs` | **`1.52×`** | `106.5 µs` | **`2.73×`** | **`557.9 GB/s` (`73.4%`)** |
| `dense_8192x4096` (`8192×4096`) | `24` | **`41.9 µs`** | `47.1 µs` | `76.8 µs` | **`1.83×`** | `114.7 µs` | **`2.73×`** | `527.4 GB/s` (`69.4%`) |
| `dense_8192x4096` (`8192×4096`) | `128` | **`120.8 µs`** | `123.9 µs` | `204.8 µs` | **`1.70×`** | `127.0 µs` | **`1.05×`** | `204.2 GB/s` (`26.9%`) |
| `dense_8192x4096` (`8192×4096`) | `256` | **`246.8 µs`** | `251.9 µs` | `378.9 µs` | **`1.53×`** | `163.8 µs` | `0.66×` | `112.7 GB/s` (`14.8%`) |

*\*`linear_attn.out_proj` applies SINQ `input_scale` on `escape_int7_v2` and zero `input_scale` on `lut5_sel`.*  
**Dense Summary**: Geomean **`1.588×` (`+58.8%`)**, range **`1.231×` to `2.10×`** vs post-Route-A `escape_int7_v2` (every single point clears the `>= 1.20×` Gate 2 target). Also outperforms `cuBLAS BF16` by **`2.00×–2.73×`** across `M = 1..24`, and even beats `cuBLAS BF16` at prefill `M = 128` (`8192×4096`: `120.8` vs `127.0 µs`) and `M = 256` (`9216×2560`: `175.1` vs `196.6 µs`).

---

## 5. SM86 Grouped MoE Head-to-Head Microbenchmark (`g = 64`)

Both engines share identical 5-tensor `prebuilt_groups` (`skip_invalid_zero=True`). Post-Route-A `escape_int7_v2` executes `W13` with its required SINQ `input_scale_2d` (including Pair-Local SINQ Prep) and `W2` unscaled (padded `K = 704 → 768`); `lut5_sel` runs **zero `input_scales` and zero `K = 704` padding** with empirically tuned CTA geometry (`4×1` on `W13` and `P <= 24`, `2×2` on `W2 P > 24` to minimize Zipf hot-expert tail latency).

### 5.1 Gemma 4 26B (`E = 124`, `W13 [124, 1408, 2816]` + `W2 [124, 2816, 704]`)

| Route | `P` (`U` Active) | `W13` `lut5` / `Esc7v2` | `W13` Speedup | `W2` `lut5` / `Esc7v2` | `W2` Speedup | **Total `W13+W2` `lut5` / `Esc7v2`** | **Total Speedup** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `24` (`22`) | `92.2 / 140.3 µs` | `1.52×` | `49.1 / 82.9 µs` | `1.69×` | **`141.3 / 223.2 µs`** | **`1.58×`** | `590.4 GB/s` (`77.7%`) |
| Uniform | `96` (`66`) | `248.8 / 381.9 µs` | `1.53×` | `130.5 / 209.9 µs` | `1.61×` | **`379.3 / 591.9 µs`** | **`1.56×`** | `660.5 GB/s` (`86.9%`) |
| Uniform | `192` (`93`) | `348.2 / 528.4 µs` | `1.52×` | `181.2 / 291.8 µs` | `1.61×` | **`529.4 / 820.2 µs`** | **`1.55×`** | `667.9 GB/s` (`87.9%`) |
| Uniform | `384` (`119`) | `440.3 / 657.4 µs` | `1.49×` | `230.4 / 370.7 µs` | `1.61×` | **`670.7 / 1028.1 µs`** | **`1.53×`** | **`676.8 GB/s` (`89.1%`)** |
| Uniform | `768` (`124`) | `463.9 / 755.2 µs` | `1.63×` | `253.0 / 408.0 µs` | `1.61×` | **`716.8 / 1163.2 µs`** | **`1.62×`** | `665.3 GB/s` (`87.5%`) |
| Zipf (`s=1.05`) | `24` (`20`) | `86.0 / 130.1 µs` | `1.51×` | `45.1 / 75.8 µs` | `1.68×` | **`131.1 / 205.8 µs`** | **`1.57×`** | `578.8 GB/s` (`76.2%`) |
| Zipf (`s=1.05`) | `96` (`43`) | `178.2 / 253.9 µs` | `1.43×` | `94.2 / 149.5 µs` | `1.59×` | **`272.4 / 403.5 µs`** | **`1.48×`** | `600.5 GB/s` (`79.0%`) |
| Zipf (`s=1.05`) | `192` (`53`) | `217.1 / 319.5 µs` | `1.47×` | `116.9 / 182.3 µs` | `1.56×` | **`334.0 / 501.8 µs`** | **`1.50×`** | `606.0 GB/s` (`79.7%`) |
| Zipf (`s=1.05`) | `384` (`82`) | `345.0 / 518.1 µs` | `1.50×` | `188.4 / 295.5 µs` | `1.57×` | **`533.4 / 813.7 µs`** | **`1.52×`** | `588.7 GB/s` (`77.5%`) |
| Zipf (`s=1.05`) | `768` (`108`) | `498.7 / 797.2 µs` | `1.60×` | `279.6 / 432.1 µs` | `1.55×` | **`778.2 / 1229.4 µs`** | **`1.58×`** | `535.1 GB/s` (`70.4%`) |

### 5.2 Gemma 4 26B `EP = 2` (`E = 62`, `W13 [62, 1408, 2816]` + `W2 [62, 2816, 704]`)

| Route | `P` (`U` Active) | `W13` `lut5` / `Esc7v2` | `W13` Speedup | `W2` `lut5` / `Esc7v2` | `W2` Speedup | **Total `W13+W2` `lut5` / `Esc7v2`** | **Total Speedup** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `24` (`20`) | `85.5 / 130.6 µs` | `1.53×` | `45.1 / 76.8 µs` | `1.71×` | **`130.6 / 207.4 µs`** | **`1.59×`** | `581.1 GB/s` (`76.5%`) |
| Uniform | `96` (`50`) | `192.5 / 297.0 µs` | `1.54×` | `101.4 / 163.8 µs` | `1.62×` | **`293.9 / 460.8 µs`** | **`1.57×`** | `646.6 GB/s` (`85.1%`) |
| Uniform | `192` (`57`) | `219.1 / 323.5 µs` | `1.48×` | `115.7 / 182.3 µs` | `1.57×` | **`334.9 / 505.8 µs`** | **`1.51×`** | `649.6 GB/s` (`85.5%`) |
| Uniform | `384` (`62`) | `238.7 / 374.8 µs` | `1.57×` | `130.1 / 210.9 µs` | `1.62×` | **`368.7 / 585.7 µs`** | **`1.59×`** | `646.7 GB/s` (`85.1%`) |
| Uniform | `768` (`62`) | `273.4 / 480.2 µs` | **`1.76×`** | `174.1 / 263.6 µs` | `1.51×` | **`447.5 / 743.8 µs`** | **`1.66×`** | `541.9 GB/s` (`71.3%`) |
| Zipf (`s=1.05`) | `24` (`17`) | `73.7 / 108.5 µs` | `1.47×` | `39.9 / 67.6 µs` | `1.69×` | **`113.7 / 176.1 µs`** | **`1.55×`** | `567.7 GB/s` (`74.7%`) |
| Zipf (`s=1.05`) | `96` (`38`) | `159.7 / 228.3 µs` | `1.43×` | `85.0 / 135.2 µs` | `1.59×` | **`244.7 / 363.5 µs`** | **`1.49×`** | `591.1 GB/s` (`77.8%`) |
| Zipf (`s=1.05`) | `192` (`41`) | `173.1 / 262.1 µs` | `1.51×` | `96.3 / 150.5 µs` | `1.56×` | **`269.3 / 412.7 µs`** | **`1.53×`** | `583.1 GB/s` (`76.7%`) |
| Zipf (`s=1.05`) | `384` (`57`) | `262.1 / 406.5 µs` | `1.55×` | `147.2 / 226.3 µs` | `1.54×` | **`409.4 / 632.8 µs`** | **`1.55×`** | `536.3 GB/s` (`70.6%`) |
| Zipf (`s=1.05`) | `768` (`61`) | `343.6 / 579.6 µs` | `1.69×` | `208.9 / 316.4 µs` | `1.51×` | **`552.5 / 896.0 µs`** | **`1.62×`** | `432.0 GB/s` (`56.8%`) |

### 5.3 Qwen4 MoE (`E = 128`, `W13 [128, 1024, 2048]` + `W2 [128, 2048, 512]`)

| Route | `P` (`U` Active) | `W13` `lut5` / `Esc7v2` | `W13` Speedup | `W2` `lut5` / `Esc7v2` | `W2` Speedup | **Total `W13+W2` `lut5` / `Esc7v2`** | **Total Speedup** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `24` (`22`) | `52.4 / 81.9 µs` | `1.56×` | `29.7 / 49.0 µs` | `1.65×` | **`82.0 / 130.9 µs`** | **`1.60×`** | `539.3 GB/s` (`71.0%`) |
| Uniform | `96` (`68`) | `140.3 / 215.0 µs` | `1.53×` | `75.8 / 112.6 µs` | `1.49×` | **`216.1 / 327.7 µs`** | **`1.52×`** | `633.7 GB/s` (`83.4%`) |
| Uniform | `192` (`92`) | `187.4 / 264.3 µs` | `1.41×` | `98.3 / 141.3 µs` | `1.44×` | **`285.7 / 405.6 µs`** | **`1.42×`** | `650.2 GB/s` (`85.5%`) |
| Uniform | `384` (`126`) | `251.9 / 366.6 µs` | `1.46×` | `132.1 / 199.7 µs` | `1.51×` | **`384.0 / 566.3 µs`** | **`1.48×`** | **`664.9 GB/s` (`87.5%`)** |
| Uniform | `768` (`127`) | `257.0 / 399.4 µs` | `1.55×` | `142.3 / 207.9 µs` | `1.46×` | **`399.4 / 607.2 µs`** | **`1.52×`** | `651.7 GB/s` (`85.8%`) |
| Zipf (`s=1.05`) | `24` (`19`) | `47.1 / 71.7 µs` | `1.52×` | `26.6 / 39.9 µs` | `1.50×` | **`73.7 / 111.6 µs`** | **`1.51×`** | `518.7 GB/s` (`68.2%`) |
| Zipf (`s=1.05`) | `96` (`45`) | `102.4 / 145.8 µs` | `1.42×` | `56.3 / 78.8 µs` | `1.40×` | **`158.7 / 224.6 µs`** | **`1.42×`** | `572.5 GB/s` (`75.3%`) |
| Zipf (`s=1.05`) | `192` (`52`) | `116.7 / 170.0 µs` | `1.46×` | `63.6 / 93.2 µs` | `1.46×` | **`180.4 / 263.2 µs`** | **`1.46×`** | `585.6 GB/s` (`77.0%`) |
| Zipf (`s=1.05`) | `384` (`86`) | `194.6 / 284.1 µs` | `1.46×` | `106.5 / 154.6 µs` | `1.45×` | **`301.1 / 438.7 µs`** | **`1.46×`** | `582.0 GB/s` (`76.6%`) |
| Zipf (`s=1.05`) | `768` (`108`) | `269.3 / 417.8 µs` | `1.55×` | `150.5 / 218.1 µs` | `1.45×` | **`419.8 / 635.9 µs`** | **`1.51×`** | `529.3 GB/s` (`69.6%`) |

---

## 6. Parity, CUDA Graph Safety & Gate 2 Verdict

- **Exhaustive Parity & CUDA Graph Suite (`tests/test_lut5_sel_cuda.py`)**: All `8/8` CPU + GPU tests pass:
  - 0-ULP bit-exact `FP8 E4M3` and `BF16` dequantization across `g ∈ {32, 64}`, `K = 704` (verified 0 padding bytes), and non-multiple-of-64 tails (`K = 96`).
  - Dense `BF16` (`lut_mode ∈ {0, 1}`) and Direct-Register `A-FP8` (`m16n8k32`) GEMM parity across `M ∈ {1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256}` and `K ∈ {96, 704, 2560, 2816, 4096, 9216}` (`cos >= 0.9999` BF16, `cos >= 0.997` A-FP8).
  - Grouped MoE parity across `P ∈ {1, 8, 24, 96, 192, 384, 768, 1024}` covering Uniform, Zipf, `all_one`, `all_invalid`, and `mixed_invalid_hot` routes (`prebuilt_groups` bit-exact with direct execution).
  - `torch.cuda.CUDAGraph` route-mutated replay (`cold → hot cnt=64 → all_invalid → cold`): bit-exact (`torch.equal`) with eager execution on both `W13` and `W2`.
- **Gate 2 Hard Pass Targets**:

| Gate 2 Criterion | Target | Measured | Status |
| :--- | :---: | :---: | :---: |
| 5-SM `ptxas` spill & stack (`sm_80..sm_120`) | `0 B` spill / `0 B` stack | **`0 B / 0 B` across all `105` entries + helpers** | **PASS** |
| `SM120` Grouped MoE `MT1/MT2` register pressure | `<= 96–104 regs` (`5+ CTAs/SM`) | **`91 regs` (`SMEM` default, `96` max = `5 CTAs/SM`)** | **PASS** |
| `SM86` Dense speedup vs post-Route-A `escape_int7_v2` | `>= +20%` (`1.20×`) | **`+58.8%` geomean (`1.588×`, min `1.231×`, max `2.10×`)** | **PASS** |
| `SM86` Gemma 4 MoE `W13+W2` speedup vs post-Route-A `escape_int7_v2` | `>= +25%` (`1.25×`) | **`+55.7%` geomean (`1.557×`, min `1.481×`, max `1.66×`, `89.1%` peak BW)** | **PASS** |

**Final Gate 2 Verdict: UNCONDITIONAL GO** — ready for Gate 3 vLLM plugin / offline packer integration planning.
