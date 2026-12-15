# Fixed-Width MoE Silver (`lut4_shared11`) — Gate 2 CUDA Microkernels, 5-SM `ptxas` Audit & SM86 Benchmark

> **Date**: 2026-12-15 · **Verdict**: **GATE 2 UNCONDITIONAL GO** — `69/69` CUDA entry kernels + all `27` `__noinline__` helpers verified **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads** across all 5 target architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`), **`74–82` regs/thread (`5–6 CTAs/SM`)** on `SM120` BF16 Grouped MoE `MT1`/`MT2` (**`9` fewer registers than `lut5_sel` Gold**) and **`75–85` regs/thread (`5–6 CTAs/SM`)** on `SM120` A-FP8 Grouped MoE `MT1`/`MT2`, **`1.104×` overall geomean** (**`1.124×`** Gemma 4 26B `P >= 32`, up to **`1.167×`** `W13` / **`1.159×`** `W2`) faster than `lut5_sel` Gold MoE and **`1.576×` geomean** (`1.601×` Gemma 4, `1.508×` Qwen4-35B-A3B) faster than legacy variable-length `escape_int7_v2` Silver (`~4.40 bpw`), saturating up to **`87.2%` (`662.4 GB/s`)** of `SM86` peak DRAM bandwidth.

---

## 1. Kernel Architecture & Physical Pre-Swizzled Contract

Built as a standalone, isolated experimental CUDA extension under `packages/kernels/csrc/lut4_silver/` (`_lut4_silver_primitives.cuh`, `lut4_silver_moe_kernels.cuh`, `lut4_silver_cuda.cu`, `bindings.cpp`) with zero modifications to production Format `"0.2"` / `"0.3"` ABI, `escape_int6`, or `lut5_sel` kernels:

- **Global 512-Byte Positive-Normal FP8 E4M3 Codebook `V`**: Exact `64 × 8` byte table matching Gate 1 (`SHA-256: c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb`), plus its 0-ULP pre-expanded `1 KiB` BF16 split low/high-byte representation `{Blo0, Blo1, Bhi0, Bhi1}`.
- **Pre-Swizzled `(N16, K64)` Fixed-Stride MoE Layout (`556 B / tile`, `4.34375 bpw` payload+sel, `NO_SINQ`, `ZERO K=704 pad`, `ZERO input_scale`)**:
  - `q_nib`: `uint32 [E, num_n16, num_k64, 32, 4]` (`512 B` / warp = `4` contiguous `128 B` cachelines via a single `LDG.128` per lane). Packs sign bit + 3-bit magnitude index directly per nibble (`(sign << 3) | mag3`), **completely eliminating `lut5_sel`'s `128 B` `q_sign` stream**.
  - `q_sel`: `uint32 [E, num_n16, num_k64, 11]` (**exact `44 B` / tile = `11 × uint32`, zero pad to `48 B`**):
    - `q_sel[0..7]` (`32 B`): per-`g` `p32[g] = a20[g] | ((b20[g] & 0xFFF) << 20)`
    - `q_sel[8..9]` (`8 B`): per-`g` high byte `p8[g] = (b20[g] >> 12) & 0xFF`
    - `q_sel[10]` (`4 B`): shared parity nibbles `h4[g] = {h0a, h1a, h0b, h1b}`
    - Loaded warp-cooperatively by lanes `0..10` (`1× LDG.32` + `3× __shfl_sync` + branchless `__funnelshift_r` selecting `a20` for `t < 2` Group A and `b20` for `t >= 2` Group B).
  - `row_scale`: `float32 [E, N]` applied in epilogue.
  - Native `K = 704 = 11 × 64` with **0 padding bytes**, zero `input_scale` tensors, and zero-unpack EP (expert-dim) / TP (`N16`-aligned row-block) sliceability.
- **Branchless 0-ULP Register Decode Primitives**:
  - **FP8 E4M3 (`11` PTX / 8w)**: `j = n & 0x7777; mag = prmt(Vlo, Vhi, j); mask = prmt(0x80808080, 0x80808080, n); fp8 = lop3(mag, mask << 1, 0x80808080, 0xF8)`. Feeds native `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` on `SM >= 89` (and pass-by-value `float4` zero-stack emulation on `SM < 89`).
  - **BF16 Split-Byte (`17` PTX / 8w — `-37%` vs `lut5_sel`'s `27` PTX / 8w)**: `lo4 = prmt(Blo0, Blo1, j); hi4 = lop3(prmt(Bhi0, Bhi1, j), mask << 1, 0x80808080, 0xF8); bf01 = prmt(lo4, hi4, 0x5140); bf23 = prmt(lo4, hi4, 0x7362)`. Directly feeds zero-transpose `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
  - **BF16 E4M3 + `mad.lo.u32` (`25` PTX / 8w)**: Included as `lut_mode = 3` for direct A/B against split-byte decode.
- **Grouped MoE Kernels (`MT1`/`MT2`/`MT4`, `4×1`/`2×2`/`1×4`, 5-Tensor `PrebuiltMoEGroups`)**:
  - Both `lut4_silver_moe_grouped_tc_kernel` (BF16) and `lut4_silver_moe_afp8_grouped_tc_kernel` (A-FP8) share BitLoom's CUDA-Graph-safe 5-tensor prebuilt groups protocol.
  - Only `warp_k in [1..WARPS_PER_N16-1]` allocate reduction SMEM (`-25%` to `-50%` reduction SMEM), and `MT4` uses an exact template-specialized `union` aliasing codebook and reduction SMEM (`6 KiB` total → full `4 CTAs/SM` within `32 KiB` SMEM while preserving `68 KiB` L1 cache for 32 token rows of activations).

---

## 2. 5-SM `ptxas -v` Register, Stack-Frame & Zero-Spill Audit

Compiled `packages/kernels/csrc/lut4_silver/lut4_silver_cuda.cu` (`-O3 -std=c++20 --ptxas-options=-v`, CUDA `13.2` toolkit) across all 5 target generations:

| Target SM | Entry Kernels | `__noinline__` Helpers | Entry Reg Range | BF16 `MT1/MT2` Max Regs (`m1` / `m0` / All) | BF16 `MT1/MT2` Residency (`128T`) | A-FP8 `MT1/MT2` Max Regs (`m0` / All) | A-FP8 `MT1/MT2` Residency (`128T`) | Stack / Spill | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sm_80`** | `69` | `27` *(SM<89 emu)* | `27 .. 154` | `72` / **`71`** / `72` | `7 CTAs/SM` (`43.8%`) | `128` / `128` *(emu)* | `4 CTAs/SM` (`25.0%`) | **`0 B / 0 B`** | **PASS** |
| **`sm_86`** | `69` | `27` *(SM<89 emu)* | `27 .. 154` | `72` / **`71`** / `72` | **`7 CTAs/SM` (`58.3%`)** | `128` / `128` *(emu)* | `4 CTAs/SM` (`33.3%`) | **`0 B / 0 B`** | **PASS** |
| **`sm_89`** | `69` | `0` *(native FP8)* | `27 .. 108` | `72` / **`71`** / `72` | **`7 CTAs/SM` (`58.3%`)** | **`57`** / `61` | **`8 CTAs/SM` (`66.7%`)** | **`0 B / 0 B`** | **PASS** |
| **`sm_90`** | `69` | `0` *(native FP8)* | `29 .. 99` | `64` / **`62`** / `71` | **`8 CTAs/SM` (`50.0%`)** | **`61`** / `64` | **`8 CTAs/SM` (`50.0%`)** | **`0 B / 0 B`** | **PASS** |
| **`sm_120`** | `69` | `0` *(native FP8)* | `31 .. 115` | **`82`** / `83` / `96` | **`5 CTAs/SM` (`41.7%`)** | **`85`** / `91` | **`5 CTAs/SM` (`41.7%`)** | **`0 B / 0 B`** | **PASS** |

- **`SM120` Detailed Breakdown**:
  - BF16 `mode 1` (`1 KiB` compact `Blo/Bhi` SMEM, default): `MT1 = 74 regs` (**`6 CTAs/SM`**), `MT2 = 82 regs` (**`5 CTAs/SM`**, **`-9` regs vs `lut5_sel`'s `91` regs**!), `MT4 = 105 regs` (`0 B` spill).
  - BF16 `mode 0` (`4 KiB` 4× replicated `Blo/Bhi` SMEM): `MT1 = 74 regs`, `MT2 = 83 regs` (`5 CTAs/SM`), `MT4 = 113 regs`.
  - A-FP8 `mode 0` (`4 KiB` 8× replicated FP8 SMEM, default): `MT1 = 85 regs`, `MT2 = 77 regs` (`5–6 CTAs/SM`); `mode 1` (`512 B` compact): `MT1 = 80 regs`, `MT2 = 75 regs` (`6 CTAs/SM`).
  - Max static SMEM across all 69 kernels: **`7,168 B`** (`4,096 B` for `mode 1` `MT2`, `6,144 B` for aliased `MT4`).

---

## 3. Numerical Parity & Physical Byte Ledger (`K ∈ {64, 704, 1408, 2816}`)

Verified against `bench/bench_lut4_shared_silver_gate1.py` exact reference (`pack_lut4_reference_numpy` / `unpack_lut4_reference_numpy`):

| Test Case | Shape `[E, N, K]` | Exact Physical Bytes (`0` Pad) | `bpw` | FP8 / BF16 Dequant | BF16 MoE (`m0..m3`) Max Abs / Rel L2 | A-FP8 MoE (`m0..m2`) Min Cos / Rel L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K64_unit` | `[8, 64, 64]` | `19,840 B` | `4.84375` | **0-ULP Exact** | `0.00000` / `0.00000` | `0.999754` / `0.02267` |
| `K704_zero_pad` | `[12, 128, 704]` | `593,280 B` | `4.38920` | **0-ULP Exact** | `0.00000` / `0.00000` | `0.999637` / `0.02695` |
| `K1408_tp_slice` | `[12, 96, 1408]` | `885,888 B` | `4.36648` | **0-ULP Exact** | `0.00000` / `0.00000` | `0.999637` / `0.02694` |
| `K2816_w13_full` | `[8, 128, 2816]` | `1,569,792 B` | `4.35511` | **0-ULP Exact** | `0.00391` / `0.00000` | `0.999647` / `0.02658` |

---

## 4. SM86 SMEM Codebook & Decode Path A/B (Bank Conflict Resolution)

Directly A/B tested all 4 BF16 codebook layouts on `SM86` (`Gemma 4 26B E=128 W13 + W2`, `64 MiB` L2 flush, 50-iter median, 15 warmup):

- `mode 0`: `4 KiB` 4×-replicated BF16 `Blo/Bhi` SMEM (`s_lut[(u << 2) | copy4]`, mathematically 0-way `LDS.128` bank conflict, `17` PTX/8w)
- `mode 1`: `1 KiB` compact BF16 `Blo/Bhi` SMEM (`s_lut[u]`, `17` PTX/8w)
- `mode 2`: `__ldg` L1 cache BF16 `Blo/Bhi` (`0 B` LUT SMEM, `17` PTX/8w)
- `mode 3`: `4 KiB` 8×-replicated FP8 E4M3 SMEM (`s_lut[(u << 3) | copy8]`, 0-way `LDS.64` conflict) + `mad.lo.u32` BF16 decode (`25` PTX/8w)

| `P` (`U` Active) | `m0`: `4 KiB` 4× BF16 (`W13+W2`) | `m1`: `1 KiB` Compact BF16 (`W13+W2`) | `m2`: `__ldg` L1 BF16 (`W13+W2`) | `m3`: `4 KiB` 8× E4M3 + `mad` (`W13+W2`) | Winner |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `32` (`27`) | `99.3 + 56.3 = 155.7 µs` | `99.3 + 56.3 = 155.7 µs` | `99.3 + 55.3 = 154.6 µs` | `99.2 + 56.3 = 155.5 µs` | Tie (`±0.7%`) |
| `128` (`78`) | `253.9 + 138.2 = 392.2 µs` | `253.9 + 136.2 = 390.1 µs` | `252.9 + 136.2 = 389.1 µs` | `252.9 + 137.2 = 390.1 µs` | Tie (`±0.8%`) |
| `256` (`109`) | `349.2 + 192.5 = 541.7 µs` | **`349.2 + 190.5 = 539.6 µs`** | `350.2 + 191.5 = 541.7 µs` | `349.2 + 192.5 = 541.7 µs` | **`m1`** |
| `768` (`128`) | **`425.0 + 250.9 = 675.8 µs`** | `431.2 + 246.8 = 678.0 µs` | `434.2 + 248.8 = 683.0 µs` | `426.0 + 251.9 = 677.9 µs` | **`m0`** (`+0.3%`) |
| `1536` (`128`) | `676.8 + 439.3 = 1116.1 µs` | **`634.9 + 437.2 = 1072.1 µs`** | `660.5 + 435.2 = 1095.7 µs` | `653.3 + 440.8 = 1094.1 µs` | **`m1` (`+4.1%`!)** |

### Key Architectural Findings from A/B & Optimization Iterations

1. **Why pre-expanded `1 KiB` BF16 `Blo/Bhi` (`mode 1`) neutralizes the predicted `1.65–1.86×` bank conflict and wins overall**:
   - The predicted `1.65–1.86×` conflict applies to `512 B` `uint2` (`LDS.64`, 8 distinct `u`s per 16-lane half-warp over 16 bank pairs). Switching to pre-expanded `1 KiB` `uint4` (`LDS.128`) processes **4 quarters of 8 lanes**, leaving only **4 distinct `u`s** (`2 g × 2 t_half`) across **8 bank quads** per phase, further damped by `lut4_shared11`'s shared parity (`u_A & 1 == u_B & 1`), while cutting BF16 decode from `25` to `17` PTX/8w.
   - Across `P = 32..768` (`MT1`/`MT2`), Grouped MoE is `80–87%` HBM-bandwidth bound, so residual `LDS.128` latency is fully hidden. At `P = 768` `W13`, `mode 0` (`4 KiB` 4× rep4) confirms a real `+6.2 µs` (`+1.4%`) 0-way-conflict edge, but `mode 1` wins on short-K `W2` (`4×` smaller SMEM init) and wins decisively on `P = 1536` (`MT4`: **`634.9` vs `676.8 µs`**, **`+6.6%` on `W13`**) because `mode 1` eliminates `(u << 2) | copy4` address ALU (`-8` regs on `SM120` `MT4`) and fits `MT1`/`MT2` inside `32 KiB` SMEM while preserving `68 KiB` L1 cache.
   - **Full Head-to-Head Geomean**: `mode 1` achieves **`1.104×`** vs `lut5_sel` (`1.576×` vs `escape_int7_v2`, **`662.4 GB/s`** peak BW) vs `mode 0`'s `1.100×` (`1.568×`, `658.7 GB/s`). **`mode 1` (`1 KiB` pre-expanded BF16 `Blo/Bhi` SMEM) is selected as the default for BF16 Grouped MoE**, while **`mode 0` (`4 KiB` 8× replicated FP8 SMEM) is kept as the 0-conflict default for A-FP8 `LDS.64`**.
2. **SM86 Hardware Carveout & `MT4` SMEM Aliasing Discovery (Round 1 → Round 4)**:
   - On `SM86` (`100 KiB` unified L1/SMEM, discrete hardware buckets `{0, 8, 16, 32, 64, 100} KiB`), requesting `carveout = 25%` rounds down to `16 KiB`, throttling `6 KiB` CTAs to `2 CTAs/SM` (`-18%` to `-28%` regression on `W2`). Setting `35%` (`32 KiB` SMEM / `68 KiB` L1) for `MT1`/`MT4` and `50%` (`64 KiB` SMEM) for `4 KiB` `MT2` plus exact `union` SMEM aliasing on `MT4` (`10 KiB → 6 KiB`) recovered **`+83 µs`** on `P = 1536` `W13` while keeping `MT1/MT2` at `71–72` regs (`7 CTAs/SM` on `SM86`) and `74–82` regs (`5–6 CTAs/SM` on `SM120`).

---

## 5. SM86 Grouped MoE Head-to-Head Microbenchmark (`lut4_shared11` vs `lut5_sel` Gold vs `escape_int7_v2` Silver)

**Protocol**: Single `SM86 (20 GiB, 760 GB/s peak)`, `64 MiB` L2 cache flush before every timed call, CUDA event median over `50` iterations (`15` warmup). All three engines share identical 5-tensor `prebuilt_groups` (`skip_invalid_zero=True`). `lut4_shared11` runs default `lut_mode=1` (`4.34375 bpw` payload+sel, `NO_SINQ`, `0` pad); `lut5_sel` runs `g=64` Gold MoE (`5.0625 bpw` payload+sel, `NO_SINQ`, `0` pad; weight-byte ratio `lut4 / lut5 = 0.858`, theoretical max bandwidth speedup `1.165×`); legacy `escape_int7_v2` Silver runs realistic Silver distribution (`p4=55%, p5=35%, er=8%`, `~4.40 bpw`, with required `W13` SINQ `input_scale_2d` and `W2` `K=704→768` padding).

### 5.1 Gemma 4 26B (`E = 128`, `W13 [128, 1408, 2816]` + `W2 [128, 2816, 704]`, `top_k = 8`)

| Route | `P` (`U` Active) | `W13` `lut4` / `lut5` / `Esc7` | `W13` vs `lut5` | `W2` `lut4` / `lut5` / `Esc7` | `W2` vs `lut5` | **Total `lut4` / `lut5` / `Esc7`** | **vs `lut5` Gold** | **vs `Esc7` Silver** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `8` (`8`) | `42.0 / 43.0 / 61.3 µs` | `1.024×` | `23.6 / 23.6 / 41.0 µs` | `1.000×` | **`65.5 / 66.6 / 102.3 µs`** | `1.016×` | **`1.560×`** | `397.5 GB/s` (`52.3%`) |
| Uniform | `32` (`25`) | `93.2 / 104.5 / 149.5 µs` | `1.121×` | `52.2 / 56.3 / 87.0 µs` | `1.078×` | **`145.4 / 160.8 / 236.5 µs`** | **`1.106×`** | **`1.627×`** | `560.4 GB/s` (`73.7%`) |
| Uniform | `64` (`50`) | `169.0 / 193.5 / 257.0 µs` | `1.145×` | `93.2 / 102.4 / 144.4 µs` | `1.099×` | **`262.1 / 295.9 / 401.4 µs`** | **`1.129×`** | **`1.531×`** | `621.7 GB/s` (`81.8%`) |
| Uniform | `128` (`79`) | `256.0 / 295.9 / 405.5 µs` | `1.156×` | `138.1 / 155.7 / 232.3 µs` | `1.127×` | **`394.1 / 451.6 / 637.8 µs`** | **`1.146×`** | **`1.618×`** | `654.1 GB/s` (`86.1%`) |
| Uniform | `256` (`112`) | `357.4 / 415.7 / 569.3 µs` | `1.163×` | `195.6 / 217.1 / 332.3 µs` | `1.110×` | **`553.0 / 632.8 / 901.6 µs`** | **`1.144×`** | **`1.631×`** | **`662.4 GB/s` (`87.2%`)** |
| Uniform | `768` (`128`) | `428.0 / 479.2 / 738.8 µs` | `1.120×` | `246.8 / 264.1 / 402.4 µs` | `1.070×` | **`674.8 / 743.4 / 1141.2 µs`** | **`1.102×`** | **`1.691×`** | `627.8 GB/s` (`82.6%`) |
| Uniform | `1536` (`128`) | `661.9 / 727.5 / 1241.1 µs` | `1.099×` | `440.9 / 485.9 / 535.6 µs` | `1.102×` | **`1102.8 / 1213.4 / 1776.7 µs`** | **`1.100×`** | **`1.611×`** | `391.5 GB/s` (`51.5%`) |
| Zipf (`1.05`) | `8` (`5`) | `25.6 / 27.6 / 43.0 µs` | `1.080×` | `18.4 / 17.4 / 26.6 µs` | `0.944×` | **`44.0 / 45.1 / 69.6 µs`** | `1.023×` | **`1.581×`** | `370.5 GB/s` (`48.8%`) |
| Zipf (`1.05`) | `32` (`23`) | `85.0 / 95.2 / 126.0 µs` | `1.120×` | `48.0 / 52.2 / 73.2 µs` | `1.087×` | **`133.0 / 147.5 / 199.2 µs`** | **`1.108×`** | **`1.497×`** | `563.7 GB/s` (`74.2%`) |
| Zipf (`1.05`) | `64` (`25`) | `97.3 / 110.2 / 148.5 µs` | `1.132×` | `54.3 / 59.4 / 88.1 µs` | `1.094×` | **`151.6 / 169.6 / 236.5 µs`** | **`1.119×`** | **`1.561×`** | `539.9 GB/s` (`71.0%`) |
| Zipf (`1.05`) | `128` (`42`) | `161.8 / 186.4 / 251.9 µs` | `1.152×` | `90.1 / 99.3 / 149.5 µs` | `1.103×` | **`251.9 / 285.7 / 401.4 µs`** | **`1.134×`** | **`1.594×`** | `546.7 GB/s` (`71.9%`) |
| Zipf (`1.05`) | `256` (`60`) | `222.2 / 256.0 / 360.4 µs` | `1.152×` | `128.0 / 138.2 / 210.9 µs` | `1.080×` | **`350.2 / 394.2 / 571.4 µs`** | **`1.126×`** | **`1.632×`** | `563.9 GB/s` (`74.2%`) |
| Zipf (`1.05`) | `768` (`113`) | `464.9 / 526.3 / 801.8 µs` | `1.132×` | `275.4 / 295.9 / 442.4 µs` | `1.074×` | **`740.3 / 822.2 / 1244.2 µs`** | **`1.111×`** | **`1.681×`** | `506.4 GB/s` (`66.6%`) |
| Zipf (`1.05`) | `1536` (`126`) | `737.3 / 860.2 / 1373.2 µs` | **`1.167×`** | `489.5 / 567.3 / 604.2 µs` | **`1.159×`** | **`1226.8 / 1427.5 / 1977.4 µs`** | **`1.164×`** | **`1.612×`** | `346.6 GB/s` (`45.6%`) |

*Gemma 4 26B (`E=128`) Geomean*: **`1.108×`** across all `P` (**`1.124×`** across `P >= 32`) vs `lut5_sel` Gold MoE, and **`1.601×`** vs `escape_int7_v2` Silver.

### 5.2 Qwen4-35B-A3B (`E = 128`, `W13 [128, 1024, 2048]` + `W2 [128, 2048, 512]`, `top_k = 8`)

| Route | `P` (`U` Active) | `W13` `lut4` / `lut5` / `Esc7` | `W13` vs `lut5` | `W2` `lut4` / `lut5` / `Esc7` | `W2` vs `lut5` | **Total `lut4` / `lut5` / `Esc7`** | **vs `lut5` Gold** | **vs `Esc7` Silver** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `8` (`8`) | `21.6 / 24.6 / 38.9 µs` | `1.138×` | `16.4 / 15.4 / 23.6 µs` | `0.937×` | **`38.0 / 39.9 / 62.5 µs`** | `1.051×` | **`1.644×`** | `363.9 GB/s` (`47.9%`) |
| Uniform | `32` (`25`) | `53.2 / 59.4 / 85.0 µs` | `1.115×` | `31.7 / 32.8 / 47.1 µs` | `1.032×` | **`85.0 / 92.2 / 132.1 µs`** | **`1.084×`** | **`1.554×`** | `508.9 GB/s` (`67.0%`) |
| Uniform | `64` (`50`) | `96.3 / 108.5 / 153.6 µs` | `1.128×` | `54.3 / 59.4 / 82.4 µs` | `1.094×` | **`150.5 / 167.9 / 236.0 µs`** | **`1.116×`** | **`1.568×`** | `574.7 GB/s` (`75.6%`) |
| Uniform | `128` (`79`) | `142.3 / 162.8 / 210.9 µs` | `1.144×` | `78.8 / 87.0 / 116.7 µs` | `1.105×` | **`221.2 / 249.9 / 327.7 µs`** | **`1.130×`** | **`1.482×`** | `619.1 GB/s` (`81.5%`) |
| Uniform | `256` (`112`) | `196.6 / 226.3 / 301.0 µs` | `1.151×` | `111.6 / 118.8 / 159.7 µs` | `1.064×` | **`308.2 / 345.1 / 460.8 µs`** | **`1.120×`** | **`1.495×`** | **`631.5 GB/s` (`83.1%`)** |
| Uniform | `768` (`128`) | `231.4 / 259.1 / 374.2 µs` | `1.119×` | `138.2 / 143.4 / 201.7 µs` | `1.037×` | **`369.7 / 402.4 / 576.0 µs`** | **`1.089×`** | **`1.558×`** | `611.6 GB/s` (`80.5%`) |
| Uniform | `1536` (`128`) | `373.2 / 402.9 / 618.5 µs` | `1.080×` | `252.9 / 272.4 / 277.5 µs` | `1.077×` | **`626.1 / 675.3 / 896.0 µs`** | **`1.079×`** | **`1.431×`** | `370.5 GB/s` (`48.8%`) |
| Zipf (`1.05`) | `8` (`5`) | `16.4 / 17.4 / 27.6 µs` | `1.063×` | `14.2 / 12.3 / 17.4 µs` | `0.863×` | **`30.6 / 29.7 / 45.1 µs`** | `0.970×` | **`1.471×`** | `282.9 GB/s` (`37.2%`) |
| Zipf (`1.05`) | `32` (`23`) | `50.2 / 54.3 / 71.7 µs` | `1.082×` | `29.7 / 30.7 / 42.1 µs` | `1.034×` | **`79.9 / 85.0 / 113.8 µs`** | **`1.064×`** | **`1.425×`** | `498.5 GB/s` (`65.6%`) |
| Zipf (`1.05`) | `64` (`25`) | `57.3 / 63.5 / 81.9 µs` | `1.107×` | `32.8 / 34.8 / 46.1 µs` | `1.063×` | **`90.1 / 98.3 / 128.0 µs`** | **`1.091×`** | **`1.420×`** | `482.7 GB/s` (`63.5%`) |
| Zipf (`1.05`) | `128` (`42`) | `91.5 / 103.4 / 136.2 µs` | `1.130×` | `51.2 / 56.3 / 73.7 µs` | `1.100×` | **`142.7 / 159.7 / 209.9 µs`** | **`1.119×`** | **`1.471×`** | `513.1 GB/s` (`67.5%`) |
| Zipf (`1.05`) | `256` (`60`) | `123.9 / 140.3 / 193.5 µs` | `1.132×` | `71.7 / 75.8 / 105.5 µs` | `1.057×` | **`195.6 / 216.1 / 299.0 µs`** | **`1.105×`** | **`1.529×`** | `537.8 GB/s` (`70.8%`) |
| Zipf (`1.05`) | `768` (`113`) | `251.0 / 286.7 / 427.0 µs` | `1.142×` | `149.5 / 158.7 / 226.3 µs` | `1.062×` | **`400.5 / 445.4 / 653.3 µs`** | **`1.112×`** | **`1.631×`** | `500.1 GB/s` (`65.8%`) |
| Zipf (`1.05`) | `1536` (`126`) | `408.5 / 473.1 / 690.2 µs` | **`1.158×`** | `274.4 / 307.2 / 308.2 µs` | **`1.119×`** | **`682.9 / 780.3 / 998.4 µs`** | **`1.143×`** | **`1.462×`** | `334.7 GB/s` (`44.0%`) |

*Qwen4-35B-A3B (`E=128`) Geomean*: **`1.090×`** across all `P` (**`1.104×`** across `P >= 32`) vs `lut5_sel` Gold MoE, and **`1.508×`** vs `escape_int7_v2` Silver. *(The single `0.970×` sub-1.0 point is tiny `P=8, U=5` Zipf `W2` at `14.2` vs `12.3 µs`, a `1.9 µs` kernel-launch/init latency floor.)*

### 5.3 Gemma 4 26B Super-Expert-Adjusted (`E = 124`, Apples-to-Apples vs `lut5_sel` Gate 2)

| Route | `P` (`U` Active) | `W13` `lut4` / `lut5` / `Esc7` | `W2` `lut4` / `lut5` / `Esc7` | **Total `lut4` / `lut5` / `Esc7`** | **vs `lut5` Gold** | **vs `Esc7` Silver** | Eff. DRAM BW (`%` of `760`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform | `24` (`21`) | `80.9 / 90.1 / 128.0 µs` | `45.1 / 48.1 / 74.8 µs` | **`126.0 / 138.2 / 202.8 µs`** | **`1.098×`** | **`1.610×`** | `543.2 GB/s` (`71.5%`) |
| Uniform | `96` (`67`) | `220.2 / 253.9 / 367.6 µs` | `119.8 / 134.1 / 194.6 µs` | **`340.0 / 388.1 / 562.2 µs`** | **`1.142×`** | **`1.654×`** | `642.7 GB/s` (`84.6%`) |
| Uniform | `192` (`104`) | `333.7 / 388.1 / 525.3 µs` | `182.3 / 201.7 / 308.2 µs` | **`516.0 / 589.8 / 833.5 µs`** | **`1.143×`** | **`1.616×`** | **`658.3 GB/s` (`86.6%`)** |
| Uniform | `384` (`116`) | `374.8 / 431.7 / 630.8 µs` | `206.8 / 226.3 / 351.8 µs` | **`581.6 / 658.0 / 982.6 µs`** | **`1.131×`** | **`1.689×`** | `654.4 GB/s` (`86.1%`) |
| Uniform | `768` (`124`) | `418.8 / 466.9 / 720.9 µs` | `243.7 / 258.1 / 393.2 µs` | **`662.5 / 725.0 / 1114.1 µs`** | **`1.094×`** | **`1.682×`** | `619.8 GB/s` (`81.6%`) |
| Zipf (`1.05`) | `24` (`16`) | `63.5 / 69.6 / 96.3 µs` | `35.8 / 37.9 / 62.5 µs` | **`99.3 / 107.5 / 158.7 µs`** | **`1.082×`** | **`1.598×`** | `525.4 GB/s` (`69.1%`) |
| Zipf (`1.05`) | `96` (`38`) | `139.3 / 161.3 / 217.1 µs` | `78.7 / 86.0 / 124.4 µs` | **`218.0 / 247.3 / 341.5 µs`** | **`1.135×`** | **`1.567×`** | `570.6 GB/s` (`75.1%`) |
| Zipf (`1.05`) | `192` (`63`) | `217.1 / 249.9 / 342.0 µs` | `122.9 / 134.1 / 205.8 µs` | **`340.0 / 384.0 / 547.8 µs`** | **`1.130×`** | **`1.611×`** | `607.5 GB/s` (`79.9%`) |
| Zipf (`1.05`) | `384` (`79`) | `291.8 / 334.9 / 489.9 µs` | `173.1 / 185.3 / 283.6 µs` | **`464.9 / 520.2 / 773.5 µs`** | **`1.119×`** | **`1.664×`** | `560.3 GB/s` (`73.7%`) |
| Zipf (`1.05`) | `768` (`110`) | `453.6 / 512.0 / 789.5 µs` | `270.3 / 288.8 / 433.7 µs` | **`723.9 / 800.8 / 1223.2 µs`** | **`1.106×`** | **`1.690×`** | `504.4 GB/s` (`66.4%`) |

*Gemma 4 26B (`E=124`) Geomean*: **`1.118×`** (`1.082×–1.143×`) vs `lut5_sel` Gold MoE, and **`1.638×`** vs `escape_int7_v2` Silver.

---

## 6. Parity Suite, CUDA Graph Safety & Final Gate 2 Verdict

- **Automated Unit & GPU Suite (`tests/test_lut4_silver_gate2.py`)**: All **`7/7`** CPU + GPU tests pass:
  - Source layout (`<900` lines/file, zero `input_scale`, `TORCH_LIBRARY_FRAGMENT`), 512 B codebook SHA-256 verification, exact `556 B / N16×K64` byte ledger (`K = 704` verified `0` pad bytes), EP/TP zero-unpack slicing, and fail-closed `ptxas` evaluator.
  - GPU 0-ULP FP8/BF16 dequantization across `K ∈ {64, 96, 704, 1408, 2816}`, BF16 (`modes 0..3`) & A-FP8 (`modes 0..2`) Grouped MoE parity (`MT1`/`MT2`/`MT4`, degenerate `-1` slots, direct == `prebuilt_groups` bit-exact), and `torch.cuda.CUDAGraph` route-mutated replay (`cold → hot cnt=64 → all_invalid → cold`, bit-exact `torch.equal`).

| Gate 2 Criterion | Target | Measured | Status |
| :--- | :---: | :---: | :---: |
| 5-SM `ptxas` stack & spill (`sm_80..sm_120`) | `0 B` stack / `0 B` spill | **`0 B / 0 B` across all `69` entries + `27` helpers** | **PASS** |
| `SM120` Grouped MoE `MT1/MT2` register pressure | `<= 96` regs (target `<= 91`, `5+ CTAs/SM`) | **BF16 `74–82` regs (`mode 1`), A-FP8 `77–85` regs (`mode 0`) = `5–6 CTAs/SM`** | **PASS** |
| SMEM bank conflict resolution | Hard A/B proof, zero bandwidth loss | **4-mode A/B complete; `1 KiB` split-BF16 `LDS.128` wins (`662.4 GB/s`, `87.2%` peak)** | **PASS** |
| `SM86` Grouped MoE speedup vs `lut5_sel` Gold | Geomean `>= 1.05×` | **`1.104×` all (`1.124×` Gemma 4 `P>=32`, `1.104×` Qwen4 `P>=32`, max `1.167×`)** | **PASS** |
| `SM86` Grouped MoE speedup vs legacy `escape_int7_v2` Silver | Significantly faster | **`1.576×` overall geomean (`1.601×` Gemma 4, `1.508×` Qwen4, `1.638×` Gemma4 `E=124`)** | **PASS** |

**Final Gate 2 Verdict: UNCONDITIONAL GO** — `lut4_shared11` converts `-14.2%` routed-expert weight bytes into real positive wall-clock speedup over `lut5_sel` Gold MoE (`+10.4%` overall, `+12.4%` Gemma 4 `P>=32`, up to `+16.7%`) with zero spills and lower `SM120` register pressure (`82` vs `91` regs), ready for Gate 3 vLLM plugin / offline packer integration.
