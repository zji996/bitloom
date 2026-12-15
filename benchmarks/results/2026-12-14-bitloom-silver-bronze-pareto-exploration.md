# BitLoom Silver & Bronze — Sub-Gold Pareto Tier Architecture & Empirical Study

> **Date**: 2026-12-14 · **Status**: **Silver (`4.40 bpw`)** production-ready (`0` format/kernel changes, verified end-to-end on GPU); **Bronze (`3.58–3.80 bpw`)** algebraically & rate-distortion validated (`5/5` hard gates passed, awaiting CUDA kernel implementation).

---

## 1. The 3-Tier BitLoom Pareto Ladder (Gold / Silver / Bronze)

BitLoom preserves its strict single-pass orthogonal architecture while exposing three mathematically distinct Pareto operating points below `BF16 (16.0 bpw)`:

| Tier | Main-Plane Primitive | Target Dense bpw | Gemma 4 26B GPU Footprint | Qwen3.5-4B GPU Footprint | Physical Format / Kernel Delta | Target Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **BitLoom Gold v2** *(Default)* | `escape_int7_v2` (4b main + 4/5/6b tail) | `4.95 bpw` | `17.54 GiB` (`26.32 dB`) | `3.76 GiB` (`26.06 dB`) | Baseline Format v2 (`0.2`) | Near-BF16 flagship fidelity (`87/87 PASS`) |
| **BitLoom Silver** *(Ready)* | `escape_int7_v2` (`--target-bpw 4.40`, `γ=1.5` + floor-aware WF) | **`4.40 bpw`** *(tight: `4.25`)* | **`15.25 GiB`** *(≤ NVFP4 `15.29`!)* (`22.40–23.55 dB`) | **`3.53 GiB`** (`-27.4%` vs NVFP4) (`23.63 dB`) | **ZERO format / ZERO kernel changes** | Beat NVFP4 footprint & fidelity with existing v2 runtime |
| **BitLoom Bronze** *(Validated)* | `escape_int3` (**Scheme A 3-Word SWAR 3-bit main** + FP8-E4M3 3/4/5/6b tail) | **`3.58–3.80 bpw`** | **`12.98–13.59 GiB`** (`-11% ~ -15%` vs NVFP4) | **`3.28 GiB`** (`19.58–20.37 dB`) | Only **1** new lossy main-plane primitive | Ultra-compact single-card / edge deployment |

---

## 2. BitLoom Silver (`4.40 bpw`) — Real End-to-End GPU Proof (`Qwen3.5-4B`)

Using the exact same `builtin_multi_domain_v1` full-vocab benchmark on GPU (`format_version="0.2"`, zero kernel modifications, zero format changes — solely lowering `--target-bpw` with `γ=1.5` and 1-step closed-form L2 row-scale refinement):

| Tier / Format (`Qwen3.5-4B`) | Dense bpw | GPU Footprint | Dense SQNR | **PPL** | **ΔPPL vs BF16** | **KL Mean** | **Top-1 Match** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Master** | `16.00` | `8.680 GiB` | `∞` | `4.4543` | `+0.0000` | `0.0000` | `100.00%` |
| **BitLoom Gold v2** | `4.95` | `3.761 GiB` | `26.06 dB` | `4.4963` | `+0.0420` | **`0.0172`** | **`96.02%`** |
| **BitLoom Silver (`4.40`)** | **`4.40`** | **`3.531 GiB`** (`-27.4%` vs NVFP4) | **`23.63 dB`** | **`4.4832`** | **`+0.0289`** | `0.0605` | **`92.55%`** |
| **BitLoom Silver-Tight (`4.25`)** | **`4.25`** | **`3.469 GiB`** (`-28.6%` vs NVFP4) | `22.38 dB` | `4.4895` | `+0.0352` | `0.0663` | `91.89%` |
| **NVFP4 (W4A16 Marlin)** | `4.50` | `4.861 GiB` | — | `4.6074` | `+0.1531` | `0.0567` | `92.26%` |
| **NVFP4 (W4A4 Native)** | `4.50` | `4.861 GiB` | — | `4.7151` | `+0.2608` | `0.1111` | `89.00%` |

### Key Engineering Findings (Silver)
1. **`gamma = 1.5` + Closed-Form L2 Row-Scale Refinement**: Yields `+0.16 to +0.25 dB` over `γ=1.0` across `4.15–4.40 bpw` with strictly non-inferior `max_abs_err`.
2. **Physical-Floor-Aware Water-Filling (Gemma 4 `K=704` Cliff Fix)**: On Gemma 4 `experts.down_proj` (`K=704`, padded to `3×256=768`), the zero-escape physical floor is **`4.481 bpw`**. Naive uniform `4.40 bpw` starved `down_proj` to `0%` escapes (`17.06 dB` pure 4-bit RTN); floor-aware global water-filling assigns `down_proj >= 4.60 bpw` (`21.72 dB`) and absorbs the reduction in `gate_up_proj` (`K=2816`), recovering **`+0.65 dB` for free**.
3. **Full-Attention Protection**: Holding Full-Attention layers at `>= 4.60 bpw` (`24.84 dB`) under a global `4.40 bpw` budget costs only `-0.009 dB` weighted SQNR while *reducing* total MSE by `0.12%`.
4. **Throat Layer ROI**: Gemma 4 `embed_tokens` is `2.86%` of model VRAM (kept 0-ULP `bitmap_bf16_v2` under the `<3%` ROI rule); compressing its 120 MoE Super Experts with `bitmap_bf16_v2` (`11.32 bpw`, 0-ULP) saves `0.389 GiB`, pushing **Gemma 4 Silver to `15.247 GiB` — smaller than NVFP4 (`15.289 GiB`)**.

---

## 3. BitLoom Bronze (`3.58–3.80 bpw`) — Mathematical & Algebraic Validation

Empirical ablations across 31.4M real weights (`bench/ablate_bronze_3bit.py`, `bench/ablate_bronze_algebraic.py`, 23 unit tests PASS) established the winning Bronze architecture and eliminated dead-end alternatives:

| Candidate Architecture | bpw @ Sweet Spot | SQNR (`Qwen3.5-4B` / `Gemma 4`) | Register / SWAR Cost | Verdict |
| :--- | :---: | :---: | :--- | :---: |
| **Scheme A: 3-Word SWAR 3-bit Main (`32w = 3×u32`) + FP8-E4M3 3/4/5/6b Tail (`B1`/`B5`)** | **`3.58–3.80`** | **`19.58–20.37 dB`** (mixed 3/4b convex hull) | BF16 `+2.25 PTX/8w` (`-25%` HBM); **FP8 `6.25 PTX/8w` (`2.08×` faster than 4-bit via single `prmt.b32`!)**; zero-unpack `TP=2/4` slicing | **GO (5/5 hard gates PASS)** |
| **Non-Uniform FP8-E4M3 Tail (`B1` 2-inst ALU isomorphism)** | `3.58` | `+0.10 dB` over uniform tail | `fp8 = (neg<<7) \| (0x48 + j + min(j,4))` (2 PTX instructions, zero LUT!) | **GO (Adopted in Bronze)** |
| **Compact Tail Block (`k_group=64` for `K=704`)** | `-0.091 bpw` | Eliminates `K=704` pad waste | Zero runtime branch overhead | **GO (Adopted in Bronze)** |
| `Base-6 (6^3)` / `Base-5` / `2w7b` | `3.3–3.7` | Below Pareto frontier | Division / modulo / cross-word shift tax | **NO-GO (Eliminated)** |
| `H2` / `H4` Micro-Hadamard | `3.60` | `+0.01 dB` (noise) | Extra butterfly + breaks zero-Hadamard rule | **NO-GO (Eliminated)** |
| Integer `D4` Lattice + Escape | `3.50` | `4×` vector escape tax | Worse than scalar 3-bit + escape | **NO-GO (Eliminated)** |
| Half-Integer `D4 + 1/2` (`11b/4w = 2.75 bpw`) | `3.10–3.35` | `+0.6–0.8 dB` below `3.35 bpw` | Non-trivial 4D coset decode | **Research Reserve (Sub-3.35 bpw)** |
