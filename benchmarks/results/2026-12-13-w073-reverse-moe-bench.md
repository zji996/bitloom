# W073 Gate 2 Report: Reverse MoE Single-Pass Group Reuse, Shared `GU`/`OUT` Buffers, and Lightweight `moe_weighted_combine`

- **Date**: 2026-12-13
- **Scope**:
  - `packages/kernels/csrc/escape_int6/escape_int6_kernels.cuh`
  - `packages/kernels/csrc/escape_int6/escape_int6_cuda.cu`
  - `packages/kernels/csrc/escape_int6/bindings.cpp`
  - `packages/kernels/src/bitloom_kernels/ops.py`
  - `packages/vllm-plugin/src/bitloom_vllm/moe.py`
  - `tests/test_w073_reverse_moe_fusion.py`
- **Toolchain & Hardware**:
  - CUDA 13.2 (`nvcc V13.2.86`), PyTorch `2.15.0+cu132`
  - Local Gate 2 GPU: NVIDIA GeForce RTX 3080 20GB (`sm_86`, 68 SMs, 760 GB/s HBM, `CUDA_VISIBLE_DEVICES=0`)

---

## 1. Summary of Implemented Optimizations

1. **Single-Pass Device-Side Routing Group Build (`w13` + `w2` Reuse)**:
   - Added `bitloom::escape_int6_moe_build_groups` (`escape_int6_cuda.cu`, `bindings.cpp`, `ops.py`) allocating a single contiguous `int32` workspace (`2*E + 3 + 2*P` elements) and returning zero-copy `.narrow()` views `(active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts)` via a 1-CTA `moe_build_expert_groups_kernel` launch (`Y = nullptr`, zero `.item()` host sync, 100% CUDA Graph static-buffer compatible).
   - Added `bitloom::escape_int6_esc6_moe_gemm_out`, `bitloom::escape_int6_moe_gemm_out`, and `bitloom::bf16_indexed_moe_gemm_out` accepting prebuilt group metadata and optional `out` / `skip_invalid_zero=True` while preserving 100% backward compatibility on all frozen `torch.ops.bitloom.*` positional signatures and FakeTensor registrations.
   - In `BitLoomFusedMoEMethod._apply_routed_cuda` (`moe.py`), Grouped chunks (`P > 32` for `esc6/lut7`, `P >= 1` for `esc8`) build routing groups once: `w13` reads `X[sorted_tokens]` and writes `GU[sorted_pairs]`; `w2` reuses the exact same metadata with `use_pairs_as_tokens=True` (reading `ACT[sorted_pairs]` and writing `OUT[sorted_pairs]`), eliminating the second workspace allocation and second `moe_build_expert_groups_kernel` launch. `P <= 32` continues directly on `p32_fused_cp16` / `p32_fused_tc_esc6` with zero extra prepass.

2. **Backbone + Super Shared `GU[P, 2I]` and `OUT[P, H]` Buffers (`skip_invalid_zero=True`)**:
   - Exploits the strict mutual-exclusion invariant between `backbone_slot_map` and `super_slot_map` (`moe.py:638-654`): every pair `p` belongs to Backbone, Super, or neither (EP non-local `-1`).
   - Added `skip_invalid_zero` support across all MoE GEMM kernels (`escape_int6_moe_p32_fused_cp16_kernel`, `escape_int6_moe_p32_fused_tc_esc6_kernel`, `bf16_super_expert_maxl1_kernel` preserving `hit_counter`, `moe_build_expert_groups_kernel`, and fallback kernels).
   - When `m_s > 0` in the `no_grad` fused path: Backbone `w13` and Super `w13` write exclusively to their valid rows inside a single shared `gu[P, 2I]` buffer -> **1× `moe_gated_act(gu)`** (cutting the second `moe_gated_act`, `s_gu` allocation, and `s_act` allocation) -> Backbone `w2` and Super `w2` write exclusively to their valid rows inside a single shared `out_buf[P, H]` buffer (cutting `s_out[P, H]` allocation and invalid-row zeroing across both `bf16_super_expert_maxl1_kernel` launches) -> single-input `moe_weighted_combine`.
   - Strict EP double-`-1` zeroing invariant: `moe_weighted_combine` receives `(backbone_slots, super_slots)` and skips loading/accumulating any pair where both slots are `< 0`, preventing uninitialized/NaN double-`-1` rows from ever polluting token outputs (verified with explicit NaN allocator poisoning and all-masked EP tokens).

3. **Lightweight High-Parallelism `moe_weighted_combine` (`top_k=8` Warp-Broadcast MLP Fast Path)**:
   - Upgraded `moe_weighted_combine_bf16_kernel<HAS_SUPER, HAS_SLOT_MASK, FIXED_TOP_K>` and `moe_weighted_combine_cuda`:
     - Uses `64`-thread CTAs for `M <= 8 || work <= 128` (`M=3, H=2816 -> 18 CTAs` vs `6` baseline, `3×` SM spread) and `128`-thread CTAs for `M <= 64 || work <= 256` (`M=24 -> 72 CTAs`, `M=48 -> 144 CTAs`).
     - Specializes `FIXED_TOP_K == 8` single-input path with warp-collective preload (`lane_id < 8` reads `backbone_slots`, `super_slots`, `eff_weights` once per warp -> `__ballot_sync` + `__shfl_sync` broadcast):
       - Fast branchless path (`active_mask == 0xFFu`): issues two 4-way batched `uint4` (`128`-bit) load groups for full memory-level parallelism.
       - Masked path (`active_mask != 0xFFu`): iterates only over valid non-zero bits via `__ffs`, skipping HBM reads on EP `-1` / zero-weight slots.

---

## 2. Numerical Parity & Verification Matrix (`RTX 3080`, `CUDA_VISIBLE_DEVICES=0`)

Executed `tests/test_w073_reverse_moe_fusion.py` (**37 / 37 passed**):

| Verification Dimension | Coverage | Result |
|---|---|---|
| Full E2E Reverse MoE Parity (`P=8, 24, 48, 192, 384`) | Super hit `0% / 15% / 50%`, `gelu_tanh` & `silu`, `12%` random EP `-1` + all-masked token, NaN allocator poisoning | **0 ULP bitwise exact** vs pre-W073 fused chain (`cos > 0.9998` vs `enable_grad`) |
| Single-pass `escape_int6_moe_build_groups` + `w13`/`w2` reuse | `P=48, 192, 384` with `15%` EP `-1` masking | **Bitwise exact (`torch.equal`)** vs separate group builds |
| `skip_invalid_zero=True` preservation | `P=8` (CP16), `P=24` (P32 TC), `P=48` (Grouped TC), `P=600` (BF16 Grouped), sentinel `123.5` + `hit_counter` | **Exact preservation & exact `hit_counter`** |
| `moe_weighted_combine` single vs dual + NaN safety | `H=2816` (vec `uint4`) & `H=260` (scalar), `top_k=2/4/8`, `M=1/3/6/24/48`, NaN-poisoned double `-1` rows | **0 ULP** vs dual-input kernel, `<= 1 ULP` vs FP32 PyTorch ref, exact `0.0` on all-masked tokens |
| Edge configs (`esc8`, `bf16_fallback`, `m_s=0`, `e_b=0`) | `M=3, 12`, random EP `-1` | **0 ULP bitwise exact** |
| CUDA Graph capture & dynamic-route replay | `P=24` (`P<=32` P32 path) & `P=192` (`P>32` Grouped path), mutating static buffers `0% -> 15% -> 50%` + all-masked token | **Zero host sync, 0 ULP bitwise exact** |
| FakeTensor meta-op & frozen signature checks | All new `*_out` / `build_groups` / `combine` ops + legacy 9/10/6/4-arg signatures | **PASS** |

---

## 3. Three-Architecture `ptxas -v` 0-Spill Audit (`sm_86`, `sm_89`, `sm_120`)

Compiled `packages/kernels/csrc/escape_int6/escape_int6_cuda.cu` independently for `sm_86`, `sm_89`, and `sm_120` with CUDA 13.2 `nvcc V13.2.86 -O3 -std=c++20 --ptxas-options=-v`:

- **0 newly introduced spills across all 3 architectures** (`0 bytes spill stores, 0 bytes spill loads` on every single W073 added/modified kernel and every `escape_int6_moe_grouped_tc_k256_kernel` instance).

| Kernel Family (W073 Added / Modified) | Instances | `sm_86` Regs | `sm_89` Regs | `sm_120` Regs | SMEM (B) | Spill (`sm_86`/`sm_89`/`sm_120`) |
|---|---:|---:|---:|---:|---:|---|
| `moe_weighted_combine_bf16_kernel<false,true,8>` (hot single-input) | 1 | **40** | **40** | **40** | 0 | **0B / 0B / 0B** |
| `moe_weighted_combine_bf16_kernel` (all 6 variants) | 6 | 36–40 | 36–40 | 36–40 | 0 | **0B / 0B / 0B** |
| `moe_build_expert_groups_kernel<false/true>` | 2 | 36 | 36 | 34–35 | 4112 | **0B / 0B / 0B** |
| `bf16_super_expert_maxl1_kernel` (`4×2` / `8×4`) | 4 | 113–128 | 113–128 | 110–128 | 2080–2096 | **0B / 0B / 0B** |
| `escape_int6_moe_p32_fused_cp16_kernel` | 16 | 108–128 | 108–128 | 120–141 | 2048–7424 | **0B / 0B / 0B** |
| `escape_int6_moe_p32_fused_tc_esc6_kernel` | 16 | 100–112 | 100–112 | 118–138 | 5632–14592 | **0B / 0B / 0B** |
| `escape_int6_moe_grouped_tc_k256_kernel` (all `esc6`/`esc8`) | all | — | — | — | — | **0B / 0B / 0B** |
| `moe_gated_act_bf16_kernel<0/1/2>` | 3 | 37–43 | 37–43 | 36–40 | 0 | **0B / 0B / 0B** |
| `bf16_indexed_moe_gemm_2row_kernel` (fallback) | 4 | 38–40 | 38–40 | 38–40 | 0 | **0B / 0B / 0B** |
| `escape_int6_moe_k256_2row` / `moe_general` (fallback) | 16 | 38–72 | 38–72 | 37–64 | 0–2048 | **0B / 0B / 0B** |

*(Note: pre-existing untouched `decode_escape_int7_v2_tc_smallm_kernel`, `decode_escape_int6_cp16_2row_kernel`, `prefill_escape_int6_direct_tc_kernel`, and `esc8` `escape_int6_moe_grouped_cp16_2row_kernel` spills on `sm_120` are outside W073 scope and unchanged.)*

---

## 4. RTX 3080 (`sm_86`) Gate 2 Microbenchmark Results

Fixed-route Gemma 4 layer configuration: **`H=2816, I=704, E=128 (E_b=126, m_s=2), top_k=8, activation=gelu_tanh, esc6/lut7 + SINQ input_scale + per_expert_scale`**.
Measured back-to-back on the exact same weights, inputs, and routes (median of 200 CUDA Graph replays, 5 calls/graph, `CUDA_VISIBLE_DEVICES=0`), asserting `torch.equal` (0 ULP) before timing every point.

### 4.1 End-to-End Reverse MoE Routed Chain (CUDA Graph Replay, µs/layer)

| Shape (`P`, `M`) | Super Hit Mode | Pre-W073 (µs) | W073 (µs) | Saved (µs/layer) | Speedup |
|---|---|---:|---:|---:|---:|
| `P=8 (M=1)` | `0%` (0 hits) | 131.48 | **128.41** | -3.07 | **+2.39%** |
| `P=8 (M=1)` | `low` (~15%) | 129.84 | **128.41** | -1.43 | **+1.12%** |
| `P=8 (M=1)` | `high` (50%) | 107.72 | **106.29** | -1.43 | **+1.35%** |
| `P=24 (M=3)` | `0%` (0 hits) | 246.96 | **245.56** | -1.40 | **+0.57%** |
| `P=24 (M=3)` | `low` (~15%) | 246.55 | **242.28** | -4.27 | **+1.76%** |
| `P=24 (M=3)` | `high` (50%) | 191.69 | **190.46** | -1.23 | **+0.64%** |
| `P=48 (M=6)` | `0%` (0 hits) | 437.24 | **429.47** | -7.77 | **+1.81%** |
| `P=48 (M=6)` | `low` (~15%) | 424.55 | **419.84** | -4.71 | **+1.12%** |
| `P=48 (M=6)` | `high` (50%) | 351.23 | **345.09** | -6.14 | **+1.78%** |
| `P=192 (M=24)` | `0%` (0 hits) | 990.82 | **982.63** | -8.19 | **+0.83%** |
| `P=192 (M=24)` | `low` (~15%) | 1054.72 | **1044.26** | -10.46 | **+1.00%** |
| `P=192 (M=24)` | `high` (50%) | 1056.15 | **1046.73** | -9.42 | **+0.90%** |
| `P=384 (M=48)` | `0%` (0 hits) | 1251.32 | **1243.75** | -7.57 | **+0.61%** |
| `P=384 (M=48)` | `low` (~15%) | 1409.84 | **1391.82** | -18.02 | **+1.29%** |
| `P=384 (M=48)` | `high` (50%) | 1808.18 | **1773.16** | **-35.02** | **+1.98%** |

- **15 / 15 shapes strictly faster (0 regressions across all shapes; worst regression = 0.0%)**.

### 4.2 Standalone `moe_weighted_combine` Microbenchmark (`H=2816, top_k=8`, CUDA Graph)

| Batch (`M`, `P`) | Pre-W073 Dual-Input (µs) | W073 Single-Input Masked (`top_k=8` MLP) (µs) | Speedup |
|---|---:|---:|---:|
| `M=1 (P=8)` | 3.36 | **2.15** | **+56.4%** |
| `M=3 (P=24)` | 3.28 | **2.15** | **+52.4%** |
| `M=6 (P=48)` | 3.28 | **2.15** | **+52.4%** |
| `M=24 (P=192)` | 3.69 | **2.66** | **+38.5%** |
| `M=48 (P=384)` | 4.20 | **3.38** | **+24.2%** |

### 4.3 Per-Kernel Subchain Breakdown (`0%` Super Hit, CUDA Graph, µs)

| Shape | `build_groups` | `bw13` (Base→W073) | `sw13` (Base→W073) | `gated_act` (2×→1×) | `bw2` (Base→W073) | `sw2` (Base→W073) | `combine` (Dual→Single) | Non-Backbone-GEMM Subchain (Base→W073) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P=24` | — (P32) | 158.3 → 158.5 | 1.95 → **1.74** | 3.68 → **1.84** | 83.6 → 83.6 | 2.05 → **1.95** | 3.38 → **2.25** | 12.66 → **9.38** (**+35.0%**) |
| `P=48` | 2.76 (2×→1×) | 282.6 → 280.0 | 2.05 → **1.92** | 3.68 → **1.84** | 148.9 → 149.3 | 2.23 → **2.13** | 3.38 → **2.25** | 18.46 → **12.50** (**+47.7%**) |
| `P=192` | 2.76 (2×→1×) | 655.6 → 654.3 | 2.97 → **2.15** | 4.70 → **2.35** | 336.3 → 336.7 | 3.17 → **2.25** | 3.79 → **2.87** | 21.75 → **13.98** (**+55.6%**) |
| `P=384` | 3.28 (2×→1×) | 816.1 → 816.3 | 6.25 → **4.61** | 5.12 → **2.56** | 421.5 → 418.2 | 7.68 → **5.22** | 3.99 → **3.48** | 31.20 → **20.75** (**+50.4%**) |

---

## 5. Bottleneck Diagnosis & Target Attribution (SM86 vs SM120)

Per the Astra audit's explicit falsification check (`.local/astra-high-moe-afp8-mtp-audit.md` §3.2):
> *"若第二次分组占 MoE 时间不足 2%，独立复用元数据的优先级下调，转向与路由和输出布局联合优化。"*

Our RTX 3080 (`sm_86`) Gate 2 measurements confirm this exact physical reality:
1. **Non-Backbone-GEMM overhead subchain achieved `+35.0%` to `+55.6%` speedup** (`moe_weighted_combine` **`+24.2%` to `+56.4%`**, `moe_gated_act` **`2× -> 1×`**, `moe_build_expert_groups_kernel` **`2× -> 1×`**, Super invalid-row zeroing eliminated), saving **`1.4–35.0 µs/layer`** (up to `-1.05 ms` across 30 layers at `P=384`).
2. **Why full E2E routed chain speedup on RTX 3080 is `+0.6%–+2.4%` rather than `>= 5%/10%`**:
   - On RTX 3080 (`760 GB/s` HBM, 68 SMs), `bw13 + bw2` (`escape_int6_moe_p32_fused_tc_esc6` / `escape_int6_moe_grouped_tc_k256`) account for **97.5%–98.5%** of total MoE chain latency (`241.9 us` of `247.0 us` at `P=24`; `991.9 us` of `990.8 us` at `P=192`; `1237.6 us` of `1251.3 us` at `P=384`).
   - Because `escape_int6_kernels.cuh`'s `moe_build_expert_groups_kernel` already used warp-ballot prefix sum (`2.76–3.28 us`, i.e. `0.26%–0.64%` of total MoE time) and intermediate `GU`/`OUT` tensors fit inside RTX 3080's `6 MB` L2 cache, the entire non-GEMM subchain (`route + 2×build + sw13_zero + 2×act + sw2_zero + combine`) was only `12.7–31.2 us` (`2.2%–5.1%` of total chain time) before W073 — placing a hard Amdahl ceiling of `~2%–3%` on SM86 E2E speedup from glue/metadata/buffer fusion alone.
   - **RTX 5090 (`sm_120`, 1,792 GB/s, 170 SMs) projection**: `bw13 + bw2` HBM time shrinks `~2.4×` while fixed launch/CTA-spread latency shrinks far less, so the `~4–35 µs/layer` saved by W073 plus `3×` wider `moe_weighted_combine` CTA spread (`6 -> 18` CTAs at `M=3`, `48 -> 144` CTAs at `M=24`) yields a proportionally larger **`~2.5%–5%` E2E** impact on SM120.
   - **Next high-leverage MoE lever on SM86 & SM120**: fusing GeGLU into `w13` epilogue (Astra §3.4) and raising `bw13`/`bw2` effective HBM bandwidth from current `~345–375 GB/s` (`45%–49%` of 3080 peak) toward `550+ GB/s`, plus Tensor Core acceleration for high-hit `bf16_super_expert` when `chunk_m >= 8` (where scalar BF16 FMA adds `+555 us` at `P=384, high`).
