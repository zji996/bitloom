# W076 Report: Dual-GPU `EP=2` Offline Expert Load-Balancing Partitioner, Routing Skew Simulation, and `moe_weight_loader` Integration

- **Date**: 2026-12-13
- **Scope**:
  - `packages/vllm-plugin/src/bitloom_vllm/ep_balance.py`
  - `packages/vllm-plugin/src/bitloom_vllm/moe_weight_loader.py`
  - `packages/vllm-plugin/src/bitloom_vllm/moe.py`
  - `packages/vllm-plugin/tests/test_w076_ep_balance.py`
  - `tests/test_w076_ep_balance.py`
- **Target Model & Hardware**:
  - Gemma 4 26B-A4B (`30` MoE layers, `H=2816, I=704, E=128, top_k=8, m_s=2, activation=gelu_tanh`, BitLoom Gold `escape_int7` `esc6/lut7` backbone + `16 bpw` BF16 Super Experts)
  - Local Gate 2 GPU: 2× NVIDIA GeForce RTX 3080 20GB (`sm_86`, 68 SMs, 760 GB/s HBM per card, `EP=2` → `64` experts/card)

---

## 1. Architecture & Algorithm Summary

In replicated-input `EP=2` execution (`hidden_states` and Router replicated across both ranks -> local non-owned experts masked to `-1` in `bitloom_backbone_slot_map` / `bitloom_super_slot_map` -> local Reverse MoE FFN -> `AllReduce`), per-layer wall-clock latency is gated by the **slower rank** $t_{\text{EP2}} = \max(t_{\text{rank }0}, t_{\text{rank }1})$. Under a naive binomial model at `M=3, top_k=8` (`P=24`), even uniform i.i.d. routing has $\sigma = \sqrt{24 \times 0.25} \approx 2.45$ (`15:9` split = `+25%` pair excess on the slow card), while real MoE workloads exhibit heavy-tailed Zipf popularity, `3.14×` heavier BF16 Super Experts (`11.89 MB` vs `3.78 MB` `escape_int7` backbone), and semantic intra-token / intra-MTP-tree co-occurrence clusters.

### 1.1 Zero-Format-Change Joint Objective & 2-opt Local Search (`ep_balance.py`)

Given per-layer calibration routing statistics `(freq[E], cooccur[E, E], expert_bytes[E], super_experts)` and `ep_size` ($R \ge 2$, $E \bmod R = 0$), `balance_layer_experts` solves for a pure expert-to-rank permutation `ep_expert_to_rank[layer][expert_id] -> rank` without altering any packed tensor encoding:

1. **Hard Capacity & Super Dispersion Constraints**:
   - Every rank receives **strictly** $E / R$ experts (`64` experts/card for Gemma 4 `E=128, EP=2`).
   - Lossless BF16 Super Experts (`m_s`) are strictly evenly dispersed across ranks ($\max_r s_r - \min_r s_r \le 1$, enforcing **`1` Super + `63` Backbone per card** across all `30 / 30` layers when `m_s=2, EP=2`, eliminating the `49.6%` single-card Super colocation rate of random sharding).
2. **Joint Objective**:
   $$J(r) = w_{\text{freq}} S_R \sum_{r=0}^{R-1}\left(F_r - \frac{1}{R}\right)^2 + w_{\text{byte}} S_R \left[\sum_{r=0}^{R-1}\left(D_r - \frac{1}{R}\right)^2 + \beta_{\text{static}}\sum_{r=0}^{R-1}\left(B_r - \frac{1}{R}\right)^2\right] + w_{\text{cooccur}} \sum_{r=0}^{R-1}\sum_{\substack{i < j \\ i,j \in S_r}} \hat{C}_{ij}$$
   where $F_r$ is normalized expected hit share, $D_r$ is dynamic byte-read share ($f_e \cdot b_e$), $B_r$ is static HBM byte share ($b_e$), $S_R = 25 R^2$ aligns dimensionless variance with linear co-occurrence share, and $\hat{C}_{ij}$ blends pair co-occurrence with byte-weighted co-occurrence $\sqrt{b_i b_j} C_{ij}$. Splitting co-occurring cliques `50:50` across ranks induces negative cross-rank load covariance (antithetic variates), pushing step-to-step variance below uniform random sharding.
3. **Two-Phase Deterministic Solver**:
   - **Phase 1**: Largest-cost-first greedy seeding placing Super Experts across minimum-Super-count ranks first, followed by Backbone Experts minimizing marginal $\Delta J(e \to r)$.
   - **Phase 2**: Vectorized NumPy 2-opt cross-rank pairwise swap local search evaluating the full $(E/R) \times (E/R)$ $\Delta J(u \leftrightarrow v)$ matrix per step under capacity- and Super-count-preserving masks.
   - **Solver Speed**: Solves all **30 layers × 128 experts** of Gemma 4 in **`~151 ms` total (`5.0 ms/layer`)** on a single CPU thread with 100% deterministic output (`ep_balance_plan.json`).

### 1.2 Zero-Repack `moe_weight_loader.py` & `moe.py` Integration

- `register_offline_moe_parameters` and `_resolve_moe_parallel_topology` (`moe_weight_loader.py`) accept optional `ep_expert_to_rank`, `ep_balance_plan`, or `checkpoint_dir` (auto-discovering `<checkpoint_dir>/ep_balance_plan.json` or `BITLOOM_EP_BALANCE_PLAN`).
- When present and `plan.ep_size == ep_size`, `validate_expert_to_rank_map` strictly verifies `{0..E-1} <-> {(rank, local_slot)}` balanced bijection, rank bounds `[0, ep_size)`, and per-rank count `== E // ep_size`, taking precedence over vLLM's default sequential `layer._expert_map` and populating non-contiguous `local_b_ckpt_indices`, `local_s_ckpt_indices`, `bitloom_backbone_slot_map`, and `bitloom_super_slot_map` (`-1` on non-local experts).
- **100% Backward Compatibility**: Checkpoints without `ep_balance_plan.json` (or loaded under a different `ep_size`, such as `EP=1` single-GPU or `EP=4`) transparently fall back to the existing sequential / `_expert_map` partition; malformed or unbalanced maps raise `ValueError` immediately.
- **Zero W073 Execution-Chain Modification**: `BitLoomFusedMoEMethod.apply` (`moe.py`) remains completely untouched.

---

## 2. 30-Layer Gemma 4 (`E=128, top_k=8, m_s=2`) Held-Out Routing Skew Simulation

All 30 layers were calibrated once on a 1,024-step `M=3 (MTP=2)` calibration stream (`route_seed = 1000 + layer`) to produce a single frozen `ep_balance_plan.json`, and then evaluated with **zero re-solving** on held-out 1,500-step evaluation streams (`route_seed = 9000 + 100*M + layer`) across all three decode/verify batch regimes:
- **`M=1 (P=8)`**: Single-request standard decode (`1` token × `top_k=8`).
- **`M=3 (P=24)`**: Single-request `MTP=2` speculative verify (`1` target + `2` draft tokens × `top_k=8`, sharing intra-tree topic stickiness `0.85`).
- **`M=24 (P=192)`**: Batched `B=8, MTP=2` verify (`8` independent 3-token draft trees × `top_k=8`).

Metrics reported are 30-layer means (plus worst-layer P95) of **Pair Straggler Ratio** ($\max_r L_{t,r}^{\text{pair}} / \bar{L}_t^{\text{pair}}$), **HBM Byte-Read Straggler Ratio** ($\max_r L_{t,r}^{\text{bytes}} / \bar{L}_t^{\text{bytes}}$, accounting for unique active expert weight reads `3.78 MB` Backbone vs `11.89 MB` Super), **Super Single-Card Concentration Rate** (fraction of multi-Super steps where 100% of Super hits land on one GPU), and **Same-Rank Co-occurrence Share** (random expectation $= 63/127 \approx 0.4961$).

### 2.1 Regime A: Realistic Clustered Zipf + Domain Index Locality + MTP=2 Co-Occurrence (Code / Prose / VQA)

| Batch Regime | Partition Strategy | Pair Skew P50 | Pair Skew P95 (30L Mean / Worst Layer) | Byte-Read Skew P50 / P95 | Super 1-Card Rate | Super Cumulative Rank Skew | Same-Rank Co-occur Share |
|---|---|---:|---:|---:|---:|---:|---:|
| **`M=1 (P=8)`** | Default Sequential `[0..63 \| 64..127]` | 1.5750 | 2.0000 / 2.0000 | 1.5900 / 2.0000 | 50.0% | 1.514× | 0.6684 |
| **`M=1 (P=8)`** | Random Balanced (`64 vs 64`) | 1.2500 | 1.6833 / 1.7500 | 1.2559 / 1.7158 | 56.7% | 1.577× | 0.4965 |
| **`M=1 (P=8)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.2500** | **1.5000 / 1.5000** | **1.2407 / 1.6035** | **0.0%** | **1.029×** | **0.4778** |
| **`M=3 (P=24, MTP=2)`** | Default Sequential `[0..63 \| 64..127]` | 1.5833 | 1.8446 / 1.9167 | 1.4690 / 1.8022 | 63.2% | 1.504× | 0.6519 |
| **`M=3 (P=24, MTP=2)`** | Random Balanced (`64 vs 64`) | 1.1750 | 1.4667 / 1.5833 | 1.1792 / 1.4628 | 68.4% | 1.572× | 0.4960 |
| **`M=3 (P=24, MTP=2)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.0833** | **1.3333 / 1.3333** | **1.1213 / 1.3610** | **26.5%** | **1.011×** | **0.4803** |
| **`M=24 (P=192, B=8 MTP=2)`** | Default Sequential `[0..63 \| 64..127]` | 1.3950 | 1.6282 / 1.6672 | 1.2139 / 1.3863 | 50.0% | 1.502× | 0.5788 |
| **`M=24 (P=192, B=8 MTP=2)`** | Random Balanced (`64 vs 64`) | 1.0872 | 1.2038 / 1.3438 | 1.0622 / 1.1517 | 56.7% | 1.568× | 0.4968 |
| **`M=24 (P=192, B=8 MTP=2)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.0417** | **1.1160 / 1.1250** | **1.0367 / 1.1071** | **0.1%** | **1.005×** | **0.4914** |

### 2.2 Regime B: Mild Drift + Moderate Co-Occurrence Baseline (Astra §6.3 Reference Regime)

| Batch Regime | Partition Strategy | Pair Skew P50 | Pair Skew P95 (30L Mean / Worst Layer) | Byte-Read Skew P50 / P95 | Super 1-Card Rate | Same-Rank Co-occur Share |
|---|---|---:|---:|---:|---:|---:|
| **`M=1 (P=8)`** | Default Sequential `[0..63 \| 64..127]` | 1.2875 | 1.7500 / 1.7500 | 1.3487 / 1.8123 | 50.0% | 0.5488 |
| **`M=1 (P=8)`** | Random Balanced (`64 vs 64`) | 1.2500 | 1.7083 / 1.7500 | 1.2528 / 1.7165 | 56.7% | 0.4959 |
| **`M=1 (P=8)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.2500** | **1.5837 / 1.7500** | **1.2454 / 1.6330** | **0.0%** | **0.4893** |
| **`M=3 (P=24, MTP=2)`** | Default Sequential `[0..63 \| 64..127]` | 1.3306 | 1.6281 / 1.6667 | 1.2749 / 1.5936 | 63.1% | 0.5435 |
| **`M=3 (P=24, MTP=2)`** | Random Balanced (`64 vs 64`) | 1.1694 | 1.4279 / 1.5000 | 1.1637 / 1.4319 | 68.0% | 0.4966 |
| **`M=3 (P=24, MTP=2)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.1556** | **1.3557 / 1.4167** | **1.1269 / 1.3688** | **26.4%** | **0.4905** |
| **`M=24 (P=192, B=8 MTP=2)`** | Default Sequential `[0..63 \| 64..127]` | 1.2127 | 1.3774 / 1.4167 | 1.1055 / 1.2116 | 50.0% | 0.5196 |
| **`M=24 (P=192, B=8 MTP=2)`** | Random Balanced (`64 vs 64`) | 1.0729 | 1.1778 / 1.2917 | 1.0514 / 1.1291 | 56.7% | 0.4965 |
| **`M=24 (P=192, B=8 MTP=2)`** | **BitLoom `ep_balance` (Greedy + 2-opt)** | **1.0438** | **1.1330 / 1.1458** | **1.0348 / 1.1010** | **0.1%** | **0.4936** |

**Key Observations**:
1. **Sub-Random Same-Rank Co-Occurrence**: Across every regime and every batch size, `ep_balance` pushes same-rank co-occurrence strictly below the uniform random expectation `63 / 127 = 0.4961` (`0.4778`–`0.4914` vs `0.5788`–`0.6684` on sequential split; on pure 8-expert block cliques in unit tests, `ep_balance` hits the exact graph-theoretic minimum `12 / 28 = 0.4286`).
2. **Elimination of Single-Token Super Concentration**: At `M=1 (P=8)`, forcing `1` Super Expert per rank drives multi-Super single-card collisions to **`0.0%`** (vs `50.0%` Sequential and `56.7%` Random) and pins cumulative Super rank hit skew to **`1.005×–1.029×`** (vs `1.50×–1.58×`). At `M=3 (P=24)`, residual `26.5%` single-card Super steps occur only when multiple tokens in the 3-token MTP tree repeatedly trigger the *same* global Super Expert ID (which cannot be split without duplicating weights), down from `63.2%` Sequential and `68.4%` Random.
3. **Tight P50 & P95 Straggler Tails**: At `M=3 (P=24)`, `ep_balance` compresses P50 pair skew to **`1.0833×` (`13:11` split)** and P95 pair skew from `1.8446×` (`22:2` Seq) / `1.4667×` (`17.6:6.4` Random) down to **`1.3333×` (`16:8`)** with zero worst-layer outlier spikes (`worst-layer P95 == 1.3333×`, vs `1.5833×` worst random layer). At `M=24 (P=192)`, P95 pair skew drops from `1.6282×` (Seq) / `1.2038×` (Random, worst layer `1.3438×`) to **`1.1160×` (worst layer `1.1250×`)**.

---

## 3. RTX 3080 (`sm_86`) Gate 2 `EP=2` FFN Wall-Clock Straggler Benchmark

To translate routing skew into real hardware FFN execution time, we packed a full-scale Gemma 4 MoE layer (`H=2816, I=704, E=128, m_s=2, top_k=8, activation=gelu_tanh, escape_int7 esc6/lut7`) via `pack_moe_checkpoint`, loaded Rank 0 and Rank 1 via `moe_weight_loader` with **zero checkpoint repacking**, verified numerical parity against single-GPU `EP=1` (`cosine_similarity >= 0.999995` in BF16 partial sum, `0 ULP` bitwise exact in FP32 partial sum), and replayed static CUDA Graphs across 32 held-out Regime A steps on RTX 3080 (`sm_86`, 10 calls/graph × 20 replays/step), recording the synchronized `EP=2` FFN straggler time $t_{\text{straggler}}(s) = \max(t_{\text{rank }0}(s), t_{\text{rank }1}(s))$.

*(Note: For Random Balanced `64 vs 64`, across 30 layers $\frac{63}{127} = 49.6\%$ of layers colocate both Super Experts on one rank (`Random-Coloc`) and $\frac{64}{127} = 50.4\%$ split them `1:1` (`Random-Split`); both measured sub-cases and their exact 30-layer expectation are reported below.)*

| Batch Shape | Configuration | Straggler P50 (µs/layer) | Straggler P95 (µs/layer) | Mean Straggler (µs/layer) | Wall-Clock Skew Ratio P95 (`max / rank_avg`) | Speedup vs `EP=1` (Mean) | 30-Layer FFN Step Time (Mean / P95, ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`M=1 (P=8)`** | `EP=1` Single GPU (128 experts) | 151.96 | 155.77 | 150.14 | 1.000× | 1.00× | 4.50 / 4.67 |
| **`M=1 (P=8)`** | `EP=2` Default Sequential `[0..63 \| 64..127]` | 130.66 | 153.37 | 128.22 | 1.659× | 1.17× | 3.85 / 4.60 |
| **`M=1 (P=8)`** | `EP=2` Random (30-layer expected mix) | 118.23 | 142.40 | 118.10 | 1.419× | 1.27× | 3.54 / 4.27 |
| **`M=1 (P=8)`** | **`EP=2` BitLoom `ep_balance` (2-opt)** | **120.52** | **137.40** | **120.37** | **1.294×** | **1.25×** | **3.61 / 4.12** |
| **`M=3 (P=24, MTP=2)`** | `EP=1` Single GPU (128 experts) | 236.80 | 282.30 | 240.42 | 1.000× | 1.00× | 7.21 / 8.47 |
| **`M=3 (P=24, MTP=2)`** | `EP=2` Default Sequential `[0..63 \| 64..127]` | 187.96 | 231.12 | 194.02 | 1.483× | 1.24× | 5.82 / 6.93 |
| **`M=3 (P=24, MTP=2)`** | `EP=2` Random — Super Colocated (49.6%) | 175.23 | 206.97 | 177.65 | 1.358× | 1.35× | 5.33 / 6.21 |
| **`M=3 (P=24, MTP=2)`** | `EP=2` Random — Super Split (50.4%) | 168.42 | 186.60 | 170.54 | 1.241× | 1.41× | 5.12 / 5.60 |
| **`M=3 (P=24, MTP=2)`** | `EP=2` Random (30-layer expected mix) | 171.80 | 196.71 | 174.07 | 1.299× | 1.38× | 5.22 / 5.90 |
| **`M=3 (P=24, MTP=2)`** | **`EP=2` BitLoom `ep_balance` (2-opt)** | **166.58** | **187.75** | **167.50** | **1.238×** | **1.44×** | **5.03 / 5.63** |
| **`M=24 (P=192, B=8 MTP=2)`** | `EP=1` Single GPU (128 experts) | 919.88 | 998.52 | 915.21 | 1.000× | 1.00× | 27.46 / 29.96 |
| **`M=24 (P=192, B=8 MTP=2)`** | `EP=2` Default Sequential `[0..63 \| 64..127]` | 581.27 | 673.55 | 585.15 | 1.354× | 1.56× | 17.55 / 20.21 |
| **`M=24 (P=192, B=8 MTP=2)`** | `EP=2` Random — Super Colocated (49.6%) | 536.93 | 620.11 | 541.69 | 1.152× | 1.69× | 16.25 / 18.60 |
| **`M=24 (P=192, B=8 MTP=2)`** | `EP=2` Random — Super Split (50.4%) | 517.40 | 566.75 | 515.02 | 1.091× | 1.78× | 15.45 / 17.00 |
| **`M=24 (P=192, B=8 MTP=2)`** | `EP=2` Random (30-layer expected mix) | 527.09 | 593.22 | 528.25 | 1.121× | 1.73× | 15.85 / 17.80 |
| **`M=24 (P=192, B=8 MTP=2)`** | **`EP=2` BitLoom `ep_balance` (2-opt)** | **517.30** | **563.36** | **516.87** | **1.070×** | **1.77×** | **15.51 / 16.90** |

### Expected End-to-End `EP=2` FFN Layer Time Savings (30-Layer Gemma 4 26B-A4B)

- **`M=3 (P=24, MTP=2` Interactive Speculative Decode)**:
  - Wall-clock P95 straggler ratio drops from `1.483×` (Default Sequential) and `1.299×` (Random) to **`1.238×`** (strictly below the `1.25×` `15:9` binomial benchmark).
  - Saves **`26.52 µs/layer` (`-13.7%` FFN latency, `+15.8%` FFN throughput)** on mean straggler time and **`43.37 µs/layer` (`-18.8%` FFN latency, `+23.1%` FFN throughput)** at P95 vs Default Sequential (`0.80 ms/step` mean, **`1.30 ms/step` P95** across 30 layers), and saves **`6.57 µs/layer` mean / `8.96 µs/layer` P95** (`0.20 ms/step` mean / `0.27 ms/step` P95) over Random sharding.
- **`M=24 (P=192, B=8 MTP=2` Batched Serving)**:
  - Wall-clock P95 straggler ratio drops from `1.354×` (Default Sequential) and `1.121×` (Random) to **`1.070×`**.
  - Saves **`68.28 µs/layer` (`-11.7%` FFN latency, `+13.2%` FFN throughput)** on mean straggler time and **`110.19 µs/layer` (`-16.4%` FFN latency, `+19.6%` FFN throughput)** at P95 vs Default Sequential (**`2.05 ms/step` mean, `3.31 ms/step` P95** across 30 layers), lifting dual-3080 FFN parallel scaling from `1.56×` to **`1.77×`** over single-GPU execution (`0.90 ms/step` P95 faster than Random sharding).
- **`M=1 (P=8` Single-Token Decode)**:
  - Cuts P95 straggler latency from `153.37 µs` (Sequential, nearly zero P95 gain over `EP=1` `155.77 µs`) and `142.40 µs` (Random) down to **`137.40 µs`** (`-10.4%` P95 vs Sequential, **`0.48 ms/step` P95** saved across 30 layers).
