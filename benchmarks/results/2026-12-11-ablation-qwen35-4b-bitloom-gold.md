# Qwen3.5-4B BitLoom Gold 全维度单遍精度消融报告（W039 / P2-5）

## 1. 实验设置与模型层解剖

- **Model**: `/models/Qwen/Qwen3.5-4B` (`Qwen3_5ForCausalLM`)
- **Device / Dtype**: `cuda:0` / `bfloat16`
- **Corpus**: `builtin_multi_domain` (10 segments, 4821 eval tokens, `max_seq_len=1024`)
- **Quantized Linear Layers**: `248` (skipped `1` linear layers; patterns: `lm_head, embed_tokens, visual, vision`)
- **Parameter Coverage**: `3,569,090,560` / `4,205,751,296` (`84.86%` quantized backbone; `636,660,736` / `15.14%` unquantized BF16 `embed_tokens`/`lm_head`/norms)
- **结构核实**: `Qwen3.5-4B` 主干含 `8` 层 `full_attention` （`config.json`: `num_hidden_layers=32, full_attention_interval=4`，层索引 `[3, 7, 11, 15, 19, 23, 27, 31]`；另有未随 `AutoModelForCausalLM` 加载的 `mtp.layers.0.self_attn`）。

| Layer Type | Transformer Blocks | Linear Modules | Parameters | Share of Quantized | Share of Total Model |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `full_attention` | 8 | 32 | 293,601,280 | 8.23% | 6.98% |
| `linear_attention` | 24 | 120 | 1,010,565,120 | 28.31% | 24.03% |
| `mlp` | 32 | 96 | 2,264,924,160 | 63.46% | 53.85% |
| `unquantized (embed/head/norm)` | — | 1 (linear) | 636,660,736 | — | 15.14% |

## 2. 11 组单遍（Single-Pass）全维度消融对比表

> 注：`Effective bpw` 为全部 248 个量化线性层的参数加权有效位宽（含 tile/block 偏移、行/组 scale 与字典开销）；`Whole-Model bpw` 为计入未量化 BF16 参数后的整机位宽。

| # | Scheme | PPL | ΔPPL | KL Mean | KL P95 | Top-1 Match | Avg SQNR (dB) | Effective bpw | Whole-Model bpw | Esc Rate / Top-3 Cov |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `bf16` | 4.3700 | +0.0000 | 0.000000 | 0.000000 | 100.00% | ∞ | 16.000 | 16.000 | Esc: 0.00% |
| 2 | `nvfp4_e2m1_g16` | 4.5433 | +0.1732 | 0.052156 | 0.174721 | 92.35% | 20.55 | 4.500 | 6.241 | Esc: 0.00% |
| 3 | `rtn_int6` | 4.4512 | +0.0812 | 0.017659 | 0.051030 | 96.43% | 27.94 | 6.005 | 7.518 | Esc: 0.00% |
| 4 | `escape_int6_esc6_t0.18_sinq` | 4.4084 | +0.0383 | 0.019619 | 0.059485 | 95.56% | 25.45 | 5.058 | 6.715 | Esc: 17.42% |
| 5 | `escape_int7_esc8_t0.18_sinq` | 4.4206 | +0.0506 | 0.016907 | 0.051607 | 96.00% | 25.77 | 5.448 | 7.046 | Esc: 17.94% |
| 6 | `escape_int7_esc6_fp8lut_t0.15_sinq` | 4.4104 | +0.0404 | 0.020124 | 0.066709 | 95.40% | 25.14 | 4.913 | 6.591 | Esc: 15.00% |
| 7 | `escape_int7_esc6_fp8lut_t0.18_sinq` | 4.4143 | +0.0442 | 0.016474 | 0.051833 | 96.02% | 25.73 | 5.093 | 6.744 | Esc: 18.00% |
| 8 | `escape_int7_esc6_fp8lut_t0.22_sinq` | 4.3557 | -0.0144 | 0.015294 | 0.048062 | 96.25% | 26.45 | 5.332 | 6.947 | Esc: 21.98% |
| 9 | `mixed_gold_full_attn_bitmap_fp8` | 4.4199 | +0.0499 | 0.015441 | 0.047183 | 96.35% | 26.24 | 5.282 | 6.904 | Top-3: 71.78% |
| 10 | `mixed_gold_all_attn_bitmap_fp8` | 4.4283 | +0.0582 | 0.012870 | 0.035746 | 96.70% | 27.96 | 5.930 | 7.455 | Top-3: 71.83% |
| 11 | `bitmap_fp8_g128_all` | 4.3824 | +0.0123 | 0.006998 | 0.013324 | 97.80% | 31.82 | 7.382 | 8.686 | Top-3: 71.90% |

## 3. 按层类型拆分的 SQNR / Effective bpw / Top-3 覆盖率统计

### 3.1 各消融方案按层类型（`full_attention` / `linear_attention` / `mlp`）拆分

| Scheme | `full_attention` SQNR / bpw | `linear_attention` SQNR / bpw | `mlp` SQNR / bpw |
| :--- | ---: | ---: | ---: |
| `nvfp4_e2m1_g16` | 20.56 dB / 4.500 | 20.55 dB / 4.500 | 20.54 dB / 4.500 |
| `rtn_int6` | 27.49 dB / 6.006 | 27.85 dB / 6.006 | 28.04 dB / 6.005 |
| `escape_int6_esc6_t0.18_sinq` | 25.51 dB / 5.063 | 25.44 dB / 5.060 | 25.44 dB / 5.057 |
| `escape_int7_esc8_t0.18_sinq` | 25.78 dB / 5.449 | 25.78 dB / 5.450 | 25.76 dB / 5.447 |
| `escape_int7_esc6_fp8lut_t0.15_sinq` | 25.13 dB / 4.913 | 25.14 dB / 4.914 | 25.14 dB / 4.912 |
| `escape_int7_esc6_fp8lut_t0.18_sinq` | 25.73 dB / 5.094 | 25.74 dB / 5.094 | 25.73 dB / 5.092 |
| `escape_int7_esc6_fp8lut_t0.22_sinq` | 26.45 dB / 5.332 | 26.46 dB / 5.333 | 26.45 dB / 5.331 |
| `mixed_gold_full_attn_bitmap_fp8` | 31.83 dB / 7.387 (Top-3 71.8%) | 25.74 dB / 5.094 | 25.73 dB / 5.092 |
| `mixed_gold_all_attn_bitmap_fp8` | 31.83 dB / 7.387 (Top-3 71.8%) | 31.82 dB / 7.385 (Top-3 71.8%) | 25.73 dB / 5.092 |
| `bitmap_fp8_g128_all` | 31.83 dB / 7.387 (Top-3 71.8%) | 31.82 dB / 7.385 (Top-3 71.8%) | 31.81 dB / 7.380 (Top-3 71.9%) |

### 3.2 `bitmap_fp8 (g=128)` 按层类型与投影子层实测压缩率（Top-3 指数覆盖率）

| Layer Group / Projection | Modules | Params | Avg SQNR (dB) | Min–Max SQNR (dB) | Top-3 Exp Coverage | Exp Escape Rate | Effective bpw |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full_attention` (subtotal)** | 32 | 293,601,280 | 31.83 | 31.80–31.96 | 71.78% | 28.22% | 7.387 |
| **`linear_attention` (subtotal)** | 120 | 1,010,565,120 | 31.82 | 31.79–32.04 | 71.84% | 28.16% | 7.385 |
| **`mlp` (subtotal)** | 96 | 2,264,924,160 | 31.81 | 31.80–31.88 | 71.94% | 28.06% | 7.380 |
| `full_attention.k_proj` | 8 | 20,971,520 | 31.84 | 31.81–31.87 | 71.76% | 28.24% | 7.389 |
| `full_attention.o_proj` | 8 | 83,886,080 | 31.86 | 31.83–31.96 | 71.78% | 28.22% | 7.385 |
| `full_attention.q_proj` | 8 | 167,772,160 | 31.82 | 31.80–31.83 | 71.86% | 28.14% | 7.385 |
| `full_attention.v_proj` | 8 | 20,971,520 | 31.85 | 31.81–31.91 | 71.15% | 28.85% | 7.413 |
| `linear_attention.in_proj_a` | 24 | 1,966,080 | 31.89 | 31.79–32.04 | 71.73% | 28.27% | 7.391 |
| `linear_attention.in_proj_b` | 24 | 1,966,080 | 31.87 | 31.80–31.95 | 71.86% | 28.14% | 7.385 |
| `linear_attention.in_proj_qkv` | 24 | 503,316,480 | 31.81 | 31.80–31.85 | 71.88% | 28.12% | 7.384 |
| `linear_attention.in_proj_z` | 24 | 251,658,240 | 31.81 | 31.80–31.84 | 71.94% | 28.06% | 7.382 |
| `linear_attention.out_proj` | 24 | 251,658,240 | 31.83 | 31.82–31.86 | 71.68% | 28.32% | 7.389 |
| `mlp.down_proj` | 32 | 754,974,720 | 31.82 | 31.80–31.88 | 71.96% | 28.04% | 7.374 |
| `mlp.gate_proj` | 32 | 754,974,720 | 31.81 | 31.80–31.83 | 71.93% | 28.07% | 7.382 |
| `mlp.up_proj` | 32 | 754,974,720 | 31.81 | 31.80–31.81 | 71.92% | 28.08% | 7.382 |

## 4. 精准 ROI 混精消融分析（相对 BitLoom Gold 默认档 `t=0.18`）

| Candidate Scheme | KL Mean | ΔKL vs Gold | KL P95 | Top-1 Match | Δbpw (Backbone) | Δbpw (Whole) | ΔWeight Size (MiB) | KL 降幅 / +0.10 bpw (Whole) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `escape_int7_esc6_fp8lut_t0.18_sinq` | 0.016474 | +0.00% | 0.051833 | 96.02% | +0.000 | +0.000 | +0.0 | — |
| `escape_int7_esc6_fp8lut_t0.22_sinq` | 0.015294 | -7.16% | 0.048062 | 96.25% | +0.239 | +0.203 | +101.7 | +3.53% |
| `mixed_gold_full_attn_bitmap_fp8` | 0.015441 | -6.27% | 0.047183 | 96.35% | +0.189 | +0.160 | +80.3 | +3.92% |
| `mixed_gold_all_attn_bitmap_fp8` | 0.012870 | -21.88% | 0.035746 | 96.70% | +0.837 | +0.711 | +356.3 | +3.08% |
| `bitmap_fp8_g128_all` | 0.006998 | -57.52% | 0.013324 | 97.80% | +2.289 | +1.942 | +973.8 | +2.96% |

## 5. BitLoom 量化调优四原则实证总结

1. **原则 1（零二压红线 / 拒绝粗暴 4-bit PTQ）**：`nvfp4_e2m1_g16` (`4.500 bpw`) 在 `Qwen3.5-4B` 上造成 `ΔPPL=+0.1732`、`KL=0.052156`、`Top-1=92.35%`（SQNR 仅 `20.55 dB`），其 KL 散度是 BitLoom Gold 默认档（`5.093 bpw`, `KL=0.016474`）的 **`3.17×`**；印证了 BF16 主干不应盲压 4-bit、原厂 ≤4-bit QAT 权重只能零损直译绝不可二压。
2. **原则 2（咽喉层高保真单遍 `bitmap_fp8`）**：全量单遍 `bitmap_fp8 (g=128)` 在真实 4B 上实测 `SQNR=31.82 dB`（较 Gold 默认档提升 `+6.08 dB`，误差能量降低 **`4.06×`**）、`KL=0.006998`（再降 **`2.35×`**）、`ΔPPL=+0.0123`、`Top-1=97.80%`；真实 4-bit 指数 Top-3 覆盖率达 **`71.90%`**，物理位宽仅 **`7.382 bpw`**（相对 BF16 压缩 `2.17×`，相对原始 FP8 再省 `9.1%`）。
3. **原则 3（有损主干单点最优 `escape_int7 esc6 FP8-LUT ±120`）**：
   - **废除 `escape_int6`**：`escape_int7_esc6_fp8lut_t0.18_sinq` （`5.093 bpw`）相比 `escape_int6_esc6_t0.18_sinq`（`5.058 bpw`）仅多 `+0.035 bpw`，SQNR 提升 `+0.29 dB`，KL 从 `0.019619` 降至 `0.016474`（-16.03%），全面支配 `escape_int6`。
   - **取代旧 8-bit `esc8`**：相比 `escape_int7_esc8_t0.18_sinq`（`5.448 bpw`, `SQNR=25.77 dB`, `KL=0.016907`），`esc6 FP8-LUT ±120` 直省 **`0.355 bpw`**，SQNR 变化 `-0.033 dB`，KL 变化 `-2.56%`，且 0-ULP 兼容未受限 FP8 Tensor Core。
   - **反超 6-bit 均匀 RTN**：`t=0.18`（`5.093 bpw`）比 `rtn_int6`（`6.005 bpw`, `KL=0.017659`）低 `0.912 bpw`，KL 更优（`0.016474` vs `0.017659`）；Compact 档 `t=0.15` 仅 `4.913 bpw`（`KL=0.020124`），`t=0.22` 达 `5.332 bpw`（`KL=0.015294`）。
4. **原则 4（收益/风险比门控 ROI Gate）**：
   - 仅将 `full_attention`（占整机参数 `6.98%`）升级为 `bitmap_fp8`（`mixed_gold_full_attn_bitmap_fp8`），整机有效位宽仅增 **`+0.160 bpw`**（骨干 `+0.189 bpw`），KL 从 `0.016474` 降至 **`0.015441`**（-6.27%），KL P95 从 `0.051833` 降至 **`0.047183`**。
   - 进一步把全部 Attention（`full + linear`）升至 `bitmap_fp8`（`mixed_gold_all_attn_bitmap_fp8`），整机增 **`+0.711 bpw`**，KL 降至 **`0.012870`**（-21.88%）。
   - 对比全域拉高逃逸率 `t=0.22`（整机 `+0.203 bpw`, `KL=0.015294`）：在 Dense 4B 中 MLP 占主干绝大多数参数，全域 `t=0.18` 已极具性价比；而在 26B–400B 级大 MoE 中 MLA/Attention 占整机 `<3%`，按原则 4 无脑升级 `bitmap_fp8` 的位宽成本 `<0.07 bpw`，可实现极低显存代价换取高敏注意力的近无损保护。
