# W047 实测报告：`Gemma 4 26B-A4B`（RTX 5090 / SM120, `TP=1`, `MTP=2`, 128K）BitLoom Gold 深度算子精调 vs NVFP4

- **评测日期**：2026-12-12
- **测试硬件**：单卡 NVIDIA GeForce RTX 5090（Blackwell `SM120`，170 SMs，32 GiB GDDR7，1,792 GB/s，实测 `<2 ms` 启动期微探针 `R = t_bf16 / t_fp8 = 3.058× ≥ 2.8` 自动激活 `A-FP8` Prefill）
- **软件栈**：vLLM 0.34.0 V1 Engine（`FULL_AND_PIECEWISE` CUDA Graph、`enable_prefix_caching=True`、`MTP=2`、`max_model_len=131072`）+ BitLoom 四包引擎
- **对照对象**：
  - **调优前 BitLoom Gold**：未针对 170-SM 精调的 SM86 启发式（`escape_int7 esc6` + `m ≤ 4` BF16 Super Experts + `bitmap_bf16` tied `embed_tokens`/`lm_head` + BF16 Vision Tower）
  - **SM120 精调后 BitLoom Gold**：本轮落地 170-SM 调度、融合 MoE 胶水核、0-spill SM120 模板、`moe_w2` 无归约 `1w×4N16` 双缓冲、`P > 1024` 多 tile 权重复用与 `A-FP8` 分组/稠密算子
  - **RedHatAI NVFP4 (W4A4)**：同机同参（`TP=1, MTP=2, 128K`）原生 Blackwell FP4 对照基线
- **原始汇总 JSON**：[`benchmarks/data/2026-12-12-gemma4-26b-5090-sm120-tuning.json`](../data/2026-12-12-gemma4-26b-5090-sm120-tuning.json)

---

## 1. 端到端核心结论（冷前缀复测，`29/29` 全绿）

| 场景（RTX 5090, `TP=1, MTP=2, 128K`） | 调优前 Gold | **SM120 精调后 Gold** | 相对调优前增益 | NVFP4 (W4A4) | 相对 NVFP4 |
|---|---:|---:|---:|---:|---:|
| **`B=1` Code** (`decode_tok/s` / TPOT) | `245.30` (`4.077 ms`) | **`303.68`** (`3.293 ms`) | **`+23.8%`** | `328.15` (`3.047 ms`) | `92.5%` |
| **`B=1` Code** (`e2e_tok/s` / TTFT) | `220.99` (`42.76 ms`) | **`290.60`** (`42.40 ms`) | **`+31.5%`** | `318.69` (`26.19 ms`) | `91.2%` |
| **`B=1` Prose** (`decode_tok/s` / TPOT) | `212.60` (`4.704 ms`) | **`270.60`** (`3.696 ms`) | **`+27.3%`** | `279.40` (`3.579 ms`) | **`96.9%`**（MTP α **`+3.55 pp`**） |
| **`B=4` Batch** (`e2e_tok/s`) | `582.71` | **`711.44`** | **`+22.1%`** | `833.47` | `85.4%`（MTP α `+1.12 pp`） |
| **`B=8` Batch** (`e2e_tok/s`) | `975.02` | **`1,104.03`** | **`+13.2%`** | `1,510.09` | `73.1%`（MTP α **`+3.29 pp`**） |
| **`1024×1024` VQA 持续解码** (`decode` / TTFT) | `237.64` (`54.10 ms`) | **`301.79`** (`48.43 ms`) | **`+27.0%`** | `299.98` (`50.96 ms`) | **反超 NVFP4（`100.6%` 速度 + TTFT 快 `2.5 ms` + α 高 `+5.94 pp`）** |
| **8 项 VQA 均值** (`decode` / `mean_TTFT`) | `275.24` (`261.9 ms`) | **`346.93`** (`171.8 ms`) | **`+26.0%` / TTFT `-34.4%`** | `341.59` (`213.2 ms`) | **全面反超 NVFP4（解码 `+1.6%`、TTFT `-19.4%`、α `98.0%` vs `86.2%`）** |
| **全套 29 项总耗时 (`wall_time_s`)** | `40.08 s` | **`30.33 s`** | **`-24.3%`** | `27.56 s` | `90.9%` |
| **质量与功能门禁** | `29/29 PASS` | **`29/29 PASS`** | 0 退化 | `29/29`（离线 ΔPPL +6.65） | Thinking/Tools `13/13`、Biz+16K NIAH `8/8`、VQA `8/8` |

> [!NOTE]
> 所有端到端对比均在**全新拉起的冷前缀 vLLM 实例**上单次连续测得（仅预热 1 条 16-token 无关短句以稳定 Boost 频率，避免 `--enable-prefix-caching` 跨轮命中虚高）。在前缀缓存预热态下，`B=1` Code 可进一步达 `316.1 tok/s`、`B=1` Prose `281.7 tok/s`、`B=4` `752.7 tok/s`、`1024px` VQA `316.9 tok/s`。

---

## 2. Phase 1 逐算子剖析与瓶颈定位（RTX 5090 真实 Gemma 4 形状）

在 CUDAGraph 回放（真实 GPU 执行时间，剔除 Python launch 开销）下拆解 `Gemma 4 26B-A4B (TP=1, MTP=2)`：

1. **SM86 硬编码引发的 170-SM 严重欠饱和与溢出**：
   - `escape_int6_cuda.cu` 与 `bitmap_bf16_cuda.cu` 原先按 SM86（68 SM）硬编码 `68 / 96 / 136` 阈值；在 170-SM RTX 5090 上，`o_sl (2816×4096)`、`o_fl (2816×8192)`、`mtp_down (1024×8192)` 在 `M=3..24` 仅打满 176/64 个 CTA，`M=128` 甚至触发 Split-K 漏切。
   - `ptxas -v -arch=sm_120` 审计暴露 5 处高热核寄存器溢出：`tc_smallm<1,8,28,3>`（**72B/80B spills**，恰好跑在 Dense `M=3` 上）、`cp16_4row_m1_esc6`（16B/16B）、`moe_grouped_tc_k256`（12B/12B）、`moe_p32_fused_tc_esc6`（8B/8B）与 `prefill_bitmap_bf16_direct_tc<8,8,*,36>`（16B/16B）。
2. **`vllm-plugin` MoE 胶水算子碎片化开销**：
   - 每层 MoE 执行 18 个 eager PyTorch 胶水小核（`index_select`、`masked_fill_`、`chunk`、`gelu_tanh`、`b_out + s_out`、FP32 转型加权求和），在 5090 上耗时 `24.2–26.9 us/层` × 30 层 = **`0.73–0.81 ms/步`**。
3. **MoE `w2` (`K=704, kb=3`) 跨 warp 归约开销与 `P > 1024` Prefill 权重重复读**：
   - `moe_w2` 原用 `3 warps/N16` 无双缓冲，每 CTA 仅做 1 个 `kb` 却支付 4 次 `__syncthreads()` 与 `21,824` 次 CTA/LUT 初始化，带宽仅 `~1,050 GB/s`（58% 峰值）。
   - `P = 3776`（`B=8` 472-token Prefill）每专家平均 ~30.5 个 token，原 `g_cur += 8` 循环将权重从 HBM 重复读取 4 遍（单步 Prefill MoE 高达 `44.9 ms`）。
4. **RTX 5090 屋脊点（Roofline）实证**：
   - 5090 半速 BF16 TC（209 TFLOPS）配 `esc6`（`0.636 B/param`）的算存屋脊点为 `~37 tokens/矩阵`：
     - **Dense `M ≥ 48`**：实测 6/6 Gemma 4 形状全部由 `A-FP8`（`BM=64/128/256, BN=64` + `sm_count` 感知 Split-K）反超 BF16 `esc6`（`1.05×–1.94×`），`M ≤ 32` 则由 0-spill `WxA16` 全面胜出 —— 实证 `DEFAULT_AFP8_MIN_M = 48` 即精确物理最优拐点。
     - **MoE `P ≤ 192`（`B=1..8` Decode）**：124 路路由下每活跃专家仅 `1.1–1.9` 个 token（远低于 37-token 屋脊点），属 100% HBM 带宽与解码指令受限。本轮同时实现了零转置直出寄存器 `bitloom::escape_int6_esc6_afp8_moe_gemm`（纯 ALU 0-ULP `esc6 → FP8 E4M3` + 每 64-K 动态量化，精度 `cos = 0.99968`，`0 spills`），并实测证实其在小每专家 batch 上因片上动态量化 ALU 开销高于 `WxA16`，故默认 MoE Decode 路由保持高速 `WxA16` 零回退。

---

## 3. Phase 2 落地优化与微基准对拍（CUDAGraph 真实 GPU 时间）

所有调度均基于运行时 `cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)` 与 SM 能力，**零型号硬编码、SM86 路径完全保护**。

### 3.1 Dense `esc6` & `A-FP8` Prefill（`us`，CUDAGraph 回放）

| 形状 (`N×K`) | `M=3` (前→后) | `M=12` (前→后) | `M=24` (前→后) | `M=48` (`BF16→A-FP8`) | `M=128` (`BF16→A-FP8`) |
|---|---:|---:|---:|---:|---:|
| `qkv_sl` (`8192×2816`) | `17.3 → 13.7` (**-21%**) | `15.9 → 16.0` | `31.1 → 23.4` (**-25%**) | `34.3 → 32.3` | `116.5 → 58.1` (**2.01×**) |
| `o_sl` (`2816×4096`) | `10.6 → 9.6` (**-9%**) | `17.2 → 13.1` (**-24%**) | `21.1 → 15.0` (**-29%**) | `36.4 → 22.1` (**1.65×**) | `167.9 → 32.3` (**5.20×**) |
| `qkv_fl` (`9216×2816`) | `19.5 → 14.6` (**-25%**) | `17.0 → 17.0` | `32.9 → 24.0` (**-27%**) | `35.5 → 34.9` | `117.5 → 61.5` (**1.91×**) |
| `o_fl` (`2816×8192`) | `19.8 → 18.0` (**-9%**) | `33.7 → 22.9` (**-32%**) | `41.9 → 27.3` (**-35%**) | `64.6 → 38.3` (**1.69×**) | `333.7 → 52.2` (**6.39×**) |
| `shared_gu` (`4224×2816`) | `9.6 → 9.8` | `13.4 → 12.5` (**-7%**) | `16.5 → 19.3` | `29.2 → 23.5` (**1.24×**) | `116.9 → 39.9` (**2.93×**) |
| `shared_dn` (`2816×2112`) | `7.8 → 7.3` (**-6%**) | `11.5 → 9.4` (**-18%**) | `13.6 → 12.1` (**-11%**) | `19.6 → 18.7` | `94.9 → 27.8` (**3.41×**) |

### 3.2 MoE 主干（`124` 专家）+ 融合胶水 + `bitmap_bf16`（`us`）

| 算子 | 形状 / 场景 | 调优前 | 调优后 | 增益 / 有效带宽 |
|---|---|---:|---:|---|
| **`moe_w2`** (`124×2816×704`) | `P=24` / `P=96` / `P=192` (uniform) | `28.0 / 76.4 / 107.6` | **`23.9 / 61.0 / 91.5`** | **`-15% / -20% / -15%`**（`1w×4N16` 零归约双缓冲，达 `1,380 GB/s`） |
| **`moe_w2`** (`124×2816×704`) | `P=192` (Zipf) / `P=3776` (Prefill) | `72.6 / 501.5` | **`58.7 / 365.6`** | **`-19% / -27%`**（`MAX_M_TILES=4` 32-token 单遍复用） |
| **`moe_w13`** (`124×1408×2816`) | `P=24` / `P=192` / `P=3776` (Prefill) | `42.2 / 173.3 / 996.3` | **`40.5 / 171.6 / 727.7`** | `P=3776` **`-27%`**（`MAX_M_TILES=4`） |
| **3 融合 MoE 胶水核** (`30L`) | `route_prepare + gated_act + weighted_combine` | `24.2 us/L` (`0.726 ms`) | **`4.6 us/L` (`0.138 ms`)** | **`5.26×`**（每层 18 个 eager 小核压为 3 核） |
| **`bitmap_bf16` `lm_head`** | `262144×2816`, `M=1 / 3 / 8 / 24` | `684.6 / 760.3 / 761.0 / 923.7` | **`686.6 / 753.4 / 724.2 / 877.5`** | `M=1` 达 **`1,656 GB/s`（92.4% 峰值）**，`M=24` `-5%` |
| **`bitmap_bf16` `mtp_down`** | `1024×8192`, `M=12 / 24` | `30.5 / 71.5` | **`12.6 / 15.6`** | **`2.42× / 4.58×`**（170-SM Split-K=4/8） |

---

## 4. 寄存器零溢出与冷启动 CUDAGraph 验收

1. **`ptxas -v`（`sm_120`）零溢出确认**：
   - `escape_int6_cuda.cu` 所有 `esc6` Dense（`tc_smallm`、`4row_m1`、`prefill_direct_tc`）、MoE（`p32_fused_tc_esc6`、`moe_grouped_tc_k256` `MAX_M_TILES=1/4`）与 3 个融合胶水核：**`0 bytes spill stores, 0 bytes spill loads`**。
   - `afp8_prefill_cuda.cu`（Dense `direct_tc_smallm`、`prefill_esc6`、`prefill_bitmap_fp8`、Grouped MoE `afp8_esc6_moe_grouped_kernel`）：**`0 bytes spill stores, 0 bytes spill loads`**。
   - `bitmap_bf16_cuda.cu` 全部核：**`0 bytes spill stores, 0 bytes spill loads`**。
2. **冷启动 CUDAGraph 全覆盖**：
   - 独立冷进程零预热下直接捕获 Dense `esc6`/`A-FP8`（`M=1,3,12,24,48,128`）、`bitmap_bf16`（`M=1,3,12,24,48,128`）、完整 `BitLoomFusedMoEMethod.apply` 与 `afp8_moe`（`P=8,24,96,192`），全部零崩溃且与 eager 参考 `cos > 0.99999`。
   - 真实 vLLM 0.34.0 `FULL_AND_PIECEWISE`（`capture_sizes=[1..96]`）冷启动 2 秒完成图捕获（0.24 GiB），零崩溃。

## 5. `B=8` 相对 NVFP4 物理边界说明

在 `B=8`（`P=192` 多样性提示词，每层活跃 ~100 个专家）下，精调后 BitLoom Gold 达 `1,104.0 tok/s`（相对调优前 `+13.2%`，MTP α 领先 NVFP4 `+3.29 pp`），与 NVFP4 (`1,510.1 tok/s`) 的差距源自清晰可量化的物理边界：
- **单层 HBM 读取体量**：BitLoom Gold 保留 `5.09 bpw` 高精度主干（ΔPPL `+0.0044` vs NVFP4 `+6.65`）+ 4 个 0-ULP BF16 Super Experts，每层 100 活跃专家约 `378 MB`（比 NVFP4 均匀 `4.5 bpw` `334 MB` 多 `+13.2%` 字节数，外加每层 2 次 BF16 Super Expert 启动 `~0.6 ms/30L`）；
- **硬件原语差异**：NVFP4 在 Blackwell 上直接调用硬件 1-PFLOPS FP4 TC（零软件解包 ALU），而 `esc6` 可变长位流在极小每专家 batch（`~1.9 tok/expert`）下需承担寄存器位解包指令开销。在 `B=1`（`92.5%–96.9%` NVFP4）与多模态 `1024px` VQA（**`100.6%` 反超 NVFP4**）下，BitLoom Gold 已在保持 0-ULP 词表与近无损精度的同时追平乃至反超 NVFP4。
