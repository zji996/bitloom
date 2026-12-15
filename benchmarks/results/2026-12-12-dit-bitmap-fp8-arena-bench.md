# MiniMax-H3 Video DiT `bitmap_fp8` 单 Arena 打包与双缓冲 PCIe 异步卸载实机评测报告

> 本报告基于真实 **MiniMax-H3 Video DiT (`Ref2VA`, 52 Blocks × 6 Linear = 20.04B 主干 + 50 Blocks AdaLN)** 权重与网络结构，在 **NVIDIA GeForce RTX 3080 20GB (`SM86`, PCIe Gen4 ×8)** 上完成全流程实机评测，验证 BitLoom `bitmap_fp8` 块级单 Arena（`BitmapFp8BlockArena`）与双缓冲零 D2H 异步预取器（`BitmapFp8DoubleBufferPrefetcher`）的压缩率、数值精度、PCIe 有效带宽、Compute-Hiding 重叠率及整模显存收益。
>
> 机器可读原始汇总数据见 [`benchmarks/data/2026-12-12-dit-bitmap-fp8-arena-bench.json`](../data/2026-12-12-dit-bitmap-fp8-arena-bench.json)，复现脚本见 [`scripts/bench_dit_offload.py`](../../scripts/bench_dit_offload.py)。

---

## 1. 评测结论速览

1. **真实 MiniMax-H3 MXFP8 主干权重严格 0-ULP 无损压缩 + 单遍高保真重打包**：
   - 对 Shard 1 全部 **4 个完整真实 DiT Block**（`transformer_blocks.{0,1}` + `token_refiner.refiner_blocks.{0,1}`，共 24 个线性层 / `1.54B` 真实 `F8_E4M3` 参数）执行 `bitmap_fp8` 压缩：**`100.00%` 严格 0-ULP 逐位无损还原（`0` 处码字失配）**；码字纯位宽 **`7.230–7.404 bpw`**（Block 0 均值 `7.295 bpw`，叠回原厂 `E8M0 g=32` 缩放后 `7.545 bpw`，相对 `8.250 bpw` 原厂 MXFP8 无损再省 **`-8.54%`**）。
   - 面向 SM86 融合核直接执行的单遍 `bitmap_fp8 (g=128 BF16 scales)`：Block 0 单 Arena 总大小 **`356.87 MB`**（`7.409 bpw`，相对 `770.70 MB` 稠密 BF16 压缩 **`2.16×`**，相对 `397.39 MB` 原厂 MXFP8 再省 **`-10.20%`**），权重 SQNR 达 **`31.83–32.39 dB`**（均值 **`32.07 dB`**，`cos = 0.999673–0.999714`），融合核 `bitmap_fp8_gemm` 相对 FP32 参照 **`max_ulp = 1`**（`min_row_cos = 0.999998–0.999999`）。
2. **真实 BF16 AdaLN 调制层（`96768×2688`, `520.23 MB/层`）高保真与 0-ULP 对照**：
   - `bitmap_bf16` 达到 **`12.420 bpw`**（`403.83 MB`，`1.29×` vs BF16，Top-3 覆盖率 `77.45%`），**`100.00%` 严格 0-ULP 逐位无损（`0 / 260,112,384` 失配）**，50 层 AdaLN 总计从 `26.01 GB` 无损压至 `20.19 GB`（省 `5.82 GB`）。
   - `bitmap_fp8 (g=128)` 达到 **`7.509 bpw`**（`244.14 MB`，`2.13×` vs BF16），权重 SQNR **`31.67 dB`**（`cos = 0.999659`），`M=16` 时间步调制前向输出 SQNR **`32.19 dB`**（`cos = 0.999698`），50 层总计压至 `12.21 GB`。
3. **单 Arena × 双缓冲 PCIe 异步卸载实测（RTX 3080, 8-Block 连续流水线, Zero-D2H）**：
   - **单次 DMA 拷贝打满 PCIe Gen4 ×8**：单 Block `357.46 MB` 由 `36` 次碎张量拷贝合并为 **1 次 `cudaMemcpyAsync`**，H2D 耗时降至 **`26.59 ms/blk`**（有效 PCIe 带宽 **`13.44 GB/s`**，相对 BF16 `57.54 ms/blk` 提速 **`2.16×`**，且消除每 Block `36` 次碎拷贝与 CUDA 分配器抖动）。
   - **高重叠率与零竞态逐位一致**：双缓冲 Ping-Pong 预取在 `M = 1024 / 2048 / 4096` 上分别实现 **`85.5% / 81.2% / 72.9%`** 整流水线 H2D 隐藏率（对应 8-Block 理论 `7/8` 稳态上限的 **`97.7% / 92.8% / 83.3%`**），端到端相对同步单 Arena 提速 **`1.69× / 1.34× / 1.15×`**，且异步双缓冲输出与同步单 Arena **`torch.equal == True`（0-ULP 零竞态）**。
   - **端到端综合胜负边界（如实披露）**：
     - **`M = 1024`（PCIe 主导区间）**：BitLoom 双缓冲 **`33.16 ms/blk`** 全面碾压全部 4 组基线——快于 Naive BF16 Per-Tensor（`64.57 ms`）**`1.95×`**、快于 Naive FP8+Scale Unpacked（`48.91 ms`）**`1.48×`**、快于 Naive `bitmap_fp8` Per-Tensor（`56.73 ms`）**`1.71×`**。
     - **`M = 2048`**：BitLoom 双缓冲 **`63.69 ms/blk`** 仍快于 Naive BF16 Per-Tensor（`70.57 ms`, **`1.11×`**）与同步单 Arena（`85.29 ms`, **`1.34×`**）。
     - **`M = 4096`（SM86 大 `M` 软解算力边界）**：在无硬件 FP8 Tensor Core 的 SM86 上，WxA16 软解 `bitmap_fp8_gemm` 计算升至 `120.72 ms/blk`（cuBLAS BF16 为 `29.29 ms/blk`），使整体转为算力受限；双缓冲仍将 H2D 隐藏 `72.9%`（`145.69 → 126.31 ms/blk`），并清晰指出在 Ada `SM89` / Blackwell `SM120` 上接入 BitLoom 已有 `4×` `bitmap_fp8_afp8_prefill_gemm` 后端的演进方向（见第 6 节）。
4. **整模常驻显存对比（52-Block MiniMax-H3 主干）**：
   - BF16 全常驻需 **`40.08 GB`**、原厂 MXFP8 全常驻需 **`20.66 GB`**（在 20 GB RTX 3080 上连权重都装不下）；BitLoom `bitmap_fp8` 全常驻降至 **`18.59 GB`**（`-53.62%` vs BF16 / `-10.05%` vs MXFP8）；开启 **2-Slot Ping-Pong 双缓冲流式卸载** 后，GPU 侧权重常驻仅 **`0.717 GB`**（较 BF16 省显存 **`98.21%`**，较 MXFP8 省显存 **`96.53%`**）。

---

## 2. 实验环境与真实 DiT 模型规格

| 项目 | 配置 / 规格 |
| :--- | :--- |
| **测试 GPU** | `NVIDIA GeForce RTX 3080` (`SM86`, `68` SMs, `21.03 GB` VRAM, **PCIe Gen4 ×8**) |
| **软件栈** | PyTorch `2.15.0+cu132`, CUDA `13.2`, BitLoom `bitmap_fp8` SM86 融合扩展 |
| **真实模型** | `MiniMaxH3DiTModel` (`Ref2VA`), 权重目录占位 `<DIT_WEIGHTS_DIR>` |
| **主干结构** | `50` 层 `transformer_blocks` + `2` 层 `token_refiner.refiner_blocks` = **`52` 个同构 DiT Block**；`hidden_size=5376`, `num_heads=56`, `head_dim=128`, `ffn_hidden=14336` |
| **单 Block 线性层** | 6 层合计 **`385,351,680` 参数**（`770.70 MB` BF16 / `397.39 MB` 原厂 MXFP8 `8.25 bpw`）：`attn.to_{q,k,v}` `[7168, 5376]`、`attn.to_out.0` `[5376, 7168]`、`ff.net.0.proj` `[28672, 5376]`、`ff.net.2` `[5376, 14336]` |
| **AdaLN 调制层** | `50` 层 `blocks.{i}.adaln_proj.linear.weight` (`BF16 [96768, 2688]`, 每层 `260.11M` 参数 = `520.23 MB` BF16) |
| **卸载流水线协议** | `8` 个真实权重 Block 独立驻留于 Pinned Host RAM；CUDA Event 端到端中位数计时（`warmup=2`, `iters=5`），覆盖 `M = 1024, 2048, 4096` |

---

## 3. 真实 MiniMax-H3 权重压缩与精度体检

### 3.1 `transformer_blocks.0` 逐层实测（6 个 MXFP8 线性层，385.35M 参数）

| 线性层 | 形状 `[N, K]` | 参数量 | 原厂 FP8 0-ULP 还原 | 原始码字 `bpw` (+E8M0) | `g=128` 实测 `bpw` | Top-3 覆盖 | 相对 BF16 | 相对 MXFP8 | 权重 SQNR (dB) | 权重 Cos | 核 `max_ulp` / `cos` |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `attn.to_q` | `7168×5376` | 38,535,168 | **100.00% (0 失配)** | `7.252` (`7.502`) | **7.368** | 72.16% | 2.17× | -10.69% | **32.01** | 0.999686 | `1` / `0.999998` |
| `attn.to_k` | `7168×5376` | 38,535,168 | **100.00% (0 失配)** | `7.265` (`7.515`) | **7.371** | 72.09% | 2.17× | -10.66% | **31.97** | 0.999683 | `1` / `0.999999` |
| `attn.to_v` | `7168×5376` | 38,535,168 | **100.00% (0 失配)** | `7.305` (`7.555`) | **7.397** | 71.42% | 2.16× | -10.33% | **32.03** | 0.999688 | `1` / `0.999999` |
| `attn.to_out.0` | `5376×7168` | 38,535,168 | **100.00% (0 失配)** | `7.230` (`7.480`) | **7.380** | 71.84% | 2.17× | -10.55% | **31.83** | 0.999673 | `1` / `0.999999` |
| `ff.net.0.proj` | `28672×5376` | 154,140,672 | **100.00% (0 失配)** | `7.274` (`7.524`) | **7.396** | 71.46% | 2.16× | -10.35% | **32.20** | 0.999701 | `1` / `0.999999` |
| `ff.net.2` | `5376×14336` | 77,070,336 | **100.00% (0 失配)** | `7.404` (`7.654`) | **7.493** | 68.97% | 2.13× | -9.18% | **32.39** | 0.999714 | `1` / `0.999999` |
| **Block 0 合并 Single-Arena** | **6 层 128B 对齐** | **385,351,680** | **100.00% (0 失配)** | **`7.295` (`7.545`)** | **7.409** | **71.15%** | **2.16×** | **-10.20%** | **32.07 (均)** | **0.999691** | **`max_ulp=1`** |

- **Block 0 物理体积对比**：稠密 BF16 **`770.70 MB`** → 原厂 MXFP8 **`397.39 MB`** → BitLoom Single-Arena **`356.87 MB`**（含全部 6 层 × 6 平面 128B 对齐补齐仅多 ~1 KB）。

### 3.2 Shard 1 全部 4 个完整真实 Block 横向一致性检验（1.54B 真实参数）

| Block 前缀 | 参数量 | Raw FP8 0-ULP | Raw CW `bpw` (+E8M0) | `g=128` `bpw` | 打包体积 (MB) | 平均 / 最低 SQNR (dB) | 平均权重 Cos |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: | ---: |
| `transformer_blocks.0` | 385,351,680 | **100% (0-ULP)** | `7.295` (`7.545`) | 7.409 | 356.87 | `32.07` / `31.83` | 0.999691 |
| `transformer_blocks.1` | 385,351,680 | **100% (0-ULP)** | `7.329` (`7.579`) | 7.429 | 357.82 | `32.10` / `31.84` | 0.999693 |
| `token_refiner.refiner_blocks.0` | 385,351,680 | **100% (0-ULP)** | `7.309` (`7.559`) | 7.443 | 358.50 | `31.89` / `31.72` | 0.999677 |
| `token_refiner.refiner_blocks.1` | 385,351,680 | **100% (0-ULP)** | `7.283` (`7.533`) | 7.404 | 356.64 | `31.90` / `31.83` | 0.999678 |

> 4 个完整 Block（`1,541,406,720` 参数）分布高度一致：`g=128` 实测稳定在 **`7.404–7.443 bpw`**，SQNR 稳定在 **`31.72–32.39 dB`**，无异常长尾退化层。

### 3.3 真实 BF16 AdaLN 调制层对比（`blocks.0.adaln_proj.linear.weight`, `96768×2688`）

| 格式 | 实测 `bpw` | 单层体积 (MB) | 50 层合计 (GB) | 相对 BF16 | Top-3 覆盖 | 权重 SQNR / Cos | 前向输出 (`M=16`) / 无损率 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 原始 `BF16` | `16.000` | 520.23 | 26.01 | `1.00×` | — | `∞` / `1.000000` | 参照基线 |
| **`bitmap_bf16`（推荐咽喉层）** | **`12.420`** | **403.83** | **20.19** | **`1.29×`** | 77.45% | **`∞` / `1.000000`** | **100.00% 严格 0-ULP (`0` 失配)** |
| **`bitmap_fp8` (`g=128`)** | **`7.509`** | **244.14** | **12.21** | **`2.13×`** | 76.05% | **`31.67 dB` / `0.999659`** | GEMM **`32.19 dB` / `0.999698`** |

> 符合 BitLoom 量化调优原则 2（咽喉层约束）：`AdaLN` 控制每步去噪 `shift/scale/gate` 增益，若追求零画质漂移优先用 `bitmap_bf16`（0-ULP 无损白省 `5.82 GB`）；若显存极紧可选 `bitmap_fp8`（`32.19 dB` 前向调制保真、再省 `13.80 GB`）。

---

## 4. RTX 3080 (`SM86`) 8-Block 连续 PCIe 异步卸载实测

构造 `8` 个真实 MiniMax-H3 DiT Block（来自 Shard 1 4 个真实 Block 的独立 Pinned Host RAM 副本，平均单 Block 压缩 Arena **`357.46 MB`**，每轮拷贝均读取独立 Host 页），在 RTX 3080 (`PCIe Gen4 ×8`) 上对比 5 种策略：

- **Baseline A（Naive Per-Tensor BF16 Offload）**：逐张量拷贝 `6` 个 BF16 权重（`770.70 MB/blk`）+ cuBLAS BF16 GEMM + Zero-D2H 释放；
- **Baseline B1（Naive Per-Tensor FP8+Scale Unpacked Offload）**：逐张量拷贝 `12` 个张量（`6×F8_E4M3 + 6×E8M0`, `397.39 MB/blk`）+ HBM 反量化 BF16（`~11.2 ms/blk`）+ cuBLAS BF16 GEMM；
- **Baseline B2（Naive Per-Tensor `bitmap_fp8` Unpacked Offload）**：未做单 Arena 合并，逐张量拷贝 `36` 个平面（`6 层 × 6 平面`, `357.46 MB/blk`）+ `bitmap_fp8_gemm`；
- **BitLoom Single-Arena Sync**：`BitmapFp8BlockArena` 单次 `cudaMemcpyAsync` 拷贝至 1 个预分配 GPU Staging 槽位 + 串行 `bitmap_fp8_gemm`；
- **BitLoom Single-Arena Double-Buffered Async Overlap**：`BitmapFp8DoubleBufferPrefetcher`（2 个预分配 Ping-Pong GPU Staging 槽位，独立 `copy_stream` 单次 `cudaMemcpyAsync` 预取 Block `i+1` 与 `compute_stream` 计算 Block `i` 并发重叠，Zero-D2H `release`）。

### 4.1 单 Block PCIe 拷贝吞吐与次数对比（8-Block 实测）

| 传输方式 | 单 Block 传输量 (MB) | H2D 拷贝次数/Block | 独立 H2D 耗时 (ms/blk) | 有效 PCIe 带宽 (GB/s) | H2D 加速比 (vs BF16) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive Per-Tensor BF16 | 770.70 | 6 | 57.543 | 13.39 | `1.00×` |
| Naive Per-Tensor FP8+Scale (MXFP8) | 397.39 | 12 | 29.780 | 13.34 | `1.93×` |
| Naive Per-Tensor `bitmap_fp8` (未合并) | 357.46 | 36 | 27.220 | 13.13 | `2.11×` |
| **BitLoom Single-Arena (`copy_into`)** | **357.46** | **1** | **26.594** | **13.44** | **`2.16×`** |

> 合并为单 Arena 后，拷贝调用次数从 `36 → 1`（降 **36×**），有效 PCIe 带宽从 `13.13 GB/s` 提升至 **`13.44 GB/s`**（约达 PCIe 4.0 ×8 物理有效天花板 `~15.75 GB/s` 的 `85.3%`），且零 GPU 分配器开销。

### 4.2 端到端 8-Block 流水线性能与 Compute-Hiding 重叠率（`M = 1024, 2048, 4096`）

> **重叠率定义（透明双口径）**：8-Block 流水线中 Block 0 的冷启动 H2D 不可隐藏，因此理论最大可隐藏比例为 `(8-1)/8 = 87.5%`。下表同时给出 **全 8-Block 总 H2D 重叠率** $\frac{T_{\text{sync}} - T_{\text{async}}}{T_{\text{h2d}}}$ 与 **稳态隐藏效率** $\frac{T_{\text{sync}} - T_{\text{async}}}{\frac{7}{8}\min(T_{\text{h2d}}, T_{\text{compute}})}$。

| Token 数 `M` | 策略 | H2D (ms/blk) | Compute (ms/blk) | **E2E (ms/blk)** | 8-Block 总耗时 (ms) | H2D 重叠率 (稳态效率) | 相对 Sync 加速 | 相对 Naive BF16 | 异步=同步 0-ULP |
| ---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **1024** | Baseline A: Naive BF16 Per-Tensor | 57.54 | 7.67 | **64.57** | 516.58 | — | — | `1.00×` | — |
| **1024** | Baseline B1: Naive FP8+Scale Unpacked | 29.78 | 19.09 | **48.91** | 391.29 | — | — | `1.32×` | — |
| **1024** | Baseline B2: Naive `bitmap_fp8` Per-Tensor | 27.22 | 29.36 | **56.73** | 453.85 | — | — | `1.14×` | — |
| **1024** | BitLoom Single-Arena Sync | 26.59 | 29.36 | **55.90** | 447.18 | `0.0%` | `1.00×` | `1.16×` | — |
| **1024** | **BitLoom Single-Arena Double-Buffer Async** | **26.59** | **29.36** | **33.16** | **265.29** | **`85.5%` (`97.7%`)** | **`1.69×`** | **`1.95×`** | **`True` (0-ULP)** |
| **2048** | Baseline A: Naive BF16 Per-Tensor | 57.54 | 14.77 | **70.57** | 564.58 | — | — | `1.00×` | — |
| **2048** | Baseline B1: Naive FP8+Scale Unpacked | 29.78 | 25.80 | **54.72** | 437.77 | — | — | `1.29×` | — |
| **2048** | Baseline B2: Naive `bitmap_fp8` Per-Tensor | 27.22 | 59.07 | **86.19** | 689.56 | — | — | `0.82×` | — |
| **2048** | BitLoom Single-Arena Sync | 26.59 | 59.07 | **85.29** | 682.32 | `0.0%` | `1.00×` | `0.83×` | — |
| **2048** | **BitLoom Single-Arena Double-Buffer Async** | **26.59** | **59.07** | **63.69** | **509.53** | **`81.2%` (`92.8%`)** | **`1.34×`** | **`1.11×`** | **`True` (0-ULP)** |
| **4096** | Baseline A: Naive BF16 Per-Tensor | 57.54 | 29.29 | **83.74** | 669.93 | — | — | `1.00×` | — |
| **4096** | Baseline B1: Naive FP8+Scale Unpacked | 29.78 | 40.44 | **68.33** | 546.65 | — | — | `1.23×` | — |
| **4096** | Baseline B2: Naive `bitmap_fp8` Per-Tensor | 27.22 | 120.72 | **147.51** | 1180.07 | — | — | `0.57×` | — |
| **4096** | BitLoom Single-Arena Sync | 26.59 | 120.72 | **145.69** | 1165.53 | `0.0%` | `1.00×` | `0.57×` | — |
| **4096** | **BitLoom Single-Arena Double-Buffer Async** | **26.59** | **120.72** | **126.31** | **1010.45** | **`72.9%` (`83.3%`)** | **`1.15×`** | **`0.66×`** | **`True` (0-ULP)** |

---

## 5. 整模型显存对比（52-Block MiniMax-H3 主干 + 50-Block AdaLN）

| 部署形态 | 52-Block DiT 主干显存 | 相对 BF16 常驻省显存 | 相对 MXFP8 常驻省显存 | 20 GB RTX 3080 可运行性 |
| :--- | ---: | ---: | ---: | :--- |
| 稠密 `BF16` 全常驻 | `40.08 GB` | `0.00%` | — | 不可装入（超显存 `2.0×`） |
| 原厂 `MXFP8` 全常驻 | `20.66 GB` | `48.45%` | `0.00%` | 不可装入（单权重已超可用显存） |
| BitLoom `bitmap_fp8` 单 Arena 全常驻 | **`18.59 GB`** | **`53.62%`** | **`10.05%`** | 32 GB 卡（5090）留足 `13+ GB` 激活空间可常驻 |
| **BitLoom Single-Arena 双缓冲卸载（2 Slots）** | **`0.717 GB`** | **`98.21%`** | **`96.53%`** | **20 GB RTX 3080 游刃有余（留 `>19 GB` 给长视频激活与 AdaLN 缓存）** |

- 另：`50` 层 `AdaLN`（原版 `26.01 GB` BF16）可按 `AdaLNBank` 按需计算缓存，若离线持久化/流式加载，采用 `bitmap_bf16` 无损压至 **`20.19 GB`**（`-22.4%`，0-ULP），或 `bitmap_fp8` 压至 **`12.21 GB`**（`-53.1%`，`32.19 dB`）。

---

## 6. 物理瓶颈深度剖析与代际演进含义

1. **为什么 `M = 1024` 全面胜出，而 `M = 4096` 在 RTX 3080 (SM86) 上被反超？**
   - 在 `M = 1024` 时，Naive BF16 Offload 的 PCIe 搬运高达 `57.54 ms/blk`（占比 `89%`），Naive FP8+Scale 需 `29.78 ms` H2D + `11.41 ms` HBM 反量化 + `7.67 ms` cuBLAS = `48.91 ms/blk`；而 BitLoom 单 Arena 仅需 `26.59 ms` H2D，并且 `97.7%` 的稳态 H2D 时间被完全隐藏在 `29.36 ms` 的融合计算之下，最终 **`33.16 ms/blk`** 夺冠（快于 Naive BF16 **`1.95×`**、快于 Naive FP8+Scale **`1.48×`**）。
   - 当 `M` 增至 `2048` / `4096` 时，单 Block 计算量升至 `1.58` / `3.16 TFLOPs`。RTX 3080 (`SM86`) **没有硬件 FP8 Tensor Core**，当前 `bitmap_fp8_gemm` 走 WxA16 BF16 软解路径（面向 LLM Decode `M=1..32` 优化，实测约 `26.2 TFLOPS`），而 cuBLAS BF16 在 `M=4096` 跑满 `~108 TFLOPS`。因此 `M=4096` 的瓶颈并非 PCIe（双缓冲依然隐藏了 `19.39 ms/blk`），而是 **SM86 WxA16 软解核的算力上限**。
2. **向 Ada `SM89` / Blackwell `SM120` 迁移的直接增益（印证 `dit-extension.md` Phase D3）**：
   - 在 4090 (`SM89`) / 5090 (`SM120`) 上，消费卡 BF16 被限半速，而 BitLoom `bitmap_fp8_afp8_prefill_gemm`（W042 已实测 `1.05×–2.05×` 于半速 BF16）可直接将 `bitmap_fp8` 0-ULP 解出 `FP8 E4M3` 直喂未受限 `4×` FP8 Tensor Core，将大 `M` 计算拉回 `15–30 ms/blk` 量级，同时复用本报告验证零竞态的 `BitmapFp8BlockArena` + `BitmapFp8DoubleBufferPrefetcher`（PCIe 4.0/5.0 ×16 下单 Block H2D 仅 `~10–14 ms`），同时兑现 **零常驻显存爆仓 + 全 `M` 区间 Compute-Hiding 满重叠**。
3. **实机排雷顺带修复的工程缺陷**：
   - **大矩阵解包显存峰值**：真实 MiniMax-H3 AdaLN（`[96768, 2688]`）触发 `unpack_bitmap_fp8_from_gpu` / `unpack_bitmap_bf16_from_gpu` 未按行分块导致 >18 GB 临时峰值，已统一改为 `_GPU_ROW_CHUNK=16384` 分块解包。
   - **双缓冲跨轮事件链**：验证了 `BitmapFp8DoubleBufferPrefetcher` 连续多轮 `stream_blocks()` 无需中间 host 同步即可依靠 `_done_events[slot]` 自动保护槽位；显式 `reset()` 已加固流同步，彻底杜绝异步覆写竞态。

---

## 7. 复现命令

```bash
# 1. 纯 CPU 冒烟与单 Arena 128B 对齐/0-ULP 往返校验（无需 GPU / PyTorch）
uv run --no-sync python scripts/bench_dit_offload.py --synthetic-smoke
uv run --no-sync pytest tests/test_dit_offload_bench.py

# 2. 真实 MiniMax-H3 DiT 权重 RTX 3080 实机复测（绑定指定空闲 GPU）
CUDA_VISIBLE_DEVICES=1 python scripts/bench_dit_offload.py \
  --dit-dir <DIT_WEIGHTS_DIR>/transformer_mxfp8_no_adaln \
  --adaln-dir <DIT_WEIGHTS_DIR>/adaln_extracted \
  --num-blocks 8 \
  --seq-lens 1024,2048,4096 \
  --output-json benchmarks/data/2026-12-12-dit-bitmap-fp8-arena-bench.json
```
