# BitLoom DiT 扩展设计：高精度混精 × 块级 Arena 零 D2H 流式卸载

面向视频/图像/音视频 DiT（参考 MiniMax-H3 FL2VA/Ref2VA 在 SM120 上的 `DynamicVRAM` 实测），DiT 与 LLM Decode 在计算形态、精度敏感度与显存调度上有本质差异。本文定义 BitLoom 标准向 DiT 扩展的核心设计与实测结果，保持 **「1 套物理权重、四原则约束、未锁算力优先」** 不变。

---

## 1. DiT vs LLM 的三个物理差异（基于 `video-shard-studio` 实测）

| 维度 | LLM Decode | 视频 DiT（如 MiniMax H3 384×640×124f ~ 1152×640×5s） | 对 BitLoom 的设计要求 |
| :--- | :--- | :--- | :--- |
| **每步 Token 行数 `M`** | `1 ~ 32`（纯 HBM 带宽受限） | **`8,192 ~ 64,000`（100% 算力受限！）** | SM89 / SM120 必须走 **未锁 `4×` FP8 Tensor Core**，绝不能撞半速 BF16 墙 |
| **显存瓶颈来源** | 权重 + KV Cache | **长序列激活峰值（64k seq 达 `10–16 GiB`）+ 权重** → 触发 `stream` 分层卸载 | 既要压小权重尽量保持 `resident`，触发 `stream` 时又要压小 PCIe H2D 体积 |
| **精度容忍度** | 单步采样容忍轻微权重噪声 | **多步去噪误差迭代放大**；`AdaLN` / 时空调制 / 音视频对齐极敏感（`NVFP4` 易画质崩，`MXFP8` 仅 `0.0377` RMSE 仍被迫用 20.8 GB） | 咽喉层必须 **0-ULP 无损**；主体层需高于 4-bit 的动态范围与精度 |

---

## 2. BitLoom Gold DiT 分层混精配比（受四原则约束）

以 `~40 GB BF16`（`~20.8 GB MXFP8`）级视频 DiT 为例：

| DiT 模块 | BitLoom DiT Gold 推荐 | 物理 `bpw` | 核心理由与收益 |
| :--- | :--- | :---: | :--- |
| **`AdaLN` (`blocks.*.adaln_proj`, `final_layer.adaln_proj`)** | **常驻 GPU `BF16` / `bitmap_bf16`（0-ULP）** | `11.0–16.0` | 控制每步 `shift/scale/gate` 调制增益，体量小但精度牵一发而动全身，绝不有损也不频繁换出 |
| **`time_embedder` / `patch_proj` / `proj_out` / `rope` / `norm`** | **常驻 GPU 原样 `BF16`（或 `bitmap_bf16`）** | `11.0–16.0` | 占整模 `<3%`（原则 2 & 4），零色彩偏移与时序闪烁 |
| **首尾高敏 Block（Block 0 & 末 1–2 Block）+ 音频高敏头 / 高敏 AdaLN** | **`bitmap_fp8`（单遍 `g=128`/`per-ch` 0-ULP FP8）**（或查表/极敏层 `bitmap_bf16`） | **`~7.2–7.4`** | **实测 `31.6–31.8 dB`（误差能量比 `escape_int7` 再降 `4×`）**，比原始 MXFP8 小 11%，且在 BF16 半速卡上**单遍吃满 `4×` 未受限 FP8 TC**（无双层残差复杂度） |
| **主体 DiT Block（QKV / Out / FFN FC1 & FC2，占 85%+ 体积）** | • **从 BF16 压**：`escape_int7_v2`（`esc6 FP8-E4M3 LUT ±120`, `t=0.18–0.22`）<br>• **从官方 FP8/MXFP8 压**：`bitmap_fp8`（0-ULP 无损） | **`4.95–5.33`**<br>或 **`~6.3–7.4`** | 整模从 `20.8 GB MXFP8` 压到 **`~13.0–13.8 GB`（省 `35%`！）** 或纯无损 **`~16.2 GB`（省 `22%`！）**；在 SM120 上 0-ULP 直出 `FP8 E4M3` 吃满 `4×` 算力（`838 TFLOPS`） |

> **关键拐点收益**：32 GB SM120 GPU 在 `seq=64k`（激活 ~`10–15 GiB`）时，`20.8 GB` MXFP8 被迫切 `stream` 分层卸载；而 **`~13.2 GB` BitLoom DiT Gold** + 融合激活量化可 **全程 `resident` 常驻零卸载**。在 20 GB SM86 GPU 或超长 1080p 触发 `stream` 时，PCIe 搬运量再砍 **`35%`（vs MXFP8）/ `67%`（vs BF16）**。

---

## 3. 面向分层 Load/Offload 的「Block-Arena 零 D2H 流式架构」

吸收 `video-shard-studio` `DynamicVRAM` 的实战经验，针对 BitLoom 多张量（`main_plane` / `escape_values` / `block_escape_offsets` / `row_scale` / `input_scale`）补齐 4 项原生 DiT 能力：

1. **Block-Arena 单一连续大缓冲（消灭碎拷贝）**：
   - 离线打包时把单个 DiT Block 的全部 BitLoom 权重按 128B 对齐拼入 **1 块连续字节流 `blocks.{i}.bitloom_arena`（Pinned CPU RAM 为唯一只读主副本）** + 轻量 offset 视图表。
   - 推理流式加载时，**整个 DiT Block 只需 1 次 `cudaMemcpyAsync`**（而非 50 次碎张量拷贝），打满 PCIe 4.0/5.0 有效带宽。
2. **双缓冲 Staging Arena + Copy Stream 异步预取 + Zero-D2H `drop`**：
   - GPU 侧仅常驻 **2 个固定大小的 Staging Slot（ping-pong 复用，零 CUDA Allocator 碎片）**：计算流跑 `Block i` 时，独立 Copy Stream 异步把 `Block i+1` 的压缩 Arena 预取进另一槽位（压缩后体量仅 BF16 的 `1/3`，H2D 时间彻底隐藏在 `M=8k–64k` 计算时间之下！）。
   - 卸载时严格 **Zero-D2H `drop`**（只读权重永不拷回 CPU，直接释放/复用 Staging 槽位）。
3. **FirstBlockCache (FBC) 感知跳过**：
   - 与 `dynamic_vram.py` 同款钩子挂载在 `original_forward` 内层：FBC 命中跳过当前 Block 时，**取消预取 / 0 次 H2D 搬运**。
4. **SINQ × `fused_rmsnorm_modulate`（AdaLN）与热插拔 LoRA 兼容**：
   - **AdaLN SINQ 边界**：因 `norm1` 后有动态 `shift_msa(temb)` 阻断，不可直接把 `QKV` 列缩放吸进 `norm1.weight`；改为将 `inv_col_scale` **融合进 `fused_rmsnorm_modulate` 尾端（零额外显存读写）**，或走已融合的 6 参 `input_scale` 内核；SwiGLU `fc2 → fc1_up` 照常零开销离线吸收。
   - **融合激活量化控显存**：在 `fused_rmsnorm_modulate` 尾端同步产出 `1×128` FP8 激活与 scale，将激活峰值系数压在 `dynamic_vram.py` 的融合下限（`~1.55e-4 GB/row`，避开 eager `2.55e-4 GB/row` 的 OOM 陷阱）。
   - **零重打包动态 LoRA 旁路**：压缩权重只读不动，多租户/多风格 LoRA 走轻量低秩旁路 `BitLoomGEMM(x, W) + (x @ A) @ B`（`<1%` 算力），支持单请求级瞬时热切换。

---

## 4. `bitmap_fp8` 双 CTA 融合核与 MiniMax-H3 实测验证

已在真实 `MiniMax-H3` Video DiT 权重与 `SM86`（`sm_86`/`sm_89`/`sm_120` 全三代 `49/49` 核 **`0B/0B` spill**）完成端到端单 Arena 异步卸载与 2-CTA 融合核实测（详见 [MiniMax-H3 Arena Offload Benchmark](../../benchmarks/results/2026-12-12-dit-bitmap-fp8-arena-bench.md) 与 [`bitmap_fp8` 2-CTA DiT Benchmark](../../benchmarks/results/2026-12-13-w083-bitmap-fp8-dit-bench.md)）：

| 实测指标 | BitLoom v2 `bitmap_fp8` 实测 | 工程收益与突破 |
| :--- | :---: | :--- |
| **MiniMax-H3 DiT 计算吞吐（`M=1024..4096`, SM86）** | **`44.0 TFLOPS`**（`ZERO_ESC` **`50.1 TFLOPS`**） | 紧凑 36-word nibble scratch（SMEM **`54→45.02 KiB`** 解锁 `128×64` 双 CTA 驻留）+ SWAR 消除 `em1_or>=14` 假阳性 NaN（256/256 E4M3 `0-ULP`），延迟降 **`-32.0%..-38.5%`（`1.47×–1.63×`）** |
| **单 DiT Block 6 投影计算耗时（`M=4096` / `M=1024`）** | **`73.3 ms/blk`** / `18.9 ms/blk` | `M=4096` 由 `115.3 ms` 压至 `73.3 ms`（`-36.4%`）；双缓冲 Zero-D2H 将 36 次碎拷贝合为 1 次 `cudaMemcpyAsync`，隐藏 `72.9%–85.5%` PCIe H2D |
| **52-Block 整模常驻显存** | **`40.1 → 0.72 GB`（`-98.2% VRAM`）** | 40 GB 级视频 DiT 可在单张 20 GB GPU 上流式推理；单 Arena 打包 `356.9 MB/blk`（`7.41 bpw`, `32.07 dB`） |
| **工作区与窄 N 调优 + 编译门控** | **`64 → 0 MiB` workspace · `0B` spill** | `M=17..24` 窄 N 提速 `-55.0%..-57.3%`（`2.34×`）；全三代 `49/49` 核 **`0B/0B` spill** |

- **后续演进**：在 `SM89 / SM120` 硬件窗口完成 `4× A-FP8` DiT 融合核满载成片复测，对标原生 `MXFP8` 实现同速或更快的常驻生成与更低 RMSE。
