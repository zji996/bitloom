# BitLoom 量化格式精度矩阵与黄金配方指南

BitLoom 拒绝多档菜单膨胀，对外只打磨 **1 套默认自动寻优管线（BitLoom Gold v2）**，由 4 条硬原则自动把任意模型映射到三维帕累托（`bpw × 精度 × 硬件未锁算力`）的唯一最优解。

---

## 1. BitLoom 量化调优四原则

1. **零二压红线与 BF16 母版优先**：原厂已压至 ≤4-bit 的权重（如 MXFP4 QAT / `DeepSeek-V4.1-Flash` MoE）严禁二次有损量化，仅做 `qat_mxfp4_v2` 零损直译与尺度熵无损压榨；其余模型一律**优先从 BF16 母版直压**，不从二次压缩的 FP8/NVFP4 衍生版再量化。
2. **咽喉层 0-ULP / 高保真约束**：`embed_tokens`/`lm_head`、MTP/DSpark/DFlash2 草稿头、MoE 每层 `m ≤ 4` 个 Super Experts 走 **`bitmap_bf16`（`12.16 bpw`，0-ULP）**；高敏算力受限线性层（超敏 MLA、DiT 首尾 Block & AdaLN、或原厂 FP8/MXFP8）走 **`bitmap_fp8`（`~7.2–7.4 bpw`，`31.8 dB`，0-ULP 直喂未锁 FP8 TC）**；控制面（<1%）保留 BF16/FP32。
3. **有损主干单点最优（BF16 直压）**：优先从 **BF16 母版**直压主干线性层与路由专家，唯一主力档 **`escape_int7_v2`（Format `"0.2"`，`esc6` `FP8-E4M3` LUT `±120` + SINQ + 4/5/6-bit 动态位宽 + 非线性 RD `gamma=1.5`，`~4.95 bpw`）**。
4. **收益/风险比门控（ROI Gate）**：占整机显存 `<3%` 的高敏模块（大 MoE 的 MLA 与 Shared Experts），宁走 0-ULP `bitmap_fp8`/`bitmap_bf16` 也不为省 1–2% 显存赌精度。

---

## 2. 格式全景对比矩阵（基于 SM86 / SM89 / SM120 实测）

| 格式 / 原语 | 物理 `bpw` | 压缩比 | 精度实测（`Qwen3.5-0.8B / 4B`） | Decode `B=1` 提速 (SM86) | 现代卡 Prefill (SM89/SM120) | 唯一定位 |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **BF16（基线）** | `16.00` | `1.00×` | `0.0000` KL / `0 ULP` | `1.00×` | 部分硬件 **半速被锁 (`1×`)** | 精度参照基准 |
| **`bitmap_bf16`（0-ULP 无损 BF16）** | **`12.1–12.2`** | `1.31×` | **严格 `0-ULP` 逐位无损（∞ dB）** | **实测 `1.26–1.42×`（`897 GB/s` / `90.8%`）** | 访存受限，直接满带宽 | `embed`/`lm_head`、MTP/DFlash2、Super Experts |
| **`bitmap_fp8`（0-ULP FP8）** | **`7.19–7.41`** | **`2.16–2.22×`** | **实测 `31.8–32.2 dB`**（0-ULP 还原 FP8 E4M3） | **`~1.9–2.1×`**（DiT 2-CTA 核 **`44.0 TFLOPS`**） | **单遍满血 `4×` 未受限 FP8 TC** | 超敏 MLA、DiT Block/AdaLN、原厂 FP8/MXFP8 |
| **`escape_int7_v2`（Format `"0.2"` 主力）** | **`4.95`** *(v1 `5.09`)* | **`3.23×`** | **4B `4.95 bpw` 达 `26.06 dB` / KL `0.0159`（比 NVFP4 低 `3.27×`；`5.22 bpw` `26.87 dB` / KL `0.0146` 低 `3.58×`）** | **Dense `14K×4K` `1.94×` vs cuBLAS（`0B` spill）**；3D MoE 0-spill 持平 v1 再省 `-3.6%..5.5%` | **单遍 0-ULP 直出 `FP8 E4M3` → `4×` 未锁 FP8 TC** | **BitLoom Gold v2 唯一主力有损档**（Dense、Attn、MoE 路由专家） |
| **`qat_mxfp4_v2` (`E2M1+Top7 UE8M0`)** | **`4.09`** *(L2 `~3.65`)* | **`3.91–4.38×`** | **原厂 QAT 0-ULP 零转译损失**（禁用于 BF16 PTQ） | **实测 `3.64×–3.82×` vs cuBLAS（`697 GB/s`）** | **SM120 直调原生 `mxf4` → `8×`** | 原厂 MXFP4/NVFP4 QAT 零损接管 |
| *NVFP4 `E2M1 g16`（对比基线）* | *`4.50`* | *`3.56×`* | *4B ΔPPL `+0.1732` / KL **`0.0522`**（`20.55 dB`）* | *SM86 无硬件 FP4 TC，Decode 软解* | *`W4A4` 8×，4-bit 激活伤代码/词表/MTP* | 对比基线 |
| *定长 `RTN INT6`（对照）* | *`6.01`* | *`2.66×`* | *4B ΔPPL `+0.0812` / KL `0.0177`* | *非 2 幂位宽对齐开销高* | *同 BF16 半速受限* | 6-bit 参照线 |

> **核心突破**：`FP8-E4M3` 对齐 64 项 LUT（`±120`，内圈 `[-7..7]` + 外圈 64 码 100% 同时为精确 `int8_t` 与 0-ULP `FP8 E4M3`），叠加 Format v2 的 4/5/6-bit 动态位宽 + 64 块页融合 `u14+2b` + 非线性 RD（`gamma=1.5`），较 v1 再省 `-5.0%..5.5%` 显存且 SQNR 与吞吐双升。

---

## 3. 未受限算力自适应调度（零型号硬编码，`< 2 ms` 启动微探针）

部分消费级与工作站架构将 `BF16×BF16→FP32` 限速为半速（`1×`），而专业卡与未来解锁驱动的 Ada / Blackwell 显卡天然具备全速 BF16。BitLoom 严禁维护会过时的显卡型号表，而是在引擎启动期运行一次 **`< 2 ms` GEMM 微探针**（按 `GPU UUID + 驱动版本` 本地缓存）实测 `R = t_bf16 / t_fp8`，再配合可选环境变量 `BITLOOM_PREFILL_MODE=auto|bf16|fp8`：

- **`R ≥ 2.8`（实测确认当前卡/驱动 `BF16→FP32` 被限为半速）**：Prefill / DiT 门槛降至 `M ≥ 48`，自动启用 0-ULP 直出 `FP8 E4M3`（`4×` 未受限 FP8 TC）或 `mxf4`（`8×`）；
- **`R < 2.8`（专业卡 / 全速 BF16 / 未来驱动解锁）或 `SM < 89`**：默认全程保持全速无损 `A-BF16`（仅在极大 `M ≥ 256` 重 Prefill 且开启加速策略时再切 `A-FP8`）。

BitLoom 始终以 **同一份物理权重（零双份存储、零 Hadamard 旋转）** 按 `M` 自动切换解包尾端：

| 阶段 / 硬件 | 寄存器解包尾端 | 激活精度 | 物理本质与收益 |
| :--- | :---: | :---: | :--- |
| **Decode & `MTP=2` 验证（`M < 48`，全系卡）** | **`BF16`** | **无损 `BF16`** | SM120 BF16 算力拐点 $B^* \approx 37$，`M < 48` 纯 HBM 受限；守住 0 激活误差与最高 MTP 接受率 $\alpha$ |
| **Prefill & 大并发（`M ≥ 48`，SM89 / SM120）** | **0-ULP 直出 `FP8 E4M3`** | **`1×128` 块级 `FP8 E4M3`** | 查 64B `kLutToFp8[64]` 直喂未锁 `4×` FP8 TC，TTFT 提速 `1.8–3.0×`，绝不走 NVFP4 毁精度的 4-bit 激活 |
| **原厂 QAT 模型 Prefill（`M ≥ 64`，SM120）** | **原生 `MXFP4`** | **`MXFP4` / `FP8`** | 直调 `mma.sync.aligned.kind::mxf4.block_scale` 拿满 `8×` 算力，同时 Decode 保持 `A-BF16` 无损 |

---

## 4. 旗舰实测权重与超大模型落地对照

### 4.1 BitLoom Gold v2 旗舰实测权重矩阵（Format `"0.2"`，BF16 母版零校准直压）

| 旗舰模型 | BF16 母版 | **BitLoom Gold v2 实测** | 有效位宽 & 精度 | 分层配比与部署收益 |
| :--- | :---: | :---: | :---: | :--- |
| **Gemma 4 26B-A4B-it** *(多模态 MoE)* | `50.44 GB` | **`18.84 GB` (`17.54 GiB`)** | **`5.60 bpw` · `26.32 dB`** | **`2.86×`** 压缩；路由/主干 `escape_int7_v2` + 262K 词表 `bitmap_bf16` 0-ULP + `m≤4` Super Experts & Vision BF16 |
| **Hy-MT3-30B-A3B** *(30B 稀疏 MoE)* | `60.10 GB` | **`20.36 GB` (`18.96 GiB`)** | **`5.41 bpw` · `26.18 dB`** | **`2.96×`** 压缩；30B 模型轻松装入**单张 24 GB GPU** |
| **Qwen3.5-4B** *(Dense 248L)* | `8.65 GB` | **`4.04 GB` (`3.76 GiB`)** | **`4.95 bpw` 主干 · `26.06 dB`** | **`2.57×`** 压缩；KL `0.0159`（比 NVFP4 低 **`3.27×`**），`embed+MTP` 0-ULP |
| **Gemma 4 Assistant** *(MTP=2 草稿)* | `0.84 GB` | **`0.64 GB` (`0.59 GiB`)** | **`12.16 bpw` · 0-ULP** | **`1.32×`** 压缩；100% 0-ULP 无损，零投机接受率损耗 |
| **Qwen4-35B-DFlash2** *(扩散草稿)* | `0.79 GB` | **`0.66 GB` (`0.62 GiB`)** | **`12.17 bpw` · 0-ULP** | **`1.31×`** 压缩；线性层 100% 0-ULP + 原生 BF16 码本 |

### 4.2 原厂已预压超大模型：`DeepSeek-V4.1-Flash-1017`（实读 HF 48 分片 `475.26 GiB`）

实读官方 `config.json` 与 safetensors 头：`40` 层、`hidden=5120`、`moe_intermediate=2304`、`384` 专家（`top_k=6`）+ `3` 层 `MTP`/`DSpark` + 双主机内存 `Engram` 表。全程遵循四原则 **0-ULP 相对官方零额外损失**：

| 组件 | 官方形态 / 体积 | 现行 v2 方案（0-ULP） | 现行 v2 体积 | 叠加 L2 终态 |
| :--- | :---: | :--- | :---: | :---: |
| Routed MoE (`15,744` 专家) | `MXFP4` (`~277 GiB`) | **原则 1**：`qat_mxfp4_v2`（`4.09 bpw` Top-7 UE8M0） | **`~266 GiB`** | **`~238 GiB`**（码字熵 L2 `~3.65 bpw`） |
| Engram 查表（Host RAM） | `MXFP8` (`~189 GiB`) | `bitmap_fp8` 0-ULP 无损（`~6.3–7.0 bpw`） | **`~149–165 GiB`** | **`~149 GiB`**（PCIe 传表提速 `~25%`） |
| MLA + Shared Experts | `MXFP8` (`~7.5 GiB`) | **原则 4（<3% 不赌精度）**：`bitmap_fp8` 0-ULP | **`~5.9–6.5 GiB`** | **`~5.9 GiB`**（SM86 提速 `~1.22×`） |
| `embed` + `head` + Vision + `hc_*` | `BF16` + `F32` (`~3.9 GiB`) | **原则 2**：`bitmap_bf16` 0-ULP + 控制面保留 | **`~2.7–3.0 GiB`** | **`~2.7 GiB`**（129K `lm_head` 快 `~1.3×`） |
| **整机合计** | **`475.26 GiB`** *(GPU `288G`+RAM `189G`)* | **现行 v2 `qat_mxfp4_v2 + bitmap_fp8 + bitmap_bf16`** | **`~424–440 GiB`** | **`~395 GiB`**（无损白省 `~80 GiB`） |

### 4.3 语音模型（ASR & TTS）

ASR/Talker 主干走 `escape_int7`/`bitmap_fp8`，Encoder/Subtalker 锁 `bitmap_bf16`/BF16，声码器禁有损量化；完整配方见 [speech-extension.md](speech-extension.md)。

---

## 5. 类 Marlin 内置融合微核架构：通吃 Ampere / Ada / Blackwell 三代与未来格式扩展

原厂已预压权重（`MXFP4` / `MXFP8` / `NVFP4` / `FP8`）经 BitLoom 无损熵压缩后，**绝不走“解压写回 HBM → 再调 cuBLAS”的两段式慢路径**；BitLoom 内置与 **Marlin 同宗的寄存器级融合微核骨架**，通过 **「前端解包仿函数（Format Frontend）× 后端代际 MMA 引擎（Arch Backend）」正交解耦**，实现三代显卡通吃与低成本扩展：

### 5.1 类 Marlin 四大核心机制（零 HBM 回写，无损也能满速）

1. **`cp.async` 多级流水线 + Split-K 调度**：压缩字节流经 128-bit `cp.async` 异步多缓冲进 SMEM，与 Tensor Core 计算重叠；`B=1..8` 走向量化 GEMV（SM86 实测 `76%–79.5%` 峰值带宽），`B≥16` 走 `mma.sync` 分块 + Split-K 归约。
2. **纯寄存器位运算解包（替代浮点缩放与银行冲突查表）**：
   - **`qat_mxfp4` / `qat_mxfp4_v2` → BF16（SM80/86/89）**：`lop3`/`prmt` 拆 nibble + Top-7 UE8M0 双寄存器 `PRMT` + BF16 指数域整数偏置加法（零 `mul.f32`，每 2 权重仅 ~4 条 PTX）。
   - **`bitmap_fp8`（官方 FP8 / MXFP8）→ BF16（SM86）**：直接读 `6.3–7.4 bpw` 压缩流，1 周期 `prmt.b32` 查 Top-3 指数 + 位移拼 `__nv_bfloat162` 喂给 `mma.sync.m16n8k16`（DiT 2-CTA 核达 `44.0 TFLOPS`）。
   - **`bitmap_bf16` → BF16（全代通用）**：1 周期 `prmt.b32` + `lop3` 位拼 `sign_mant`，0-ULP 还原直喂 MMA。
   - **`escape_int7_v2`**：64 块/页融合 `u14+2b` + 动态 4/5/6-bit 窗口 + 重排 256B `LSB-sign s_lut64` 直出 `BF16`（Decode）或 **0-ULP 直出 `FP8 E4M3`**（SM89/SM120 Prefill）。
3. **前端 × 后端正交解耦（避免 $M \times N$ 算子爆炸）**：
   - **前端（Format Unpack Functor，~30–60 行 `__device__` 内联）**：从压缩流解出目标碎片（`BF16` / `FP8 E4M3` / `MXFP4`）；
   - **后端（Arch MMA Backend）**：
     - **Ampere `SM80/SM86` & 全系 Decode（`M < 48`）**：`BF16 × BF16 → FP32`（GEMV + `mma.sync.m16n8k16`）；
     - **Ada `SM89` Prefill（`M ≥ 48`）**：`FP8 × FP8 → FP16`（周期升 FP32，`4×` 未锁 `660 TFLOPS`）；
     - **Blackwell `SM120` Prefill（`M ≥ 48`）**：`mxf8f6f4`（`4×` `838 TFLOPS`）与 `mxf4`（`8×` `1,676 TFLOPS`）。

### 5.2 后续可直接平滑拓展的兼容对象（仅补前端解包仿函数即可自动享三代后端）

| 扩展对象 | 原厂形态 | BitLoom 前端接入方式（0 改后端 MMA） | 在 Ampere / Ada / Blackwell 上的收益 |
| :--- | :--- | :--- | :--- |
| **NVFP4 (`E2M1 + FP8_E4M3 g16`)** | 4.50 bpw（如 RedHatAI / NVIDIA 官方模型） | 新增 `nvfp4_unpack`（E2M1 位拆 + FP8 组缩放乘/查表）+ 可选 E2M1 码字熵无损再压至 `~3.9 bpw` | Ampere/Ada 获类 Marlin 满带宽直解；Blackwell SM120 Prefill 走原生 `nvf4` |
| **OCP MXFP6 (`E3M2 / E2M3 + UE8M0 g32`)** | 6.25 bpw | 6-bit 紧凑流位拆 + UE8M0 整数指数加直拼 BF16 / 原生 FP6 | Ampere 零浮点乘法直解 BF16；Blackwell SM120 直喂原生 `mxf8f6f4`（4× 满速 FP32 累加） |
| **DeepSeek Blockwise FP8 / MXFP8** | 8.00 bpw（`128×128` FP32 或 `32×32` UE8M0） | 复用 `bitmap_fp8` 无损压至 `~6.3 bpw`（0 误差） | Ampere 免软解浪费且省 22% 显存/带宽；Ada/Blackwell Prefill 零损直喂 4× FP8 TC |
| **传统 INT4 / AWQ / GPTQ / Q4_K** | 4.25–4.50 bpw | 复用经典 Marlin `lop3` INT4→BF16 前端（或由 `dispatcher.py` 透传外部 Humming/Marlin） | 平滑兼容存量开源权重，不分裂运行时 |
| **1.58-bit / Ternary (`{-1, 0, +1}`)** | ~1.6–2.0 bpw | 5 权重打入 1 字节查表解出 `{-1, 0, +1}` BF16/FP8 符号位 | 超低显存端侧/冷专家 Offload 场景直接复用同一套 MMA 骨架 |
