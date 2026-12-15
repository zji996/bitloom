# W053 审计与模拟报告：Ada Lovelace (`SM89`) 全系红利适配、`nvcc/ptxas -arch=sm_89` 真实零溢出审计与校准 Roofline 预测

- **归档日期**：2026-12-12（`W053` / `P5-7`）
- **目标硬件谱系**：NVIDIA Ada Lovelace（`SM89`）全系 —— 消费级中高端（`80 SM`, RTX 4080 Super 级）、消费级旗舰（`128 SM`, RTX 4090 级）与专业工作站/数据中心级（`142 SM`, L40S / RTX 6000 Ada 级），同时严格保持 Ampere (`SM86`, 68 SM) 与 Blackwell (`SM120`, 170 SM) 零回退
- **编译与验证工具链**：CUDA `13.2` (`V13.2.86`) `nvcc` / `ptxas` + `readelf`（面向 `compute_89 / sm_89` 真实编译与 PTX 指令核查）；本地 Ampere `RTX 3080 20GB (SM86)` 实机回归验证全部 5 个改动扩展
- **结构化数据**：[`benchmarks/data/2026-12-12-ada-sm89-compile-audit-and-sim.json`](../data/2026-12-12-ada-sm89-compile-audit-and-sim.json)
- **纯 CPU 模拟单测**：[`tests/test_ada_sm89_simulation.py`](../../tests/test_ada_sm89_simulation.py)

> [!IMPORTANT]
> **证据口径声明（严禁混淆实测与预测）**：因当前暂缺物理 Ada (`SM89`) 硬件，本报告严格区分两类证据：
> 1. **真实实测（Empirical）**：全部 5 个 CUDA 扩展的 `nvcc -gencode=arch=compute_89,code=sm_89 --ptxas-options=-v` 真实编译、寄存器/静态 SMEM/零溢出统计、`nvcc --ptx -arch=sm_89` 指令级审计、ELF `EF_CUDA_SM=0x59` 核验，以及本地 RTX 3080 (`SM86`) 实机 50/50 回归测试。
> 2. **软件模拟与校准预测（Simulated / Predicted）**：Ada (`80 / 128 / 142 SM`) 的 `<2 ms` capability probe 分派模拟、五档 SM 连续 Split-K 波形利用率分析，以及基于实测 SM86 (`760 GB/s`) 与 SM120 (`1,792 GB/s`) 效率系数校准的 `Gemma 4 26B-A4B (MTP=2)` Roofline 吞吐预测（**未经物理 Ada 硅片实跑**）。

---

## 1. 全内核连续 `sm_count` 自适应与 Ada `100 KB/SM` SMEM 硬上限护栏（代码变更审计）

对全部 5 个 CUDA 扩展逐行审计后，消除了所有遗留的 SM86 硬编码台阶与 Ada 100 KB SMEM 风险，同时精确保留了 `W052` 在 SM86 上实证会回退的 4 个 `high_sm (sm_count >= 128)` 保护分支：

| CUDA 扩展 | `W053` 前遗留问题 | `W053` 改动 | SM86 / SM120 保护与 Ada 红利 |
|---|---|---|---|
| `afp8_prefill_cuda.cu` | `choose_split_k` 含 `(sm_count >= 128) ? 2*sm : 1.5*sm` 硬台阶；`zero_ctas` 硬编码 `64`；`launch_afp8_bitmap_fp8` 缺动态 SMEM 登记 | 统一改为连续 `target_ctas = sm_count * 2`；`zero_ctas = min(P, sm_count)`；全部 3 个启动模板加 `static_assert(SMEM_BYTES <= 99 * 1024)` 并补齐 `afp8_maybe_configure_dynamic_smem` | SM120 (`170 SM`) 与 Ada `128/142 SM` 行为 100% 不变；**Ada `80 SM` 在 `qkv_sl M=64` 自动由 `128 CTA (sk=1)` 升级至 `256 CTA (sk=2)`** |
| `bitmap_fp8_cuda.cu` | 缺 `current_device_sm_count()`，硬编码 SM86 阈值 `272` (`4*68`)、`102` (`1.5*68`)、`68`、`N<=4096`；动态 SMEM 阈值 `49152` 且缺 relaxed CUDAGraph 模式 | 引入缓存式 `current_device_sm_count()`，连续化为 `4*sm_count`、`(sm_count*3)/2`、`sm_count`；动态 SMEM 阈值对齐 `44032` + relaxed CUDAGraph + `99 KiB` `static_assert` | **SM86 (`68 SM`) 阈值逐位全等（`272/102/68`）零回退**；Ada `80/128/142 SM` 与 SM120 `170 SM` 在 `5120×5120` DiT 与宽投影上自动解锁 Split-K |
| `qat_mxfp4_cuda.cu` | 缺 `current_device_sm_count()`，硬编码 SM86 阈值 `68` / `136` / `96`；动态 SMEM 阈值 `49152` 且缺 relaxed CUDAGraph 模式 | 引入 `current_device_sm_count()`，连续化为 `sm_count` / `2*sm_count` / `(sm_count*3)/2`；对齐 `44032` + relaxed CUDAGraph + `SMEM_BYTES + 4096 <= 99 KiB` `static_assert` | SM86 (`68 SM`) 保持原有分块；Ada `80/128/142 SM` 与 SM120 `170 SM` 完整获得连续 2-wave Split-K |
| `escape_int6_cuda.cu` | `M <= 8` 下 `base_ctas <= sm_count && kb >= 16` 被包裹在 `if (high_sm)` 内；缺编译期 `99 KiB` SMEM 断言 | 将亚 1 波次窄深矩阵 `Split-K=4` 提至 `if (high_sm)` 之前连续生效；保留 `W052` 实证的 4 个 `high_sm (>=128)` 护栏；新增 `99 KiB` `static_assert` | SM86 Gemma 4 宽矩阵（`N>=2112`, `base_ctas>=132>68`）100% 零扰动；Ada `128/142 SM` 自动吃满全部 `high_sm` 红利；Ada `80 SM` 窄深矩阵解锁 `Split-K=4` |
| `bitmap_bf16_cuda.cu` | 已完成连续 `sm_count` 化，缺编译期 `99 KiB` SMEM 断言 | 补齐 `launch_tc_smallm_bitmap` 与 `launch_prefill_bitmap_tc` 的 `99 KiB` `static_assert` | 全架构 100% 兼容，最大单 CTA SMEM `36.0 KiB` 远低于 Ada `99 KiB` 上限 |

---

## 2. [实测] 全部 5 个 CUDA 扩展 `nvcc/ptxas -arch=sm_89` 零溢出与 PTX 指令审计

在本地使用 CUDA `13.2` (`V13.2.86`) 对改动后的全部 5 个 CUDA 扩展执行真实 `nvcc -gencode=arch=compute_89,code=sm_89 --ptxas-options=-v` 编译及 `nvcc --ptx -arch=sm_89` 指令级审计：

### 2.1 全扩展 `sm_89` 编译、寄存器溢出与 SMEM 硬上限总表（实测）

| 扩展 | 编译 / PTX 退出码 | 内核实例数 | 寄存器溢出 (`stores / loads`) | 寄存器范围 | 最大静态 SMEM | 最大单 CTA 总 SMEM (`<= 99 KiB`) | `FP8 mma.m16n8k32` | `BF16 mma.m16n8k16` | `prmt.b32` | SM120 专属指令泄漏 | 警告 / 错误 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `escape_int6` | `0 / 0` | `220` | **`0 B / 0 B` (0/220)** | `18..204` | `19,712 B` | **`55,296 B` (`54.0 KiB`)** | `0` | `4,304` | `626` | **`0`** | **`0`** |
| `bitmap_bf16` | `0 / 0` | `40` | **`0 B / 0 B` (0/40)** | `12..138` | `96 B` | **`36,864 B` (`36.0 KiB`)** | `0` | `1,008` | `4,623` | **`0`** | **`0`** |
| `bitmap_fp8` | `0 / 0` | `30` | **`0 B / 0 B` (0/30)** | `12..235` | `96 B` | **`55,296 B` (`54.0 KiB`)** | `0` | `784` | `3,172` | **`0`** | **`0`** |
| `afp8_prefill` | `0 / 0` | `52` | **`0 B / 0 B` (0/52)** | `20..148` | `14,336 B` | **`52,224 B` (`51.0 KiB`)** | **`880`** (46 核) | `0` | `2,788` | **`0`** | **`0`** |
| `qat_mxfp4` | `0 / 0` | `26` | **`0 B / 0 B` (0/26)** | `12..204` | `4,160 B` | **`40,960 B` (`40.0 KiB`)** | `0` | `1,312` | `1,124` | **`0`** | **`0`** |
| **合计** | **5/5 PASS** | **`368`** | **`0 B / 0 B` (0/368)** | `12..235` | `19,712 B` | **`<= 54.0 KiB << 99.0 KiB`** | **`880`** | `7,408` | `12,333` | **`0`** | **`0`** |

### 2.2 `afp8_prefill` `sm_89` 硬件 FP8 MMA 与纯 ALU 位构造核查（实测）

对 `nvcc --ptx -arch=sm_89` 产出的 `.target sm_89` PTX（`220,528` 行）与 `nvcc --cubin -arch=sm_89` 产出的 `sm_89` ELF（`readelf -h`: `Flags=0x6005904`, `EF_CUDA_SM=0x59=89`）执行自动化指令扫描：

- **硬件 FP8 Tensor Core 精确命中**：全部 `46` 个计算核（`afp8_esc6_direct_tc_smallm_kernel` ×12、`afp8_prefill_esc6_gemm_kernel` ×12、`afp8_prefill_bitmap_fp8_gemm_kernel` ×8、`afp8_esc6_moe_grouped_kernel` ×14）共生成 **`880` 条 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`**，软件仿真函数 `afp8_mma_m16n8k32_e4m3_emu` 引用数为 **`0`**。
- **纯 ALU `esc6 → FP8 E4M3` 位构造命中**：
  - 4-bit 主平面无分支查表常量 `0x44403800` / `0x4E4C4A48` 各命中 **`329` 次**，配套 **`2,788` 条 `prmt.b32`** 指令；
  - 6-bit 逃逸码到 `FP8 E4M3` 指数基址 `+0x50`（`+80`）纯整数位构造命中 **`3,426` 次**；
  - 动态激活量化生成 **`1,398` 条** Ada 原生硬件指令 **`cvt.rn.satfinite.e4m3x2.f32`**。
- **零 SM120 专属指令泄漏**：全 5 个扩展的 `sm_89` PTX 中 `tcgen05` / `m16n8k64` / `e2m1` / `nvfp4` / `sm_100` / `sm_120` 出现次数全部为 **`0`**。
- **工具链版本实证发现**：本机系统自带 `/usr/bin/cuobjdump` 为 CUDA `12.0`（早于 CUDA `13.x` ELF ABI v8 且 CUDA `12.0` `ptxas` 早于 PTX ISA `8.4` 的 `sm_89` `mma.sync.m16n8k32.e4m3` 支持）；因此 Ada 部署 `A-FP8` 要求 **CUDA `12.4+`（PTX ISA `8.4+`）**，本审计以 CUDA `13.2` `nvcc --ptx -arch=sm_89` + `ptxas -v -arch=sm_89` + `readelf` 闭环验证。

### 2.3 本地 Ampere `SM86` 实机零回退验证（实测）

在本地 RTX 3080 20GB (`SM86`) 上对改动后的全部 5 个 CUDA 扩展完成实时 JIT 重编与端到端数值/CUDAGraph 回归：**`50/50 PASS`（`0 FAIL`）**，覆盖 `escape_int6`（含 `esc6` 64 码字 0-ULP、MoE、Super Expert、3 融合胶水核）、`bitmap_bf16`、`bitmap_fp8`、`afp8_prefill` 与 `qat_mxfp4`。

---

## 3. [模拟] Ada (`80 / 128 / 142 SM`) 能力微探针与五档 SM 连续波形利用率

由纯 CPU 单测 [`tests/test_ada_sm89_simulation.py`](../../tests/test_ada_sm89_simulation.py) 覆盖验证：

### 3.1 `<2 ms` 启动期微探针分派策略（纯 CPU 模拟）

| Ada 规格（`SM89`） | SM 数 | BF16 / FP8(`F32 acc`) 峰值 | 模拟实测比 `R = t_bf16 / t_fp8` | 自动 `prefill_mode` (`阈值 2.8`) | `escape_int7` / `bitmap_fp8` (`M >= 48`) | `bitmap_bf16` / `qat_mxfp4` |
|---|---:|---|---:|---|---|---|
| 消费级中高端（RTX 4080 Super 级） | `80` | `104.5 / 209.0 TFLOPS`（半速 BF16） | **`3.50×`** (`>= 2.8`) | **`fp8`** (`afp8_min_m=48`) | 自动激活 `A-FP8` Prefill | 保持纯 `WxA16` (0-ULP) |
| 消费级旗舰（RTX 4090 级） | `128` | `165.2 / 330.3 TFLOPS`（半速 BF16） | **`3.80×`** (`>= 2.8`) | **`fp8`** (`afp8_min_m=48`) | 自动激活 `A-FP8` Prefill | 保持纯 `WxA16` (0-ULP) |
| 专业/数据中心级（L40S / RTX 6000 Ada 级） | `142` | `362.0 / 366.0 TFLOPS`（全速 BF16） | **`1.90×`** (`< 2.8`) | **`bf16`**（零误触） | 保持纯 `WxA16` | 保持纯 `WxA16` |

### 3.2 五档 GPU (`68 / 80 / 128 / 142 / 170 SM`) 连续 `sm_count` 波形利用率（纯 CPU 模拟）

基于真实 `Gemma 4 26B-A4B (TP=1)` 6 组 Dense + MoE `w13/w2` + `lm_head` 形状统计：

| SM 规格 | 代表架构 | `A-FP8` SM 覆盖率 (`total_ctas >= SM`) | `A-FP8` 严格 1-CTA/SM 均值波次填充 | Gemma 4 全模型组合波次填充 | 关键收益 |
|---|---|---:|---:|---:|---|
| `68 SM` | Ampere RTX 3080 (`SM86`) | `100.0%` | `87.2%` | **`91.7%`** | 与 `W052` 最优路径 100% 一致，窄矩阵补齐 `Split-K=4` |
| `80 SM` | Ada RTX 4080S 级 (`SM89`) | `100.0%` | `78.8%` | **`85.2%`** | 移除 `sm_count>=128` 台阶后，`qkv_sl M=64` 升级 `256 CTA (sk=2)` |
| `128 SM` | Ada RTX 4090 级 (`SM89`) | `100.0%` | `86.5%` | **`87.0%`** | 完整继承 `W047` 全部 `high_sm` + 连续 Split-K 红利 |
| `142 SM` | Ada L40S / 6000 Ada 级 (`SM89`) | `100.0%` | `83.1%` | **`87.1%`** | 全速 BF16 零误触 `A-FP8`，全模型高波次填充 |
| `170 SM` | Blackwell RTX 5090 (`SM120`) | `100.0%` | `74.1%`（2-CTA/SM 流水 `>95%`） | **`80.6%`** | 与 `W047` 实测最优路径 100% 零回退 |

---

## 4. [校准预测] Ada Lovelace (`SM89`) Roofline 吞吐模拟器（`Gemma 4 26B-A4B, MTP=2`）

### 4.1 双天花板（HBM DMA ‖ SM `esc6` 解码 ALU）Roofline 模型与实测锚点校准

采用无逐卡硬拟合参数的物理双缓冲重叠 Roofline 模型（`p=4` 反映 2-stage `cp.async` DMA 与 SM 寄存器位解码流水重叠）：

$$
\text{BW}_{\text{eff, esc6}} = \left( (0.88 \cdot \text{BW}_{\text{HBM}})^{-4} + (3.90 \cdot N_{\text{SM}} \cdot f_{\text{GHz}})^{-4} \right)^{-1/4}
$$

- **关键架构洞见**：
  - 在 Ampere `RTX 3080 (68 SM × 1.71 GHz = 116.3 SM·GHz)` 上，`esc6` SM 解码上限约 `454 GB/s < 669 GB/s` HBM 上限，因此受限于 SM MIO/ALU 通道（实测 `~420–435 GB/s`，约 `56%` 峰值 HBM）；
  - 在 **Ada `128 SM`（RTX 4090 级：`128 SM × 2.52 GHz = 322.6 SM·GHz`）** 上，`esc6` SM 解码上限飙升至 **`1,258 GB/s > 887 GB/s` HBM 上限**，**彻底消除 SM86 式 MIO/ALU 瓶颈**，解码有效带宽平滑落入 HBM 饱和区（预测 `~839 GB/s`，达 **`83.3%`** 峰值 GDDR6X 带宽！）。

#### 跨代端到端实测锚点校准验证（`MAPE = 4.97%`，最大误差 `7.72% < 8%`）

| 实测锚点（`Gemma 4 26B-A4B, MTP=2`） | 实测吞吐 (`tok/s`) | Roofline 模型预测 (`tok/s` / `step_ms`) | 绝对相对误差 |
|---|---:|---:|---:|
| `[实测 W047]` SM120 RTX 5090 (`TP=1`) `B=1` Code | `303.68` | `307.23` (`8.23 ms`) | `1.17%` |
| `[实测 W047]` SM120 RTX 5090 (`TP=1`) `B=1` Prose | `270.60` | `283.51` (`8.23 ms`) | `4.77%` |
| `[实测 W047]` SM120 RTX 5090 (`TP=1`) `B=4` Batch (`e2e`) | `711.44` | `656.53` (`13.72 ms`) | `7.72%` |
| `[实测 W047]` SM120 RTX 5090 (`TP=1`) `B=8` Batch (`e2e`) | `1,104.03` | `1,039.69` (`17.70 ms`) | `5.83%` |
| `[实测 W052]` SM86 双 RTX 3080 (`TP=2`) `B=1` Code | `220.79` | `210.09` (`12.04 ms`) | `4.85%` |
| `[实测 W052]` SM86 双 RTX 3080 (`TP=2`) `B=1` Prose | `205.29` | `193.87` (`12.04 ms`) | `5.56%` |
| `[实测 W052]` SM86 双 RTX 3080 (`TP=2`) `B=4` Batch (`e2e`) | `435.43` | `414.97` (`21.70 ms`) | `4.70%` |
| `[实测 W052]` SM86 双 RTX 3080 (`TP=2`) `B=8` Batch (`e2e`) | `654.19` | `620.20` (`29.68 ms`) | `5.20%` |
| **8 组跨代实测锚点汇总** | — | **MAPE = `4.97%`** | **Max = `7.72% (< 8%)`** |

### 4.2 [模拟预测] Ada Lovelace (`SM89`) `Gemma 4 26B-A4B (MTP=2)` 预期吞吐

> 以下数据为上述已校准 Roofline 模型的**理论外推预测（置信区间约 `±8%`）**，待取得物理 Ada 卡后直接复测核对：

| Ada 硬件配置（模拟预测） | 有效 `esc6` Decode 带宽 | `B=1` Code (`tok/s` / TPOT) | `B=1` Prose (`tok/s` / TPOT) | `B=4` Batch (`e2e tok/s`) | `B=8` Batch (`e2e tok/s`) | 显存与部署说明 |
|---|---:|---:|---:|---:|---:|---|
| **Ada 128-SM（RTX 4090 级, `TP=1`, `24 GiB`, `1,008 GB/s`）** | `839.4 GB/s` (`83.3%`) | **`~215.2`** (`4.65 ms`) | **`~198.6`** (`5.04 ms`) | **`~442.5`** | **`~693.8`** | `18.46 GB` Gold 单卡可装，余 `~5.5 GiB` 供 KV/运行时（建议配合 `Auto-KV=fill`）；单卡 `B=8` 预期略超双 3080 `TP=2` (`654 tok/s`) |
| **Ada 142-SM（L40S / 6000 Ada 级, `TP=1`, `48 GiB`, `864 GB/s`）** | `744.4 GB/s` (`86.2%`) | **`~195.2`** (`5.12 ms`) | **`~180.2`** (`5.55 ms`) | **`~398.1`** | **`~622.9`** | 全速 BF16 保持纯 `WxA16`；`48 GiB` 单卡留出 `~28 GiB` 超大 KV 空间 |
| **Ada 80-SM（2× RTX 4080S 级, `TP=2`, `32 GiB`, `2×736 GB/s`）** | `591.3 GB/s/卡` (`80.3%`) | **`~231.1`** (`4.33 ms`) | **`~213.2`** (`4.69 ms`) | **`~470.4`** | **`~705.1`** | 半速 BF16 自动开启 `A-FP8` Prefill，`TP=2` 充裕容纳 128K KV |

### 4.3 [模拟预测] Ada 128-SM (RTX 4090 级) `M=128` 稠密 Prefill `A-FP8` 增益预测

在半速 BF16 消费级 Ada (`165.2 TFLOPS BF16` vs `330.3 TFLOPS FP8 F32-acc`，`R=3.8× ≥ 2.8`) 上，微探针自动激活 `A-FP8`（`M >= 48`），预测 `Gemma 4 26B-A4B (TP=1)` 6 组稠密投影在 `M=128` 延迟对比如下：

| 形状 (`N×K`) | 预测 `WxA16 BF16` (`us`) | 预测 `A-FP8 E4M3` (`us`) | 预测 `A-FP8` 提速 |
|---|---:|---:|---:|
| `qkv_sl` (`8192×2816`) | `133.4` | **`75.8`** | **`1.76×`** |
| `o_sl` (`2816×4096`) | `68.7` | **`40.9`** | **`1.68×`** |
| `qkv_fl` (`9216×2816`) | `149.6` | **`84.6`** | **`1.77×`** |
| `o_fl` (`2816×8192`) | `133.4` | **`78.2`** | **`1.71×`** |
| `shared_gu` (`4224×2816`) | `70.7` | **`41.4`** | **`1.71×`** |
| `shared_dn` (`2816×2112`) | `37.4` | **`22.8`** | **`1.64×`** |

> 注：以上为稳健 Roofline 保守预测（已扣除每 token 动态 FP8 量化及 Split-K 归约开销）；在真实半速 BF16 消费卡上（参考 `W047` RTX 5090 实测 `1.91×–6.39×`），当矩阵进一步受限于 BF16 TC 流水线气泡时，实际 `A-FP8` 增益有望高于保守 Roofline 值。

---

## 5. 结论与待物理验证项

1. **已验证闭环**：BitLoom 全部 5 个 CUDA 扩展已在真实 `nvcc -arch=sm_89`（CUDA `13.2`）下实现 **`368/368` 内核实例 0 溢出、0 警告/错误、0 SM120 指令泄漏、单 CTA SMEM `<= 54.0 KiB << 99.0 KiB`**；`afp8_prefill` 在 `sm_89` 精确生成 `880` 条硬件 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` 与 `3,426` 处纯 ALU `esc6 → FP8 E4M3` 位构造；本地 SM86 实机 50/50 回归全绿；纯 CPU Ada 模拟器与 Roofline 模型以 `4.97%` MAPE（最大 `7.72%`）校准并纳入常驻回归门禁。
2. **尚未物理验证（明确边界）**：以上第 3–4 节中 Ada (`80 / 128 / 142 SM`) 的实际硅片运行微基准、CUDAGraph 捕获实测、L2 命中率红利（RTX 4090 `72 MB` L2）与端到端 `vllm serve` 吞吐均属校准模拟预测，待具备物理 Ada GPU 时执行实机复核。
