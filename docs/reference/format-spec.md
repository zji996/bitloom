# BitLoom Format IR Specification (Target & Implemented)

本文档是 BitLoom 终态量化格式的规范真源，定义统一格式 IR、Checkpoint 落盘契约、四大物理原语的位级排布与融合解码约束。分层配比与精度-带宽矩阵见 [quant-precision-matrix.md](quant-precision-matrix.md)，薄 Fork 与 Open-Core 边界见 [docker/README.md](../../docker/README.md) 与 [open-core-release.md](open-core-release.md)，面向人类阅读的交互图解见 [quant-format.html](../explainers/quant-format.html)。

> **状态标注规则**：`[Implemented]` 表示已落地并经单测/实测验证；`[Proposed]` 表示终态设计规范（Gate 2/3 按序定稿），与现行实现严格区分。

## 1. 架构契约：单路径 `WxA16` 与统一 IR

- **单路径主干 + 现代卡双精度尾端 `[Implemented — WxA16 & SM89/SM120 A-FP8]`**：
  - **Decode（`M < 48`）及 SM86 全路径**：自研原语（`escape_int6/7`、`qat_mxfp4`、`bitmap_bf16_fp8`）寄存器直解 **BF16** 并汇入 FP32 累加主循环，零 HBM 回写与激活量化误差（严禁维护破坏低熵的 `INT8` `WxA8` 双路径）。
  - **SM89/SM120 Prefill（`M ≥ 48`）**：权重 1 bit 不改，仅切尾端 0-ULP 直出 `FP8 E4M3` 配 `1×128` 在线 FP8 激活直喂 `4× FP8` Tensor Core（`qat_mxfp4` 可直调 SM120 `mxf4`），绕开 BF16 半速墙。
- **算法与运行时解耦 `[Implemented]`**：`bitloom-packer` 落盘 `config.json`（注入 `quant_method="bitloom"`, `online_packing=false`）、`bitloom_config.json`（`bitloom_core.schema.BitLoomConfig`）与 4 类原语张量；`bitloom-kernels` 与 `bitloom-vllm` 直接消费，零运行时重打包。
- **熵压缩红线 `[Implemented]`**：`escape_int6` 与 `bitmap_bf16_fp8` 严禁 Hadamard 旋转（高斯最大熵定理吃掉压缩空间），仅允许对角方差均衡（SINQ）。

## 2. 终态 Checkpoint 目录与张量契约 `[Implemented — v1 / v2]`

```text
<checkpoint-dir>/
├── config.json                      # 原始 HF/ModelScope 配置 + 注入的 quantization_config (online_packing=false)
├── tokenizer*.json / merges.txt ... # 原样复制的分词器与预处理配置
├── bitloom_config.json              # BitLoom 统一 IR（format_version="0.1"|"0.2", activation_dtype="bf16", k_group=256）
├── pack_manifest.json               # 离线体检与打包统计（逐层 bpw、逃逸率、SQNR、sinq_absorbed 真值）
└── model.bitloom.safetensors        # 物理原语权重 + 未量化保留层/已吸收 RMSNorm（8B 对齐零拷贝 mmap 进 GPU）
```

线性层 `<prefix>`（权重原形状 `[N, K]`，后缀常量统一定义于 `bitloom_core.schema.TENSOR_SUFFIX_*`）在 Format v1（`"0.1"`）下的张量命名（v2 `"0.2"` 扩展见 §4）：

| 原语（v1） | 落盘张量（后缀） | Dtype & 形状 | 说明 |
| --- | --- | --- | --- |
| `escape_int6` `[Implemented]` | `.main_plane` / `.escape_values` / `.block_escape_offsets` / `.row_scale` / 可选 `.input_scale` | `u32 [N,kb,kg/8]` / `i8 [E]` 或 `u8 [ceil(3E/4)]` / `u32 [N*kb+1]` / `f32 [N]` / `bf16 [K]` | `kb = ceil(K / kg)`（默认 `kg=256`，沿 `K` 零填充）；`offsets[N*kb]==E` 为哨兵；`col_scales` 离线吸收进前置 Norm/`up_proj`（`sinq_absorbed=true` 不写 `.input_scale`），仅阻断层落盘 `.input_scale` |
| `qat_mxfp4` `[Implemented]` | `.qweight` / `.ue8m0_scales` | `u32 [N, K/8]` / `u8 [N, K/32]` | 零损耗保留原生 4-bit E2M1（保留 `±0.0`）+ UE8M0 离散网格；v2 仅压 UE8M0 尺度（§4.2，禁压缩 E2M1） |
| `bitmap_bf16_fp8` `[Implemented]` | `.sign_mant` / `.exp_bitmap` / `.exp_dict` / `.escape_exps` / `.block_escape_offsets` / FP8 `.group_scales` | `u8 [N,kb,kg]` 或 `[N,kb,kg/2]` / `u32 [N,kb,kg/16]` / `u8 [N,3]` / `u8 [E]` 或 `[ceil(E/2)]` / `u32 [N*kb+1]` / `u16 [N,G]` | 2-bit 定长位图（`0..2` 命中 Top-3 指数，`3` 触发逃逸）；BF16 存 `1S+7M` 字节，FP8 存 2×`1S+3M` nibble + BF16 组缩放；v2 升级见 §4.2 |
| `plain_int` `[Proposed]` | `.qweight_lo4` / `.qweight_hi2` / `.scales` | 4+2 双位平面（16 权重 = 3×`uint32`） | 定长基线或透传外部 Humming / Marlin |

## 3. 四大物理原语位级规范

### 3.1 `escape_int6`（主力 PTQ，推荐逻辑 INT7）`[Implemented]`

- **逻辑范围与 4-bit 主平面**：SINQ 均衡后量化 $q = \text{clip}(\text{round}(W / \Delta), -q_{\max}, q_{\max})$（默认 `logical_bits=7`）。小端 `uint32` 打包 8 个 4-bit 补码 nibble（低 nibble = 低 `K`，尾不足 `k_group` 填 `0x0`）：`|q| <= 7` 直存补码，`>= 8` 写哨兵 `0x8` 并将逃逸值顺序写入 `escape_values`。
- **1D `K_BLOCK = 256` 缓存行块布局 + 哨兵偏移**：`core`/`packer`/`kernels` 逐字节一致；沿 `K` 按 `k_group = 256`（兼容 `128`）切分，`main_plane` 为 `uint32 [N, kb, 32]`（128 B/块 = 1 条 Cache Line）。v1 `block_escape_offsets` 为 `uint32 [N * kb + 1]`，块 `b = row * kb + k_idx` 逃逸段为 `[offsets[b], offsets[b+1])`，支持零解包 TP N/K 切片与 Warp `cp.async` 预取（SM86 `B=1` 达 **578.8 GB/s / 76.2% 峰值**）。
- **离线跨层 SINQ 吸收**：共享前置 `input_layernorm` 的投影组联合 `compute_shared_col_scales` 吸收进 Norm（自动适配 `w*s` 与零中心 `(1+w)*s-1`）；SwiGLU/GEGLU 先将 `down_proj` 列缩放吸收进 `up_proj` 输出行，再联合 `(gate_proj, up_proj)` 吸收进 `post_attention_layernorm`。已吸收层零 `.input_scale`；阻断层（`o_proj`、`linear_attn.out_proj`、`mtp.fc`）落盘 `.input_scale`（`bf16 [K]`）并标记 `sinq_absorbed=false`。
- **`escape_value_bits=6`（64 项 `FP8-E4M3` 精确对齐准对数 LUT，`[Implemented]`）**：
  $$\text{bpw}_{\text{esc8}} = 4.0 + 8 p_{\text{esc}} + \frac{32}{K_{\text{block}}} + \frac{32}{K} \approx 5.21\text{–}5.57,\quad \text{bpw}_{\text{esc6}} = 4.0 + 6 p_{\text{esc}} + \text{meta} \approx 4.91\text{–}5.09$$
  正半轴 32 码为 `[8..15]`(+1) + `[16..30]`(+2) + `[32..60]`(+4) + `[64..120]`(+8)，负半轴镜像；v1 每 4 码打 3 字节。`Qwen3.5-0.8B`（`ER=18%`）实测 `25.7654 dB`（较 `esc8` 省 `0.36 bpw` 反高 `+0.0938 dB`），内外圈全码同时为精确 `int8_t` 与 0-ULP `FP8 E4M3`。

### 3.2 `qat_mxfp4`（QAT 原生无损转译 `[Implemented — v1 & v2 CUDA Kernels]`）

- 针对原生 QAT（E2M1 + UE8M0, `g=32`）权重禁止反量化重定量：寄存器查 16 项 LUT 将 4-bit E2M1 转为 BF16 基值，再与 UE8M0 在指数域整数偏置相加（零浮点乘法），直入 `WxA16` 主循环。
- Gate 1 实测 E2M1 熵 $H_{16}\approx 3.94$ bpw，严禁二压 4-bit E2M1；Format v2 保持 `.qweight` 逐字节不动，仅压 UE8M0 Top-7 尺度至 `4.0938 bpw`（§4.2）。

### 3.3 `bitmap_bf16_fp8`（保留层 / Super Experts 无损压缩 `[Implemented — v1 & v2 CUDA Kernels]`）

- 实测 `Qwen3.5-4B` 全模型 BF16 指数熵 `2.593 bits`，Top-4 指数覆盖 **84.0%**（`embed_or_head` **85.4%**）。定长 2-bit 位图（3 高频指数 + `11` 逃逸）消除 SIMT 发散，寄存器常数时间 0-ULP 复原 BF16（v1 `~12.1 bpw`，v2 `~10.6–11.0 bpw`）或 FP8（`~7.2 bpw`，§4.2）。

### 3.4 反向 MoE 超级专家契约 `[Implemented — CUDA-Graph-Safe]`

- 共享专家走 `escape_int7`（或低占比 `bitmap_bf16_fp8`）；每层按离群敏感度 $w_i$（严禁按频率 $f_i$）剥离 $m \le 4$ 个 Super Experts 至谓词早退分支（`bf16_indexed_moe_gemm` / `bitmap_bf16_fp8`，未命中 0 访存），主干连续 `[E_b, ...]` 经 `escape_int6_moe_gemm` / `escape_int7_v2_moe_gemm` 执行，单张 `CUDAGraph` 覆盖全路由组合。

## 4. Format v2（`"0.2"`）位级契约 `[Implemented — Dense & 3D MoE CUDA Kernels, 100% 0B Spill across SM86/SM89/SM120]`

Format v2（`FORMAT_VERSION_V2 = "0.2"`，参考真源 `bitloom_core.format_v2`）严格**向下兼容 v1（`"0.1"`）**，不改动 v1 默认值与张量；`BitLoomConfig` 在 `"0.2"` 下强校验所有 `escape_int6` 层为 `logical_bits=7, escape_value_bits=6`（`ensure_version()`）。所有 3/4/5/6-bit 变宽流采用**块/行内字节对齐 LSB-first 位序**（第 $i$ 码占 `[i*w .. i*w+w-1]`，尾字节未用高位清零）。

- **CLI 打包与 vLLM 无缝加载契约**：`bitloom pack-gold --format-version 0.2` 统一产出 Dense 与 3D MoE Format v2 检查点（非线性块字节 Water-filling `gamma=1.5` + SINQ 早停，喉咙层沿用 0-ULP `bitmap_bf16`）；`bitloom_vllm` 按 `bitloom_config.json` 自动无缝加载 v1（`"0.1"`）与 v2（`"0.2"`）检查点，Dense 与 3D MoE 均原生支持 `TP=1/2`、`EP=1/2`、`ep_balance_plan.json` 与全量 CUDA Graph（零 host sync）。
- **1D 变宽流 4B 保护字与安全护栏（P0-A / P0-B）**：`.escape_values`（`escape_int7_v2`）、`.l2_exp_indices`（`bitmap_bf16_v2`）、`.escape_exps`（`bitmap_fp8_v2`）在 `pack_*` / `slice_*` 输出时零填充至 `pad4(L) = ((L + 3) // 4 + 1) * 4` 字节。**P0-A**：`pad4(L)` 仅保障 32-bit 双字读安全，不保障无界 16B `cp.async`，CUDA 核尾块采用受限拷贝或冷路径回退；`unpack_*` 强校验物理长度等于 `pad4(L)` 且保护字节全 `0`。**P0-B**：单条变宽流逻辑长度硬上限 **`< 2^32` 字节（4 GiB）**，超限按 N/E 分片。

### 4.1 分层偏移表（`HierarchicalOffsets`：`256+u16` 与 Escape `64+14b/2b` 融合）

- **BF16 / FP8（`256 块/页 + u16`）**：对 $B = N \cdot k_b$ 块（3D MoE 按 `b = (e * N + r) * kb + k_idx` 展平，满足 `< 4 GiB` 上限）：`.offset_page_bases` `u32 [(B//256)+1]`、`.offset_local_u16` `u16 [B+1]`（页首 `0`），无分支查址 `page_bases[i>>8] + local_u16[i]`（$\le 65{,}280$，`0.0630 bpw`）。
- **`escape_int7_v2` 融合表（`64 块/页 + 14b 偏移 + 高 2b mode`）**：页大小 `ESCAPE_V2_OFFSET_PAGE_BLOCKS = 64`（$63 \times 192 = 12{,}096 < 16{,}384$ 永不溢出），`local_u16[b] = (mode << 14) | local_byte_offset`（尾哨兵 `mode = 0`），省去 `.block_tail_modes`（`0.06445 bpw`）。读址显式掩码 `off = page_bases[b>>6] + (local_u16[b] & 0x3FFF)`、`mode = min(local_u16[b] >> 14, 2)`、`w = mode + 4`。
- **TP 零解包重基**：Col-TP 页对齐 N-slice 复用 `local_u16`（仅清尾哨兵 mode）+ `page_bases` 标量减法；非对齐 N-slice 与 Row-TP K-slice 纯整数重基。

### 4.2 原语张量、CUDA 访存安全与 0-Spill 融合核契约

| 原语（v2） | 张量后缀（`TENSOR_SUFFIX_*`） | Dtype & 形状 | 位级规范与物理位费 |
| --- | --- | --- | --- |
| `bitmap_bf16_v2` | `.sign_mant` / `.exp_bitmap` / `.exp_dict` / `.l2_exp_indices` / `.l2_offset_{page_bases,local_u16}` / `.l3_escape_exps` / `.l3_offset_{page_bases,local_u16}` | `u8 [N,kb,kg]` / `u32 [N,kb,kg/16]` / `u8 [N,10]` 或 `[10]` / `u8 [pad4(B_l2)]` / `u32+u16` / `u8 [E2]` / `u32+u16` | L1 2-bit（`0..2→dict[0..2]`，`3→L2`）；L2 3-bit + 4B 保护字（`0..6→dict[3..9]`，`7→L3 Raw8`）；$K \le 256$ 用 `per_matrix_dict`。严格 **0-ULP**，`12.1→~10.6–11.0 bpw` |
| `bitmap_fp8_v2` | `.sign_mant` / `.exp_bitmap` / `.exp_dict` / `.escape_exps` / `.offset_{page_bases,local_u16}` / `.group_scales` | `u8 [N,kb,kg/2]` / `u32 [N,kb,kg/16]` / `u8 [N,3]` 或 `[3]` / `u8 [pad4(B_esc)]` / `u32+u16` / `u16 [N,G]` | L1 2-bit Top-3；`.escape_exps` 块内 4-bit LSB-first + 4B 保护字（$\le 128$ B/块），TP 切片零解包；全 256 FP8 E4M3 严格 **0-ULP** |
| `escape_int7_v2` | `.main_plane` / `.escape_values` / `.offset_{page_bases,local_u16}` / `.row_scale` / 可选 `.input_scale` | `u32 [N,kb,kg/8]` / `u8 [pad4(B_esc)]` / `u32 [(B//64)+1]` + `u16 [B+1]` / `f32 [N]` / `bf16 [K]` | 64 块/页融合偏移嵌 2-bit mode（`00→4b[8..15]`、`01→5b[8..30]`、`10→6b[8..120]`、`11` 禁用）于 `local_u16[15:14]`；LSB-sign `c=(j<<1)|neg`，块内字节对齐 + 4B 保护字（$\le 192$ B/块）。省 `-0.25~-0.28 bpw` |
| `qat_mxfp4_v2` | `.qweight` / `.ue8m0_scale_dict` / `.ue8m0_scale_indices` / `.ue8m0_scale_escapes` / 可选 `.ue8m0_scale_escape_offsets` | `u32 [N,K/8]` / `u8 [7]` / `u8 [N,ceil(3G/8)]` / `u8 [E_s]` / `u32 [N+1]` | `.qweight` 固定 4-bit E2M1 与 v1 一致；压 `UE8M0 (g=32)` Top-7 字典 + 3-bit 索引（`7→Raw8`）；`E_s=0` 省偏移表（`4.25→4.0938 bpw`），严格 **0-ULP** |

- **非 4B 行步长安全读法**：`exp_dict`（BF16 `10 B/行`、FP8 `3 B/行`）与 `ue8m0_scale_indices`（步长 `ceil(3G/8)`）严禁按奇数行指针强转 `uint32_t*`。
- **全三代 0-Spill 已落地融合核（`sm_86`/`sm_89`/`sm_120` 100% `0B/0B` spill）**：
  - **`escape_int7_v2` Dense (`escape_int7_v2_gemm`) & 3D MoE (`escape_int7_v2_moe_gemm` / `_out`，56 核入口)**：不按 mode 分支热循环；统一 64-bit 窗口动态位宽 `w = mode + 4` + 256B SMEM 重排 `LSB-sign s_lut64`（`5` PTX 指令），3D MoE 完整覆盖 `P<=8`、`8<P<=32` Zero-Transpose TC 与 `P>32` Grouped TC（复用 `PrebuiltMoEGroups` 与 `w2` 免归约快路径，SM86 `cos=0.999999`、`0.988×–1.000×` 持平 v1 核并省 `-3.56%..5.5%` 显存）。
  - **`qat_mxfp4_v2` (`qat_mxfp4_v2_gemm`) & `bitmap_bf16_v2` (`bitmap_bf16_v2[_merged]_gemm`)**：`qat_mxfp4_v2` 采用 Top-7 双寄存器多字节 `PRMT`（0-ULP 且 `M=8` 快于 v1 `+9.3%`）；`bitmap_bf16_v2` 采用 `L3<=1` 填 `dict_hi` 第 8 槽免 rank 快路径 + 8 码批量 `PRMT`（SM86 延迟敏感热路径保留 v1，合并流较双流快 `+8.3%..+30.6%`）。

### 4.3 `escape_int7_v2` 无 LUT 宽度无关算术解码

提取 $w = 4 + \text{mode} \in \{4, 5, 6\}$ 位无符号码 `c` 后，单套无分支公式通吃三档并 0-ULP 直出 BF16 / FP8：

```cpp
uint32_t neg = c & 1u, j = c >> 1;               // 4b: 0..7, 5b: 0..15, 6b: 0..31
uint32_t fp8 = (neg << 7) | (0x50u + j);         // 0-ULP FP8-E4M3 (±8..±120)
uint32_t bf16 = (neg << 15) | (0x4100u + (j << 4)); // 0-ULP BF16 (±8.0..±120.0)
```
