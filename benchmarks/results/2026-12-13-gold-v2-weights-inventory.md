# BitLoom Gold v2 (`format_version="0.2"`) 常用旗舰权重归档清册（Weights Inventory）

- **日期**：2026-12-13
- **打包硬件**：单卡 NVIDIA GeForce RTX 3080 20GB（Ampere `SM86`，`CUDA_VISIBLE_DEVICES=0`，流式分块打包，峰值显存 `< 2 GiB`）
- **归档逻辑根目录**：`<SMR_BITLOOM_V2_ARCHIVE>/`
- **量化配方**：`bitloom pack-gold --format-version 0.2`（BitLoom Gold v2，`gold_version="2.0"`），严格遵守 BitLoom Gold 四原则（全部直采原生 **BF16 母版**，零二次有损量化）：
  - **主干有损原语 (`escape_int7_v2`)**：非线性块字节水填（`gamma=1.5`，块内动态 `4/5/6-bit` 逃逸载荷）+ 64 块/页融合分层偏移（`u14+2b mode`）+ SINQ 早停（`tol=1e-2`）+ 2D 融合兄弟层（`shared_expert` / `shared_mlp` / 未吸收 `QKV`）联合精确 BF16 `input_scale`；
  - **咽喉层与草稿头 (`bitmap_bf16` v1)**：`embed_tokens` / `lm_head`、内置 `mtp.*`、独立 MTP/DFlash2 草稿头严格 0-ULP 无损（`k_group=256`，逐行 Top-3 指数词典）；
  - **无损控制面与 Super Experts (`bf16`)**：每层 MoE 校准免费 Top-4 Super Experts、Router（含 `*.mlp.router.gate` / `*.mlp.gate.wg`）、Vision Tower、Norm、`hyper_connection`、`indexer` 与 Host/Optane PLE N-gram 巨表原样原生 BF16/FP32 透传。
- **元数据落盘口径说明**：`config.json` 的 `quantization_config` 写入 `format_version == "0.2"` 与 `"config_file": "bitloom_config.json"`；`bitloom_config.json` 写入 `format_version == "0.2"` 与 `metadata.gold_version == "2.0"`；打包清单文件为 `pack_manifest.json`（含 `format_version == "0.2"` 与 `gold_version == "2.0"`）。

---

## 一、6 套 BitLoom Gold v2 旗舰权重总览

| 模型目录（`<SMR_BITLOOM_V2_ARCHIVE>/...`） | BF16 母版体积 | v2 归档权重总磁盘体积 | **GPU 常驻体积** | **Host/Optane 卸载** | 有效位宽（全打包 / 主干） | GPU 载荷原语占比 (`esc_v2` / `bitmap` / `bf16`) | Dense 加权 SQNR | 打包耗时 | 存储形态 & 完整性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen3.5-4B-BitLoom-Gold-v2` | `9.320 GB` (`8.680 GiB`) | `4.039 GB` (`3.761 GiB`) | **`4.038 GB` (`3.761 GiB`)** | `0 B` | **`6.232 bpw`** (`2.568×`) / Dense `4.953` | `54.7% / 28.7% / 16.6%` | **`26.064 dB`** | `594.3 s` | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 14/14 `OK` + `README.md` |
| `gemma-4-26B-A4B-it-BitLoom-Gold-v2` | `51.612 GB` (`48.067 GiB`) | `18.836 GB` (`17.542 GiB`) | **`18.836 GB` (`17.542 GiB`)** | `0 B` | **`5.604 bpw`** (`2.855×`) / MoE `5.435` (`bb 5.094`) / Dense `5.013` | `80.3% / 6.0% / 13.8%` | **`26.317 dB`** | `4,485.6 s` | **5 分片** + `index.json` · `SHA256SUMS` 16/16 `OK` + `README.md` |
| `gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2` | `0.839 GB` (`0.782 GiB`) | `0.638 GB` (`0.594 GiB`) | **`0.638 GB` (`0.594 GiB`)** | `0 B` | **`12.157 bpw`** (`1.316×`) / 全层 0-ULP | `0.0% / 100.0% / 0.0%` | `∞` (0-ULP) | `12.3 s` | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 9/9 `OK` + `README.md` |
| `Qwen4-35B-A3B-BitLoom-Gold-v2` | `113.647 GB` (`105.842 GiB`) | `67.571 GB` (`62.930 GiB`) | **`26.610 GB` (`24.782 GiB`)** | **`40.961 GB` (`38.148 GiB`)** | **`5.370 bpw`** (`2.979×`) / MoE `5.160` (`bb 4.988`) / Dense `5.015` | `77.6% / 6.1% / 16.3%` | **`26.423 dB`** | `7,919.7 s` | **15 分片** + `index.json`（6 GPU / 9 PLE）· `SHA256SUMS` 38/38 `OK` + `README.md` |
| `Qwen4-35B-A3B-Dflash2-BitLoom-Gold-v2` | `0.790 GB` (`0.736 GiB`) | `0.662 GB` (`0.617 GiB`) | **`0.662 GB` (`0.617 GiB`)** | `0 B` | **`12.174 bpw`** (`1.314×`) / 47 线性层 0-ULP | `0.0% / 61.6% / 38.4%` | `∞` (0-ULP) | `10.8 s` | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 5/5 `OK` + `README.md` |
| `Hy-MT3-30B-A3B-BitLoom-Gold-v2` | `60.132 GB` (`56.002 GiB`) | `20.356 GB` (`18.958 GiB`) | **`20.356 GB` (`18.958 GiB`)** | `0 B` | **`5.412 bpw`** (`2.956×`) / MoE `5.313` (`bb 4.969`) / Dense `4.959` | `87.5% / 3.7% / 8.8%` | **`26.184 dB`** | `5,389.3 s` | **5 分片** + `index.json` · `SHA256SUMS` 17/17 `OK` + `README.md` |

> **口径说明**：
> - 体积同时标明十进制 GB (`10^9 B`) 与二进制 GiB (`2^30 B`)；"归档权重总磁盘体积"为全部 `.safetensors` 文件字节之和（含对齐 header），"GPU 常驻体积"为 `pack_manifest.json` 的 `gpu_resident_bytes`（不含 Host/Optane 卸载的 PLE N-gram 巨表）。
> - "GPU 载荷原语占比"按 GPU 常驻张量净字节划分：`esc_v2` = MoE 主干专家 + Dense 线性层；`bitmap` = 0-ULP `bitmap_bf16` 词表与草稿线性层；`bf16` = MoE Top-4 无损 Super Experts + 控制面 / Vision / 3D MTP / 非线性 codebook 透传。

---

## 二、真实 BitLoom Gold v2 vs v1 全面对比（同母版直出）

与首轮 Gold v1 归档（见 [2026-12-12-round1-gold-weights-inventory.md](2026-12-12-round1-gold-weights-inventory.md)）逐模型同口径对拍，Gold v2 在**每一套有损模型上均实现“体积更小 + 精度更高”的双重帕累托跃升**：

| 模型 | 对比维度 | Gold v1 (`0.1`) | **Gold v2 (`0.2`)** | **v2 vs v1 变化** |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen3.5-4B`** | 总磁盘权重体积 | `4.156 GB` (`3.870 GiB`) | **`4.039 GB` (`3.761 GiB`)** | **`-117.22 MB` (`-2.82%`)** |
| | 248 层 Dense 体积 / 位宽 | `2.327 GB` / `5.216 bpw` | **`2.210 GB` / `4.953 bpw`** | **`-117.26 MB` (`-5.04%`, `-0.263 bpw`)** |
| | Dense 加权 SQNR | `25.737 dB` | **`26.064 dB`** | **`+0.327 dB`** |
| | 全打包有效位宽 | `6.4487 bpw` | **`6.2318 bpw`** | **`-0.2169 bpw`** |
| **`gemma-4-26B-A4B-it`** | GPU 常驻总体积 | `19.630 GB` (`18.282 GiB`) | **`18.836 GB` (`17.542 GiB`)** | **`-793.72 MB` (`-0.74 GiB`, `-4.04%`)** |
| | 30 层 MoE 体积 / 位宽 | `16.259 GB` / `5.696 bpw` | **`15.516 GB` / `5.435 bpw`** | **`-743.55 MB` (`-4.57%`, `-0.260 bpw`)** |
| | 205 层 Dense 体积 / 位宽 | `1.081 GB` / `5.257 bpw` | **`1.031 GB` / `5.013 bpw`** | **`-50.20 MB` (`-4.64%`, `-0.244 bpw`)** |
| | Dense 加权 SQNR | `25.825 dB` | **`26.317 dB`** | **`+0.492 dB`** |
| | 全打包有效位宽 | `5.8556 bpw` | **`5.6038 bpw`** | **`-0.2518 bpw`** |
| **`gemma-4-26B-A4B-it-assistant`** | 全层 0-ULP 体积 / 位宽 | `0.638 GB` / `12.1567 bpw` | **`0.638 GB` / `12.1567 bpw`** | **`0 B`（咽喉 `bitmap_bf16` v1 热路径不变，升级 v2 元数据）** |
| **`Qwen4-35B-A3B`** | **GPU 常驻总体积** | `27.682 GB` (`25.781 GiB`) | **`26.610 GB` (`24.782 GiB`)** | **`-1,072.06 MB` (`-1.00 GiB`, `-3.87%`)** |
| | 40 层 MoE 体积 / 位宽 | `21.813 GB` / `5.417 bpw` | **`20.777 GB` / `5.160 bpw`** | **`-1,035.96 MB` (`-4.75%`, `-0.257 bpw`)** |
| | 310 层 Dense 体积 / 位宽 | `0.919 GB` / `5.220 bpw` | **`0.883 GB` / `5.015 bpw`** | **`-36.10 MB` (`-3.93%`, `-0.205 bpw`)** |
| | Dense 加权 SQNR | `25.961 dB` | **`26.423 dB`** | **`+0.462 dB`** |
| | 全打包有效位宽 | `5.6176 bpw` | **`5.3703 bpw`** | **`-0.2473 bpw`** |

> **核心工程收益**：
> 1. **`gemma-4-26B-A4B-it-BitLoom-Gold-v2`** 单卡 20 GB RTX 3080 部署直接多释放 **`+0.74 GiB` KV Cache**，同时 Dense SQNR 提高 **`+0.492 dB`**；
> 2. **`Qwen4-35B-A3B-BitLoom-Gold-v2`** GPU 常驻显存由 `25.78 GiB` 降至 **`24.78 GiB`（立省整 `1.00 GiB`）**，单张 32 GB RTX 5090 或双 RTX 3080 20GB 均留出更宽裕长上下文空间，且 Dense SQNR 提高 **`+0.462 dB`**；
> 3. **新纳入双旗舰**：`Hy-MT3-30B-A3B` 以 **`5.412 bpw`（主干 `4.96–4.97 bpw`）** 将 `60.13 GB` BF16 压缩 `2.956×` 至 **`18.96 GiB`**（单张 24 GB 卡即可部署），`Qwen4-35B-A3B-Dflash2` 47 层线性层全量 0-ULP 无损压至 `12.174 bpw`。

---

## 三、逐模型分层拆账与核验明细

### 1. `Qwen3.5-4B-BitLoom-Gold-v2`（社区 6 GB–8 GB 显存标杆）

- **母版来源**：`Qwen/Qwen3.5-4B`（BF16，`9.320 GB`，2 分片）
- **打包参数**：`--format-version 0.2`（`escape_int7_v2`, `gamma=1.5`, SINQ `tol=1e-2`, `k_group=256`, `pack_embed_bitmap=True`），耗时 `594.33 s`
- **分层明细**：
  - **248 层主干 2D 线性层**（`3.569B` 参数，`216` 层 SINQ 吸收 / `32` 层独立 `input_scale`）：`7.138 GB` → **`2.210 GB`**（`3.230×`，`4.953 bpw`，加权 **`SQNR = 26.064 dB`**，实测逃逸率 `0.185379`）
  - **1 层共享 `embed_tokens` / `lm_head`**（`635.70M` 参数）：`1.271 GB` → `0.974 GB`（`12.259 bpw`，0-ULP `bitmap_bf16` v1）
  - **8 层内置 `mtp.*` 2D 草稿线性层**（`120.59M` 参数）：`0.241 GB` → `0.186 GB`（`12.314 bpw`，0-ULP `bitmap_bf16` v1）
  - **Vision Tower (`model.visual.*`) 与控制面透传**（481 张张量，含 64 张 SINQ 吸收后的归一化层）：`0.669 GB` 原生 BF16
- **打包参数原语占比**：`escape_int7_v2` `82.52%` / `bitmap_bf16` `17.48%`
- **核验结果**：`248/248` v2 张量完整、`9/9` `bitmap_bf16` 逐位 `0-ULP`（`max_abs_err == 0.0`）、`621/621` 流式元数据有限且非负、`BitLoomQuantConfig.from_config` PASS、归档 `SHA256SUMS` **14/14 `OK`**。

### 2. `gemma-4-26B-A4B-it-BitLoom-Gold-v2`（主力多模态 MoE 标杆）

- **母版来源**：`google/gemma-4-26B-A4B-it`（BF16，`51.612 GB`，2 分片）
- **打包参数**：`--format-version 0.2`（`max_super_experts=4`, `k_group=256`, `max_shard_size_gb=5.0`），耗时 `4,485.57 s`
- **分层明细**：
  - **30 层 3D Reverse MoE**（`22.124B` 主干专家 + `713.69M` Top-4 无损 Super Experts = `120` 专家）：`45.676 GB` → **`15.516 GB`**（`2.944×`，综合 `5.435 bpw`，其中主干专家 **`5.094 bpw`**）
  - **205 层 2D Dense 投影**（`1.645B` 参数，`175` 层 SINQ 吸收 / `30` 层独立 `input_scale`）：`3.291 GB` → **`1.031 GB`**（`3.192×`，`5.013 bpw`，加权 **`SQNR = 26.317 dB`**）
  - **1 层共享 `embed_tokens` / `lm_head`**（`738.20M` 参数，262k 词表）：`1.476 GB` → `1.120 GB`（`12.139 bpw`，0-ULP `bitmap_bf16` v1）
  - **Vision Tower 与控制面透传**（747 张张量）：`1.169 GB` 原生 BF16
- **打包参数原语占比**：`escape_int7_v2` `94.24%` / `bitmap_bf16` `2.93%` / Super Experts BF16 `2.83%`（有损层综合逃逸率 `0.186175`）
- **核验结果**：5 分片（`model-00001..00005` + `model.safetensors.index.json`）共 2,227 张张量；`30/30` v2 MoE（含 `super_w13`/`super_w2`）+ `205/205` v2 Dense + `1/1` 词表 `0-ULP` + `939/939` 流式元数据全部 PASS；归档 `SHA256SUMS` **16/16 `OK`**。

### 3. `gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2`（配套 `MTP=2` 草稿头，100% 0-ULP）

- **母版来源**：`google/gemma-4-26B-A4B-it-assistant`（BF16，`0.839 GB`，48 张张量）
- **打包参数**：`--format-version 0.2 --all-bitmap-bf16`（`recipe="bitloom_gold_v2_bitmap_bf16"`），耗时 `12.27 s`
- **分层明细**：
  - `model.embed_tokens`（`268.44M` 参数）：`536.87 MB` → `405.86 MB`（`12.096 bpw`，0-ULP）
  - 22 层草稿线性层（`151.26M` 参数）：`302.51 MB` → `231.90 MB`（`12.265 bpw`，0-ULP）
  - 25 张 1D 控制面张量：`37.38 KB` 原生 BF16 透传
- **核验结果**：`23/23` `bitmap_bf16` 逐位 `0-ULP`（`max_abs_err == 0.0`）、`BitLoomQuantConfig.from_config` PASS、归档 `SHA256SUMS` **9/9 `OK`**。

### 4. `Qwen4-35B-A3B-BitLoom-Gold-v2`（中文 / 代码旗舰 MoE + Host/Optane PLE 分离）

- **母版来源**：`Qwen/Qwen4-35B-A3B`（BF16，`113.647 GB`，33 分片，1,466 张张量）
- **打包参数**：`--format-version 0.2`（`max_super_experts=4`, `k_group=256`, `max_shard_size_gb=5.0`），耗时 `7,919.70 s`
- **GPU 常驻 vs Host/Optane 卸载物理隔离**：
  - **GPU 常驻分片**（`model-00001-of-00015.safetensors` .. `model-00006-of-00015.safetensors`，共 6 片）：**`26.610 GB`（`24.782 GiB`）**，较 v1 直降 `-1.072 GB`（`-1.00 GiB`），0 张 N-gram 张量混入；
  - **Host/Optane PLE N-gram 独立分片**（`model-00007-of-00015.safetensors` .. `model-00015-of-00015.safetensors`，共 9 片）：**`40.961 GB`（`38.148 GiB`）**，128 张 `ngram_embedding.shard_*` 完整保留原生 BF16，0 张 GPU 张量混入。
- **分层明细**：
  - **40 层 3D Reverse MoE**（`31.709B` 主干 + `503.32M` Top-4 无损 Super Experts = `160` 专家）：`64.425 GB` → **`20.777 GB`**（`3.101×`，综合 `5.160 bpw`，其中主干专家 **`4.988 bpw`**）
  - **310 层主干 2D Dense 投影**（`1.409B` 参数，`40` 层 `down_proj→up_proj` SINQ 吸收 / `270` 层独立 `input_scale`）：`2.818 GB` → **`0.883 GB`**（`3.190×`，`5.015 bpw`，加权 **`SQNR = 26.423 dB`**）
  - **2 层非绑定词表 `embed_tokens` + `lm_head`**（`1.017B` 参数）：`2.034 GB` → `1.557 GB`（`12.244 bpw`，2/2 0-ULP）
  - **9 层内置 `mtp.*` 2D 草稿线性层**（`38.80M` 参数）：`0.078 GB` → `0.061 GB`（`12.656 bpw`，9/9 0-ULP）
  - **GPU 常驻原生 BF16 透传**（`3.331 GB`）：3D `mtp.layers.0.mlp.experts`（`1.611 GB`）+ `model.visual.*`（`0.889 GB`）+ 控制面 2D/1D（`0.831 GB`）
- **打包参数原语占比**：`escape_int7_v2` `95.50%` / `bitmap_bf16` `3.04%` / Super Experts BF16 `1.45%`（有损层综合逃逸率 `0.186214`）
- **核验结果**：`40/40` v2 MoE + `310/310` v2 Dense + **`50/50` 2D 融合兄弟 `input_scale` 逐位一致**（40 组 `mlp.shared_expert::gate_proj+up_proj` + 10 组未吸收 `self_attn::q_proj+k_proj+v_proj`）+ `11/11` `bitmap_bf16` 逐位 `0-ULP` + `1,183/1,183` 流式元数据 + 6 GPU / 9 PLE 分片零泄漏隔离全通；`tokenizer-compat/` 与自定义 `.py` 分词器完整保留；归档 `SHA256SUMS` **38/38 `OK`**。

### 5. `Qwen4-35B-A3B-Dflash2-BitLoom-Gold-v2`（DFlash2 扩散草稿头，100% 0-ULP）

- **母版来源**：`RadixArk/Qwen4-35B-A3B-Dflash2`（BF16，`0.790 GB`，81 张张量，5 层 `block_size=8`）
- **打包参数**：`--format-version 0.2 --all-bitmap-bf16 --skip-patterns router,codebook`（保留 2 张非 `nn.Linear` 查表参数 `candidate_selector.{predecessor,successor}_codebook` 为原生 BF16，确保 `DFlash2DraftModel` 零侵入加载），耗时 `10.78 s`
- **分层明细**：
  - **47 层草稿线性层**（`fc`、`candidate_selector.hidden_projection`、5 层 `self_attn.{q,k,v,o}_proj` + `mlp.{gate,up,down}_proj` + `{attention,mlp}_conv.kernel_projection`，`267.91M` 参数）：`535.82 MB` → **`407.68 MB`**（`1.314×` / `-23.91%`，`12.174 bpw`，**47/47 0-ULP**）
  - **2 张非矩阵候选码表 + 32 张 Conv/Norm 控制面张量**：`254.50 MB` 原生 BF16 透传（其中两张 `[248320, 256]` 码表占 `254.28 MB`）
- **核验结果**：整包 `662.21 MB`（`0.617 GiB`，较 BF16 `-16.21%`），`47/47` `bitmap_bf16` 逐位 `0-ULP`（`max_abs_err == 0.0`），`BitLoomQuantConfig.from_config` PASS，归档 `SHA256SUMS` **5/5 `OK`**。

### 6. `Hy-MT3-30B-A3B-BitLoom-Gold-v2`（混元翻译 MoE 旗舰）

- **母版来源**：`Tencent-Hunyuan/Hy-MT3-30B-A3B`（BF16，`60.132 GB`，13 分片，18,673 张张量）
- **打包参数**：`--format-version 0.2`（`max_super_experts=4`, `k_group=256`, `max_shard_size_gb=5.0`），耗时 `5,389.31 s`
- **分层明细**：
  - **47 层 3D Reverse MoE**（将源 18,048 张逐专家 2D 权重融合为 47 层 3D Reverse MoE：`27.500B` 主干 + `887.10M` Top-4 无损 Super Experts = `188` 专家）：`56.774 GB` → **`18.854 GB`**（`3.011×`，综合 `5.313 bpw`，其中主干专家 **`4.969 bpw`**）
  - **336 层主干 2D Dense 投影**（`1.170B` 参数：48 层 `self_attn` + L0 Dense MLP + 47 层 `shared_mlp`；`194` 层 SINQ 吸收 / `142` 层独立 `input_scale`）：`2.340 GB` → **`0.725 GB`**（`3.226×`，**`4.959 bpw`**，加权 **`SQNR = 26.184 dB`**）
  - **2 层非绑定词表 `embed_tokens` + `lm_head`**（`494.93M` 参数，120.8k 词表）：`0.990 GB` → `0.752 GB`（`12.149 bpw`，2/2 0-ULP）
  - **47 张 MoE Router（`*.mlp.router.gate.weight`）+ 240 张 Norm / `expert_bias`**：`25.09 MB` 原生 BF16/FP32 透传
- **打包参数原语占比**：`escape_int7_v2` `95.40%` / `bitmap_bf16` `1.65%` / Super Experts BF16 `2.95%`（有损层综合逃逸率 `0.186756`）
- **核验结果**：5 分片（`model-00001..00005` + `model.safetensors.index.json`）共 2,777 张张量；`47/47` v2 MoE（含 `super_w13`/`super_w2`）+ `336/336` v2 Dense + **`47/47` `mlp.shared_mlp::gate_proj+up_proj` 联合 BF16 `input_scale` 逐位一致** + `2/2` 词表 `0-ULP` + `1,193/1,193` 流式元数据全部 PASS；归档 `SHA256SUMS` **17/17 `OK`**。

---

## 四、流式加载与完整性总验收记录

对全部 6 套权重均执行了**无 OOM 字典序 safetensors 流式校验**、`BitLoomQuantConfig.from_config`（同时校验 HF `config.json` 与 `bitloom_config.json`）、全量 `bitmap_bf16` 逐位 `0-ULP` 还原比对、2D 融合兄弟层 `input_scale` 逐位一致性核验，以及本地 + 归档端双侧 `sha256sum -c SHA256SUMS`：

| 模型 | `config.json` / `bitloom_config` / `pack_manifest` | `BitLoomQuantConfig.from_config` | v2 张量核验 (MoE / Dense) | 2D 兄弟 `input_scale` 一致性 | `bitmap_bf16` 0-ULP 逐位核验 | 流式元数据有限/非负 | 双侧 `SHA256SUMS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-4B-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `0 / 248` PASS | N/A（已吸收） | **9 / 9 PASS** | `621 / 621` PASS | **14 / 14 OK** |
| `gemma-4-26B-A4B-it-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `30 / 205` PASS | N/A（已吸收） | **1 / 1 PASS** | `939 / 939` PASS | **16 / 16 OK** |
| `gemma-4-26B-A4B-it-assistant-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `0 / 0` (All-Bitmap) | N/A | **23 / 23 PASS** | `17 / 17` PASS | **9 / 9 OK** |
| `Qwen4-35B-A3B-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `40 / 310` PASS | **50 / 50 PASS** | **11 / 11 PASS** | `1,183 / 1,183` PASS | **38 / 38 OK** |
| `Qwen4-35B-A3B-Dflash2-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `0 / 0` (All-Bitmap) | N/A | **47 / 47 PASS** | `10 / 10` PASS | **5 / 5 OK** |
| `Hy-MT3-30B-A3B-BitLoom-Gold-v2` | `0.2` / `2.0` / `2.0` | **PASS** | `47 / 336` PASS | **47 / 47 PASS** | **2 / 2 PASS** | `1,193 / 1,193` PASS | **17 / 17 OK** |

- **治理与脱敏核验**：`audit-context.py` 与 `adr-index.py` 通过；`scripts/check_sanitization.py --files benchmarks/results/2026-12-13-gold-v2-weights-inventory.md` 及全部 6 套归档目录 `README.md` Model Card 扫描均为 **0 脱敏违规**。
