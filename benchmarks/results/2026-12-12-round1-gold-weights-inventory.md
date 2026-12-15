# BitLoom Gold 首轮定版权重清册（Round-1 Weights Inventory）

- **日期**：2026-12-12
- **打包硬件**：单卡 NVIDIA GeForce RTX 3080 20GB（Ampere SM86，流式分块打包）
- **归档根目录**：`<SMR_BITLOOM_ARCHIVE>/`
- **量化配方**：严格遵守 BitLoom Gold 四原则（全部源自原版 **BF16 母版**，零二次有损量化、咽喉/草稿层严格 0-ULP `bitmap_bf16`、主干单点最优 `escape_int7 esc6 t=0.18 SINQ`、MoE 每层校准免费 Top-4 Super Experts 无损保留、超大容量模型按 GPU 常驻 vs Host/Optane 卸载物理分片）。

---

## 一、首轮 4 款定版权重总览

| 模型目录（`<SMR_BITLOOM_ARCHIVE>/...`） | BF16 母版体积 | 归档权重总载荷 | **GPU 常驻体积** | **Host/Optane 卸载体积** | 量化主干有效位宽 (`bpw`) | 打包全层有效位宽 (`bpw`) | 存储形态 & 完整性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gemma-4-26B-A4B-it-BitLoom-Gold` | `51.61 GB` (`50.44 GB` 量化源) | `19.630 GB` (`18.28 GiB`) | **`19.630 GB` (`18.28 GiB`)** | `0 B` | MoE `5.696` / Dense `5.257` | **`5.8556 bpw`** (`2.732×`) | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 12/12 `OK` |
| `gemma-4-26B-A4B-it-assistant-BitLoom-Gold` | `0.839 GB` | `0.638 GB` (`0.59 GiB`) | **`0.638 GB` (`0.59 GiB`)** | `0 B` | **全层 0-ULP `bitmap_bf16`** | **`12.1567 bpw`** (`1.316×`) | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 9/9 `OK` + `README.md` |
| `Qwen3.5-4B-BitLoom-Gold` | `9.320 GB` | `4.156 GB` (`3.87 GiB`) | **`4.156 GB` (`3.87 GiB`)** | `0 B` | Dense `5.216` (`25.737 dB`) | **`6.4487 bpw`** (`2.481×`) | 单文件 `model.bitloom.safetensors` · `SHA256SUMS` 14/14 `OK` + `README.md` |
| `Qwen4-35B-A3B-BitLoom-Gold` | `113.647 GB` | `68.643 GB` (`63.93 GiB`) | **`27.682 GB` (`25.78 GiB`)** | **`40.961 GB` (`38.15 GiB`)** | MoE `5.417` / Dense `5.220` (`25.961 dB`) | **`5.6176 bpw`** (`2.848×`) | **17 分片 + `model.safetensors.index.json`**（`00001`–`00007` GPU / `00008`–`00017` PLE N-gram）· `SHA256SUMS` 40/40 `OK` + `README.md` |

> **注**：表内体积按十进制 GB (`10^9 B`) 与二进制 GiB (`2^30 B`) 双标；"打包全层有效位宽 (`effective_packed_bpw`)" 为 `pack_manifest.json` 中被 BitLoom 打包的全部参数（含 0-ULP `bitmap_bf16` 词表/MTP 层与 MoE Super Experts）的平均位宽，"GPU 常驻体积 (`gpu_resident_bytes`)" 包含所有打包权重及透传至 GPU 的 BF16 Vision Tower / 控制面 / 3D MTP 专家权重，不含需 mmap 卸载至 Host RAM / Optane 的 PLE N-gram 巨表。

---

## 二、逐模型分层拆分与精度核验

### 1. `gemma-4-26B-A4B-it-BitLoom-Gold`（主力多模态 MoE 标杆）

- **母版来源**：`google/gemma-4-26B-A4B-it`（BF16）
- **归档路径**：`<SMR_BITLOOM_ARCHIVE>/gemma-4-26B-A4B-it-BitLoom-Gold/`
- **打包参数**：`logical_bits=7`, `escape_value_bits=6`, `escape_target=0.18`, `use_sinq=True`, `k_group=256`, `max_super_experts=4`, `pack_embed_bitmap=True`
- **分层明细**：
  - **30 层 3D Reverse MoE**（`22.124B` 主干专家 + `713.69M` Top-4 无损 Super Experts）：`45.676 GB` → `16.259 GB`（`2.809×`）
  - **205 层 2D Dense 投影**（`1.645B` 参数，`175` 层 SINQ 吸收 / `30` 层独立 `input_scale`）：`3.291 GB` → `1.081 GB`（`3.043×`，`5.257 bpw`，加权 `SQNR = 25.825 dB`）
  - **1 层共享 `embed_tokens` / `lm_head`**（`738.20M` 参数，262k 词表）：`1.476 GB` → `1.120 GB`（`12.1391 bpw`，0-ULP `bitmap_bf16`）
  - **控制面与 Vision Tower 透传**（747 张张量）：`1.169 GB` 原生 BF16
- **有损层实际逃逸率**：`0.180145`（目标 `0.18`）；端到端基准见 [2026-12-12-bitloom-gold-vs-nvfp4-full-showdown.md](2026-12-12-bitloom-gold-vs-nvfp4-full-showdown.md)（ΔPPL `+0.0044`，29/29 PASS）。
- **完整性补齐**：已补充生成 `SHA256SUMS` 并完成远端 `sha256sum -c` 全量校验（12/12 `OK`，原权重零改动）。

### 2. `gemma-4-26B-A4B-it-assistant-BitLoom-Gold`（配套 `MTP=2` 草稿头，100% 0-ULP）

- **母版来源**：`google/gemma-4-26B-A4B-it-assistant`（`839.42 MB` BF16，48 张张量）
- **归档路径**：`<SMR_BITLOOM_ARCHIVE>/gemma-4-26B-A4B-it-assistant-BitLoom-Gold/`
- **打包参数**：`--all-bitmap-bf16`（原则 #2：草稿头禁止任何有损量化），`k_group=256`，单卡 RTX 3080 耗时 `12.77 s`
- **分层明细**：
  - **`model.embed_tokens`**（`[262144, 1024]`，`268.44M` 参数）：`536.87 MB` → `405.86 MB`（`12.096 bpw`，0-ULP）
  - **22 层草稿头线性层**（`pre_projection`、`post_projection`、4 层 `self_attn.{q,o}_proj` 与 `mlp.{gate,up,down}_proj`，`151.26M` 参数）：`302.51 MB` → `231.90 MB`（`12.265 bpw`，0-ULP）
  - **25 张 1D 控制面张量**（`*layernorm`、`q_norm`、`layer_scalar`、`model.norm`）：`37.38 KB` 原生 BF16 透传
- **无损核验**：全量 23/23 `bitmap_bf16` 解包逐元素对拍 + 25/25 透传字节比对，**48/48 张量 `max_abs_err == 0.0`（100% 严格 0-ULP）**；远端 `SHA256SUMS` 9/9 `OK`。

### 3. `Qwen3.5-4B-BitLoom-Gold`（社区 6 GB–8 GB 显存 1 分钟上手标杆）

- **母版来源**：`Qwen/Qwen3.5-4B`（`9.320 GB` BF16，2 分片，738 张张量）
- **归档路径**：`<SMR_BITLOOM_ARCHIVE>/Qwen3.5-4B-BitLoom-Gold/`
- **打包参数**：`logical_bits=7`, `escape_value_bits=6`, `escape_target=0.18`, `pack_embed_bitmap=True`, `k_group=256`，单卡 RTX 3080 耗时 `134.29 s`
- **分层明细**：
  - **248 层主干 2D 线性层**（`linear_attn`、`self_attn`、`mlp`，`3.569B` 参数，`216` 层 SINQ 吸收 / `32` 层独立 `input_scale`）：`7.138 GB` → `2.327 GB`（`3.068×`，`5.216 bpw`，加权 **`SQNR = 25.737 dB`**，实测逃逸率 `0.179993`）
  - **1 层共享 `embed_tokens`**（`[248320, 2560]`，`635.70M` 参数）：`1.271 GB` → `0.974 GB`（`12.259 bpw`，0-ULP）
  - **8 层内置 `mtp.*` 2D 草稿线性层**（`mtp.fc` + `mtp.layers.0.{self_attn,mlp}`，`120.59M` 参数）：`0.241 GB` → `0.186 GB`（`12.314 bpw`，0-ULP）
  - **Vision Tower (`model.visual.*`) 与控制面透传**（481 张张量，含 `64` 张 SINQ 吸收后的层归一化）：`0.669 GB` 原生 BF16
- **核验结果**：9/9 `embed_tokens` + `mtp.*` 层逐位 `0-ULP` 通过（`max_abs_err == 0.0`）；整包 `4.156 GB`（`3.87 GiB`）单文件 `model.bitloom.safetensors`，远端 `SHA256SUMS` 14/14 `OK`。

### 4. `Qwen4-35B-A3B-BitLoom-Gold`（首轮中文 / 代码旗舰 MoE + Host/Optane PLE 分离）

- **母版来源**：`Qwen/Qwen4-35B-A3B`（`113.647 GB` BF16，33 分片，1,466 张张量，含 `tokenizer-compat/` 与自定义分词脚本）
- **归档路径**：`<SMR_BITLOOM_ARCHIVE>/Qwen4-35B-A3B-BitLoom-Gold/`
- **打包参数**：`logical_bits=7`, `escape_value_bits=6`, `escape_target=0.18`, `max_super_experts=4`, `pack_embed_bitmap=True`, `max_shard_size_gb=4.5`，单卡 RTX 3080 流式分片打包耗时 `1,356.7 s`（22.6 分钟，峰值 RAM 受 `ShardedSafetensorsWriter` 约束在 `~4.5 GB` 缓冲内）
- **GPU 常驻 vs Host/Optane 卸载物理隔离**：
  - **GPU 常驻分片**（`model-00001-of-00017.safetensors` .. `model-00007-of-00017.safetensors`，共 7 片）：**`27.682 GB`（`25.781 GiB`）**，单张 32 GB RTX 5090 或双 RTX 3080 20GB（40 GiB）均可留足 KV Cache 稳跑！
  - **Host/Optane PLE N-gram 独立分片**（`model-00008-of-00017.safetensors` .. `model-00017-of-00017.safetensors`，共 10 片，0 张 GPU 张量混入）：**`40.961 GB`（`38.148 GiB`）**，完整保留 128 张 `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_<0..127>.weight` 原生 BF16，供 RAM / Optane 直接 mmap 卸载。
- **分层明细**：
  - **40 层 3D Reverse MoE**（256 专家/层 = `252` 主干 `escape_int7` + Top-4 无损 Super Experts，`31.709B` 主干 + `503.32M` Super Experts）：`64.425 GB` → **`21.813 GB`**（`2.954×`，综合 `5.417 bpw`，实测逃逸率 `0.179956`）
  - **310 层主干 2D Dense 投影**（30 层 `linear_attn` + 10 层 `self_attn` + 40 层 `mlp.shared_expert`，`1.409B` 参数，`40` 层 `down_proj→up_proj` SINQ 吸收）：`2.818 GB` → **`0.919 GB`**（`3.065×`，`5.220 bpw`，加权 **`SQNR = 25.961 dB`**）
  - **2 层非绑定词表 `embed_tokens` + `lm_head`**（`[248320, 2048]` × 2，`1.017B` 参数）：`2.034 GB` → **`1.557 GB`**（`12.244 bpw`，**2/2 0-ULP**）
  - **9 层内置 `mtp.*` 2D 草稿线性层**（`mtp.fc_embedding`、`mtp.fc_hidden`、`mtp.layers.0.self_attn.{q,k,v,o}_proj`、`mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj`，`38.80M` 参数）：`0.078 GB` → **`0.061 GB`**（`12.656 bpw`，**9/9 0-ULP**）
  - **GPU 常驻原生 BF16 透传**（`3.331 GB`）：
    - `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}`（2 张 3D 张量，`1.611 GB`，严格 0-ULP 保留免被有损 MoE 吞入）；
    - `model.visual.*` Vision Tower（111 张张量，`0.889 GB`）；
    - Qwen4 控制面 2D 张量（222 张，`0.818 GB`：`*hyper_connection*`、`*.indexer.*`、`*.mlp.gate.weight`、`*.ple.{key,value}_proj`）；
    - 1D/控制面小张量（602 张，`0.013 GB`：norms、`A_log`、`dt_bias`、`conv1d`、`shared_expert_gate`、`ple` 索引元数据）。
- **核验结果**：11/11 `bitmap_bf16` 层（`embed_tokens`、`lm_head` + 9 层 `mtp.*`）解包逐位 `0-ULP` 通过，3D `mtp.layers.0.mlp.experts` 与 `ngram_embedding.shard_{0,127}` 逐字节透传一致，`tokenizer-compat/` 与自定义 `.py` 分词器完整保留，远端 `SHA256SUMS` 全量 `OK`。

---

## 三、打包器演进与回归保障

配合首轮标杆权重打包，主仓 `packages/packer` 补齐了 5 项基础设施能力，并纳入纯 CPU 秒级单测（`tests/test_qwen4_and_round1_packer.py`）：

1. **`--all-bitmap-bf16` 纯无损草稿头模式**（`pack_gold_checkpoint(..., all_bitmap_bf16=True)`）：面向 `gemma-4-26B-A4B-it-assistant` 等独立草稿头，所有 2D 线性层与词表全走 0-ULP `bitmap_bf16`。
2. **Qwen4 控制面与 Host/Optane PLE 卸载分类**（`_is_control_plane_tensor` / `_is_host_offload_ngram_tensor`）：精准保护 `*hyper_connection*`、`*.indexer.*`、`*.mlp.gate.weight`（同时绝不误伤 `mlp.shared_expert.gate_proj`）、`*.shared_expert_gate.weight`、`*.conv1d.*`、`*.A_log`、`*.dt_bias`、`*norm*` 及非 N-gram `*.ple.*`；将 `ngram_embedding.shard_*` 单独计入 `host_offload_ngram_bytes` 与 `gpu_resident_bytes` 拆账。
3. **内置 `mtp.*` 草稿层 0-ULP 分流**（`_is_mtp_tensor` + `_discover_moe_layers_from_entries(..., skip_mtp=True)`）：2D `mtp.*` 线性层自动走 0-ULP `bitmap_bf16` 并写入 `layer_overrides`，3D `mtp.layers.*.mlp.experts` 跳过有损 MoE 分支、保留原生 0-ULP BF16。
4. **流式多 shard 写盘器**（`ShardedSafetensorsWriter` / `write_sharded_safetensors`，CLI `--max-shard-size-gb` 默认 `5.0`）：小模型（`<= 5.0 GB`）维持单文件 `model.bitloom.safetensors` 完全向后兼容，大模型自动按阈值边压边落盘为 `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`，并强制将 Host/Optane PLE N-gram 分片与 GPU 常驻分片物理隔离。
5. **辅助子目录拷贝**：`_copy_hf_auxiliary_files` 支持递归拷贝 `tokenizer-compat/` 等非隐藏辅助子目录，同时跳过一切权重文件。
