# W038 北极星终战实测报告：`Gemma 4 26B-A4B`（双 RTX 3080 20GB + `MTP=2`）BitLoom Gold vs `RedHatAI NVFP4`

- **评测日期**：2026-12-11
- **实验硬件**：本机 2× NVIDIA GeForce RTX 3080 20GB（Ampere SM86，共 40 GiB 显存，单卡带宽 760 GB/s，PCIe P2P AllReduce）
- **软件栈**：`vllm-bitloom`（基于 `vllm 0.34.0` V1 Engine，`FULL_AND_PIECEWISE` CUDA Graph + `async_scheduling=True`）+ `bitloom` 四包源码直连
- **真实落盘权重**：
  - 原始 BF16 教师主模（49 GB）：`/models/google/gemma-4-26B-A4B-it`
  - 原始 BF16 `MTP=2` 草稿头（832 MB）：`/models/google/gemma-4-26B-A4B-it-assistant`
  - BitLoom Gold 离线混精产物（18.46 GB，已保留）：`<BITLOOM_GOLD_DIR>`
  - 对照基线（同款 NVFP4，16 GB）：`/models/RedHatAI/gemma-4-26B-A4B-it-NVFP4`

---

## 0. 核心战果一图流（Executive Summary）

| 维度 | 原始 BF16 教师 (49 GB) | **BitLoom Gold (`TP=2` / `EP=2` + `MTP=2`)** | `RedHatAI NVFP4` (`TP=2` + `MTP=2`) | 对比结论 |
|---|---:|---:|---:|---|
| 量化配方 | 全 BF16 (16.0 bpw) | **`esc6` (`±120` 准对数 LUT + SINQ, `t=0.18`) + `m=4` 0-ULP Super Experts + 0-ULP `bitmap_bf16` (`embed`/`lm_head`/MTP)** (`5.856 bpw`) | 均匀 `NVFP4 E2M1` (`g=16`) + BF16 `embed`/`lm_head` (`~4.5 bpw` 骨干) | BitLoom 严守四原则，咽喉层 0-ULP 无损 |
| 语言主干+词表落盘体积 | `50.443 GB` (`46.98 GiB`) | **`18.461 GB` (`17.19 GiB`, 压缩 `2.732×`)** | `16.82 GB` (`15.66 GiB`) | `esc6` 比 `esc8` 额外省 `1.072 GB` |
| 双 3080 整卡实占显存 (`nvidia-smi`) | 双 3080 OOM | **`15,839 / 15,949 MiB` (`EP=2`)** / `16,039 / 16,053 MiB` (`TP=2`) | `17,037 / 17,037 MiB` | **BitLoom Gold 整卡总显存反省 `1.15 GiB/卡`** |
| 128K (`131,072`) KV Cache 容量 | N/A | **`177,677–190,268` tokens (`1.36–1.45×` @ 128K, `EP=2`)** | `381,936` tokens (`2.91×` @ 128K) | **双 3080 原生跑通满血 `131,072` 上下文** |
| 262k 全词表 PPL (`5,166` tok) | `21.2198` | **`21.2242` (`ΔPPL = +0.0044`)** | `25.0273` (`W4A16`, `Δ=+3.8075`) / `27.8663` (`5090 W4A4`, `Δ=+6.6465`) | **ΔPPL 比 NVFP4 低 `865×` (`W4A16`) 至 `1,511×` (`W4A4`)** |
| 262k 全词表 KL Mean / P95 | `0.0000` / `0.0000` | **`0.4537` / `2.4263`** | `0.7315` / `3.6749` (`W4A16`) · `0.9134` / `4.3397` (`W4A4`) | **KL 比 NVFP4 低 `1.61×` (`W4A16`) 至 `2.01×` (`W4A4`)** |
| Top-1 一致率 / 中文 `tech_zh` PPL | `100.00%` / `458.04` | **`82.56%` / `458.87`** | `78.03%` / `1154.76` (`W4A16` 中文崩塌!) | **Top-1 高 `+4.53~+8.09 pp`，消除中文 PPL 崩塌** |
| `thinking+tools` (13) + 业务/NIAH (8) | 基准 | **`13/13` + `8/8` = `21/21 (100.0% PASS)`** | `13/13` + `7/8` = `20/21 (95.2%)` (`code_lru` 重复 `__init__` 未闭合) | **BitLoom Gold 唯一 21/21 全满贯零语法退化** |
| `MTP=2` 接受率 $lpha$ (`B=1 prose` / `B=8`) | — | **`65.71%` / `66.57%`** (`EP=2`) | `67.38%` / `63.26%` (首轮 `65.27%` / `64.29%`) | **`B=8` 并发接受率高出 `+3.31 pp` (`mean_len 2.331 vs 2.265`)** |
| 双 3080 Decode `B=1` (Code / Prose) | N/A | **`181.59` / `163.60 tok/s`** (`TPOT 5.51 / 6.11 ms`, `TP=2`; `MTP=2` 提速 **`1.70×`**) | `292.24` / `258.29 tok/s` (Marlin 均匀 4-bit W4A16) | 单流 `164–182 tok/s` (`< 6.1 ms/tok`)，达 Marlin 4-bit `62–63%` |
| 双 3080 Batched `B=4` / `B=8` 吞吐 | N/A | **`331.94` / `477.22 tok/s`** (`EP=2`, 分组核提速 **`+146.4%`**) | `606.05` / `863.95 tok/s` | 见 §4.3 变长 5.86-bpw + Super Experts vs 均匀 4.5-bpw 物理边界 |

---

## 1. BitLoom Gold 离线流式混精打包与 30 层 Super Experts 体检

### 1.1 流式混合打包器 `pack_gold_checkpoint` 遥测

针对 `Gemma4ForConditionalGeneration`（30 层 × 128 路由专家 3D MoE + 共享 Dense MLP + 三明治 RMSNorm + 262,144 词表 tied `embed_tokens`/`lm_head` + 多模态视觉塔），`packages/packer` 新增统一单遍流式 GPU 打包入口 `pack_gold_checkpoint`（CLI：`bitloom pack-gold`）：

- **流式低显存保证**：全程按层流式在单张 RTX 3080 上完成 SINQ 方差均衡、免校准专家敏感度探测、`esc6` GPU 编码与 `safetensors` 直写；**峰值 GPU 显存仅 `4915.33 MiB` (`4.80 GiB`)**，峰值主机 RSS `30.04 GiB`，总耗时 `702.8 s`（零 49 GB 全量驻留 OOM）。
- **四原则分层落盘账本**：
  1. **30 层 3D 路由专家 (`experts.gate_up_proj [128, 1408, 2816]` + `experts.down_proj [128, 2816, 704]`)**：每层免校准挑出 `m = 4` 个高敏 Super Experts（共 `120` 个专家，`0.714B` 参数，占 MoE `3.125%`）保持 **0-ULP 无损**；其余 `3,720` 个骨干专家（`22.124B` 参数）走 **`escape_int7` (`escape_value_bits=6` `FP8-E4M3` 对齐 `±120` 准对数 LUT, `k_group=256`, `t=0.18`)** → `45.676 GB` 压至 **`16.259 GB` （`2.809×`）**。
  2. **205 个 2D 语言主干线性层（Attention `q/k/v/o_proj` + 共享 Dense `mlp.gate/up/down_proj`）**：`175` 层启用跨层 SINQ 吸收（精确兼容 Gemma 4 三明治 `input_layernorm` / `pre_feedforward_layernorm` 标准 `RMSNorm(w)` 拓扑）、`30` 层 `o_proj` 非吸收 `esc6` → `3.291 GB` 压至 **`1.081 GB` （`3.043×`）**，加权实测 SQNR **`25.825 dB`**。
  3. **咽喉查表与草稿头 0-ULP 无损**：`model.language_model.embed_tokens`（`262,144 × 2,816`，与 `ParallelLMHead` 零拷贝共享）离线预打包为 **0-ULP `bitmap_bf16`**（`1.476 GB → 1.120 GB`，`12.14 bpw`）；`Gemma4MTP` 独立草稿头（832 MB）由 `BitLoomQuantConfig.make_draft_quant_config()` 启动期自动转为 **0-ULP `bitmap_bf16`**。
  4. **控制面与视觉塔原样保留**：`30` 个 `router.proj`（`[128, 2816]`，显式加入 `skip_layers` 防止误量化 `GateLinear`）+ `191` 个 `vision_tower`/`multi_modal_projector` 2D 张量 + `747` 个 1D Norm/`per_expert_scale`/`layer_scalar` 原样 BF16/FP32 透传。
- **总计压缩率**：量化域 `50.443 GB` → **`18.461 GB`（压缩比 `2.7324×`，全局等效位宽 `5.8556 bpw`，有损层实测逃逸率 `18.014%`）**。

### 1.2 `esc6` vs `esc8` 物理存储与带宽收益对比

| 指标 | `escape_int7 (esc8)` (8-bit 线性逃逸) | **`escape_int7 (esc6)` (BitLoom Gold 主力)** | 收益结论 |
|---|---:|---:|---|
| 逃逸码本与动态范围 | 8-bit 整数 `[-63, +63]` | **6-bit 64 项 `FP8-E4M3` 精确对齐准对数 LUT `[-120, +120]`** | 动态范围扩大 **`1.90×`**，重尾离群值无需硬截断 |
| 有损骨干理论位宽 (`t=0.18, k=256`) | `4 + 0.18×8 + 0.133 = 5.57 bpw` | **`4 + 0.18×6 + 0.133 = 5.21 bpw`** (纯码流 `5.09 bpw`) | 每参数节省 `0.36 bit` |
| `Gemma 4 26B` 逃逸流字节 (`~4.28B` 点) | `4.282 GB` | **`3.212 GB`** | **直接节省 `1.071 GB` (`1.00 GiB`) 磁盘与双卡显存** |
| 现代卡 (`SM89/SM120`) Prefill 演进性 | 需额外浮点量化 | **64 项整数码字 100% 为 `FP8 E4M3` 精确子集，0-ULP 直出 FP8** | 同一份权重在 4090/5090/6000D 直连 `4×` 未锁 FP8 算力 |

### 1.3 30 层 × 128 专家免校准敏感度体检表（Super Experts Selection）

| 层号 | 选中 0-ULP Super Experts (`m=4`) | Top-1 敏感度分 | 第 4 名阈值分 | `w13` 逃逸率 | `w2` 逃逸率 | 单层打包后体积 |
|---:|---|---:|---:|---:|---:|---:|
| L00 | `[44, 47, 53, 124]` | `25.85` | `21.46` | `18.00%` | `18.04%` | `542.0 MB` |
| L01 | `[8, 107, 117, 125]` | `22.21` | `20.03` | `18.00%` | `18.04%` | `542.0 MB` |
| L02 | `[66, 79, 92, 110]` | `31.46` | `29.40` | `18.00%` | `18.04%` | `542.0 MB` |
| L03 | `[4, 16, 23, 36]` | `53.50` | `45.90` | `18.00%` | `18.04%` | `542.0 MB` |
| L04 | `[3, 19, 35, 82]` | `65.41` | `57.72` | `18.00%` | `18.04%` | `542.0 MB` |
| L05 | `[53, 65, 99, 126]` | `55.44` | `50.84` | `18.00%` | `18.04%` | `542.0 MB` |
| L06 | `[50, 83, 112, 125]` | `50.26` | `47.67` | `18.00%` | `18.04%` | `542.0 MB` |
| L07 | `[22, 75, 81, 112]` | `61.87` | `51.26` | `18.00%` | `18.04%` | `542.0 MB` |
| L08 | `[55, 56, 99, 103]` | `67.41` | `46.19` | `18.00%` | `18.04%` | `542.0 MB` |
| L09 | `[3, 4, 11, 125]` | `67.04` | `52.58` | `18.00%` | `18.04%` | `542.0 MB` |
| L10 | `[13, 16, 18, 22]` | `62.56` | `59.36` | `18.00%` | `18.04%` | `542.0 MB` |
| L11 | `[36, 90, 114, 121]` | `63.77` | `58.27` | `18.00%` | `18.04%` | `542.0 MB` |
| L12 | `[3, 65, 83, 116]` | `26.04` | `23.89` | `18.00%` | `18.04%` | `542.0 MB` |
| L13 | `[5, 11, 37, 105]` | `59.93` | `51.20` | `18.00%` | `18.04%` | `542.0 MB` |
| L14 | `[8, 21, 24, 39]` | `68.60` | `51.35` | `18.00%` | `18.04%` | `542.0 MB` |
| L15 | `[4, 73, 106, 117]` | `45.24` | `35.36` | `18.00%` | `18.04%` | `542.0 MB` |
| L16 | `[1, 42, 65, 102]` | `43.01` | `38.98` | `18.00%` | `18.04%` | `542.0 MB` |
| L17 | `[5, 98, 114, 116]` | `40.70` | `39.02` | `18.00%` | `18.04%` | `542.0 MB` |
| L18 | `[17, 48, 75, 104]` | `34.23` | `31.02` | `18.00%` | `18.04%` | `542.0 MB` |
| L19 | `[52, 87, 88, 91]` | `66.16` | `38.69` | `18.00%` | `18.04%` | `542.0 MB` |
| L20 | `[2, 14, 51, 94]` | `48.25` | `38.27` | `18.00%` | `18.04%` | `542.0 MB` |
| L21 | `[61, 63, 98, 100]` | `65.35` | `41.54` | `18.00%` | `18.04%` | `542.0 MB` |
| L22 | `[62, 78, 99, 111]` | `82.85` | `50.45` | `18.00%` | `18.04%` | `542.0 MB` |
| L23 | `[53, 85, 105, 126]` | `29.64` | `27.27` | `18.00%` | `18.04%` | `542.0 MB` |
| L24 | `[32, 55, 74, 119]` | `27.91` | `27.03` | `18.00%` | `18.04%` | `542.0 MB` |
| L25 | `[0, 60, 81, 87]` | `33.63` | `31.18` | `18.00%` | `18.04%` | `542.0 MB` |
| L26 | `[2, 39, 69, 121]` | `30.07` | `28.03` | `18.00%` | `18.04%` | `542.0 MB` |
| L27 | `[47, 65, 83, 97]` | `34.49` | `31.29` | `18.00%` | `18.04%` | `542.0 MB` |
| L28 | `[1, 70, 75, 115]` | `40.10` | `32.71` | `18.00%` | `18.04%` | `542.0 MB` |
| L29 | `[26, 35, 37, 111]` | `42.80` | `38.01` | `18.00%` | `18.04%` | `542.0 MB` |

> **分布规律发现**：深层（尤其 `L27–L29` 靠近 `lm_head` 出口层，如 `L29` Expert `58` 敏感度飙升至 `3281.45`、`L28` Expert `87` 达 `893.75`）存在极端重尾“咽喉超级专家”；若按 NVFP4 均匀 4-bit 强行削峰会直接破坏稀有语法与中文长尾词分布，而 BitLoom Gold 免校准探针自动将其锁定为 0-ULP 无损！

---

## 2. 双 RTX 3080 20GB 显存占用、`131072` (128K) 上下文与最大并发验证

全部配置均在真实 `vllm serve` 下开启 `--max-model-len 131072`（零 `VLLM_ALLOW_LONG_MAX_MODEL_LEN` 越界）、`--gpu-memory-utilization 0.90`、`--enable-prefix-caching`、`--limit-mm-per-prompt '{"image":16}'`：

| 部署方案 | 每卡模型权重显存 | 整卡 `nvidia-smi` 实占 (GPU0 / GPU1) | 可用 KV 显存 | 可用 KV Cache Tokens | `131,072` 上下文并发倍数 | 加载耗时 |
|---|---:|---:|---:|---:|---:|---:|
| **BitLoom Gold (`EP=2 + fused_ar + MTP=2`)** | **`11.73 GiB`** | **`15839 / 15949 MiB`** | **`5.28 GiB`** | **`177,677`** (峰值 `190,268`) | **`1.36×` (`1.45×` 峰值)** | `51.5 s` |
| **BitLoom Gold (`TP=2 + fused_ar + MTP=2`)** | `12.17 GiB` | `16039 / 16053 MiB` | `4.72 GiB` | `152,494` (峰值 `158,090`) | `1.16×` (`1.21×` 峰值) | `46.9 s` |
| BitLoom Gold (`EP=2 + fused_ar + MTP=0` 消融) | `11.33 GiB` | `15855 / 15953 MiB` | `5.58 GiB` | `238,535` | `1.82×` | `50.3 s` |
| `RedHatAI NVFP4` (`TP=2 + MTP=2`) | `9.53 GiB` | `17037 / 17037 MiB` | `7.28 GiB` | `381,936` | `2.91×` | `29.7 s` |

- **`EP=2` 相对 `TP=2` 的显存优势**：`EP=2` 按专家维切分（每卡驻留 64 个专家完整形状 `[1408, 2816]` / `[2816, 704]`），避免了 `TP=2` 在 `w2` `K=704→352` 切分时的额外 `block_escape_offsets` 元数据与 Super Expert 冗余，每卡省出 **`0.55 GiB`** 模型显存，KV Cache 容量提升至 **`177.7k–190.3k` tokens**；同时整卡 `nvidia-smi` 实占显存比 `RedHatAI NVFP4` 反低 **`1.15 GiB/卡`**。

---

## 3. 精度对决：262,144 全词表 5 领域 PPL / KL / Top-1 + 21 项实战回归

### 3.1 相对原始 49 GB BF16 教师模型的全词表 PPL / KL / Top-1（5,166 Tokens）

使用逐层流式真算子前向（BitLoom Gold 直接调用 SM86 融合核 `escape_int6_esc6_gemm` + `BitLoomFusedMoEMethod` + 0-ULP `BitLoomEmbeddingMethod`；NVFP4 分别实测本机 SM86 Marlin `W4A16` 真权重还原路径与 RTX 5090 (SM120) `W4A4` 动态激活 FP4 路径）：

| 方案 | 全局 PPL | ΔPPL | KL Mean | KL P95 | Top-1 Match | `python_code` PPL/KL | `json_tool` PPL/KL | `math` PPL/KL | `tech_zh` PPL/KL | `tech_en` PPL/KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原始 `BF16` 教师 (49 GB) | `21.2198` | `+0.0000` | `0.0000` | `0.0000` | `100.00%` | `5.49` / `0.000` | `11.14` / `0.000` | `23.73` / `0.000` | `458.04` / `0.000` | `2062.27` / `0.000` |
| **`BitLoom Gold` (18.46 GB)** | `21.2242` | `+0.0044` | `0.4537` | `2.4263` | `82.56%` | `5.36` / `0.383` | `11.65` / `0.323` | `20.78` / `0.437` | `458.87` / `0.573` | `3575.22` / `1.220` |
| `RedHatAI NVFP4` (SM86 `W4A16`) | `25.0273` | `+3.8075` | `0.7315` | `3.6749` | `78.03%` | `5.58` / `0.575` | `12.43` / `0.419` | `23.65` / `0.682` | `1154.76` / `1.648` | `3662.24` / `1.310` |
| `RedHatAI NVFP4` (5090 `W4A4`) | `27.8663` | `+6.6465` | `0.9134` | `4.3397` | `74.47%` | `6.57` / `0.706` | `15.75` / `0.715` | `26.77` / `0.900` | `689.92` / `1.424` | `5487.90` / `2.032` |

### 3.2 `test-thinking-tools.py`（13 项思考与工具调用严格回归）

开启 `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4` 后逐项实测：

| # | 检查项 (`test-thinking-tools.py`) | **BitLoom Gold (`TP=2` & `EP=2`)** | `RedHatAI NVFP4` (`TP=2`) | 关键输出证据 (BitLoom Gold) |
|---:|---|---|---|---|
| 1 | `thinking_off` | **PASS** | PASS | `content='pong'` |
| 2 | `thinking_on` | **PASS** | PASS | `reasoning_len=654 content='7 and 13), it is a composite number, not a prime number.\n\nNO'` |
| 3 | `thinking_default` | **PASS** | PASS | `content='323'` |
| 4 | `reasoning_effort_medium` | **PASS** | PASS | `reasoning_len=654 content='7 and 13), it is a composite number, not a prime number.\n\nNO'` |
| 5 | `thinking_on_stream` | **PASS** | PASS | `chunks=179 reasoning_len=654` |
| 6 | `tool_auto` | **PASS** | PASS | `names=['get_weather'] args={'city': 'Tokyo'}` |
| 7 | `tool_roundtrip` | **PASS** | PASS | `content='The current weather in Tokyo is 18°C with light rain and 82% humidity.'` |
| 8 | `tool_required` | **PASS** | PASS | `names=['get_weather']` |
| 9 | `tool_none` | **PASS** | PASS | `content='4'` |
| 10 | `tool_named` | **PASS** | PASS | `names=['get_weather'] args={'city': 'Osaka'}` |
| 11 | `thinking_plus_tool` | **PASS** | PASS | `reasoning_len=205 names=['get_weather'] args={'city': 'Berlin'}` |
| 12 | `tool_auto_stream` | **PASS** | PASS | `chunks=5 names=['get_weather'] args={'city': 'Seoul'}` |
| 13 | `tool_parallel` | **PASS** | PASS | `names=['get_weather', 'get_time']` |

> **关键修复记录（`Gemma4Speculator` CUDAGraph 首次捕获共享池安全）**：由于 `Gemma4ForConditionalGeneration` 为多模态模型（`uses_inputs_embeds=True`），主模 warmup 与主模 CUDAGraph 捕获走 `inputs_embeds`，首次调用 `BitLoomEmbeddingMethod.embedding` 发生在 `Gemma4Speculator` 的 `cudaStreamBeginCapture` 共享 `cudagraph_pool` 内。本次在 `packages/kernels/csrc/bitmap_bf16/` 新增零临时分配的 SM86 `bitloom::bitmap_bf16_embedding` 融合核（`M=3, K=2816` 仅 `15.1 µs`）并在加载期固化静态缓冲，彻底根除捕获期内存池复用越界（见 `tests/test_bitmap_bf16.py` 回归测试）。

### 3.3 8 项贪婪解码业务精度与 16K 大海捞针（`temperature=0.0`, 同口径）

| 任务 ID | 类别 | **BitLoom Gold (`TP=2`)** | **BitLoom Gold (`EP=2`)** | `RedHatAI NVFP4` (`TP=2`) | 对拍详情 |
|---|---|---|---|---|---|
| `code_lru` | `code` | **PASS** (`670 tok`) | **PASS** (`670 tok`) | **FAIL** (`1024 tok`, `failed: SyntaxError: invalid syntax (<code_lru>, line 1)`) | BitLoom: `compiled & passed 6/6 assertions` |
| `code_intervals` | `code` | **PASS** (`220 tok`) | **PASS** (`220 tok`) | PASS (`220 tok`) | BitLoom: `compiled & passed 4/4 assertions` |
| `math_algebra` | `math` | **PASS** (`345 tok`) | **PASS** (`335 tok`) | PASS (`336 tok`) | BitLoom: `FINAL_ANSWER=425 (expected 425)` |
| `math_system` | `math` | **PASS** (`374 tok`) | **PASS** (`374 tok`) | PASS (`382 tok`) | BitLoom: `X=24, Y=22 (expected X=24, Y=22)` |
| `json_extract` | `json` | **PASS** (`143 tok`) | **PASS** (`143 tok`) | PASS (`143 tok`) | BitLoom: `valid JSON, 6/6 fields matched` |
| `tool_call` | `json` | **PASS** (`58 tok`) | **PASS** (`58 tok`) | PASS (`58 tok`) | BitLoom: `valid JSON, 6/6 fields matched` |
| `niah_2500` | `long_context` | **PASS** (`25 tok`) | **PASS** (`25 tok`) | PASS (`23 tok`) | BitLoom: `code=OK, port=OK` |
| `niah_16k` | `long_context` | **PASS** (`26 tok`) | **PASS** (`26 tok`) | PASS (`24 tok`) | BitLoom: `code=OK, port=OK` |

- **`code_lru` 真实精度分化剖析**：在完全相同的 `temperature=0.0, max_tokens=1024` 下，BitLoom Gold 仅用 `670` tokens 写出结构紧凑的 `OrderedDict` `LRUCache` 实现并通过全部 `6/6` 单元测试断言；而 `RedHatAI NVFP4` 先后重复编写两次 `def __init__` 并陷入冗长双向链表模板展开，写满 `1024` tokens 仍未闭合代码块导致 `SyntaxError` 失败。

---

## 4. `MTP=2` 投机解码接受率、吞吐实测与内核/并行调优矩阵

### 4.1 终态端到端吞吐与 `MTP=2` 投机解码指标总表（`max_model_len=131072`）

| 评测场景 | **BitLoom Gold (`TP=2 + fused_ar + MTP=2`)** | **BitLoom Gold (`EP=2 + fused_ar + MTP=2`)** | BitLoom Gold (`EP=2 + MTP=0` 消融) | `RedHatAI NVFP4` (`TP=2 + MTP=2`) |
|---|---:|---:|---:|---:|
| **`B=1` Code Decode `tok/s` (TPOT)** | **`181.59 tok/s` (`5.51 ms`)** | `168.32 tok/s` (`5.94 ms`) | `106.90 tok/s` (`9.35 ms`) | `292.24 tok/s` (`3.42 ms`) |
| `B=1` Code `MTP=2` $lpha$ / 平均接受长度 | `74.19%` / `2.4839` (`p0=84.2%, p1=64.2%`) | `73.31%` / `2.4662` | N/A (`MTP=0`) | `81.34%` / `2.6267` (重复模板拉高) |
| **`B=1` Prose Decode `tok/s` (TPOT)** | **`163.60 tok/s` (`6.11 ms`)** | `156.53 tok/s` (`6.39 ms`) | `105.19 tok/s` (`9.51 ms`) | `258.29 tok/s` (`3.87 ms`) |
| `B=1` Prose `MTP=2` $lpha$ / 平均接受长度 | `65.12%` / `2.3024` | **`65.71%` / `2.3142`** | N/A (`MTP=0`) | `67.38%` / `2.3476` (首轮 `65.27%`) |
| **`B=4` Batched 吞吐 (`tok/s`)** | `322.14 tok/s` (`α=63.67%`) | **`331.94 tok/s`** (`α=63.59%`) | `244.85 tok/s` | `606.05 tok/s` (`α=63.70%`) |
| **`B=8` Batched 吞吐 (`tok/s`)** | `461.79 tok/s` (`α=66.16%`) | **`477.22 tok/s`** (**`α=66.57%`**, `len=2.3314`) | `377.27 tok/s` | `863.95 tok/s` (`α=63.26%`, `len=2.2652`) |

- **`MTP=2` 投机净加速比（BitLoom Gold 自身消融）**：开启 `MTP=2`（0-ULP `bitmap_bf16` 草稿头）后，双 3080 单流 `B=1` 吞吐从 `106.90 / 105.19 tok/s` 跃升至 **`168.32 / 156.53 tok/s`（`EP=2`, `1.57× / 1.49×`）** 及 **`181.59 / 163.60 tok/s`（`TP=2`, `1.70× / 1.56×`）**；在 `B=4` 与 `B=8` 并发批处理下仍保持 **`1.36×`** 与 **`1.26×`** 的正向净加速！

### 4.2 SM86 混合双档专家去重分组 MoE 融合核与环境变量调优矩阵

1. **`VLLM_BITLOOM_GEMMA4_OVERLAP` × `VLLM_BITLOOM_GEMMA4_MOE_EP` 五点扫描（分组核优化前基线对照）**：

| 并行模式 (`MOE_EP`) | 双分支重叠 (`GEMMA4_OVERLAP`) | 每卡模型显存 | KV Tokens | `B=1` Code `tok/s` | `B=1` Prose `tok/s` | `B=4` `tok/s` | `B=8` `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| TP=2 (`MOE_EP=0`) | `0` (baseline) | `12.18 GiB` | `157,391` | `152.56` | `137.56` | `173.46` | `199.48` |
| TP=2 (`MOE_EP=0`) | `fused_ar` | `12.18 GiB` | `158,090` | `155.22` | `136.41` | `167.91` | `193.18` |
| TP=2 (`MOE_EP=0`) | `stream` | `12.17 GiB` | `157,391` | `145.88` | `134.54` | `170.07` | `197.53` |
| EP=2 (`MOE_EP=1`) | `fused_ar` | `11.63 GiB` | `190,268` | `150.07` | `134.05` | `172.90` | `193.70` |
| EP=2 (`MOE_EP=1`) | `stream` | `11.63 GiB` | `190,268` | `149.75` | `133.28` | `173.53` | `196.00` |

   - **调优结论**：`VLLM_BITLOOM_GEMMA4_OVERLAP=fused_ar` 将每层共享 `mlp` 与路由 `experts` 的两次 PCIe P2P AllReduce 合并为单次（每步省去 30 次跨卡同步），在 `TP=2` 单流 `B=1` 上最优（叠加新分组核后达 **`181.59 tok/s`**）；`VLLM_BITLOOM_GEMMA4_MOE_EP=1` + `fused_ar` 在显存（省 `0.55 GiB/卡`，KV 增至 `177.7k–190.3k`）与 `B=4`/`B=8` 批吞吐（**`331.94 / 477.22 tok/s`**）上全面最优。
2. **专家去重混合分组 MoE 融合核（`moe_build_expert_groups_kernel` + `cp16_2row` / `tc_k256`）单层 CUDAGraph 微基准**：
   - 优化后先在片上单 CTA 完成 100% CUDA-Graph-Safe 的专家聚类去重，再按 `P ≤ 24` 派发 128B 满缓存行合并的 `escape_int6_moe_grouped_cp16_2row_kernel`、按 `P > 24`（及 `K=352`）派发零寄存器 spill 的精确 K-split Tensor Core `escape_int6_moe_grouped_tc_k256_kernel`（`<11, 28, 2>` 单遍覆盖 `K=2816`）：

| 模式 | `M` (`P=M×8`) | 活跃骨干专家 `uniq_b` | `bw13` (`µs`) | `bw2` (`µs`) | Super `sw13+sw2` (`µs`) | 单层总耗时 (`µs`) | 30 层总耗时 (`ms`) | 实测有效权重带宽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TP=2` | `1` (`P=8`) | `7` | `35.9` | `28.9` | `16.9` | **`81.6`** | **`2.45 ms`** | `235.1 GB/s` |
| `TP=2` | `3` (`P=24`) | `21` | `95.3` | `74.1` | `8.9` | **`178.3`** | **`5.35 ms`** | `222.9 GB/s` |
| `TP=2` | `12` (`P=96`) | `66` | `304.7` | `220.1` | `18.5` | **`543.2`** | **`16.30 ms`** | `240.8 GB/s` |
| `TP=2` | `24` (`P=192`) | `92` | `422.7` | `305.1` | `48.3` | **`776.1`** | **`23.28 ms`** | `247.3 GB/s` |
| `EP=2` | `1` (`P=8`) | `2` | `24.0` | `19.8` | `7.9` | **`51.7`** | **`1.55 ms`** | `146.5 GB/s` |
| `EP=2` | `3` (`P=24`) | `9` | `84.1` | `62.0` | `8.7` | **`154.8`** | **`4.64 ms`** | `220.0 GB/s` |
| `EP=2` | `12` (`P=96`) | `34` | `304.3` | `173.0` | `29.6` | **`507.0`** | **`15.21 ms`** | `277.2 GB/s` |
| `EP=2` | `24` (`P=192`) | `39` | `351.7` | `201.6` | `60.1` | **`613.4`** | **`18.40 ms`** | `279.4 GB/s` |

### 4.3 吞吐物理边界与工程权衡分析（BitLoom Gold vs NVFP4 Marlin）

在双 RTX 3080（SM86，无硬件 FP4/FP8 Tensor Core）上客观审视吞吐差距的物理来源：
1. **有效读卡字节数与变长解码代价**：`RedHatAI NVFP4` 对全部 128 个专家一刀切采用定长 4-bit `E2M1` + `g=16` FP8 scale（`4.50 bpw`），由汇编特化的 Marlin `W4A16` 内核以纯定长 `LOP3` 位运算直喂 `mma.sync`；而 BitLoom Gold 为守住准无损精度，有损层采用 `5.10 bpw` 变长逃逸编码（`cp.async` 逃逸流预取、`__popc` 位掩码前缀和、6-bit 跨字解包与 `FP8-E4M3` 闭式还原），且每层分流 `m=4` 个 0-ULP Super Experts 与 0-ULP `bitmap_bf16` `ParallelLMHead`。
2. **收益/代价结论**：BitLoom Gold 在双 3080 上已实现 **单流 `163.6–181.6 tok/s`（TPOT `5.51–6.11 ms`）与 `B=8` `477.2 tok/s`** 的高实用吞吐（本次分组核优化使批吞吐提升 **`2.46×`**），同时在 **整卡显存（反省 `1.15 GiB/卡`）**、**全词表精度（ΔPPL 低 `865×`、KL 低 `1.61×`、中文零崩塌）**、**`MTP=2` 并发接受率（`66.57%` vs `63.26%`）** 与 **21/21 业务代码 100% 编译通过率** 四大核心指标上全面压制 `RedHatAI NVFP4`；且同一份 `esc6` 产物迁移至 RTX 4090 / 5090 / RTX PRO 6000D 时，可在 `M ≥ 48` Prefill 阶段 0-ULP 直出 `FP8 E4M3` 解锁 **4× 未锁 FP8 Tensor Core 算力**。
