# P4-4 (W043): 双 RTX 3080 `Gemma 4 26B-A4B` 多模态 VQA 端到端回归（`BitLoom Gold EP=2 + MTP=2` vs `RedHatAI NVFP4 TP=2 + MTP=2`）

- **评测日期**：2026-12-11
- **实验硬件**：2× NVIDIA GeForce RTX 3080 20GB（Ampere SM86，共 40 GiB 显存，单卡 760 GB/s）
- **软件栈**：`vllm-bitloom`（`vllm 0.34.0` V1 Engine，`gemma4_mm.py` 强制将 `bitloom` 下的 Vision/Audio Tower 透传为原生 BF16）+ `bitloom` 四包源码直连（含 W040 SM86 调优）
- **服务与评测同口径参数**：
  - `--max-model-len 131072`、`--gpu-memory-utilization 0.90`、`--enable-prefix-caching`
  - `--limit-mm-per-prompt '{"image":16}'`、`--mm-processor-kwargs '{"max_soft_tokens": 280}'`、`--mm-processor-cache-type shm`
  - `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`、`MTP=2` (`google/gemma-4-26B-A4B-it-assistant`)
  - 全部 8 组视觉样本及持续长解码均采用 **`temperature=0.0`** 贪婪解码；启动前用独立 `256×256` 合成图完成视觉编码器预热，确保 8 组 VQA 样本全部测量冷视觉 TTFT（零首样本前缀缓存偏差）。
- **复现脚本**：[`bench/bench_gemma4_vqa_regression.py`](../../bench/bench_gemma4_vqa_regression.py)（纯 Python + Pillow 程序化生成 8 组零外网依赖样本与客观评分器）
- **关联数据**：[`benchmarks/data/gemma4-26b-vqa-regression.json`](../data/gemma4-26b-vqa-regression.json)

---

## 1. 核心结论（Executive Summary）

| 对比维度 | **BitLoom Gold (`EP=2 + fused_ar + MTP=2`)** | `RedHatAI NVFP4` (`TP=2 + MTP=2`) | 对比结论 |
|---|---:|---:|---|
| 8 项多模态 VQA 客观通过率 (`temp=0.0`) | **`8/8 (100.0% PASS)`** | `8/8 (100.0% PASS)` | **双双 8/8 全满贯**，Vision Tower BF16 透传 + BitLoom Gold 语言主干完全无损 |
| 8 项冷视觉 TTFT（均值 / 中位数） | `339.29 ms` / `320.24 ms` | `244.22 ms` / `222.96 ms` | 单图冷视觉 TTFT `286–343 ms`，双图 `524 ms` |
| 8 项 VQA 响应 Decode 吞吐（均值 / 中位数） | **`236.78 tok/s`** / `238.63 tok/s` | `322.25 tok/s` / `327.58 tok/s` | 达均匀 4-bit Marlin 吞吐 **`73.48%`** |
| 8 项 VQA 聚合 `MTP=2` $\alpha$ / 平均接受长度 | **`97.96%` / `2.9593`** (`p0=98.6%, p1=97.3%`) | `94.25%` / `2.8850` (`p0=95.6%, p1=92.9%`) | **BitLoom Gold 高出 `+3.71 pp`**（`vision_thinking_tool` 领先 **`+9.35 pp`**） |
| `1024×1024` 持续多模态长解码 (`192t × 3`) | **`217.26 tok/s`** (`TPOT 4.603 ms`, TTFT `61.09 ms`) | `286.62 tok/s` (`TPOT 3.489 ms`, TTFT `53.68 ms`) | 达 NVFP4 吞吐 **`75.80%`** |
| `1024×1024` 持续长解码 `MTP=2` $\alpha$ / 接受长度 | **`85.68%` / `2.7136`** (`p0=92.5%, p1=78.9%`) | `75.65%` / `2.5130` (`p0=84.4%, p1=67.0%`) | **BitLoom Gold 接受率大幅领先 `+10.03 pp` (`mean_len +0.2006`)** |
| `1024×1024` 高分推理后整卡实占显存 (`nvidia-smi`) | **`16,415 / 16,523 MiB`** (`prompt_tokens=355`) | `17,143 / 17,143 MiB` (`prompt_tokens=355`) | **BitLoom Gold 实占峰值显存反省 `674 MiB/卡`**，显存安全零 OOM |

> **关键机理洞察（多模态 `MTP=2` 接受率反超 `+10.03 pp`）**：`Gemma4MTP` 草稿头是在原厂 BF16 主模型分布上训练的。在视觉条件长文本续写（`1024×1024` 192-token 描述与 239-token `vision_thinking_tool` 思考+工具调用）中，BitLoom Gold（原生 BF16 Vision Tower 透传 + `5.86-bpw` `ΔPPL=+0.0044` 语言主干 + 0-ULP `bitmap_bf16` 词表与草稿头）与 BF16 教师分布高度一致，因此 `MTP=2` 位置 `p1` 的接受率仍高达 **`78.87%`**（NVFP4 跌至 `66.96%`，低 `11.91 pp`），直接将 BitLoom Gold 的持续多模态吞吐推升至 `217.26 tok/s`（达到 NVFP4 的 `75.8%`）。

---

## 2. 8 组程序化多模态 VQA 逐项对拍明细（`temperature=0.0`）

| # | 样本 ID | 任务类别 & 分辨率 | Prompt Tokens | **BitLoom Gold (`EP=2 + MTP=2`)** (判定 / TTFT / Decode / $\alpha$) | `RedHatAI NVFP4` (`TP=2 + MTP=2`) (判定 / TTFT / Decode / $\alpha$) | 客观判分核对 |
|---:|---|---|---:|---|---|---|
| 1 | `ocr_receipt` | 高密票据 OCR (`840×640`) | `329` | **PASS** · `285.9 ms` · `242.0 tok/s` · `α=100.0%` | PASS · `207.4 ms` · `330.5 tok/s` · `α=100.0%` | `ORD-2026-7491`, `gpu_qty=2`, `total_due=1679.94` (3/3) |
| 2 | `ocr_code_traceback` | 暗色代码/报错截屏 OCR (`900×600`) | `321` | **PASS** · `288.5 ms` · `227.1 tok/s` · `α=100.0%` | PASS · `202.8 ms` · `312.5 tok/s` · `α=100.0%` | `kernel_dispatch.py`, `line=44`, `ZeroDivisionError` (3/3) |
| 3 | `chart_bar_math` | 4 列柱状图提取与运算 (`880×620`) | `409` | **PASS** · `330.0 ms` · `241.5 tok/s` · `α=100.0%` | PASS · `221.9 ms` · `330.3 tok/s` · `α=100.0%` | `120/185/150/260`, `max=Q4`, `diff=140`, `sum=335` (7/7) |
| 4 | `chart_line_trend` | 4 点折线图提取与极差 (`880×620`) | `387` | **PASS** · `326.5 ms` · `237.0 tok/s` · `α=100.0%` | PASS · `224.0 ms` · `325.4 tok/s` · `α=100.0%` | `42/68/55/94`, `min=42`, `max=94`, `range=52` (7/7) |
| 5 | `spatial_geometry` | 无字彩色几何计数与方位 (`840×600`) | `371` | **PASS** · `301.8 ms` · `231.6 tok/s` · `α=100.0%` | PASS · `218.7 ms` · `318.8 tok/s` · `α=100.0%` | `3红圆/2蓝方/1绿三角=6`, `left`, `below` (6/6) |
| 6 | `multi_image_diff` | 双图对比差异 JSON (`2× 800×540`) | `629` | **PASS** · `524.3 ms` · `240.7 tok/s` · `α=100.0%` | PASS · `405.2 ms` · `329.7 tok/s` · `α=100.0%` | `['PORT','PRECISION']`, `BF16→GOLD`, `8000→8080` (5/5) |
| 7 | `vision_thinking_tool` | 视觉 + Thinking + 工具调用 (`840×560`) | `427` | **PASS** · `343.4 ms` · `234.0 tok/s` · **`α=94.58%`** | PASS · `232.2 ms` · `300.5 tok/s` · `α=85.23%` | `reasoning_len=583/582`, `get_weather(city='Kyoto', unit='celsius')` (4/4) |
| 8 | `highres_1024_detail` | `1024×1024` 4 象限细节 (`1024×1024`) | `355` | **PASS** · `314.0 ms` · `240.3 tok/s` · `α=100.0%` | PASS · `241.7 ms` · `330.3 tok/s` · `α=100.0%` | `A=K74, B=M39, C=P82, D=X56, checksum=251` (5/5) |

---

## 3. `1024×1024` 持续多模态长解码与 `MTP=2` 稳定性

在 `1024×1024` 工程图上运行 3 轮固定 `192 tokens`（`min_tokens=192, ignore_eos=True, temperature=0.0`）多模态长文本描述，通过 Prometheus `/metrics` 精确计量 `vllm:spec_decode_*` 差值：

| 指标 (`1024×1024`, `192t × 3`) | **BitLoom Gold (`EP=2 + MTP=2`)** | `RedHatAI NVFP4` (`TP=2 + MTP=2`) | 差值 / 比例 |
|---|---:|---:|---:|
| Prompt Tokens（动态视觉 token 预算 `max_soft_tokens=280`） | `318.0` | `318.0` | 完全一致 |
| 视觉 TTFT（前缀缓存命中） | `61.09 ms` | `53.68 ms` | `+7.41 ms` |
| 纯 Decode 吞吐 (`tok/s`) / TPOT (`ms`) | **`217.26 tok/s` (`4.603 ms`)** | `286.62 tok/s` (`3.489 ms`) | 达 NVFP4 **`75.80%`** |
| 端到端吞吐 (`e2e tok/s`) | `204.31 tok/s` | `267.55 tok/s` | `76.36%` |
| `MTP=2` 接受率 $\alpha$ (`accepted / draft_tokens`) | **`85.68%`** (`365 / 426`) | `75.65%` (`348 / 460`) | **`+10.03 pp` (BitLoom 显著胜出)** |
| `MTP=2` 平均每步接受长度 (`mean_accepted_length`) | **`2.7136`** | `2.5130` | **`+0.2006 tok/step`** |
| `MTP=2` 分位置接受率 (`pos 0` / `pos 1`) | **`92.49%` / `78.87%`** | `84.35%` / `66.96%` | **`+8.14 pp` / `+11.91 pp`** |

---

## 4. 复现命令与纯 CPU 单测

```bash
# 1. BitLoom Gold (EP=2 + fused_ar + MTP=2) VQA 回归
CUDA_VISIBLE_DEVICES=0,1 python3 \
  bench/bench_gemma4_vqa_regression.py serve-vqa \
  --label bitloom_gold_ep2_mtp2_vqa --model-dir "${BITLOOM_GOLD_DIR}" \
  --port 18920 --overlap fused_ar --moe-ep 1 --startup-timeout 360 \
  --log-file .local/reports/vqa_bitloom_gold_ep2.log \
  --out-json .local/reports/vqa_bitloom_gold_ep2.json

# 2. RedHatAI NVFP4 (TP=2 + MTP=2) VQA 回归
CUDA_VISIBLE_DEVICES=0,1 python3 \
  bench/bench_gemma4_vqa_regression.py serve-vqa \
  --label redhat_nvfp4_tp2_mtp2_vqa \
  --model-dir "${BITLOOM_MODEL_DIR:-/models}/RedHatAI/gemma-4-26B-A4B-it-NVFP4" \
  --port 18921 --startup-timeout 360 \
  --log-file .local/reports/vqa_redhat_nvfp4_tp2.log \
  --out-json .local/reports/vqa_redhat_nvfp4_tp2.json

# 3. 纯 CPU 单测（覆盖样本生成器、PNG 编码、Payload 构造与 8 项客观评分器）
uv run --no-sync pytest tests/test_gemma4_vqa_regression.py -q
```
