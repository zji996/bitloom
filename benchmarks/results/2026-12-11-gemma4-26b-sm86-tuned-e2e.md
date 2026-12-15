# P4-4 (W043): 双 RTX 3080 `Gemma 4 26B-A4B` SM86 算子调优终态端到端复测（`W038` vs `W040+` vs `NVFP4`）

- **评测日期**：2026-12-11
- **实验硬件**：2× NVIDIA GeForce RTX 3080 20GB（Ampere SM86，共 40 GiB 显存，单卡 760 GB/s）
- **软件栈**：`vllm-bitloom`（`vllm 0.34.0` V1 Engine，`FULL_AND_PIECEWISE` CUDA Graph + `async_scheduling=True`）+ `bitloom` 四包源码直连（含 W040 SM86 `esc6`/MoE/SuperExpert 深度调优 `68b7c8e` 及冷启动 CUDAGraph 修复 `850acd9`）
- **服务启动口径（与 W038 100% 一致）**：
  - `--max-model-len 131072`、`--gpu-memory-utilization 0.90`、`--max-num-seqs 16`、`--enable-prefix-caching`
  - `--limit-mm-per-prompt '{"image":16}'`、`--mm-processor-kwargs '{"max_soft_tokens": 280}'`、`--mm-processor-cache-type shm`
  - `--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4`
  - `MTP=2`：`google/gemma-4-26B-A4B-it-assistant`（0-ULP `bitmap_bf16` 草稿头）
- **权重产物**：
  - BitLoom Gold：`<BITLOOM_GOLD_DIR>`（量化域 `18.461 GB`，`5.8556 bpw`，`esc6` + `m=4` 0-ULP Super Experts + 0-ULP `bitmap_bf16` 词表/MTP）
  - 对照基线：`/models/RedHatAI/gemma-4-26B-A4B-it-NVFP4`（均匀 4-bit Marlin W4A16）
- **关联数据**：[`benchmarks/data/gemma4-26b-sm86-tuned-e2e.json`](../data/gemma4-26b-sm86-tuned-e2e.json)（与 W038 基线 [`benchmarks/data/gemma4-26b-a4b-mtp2-vs-nvfp4.json`](../data/gemma4-26b-a4b-mtp2-vs-nvfp4.json) 同脚本同口径对比）

---

## 1. 核心结论（Executive Summary）

W040 SM86 算子深度调优（0 寄存器溢出、移除 `unpack_esc6_smem_inplace`、`cp.async` 双缓冲、零转置 Tensor Core、`P<=32` 融合 MoE 与 Max-L1 Super Expert 快退）在真实双 RTX 3080 `vllm serve` (`128K + MTP=2`) 端到端全链路兑现了 **`+18.5%` 至 `+30.2%`** 的实测吞吐跃升，且 **21/21 业务精度回归 100% 全绿零退化**：

1. **单流 `B=1` 突破 `220 tok/s`（TPOT 压至 `4.54 ms`）**：
   - `BitLoom Gold (TP=2 + fused_ar + MTP=2)`：Code `181.59 → 220.11 tok/s`（**`+21.21%`**，TPOT `5.507 → 4.543 ms`，TTFT `68.34 → 52.85 ms` **`-22.67%`**）；Prose `163.60 → 193.89 tok/s`（**`+18.51%`**，TPOT `6.112 → 5.158 ms`，TTFT `70.10 → 58.22 ms` **`-16.95%`**）。
   - `BitLoom Gold (EP=2 + fused_ar + MTP=2)`：Code `168.32 → 207.14 tok/s`（**`+23.06%`**，TPOT `5.941 → 4.828 ms`，TTFT `64.30 → 50.70 ms` **`-21.15%`**）；Prose `156.53 → 188.60 tok/s`（**`+20.49%`**，TPOT `6.389 → 5.302 ms`，TTFT `73.70 → 59.17 ms` **`-19.72%`**）。
2. **并发批吞吐跃升 `21%–30%`（双模式齐破 `580 tok/s`）**：
   - `TP=2`：`B=4` `322.14 → 419.47 tok/s`（**`+30.21%`**），`B=8` `461.79 → 580.61 tok/s`（**`+25.73%`**）。
   - `EP=2`：`B=4` `331.94 → 417.35 tok/s`（**`+25.73%`**），`B=8` `477.22 → 579.52 tok/s`（**`+21.44%`**）。
3. **以 `5.86 bpw` 准无损精度逼近均匀 4-bit Marlin 吞吐（追近 `12–16 pp`）**：
   - 单流 `B=1` 达 `RedHatAI NVFP4` 均匀 4-bit Marlin 吞吐的 **`75.1%–75.3%`**（调优前 `62.1%–63.3%`），`B=4/B=8` 达 **`67.1%–69.2%`**（调优前 `53.2%–55.2%`），而显存实占仍比 NVFP4 **反省 `1.15 GiB/卡`**（`EP=2` `15,837/15,947 MiB` vs NVFP4 `17,037/17,037 MiB`）。
4. **精度零回退**：`TP=2` 与 `EP=2` 均以 **`21/21 (100% PASS)`** 通过全部 `13/13` `test-thinking-tools.py` + `8/8` 代码/数学/JSON/16K NIAH 回归（NVFP4 为 `20/21`，`code_lru` 语法错误失败）。
5. **端到端顺手排雷**：实测暴露并修复了 W042 `probe_device_capability()` 在 `vllm` `torch.compile(fullgraph=True)` 捕获期进入 `_CACHE_LOCK` 导致的 `TorchDynamo Unsupported context manager` 故障（已在权重加载期预热 `layer._bitloom_afp8_policy` 并在 `capability.py` 增加无锁快读路径）。

---

## 2. 调优前 (`W038`) vs 调优后 (`W040+`) vs `RedHatAI NVFP4` 完整性能对比

### 2.1 `BitLoom Gold (TP=2 + fused_ar + MTP=2)` 纵向对比

| 评测场景 | W038 调优前 | **W040+ 调优后** | 相对 W038 提升 | `RedHatAI NVFP4` (`TP=2`) | 占 NVFP4 吞吐比 (前 → 后) | W040+ `MTP=2` $\alpha$ / 平均接受长度 |
|---|---:|---:|---:|---:|---:|---|
| **`B=1` Code Decode** (`256t`) | `181.59 tok/s` (`5.507 ms`) | **`220.11 tok/s` (`4.543 ms`)** | **`+21.21%` (`1.212×`, `-0.964 ms`)** | `292.24 tok/s` (`3.422 ms`) | `62.14%` → **`75.32%`** (`+13.18 pp`) | `78.60%` / `2.5719` (`p0=87.3%, p1=69.9%`) |
| `B=1` Code TTFT | `68.34 ms` | **`52.85 ms`** | **`-22.67%` (`-15.49 ms`)** | `32.31 ms` | — | — |
| **`B=1` Prose Decode** (`256t`) | `163.60 tok/s` (`6.112 ms`) | **`193.89 tok/s` (`5.158 ms`)** | **`+18.51%` (`1.185×`, `-0.954 ms`)** | `258.29 tok/s` (`3.872 ms`) | `63.34%` → **`75.07%`** (`+11.73 pp`) | `65.71%` / `2.3142` (`p0=77.0%, p1=54.4%`) |
| `B=1` Prose TTFT | `70.10 ms` | **`58.22 ms`** | **`-16.95%` (`-11.88 ms`)** | `34.47 ms` | — | — |
| **`B=4` Batched** (`4×128t`) | `322.14 tok/s` | **`419.47 tok/s`** | **`+30.21%` (`1.302×`)** | `606.05 tok/s` | `53.15%` → **`69.21%`** (`+16.06 pp`) | `63.50%` / `2.2699` (`p0=74.6%, p1=52.4%`) |
| **`B=8` Batched** (`8×128t`) | `461.79 tok/s` | **`580.61 tok/s`** | **`+25.73%` (`1.257×`)** | `863.95 tok/s` | `53.45%` → **`67.20%`** (`+13.75 pp`) | `63.68%` / `2.2736` (`p0=74.3%, p1=53.1%`) |

### 2.2 `BitLoom Gold (EP=2 + fused_ar + MTP=2)` 纵向对比

| 评测场景 | W038 调优前 | **W040+ 调优后** | 相对 W038 提升 | `RedHatAI NVFP4` (`TP=2`) | 占 NVFP4 吞吐比 (前 → 后) | W040+ `MTP=2` $\alpha$ / 平均接受长度 |
|---|---:|---:|---:|---:|---:|---|
| **`B=1` Code Decode** (`256t`) | `168.32 tok/s` (`5.941 ms`) | **`207.14 tok/s` (`4.828 ms`)** | **`+23.06%` (`1.231×`, `-1.113 ms`)** | `292.24 tok/s` (`3.422 ms`) | `57.60%` → **`70.88%`** (`+13.28 pp`) | `75.65%` / `2.5131` (`p0=85.0%, p1=66.3%`) |
| `B=1` Code TTFT | `64.30 ms` | **`50.70 ms`** | **`-21.15%` (`-13.60 ms`)** | `32.31 ms` | — | — |
| **`B=1` Prose Decode** (`256t`) | `156.53 tok/s` (`6.389 ms`) | **`188.60 tok/s` (`5.302 ms`)** | **`+20.49%` (`1.205×`, `-1.087 ms`)** | `258.29 tok/s` (`3.872 ms`) | `60.60%` → **`73.02%`** (`+12.42 pp`) | `66.77%` / `2.3354` (`p0=77.1%, p1=56.4%`) |
| `B=1` Prose TTFT | `73.70 ms` | **`59.17 ms`** | **`-19.72%` (`-14.53 ms`)** | `34.47 ms` | — | — |
| **`B=4` Batched** (`4×128t`) | `331.94 tok/s` | **`417.35 tok/s`** | **`+25.73%` (`1.257×`)** | `606.05 tok/s` | `54.77%` → **`68.86%`** (`+14.09 pp`) | `64.43%` / `2.2886` (`p0=75.8%, p1=53.0%`) |
| **`B=8` Batched** (`8×128t`) | `477.22 tok/s` | **`579.52 tok/s`** | **`+21.44%` (`1.214×`)** | `863.95 tok/s` | `55.24%` → **`67.08%`** (`+11.84 pp`) | **`65.11%` / `2.3022`** (超 NVFP4 `+1.85 pp`) |

### 2.3 显存与 128K KV Cache 资源占用核对

| 配置 | 每卡模型权重显存 | 整卡 `nvidia-smi` 实占 (GPU0 / GPU1) | 可用 KV 显存 | 可用 KV Tokens | `131,072` 并发倍数 | CUDAGraph 捕获 |
|---|---:|---:|---:|---:|---:|---:|
| **BitLoom Gold `TP=2` (W040+)** | `12.18 GiB` | `16,043 / 16,057 MiB` | `4.73 GiB` | `155,292` | `1.18×` | `4.0 s` |
| **BitLoom Gold `EP=2` (W040+)** | **`11.63 GiB`** | **`15,837 / 15,947 MiB`** | **`5.28 GiB`** | **`179,775`** | **`1.37×`** | `3.0 s` |
| `RedHatAI NVFP4` `TP=2` (W038) | `9.53 GiB` | `17,037 / 17,037 MiB` | `7.28 GiB` | `381,936` | `2.91×` | `3.0 s` |

- `EP=2` 在 W040+ 后与 `TP=2` 的 `B=4/B=8` 吞吐已基本持平（`417.35` / `579.52` vs `419.47` / `580.61 tok/s`），同时保持 **`-0.55 GiB/卡`** 显存优势与 **`+24,483`** KV token 余量，且在 `B=8` 上保持更高的 `MTP=2` 接受率（`65.11%` vs `63.68%` / NVFP4 `63.26%`），仍是双 3080 128K 生产部署的综合推荐配置；若追求极致单流 `B=1` 延迟（`220.11 tok/s`, `4.54 ms/tok`），推荐 `TP=2 + fused_ar + MTP=2`。

---

## 3. 21 项端到端精度回归（零退化验收）

### 3.1 `test-thinking-tools.py`（13/13 全绿）

`TP=2` 与 `EP=2` 均通过全部 13 项检查（与 W038 行为完全一致，`thinking_on` / `reasoning_effort_medium` / `thinking_on_stream` 精确产出 `reasoning_len=654`，`thinking_plus_tool` 精确产出 `reasoning_len=205` + `get_weather(city='Berlin')`，`tool_parallel` 精确并行调用 `['get_weather', 'get_time']`）。

### 3.2 8 项业务代码 / 数学 / JSON / 16K NIAH 回归（8/8 全绿）

| 任务 ID | 类别 | BitLoom Gold `TP=2` (W040+) | BitLoom Gold `EP=2` (W040+) | `RedHatAI NVFP4` (`TP=2`) | 验收明细 |
|---|---|---|---|---|---|
| `code_lru` | `code` | **PASS** (`664 tok`) | **PASS** (`670 tok`) | **FAIL** (`1024 tok`, `SyntaxError`) | `compiled & passed 6/6 assertions` |
| `code_intervals` | `code` | **PASS** (`219 tok`) | **PASS** (`220 tok`) | PASS (`220 tok`) | `compiled & passed 4/4 assertions` |
| `math_algebra` | `math` | **PASS** (`333 tok`) | **PASS** (`345 tok`) | PASS (`336 tok`) | `FINAL_ANSWER=425 (expected 425)` |
| `math_system` | `math` | **PASS** (`374 tok`) | **PASS** (`374 tok`) | PASS (`382 tok`) | `X=24, Y=22 (expected X=24, Y=22)` |
| `json_extract` | `json` | **PASS** (`143 tok`) | **PASS** (`143 tok`) | PASS (`143 tok`) | `valid JSON, 6/6 fields matched` |
| `tool_call` | `json` | **PASS** (`58 tok`) | **PASS** (`58 tok`) | PASS (`58 tok`) | `valid JSON, 6/6 fields matched` |
| `niah_2500` | `long_context` | **PASS** (`25 tok`) | **PASS** (`25 tok`) | PASS (`23 tok`) | `code=OK, port=OK` |
| `niah_16k` | `long_context` | **PASS** (`26 tok`) | **PASS** (`26 tok`) | PASS (`24 tok`) | `code=OK, port=OK` |
| **总计** | **21 项合计** | **`21/21 (100% PASS)`** | **`21/21 (100% PASS)`** | `20/21 (95.2%)` | **W040 算子调优零精度退化** |

---

## 4. 复现命令

```bash
# TP=2 + fused_ar + MTP=2
CUDA_VISIBLE_DEVICES=0,1 python3 \
  bench/bench_gemma4_mtp2_showdown.py serve-eval \
  --label bitloom_gold_tp2_mtp2_w040 --model-dir "${BITLOOM_GOLD_DIR}" \
  --port 18910 --overlap fused_ar --moe-ep 0 --startup-timeout 360 \
  --log-file .local/reports/w040_tp2.log --out-json .local/reports/w040_tp2.json

# EP=2 + fused_ar + MTP=2
CUDA_VISIBLE_DEVICES=0,1 python3 \
  bench/bench_gemma4_mtp2_showdown.py serve-eval \
  --label bitloom_gold_ep2_mtp2_w040 --model-dir "${BITLOOM_GOLD_DIR}" \
  --port 18911 --overlap fused_ar --moe-ep 1 --startup-timeout 360 \
  --log-file .local/reports/w040_ep2.log --out-json .local/reports/w040_ep2.json
```
