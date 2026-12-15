# BitLoom 精确满占自动 KV Cache 模式（`VLLM_BITLOOM_AUTO_KV`）

本参考文档承接 [kvcache-memory-optimization.md](kvcache-memory-optimization.md)，记录 `bitloom`（[packages/vllm-plugin/src/bitloom_vllm/auto_kv.py](../../packages/vllm-plugin/src/bitloom_vllm/auto_kv.py)）与薄 Fork `vllm-bitloom`（`logits_processor.py`、`prompt_logprob.py`、`extensible_kv_cache.py`、`gpu_worker.py`）协同实现的**精确满占自动 KV 模式**。未设置 `VLLM_BITLOOM_AUTO_KV` 时 100% 保持原生 `vLLM 0.34.0` 行为不变。

---

## 1. 削平 vLLM 侧伪峰值

1. **推理态原地 `soft_cap`**（`vllm/model_executor/layers/logits_processor.py`）：在 `not torch.is_grad_enabled() and not self.logits_as_input` 路径下将 3 步非原地运算改为 `logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)`，输出 0-bit 位一致，直接消除双份 `[chunk, 262144]` BF16 logits 并发驻留。
2. **可配 `PromptLogprobsWorker` 分块**（`vllm/v1/worker/gpu/sample/prompt_logprob.py`）：新增 `VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE`（未显式设置时，在 `VLLM_BITLOOM_AUTO_KV` 启用下自动从 `1024` 降至 `512`，未启用仍为 `1024`），将超大词表 `prompt_logprobs` 峰值再砍半。

---

## 2. 三档直白模式与同卡启动文件锁

| 环境变量 / 模式 | 语义与适用场景 | 核心定容逻辑 |
|---|---|---|
| 未设置 / `0` / `off` | **默认关闭** | 100% 原生 `vLLM 0.34.0` 行为，不加载 `auto_kv`、不加锁、`CHUNK_SIZE=1024` |
| `VLLM_BITLOOM_AUTO_KV=fill`（等价 `1`） | **独占卡 / 同卡最后一个大户** | 忽略 `0.90` 人为折扣，以启动期真实空闲显存为虚拟上限；Warmup + CUDAGraph 后扣除 `max(peak, growth) + hard_margin + reserve`，把剩余物理显存 100% commit 给 KV Cache 并设置精确 `set_per_process_memory_fraction` 护栏 |
| `VLLM_BITLOOM_AUTO_KV=fit` | **定额并发小服务（如 `TTS`）** | 精确按自身 `max_num_seqs × max_model_len`（含混合注意力分组与 1 个 null block）所需最小物理 KV 块数分配（不多占 1 MiB），并把自身 PyTorch 分配器上限锁死在 `reserved + peak + torch_margin`，把剩余显存干净留给同卡兄弟服务 |
| `VLLM_BITLOOM_AUTO_KV=share:<p>/<q>` | **双大户按份瓜分（如 `share:1/2`）** | 协同 `GpuShareLedger`（跨进程每卡配额账本 + 死 PID 自动清理）按总可分配池的 `p / q` 精确切分，消除同卡并发启动顺序偏差（如双 `share:1/2` 在 8 GiB 池上严格平分 `4:4` 而非 `4:2`）；后拿锁的兄弟服务走 `fill` 吃满余量 |
| `VLLM_BITLOOM_AUTO_KV_MARGIN_MIB` | 硬安全垫（默认 `512`，下界校验 `>= 128`） | 配合 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 取消 `1 GiB floor + 0.75×peak` 双重扣血；其中 `min(512 MiB, margin/2)` 留给非 Torch CUDA/驱动开销，其余作 PyTorch 动态缓冲 |
| `VLLM_BITLOOM_AUTO_KV_RESERVE_MIB` | 显式预留给非 vLLM 同卡进程（默认 `0`） | 启动预算与 KV 分配前硬扣除，避免挤占同卡编码器/音频前处理等外部进程显存 |
| `VLLM_BITLOOM_GPU_LOCK_DIR` + `GpuStartupLock` / `GpuShareLedger` | 同卡多服务串行启动锁与配额账本目录 | 默认 `/tmp`（优先级：显式参数 → `VLLM_BITLOOM_GPU_LOCK_DIR` → 兼容旧名 `VLLM_BITLOOM_AUTO_KV_LOCK_DIR` → `/tmp`）；按物理 GPU UUID 字典序去重加 `fcntl.flock`（`bitloom-gpu-<uuid>.lock` + `.ledger.json`，兼容 `fs.protected_regular=2` 跨 UID 容器共享），提交物理 KV 后立即释放 |
| **主机内存 `full_residency_first` 预算器** | `64 GiB` 主机 PLE/Engram 与 KV L2 协同 | `compute_host_memory_budget(..., full_residency_first=True)`：只要整张 PLE/Engram 表（如 `38.2 GiB` PLE）常驻 `64 GiB` Host RAM 后仍能为 KV L2 保留 `>= min(kv_req, max(4 GiB, 25% × usable))`，则优先整表常驻 RAM 而非因静态 65%/35% 切分把整表推入 Optane 分层 |

---

## 3. 单卡独占与 `ASR + TTS` 同卡共存部署示例

- **单卡独占吃满（推荐默认）**：
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_BITLOOM_AUTO_KV=fill \
  vllm serve <model_dir> --max-model-len 131072 --max-num-seqs 16
  ```
- **同卡 `TTS (fit)` + `ASR (fill)` 共存**（两容器挂载共享 `/tmp` 即可并发 `docker compose up -d`，无需手算 `0.30`/`0.60`）：
  ```bash
  # 容器 1：TTS 定额并发（精确只拿 max_num_seqs * max_model_len 所需最小 KV 块）
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_BITLOOM_AUTO_KV=fit \
  vllm serve <tts_model> --max-model-len 2048 --max-num-seqs 4

  # 容器 2：ASR 吃满同卡全部余量（自动排队等 TTS 提交完毕再测余量）
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_BITLOOM_AUTO_KV=fill \
  vllm serve <asr_model> --max-model-len 32768 --max-num-seqs 16
  ```
- **同卡双大户瓜分**：服务 A 设 `VLLM_BITLOOM_AUTO_KV=share:1/2`（必要时配 `VLLM_BITLOOM_AUTO_KV_RESERVE_MIB` 预留服务 B 权重空间），服务 B 设 `VLLM_BITLOOM_AUTO_KV=fill`。
- **额外提示**：若业务完全不使用 `prompt_logprobs`，仍可叠加 `--max-logprobs 0` 进一步跳过 sizing 阶段的 `prompt_logprobs` 测峰。

---

## 4. SM120（32 GiB）实测前后对比与最坏工况防 OOM 验收

实测配置：`Gemma 4 26B-A4B-it-BitLoom-Gold + MTP=2`、`TP=1`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（保留 `--gpu-memory-utilization 0.90` 验证 `auto-KV` 自动接管）：

| 方案阶段 | Warmup 实测峰值 (`alloc` / `growth`) | `nvidia-smi` 稳态实占 / 剩余 | 物理提交 KV Blocks / 容量 | KV Tokens（并发倍率） | 相对初始基线 |
|---|---:|---:|---:|---:|---:|
| 初始基线（`--gpu-memory-utilization 0.90`，未分块 MoE） | `1.26 GiB` / `2.36 GiB` | `27,295 MiB` / `4,815 MiB` | `~1,804` (`~4.4–4.5 GiB`) | `157,741` (`1.20× @ 128K`) | — |
| 仅 MoE 分块（`chunk=512`，原生 `0.90`） | `1.01 GiB` / `1.24 GiB` | `~28,100 MiB` / `~4,010 MiB` | `2,224` (`5.43 GiB`) | `194,465` (`1.48× @ 128K`) | `+23.3%` |
| **`VLLM_BITLOOM_AUTO_KV=fill` + 原地 `soft_cap` + `CHUNK=512`** | **`0.37 GiB` / `0.33 GiB`** | **`31,213 MiB` / `898 MiB`**（`95.7%` 总 / `97.2%` 可用） | **`3,608` (`8.81 GiB`)** | **`315,482` (`2.41× @ 128K`)** | **`+100.0%` (`2.00×`)** |
| **`VLLM_BITLOOM_AUTO_KV=fit`（`max_model_len=8192, max_num_seqs=2`）** | **`0.37 GiB` / `0.31 GiB`** | **`24,647 MiB` / `7,464 MiB`** | **`1,079` (`2.64 GiB`)** | **`16,399`（精确 `2.00× @ 8K`）** | 净留 `7.29 GiB` 给同卡兄弟服务 |

**SM120 (32 GiB) `VLLM_BITLOOM_AUTO_KV=fill` 最坏工况防 OOM 压测实录**（全程 200 ms 粒度 `nvidia-smi` 轮询监控，总显存 `32,607 MiB` / CUDA 可用 `32,110 MiB`）：

| 压测项 | 实测规格与输出 | 期间 `nvidia-smi` 峰值 / 最小余量 | 结果 |
|---|---|---:|---|
| 端到端业务与多模态回归 | Thinking/Tools `13/13` + Biz & 16K NIAH `8/8` + VQA `8/8` | `31,259 MiB` / `852 MiB` | **`29/29 PASS`** |
| 长上下文 Prefill（32K–64K+） | `53,809` tok (`11.65 s`) & `107,350` tok (`30.04 s`) NIAH 精确命中 | `<= 31,461 MiB` | **PASS，0 OOM** |
| 高并发 `MTP=2` 解码 | `B=8`（`2,045` tok / `1.64 s`, `1,246.8 tok/s`）与 `B=16`（`4,043` tok / `2.44 s`, `1,659.1 tok/s`） | `<= 31,461 MiB` | **PASS，0 OOM** |
| `1024×1024` 多模态并发 VQA | `B=4` 并发高分 `1024×1024` 图像输入 | `31,461 MiB` / `650 MiB` | **PASS，0 OOM** |
| `logprobs=5` 与长 `prompt_logprobs` | Chat `top_logprobs=5` (`128` tok) + Completions `logprobs=5, echo=True` (`11,906` tok) | `31,561 MiB` / `550 MiB` | **PASS，0 OOM** |
| 12 路最坏混合风暴并发 | 同时压入 `2×31K prefill` + `2×1024px MM` + `2×5.9K prompt_logprobs=5` + `6×decode`（`15.24 s`） | **`31,561 MiB` / `550 MiB`** | **12/12 PASS，0 OOM / 0 CUDA Error** |
