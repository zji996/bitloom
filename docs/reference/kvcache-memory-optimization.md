# vLLM KV Cache 预占显存剖析与峰值激活优化指南

本文针对 `vLLM 0.34.0`（`vllm-bitloom`）部署 `Gemma 4 26B-A4B + MTP=2` 时在 `--gpu-memory-utilization 0.90` 下出现的 **`2.0–2.5 GiB/卡` 闲置显存与 KV Cache 偏小**现象，给出精确到 MiB 的根因闭环拆解、已落地的 BitLoom 零精度/零吞吐损失补丁，以及面向 `vllm-bitloom` 薄 Fork 与部署参数的进阶回收方案。

---

## 1. 问题现象与真实两阶段扣减机制（`vLLM 0.34.0`）

实测异常对照（`--gpu-memory-utilization 0.90`，`--max-model-len 131072`）：

| 硬件与部署配置 | 预算 (`0.90 × usable`) | 模型权重 | `nvidia-smi` 实占 | 闲置缺口 | 物理提交 KV Cache / Tokens |
|---|---:|---:|---:|---:|---:|
| 双 SM86 20GB (`EP=2 + MTP=2`, BitLoom Gold) | `17.62 GiB` (`18,043 MiB`) | `11.73 GiB` | `15,839 MiB` (`15.47 GiB`) | **`~2.15–2.50 GiB`** | `~2.48 GiB` / `177,677` tok |
| 双 SM86 20GB (`TP=2 + MTP=2`, BitLoom Gold) | `17.62 GiB` (`18,043 MiB`) | `12.17 GiB` | `16,039 MiB` (`15.66 GiB`) | **`~1.96–2.36 GiB`** | `2.17 GiB` / `155,292` tok |
| 双 SM86 20GB (`TP=2 + MTP=2`, RedHatAI NVFP4) | `17.62 GiB` (`18,043 MiB`) | `9.53 GiB` | `17,037 MiB` (`16.64 GiB`) | `~0.98 GiB` | `~5.34 GiB` / `381,936` tok |
| 单 SM120 32GB (`TP=1 + MTP=2`, BitLoom Gold) | `28.66 GiB` (`29,346 MiB`) | `20.84 GiB` | `27,295 MiB` (`26.65 GiB`) | **`~2.01–2.05 GiB`** | `~4.4–4.5 GiB` / `157,741` tok |

> 注：SM86 20GB 驱动报总容量 `20,480 MiB`，CUDA 可用总显存 `19.58 GiB`（`20,052 MiB`），初始化后 `init_free = 19.16 GiB`，`0.90 × 19.58 = 17.62 GiB`。

### 关键发现：`vLLM 0.34.0` 默认启用 `ExtensibleKVCache` 两阶段定容

排查 `vllm/utils/mem_utils.py:327-336`、`vllm/v1/worker/gpu_worker.py:717-780,1080-1175`、`vllm/v1/worker/gpu/warmup.py:452-526` 与 `vllm/v1/worker/extensible_kv_cache.py:592-708` 及实机启动日志后确认，KV Cache 实际容量由两阶段共同决定：

1. **阶段 1（`determine_available_memory` / `profile_run`，仅预留虚拟地址空间）**：
   - `mem_utils.py:333-336` 计算 `transient_peak_headroom = after_profile.torch_peak - after_profile.torch_allocated`，并以 `non_kv_cache_memory = total_consumed + transient_peak_headroom` 扣减。
   - 在 `vllm serve` 启动 Gemma 4 时，`max_num_batched_tokens = 2496`（由 prefix-LM 视觉输入自 2048 提升）；`profile_run` 期间 `transient_peak_headroom = 0.60 GiB`（其中 **`BitLoomFusedMoEMethod.apply(M=2496)` 单层独占 `536.6 MiB = 0.524 GiB`，占 `87.4%`**）。
   - 阶段 1 输出的 `Available KV cache memory: 4.72 GiB (TP=2) / 5.28 GiB (EP=2)` 只是 `ExtensibleKVCache` 的**虚拟地址上限**，尚未物理提交。
2. **阶段 2（`run_kv_cache_sizing_warmup` + `capture_model` → `measure_kv_cache_blocks`，决定真实物理 KV 容量）**：
   - `warmup.py:452-526` 的 `_measure_sizing_step` 先清空 PyTorch 缓存，再以全预算 `M = 2496` 且开启 `prompt_logprobs = max_logprobs (20)` 跑一步完整前向 + 采样，记录：
     - `transient_peak = allocated_bytes.all.peak - allocated_bytes.all.current`（实机日志 **`1.26 GiB`**）
     - `torch_reserve_growth_bytes = reserved_bytes.all.peak - reserved_before - left_allocated`（实机日志 **`2.36 GiB`**）
   - `extensible_kv_cache.py:613-618` 按以下公式裁剪最终物理提交块数：
     ```text
     non_kv_used = init_free - free_after_warmup - committed_bytes
     margin      = max(1.0 GiB, 0.75 * transient_peak)
     available   = min(requested - non_kv_used, (free_after_warmup + committed_bytes) - margin)
                   - max(transient_peak, torch_reserve_growth_bytes)
     ```
   - 代入实机 `TP=2` 日志精确闭合（误差 **`0.00 GiB`**）：
     - `non_kv_used = 19.16 - 6.07 - 0.01 = 13.08 GiB`（权重 `12.17` + CUDA Graph `0.69` + 非 Torch `0.22`）
     - `requested - non_kv_used = 17.62 - 13.08 = 4.54 GiB`（`< headroom - margin = 5.08 GiB`）
     - `available = 4.54 - 2.36 = 2.18 GiB`（`1,784` blocks；TP 对齐取 `1,776` blocks = **`2.17 GiB` → `155,292` tokens**）
     - 实占 `nvidia-smi` = `13.08 + 2.17 + ~0.41 (CUDA/allocator 常驻) = 15.66 GiB = 16,039 MiB`，与 `17.62 GiB` 预算之间的 **`~2.0–2.36 GiB`** 缺口**完全由 `torch_reserve_growth_bytes = 2.36 GiB` 吃掉**！

---

## 2. 逐项显存拆解（闭合至 `2.0–2.5 GiB` 缺口）

### 2.1 BitLoom 侧根因（已定位并直接修复）

1. **`BitLoomFusedMoEMethod.apply` + `_apply_routed_cuda` 未分块且中间张量叠压（头号自研峰值源）**：
   - 文件：[packages/vllm-plugin/src/bitloom_vllm/moe.py](../../packages/vllm-plugin/src/bitloom_vllm/moe.py)
   - 修复前在 `M = 2496, top_k = 8 (P = 19,968), H = 2816, I = 704` 下：
     - `_apply_routed_cuda` 同时存活 `b_gu (53.6 MiB)`、`b_act (26.8 MiB)`、`b_out (107.2 MiB)`、`s_gu (53.6 MiB)`、`s_act (26.8 MiB)`、`s_out (107.2 MiB)` 与非原地 `b_out + s_out (107.2 MiB)`，峰值 **`482.4 MiB`**；
     - 回到 `apply()` 后 `pair_out.view(...).to(float32) * eff_weights.unsqueeze(-1)` 同时存活 1 份 BF16 (`107.2 MiB`) + **2 份 FP32 `[M, K, H]` (`2 × 214.5 MiB`)**，总峰值 **`536.6 MiB`**（在离线 `M = 8192` 下飙升至 **`1,761.1 MiB`**）。
   - **放大效应（Caching Allocator 碎片叠加）**：30 层 MoE 留下的 `54 / 107 / 215 MiB` 释放段**无法满足**紧随其后的 `PromptLogprobsWorker` 所需的连续 `256 MiB` / `512 MiB` logits 分配，导致 PyTorch 缓存分配器 **0% 复用、100% 叠加扩容**（SM86 实测：`MoE 0.422 GiB + logprobs 1.250 GiB = 1.672 GiB`，比 NVFP4 Marlin 多出 **`~0.45–0.65 GiB`** 碎片预扣）。
2. **`afp8_prefill_cuda.cu` 大 `M` 窄 `N` 的 `SPLIT_K` 临时缓冲**：
   - 模块：`afp8_prefill` 融合内核（`afp8_prefill_cuda.cu`）
   - `escape_int6_cuda.cu`、`bitmap_bf16_cuda.cu` 与 `bitmap_fp8_cuda.cu` 在 `M > 96` 时已全部回落 `SPLIT_K = 1`（`ws = 0`），MoE grouped `ws` 仅 `(2E + 3 + 2P) × 4B`（`< 200 KiB`）。
   - 仅 `afp8_prefill_cuda.cu` 在 SM89/SM120 `M = 2496, N = 512..1024` 时仍会触发 `SPLIT_K = 2..4`，分配 `19.5–32 MiB` 的 FP32 `ws`（`x_fp8` 约 `7–20 MiB`）。
3. **加载期清理核查（确认零残留泄漏）**：
   - `BitLoomEmbeddingMethod.process_weights_after_loading`（`linear.py`）、`BitLoomLinearMethod._attach_packed_weight`（`weight_loader.py`）与 `finalize_offline_moe_weights`（`moe_weight_loader.py`）均已完整清理离线暂存 staging 与原始 `weight` 参数。
   - `Gemma4MTP` 草稿头 `use_ordered_embeddings = false`，不会触发全词表 BF16 `_gather_full_lm_head_weight`。

### 2.2 vLLM 框架与 Gemma 4 架构侧根因（精确量化）

1. **`PromptLogprobsWorker` + Gemma 4 `soft_cap`（占 `torch_reserve_growth` 的 `~1.25–1.65 GiB`）**：
   - `vllm/v1/worker/gpu/sample/prompt_logprob.py:20`：`CHUNK_SIZE = 1024`，面对 Gemma 4 `262,144` 超大词表，单 chunk `logits` 即 `512 MiB`（TP=2 local `256 MiB` + all_gather `512 MiB`）。
   - `vllm/model_executor/layers/logits_processor.py:113-116`：Gemma 4 `final_logit_softcapping = 30.0` 执行 3 次非原地运算（`/ soft_cap` → `tanh` → `* soft_cap`），同时存活 **2 份 `[1024, 262144]` BF16 (`1.00 GiB`)**，叠加 `torch.topk(k=20)` 工作区达 **`1.26 GiB` 峰值 / `~1.25–1.65 GiB` 分配器扩容**。
2. **`--gpu-memory-utilization 0.90` 与 `ExtensibleKVCache` 双重预留**：
   - `extensible_kv_cache.py:662-676` 明确指出：`ExtensibleKVCache` 已在实测峰值外扣减完整 `torch_reserve_growth` 与 `max(1.0 GiB, 0.75 * peak)` 保护垫，再设 `0.90` 会在 SM86 20GB 上额外闲置 `1.54 GiB`（SM120 32GB 上额外闲置 `~3.2 GiB`）。
3. **Gemma 4 异构滑动窗口与 MTP KV 几何核查（无碎片浪费，但受 `max_in_flight_tokens` 折算）**：
   - 25 层滑动窗口（`bs=64`, 5 组 × 5 层）+ 5 层全注意力（`bs=128`, 1 组 × 5 层），`kv_cache_group_sizes = (64,64,64,64,64,128)`、`lcm = 128`，**0 层 padding、0% 页对齐浪费**，每块精确 `1.25 MiB`（TP=2）/ `2.50 MiB`（TP=1）；`Gemma4MTP` 4 层 100% 共享目标层 28/29 KV，**0 额外 KV 层**。
   - 按 `SlidingWindowSpec.max_admission_blocks_per_request`（`kv_cache_interface.py:951-958`），每条 131K 请求需 `1,499 blocks`，即每恢复 **`+1.0 GiB` 物理 KV 显存**可换回 **`+71.6k` tokens（双 SM86, `+0.55× @ 128K`）** 或 **`+35.8k` tokens（单 SM120）**。

---

## 3. 已落地补丁与 SM86 实测对拍

### 3.1 代码修复清单

1. **[packages/vllm-plugin/src/bitloom_vllm/moe.py](../../packages/vllm-plugin/src/bitloom_vllm/moe.py)**：
   - **即时释放 + 原地归约**：`_apply_gated_activation` 在推理态原地 `act.mul_(up)`；`_apply_routed_cuda` 与 `_apply_builtin_shared` 及时 `del` 中间 `gu/act` 并使用 `b_out.add_(s_out)` 原地合流；`apply()` 改为 `pair_f32 = pair_out.to(float32); del pair_out; pair_f32.mul_(eff_weights.unsqueeze(-1))`，消除双份 FP32 `[M, K, H]` 叠压。
   - **大 `M` 按 token 分块（`DEFAULT_MOE_CHUNK_SIZE = 512`，可用 `BITLOOM_MOE_CHUNK_SIZE` 覆写，`<= 0` 关闭）**：
     - `M <= 512`（含全部 Decode 与 `1..96` CUDAGraph 捕获尺寸）走**零额外开销单块快路径**（0 额外拷贝、0 额外 kernel launch、100% CUDAGraph 兼容）；
     - `M > 512` 按 `512` tokens 分块执行路由专家与加权归约并直接写回预分配 `output`：所有 `P_chunk = M_chunk × top_k > 512` 的分块（含 `M=1024/2048/2496/8192`）**输出严格 0-bit 一致（`max_diff = 0.00e+00`）**；若非整除尾块落入 `1 <= P_tail <= 512` 并走小 `P` 快核，仅存在 `<= 1 BF16 ULP` 的 FP32 累加序舍入差异。
2. **`afp8_prefill` 融合内核（`afp8_prefill_cuda.cu`）**：
   - `choose_split_k` 保持 `M <= 512` 100% 不变；当 `M >= 1024` 时限制 FP32 split-K 临时工作区 `sk × M × N × 4B ≤ 16 MiB`（逐步降档 `8→4→2→1`），防止长 Prefill / `profile_run` 下无意义的大工作区分配与碎片。
3. **[tests/test_dispatcher_and_plugin.py](../../tests/test_dispatcher_and_plugin.py)**：
   - 新增纯 CPU 单测 `test_moe_chunk_size_resolution_pure_cpu` 与 GPU 单测 `test_reverse_moe_large_m_chunked_bit_parity_and_peak_memory`（覆盖 0-bit 位对齐、`>50%` 峰值降幅、核调用计数与 CUDAGraph 捕获回放）。

### 3.2 SM86 单层峰值与 Sizing Step 碎片实测对拍（`H=2816, I=704, top_k=8`）

| 批大小 `M` (`P = M×8`) | 修复前 MoE 峰值 | 仅原地/释放 (`chunk=0`) | **修复后默认 (`chunk=512`)** | 降幅 |
|---:|---:|---:|---:|---:|
| `256` (`2,048`) | `55.0 MiB` | `33.0 MiB` | **`33.0 MiB`**（快路径） | **`-40.0%`** |
| `512` (`4,096`) | `110.1 MiB` | `66.0 MiB` | **`66.0 MiB`**（快路径） | **`-40.1%`** |
| `1,024` (`8,192`) | `220.1 MiB` | `132.0 MiB` | **`71.5 MiB`** | **`-67.5%`** |
| `2,048` (`16,384`) | `440.3 MiB` | `264.0 MiB` | **`77.0 MiB`** | **`-82.5%`** |
| **`2,496` (`19,968`, Gemma 4 `serve`)** | **`536.6 MiB`** | `322.5 MiB` | **`79.4 MiB`**（耗时 `+3.7%`, `max_diff=0`） | **`-85.2%` (`-457 MiB`)** |
| `4,096` (`32,768`) | `880.5 MiB` | `528.0 MiB` | **`88.0 MiB`** | **`-90.0%`** |
| **`8,192` (`65,536`, 离线 `LLM`)** | **`1,761.1 MiB`** | `1,056.0 MiB` | **`110.0 MiB`** | **`-93.8%` (`-1,651 MiB`)** |

Sizing Step（`MoE(M=2496)` → `PromptLogprobsWorker` + `soft_cap` + `topk(20)`，`V=262,144, TP=2`）分配器扩容实测：

| 方案层级 | `alloc_peak` | `torch_reserve_growth` | 相对基线回收显存 | 折合双 SM86 KV 增量 |
|---|---:|---:|---:|---:|
| 基线（未分块 MoE + vLLM 默认 `CHUNK=1024` 非原地 `soft_cap`） | `1.000 GiB` | `1.672 GiB` | — | — |
| **仅 BitLoom 补丁（`MoE chunk=512`，零配置变更）** | `1.000 GiB` | **`1.250 GiB`** | **`+0.422 GiB`**（含碎片 `+0.45–0.65 GiB`） | **`+32k–46k` tokens** |
| + `vllm-bitloom` 4 行补丁（原地 `soft_cap` + `CHUNK=512`） | `0.375 GiB` | **`0.375 GiB`** | **`+1.297 GiB`** | **`+93k–110k` tokens** |
| + 部署参数 `--max-logprobs 0`（无需 `prompt_logprobs` 场景） | `0.078 GiB` | **`~0.08–0.10 GiB`** | **`+1.57–2.10 GiB`** | **`+112k–150k` tokens** |

---

## 4. `Auto-KV` 精确满占与零 Fork Optane KV 分层加速

- **`VLLM_BITLOOM_AUTO_KV` 精确满占定容**（[auto_kv.py](../../packages/vllm-plugin/src/bitloom_vllm/auto_kv.py)）：三档定容（`fill` / `fit` / `share:<p>/<q>`）+ `GpuShareLedger` 跨进程配额账本 + 物理 UUID 文件锁 + 原地 `soft_cap` + `prompt_logprob` 分块，在 SM120 (32 GiB) 上将物理 KV 从 `157,741` 翻倍至 **`315,482` tokens（`2.00×`，12 路混合风暴 0 OOM）**；详见 [auto-kv-sizing.md](auto-kv-sizing.md)。
- **Optane KV 分层 I/O 硬化**（[optane_kv_tier.py](../../packages/vllm-plugin/src/bitloom_vllm/optane_kv_tier.py)）：
  1. **`os.preadv` 零拷贝聚合读**：`load_blocks()` 将物理相邻槽位合并为 `_MergedReadRun`，经 `os.preadv` 单次分散直读进目标 `memoryview`（自动处理短读与 `_MAX_IOV` 分批），零中间 `bytes` 拷贝；
  2. **`_PriorityIOExecutor` 读优先线程池**：分离 `_read_queue`（P0–P2）与 `_write_queue`（P3–P4）并预留 `reserved_read_workers` 专用读线程，防止突发 Prefill 写回饿死 Agent Prefix 恢复，空闲时一般线程可全员协助突发大前缀加载；
  3. **短时 `Prefix Lease` 防颠簸**：为热前缀槽位授予默认 `5.0 s` 租约（上限 `max_lease_ratio=0.5`），O(1) LRU 淘汰时自动绕过在租与固定槽位；
  4. **混合注意力 SWA / 草稿入库过滤**：`skip_stale_swa_writes=True` 在入盘前直接丢弃滑窗外（out-of-window SWA）与瞬态投机草稿 KV 块，消除无效写入放大。
