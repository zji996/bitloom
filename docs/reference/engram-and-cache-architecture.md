# N-gram / Engram 分层卸载与 Optane 级联 KV 缓存架构指南

本文档系统记录 BitLoom 在 `vLLM 0.34.0`（`vllm-bitloom` 薄 Fork + Out-of-Tree 插件）上的 **RAM → Intel Optane / DAX 分层 Engram 卸载**、**零 Fork Out-of-Tree Optane KV 二级缓存**、**Host RAM 统一预算器**，以及对标 DeepSeek `DeepInfer` / `FlashMLA` / `3FS` 的 A/B/C 三级工程路线（绝不画大饼）。

核心代码边界严守「厚引擎留 `bitloom`、极薄钩子放 `vllm-bitloom`」（95%+ 逻辑位于 `packages/vllm-plugin/src/bitloom_vllm/`）：

- [engram_tier.py](../../packages/vllm-plugin/src/bitloom_vllm/engram_tier.py)：硬件介质分类护栏、`EngramTierPolicy`、`ZipfianHotRowCache`（S3-FIFO）、`bitmap_bf16` 0-ULP 行压缩、`OptaneMappedTable` 与 `TieredEngramStore`；
- [optane_kv_tier.py](../../packages/vllm-plugin/src/bitloom_vllm/optane_kv_tier.py)：零 Fork 挂入 vLLM `SecondaryTierFactory` 的 `OptaneKVSlotPool` + `OptaneSecondaryTierManager`；
- [auto_kv.py](../../packages/vllm-plugin/src/bitloom_vllm/auto_kv.py)：`compute_host_memory_budget()` 统一 Host Pinned RAM 预算器与 `recommend_hybrid_cache_policy()` 混合注意力 SWA 保护建议。

---

## 1. vLLM 0.34.0 三层缓存现状与真实瓶颈

| 缓存层级 | vLLM 0.34.0 既有能力 | 实测 / 源码确认的结构性瓶颈 |
| :--- | :--- | :--- |
| **L1 GPU `BlockPool` + `HybridKVCacheCoordinator`** | 支持 Full / SWA / R-SWA / Mamba 混合组协同、稀疏前缀保留（`prefix_cache_retention_interval`）、EAGLE/MTP 尾块回退 | 所有 KV group 共用同一 `BlockPool` 与单一空闲队列；在 Gemma 4 / Qwen 4 等 SWA 重占比模型下，短命 SWA 块容易挤出高价值 Full-Attention 长前缀块，导致跨组交集 `find_longest_cache_hit()` 整条塌缩 |
| **L2 Host Pinned RAM（双轨并存）** | `vllm/v1/kv_offload/`（`OffloadingConnector`：`/dev/shm` + LRU/ARC + C++ DMA / Triton UVA）与 `vllm/v1/simple_kv_offload/`（异步双流 DMA） | 两套 Offload 体系割裂；`simple_kv_offload` 的 `DiskBackend` 开启后替换 CPU 池而非级联；与 N-gram / Engram 的 `cpu_offload` 各自盲目 `pin_memory`，缺少全局 Host RAM 协同预算，双开极易触发宿主机 OOM |
| **L3 外部存储（`TieringOffloadingManager`）** | `SecondaryTierFactory` 原生支持 `module_path` 零 Fork 外挂外部 Tier | 内置 `FileSystemTierManager` 采用 **一文件一块 + 写 `.tmp` + `os.replace`** 且默认全量级联，元数据与写放大极重；无存储介质识别，落普通 NAND SSD 会引发 4K 随机读尾延迟雪崩与闪存寿命损耗 |
| **N-gram / Engram 表卸载** | `Qwen4Exp` 支持 `cpu_offload` / `disk_offload`；`DeepSeek-V4.1` 支持 `cpu_offload` + THP / DP 共享 | 1) `disk_offload` 仅硬编码支持 CUDA 上 `Qwen4Exp`，硬拒绝 `DeepSeek-V4.1`；2) 每步强行 `current_stream().synchronize()` + 串行 `os.preadv()`；3) 无热行 DRAM LRU；4) `_NGRAM_LAYER_FIELDS` 未覆盖 `Qwen4Moe*` 改名退化风险；5) `_engram_lookup_thresholds` 仅对 SM100 生效，SM86 默认关闭排序 |

---

## 2. RAM → Intel Optane / DAX 分层 Engram 架构（默认严禁落普通 NAND SSD）

### 2.1 硬件介质分类护栏（Fail-Closed）

`classify_storage_path()` 读取 `/proc/mounts` 与 `/sys/block/<dev>/{device/model,queue/rotational,queue/dax}`，将路径划分为 6 类 `StorageMediaClass`：

| `StorageMediaClass` | 识别依据 | 默认策略 |
| :--- | :--- | :--- |
| **`RAM`** | `tmpfs` / `ramfs` | 放行 |
| **`OPTANE_NVM`** | 块设备经 `realpath` 与递归 `slaves/` 展开后，所有底层叶设备均匹配 Intel Optane 家族型号（`OPTANE`、`SSDPE21`、`MEMPEK`、`P5800X`、`P5801X`、`P4800X`、`P1600X`，或同时满足 `INTEL` 与词边界 `\b(800P|900P|905P)\b`，防 `NM800PRO`/`FX900PRO` 等消费级 TLC 误判；含实测型号 `INTEL SSDPE21K375GA`） | 放行（Tier 1 首选） |
| **`DAX`** | `fsdax`/`devdax`/`dax`/`dax=always` 挂载选项、`/dev/pmem*`、`/dev/dax*` 或 `queue/dax=1` | 放行（Tier 1 零拷贝直达） |
| **`NAND_SSD`** | 非 Optane 且 `queue/rotational == 0`（如 SKHynix / Samsung / WD / Crucial 普通 NVMe/SATA SSD） | **默认 Fail-Closed 拒绝**并抛 `UnsupportedStorageMediaError` |
| **`HDD_OR_NET`** | `queue/rotational == 1` 机械盘或 NFS / CIFS / Ceph / SSHFS 等网络盘 | **默认 Fail-Closed 拒绝** |
| **`UNKNOWN`** | 无法识别底层物理介质 | **默认 Fail-Closed 拒绝** |

仅当运维人员**显式**设置 `VLLM_BITLOOM_ENGRAM_ALLOW_SSD=1`（或 API `allow_ssd=True`）时才允许降级落盘，同时输出明确 `WARNING` 提示 4K 尾延迟与写放大风险。

### 2.2 两级数据面与异步预取重叠

1. **Tier 0（Host RAM + `ZipfianHotRowCache` 连续槽位池 + 可选 THP）**：
   - 当整表小于每层 Host RAM 预算（支持通过 `VLLM_BITLOOM_ENGRAM_NUM_LAYERS` / `num_engram_layers` 按总 Engram 层数均摊）时，自动走 `ram_resident` 模式并启用 Linux best-effort `MADV_HUGEPAGE` 降低 TLB miss。
   - 超出 RAM 预算时切入 `ram_optane` 模式，按预算（计入单槽元数据开销）预分配连续 `np.ndarray (hot_rows, row_bytes)` 槽位池驻留高频热点行；索引层采用 **S3-FIFO（10% Small + 90% Main + Ghost 抗扫描队列，仅存 `row_id -> slot_idx`）**，消除 Python 对象 5×–7× 内存放大并避免冷扫描冲刷热行。
   - 可选开启 `VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1`，仅在 `bfloat16`/`bf16` 且偶数字节行平面上激活 BitLoom Top-3 指数 2-bit 位图 **0-ULP 逐位无损压缩**（`~12.1 bpw`，单行字节省 `~24.4%`，严禁对 FP8 / NVFP4 平面误启用）。
2. **Tier 1（`OptaneMappedTable` 隔离单一大文件只读 `mmap`）**：
   - 按 4K 页对齐顺序存放单平面或多平面（统一兼容 **Qwen4 `ple_layer_ids` (`weight` + 真 NVFP4 2D `weight_scale`)** 与 **DeepSeek-V4.1 `engram_layer_ids` (`FP8 weight` + `UE8M0 weight_scale_inv`)**）；每层/每 rank/每进程使用独立 `table_id` 避免多实例文件冲突。
   - Miss 批量读取时先对排序去重后的页区间做合并 `MADV_WILLNEED` 预热，再从只读 `mmap` 一次性 gather 回填热行缓存。
3. **异步重叠与当前 CPU Staging 同步点（如实说明）**：
   - 预分配锁页（`pin_memory=True`）`_host_ids` / `_host_staging` 与静态 GPU 输出/staging 缓冲，并挂接 `@eager_break_during_capture`（支持 `PIECEWISE`/breakable CUDA 图；严禁不兼容的 `CUDAGraphMode.FULL` 全图捕获）。
   - `start_prefetch(row_ids)` 在后台线程池异步执行去重、热行命中与 Tier-1 Optane 回源，与前序 Transformer 层 GPU 计算重叠，大幅缓解上游 `disk_offload` 每步串行 `os.preadv()` 停顿；**当前同步点**：CUDA 模式下 `ngram_ids`/`hash_ids` 经锁页 D2H 拷贝后仍需一次轻量 CUDA Event 同步再交由 CPU 线程查表，且 `finalize_prefetch()` / `lookup()` 需等待后台线程回齐数据后再发起锁页非阻塞 H2D DMA（彻底消除 host 同步点的 GPU 侧融合核与 `io_uring` 路径归属下方 B1/B3）。

---

## 3. 零 Fork Out-of-Tree Optane 二级 KV 缓存（`optane_kv_tier.py`）

针对上游 `FileSystemTierManager` 的「一文件一块 + `os.replace`」元数据风暴，`OptaneKVSlotPool` + `OptaneSecondaryTierManager` 直接实现 vLLM 0.34.0 `SecondaryTierManager` 契约，通过 `SecondaryTierFactory` 的 `module_path` 动态挂入（**0 行薄 Fork 改动**）：

- **单一预分配定长 Slot 大文件 + 独占文件锁**（`<root_dir>/bitloom_kv_slots_{engine_id}.bin`，无 `engine_id` 时回落 `bitloom_kv_slots.bin`）：初始化时先加非阻塞 `fcntl.flock(LOCK_EX | LOCK_NB)` 防止多进程串台覆写，再通过 `posix_fallocate` 一次分配全部 4K 对齐定长槽位，运行期 0 文件创建、0 目录扇出、0 `rename` 元数据写放大；
- **锁外并发定位 I/O（`os.pread` / `os.pwrite`）+ Slot 引用计数 Pin + `O(1)` LRU 淘汰**：锁内仅做 `O(1)` 槽位分配/Pin/状态提交，实际 `pread`/`pwrite` 在锁外并发执行且 I/O 期间被 Pin 槽位不可被 LRU 淘汰；支持部分 Load 恢复（单块提前被淘汰时保留已成功加载的 `successful_keys`）；
- **强制 Optane 护栏**：复用 `validate_optane_storage_path`，默认拒绝落普通 NAND SSD。

---

## 4. Host RAM 统一预算器与混合注意力 SWA 保护（`auto_kv.py`）

1. **`compute_host_memory_budget()`**：
   - 先为操作系统与宿主进程扣除安全垫 `max(total_ram * reserve_ratio, min_reserve_bytes)`（默认 `15%` 且不低于 `8 GiB`）；
   - 严格保证 `engram_ram_bytes + kv_l2_cpu_bytes <= usable_host_ram_bytes`，当 Engram 与 KV L2 CPU Pool 竞争 Host Pinned RAM 时按上限切分热行缓存与 L2 KV，并将 Engram 溢出部分明确计入 `engram_optane_spill_bytes` 交由 Tier-1 Optane 承接，防止双开宿主机 OOM。
2. **`recommend_hybrid_cache_policy()`**：
   - 面向 Gemma 4（`25 SWA + 5 Full`）与 Qwen 4 等混合注意力架构，输出严格对齐 `block_size` 的 `prefix_cache_retention_interval`：该 vLLM 参数稀疏化的是 **SWA / Mamba 检查点**（仅按稀疏步长保留 SWA/Mamba 前缀状态，令大量短命 SWA/Mamba 块优先回收，从而避免在共用 `BlockPool` 中挤出高价值 Full-Attention 长前缀块）。返回的 `evict_swa_first` 为**策略建议字段**（非 vLLM 原生 CLI 参数，故不写入 `suggested_vllm_kv_flags`）。

---

## 5. 对标 DeepSeek `DeepInfer` / `FlashMLA` / `3FS` 三级改进清单（A / B / C 严格分级）

| 分级 | 改进项 | 对标思想 | 落点与真实状态 |
| :--- | :--- | :--- | :--- |
| **A 类（已落地，`bitloom` + 极薄钩子）** | **A1. Out-of-Tree Optane/DAX KV 二级 Tier** | `3FS` 零元数据风暴分级缓存 | **0 行薄 Fork**：`bitloom_vllm/optane_kv_tier.py` 单预分配大文件 slot 池 + Optane 护栏 |
| **A 类（已落地）** | **A2. RAM → Optane 分层 Engram + S3-FIFO + 异步预取** | 分块异步 Engram 预取 | `bitloom_vllm/engram_tier.py` + `vllm-bitloom` 3 处极薄钩子（覆盖 Qwen4/Qwen4Moe 与 DeepSeek-V4.1，解锁 `VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD`） |
| **A 类（已落地）** | **A3. Host RAM 统一预算器** | 显存/内存全局协同 | `bitloom_vllm/auto_kv.py` 新增 `compute_host_memory_budget()`，防止 Engram 与 KV L2 双开 OOM |
| **A 类（已落地）** | **A4. 混合注意力 SWA/Full 淘汰保护策略** | SWA Bounded Replay / 稀疏锚点保留 | `bitloom_vllm/auto_kv.py` 新增 `recommend_hybrid_cache_policy()` 输出 `prefix_cache_retention_interval` |
| **B 类（中期，`packages/kernels`，严禁进薄 Fork）** | **B1. `bitmap_bf16` GPU 侧流融合 Engram 解包核** | 零 HBM 中间回写融合解码 | 当前 CPU 侧已完成 0-ULP 行压缩/解包；中期在 `bitloom_kernels` 补齐 CUDA UVA/staging 直解核 |
| **B 类（中期）** | **B2. 通用低比特 Paged-KV 量化读写核** | DeepSeek-V4.1 `nvfp4_ds_mla` | 为 Gemma 4 / Qwen 4 补齐低比特 KV 读写融合核，保持薄 Fork 零 C++/CUDA 红线 |
| **B 类（中期）** | **B3. `io_uring` / DAX 零拷贝批量提交** | `3FS` USRBIO 异步聚合 I/O | 用原生 `io_uring` 批量提交替代 Python 线程池 `pread`/`pwrite`，进一步压低高并发小块尾延迟 |
| **C 类（架构硬边界，不画大饼）** | **C1. CSA2 跨层 KV 复用** | DeepSeek-V4.1 `kv_source_layer_ids` | 强依赖训练期共享 KV 投影结构；未按此训练的模型（如 Gemma 4 / Qwen 3.5）无法在推理期无损凭空造出 |
| **C 类（不画大饼）** | **C2. 推理期重塑哈希词表或修改 SWA:Full 配比** | 训练期架构级稀疏化 | `token_map` 与 `layer_multipliers` 必须严格对齐训练期，推理引擎只做无损物理重排与分层缓存 |

---

## 6. 使用配置示例

### 6.1 启用 RAM → Intel Optane 分层 Engram / PLE

```bash
# 默认自动探测 /mnt/optane，推荐显式指定 <OPTANE_MOUNT>  <!-- sanitize: allow -->
export VLLM_BITLOOM_ENGRAM_TIER=ram,optane
export VLLM_BITLOOM_OPTANE_PATH=<OPTANE_MOUNT>/engram
export VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB=32
export VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1
# 可选：在 SM86 (RTX 3080) 解锁 DeepSeek-V4.1 查表排序降 TLB miss
export VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD=8192,4096

# 仅在明确接受 NAND SSD 尾延迟与寿命损耗时才显式放行（默认 fail-closed 拒绝）：
# export VLLM_BITLOOM_ENGRAM_ALLOW_SSD=1
```

### 6.2 零 Fork 挂接 Out-of-Tree Optane 二级 KV Tier（vLLM 0.34.0）

在 `vllm serve` 的 `--kv-transfer-config`（`OffloadingConnector`）中配置 `secondary_tiers`：

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 17179869184,
    "secondary_tiers": [
      {
        "type": "OptaneSecondaryTierManager",
        "module_path": "bitloom_vllm.optane_kv_tier",
        "root_dir": "<OPTANE_MOUNT>/kv-cache",
        "capacity_bytes": 68719476736,
        "n_io_workers": 8,
        "locality": "LOCAL"
      }
    ]
  }
}
```
