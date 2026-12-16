# bitloom-vllm

Out-of-Tree **vLLM 0.35.0** quantization plugin (`--quantization bitloom`), Dense & 3D-MoE loaders for **BitLoom Gold** (`lut5_sel`), **BitLoom Silver** (`lut4_silver`), and **BitLoom Diamond** (`bitmap_bf16` / `bitmap_fp8` / `qat_mxfp4`), CUDA-Graph-safe Reverse MoE execution, `EP=2` load balancing, `Auto-KV`, and RAM→Optane PLE/Engram tiering for [BitLoom](../../README.md).

## Highlights

- **Unified Multi-Tier Checkpoint Loading**: Automatically inspects `bitloom_config.json` and dispatches **Gold** (`lut5_sel`), **MoE Silver** (`lut4_silver`), **Diamond** (`bitmap_bf16`, `bitmap_fp8`, `qat_mxfp4`), and legacy `escape_int6/7` weights across 7 precompiled extensions / 30 ops (`SM80–SM120`) with full `TP=1/2`, `EP=1/2`, and CUDA Graph support.
- **Offline Anti-Co-Occurrence `EP=2` Balancing (`ep_balance.py`)**: Optional zero-repack expert sharding via `ep_balance_plan.json` (cuts `M=24` slow-rank P95 skew from `1.628× → 1.070×` and lifts dual-SM86 effective speedup from `1.56× → 1.77×`).
- **Exact `Auto-KV` & Host RAM Coordination (`auto_kv.py`)**: `fill` / `fit` / `share:p/q` VRAM modes, cross-process `GpuShareLedger` (`VLLM_BITLOOM_GPU_LOCK_DIR`), and `64 GiB` PLE `full_residency_first` host budgeting.
- **Optane KV & Engram/PLE Tiering (`optane_kv_tier.py`, `engram_offload.py`, `_engram_ple.py`)**: Coalesced zero-copy `os.preadv`, read-prioritized `_PriorityIOExecutor`, short-lived Prefix Leases, and `0-ULP bitmap_bf16` RAM PLE offloading.
