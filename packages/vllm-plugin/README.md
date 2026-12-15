# bitloom-vllm

Out-of-Tree vLLM quantization plugin (`--quantization bitloom`), Format v1 (`"0.1"`) & v2 (`"0.2"`) Dense/3D-MoE loaders, CUDA-Graph-safe Reverse MoE execution, `EP=2` load balancing, `Auto-KV`, and RAM→Optane tiering for the [BitLoom v2](../../README.md) engine.

## Highlights

- **Seamless v1 & v2 Checkpoint Loading**: Automatically inspects `bitloom_config.json` and dispatches Format `"0.1"` and `"0.2"` Dense (`escape_int7_v2`, `qat_mxfp4_v2`, `bitmap_bf16`, `bitmap_fp8`) and 3D MoE (`escape_int7_v2_moe_gemm`) weights with full `TP=1/2`, `EP=1/2`, and CUDA Graph support (zero host sync).
- **Offline Anti-Co-Occurrence `EP=2` Balancing (`ep_balance.py`)**: Zero-repack expert sharding via `ep_balance_plan.json` (cuts `M=24` slow-rank P95 skew from `1.628× → 1.070×` and lifts dual-SM86 effective speedup from `1.56× → 1.77×`).
- **Exact `Auto-KV` & Host RAM Coordination (`auto_kv.py`)**: `fill` / `fit` / `share:p/q` VRAM modes, cross-process `GpuShareLedger` (`VLLM_BITLOOM_GPU_LOCK_DIR`), and `64 GiB` PLE `full_residency_first` host budgeting.
- **Optane KV & Engram Tiering (`optane_kv_tier.py`, `engram_offload.py`)**: Coalesced zero-copy `os.preadv`, read-prioritized `_PriorityIOExecutor`, short-lived Prefix Leases, and out-of-window SWA/draft write filtering.
