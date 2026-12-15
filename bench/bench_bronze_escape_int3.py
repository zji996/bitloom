#!/usr/bin/env python3
"""Gate 2 SM86 microbenchmark & real Qwen3.5-4B evaluator for BitLoom Bronze (`escape_int3`).

Part 1 (`--microbench`):
  Measures median CUDA-event latency (us), effective HBM bandwidth (GB/s), physical bpw,
  and speedup vs cuBLAS BF16 (`F.linear`) across:
    - Shapes: `N x K` in `{(2560, 9216), (4096, 14336), (2816, 704)}`
    - Batches: `M` in `{1, 8, 24, 64, 128}`
    - Formats: `cuBLAS BF16`, `Gold v2 (4.95 bpw)`, `Silver (4.40 bpw)`,
      `Bronze k256 (3.65 / 3.80 bpw)`, and `Bronze k64 (3.65 / 3.80 bpw)` on `2816 x 704`.
  Also runs a multi-SM `ptxas -v` zero-spill audit (`sm_80 / sm_86 / sm_89 / sm_120`).

Part 2 (`--qwen35-4b`):
  Streams real `Qwen3.5-4B` layers through GPU using the fused `escape_int3_gemm` CUDA kernel
  on `eval/corpora/builtin_multi_domain.json` (max_seq_len=1024, full-vocab exact FP64 scoring),
  measuring PPL, delta-PPL vs BF16, KL Mean, KL P95, Top-1 Match, dense weighted SQNR, and exact
  physical GPU resident footprint at `3.65 bpw` and `3.80 bpw`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)
if str(_REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "bench"))

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_core.format_v2 import padded_varstream_byte_len  # noqa: E402
from bitloom_kernels.escape_int3 import (  # noqa: E402
    ESCAPE_INT3_B1_TAIL_POS_LUT32,
    ESCAPE_INT3_PAGE_BLOCKS,
    csrc_escape_int3_dir,
    escape_int3_gemm,
    load_escape_int3_extension,
    pack_escape_int3_for_gpu,
)
from bitloom_kernels.escape_int6 import (  # noqa: E402
    escape_int7_v2_gemm,
    pack_escape_int7_v2_for_gpu,
)
from bitloom_kernels.jit import detect_nvidia_cuda_home, load_escape_int6_extension  # noqa: E402

MICROBENCH_SHAPES: tuple[tuple[int, int, str], ...] = (
    (2560, 9216, "4B MLP down_proj"),
    (4096, 14336, "8B MLP down_proj"),
    (2816, 704, "MoE narrow-K down_proj"),
)
MICROBENCH_BATCHES: tuple[int, ...] = (1, 8, 24, 64, 128)

# Fixed non-backbone GPU resident bytes for Qwen3.5-4B (0-ULP bitmap_bf16_v2 embed_tokens +
# 8 MTP bitmap_bf16_v2 throat layers + BF16/FP32 norms/vision/control passthrough tensors),
# matching Gold v2 (3.761 GiB) and Silver (3.531 GiB) exact accounting.
QWEN35_4B_FIXED_NON_BACKBONE_BYTES = 974_108_436 + 185_614_993 + 668_985_856


def time_cuda_op_us(
    fn: Any,
    *,
    warmup: int = 20,
    iters: int = 100,
    l2_flush_buf: Any | None = None,
) -> float:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True)]
    return float(statistics.median(times))


def _sample_v2_calibrated_grid(
    n_rows: int,
    k_cols: int,
    *,
    target_bpw: float,
    seed: int,
) -> np.ndarray:
    """Sample a realistic escape_int7_v2 int32 matrix matching target_bpw (~4.40 or ~4.95)."""
    rng = np.random.default_rng(seed)
    lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    pools = (
        lut[np.abs(lut) <= 15],  # mode 0 (4-bit)
        lut[np.abs(lut) <= 30],  # mode 1 (5-bit)
        lut,  # mode 2 (6-bit)
    )
    # Estimate escape rate needed above ~4.08 base (4.0 main + 0.08 offsets/scales)
    num_kb = (k_cols + 255) // 256
    base_bpw = (num_kb * 256 * 4.0) / k_cols + 0.08
    avg_w = 4.65
    er = max(0.0, min(0.35, (target_bpw - base_bpw) / avg_w))

    q = rng.integers(-7, 8, size=(n_rows, k_cols), dtype=np.int32)
    if er <= 0.0:
        return q
    mask = rng.random((n_rows, k_cols)) < er
    # Realistic mode mix across blocks: 35% 4-bit, 55% 5-bit, 10% 6-bit
    blk_r = np.arange(n_rows, dtype=np.int32)[:, None]
    blk_k = (np.arange(k_cols, dtype=np.int32) // 256)[None, :]
    blk_mod = (blk_r * num_kb + blk_k) % 20
    m0 = mask & (blk_mod < 7)
    m1 = mask & (blk_mod >= 7) & (blk_mod < 18)
    m2 = mask & (blk_mod >= 18)
    if np.any(m0):
        q[m0] = rng.choice(pools[0], size=int(m0.sum()))
    if np.any(m1):
        q[m1] = rng.choice(pools[1], size=int(m1.sum()))
    if np.any(m2):
        q[m2] = rng.choice(pools[2], size=int(m2.sum()))
    return q


def _sample_bronze_calibrated_grid(
    n_rows: int,
    k_cols: int,
    *,
    target_bpw: float,
    k_group: int,
    seed: int,
) -> np.ndarray:
    """Sample a realistic escape_int3 B1 int32 matrix matching target_bpw (~3.65 or ~3.80)."""
    rng = np.random.default_rng(seed)
    lut = np.asarray(ESCAPE_INT3_B1_TAIL_POS_LUT32, dtype=np.int32)
    pools = (
        np.concatenate([-lut[:4], lut[:4]]),  # mode 0 (3-bit)
        np.concatenate([-lut[:8], lut[:8]]),  # mode 1 (4-bit)
        np.concatenate([-lut[:16], lut[:16]]),  # mode 2 (5-bit)
        np.concatenate([-lut[:32], lut[:32]]),  # mode 3 (6-bit)
    )
    num_kb = (k_cols + k_group - 1) // k_group
    main_bpw = (num_kb * k_group * 3.0) / k_cols
    overhead_bpw = (16.5 * num_kb + 32.0) / k_cols
    avg_w = 3.95
    er = max(0.0, min(0.35, (target_bpw - main_bpw - overhead_bpw) / avg_w))

    q = rng.integers(-3, 4, size=(n_rows, k_cols), dtype=np.int32)
    if er <= 0.0:
        return q
    mask = rng.random((n_rows, k_cols)) < er
    blk_r = np.arange(n_rows, dtype=np.int32)[:, None]
    blk_k = (np.arange(k_cols, dtype=np.int32) // k_group)[None, :]
    blk_mod = (blk_r * num_kb + blk_k) % 20
    # Realistic Bronze mode mix: 35% 3b, 35% 4b, 20% 5b, 10% 6b
    m0 = mask & (blk_mod < 7)
    m1 = mask & (blk_mod >= 7) & (blk_mod < 14)
    m2 = mask & (blk_mod >= 14) & (blk_mod < 18)
    m3 = mask & (blk_mod >= 18)
    if np.any(m0):
        q[m0] = rng.choice(pools[0], size=int(m0.sum()))
    if np.any(m1):
        q[m1] = rng.choice(pools[1], size=int(m1.sum()))
    if np.any(m2):
        q[m2] = rng.choice(pools[2], size=int(m2.sum()))
    if np.any(m3):
        q[m3] = rng.choice(pools[3], size=int(m3.sum()))
    return q


def run_ptxas_audit() -> dict[str, Any]:
    import torch  # noqa: PLC0415

    cuda_home = detect_nvidia_cuda_home(getattr(torch.version, "cuda", None))
    if cuda_home is None:
        raise RuntimeError("CUDA toolkit not found for ptxas audit")
    nvcc = cuda_home / "bin" / "nvcc"
    ver_out = subprocess.check_output([str(nvcc), "--version"], text=True)
    m_ver = re.search(r"release\s+(\d+\.\d+)", ver_out)
    cuda_ver = m_ver.group(1) if m_ver else "unknown"
    archs = (
        ("sm_80", "sm_86", "sm_89", "sm_120")
        if int(cuda_ver.split(".")[0]) >= 13
        else ("sm_80", "sm_86", "sm_89")
    )
    torch_inc = Path(torch.__file__).resolve().parent / "include"
    csrc = csrc_escape_int3_dir()

    report: dict[str, Any] = {"cuda_toolkit": cuda_ver, "archs": {}}
    for sm in archs:
        arch_num = sm.removeprefix("sm_")
        with tempfile.TemporaryDirectory() as td:
            out_o = Path(td) / f"escape_int3_{sm}.o"
            cmd = [
                str(nvcc),
                "-c",
                str(csrc / "escape_int3_cuda.cu"),
                "-o",
                str(out_o),
                "-O3",
                "-std=c++20",
                f"-gencode=arch=compute_{arch_num},code={sm}",
                "--expt-relaxed-constexpr",
                "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                "-Xptxas=-v",
                f"-I{csrc}",
                f"-I{cuda_home / 'include'}",
                f"-I{torch_inc}",
                f"-I{torch_inc / 'torch' / 'csrc' / 'api' / 'include'}",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            out = res.stderr + res.stdout
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", out)
            regs = [int(x) for x in re.findall(r"Used (\d+) registers", out)]
            max_store = max((int(s) for s, _ in spills), default=0)
            max_load = max((int(ld) for _, ld in spills), default=0)
            report["archs"][sm] = {
                "kernels_audited": len(regs),
                "min_regs": min(regs) if regs else 0,
                "max_regs": max(regs) if regs else 0,
                "max_spill_store_bytes": max_store,
                "max_spill_load_bytes": max_load,
                "zero_spill_pass": (max_store == 0 and max_load == 0 and len(regs) > 0),
            }
            print(
                f"[ptxas {sm}] kernels={len(regs)} regs=[{min(regs)}..{max(regs)}] "
                f"max_spill={max_store}B/{max_load}B -> "
                f"{'PASS' if max_store == 0 and max_load == 0 else 'FAIL'}",
                flush=True,
            )
    return report


def run_microbenchmark(
    *,
    device_str: str = "cuda:0",
    warmup: int = 20,
    iters: int = 100,
    l2_flush_mb: int = 64,
) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    dev = torch.device(device_str)
    load_escape_int6_extension()
    load_escape_int3_extension()

    cap = torch.cuda.get_device_capability(dev)
    l2_buf = (
        torch.empty((l2_flush_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
        if l2_flush_mb > 0
        else None
    )

    rows_out: list[dict[str, Any]] = []
    for shape_idx, (n_rows, k_cols, label) in enumerate(MICROBENCH_SHAPES):
        print(f"\n=== Shape {n_rows}x{k_cols} ({label}) ===", flush=True)
        torch.manual_seed(100 + shape_idx)
        row_scale = (
            torch.rand(n_rows, dtype=torch.float32, device=dev) * 0.02 + 0.005
        ).contiguous()
        w_bf16 = torch.randn(n_rows, k_cols, dtype=torch.bfloat16, device=dev).contiguous()
        bf16_bytes = n_rows * k_cols * 2

        q_gold = _sample_v2_calibrated_grid(n_rows, k_cols, target_bpw=4.95, seed=1000 + shape_idx)
        w_gold = pack_escape_int7_v2_for_gpu(
            torch.from_numpy(q_gold), row_scale, k_group=256, device=dev
        )
        q_silver = _sample_v2_calibrated_grid(
            n_rows, k_cols, target_bpw=4.40, seed=2000 + shape_idx
        )
        w_silver = pack_escape_int7_v2_for_gpu(
            torch.from_numpy(q_silver), row_scale, k_group=256, device=dev
        )
        q_b365 = _sample_bronze_calibrated_grid(
            n_rows, k_cols, target_bpw=3.65, k_group=256, seed=3000 + shape_idx
        )
        w_b365 = pack_escape_int3_for_gpu(q_b365, row_scale, k_group=256, device=dev)

        q_b380 = _sample_bronze_calibrated_grid(
            n_rows, k_cols, target_bpw=3.80, k_group=256, seed=4000 + shape_idx
        )
        w_b380 = pack_escape_int3_for_gpu(q_b380, row_scale, k_group=256, device=dev)

        w_b365_k64 = None
        w_b380_k64 = None
        if k_cols % 256 != 0 and k_cols % 64 == 0:
            q_b365_k64 = _sample_bronze_calibrated_grid(
                n_rows, k_cols, target_bpw=3.65, k_group=64, seed=5000 + shape_idx
            )
            w_b365_k64 = pack_escape_int3_for_gpu(q_b365_k64, row_scale, k_group=64, device=dev)
            q_b380_k64 = _sample_bronze_calibrated_grid(
                n_rows, k_cols, target_bpw=3.80, k_group=64, seed=6000 + shape_idx
            )
            w_b380_k64 = pack_escape_int3_for_gpu(q_b380_k64, row_scale, k_group=64, device=dev)

        for m in MICROBENCH_BATCHES:
            x = torch.randn(m, k_cols, dtype=torch.bfloat16, device=dev).contiguous()
            io_bytes = (m * k_cols + m * n_rows) * 2

            t_cublas = time_cuda_op_us(
                lambda x_=x, w_=w_bf16: F.linear(x_, w_),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            t_gold = time_cuda_op_us(
                lambda x_=x, w_=w_gold: escape_int7_v2_gemm(x_, w_, variant=3),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            t_silver = time_cuda_op_us(
                lambda x_=x, w_=w_silver: escape_int7_v2_gemm(x_, w_, variant=3),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            t_b365 = time_cuda_op_us(
                lambda x_=x, w_=w_b365: escape_int3_gemm(x_, w_),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            t_b380 = time_cuda_op_us(
                lambda x_=x, w_=w_b380: escape_int3_gemm(x_, w_),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )

            def _bw(w_bytes: int, us: float, io_b: int = io_bytes) -> float:
                return (w_bytes + io_b) / (us * 1e-6) / 1e9

            entry: dict[str, Any] = {
                "shape": f"{n_rows}x{k_cols}",
                "label": label,
                "N": n_rows,
                "K": k_cols,
                "M": m,
                "cublas_us": round(t_cublas, 2),
                "cublas_bw_gbs": round(_bw(bf16_bytes, t_cublas), 1),
                "gold_v2": {
                    "bpw": round(w_gold.effective_bpw(), 3),
                    "us": round(t_gold, 2),
                    "bw_gbs": round(_bw(w_gold.total_bytes, t_gold), 1),
                    "speedup_vs_cublas": round(t_cublas / t_gold, 3),
                },
                "silver_v2": {
                    "bpw": round(w_silver.effective_bpw(), 3),
                    "us": round(t_silver, 2),
                    "bw_gbs": round(_bw(w_silver.total_bytes, t_silver), 1),
                    "speedup_vs_cublas": round(t_cublas / t_silver, 3),
                },
                "bronze_365_k256": {
                    "bpw": round(w_b365.effective_bpw(), 3),
                    "us": round(t_b365, 2),
                    "bw_gbs": round(_bw(w_b365.total_bytes, t_b365), 1),
                    "speedup_vs_cublas": round(t_cublas / t_b365, 3),
                    "speedup_vs_gold": round(t_gold / t_b365, 3),
                },
                "bronze_380_k256": {
                    "bpw": round(w_b380.effective_bpw(), 3),
                    "us": round(t_b380, 2),
                    "bw_gbs": round(_bw(w_b380.total_bytes, t_b380), 1),
                    "speedup_vs_cublas": round(t_cublas / t_b380, 3),
                    "speedup_vs_gold": round(t_gold / t_b380, 3),
                },
            }

            k64_msg = ""
            if w_b365_k64 is not None and w_b380_k64 is not None:
                t_b365_k64 = time_cuda_op_us(
                    lambda x_=x, w_=w_b365_k64: escape_int3_gemm(x_, w_),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_buf,
                )
                t_b380_k64 = time_cuda_op_us(
                    lambda x_=x, w_=w_b380_k64: escape_int3_gemm(x_, w_),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_buf,
                )
                entry["bronze_365_k64"] = {
                    "bpw": round(w_b365_k64.effective_bpw(), 3),
                    "us": round(t_b365_k64, 2),
                    "bw_gbs": round(_bw(w_b365_k64.total_bytes, t_b365_k64), 1),
                    "speedup_vs_cublas": round(t_cublas / t_b365_k64, 3),
                    "speedup_vs_gold": round(t_gold / t_b365_k64, 3),
                }
                entry["bronze_380_k64"] = {
                    "bpw": round(w_b380_k64.effective_bpw(), 3),
                    "us": round(t_b380_k64, 2),
                    "bw_gbs": round(_bw(w_b380_k64.total_bytes, t_b380_k64), 1),
                    "speedup_vs_cublas": round(t_cublas / t_b380_k64, 3),
                    "speedup_vs_gold": round(t_gold / t_b380_k64, 3),
                }
                k64_msg = (
                    f" | Bronze-k64({w_b365_k64.effective_bpw():.2f}): "
                    f"{t_b365_k64:.1f}us ({t_cublas / t_b365_k64:.2f}x)"
                )

            g_bpw = w_gold.effective_bpw()
            s_bpw = w_silver.effective_bpw()
            b365_bpw = w_b365.effective_bpw()
            b380_bpw = w_b380.effective_bpw()
            b365_bw = _bw(w_b365.total_bytes, t_b365)
            print(
                f"  M={m:3d} | cuBLAS: {t_cublas:6.1f}us | "
                f"Gold({g_bpw:.2f}): {t_gold:6.1f}us ({t_cublas / t_gold:.2f}x) | "
                f"Silver({s_bpw:.2f}): {t_silver:6.1f}us ({t_cublas / t_silver:.2f}x) | "
                f"Bronze365({b365_bpw:.2f}): {t_b365:6.1f}us ({t_cublas / t_b365:.2f}x, "
                f"{b365_bw:.0f} GB/s) | "
                f"Bronze380({b380_bpw:.2f}): {t_b380:6.1f}us ({t_cublas / t_b380:.2f}x)"
                f"{k64_msg}",
                flush=True,
            )
            rows_out.append(entry)

        torch.cuda.empty_cache()

    return {
        "sm": f"sm_{cap[0]}{cap[1]}",
        "warmup": warmup,
        "iters": iters,
        "l2_flush_mb": l2_flush_mb,
        "entries": rows_out,
    }


# ---------------------------------------------------------------------------
# Part 2: Fast GPU SINQ + Bronze B1 Quantizer & Qwen3.5-4B End-to-End Evaluator
# ---------------------------------------------------------------------------


def _sinq_normalize_gpu(w_f32: Any, *, num_iters: int = 8) -> tuple[Any, Any, Any]:
    """GPU float32 SINQ diagonal variance balancing matching bitloom_packer.transforms.sinq."""
    import torch  # noqa: PLC0415

    n_rows, k_cols = w_f32.shape
    row_s = torch.ones((n_rows,), dtype=torch.float32, device=w_f32.device)
    col_s = torch.ones((k_cols,), dtype=torch.float32, device=w_f32.device)
    work = w_f32
    eps = 1e-8
    for _ in range(num_iters):
        c_std = torch.std(work, dim=0, unbiased=False).clamp_min(eps)
        col_s = col_s * c_std
        work = work / c_std.unsqueeze(0)
        r_std = torch.std(work, dim=1, unbiased=False).clamp_min(eps)
        row_s = row_s * r_std
        work = work / r_std.unsqueeze(1)
    # Normalize col_scales geometric mean to 1 for numerical stability
    log_mean = torch.log(col_s.clamp_min(eps)).mean()
    g_scale = torch.exp(log_mean)
    col_s = col_s / g_scale
    row_s = row_s * g_scale
    return work, row_s, col_s


def _quantize_bronze_b1_gpu(
    w_bf16: Any,
    *,
    target_bpw: float,
    k_group: int = 256,
    sinq_iters: int = 8,
) -> tuple[Any, dict[str, float]]:
    """Quantize a BF16 2D weight matrix to Bronze `escape_int3` B1 at exact target_bpw on GPU."""
    import torch  # noqa: PLC0415

    dev = w_bf16.device
    n_rows, k_cols = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    w_f32 = w_bf16.to(dtype=torch.float32)
    work, row_s, col_s = _sinq_normalize_gpu(w_f32, num_iters=sinq_iters)
    abs_work = work.abs()
    row_max = abs_work.max(dim=1).values
    sorted_abs, _ = torch.sort(abs_work, dim=1)

    grid = torch.tensor(
        [0, 1, 2, 3, *ESCAPE_INT3_B1_TAIL_POS_LUT32], dtype=torch.float32, device=dev
    )
    mids = 0.5 * (grid[:-1] + grid[1:])
    mode_max = torch.tensor([7.0, 11.0, 22.0, 88.0], dtype=torch.float32, device=dev)
    q_max = 88.0
    m_in = 3.0

    num_kb = (k_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    pad_cols = num_kb * k_group - k_cols
    main_bytes = num_blocks * (k_group // 32) * 12
    num_pages = (num_blocks // ESCAPE_INT3_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = n_rows * 4 + k_cols * 2  # row_scale fp32 + input_scale bf16

    def _eval_er(er: float) -> tuple[float, Any, Any]:
        step_min = row_max / q_max
        if er <= 0.0:
            step = row_max / (m_in + 0.4999)
        else:
            q_idx = min(k_cols - 1, max(0, int(round((1.0 - er) * (k_cols - 1)))))
            thresh = sorted_abs[:, q_idx]
            step = thresh / (m_in + 0.5)
        step = torch.maximum(step, step_min).clamp_min(1e-12)
        scaled = work / step.unsqueeze(1)
        idx = torch.bucketize(scaled.abs(), mids, right=True)
        mag = grid[idx]
        q_f32 = torch.where(scaled < 0.0, -mag, mag)

        abs_q = mag
        if pad_cols > 0:
            abs_q_pad = torch.nn.functional.pad(abs_q, (0, pad_cols), value=0.0)
        else:
            abs_q_pad = abs_q
        blks = abs_q_pad.reshape(num_blocks, k_group)
        esc_m = blks > 3.5
        e_cnt = esc_m.sum(dim=1, dtype=torch.int32)
        b_max = torch.where(esc_m, blks, torch.zeros_like(blks)).max(dim=1).values
        m_idx = torch.bucketize(b_max, mode_max, right=False).clamp(0, 3)
        w_bits = m_idx + 3
        b_bytes = torch.where(e_cnt > 0, (e_cnt * w_bits + 7) // 8, torch.zeros_like(e_cnt))
        tail_logical = int(b_bytes.sum().item())
        tail_phys = padded_varstream_byte_len(tail_logical)
        phys_bpw = ((main_bytes + tail_phys + offset_bytes + scale_bytes) * 8.0) / (n_rows * k_cols)
        return phys_bpw, q_f32, step

    lo_er, hi_er = 0.0, 0.42
    best_bpw, best_q, best_step = _eval_er(0.16)
    if best_bpw < target_bpw:
        lo_er = 0.16
    else:
        hi_er = 0.16
    for _ in range(7):
        mid_er = 0.5 * (lo_er + hi_er)
        bpw, q_f32, step = _eval_er(mid_er)
        if abs(bpw - target_bpw) < abs(best_bpw - target_bpw):
            best_bpw, best_q, best_step = bpw, q_f32, step
        if abs(bpw - target_bpw) < 0.004:
            break
        if bpw < target_bpw:
            lo_er = mid_er
        else:
            hi_er = mid_er

    # 1-step closed-form L2 row-scale refinement (matches Gate 1 Silver/Bronze spec)
    s0 = (row_s * best_step).to(dtype=torch.float32)
    cs_bf16 = col_s.to(dtype=torch.bfloat16)
    cs_eff = cs_bf16.to(dtype=torch.float32)
    q_cs = best_q * cs_eff.unsqueeze(0)
    num = (w_f32 * q_cs).sum(dim=1)
    den = (q_cs * q_cs).sum(dim=1)
    s_opt = torch.where(den > 1e-24, num / den.clamp_min(1e-24), s0)
    # Keep strictly non-inferior vs s0
    d0 = ((w_f32 - s0.unsqueeze(1) * q_cs) ** 2).sum(dim=1)
    d1 = ((w_f32 - s_opt.unsqueeze(1) * q_cs) ** 2).sum(dim=1)
    valid = torch.isfinite(s_opt) & (s_opt > 0.0) & (d1 < d0)
    s_final = torch.where(valid, s_opt, s0).to(dtype=torch.float32)

    err_energy = float(torch.where(valid, d1, d0).sum(dtype=torch.float64).item())
    sig_energy = float((w_f32 * w_f32).sum(dtype=torch.float64).item())
    sqnr = 10.0 * math.log10(sig_energy / err_energy) if err_energy > 0.0 else float("inf")

    q_int_np = best_q.to(dtype=torch.int32).cpu().numpy()
    gw = pack_escape_int3_for_gpu(
        q_int_np,
        s_final,
        k_group=k_group,
        input_scale=cs_bf16,
        device=dev,
    )
    stats = {
        "sig_energy": sig_energy,
        "err_energy": err_energy,
        "sqnr_db": sqnr,
        "packed_bytes": float(gw.total_bytes),
        "bpw": gw.effective_bpw(),
        "params": float(n_rows * k_cols),
    }
    return gw, stats


def run_qwen35_4b_bronze_eval(
    *,
    bf16_dir: Path,
    teacher_cache: Path,
    target_bpws: list[float],
    device_str: str = "cuda:0",
) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    from bench_v2_matrix_accuracy import (  # noqa: PLC0415
        DEFAULT_CORPUS_JSON,
        _detect_layer_prefix,
        _LazyShardReader,
        _score_hiddens_exact,
    )
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415
    from transformers.masking_utils import create_causal_mask  # noqa: PLC0415

    load_escape_int3_extension()
    dev = torch.device(device_str)
    corpus_path = _REPO_ROOT / DEFAULT_CORPUS_JSON
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    samples = list(corpus_data["samples"]) if isinstance(corpus_data, dict) else list(corpus_data)

    from eval.gate1_ppl_kl import encode_text_with_bos  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    token_seqs = [
        torch.tensor([encode_text_with_bos(tok, s["text"], max_length=1024)], dtype=torch.long)
        for s in samples
    ]

    cache_obj = torch.load(str(teacher_cache), map_location="cpu", weights_only=False)
    if isinstance(cache_obj, dict):
        teacher_hiddens = cache_obj.get("teacher_h", cache_obj.get("hiddens"))
        cached_w_teacher = cache_obj.get("w_teacher")
        base_bf16_ppl = float(cache_obj.get("bf16_ppl", 4.4543))
    else:
        teacher_hiddens = cache_obj
        cached_w_teacher = None
        base_bf16_ppl = 4.4543

    hf_cfg = AutoConfig.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    tcfg._attn_implementation = "sdpa"

    class _BronzeLinear(torch.nn.Module):
        def __init__(self, gw: Any, bias: Any | None) -> None:
            super().__init__()
            self.gw = gw
            self.bias = bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = escape_int3_gemm(x, self.gw)
            if self.bias is not None:
                out = out + self.bias
            return out

    results: list[dict[str, Any]] = []
    for target_bpw in target_bpws:
        t0 = time.perf_counter()
        print(
            f"\n=== Qwen3.5-4B Real-GPU Bronze Eval (target={target_bpw:.2f} bpw) ===",
            flush=True,
        )
        reader = _LazyShardReader(bf16_dir, device="cpu")
        layers_prefix, model_prefix = _detect_layer_prefix(reader)
        total_sig = 0.0
        total_err = 0.0
        total_dense_bytes = 0
        total_dense_params = 0
        quantized_linears = 0

        try:
            with torch.no_grad():
                with torch.device("meta"):
                    meta_text = AutoModel.from_config(tcfg, trust_remote_code=True)

                emb_w = reader.get(f"{model_prefix}embed_tokens.weight").to(
                    device=dev, dtype=torch.bfloat16
                )
                hidden_list = [
                    torch.nn.functional.embedding(ids.to(dev), emb_w) for ids in token_seqs
                ]
                del emb_w
                torch.cuda.empty_cache()

                rotary_cls = type(meta_text.rotary_emb)
                try:
                    rotary = rotary_cls(config=tcfg, device=dev)
                except TypeError:
                    rotary = rotary_cls(config=tcfg).to(dev)
                layer_types = list(
                    getattr(tcfg, "layer_types", ["full_attention"] * tcfg.num_hidden_layers)
                )
                unique_ltypes = set(layer_types)

                seq_meta = []
                for h in hidden_list:
                    pos_ids = torch.arange(h.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
                    masks = {
                        "full_attention": create_causal_mask(
                            config=tcfg,
                            inputs_embeds=h,
                            attention_mask=None,
                            past_key_values=None,
                            position_ids=pos_ids,
                        )
                    }
                    pos_embs = {}
                    for lt in unique_ltypes:
                        try:
                            pos_embs[lt] = rotary(h, pos_ids, lt)
                        except TypeError:
                            pos_embs[lt] = rotary(h, pos_ids)
                    seq_meta.append((pos_ids, masks, pos_embs))

                num_layers = int(tcfg.num_hidden_layers)
                for layer_idx in range(num_layers):
                    layer = meta_text.layers[layer_idx]
                    layer.to_empty(device=dev)
                    layer.to(dtype=torch.bfloat16)
                    layer.eval()
                    lpref = f"{layers_prefix}{layer_idx}."
                    sd = {
                        k[len(lpref) :]: reader.get(k).to(device=dev, dtype=torch.bfloat16)
                        for k in reader.keys_with_prefix(lpref)
                    }
                    layer.load_state_dict(sd, strict=False)
                    del sd

                    # Replace every 2D nn.Linear (K >= 256) with real fused escape_int3_gemm!
                    to_replace: list[tuple[torch.nn.Module, str, torch.nn.Linear]] = []
                    for mod_name, mod in layer.named_modules():
                        if isinstance(mod, torch.nn.Linear) and mod.in_features >= 256:
                            parent_name, _, attr = mod_name.rpartition(".")
                            parent = layer.get_submodule(parent_name) if parent_name else layer
                            to_replace.append((parent, attr, mod))

                    for parent, attr, lin in to_replace:
                        gw, st = _quantize_bronze_b1_gpu(
                            lin.weight.data, target_bpw=target_bpw, k_group=256, sinq_iters=8
                        )
                        total_sig += st["sig_energy"]
                        total_err += st["err_energy"]
                        total_dense_bytes += int(st["packed_bytes"])
                        total_dense_params += int(st["params"])
                        quantized_linears += 1
                        bias_t = lin.bias.data.detach().clone() if lin.bias is not None else None
                        setattr(parent, attr, _BronzeLinear(gw, bias_t))

                    ltype = layer_types[layer_idx]
                    for s_idx, h in enumerate(hidden_list):
                        pos_ids, masks, pos_embs = seq_meta[s_idx]
                        attn_mask = masks.get(ltype, masks["full_attention"])
                        out = layer(
                            h,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            position_embeddings=pos_embs[ltype],
                            past_key_values=None,
                        )
                        hidden_list[s_idx] = out[0] if isinstance(out, tuple) else out

                    meta_text.layers[layer_idx] = torch.nn.Identity()
                    del layer
                    gc.collect()
                    torch.cuda.empty_cache()

                norm = meta_text.norm
                norm.to_empty(device=dev)
                norm.to(dtype=torch.bfloat16)
                norm_w = reader.get(f"{model_prefix}norm.weight").to(
                    device=dev, dtype=torch.bfloat16
                )
                norm.load_state_dict({"weight": norm_w}, strict=False)
                student_hiddens = [norm(h).squeeze(0).detach().cpu() for h in hidden_list]
        finally:
            reader.close()
            gc.collect()
            torch.cuda.empty_cache()

        metrics = _score_hiddens_exact(
            "bronze",  # non-bf16 so student_hiddens are scored against teacher with 0-ULP lm_head
            student_hiddens,
            teacher_hiddens,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=bf16_dir,
            device_str=device_str,
            cached_w_teacher=cached_w_teacher,
        )
        dense_bpw = (total_dense_bytes * 8.0) / total_dense_params
        dense_sqnr = 10.0 * math.log10(total_sig / total_err) if total_err > 0.0 else float("inf")
        total_gpu_bytes = QWEN35_4B_FIXED_NON_BACKBONE_BYTES + total_dense_bytes
        total_gpu_gib = total_gpu_bytes / float(1024**3)
        elapsed = time.perf_counter() - t0

        res_item = {
            "target_bpw": target_bpw,
            "actual_dense_bpw": round(dense_bpw, 4),
            "quantized_linears": quantized_linears,
            "dense_params": total_dense_params,
            "dense_packed_bytes": total_dense_bytes,
            "gpu_resident_gib": round(total_gpu_gib, 3),
            "dense_weighted_sqnr_db": round(dense_sqnr, 3),
            "ppl": round(float(metrics["ppl"]), 4),
            "delta_ppl_vs_bf16": round(float(metrics["ppl"]) - base_bf16_ppl, 4),
            "kl_mean": round(float(metrics["kl_mean"]), 4),
            "kl_p95": round(float(metrics["kl_p95"]), 4),
            "top1_match_pct": round(float(metrics["top1_match_pct"]), 2),
            "elapsed_sec": round(elapsed, 1),
        }
        print(
            f"  [Bronze {target_bpw:.2f}] actual_bpw={dense_bpw:.3f} | "
            f"VRAM={total_gpu_gib:.3f} GiB | SQNR={dense_sqnr:.2f} dB | "
            f"PPL={res_item['ppl']:.4f} (dPPL={res_item['delta_ppl_vs_bf16']:+.4f}) | "
            f"KL={res_item['kl_mean']:.4f} | Top-1={res_item['top1_match_pct']:.2f}% "
            f"({elapsed:.1f}s)",
            flush=True,
        )
        results.append(res_item)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="BitLoom Bronze (escape_int3) Gate 2 benchmark")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--l2-flush-mb", type=int, default=64)
    parser.add_argument("--skip-ptxas", action="store_true")
    parser.add_argument("--skip-microbench", action="store_true")
    parser.add_argument("--qwen35-4b", action="store_true")
    parser.add_argument("--bf16-dir", type=Path, default=None)
    parser.add_argument("--teacher-cache", type=Path, default=None)
    parser.add_argument("--bronze-bpws", type=float, nargs="+", default=[3.65, 3.80])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if not args.skip_ptxas:
        out["ptxas_audit"] = run_ptxas_audit()
    if not args.skip_microbench:
        out["microbench"] = run_microbenchmark(
            device_str=args.device,
            warmup=args.warmup,
            iters=args.iters,
            l2_flush_mb=args.l2_flush_mb,
        )
    if args.qwen35_4b:
        if args.bf16_dir is None or args.teacher_cache is None:
            raise ValueError("--qwen35-4b requires --bf16-dir and --teacher-cache")
        out["qwen35_4b"] = run_qwen35_4b_bronze_eval(
            bf16_dir=args.bf16_dir,
            teacher_cache=args.teacher_cache,
            target_bpws=list(args.bronze_bpws),
            device_str=args.device,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
