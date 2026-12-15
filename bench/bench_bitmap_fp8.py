#!/usr/bin/env python3
"""Microbenchmark suite for BitLoom SM86 fused ``bitmap_fp8 (FP8 E4M3 + Top-3 exp bitmap)`` kernels.

Measures:
1. Median GPU latency, speedup vs cuBLAS BF16 (``F.linear``), effective HBM bandwidth (GB/s and %
   of 760 GB/s RTX 3080 peak), TFLOPS, SQNR (dB), Top-3 4-bit exponent coverage, and physical
   bits-per-weight (~7.38 bpw = 2.17x vs BF16) across LLM & Video DiT shapes (``4096x4096``,
   ``2816x2816``, ``5120x5120``) at ``B = 1, 4, 8, 64, 256``.
2. Real ``Qwen3.5-4B`` ``full_attention`` weights compression telemetry across all 32 modules
   (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``) + kernel latency/speedup vs cuBLAS BF16.
3. Single-tensor flat-arena ``pin_memory() -> to(device, non_blocking=True)`` PCIe offload.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from bitloom_kernels.bitmap_fp8 import (  # noqa: E402
    BitmapFp8GpuWeight,
    pack_bitmap_fp8_for_gpu,
    unpack_bitmap_fp8_from_gpu,
)
from bitloom_kernels.ops import bitmap_fp8_gemm, ensure_bitmap_fp8_ops_registered  # noqa: E402

DEFAULT_SHAPES: list[tuple[int, int, str]] = [
    (4096, 4096, "LLM / DiT 4K linear"),
    (2816, 2816, "Gemma 4 / DiT 2.8K linear"),
    (5120, 5120, "Video DiT 14B 5.1K linear"),
]

DEFAULT_BATCHES: list[int] = [1, 4, 8, 64, 256]
DEFAULT_QWEN35_4B_DIR = Path(os.environ.get("BITLOOM_MODEL_DIR", "/models")) / "Qwen" / "Qwen3.5-4B"


@dataclass
class BitmapFp8BenchEntry:
    shape: str
    shape_label: str
    n_rows: int
    k_cols: int
    batch: int
    physical_bpw: float
    top3_coverage_pct: float
    sqnr_db: float
    compression_vs_bf16: float
    savings_vs_fp8_g128_pct: float
    packed_mb: float
    bf16_mb: float
    bitloom_us: float
    cublas_us: float
    speedup: float
    bitloom_bw_gbs: float
    bitloom_bw_pct: float
    cublas_bw_gbs: float
    cublas_bw_pct: float
    bitloom_tflops: float
    cublas_tflops: float
    max_ulp: int


@dataclass
class RealProjectionSummary:
    projection: str
    modules: int
    total_params: int
    shape: str
    avg_sqnr_db: float
    min_sqnr_db: float
    max_sqnr_db: float
    top3_coverage_pct: float
    escape_rate_pct: float
    physical_bpw: float
    compression_vs_bf16: float
    savings_vs_fp8_g128_pct: float


def compute_sqnr_db_torch(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r = ref.detach().to(torch.float32)
    a = approx.detach().to(torch.float32)
    sig = float(torch.sum(r * r).item())
    err = float(torch.sum((r - a) ** 2).item())
    if err == 0.0:
        return float("inf")
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


def compute_max_ulp_vs_fp32(
    y_bf16: torch.Tensor,
    x_bf16: torch.Tensor,
    w_deq_f32: torch.Tensor,
) -> tuple[int, float]:
    ref_f32 = x_bf16.to(torch.float32) @ w_deq_f32.T
    ref_rn = ref_f32.to(torch.bfloat16)

    y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
    r_bits = ref_rn.contiguous().view(torch.int16).to(torch.int32)
    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)

    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    sig = ref_f32.abs() > (1e-3 * rms)
    max_ulp = int((y_ord - r_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0
    cos = float(
        F.cosine_similarity(
            y_bf16.reshape(-1, y_bf16.shape[-1]).float(),
            ref_f32.reshape(-1, ref_f32.shape[-1]),
            dim=-1,
        )
        .min()
        .item()
    )
    return max_ulp, cos


def time_cuda_op_us(
    fn,
    *,
    warmup: int = 20,
    iters: int = 80,
    l2_flush_buf: torch.Tensor | None = None,
) -> float:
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

    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True)]
    return float(statistics.median(times_us))


def benchmark_weight_matrix(
    w_bf16_orig: torch.Tensor,
    shape_label: str,
    batches: list[int],
    *,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    verify: bool = True,
) -> list[BitmapFp8BenchEntry]:
    n_rows, k_cols = int(w_bf16_orig.shape[0]), int(w_bf16_orig.shape[1])
    packed = pack_bitmap_fp8_for_gpu(w_bf16_orig, k_group=256, per_row_dict=True)
    w_deq_f32 = unpack_bitmap_fp8_from_gpu(packed, dequantize=True, out_dtype=torch.float32)
    w_deq_bf16 = w_deq_f32.to(torch.bfloat16).contiguous()

    sqnr = compute_sqnr_db_torch(w_bf16_orig, w_deq_f32)
    packed_bytes = packed.total_bytes
    bf16_bytes = n_rows * k_cols * 2
    phys_bpw = packed.effective_bpw()
    top3_pct = (1.0 - packed.escape_rate) * 100.0
    comp_ratio = 16.0 / phys_bpw
    raw_fp8_g128_bpw = 8.0 + 16.0 / 128.0  # 8.125 bpw
    savings_vs_fp8 = (1.0 - phys_bpw / raw_fp8_g128_bpw) * 100.0

    entries: list[BitmapFp8BenchEntry] = []
    for b in batches:
        x = torch.randn((b, k_cols), device=device, dtype=torch.bfloat16).contiguous()
        max_ulp = 0
        if verify:
            y_bl = bitmap_fp8_gemm(x, packed)
            max_ulp, cos = compute_max_ulp_vs_fp32(y_bl, x, w_deq_f32)
            if max_ulp > 2 or cos <= 0.99999:
                raise RuntimeError(
                    f"Numerical mismatch on {n_rows}x{k_cols} B={b}: "
                    f"max_ulp={max_ulp}, cos={cos:.8f}"
                )

        bl_us = time_cuda_op_us(
            lambda x=x, p=packed: bitmap_fp8_gemm(x, p),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )
        cu_us = time_cuda_op_us(
            lambda x=x, w=w_deq_bf16: F.linear(x, w),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )

        act_bytes = b * (k_cols + n_rows) * 2
        bl_bw = (packed_bytes + act_bytes) / (bl_us * 1e3)
        cu_bw = (bf16_bytes + act_bytes) / (cu_us * 1e3)
        flops = 2.0 * b * n_rows * k_cols
        bl_tflops = flops / (bl_us * 1e6)
        cu_tflops = flops / (cu_us * 1e6)

        entries.append(
            BitmapFp8BenchEntry(
                shape=f"{n_rows}x{k_cols}",
                shape_label=shape_label,
                n_rows=n_rows,
                k_cols=k_cols,
                batch=b,
                physical_bpw=phys_bpw,
                top3_coverage_pct=top3_pct,
                sqnr_db=sqnr,
                compression_vs_bf16=comp_ratio,
                savings_vs_fp8_g128_pct=savings_vs_fp8,
                packed_mb=packed_bytes / 1e6,
                bf16_mb=bf16_bytes / 1e6,
                bitloom_us=bl_us,
                cublas_us=cu_us,
                speedup=cu_us / bl_us,
                bitloom_bw_gbs=bl_bw,
                bitloom_bw_pct=100.0 * bl_bw / peak_bw_gbs,
                cublas_bw_gbs=cu_bw,
                cublas_bw_pct=100.0 * cu_bw / peak_bw_gbs,
                bitloom_tflops=bl_tflops,
                cublas_tflops=cu_tflops,
                max_ulp=max_ulp,
            )
        )

    del packed, w_deq_f32, w_deq_bf16
    torch.cuda.empty_cache()
    return entries


def benchmark_flat_arena_offload(
    n_rows: int,
    k_cols: int,
    *,
    device: torch.device,
    iters: int = 30,
) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(20261211)
    w = (
        torch.randn((n_rows, k_cols), generator=gen, device=device, dtype=torch.float32) * 0.02
    ).to(torch.bfloat16)
    pk_cpu = pack_bitmap_fp8_for_gpu(w).to("cpu")
    arena_cpu, meta = pk_cpu.to_flat_arena()
    pinned_arena = arena_cpu.pin_memory()
    pinned_bf16 = w.cpu().pin_memory()

    copy_stream = torch.cuda.Stream(device=device)

    def _transfer_arena() -> BitmapFp8GpuWeight:
        with torch.cuda.stream(copy_stream):
            g_arena = pinned_arena.to(device, non_blocking=True)
            return BitmapFp8GpuWeight.from_flat_arena(g_arena, meta)

    def _transfer_bf16() -> torch.Tensor:
        with torch.cuda.stream(copy_stream):
            return pinned_bf16.to(device, non_blocking=True)

    for _ in range(5):
        _transfer_arena()
        _transfer_bf16()
    torch.cuda.synchronize(device)

    s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        s_ev[i].record(copy_stream)
        _transfer_arena()
        e_ev[i].record(copy_stream)
    copy_stream.synchronize()
    arena_ms = statistics.median([s.elapsed_time(e) for s, e in zip(s_ev, e_ev, strict=True)])

    for i in range(iters):
        s_ev[i].record(copy_stream)
        _transfer_bf16()
        e_ev[i].record(copy_stream)
    copy_stream.synchronize()
    bf16_ms = statistics.median([s.elapsed_time(e) for s, e in zip(s_ev, e_ev, strict=True)])

    arena_bytes = int(pinned_arena.numel())
    bf16_bytes = int(pinned_bf16.numel() * 2)
    return {
        "shape": f"{n_rows}x{k_cols}",
        "arena_mb": arena_bytes / 1e6,
        "bf16_mb": bf16_bytes / 1e6,
        "arena_h2d_ms": arena_ms,
        "bf16_h2d_ms": bf16_ms,
        "h2d_speedup": bf16_ms / arena_ms,
        "effective_pcie_gbs": (arena_bytes / (arena_ms * 1e-3)) / 1e9,
    }


def benchmark_qwen35_4b_real_attention(
    model_dir: Path,
    batches: list[int],
    *,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
) -> tuple[list[RealProjectionSummary], list[BitmapFp8BenchEntry]]:
    from safetensors import safe_open  # noqa: PLC0415

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return [], []

    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    attn_keys = sorted(
        k
        for k in weight_map
        if k.startswith("model.language_model.layers.")
        and ".self_attn." in k
        and k.endswith("_proj.weight")
    )
    by_shard: dict[str, list[str]] = {}
    for k in attn_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    # Group per-projection telemetry across all 32 full_attention modules
    proj_records: dict[str, list[dict[str, Any]]] = {}
    sample_weights: dict[str, torch.Tensor] = {}

    for shard_rel, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard_rel), framework="pt", device="cpu") as fh:
            for key in keys:
                proj = key.rsplit(".", 2)[-2]  # q_proj, k_proj, v_proj, o_proj
                w_gpu = fh.get_tensor(key).to(device=device, dtype=torch.bfloat16)
                pk = pack_bitmap_fp8_for_gpu(w_gpu, k_group=256, per_row_dict=True)
                w_deq = unpack_bitmap_fp8_from_gpu(pk, dequantize=True, out_dtype=torch.float32)
                sqnr = compute_sqnr_db_torch(w_gpu, w_deq)
                proj_records.setdefault(proj, []).append(
                    {
                        "shape": f"{int(w_gpu.shape[0])}x{int(w_gpu.shape[1])}",
                        "params": pk.num_elements,
                        "total_bytes": pk.total_bytes,
                        "escapes": pk.num_escapes,
                        "sqnr": sqnr,
                    }
                )
                if ".layers.3.self_attn." in key and proj not in sample_weights:
                    sample_weights[proj] = w_gpu.clone()
                del w_gpu, pk, w_deq

    raw_fp8_g128_bpw = 8.125
    summaries: list[RealProjectionSummary] = []
    all_params = 0
    all_bytes = 0
    all_escapes = 0
    all_sqnrs: list[float] = []

    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        recs = proj_records.get(proj, [])
        if not recs:
            continue
        p_sum = sum(int(r["params"]) for r in recs)
        b_sum = sum(int(r["total_bytes"]) for r in recs)
        e_sum = sum(int(r["escapes"]) for r in recs)
        sqnrs = [float(r["sqnr"]) for r in recs]
        bpw = (b_sum * 8.0) / p_sum
        esc_pct = (e_sum / p_sum) * 100.0
        top3_pct = 100.0 - esc_pct
        summaries.append(
            RealProjectionSummary(
                projection=f"full_attention.{proj}",
                modules=len(recs),
                total_params=p_sum,
                shape=str(recs[0]["shape"]),
                avg_sqnr_db=sum(sqnrs) / len(sqnrs),
                min_sqnr_db=min(sqnrs),
                max_sqnr_db=max(sqnrs),
                top3_coverage_pct=top3_pct,
                escape_rate_pct=esc_pct,
                physical_bpw=bpw,
                compression_vs_bf16=16.0 / bpw,
                savings_vs_fp8_g128_pct=(1.0 - bpw / raw_fp8_g128_bpw) * 100.0,
            )
        )
        all_params += p_sum
        all_bytes += b_sum
        all_escapes += e_sum
        all_sqnrs.extend(sqnrs)

    if all_params > 0:
        tot_bpw = (all_bytes * 8.0) / all_params
        tot_esc_pct = (all_escapes / all_params) * 100.0
        summaries.append(
            RealProjectionSummary(
                projection="full_attention (ALL 32 modules)",
                modules=len(all_sqnrs),
                total_params=all_params,
                shape="mixed",
                avg_sqnr_db=sum(all_sqnrs) / len(all_sqnrs),
                min_sqnr_db=min(all_sqnrs),
                max_sqnr_db=max(all_sqnrs),
                top3_coverage_pct=100.0 - tot_esc_pct,
                escape_rate_pct=tot_esc_pct,
                physical_bpw=tot_bpw,
                compression_vs_bf16=16.0 / tot_bpw,
                savings_vs_fp8_g128_pct=(1.0 - tot_bpw / raw_fp8_g128_bpw) * 100.0,
            )
        )

    speed_entries: list[BitmapFp8BenchEntry] = []
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if proj not in sample_weights:
            continue
        w_sample = sample_weights[proj]
        speed_entries.extend(
            benchmark_weight_matrix(
                w_sample,
                f"Qwen3.5-4B layer3.{proj}",
                batches,
                peak_bw_gbs=peak_bw_gbs,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush_buf=l2_flush_buf,
                verify=True,
            )
        )
    del sample_weights
    torch.cuda.empty_cache()
    return summaries, speed_entries


def format_markdown(
    meta: dict[str, Any],
    synthetic_entries: list[BitmapFp8BenchEntry],
    real_summaries: list[RealProjectionSummary],
    real_speed_entries: list[BitmapFp8BenchEntry],
    offload_stats: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# BitLoom SM86 `bitmap_fp8` Fused Kernel & Qwen3.5-4B / DiT Benchmark Report")
    lines.append("")
    lines.append("## 1. Environment & Format Configuration")
    lines.append("")
    lines.append(
        f"- **GPU**: `{meta['gpu_name']}` (SM `{meta['sm']}`, `{meta['sm_count']}` SMs, "
        f"peak HBM `{meta['peak_bw_gbs']} GB/s`)"
    )
    lines.append(f"- **PyTorch / CUDA**: `{meta['torch_version']}` / CUDA `{meta['cuda_version']}`")
    lines.append(
        "- **Physical Format**: `BitmapFp8BlockPack` (`FormatPrimitive.BITMAP_BF16_FP8`, "
        "`logical_bits=8`, `group_size=128`, `k_group=256`, 0-ULP `float8_e4m3fn` Top-3 4-bit "
        "exponent bitmap + 4-bit packed `sign_mant` & `escape_exps` + BF16 `group_scales`)"
    )
    lines.append(
        f"- **Timing Protocol**: CUDA events median (`warmup={meta['warmup']}`, "
        f"`iters={meta['iters']}`, `flush_l2={meta['flush_l2']}`), verified `max_ulp <= 2` vs "
        "exact FP32 oracle"
    )
    lines.append(f"- **Timestamp**: `{meta['timestamp']}`")
    lines.append("")
    lines.append("## 2. Synthetic LLM & Video DiT Shapes (`bitmap_fp8_gemm` vs `cuBLAS BF16`)")
    lines.append("")
    lines.append(
        "| Shape | Role | B | Phys bpw | Top-3 Cov | SQNR (dB) | Packed / BF16 (MB) | "
        "BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | Peak % | Max ULP |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for e in synthetic_entries:
        lines.append(
            f"| `{e.shape}` | {e.shape_label} | {e.batch} | {e.physical_bpw:.3f} | "
            f"{e.top3_coverage_pct:.2f}% | {e.sqnr_db:.2f} | {e.packed_mb:.2f} / {e.bf16_mb:.2f} | "
            f"{e.bitloom_us:.1f} | {e.cublas_us:.1f} | **{e.speedup:.2f}x** | "
            f"{e.bitloom_bw_gbs:.1f} | {e.bitloom_bw_pct:.1f}% | {e.max_ulp} |"
        )
    lines.append("")

    if real_summaries:
        lines.append(
            "## 3. Real `Qwen3.5-4B` `full_attention` Physical Compression & SQNR (32 Modules)"
        )
        lines.append("")
        lines.append(
            "| Projection | Modules | Shape | Params | Avg SQNR (dB) | Min–Max SQNR | "
            "Top-3 Cov | Phys bpw | vs BF16 | vs FP8 g=128 (8.125 bpw) |"
        )
        lines.append("| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for s in real_summaries:
            lines.append(
                f"| `{s.projection}` | {s.modules} | `{s.shape}` | {s.total_params:,} | "
                f"**{s.avg_sqnr_db:.2f}** | {s.min_sqnr_db:.2f}–{s.max_sqnr_db:.2f} | "
                f"{s.top3_coverage_pct:.2f}% | **{s.physical_bpw:.3f}** | "
                f"{s.compression_vs_bf16:.2f}x | -{s.savings_vs_fp8_g128_pct:.2f}% |"
            )
        lines.append("")

    if real_speed_entries:
        lines.append(
            "## 4. Real `Qwen3.5-4B` `layers.3.self_attn` Kernel Latency "
            "(`bitmap_fp8_gemm` vs `cuBLAS BF16`)"
        )
        lines.append("")
        lines.append(
            "| Projection | Shape | B | Phys bpw | SQNR (dB) | BitLoom (µs) | cuBLAS (µs) | "
            "Speedup | BitLoom BW (GB/s) | cuBLAS BW (GB/s) | Max ULP |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for e in real_speed_entries:
            lines.append(
                f"| {e.shape_label} | `{e.shape}` | {e.batch} | {e.physical_bpw:.3f} | "
                f"{e.sqnr_db:.2f} | {e.bitloom_us:.1f} | {e.cublas_us:.1f} | "
                f"**{e.speedup:.2f}x** | {e.bitloom_bw_gbs:.1f} | {e.cublas_bw_gbs:.1f} | "
                f"{e.max_ulp} |"
            )
        lines.append("")

    lines.append("## 5. Single-Tensor Flat-Arena Async PCIe Offload (`video-shard-studio` Interop)")
    lines.append("")
    lines.append(
        f"- **DiT Layer `{offload_stats['shape']}`**: Flat 128B-aligned arena "
        f"`{offload_stats['arena_mb']:.2f} MB` vs dense BF16 `{offload_stats['bf16_mb']:.2f} MB` "
        f"-> async `to(device, non_blocking=True)` `{offload_stats['arena_h2d_ms']:.3f} ms` vs "
        f"`{offload_stats['bf16_h2d_ms']:.3f} ms` (**{offload_stats['h2d_speedup']:.2f}x** faster "
        f"PCIe offload, `{offload_stats['effective_pcie_gbs']:.2f} GB/s`)."
    )
    lines.append("")
    return "\n".join(lines)


def parse_shapes(raw: str | None) -> list[tuple[int, int, str]]:
    if not raw:
        return DEFAULT_SHAPES
    out: list[tuple[int, int, str]] = []
    label_map = {(n, k): lbl for n, k, lbl in DEFAULT_SHAPES}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n_s, k_s = tok.lower().split("x")
        n, k = int(n_s), int(k_s)
        out.append((n, k, label_map.get((n, k), "custom")))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BitLoom SM86 bitmap_fp8 microbenchmark suite")
    p.add_argument("--device", default="cuda:0", help="Visible CUDA device (default: cuda:0)")
    p.add_argument("--peak-bw-gbs", type=float, default=760.0, help="Peak GPU HBM bandwidth (GB/s)")
    p.add_argument(
        "--shapes",
        default=None,
        help="Comma-separated NxK list (default: 4096x4096,2816x2816,5120x5120)",
    )
    p.add_argument(
        "--batches",
        default=",".join(str(b) for b in DEFAULT_BATCHES),
        help="Comma-separated batch sizes (default: 1,4,8,64,256)",
    )
    p.add_argument(
        "--qwen35-4b-dir",
        type=Path,
        default=DEFAULT_QWEN35_4B_DIR,
        help="Path to local Qwen3.5-4B safetensors directory",
    )
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=80, help="Timed iterations")
    p.add_argument(
        "--flush-l2",
        action="store_true",
        help="Zero a 32MB buffer between iterations to force cold L2",
    )
    p.add_argument("--no-verify", action="store_true", help="Skip ULP/cosine check before timing")
    p.add_argument("--output-json", type=Path, default=None, help="JSON report output path")
    p.add_argument("--output-md", type=Path, default=None, help="Markdown report output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    ensure_bitmap_fp8_ops_registered()

    props = torch.cuda.get_device_properties(device)
    meta: dict[str, Any] = {
        "gpu_name": props.name,
        "sm": f"{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "peak_bw_gbs": args.peak_bw_gbs,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "warmup": args.warmup,
        "iters": args.iters,
        "flush_l2": args.flush_l2,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    l2_flush_buf = (
        torch.empty((8 * 1024 * 1024,), dtype=torch.int32, device=device) if args.flush_l2 else None
    )

    shapes = parse_shapes(args.shapes)
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]

    synthetic_entries: list[BitmapFp8BenchEntry] = []
    for idx, (n_rows, k_cols, label) in enumerate(shapes):
        gen = torch.Generator(device=device).manual_seed(20261211 + idx * 97)
        w = (
            torch.randn((n_rows, k_cols), generator=gen, device=device, dtype=torch.float32) * 0.02
        ).to(torch.bfloat16)
        synthetic_entries.extend(
            benchmark_weight_matrix(
                w,
                label,
                batches,
                peak_bw_gbs=args.peak_bw_gbs,
                warmup=args.warmup,
                iters=args.iters,
                device=device,
                l2_flush_buf=l2_flush_buf,
                verify=not args.no_verify,
            )
        )
        del w
        torch.cuda.empty_cache()

    real_summaries, real_speed_entries = benchmark_qwen35_4b_real_attention(
        args.qwen35_4b_dir,
        batches,
        peak_bw_gbs=args.peak_bw_gbs,
        warmup=args.warmup,
        iters=args.iters,
        device=device,
        l2_flush_buf=l2_flush_buf,
    )

    offload_stats = benchmark_flat_arena_offload(5120, 5120, device=device)

    md_text = format_markdown(
        meta,
        synthetic_entries,
        real_summaries,
        real_speed_entries,
        offload_stats,
    )
    print(md_text)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": meta,
            "synthetic_entries": [asdict(e) for e in synthetic_entries],
            "qwen35_4b_full_attention_compression": [asdict(s) for s in real_summaries],
            "qwen35_4b_layer3_speed_entries": [asdict(e) for e in real_speed_entries],
            "flat_arena_offload": offload_stats,
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
