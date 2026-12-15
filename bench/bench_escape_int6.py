#!/usr/bin/env python3
"""Microbenchmark suite for BitLoom SM86 fused `escape_int6/7 -> BF16` kernels.

Measures latency, speedup vs cuBLAS BF16 (`F.linear`), effective HBM bandwidth
(GB/s and % of peak), physical bits-per-weight (bpw), and in-register `input_scale`
fusion speedup vs unfused `x * input_scale` across:
  - Real LLM shapes (Qwen3.5-4B, 7B/8B MLP & attention projections, 8K×8K)
  - Batch sizes B = 1, 4, 8, 16, 64, 512
  - Escape-rate sensitivity sweep (0%, 10%, 15%, 18%, 22%) on 4096×14336 (B=1, 8)
  - Fused vs unfused `input_scale` (`o_proj` / `down_proj` / `out_proj`) at B = 1, 8, 64
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu
from bitloom_kernels.ops import ensure_escape_int6_ops_registered, escape_int6_gemm

DEFAULT_SHAPES: list[tuple[int, int, str]] = [
    (2560, 9216, "Qwen3.5-4B down/up"),
    (9216, 2560, "Qwen3.5-4B gate/up"),
    (4096, 4096, "8B attn proj"),
    (4096, 14336, "8B MLP down"),
    (14336, 4096, "8B MLP gate/up"),
    (8192, 8192, "70B attn proj"),
]

DEFAULT_BATCHES: list[int] = [1, 4, 8, 16, 64, 512]
DEFAULT_ER_SWEEP: list[float] = [0.0, 0.10, 0.15, 0.18, 0.22]
DEFAULT_ER_BATCHES: list[int] = [1, 8]
DEFAULT_ER_SHAPE: tuple[int, int] = (4096, 14336)
DEFAULT_IS_SHAPES: list[tuple[int, int, str]] = [
    (2560, 9216, "Qwen3.5-4B down_proj"),
    (4096, 4096, "8B o_proj"),
    (4096, 14336, "8B down_proj"),
    (8192, 8192, "70B o_proj"),
]
DEFAULT_IS_BATCHES: list[int] = [1, 8, 64]


@dataclass
class BenchEntry:
    shape: str
    shape_label: str
    n_rows: int
    k_cols: int
    batch: int
    logical_bits: int
    escape_rate_target: float
    escape_rate_actual: float
    physical_bpw: float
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


@dataclass
class InputScaleFusionEntry:
    shape: str
    shape_label: str
    n_rows: int
    k_cols: int
    batch: int
    no_scale_us: float
    unfused_us: float
    fused_us: float
    saved_us: float
    fusion_speedup: float
    overhead_vs_noscale_pct: float
    fused_bw_gbs: float
    fused_bw_pct: float


def make_quantized_weight(
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    logical_bits: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a synthetic quantized INT6/INT7 weight matrix with controlled escape rate."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q_max = (1 << (logical_bits - 1)) - 1

    normal = torch.randint(-7, 8, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8)
    mag = torch.randint(
        8, q_max + 1, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8
    )
    sign = torch.where(
        torch.randint(0, 2, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8) == 0,
        torch.tensor(-1, device=device, dtype=torch.int8),
        torch.tensor(1, device=device, dtype=torch.int8),
    )
    esc_vals = (mag * sign).to(torch.int8)

    if escape_rate <= 0.0:
        q = normal
    elif escape_rate >= 1.0:
        q = esc_vals
    else:
        mask = torch.rand((n_rows, k_cols), generator=gen, device=device) < escape_rate
        q = torch.where(mask, esc_vals, normal)

    scales = (
        torch.rand((n_rows,), generator=gen, device=device, dtype=torch.float32) * 0.04 + 0.01
    ).contiguous()
    return q, scales


def time_cuda_op_us(
    fn,
    *,
    warmup: int = 20,
    iters: int = 100,
    l2_flush_buf: torch.Tensor | None = None,
) -> float:
    """Measure median GPU latency in microseconds using CUDA events."""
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


def benchmark_case(
    n_rows: int,
    k_cols: int,
    shape_label: str,
    batches: list[int],
    *,
    escape_rate: float,
    logical_bits: int,
    k_group: int,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    verify: bool = False,
) -> list[BenchEntry]:
    q, scales = make_quantized_weight(
        n_rows,
        k_cols,
        escape_rate=escape_rate,
        logical_bits=logical_bits,
        seed=1000 + n_rows * 3 + k_cols * 7 + int(escape_rate * 1000),
        device=device,
    )
    packed = pack_escape_int6_for_gpu(q, scales, logical_bits=logical_bits, k_group=k_group)
    w_bf16 = (q.to(torch.float32) * scales.unsqueeze(1)).to(torch.bfloat16).contiguous()

    packed_bytes = packed.total_bytes
    bf16_bytes = n_rows * k_cols * 2
    phys_bpw = packed.effective_bpw()
    actual_er = packed.escape_rate

    entries: list[BenchEntry] = []
    for b in batches:
        x = torch.randn((b, k_cols), device=device, dtype=torch.bfloat16).contiguous()

        if verify:
            y_bl = escape_int6_gemm(x, packed)
            y_ref = F.linear(x.to(torch.float32), w_bf16.to(torch.float32))
            rel_l2 = float(
                (y_bl.to(torch.float32) - y_ref).norm().item() / (y_ref.norm().item() + 1e-8)
            )
            if rel_l2 > 1e-2:
                raise RuntimeError(
                    f"Numerical mismatch on {n_rows}x{k_cols} B={b} "
                    f"er={escape_rate}: rel_l2={rel_l2:.5f}"
                )

        bl_us = time_cuda_op_us(
            lambda x=x, p=packed: escape_int6_gemm(x, p),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )
        cu_us = time_cuda_op_us(
            lambda x=x, w=w_bf16: F.linear(x, w),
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
            BenchEntry(
                shape=f"{n_rows}x{k_cols}",
                shape_label=shape_label,
                n_rows=n_rows,
                k_cols=k_cols,
                batch=b,
                logical_bits=logical_bits,
                escape_rate_target=escape_rate,
                escape_rate_actual=actual_er,
                physical_bpw=phys_bpw,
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
            )
        )

    del q, scales, packed, w_bf16
    torch.cuda.empty_cache()
    return entries


def benchmark_input_scale_fusion(
    n_rows: int,
    k_cols: int,
    shape_label: str,
    batches: list[int],
    *,
    escape_rate: float,
    logical_bits: int,
    k_group: int,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    verify: bool = False,
) -> list[InputScaleFusionEntry]:
    q, scales = make_quantized_weight(
        n_rows,
        k_cols,
        escape_rate=escape_rate,
        logical_bits=logical_bits,
        seed=5000 + n_rows * 5 + k_cols * 11,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(9000 + k_cols)
    is_bf16 = (
        torch.rand((k_cols,), generator=gen, device=device, dtype=torch.bfloat16) * 0.5 + 0.75
    ).contiguous()

    packed_no_is = pack_escape_int6_for_gpu(q, scales, logical_bits=logical_bits, k_group=k_group)
    packed_fused = pack_escape_int6_for_gpu(
        q, scales, logical_bits=logical_bits, k_group=k_group, input_scale=is_bf16
    )
    fused_bytes = packed_fused.total_bytes

    entries: list[InputScaleFusionEntry] = []
    for b in batches:
        x = torch.randn((b, k_cols), device=device, dtype=torch.bfloat16).contiguous()

        if verify:
            y_fused = escape_int6_gemm(x, packed_fused)
            y_unfused = escape_int6_gemm(x * is_bf16, packed_no_is)
            if not torch.equal(y_fused, y_unfused):
                max_diff = float((y_fused.float() - y_unfused.float()).abs().max().item())
                raise RuntimeError(
                    f"Fused vs unfused input_scale mismatch on {n_rows}x{k_cols} B={b}: "
                    f"max_diff={max_diff}"
                )

        no_scale_us = time_cuda_op_us(
            lambda x=x, p=packed_no_is: escape_int6_gemm(x, p),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )
        unfused_us = time_cuda_op_us(
            lambda x=x, s=is_bf16, p=packed_no_is: escape_int6_gemm(x * s, p),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )
        fused_us = time_cuda_op_us(
            lambda x=x, p=packed_fused: escape_int6_gemm(x, p),
            warmup=warmup,
            iters=iters,
            l2_flush_buf=l2_flush_buf,
        )

        act_bytes = b * (k_cols + n_rows) * 2
        fused_bw = (fused_bytes + act_bytes) / (fused_us * 1e3)
        entries.append(
            InputScaleFusionEntry(
                shape=f"{n_rows}x{k_cols}",
                shape_label=shape_label,
                n_rows=n_rows,
                k_cols=k_cols,
                batch=b,
                no_scale_us=no_scale_us,
                unfused_us=unfused_us,
                fused_us=fused_us,
                saved_us=unfused_us - fused_us,
                fusion_speedup=unfused_us / fused_us,
                overhead_vs_noscale_pct=100.0 * (fused_us - no_scale_us) / no_scale_us,
                fused_bw_gbs=fused_bw,
                fused_bw_pct=100.0 * fused_bw / peak_bw_gbs,
            )
        )

    del q, scales, is_bf16, packed_no_is, packed_fused
    torch.cuda.empty_cache()
    return entries


def format_markdown(
    meta: dict[str, object],
    shape_entries: list[BenchEntry],
    er_entries: list[BenchEntry],
    is_entries: list[InputScaleFusionEntry],
) -> str:
    lines: list[str] = []
    lines.append("# BitLoom SM86 `escape_int6/7 -> BF16` Microbenchmark Report")
    lines.append("")
    lines.append(
        f"- **GPU**: `{meta['gpu_name']}` (SM `{meta['sm']}`, peak `{meta['peak_bw_gbs']} GB/s`)"
    )
    lines.append(f"- **PyTorch / CUDA**: `{meta['torch_version']}` / CUDA `{meta['cuda_version']}`")
    lines.append(
        f"- **Config**: `INT{meta['logical_bits']}`, `k_group={meta['k_group']}`, "
        f"`escape_rate={meta['escape_rate']:.0%}`, `warmup={meta['warmup']}`, "
        f"`iters={meta['iters']}`, `flush_l2={meta['flush_l2']}`"
    )
    lines.append(f"- **Timestamp**: `{meta['timestamp']}`")
    lines.append("")

    if shape_entries:
        lines.append("## 1. LLM Shape & Batch Matrix")
        lines.append("")
        lines.append(
            "| Shape | Role | B | Phys bpw | Packed (MB) | BF16 (MB) | "
            "BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | Peak % | cuBLAS BW (GB/s) |"
        )
        lines.append(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for e in shape_entries:
            lines.append(
                f"| `{e.shape}` | {e.shape_label} | {e.batch} | {e.physical_bpw:.2f} | "
                f"{e.packed_mb:.2f} | {e.bf16_mb:.2f} | {e.bitloom_us:.1f} | {e.cublas_us:.1f} | "
                f"**{e.speedup:.2f}×** | {e.bitloom_bw_gbs:.1f} | {e.bitloom_bw_pct:.1f}% | "
                f"{e.cublas_bw_gbs:.1f} |"
            )
        lines.append("")

    if er_entries:
        lines.append("## 2. Escape-Rate Sensitivity Sweep (`4096×14336`)")
        lines.append("")
        lines.append(
            "| Target ER | Actual ER | B | Phys bpw | Packed (MB) | "
            "BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | Peak % |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for e in er_entries:
            lines.append(
                f"| {e.escape_rate_target:.0%} | {e.escape_rate_actual:.2%} | {e.batch} | "
                f"{e.physical_bpw:.2f} | {e.packed_mb:.2f} | {e.bitloom_us:.1f} | "
                f"{e.cublas_us:.1f} | **{e.speedup:.2f}×** | {e.bitloom_bw_gbs:.1f} | "
                f"{e.bitloom_bw_pct:.1f}% |"
            )
        lines.append("")

    if is_entries:
        lines.append("## 3. Fused vs Unfused `input_scale` Comparison (`HAS_INPUT_SCALE`)")
        lines.append("")
        lines.append(
            "| Shape | Role | B | No-Scale (µs) | Unfused `x*s` + GEMM (µs) | "
            "Fused GEMM (µs) | Saved (µs) | Fusion Speedup | Fused BW (GB/s) | Peak % |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for e in is_entries:
            lines.append(
                f"| `{e.shape}` | {e.shape_label} | {e.batch} | {e.no_scale_us:.1f} | "
                f"{e.unfused_us:.1f} | {e.fused_us:.1f} | {e.saved_us:+.1f} | "
                f"**{e.fusion_speedup:.2f}×** | {e.fused_bw_gbs:.1f} | {e.fused_bw_pct:.1f}% |"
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
    p = argparse.ArgumentParser(description="BitLoom SM86 escape_int6/7 microbenchmark suite")
    p.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0)")
    p.add_argument("--logical-bits", type=int, default=7, choices=[6, 7], help="Logical bit width")
    p.add_argument("--k-group", type=int, default=256, choices=[128, 256], help="K group size")
    p.add_argument("--escape-rate", type=float, default=0.18, help="Main matrix escape rate")
    p.add_argument("--peak-bw-gbs", type=float, default=760.0, help="Peak GPU HBM bandwidth (GB/s)")
    p.add_argument(
        "--shapes",
        default=None,
        help="Comma-separated NxK list, e.g. 4096x14336,14336x4096",
    )
    p.add_argument(
        "--batches",
        default=",".join(str(b) for b in DEFAULT_BATCHES),
        help="Comma-separated batch sizes",
    )
    p.add_argument(
        "--skip-er-sweep",
        action="store_true",
        help="Skip escape-rate sensitivity sweep",
    )
    p.add_argument(
        "--skip-input-scale-bench",
        action="store_true",
        help="Skip fused vs unfused input_scale comparison",
    )
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=100, help="Timed iterations")
    p.add_argument(
        "--flush-l2",
        action="store_true",
        help="Zero a 32MB buffer between iterations to guarantee cold L2",
    )
    p.add_argument("--verify", action="store_true", help="Verify rel_l2 accuracy on every case")
    p.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")
    p.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    ensure_escape_int6_ops_registered()

    props = torch.cuda.get_device_properties(device)
    meta: dict[str, object] = {
        "gpu_name": props.name,
        "sm": f"{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "peak_bw_gbs": args.peak_bw_gbs,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "logical_bits": args.logical_bits,
        "k_group": args.k_group,
        "escape_rate": args.escape_rate,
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

    shape_entries: list[BenchEntry] = []
    for n_rows, k_cols, label in shapes:
        shape_entries.extend(
            benchmark_case(
                n_rows,
                k_cols,
                label,
                batches,
                escape_rate=args.escape_rate,
                logical_bits=args.logical_bits,
                k_group=args.k_group,
                peak_bw_gbs=args.peak_bw_gbs,
                warmup=args.warmup,
                iters=args.iters,
                device=device,
                l2_flush_buf=l2_flush_buf,
                verify=args.verify,
            )
        )

    er_entries: list[BenchEntry] = []
    if not args.skip_er_sweep:
        er_n, er_k = DEFAULT_ER_SHAPE
        for er in DEFAULT_ER_SWEEP:
            er_entries.extend(
                benchmark_case(
                    er_n,
                    er_k,
                    "ER sweep",
                    DEFAULT_ER_BATCHES,
                    escape_rate=er,
                    logical_bits=args.logical_bits,
                    k_group=args.k_group,
                    peak_bw_gbs=args.peak_bw_gbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    l2_flush_buf=l2_flush_buf,
                    verify=args.verify,
                )
            )

    is_entries: list[InputScaleFusionEntry] = []
    if not args.skip_input_scale_bench:
        is_shapes = DEFAULT_IS_SHAPES if args.shapes is None else shapes
        for n_rows, k_cols, label in is_shapes:
            is_entries.extend(
                benchmark_input_scale_fusion(
                    n_rows,
                    k_cols,
                    label,
                    DEFAULT_IS_BATCHES,
                    escape_rate=args.escape_rate,
                    logical_bits=args.logical_bits,
                    k_group=args.k_group,
                    peak_bw_gbs=args.peak_bw_gbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    device=device,
                    l2_flush_buf=l2_flush_buf,
                    verify=args.verify,
                )
            )

    md_text = format_markdown(meta, shape_entries, er_entries, is_entries)
    print(md_text)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text + "\n", encoding="utf-8")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": meta,
            "shapes": [asdict(e) for e in shape_entries],
            "escape_rate_sweep": [asdict(e) for e in er_entries],
            "input_scale_fusion": [asdict(e) for e in is_entries],
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
