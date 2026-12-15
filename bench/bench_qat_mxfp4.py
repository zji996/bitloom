#!/usr/bin/env python3
"""Microbenchmark suite for BitLoom SM86 fused `qat_mxfp4 (E2M1+UE8M0) -> BF16` kernels.

Measures median GPU latency, speedup vs cuBLAS BF16 (`F.linear`), effective HBM bandwidth
(GB/s and % of 760 GB/s RTX 3080 peak), effective TFLOPS, and physical bits-per-weight
(4.25 bpw = 3.765x compression vs BF16) across LLM shapes (`4096x14336`, `14336x4096`,
`8192x8192`) and batch sizes (`B = 1, 8, 64`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from bitloom_kernels.ops import ensure_qat_mxfp4_ops_registered, qat_mxfp4_gemm  # noqa: E402
from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: E402
    QatMxfp4GpuWeight,
    dequantize_qat_mxfp4_to_bf16,
    pack_qat_mxfp4_for_gpu,
)

DEFAULT_SHAPES: list[tuple[int, int, str]] = [
    (4096, 14336, "8B MLP down_proj"),
    (14336, 4096, "8B MLP gate/up_proj"),
    (8192, 8192, "70B/QAT attn/MLP"),
]

DEFAULT_BATCHES: list[int] = [1, 8, 64]


@dataclass
class Mxfp4BenchEntry:
    shape: str
    shape_label: str
    n_rows: int
    k_cols: int
    batch: int
    physical_bpw: float
    compression_vs_bf16: float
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


def make_mxfp4_weight(
    n_rows: int,
    k_cols: int,
    *,
    seed: int,
    device: torch.device,
) -> QatMxfp4GpuWeight:
    """Generate a synthetic QAT MXFP4 weight matrix with realistic E2M1 + UE8M0 codes."""
    gen = torch.Generator(device=device).manual_seed(seed)
    packed_x2 = torch.randint(
        0, 256, (n_rows, k_cols // 2), generator=gen, device=device, dtype=torch.int32
    ).to(torch.uint8)
    ue8m0 = torch.randint(
        118, 129, (n_rows, k_cols // 32), generator=gen, device=device, dtype=torch.int32
    ).to(torch.uint8)
    return pack_qat_mxfp4_for_gpu(packed_x2, ue8m0)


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


def benchmark_shape(
    n_rows: int,
    k_cols: int,
    shape_label: str,
    batches: list[int],
    *,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    verify: bool = True,
) -> list[Mxfp4BenchEntry]:
    packed = make_mxfp4_weight(
        n_rows,
        k_cols,
        seed=2026 + n_rows * 3 + k_cols * 7,
        device=device,
    )
    w_bf16 = dequantize_qat_mxfp4_to_bf16(packed)

    packed_bytes = packed.total_bytes
    bf16_bytes = n_rows * k_cols * 2
    phys_bpw = packed.effective_bpw()
    comp_ratio = 16.0 / phys_bpw

    entries: list[Mxfp4BenchEntry] = []
    for b in batches:
        x = torch.randn((b, k_cols), device=device, dtype=torch.bfloat16).contiguous()

        if verify:
            y_bl = qat_mxfp4_gemm(x, packed)
            y_cu = F.linear(x, w_bf16)
            cos = float(
                F.cosine_similarity(
                    y_bl.float().reshape(1, -1), y_cu.float().reshape(1, -1), dim=-1
                ).item()
            )
            if cos <= 0.99999:
                raise RuntimeError(
                    f"Numerical mismatch on {n_rows}x{k_cols} B={b}: cosine_similarity={cos:.8f}"
                )

        bl_us = time_cuda_op_us(
            lambda x=x, p=packed: qat_mxfp4_gemm(x, p),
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
            Mxfp4BenchEntry(
                shape=f"{n_rows}x{k_cols}",
                shape_label=shape_label,
                n_rows=n_rows,
                k_cols=k_cols,
                batch=b,
                physical_bpw=phys_bpw,
                compression_vs_bf16=comp_ratio,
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

    del packed, w_bf16
    torch.cuda.empty_cache()
    return entries


def format_markdown(meta: dict[str, object], entries: list[Mxfp4BenchEntry]) -> str:
    lines: list[str] = []
    lines.append("# BitLoom SM86 `qat_mxfp4 (E2M1+UE8M0) -> BF16` Microbenchmark Report")
    lines.append("")
    lines.append(
        f"- **GPU**: `{meta['gpu_name']}` (SM `{meta['sm']}`, peak `{meta['peak_bw_gbs']} GB/s`)"
    )
    lines.append(f"- **PyTorch / CUDA**: `{meta['torch_version']}` / CUDA `{meta['cuda_version']}`")
    lines.append(
        f"- **Format**: OCP MXFP4 (`E2M1` + `group_32` `UE8M0`, `4.25 bpw`, `3.765x` vs BF16), "
        f"`warmup={meta['warmup']}`, `iters={meta['iters']}`, `flush_l2={meta['flush_l2']}`"
    )
    lines.append(f"- **Timestamp**: `{meta['timestamp']}`")
    lines.append("")
    lines.append(
        "| Shape | Role | B | Phys bpw | Packed (MB) | BF16 (MB) | "
        "BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | Peak % | cuBLAS BW (GB/s) |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for e in entries:
        lines.append(
            f"| `{e.shape}` | {e.shape_label} | {e.batch} | {e.physical_bpw:.2f} | "
            f"{e.packed_mb:.2f} | {e.bf16_mb:.2f} | {e.bitloom_us:.1f} | {e.cublas_us:.1f} | "
            f"**{e.speedup:.2f}x** | {e.bitloom_bw_gbs:.1f} | {e.bitloom_bw_pct:.1f}% | "
            f"{e.cublas_bw_gbs:.1f} |"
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
    p = argparse.ArgumentParser(description="BitLoom SM86 qat_mxfp4 microbenchmark suite")
    p.add_argument("--device", default="cuda:0", help="Visible CUDA device (default: cuda:0)")
    p.add_argument("--peak-bw-gbs", type=float, default=760.0, help="Peak GPU HBM bandwidth (GB/s)")
    p.add_argument(
        "--shapes",
        default=None,
        help="Comma-separated NxK list, e.g. 4096x14336,14336x4096,8192x8192",
    )
    p.add_argument(
        "--batches",
        default=",".join(str(b) for b in DEFAULT_BATCHES),
        help="Comma-separated batch sizes (default: 1,8,64)",
    )
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=100, help="Timed iterations")
    p.add_argument(
        "--flush-l2",
        action="store_true",
        help="Zero a 32MB buffer between iterations to guarantee cold L2",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip cosine similarity check before timing",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")
    p.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    ensure_qat_mxfp4_ops_registered()

    props = torch.cuda.get_device_properties(device)
    meta: dict[str, object] = {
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

    entries: list[Mxfp4BenchEntry] = []
    for n_rows, k_cols, label in shapes:
        entries.extend(
            benchmark_shape(
                n_rows,
                k_cols,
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

    md_text = format_markdown(meta, entries)
    print(md_text)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text + "\n", encoding="utf-8")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": meta,
            "entries": [asdict(e) for e in entries],
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
