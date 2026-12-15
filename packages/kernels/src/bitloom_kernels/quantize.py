"""Single source of truth for PyTorch SINQ, linear-quantile `escape_int6/7`, and online packing.

All `torch` imports are deferred inside function bodies so importing this module in the
pure-CPU workspace gate never imports PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32, VALID_ESCAPE_VALUE_BITS
from bitloom_core.schema import VALID_K_GROUPS

from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight, pack_escape_int6_for_gpu

_NONNEG_INT7_ESC6_GRID_TUPLE: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, *ESCAPE_INT7_POS_LUT32)
_NONNEG_INT7_ESC6_MIDS_TUPLE: tuple[float, ...] = tuple(
    0.5 * (_NONNEG_INT7_ESC6_GRID_TUPLE[i] + _NONNEG_INT7_ESC6_GRID_TUPLE[i + 1])
    for i in range(len(_NONNEG_INT7_ESC6_GRID_TUPLE) - 1)
)
_AUTO_RECENTER_SCALE_BOUND = 1e6
_EXTREME_F32_MAG = 1e18

if TYPE_CHECKING:
    import torch


class SinqResultTorch(NamedTuple):
    """PyTorch SINQ normalization outputs: ``W ≈ diag(row_scales) @ normalized @ diag(col_scales)``.

    Supports both attribute access (``res.normalized``, ``res.row_scales``, ``res.col_scales``)
    and 3-tuple unpacking (``work, row_scales, col_scales = sinq_normalize_torch(...)``).
    """

    normalized: Any
    row_scales: Any
    col_scales: Any


@dataclass(frozen=True)
class FakeQuantStats:
    """Per-tensor fake quantization distortion and physical rate statistics."""

    sqnr_db: float
    effective_bpw_esc8: float
    effective_bpw_esc6: float
    escape_rate: float
    clipped_fraction: float
    numel: int


@dataclass(frozen=True)
class FakeQuantResultTorch:
    """PyTorch fake-quantized 2D tensor and its rate-distortion statistics."""

    reconstructed: Any
    stats: FakeQuantStats


def compute_escape_meta_bpw(
    rows: int,
    cols: int,
    *,
    tile_m: int = 64,
    tile_k: int = 64,
) -> float:
    """Compute per-element metadata bit overhead for escape_int6 tiles and row scales."""
    numel = rows * cols
    if numel <= 0:
        return 0.0
    num_tiles = ((rows + tile_m - 1) // tile_m) * ((cols + tile_k - 1) // tile_k)
    return ((num_tiles + 1) * 32 + rows * 16) / float(numel)


def compute_sqnr_db_torch(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    *,
    max_chunk_elements: int = 1 << 21,
) -> float:
    """Compute float64-accumulated SQNR in dB on the tensor's device with bounded memory."""
    import torch

    rows, cols = reference.shape
    numel = rows * cols
    if numel == 0:
        return 0.0
    chunk_rows = max(1, max_chunk_elements // max(cols, 1))
    sig_sum = 0.0
    err_sum = 0.0
    with torch.no_grad():
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            ref64 = reference[start:end].to(dtype=torch.float64)
            q64 = quantized[start:end].to(dtype=torch.float64)
            sig_sum += float((ref64 * ref64).sum().item())
            diff = ref64 - q64
            err_sum += float((diff * diff).sum().item())
    sig = sig_sum / float(numel)
    err = err_sum / float(numel)
    if err <= 0.0:
        return float("inf")
    if sig <= 0.0:
        return 0.0
    return 10.0 * float(math.log10(sig / err))


def rowwise_quantile_torch(
    abs_w: torch.Tensor,
    q: float,
    *,
    max_chunk_elements: int = 1 << 23,
) -> torch.Tensor:
    """Compute row-wise linear-interpolation quantile safely under PyTorch's 2^24 element limit.

    Matches NumPy ``np.quantile(abs_w, q, axis=1, method='linear')`` across both normal chunked
    ``torch.quantile`` execution and the extreme single-row fallback.
    """
    import torch

    rows, cols = abs_w.shape
    if rows == 0:
        return torch.empty(0, dtype=abs_w.dtype, device=abs_w.device)
    if cols == 0:
        return torch.zeros(rows, dtype=abs_w.dtype, device=abs_w.device)

    w_q = abs_w if abs_w.dtype in (torch.float32, torch.float64) else abs_w.to(dtype=torch.float32)

    if cols <= max_chunk_elements:
        chunk_rows = max(1, max_chunk_elements // max(cols, 1))
        if chunk_rows >= rows:
            return torch.quantile(w_q, q, dim=1)
        chunks = [
            torch.quantile(w_q[start : min(start + chunk_rows, rows)], q, dim=1)
            for start in range(0, rows, chunk_rows)
        ]
        return torch.cat(chunks, dim=0)

    # Extreme fallback when a single row exceeds max_chunk_elements: exact linear interpolation.
    sorted_vals, _ = torch.sort(w_q, dim=1)
    pos = q * float(cols - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    if lo == hi:
        return sorted_vals[:, lo]
    return sorted_vals[:, lo] * (1.0 - frac) + sorted_vals[:, hi] * frac


def _compute_axis_stat_and_rms_torch(
    cur: torch.Tensor,
    *,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float64-accumulated ``(std, rms)`` along ``dim`` matching CPU ``sinq.py``."""
    import torch

    max_abs = float(cur.abs().amax().item())
    use_f64_sq = max_abs > _EXTREME_F32_MAG or (0.0 < max_abs < (1.0 / _EXTREME_F32_MAG))
    mean64 = cur.mean(dim=dim, dtype=torch.float64)
    if use_f64_sq:
        diff64 = cur.to(dtype=torch.float64) - mean64.unsqueeze(dim)
        stat64 = diff64.square().mean(dim=dim).sqrt()
    else:
        diff32 = cur - mean64.to(dtype=torch.float32).unsqueeze(dim)
        diff32.square_()
        stat64 = diff32.mean(dim=dim, dtype=torch.float64).sqrt()
    rms64 = torch.hypot(stat64, mean64)
    return stat64, rms64


def _divide_axis_inplace_torch(
    cur: torch.Tensor,
    scale64: torch.Tensor,
    *,
    dim: int,
) -> None:
    import torch

    max_s = float(scale64.amax().item())
    min_s = float(scale64.amin().item())
    if min_s >= (1.0 / _EXTREME_F32_MAG) and max_s <= _EXTREME_F32_MAG:
        cur.div_(scale64.to(dtype=torch.float32).unsqueeze(dim))
    else:
        cur.copy_((cur.to(dtype=torch.float64) / scale64.unsqueeze(dim)).to(dtype=torch.float32))


def _sinq_normalize_torch_with_iters(
    weight: torch.Tensor,
    *,
    num_iters: int = 8,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
    tol: float = 0.0,
    min_iters: int = 2,
    recenter_scales: bool | Literal["auto", "always", "never"] = "auto",
) -> tuple[SinqResultTorch, int]:
    """Run W082-aligned PyTorch SINQ normalization and return ``(result, actual_iters)``."""
    import torch

    if weight.ndim != 2:
        raise ValueError(
            f"sinq_normalize_torch expects a 2D tensor, got shape {tuple(weight.shape)}"
        )
    if num_iters <= 0:
        raise ValueError("num_iters must be positive")
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps must be a finite positive float, got {eps}")
    if not (math.isfinite(rel_eps) and rel_eps >= 0.0):
        raise ValueError(f"rel_eps must be a finite non-negative float, got {rel_eps}")
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"tol must be a finite non-negative float, got {tol}")
    if min_iters <= 0:
        raise ValueError(f"min_iters must be positive, got {min_iters}")
    if not isinstance(recenter_scales, bool) and recenter_scales not in (
        "auto",
        "always",
        "never",
    ):
        raise ValueError(
            f"recenter_scales must be bool or 'auto'/'always'/'never', got {recenter_scales!r}"
        )

    with torch.no_grad():
        cur = weight.detach().to(dtype=torch.float32).clone()
        rows, cols = cur.shape
        device = cur.device
        if rows == 0 or cols == 0:
            return (
                SinqResultTorch(
                    normalized=cur,
                    row_scales=torch.ones((rows,), dtype=torch.float32, device=device),
                    col_scales=torch.ones((cols,), dtype=torch.float32, device=device),
                ),
                0,
            )
        if not bool(torch.isfinite(cur).all().item()):
            raise ValueError(
                "sinq_normalize_torch expects all weight elements to be finite (no NaN/Inf)"
            )

        row_scales64 = torch.ones((rows,), dtype=torch.float64, device=device)
        col_scales64 = torch.ones((cols,), dtype=torch.float64, device=device)
        active_rows = torch.zeros((rows,), dtype=torch.bool, device=device)
        active_cols = torch.zeros((cols,), dtype=torch.bool, device=device)
        ones_r64 = torch.ones_like(row_scales64)
        ones_c64 = torch.ones_like(col_scales64)

        actual_iters = 0
        consecutive_converged = 0
        for it in range(1, num_iters + 1):
            r_stat64, r_rms64 = _compute_axis_stat_and_rms_torch(cur, dim=1)
            active_rows |= r_rms64 > eps
            r_smin = torch.clamp(r_rms64 * rel_eps, min=eps)
            r_scale64 = torch.where(r_rms64 > eps, torch.maximum(r_stat64, r_smin), ones_r64)
            _divide_axis_inplace_torch(cur, r_scale64, dim=1)
            row_scales64.mul_(r_scale64)

            c_stat64, c_rms64 = _compute_axis_stat_and_rms_torch(cur, dim=0)
            active_cols |= c_rms64 > eps
            c_smin = torch.clamp(c_rms64 * rel_eps, min=eps)
            c_scale64 = torch.where(c_rms64 > eps, torch.maximum(c_stat64, c_smin), ones_c64)
            _divide_axis_inplace_torch(cur, c_scale64, dim=0)
            col_scales64.mul_(c_scale64)

            actual_iters = it
            if tol > 0.0:
                row_delta = float(torch.log(r_scale64).abs().amax().item())
                col_delta = float(torch.log(c_scale64).abs().amax().item())
                if max(row_delta, col_delta) < tol:
                    consecutive_converged += 1
                else:
                    consecutive_converged = 0
                if it >= min_iters and consecutive_converged >= 2:
                    break

        if not bool(torch.isfinite(cur).all().item()):
            raise ValueError("non-finite normalized weights produced during sinq_normalize_torch")
        if not (
            bool(torch.isfinite(row_scales64).all().item())
            and bool(torch.isfinite(col_scales64).all().item())
        ):
            raise ValueError("non-finite cumulative SINQ scales encountered during normalization")
        if bool((row_scales64 <= 0.0).any().item()) or bool((col_scales64 <= 0.0).any().item()):
            raise ValueError("non-positive cumulative SINQ scales encountered during normalization")

        has_active_r = bool(active_rows.any().item())
        has_active_c = bool(active_cols.any().item())
        do_recenter = False
        if recenter_scales is True or recenter_scales == "always":
            do_recenter = True
        elif recenter_scales == "auto" and has_active_r and has_active_c:
            act_r = row_scales64[active_rows]
            act_c = col_scales64[active_cols]
            max_sc = max(float(act_r.amax().item()), float(act_c.amax().item()))
            min_sc = min(float(act_r.amin().item()), float(act_c.amin().item()))
            if max_sc > _AUTO_RECENTER_SCALE_BOUND or min_sc < (1.0 / _AUTO_RECENTER_SCALE_BOUND):
                do_recenter = True

        if do_recenter and has_active_r and has_active_c:
            mean_log_r = float(torch.log(row_scales64[active_rows]).mean().item())
            mean_log_c = float(torch.log(col_scales64[active_cols]).mean().item())
            a = math.exp(0.5 * (mean_log_c - mean_log_r))
            row_scales64 = torch.where(active_rows, row_scales64 * a, ones_r64)
            col_scales64 = torch.where(active_cols, col_scales64 / a, ones_c64)

        row_scales = row_scales64.to(dtype=torch.float32)
        col_scales = col_scales64.to(dtype=torch.float32)
        if not (
            bool(torch.isfinite(row_scales).all().item())
            and bool(torch.isfinite(col_scales).all().item())
        ):
            raise ValueError(
                "cumulative SINQ scales overflowed float32 even after gauge re-centering"
            )
        if bool((row_scales <= 0.0).any().item()) or bool((col_scales <= 0.0).any().item()):
            raise ValueError(
                "cumulative SINQ scales underflowed float32 even after gauge re-centering"
            )

    return (
        SinqResultTorch(normalized=cur, row_scales=row_scales, col_scales=col_scales),
        actual_iters,
    )


def sinq_normalize_torch(
    weight: torch.Tensor,
    *,
    num_iters: int = 8,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
    tol: float = 0.0,
    min_iters: int = 2,
    recenter_scales: bool | Literal["auto", "always", "never"] = "auto",
) -> SinqResultTorch:
    """Vectorized PyTorch SINQ dual-axis normalization matching ``bitloom_packer.transforms.sinq``.

    Enforces the W082 near-constant channel floor ``s_min = max(eps, rel_eps * rms)``,
    optional consecutive log-scale early stopping (``|log(scale)| < tol``, ``min_iters=2``,
    ``consecutive_converged >= 2``), and automatic geometric-mean gauge re-centering.
    """
    res, _ = _sinq_normalize_torch_with_iters(
        weight,
        num_iters=num_iters,
        eps=eps,
        rel_eps=rel_eps,
        tol=tol,
        min_iters=min_iters,
        recenter_scales=recenter_scales,
    )
    return res


def compute_escape_step_sizes_torch(
    abs_w: torch.Tensor,
    q_max: int,
    escape_target: float,
    *,
    max_chunk_elements: int = 1 << 23,
) -> torch.Tensor:
    """Compute per-row ``escape_int6/7`` step sizes via linear-interpolated quantiles.

    Matches ``bitloom_packer.encoders.escape_int6`` and ``bitloom_packer.analyzers.entropy``
    without hitting PyTorch's 2^24 ``torch.quantile`` element cap.
    """
    import torch

    if abs_w.ndim != 2:
        raise ValueError(
            f"compute_escape_step_sizes_torch expects a 2D tensor, got shape {tuple(abs_w.shape)}"
        )
    if q_max <= 0:
        raise ValueError(f"q_max must be positive, got {q_max}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    with torch.no_grad():
        w_abs = abs_w if abs_w.dtype == torch.float32 else abs_w.to(dtype=torch.float32)
        rows, cols = w_abs.shape
        device = w_abs.device
        if rows == 0:
            return torch.empty((0,), dtype=torch.float32, device=device)
        if cols == 0:
            return torch.ones((rows,), dtype=torch.float32, device=device)

        row_max = w_abs.amax(dim=1)
        ones_r = torch.ones((rows,), dtype=torch.float32, device=device)
        min_step = torch.where(row_max > 0, row_max / float(q_max), ones_r)

        if escape_target > 0.0:
            q_val = rowwise_quantile_torch(
                w_abs, 1.0 - escape_target, max_chunk_elements=max_chunk_elements
            ).to(dtype=torch.float32)
            target_step = torch.where(q_val > 0, q_val / 7.5, min_step)
            return torch.maximum(target_step, min_step)
        return torch.clamp(row_max / 7.0, min=1e-8)


def _quantize_to_escape_grid_torch(
    scaled: torch.Tensor,
    *,
    logical_bits: int,
    escape_value_bits: int,
) -> tuple[torch.Tensor, float]:
    import torch

    if logical_bits == 7 and escape_value_bits == 6:
        clipped_frac = (
            float((scaled.abs() > 120.0).to(dtype=torch.float64).mean().item())
            if scaled.numel() > 0
            else 0.0
        )
        mids = torch.tensor(_NONNEG_INT7_ESC6_MIDS_TUPLE, dtype=torch.float32, device=scaled.device)
        grid = torch.tensor(_NONNEG_INT7_ESC6_GRID_TUPLE, dtype=torch.float32, device=scaled.device)
        idx = torch.bucketize(scaled.abs(), mids, right=True)
        mag = grid[idx]
        q = torch.where(scaled < 0.0, -mag, mag)
        return q, clipped_frac

    q_max = (1 << (logical_bits - 1)) - 1
    raw_q = torch.round(scaled)
    clipped_frac = (
        float((raw_q.abs() > q_max).to(dtype=torch.float64).mean().item())
        if scaled.numel() > 0
        else 0.0
    )
    q = torch.clamp(raw_q, -float(q_max), float(q_max))
    return q, clipped_frac


def fake_quant_escape_int6_torch(
    weight: torch.Tensor,
    *,
    logical_bits: int = 6,
    escape_target: float = 0.15,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    tile_m: int = 64,
    tile_k: int = 64,
    eps: float = 1e-6,
    escape_value_bits: int = 8,
) -> FakeQuantResultTorch:
    """GPU-vectorized PyTorch fake quantization for ``escape_int6/7`` (+ optional SINQ)."""
    import torch

    if weight.ndim != 2:
        raise ValueError(
            f"fake_quant_escape_int6_torch expects a 2D tensor, got shape {tuple(weight.shape)}"
        )
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    with torch.no_grad():
        w = weight.detach().to(dtype=torch.float32)
        rows, cols = w.shape
        device = w.device
        q_max = (
            120
            if (logical_bits == 7 and escape_value_bits == 6)
            else ((1 << (logical_bits - 1)) - 1)
        )

        if use_sinq:
            work, row_scales, col_scales = sinq_normalize_torch(w, num_iters=sinq_iters, eps=eps)
        else:
            work = w
            row_scales = torch.ones((rows,), dtype=torch.float32, device=device)
            col_scales = torch.ones((cols,), dtype=torch.float32, device=device)

        step = compute_escape_step_sizes_torch(work.abs(), q_max, escape_target)
        q, clipped_frac = _quantize_to_escape_grid_torch(
            work / step[:, None],
            logical_bits=logical_bits,
            escape_value_bits=escape_value_bits,
        )
        esc_rate = (
            float((q.abs() >= 8.0).to(dtype=torch.float64).mean().item()) if q.numel() > 0 else 0.0
        )

        recon = ((q * step[:, None]) * row_scales[:, None]) * col_scales[None, :]
        sqnr = compute_sqnr_db_torch(w, recon)
        meta_bpw = compute_escape_meta_bpw(rows, cols, tile_m=tile_m, tile_k=tile_k)

    stats = FakeQuantStats(
        sqnr_db=sqnr,
        effective_bpw_esc8=4.0 + 8.0 * esc_rate + meta_bpw,
        effective_bpw_esc6=4.0 + 6.0 * esc_rate + meta_bpw,
        escape_rate=esc_rate,
        clipped_fraction=clipped_frac,
        numel=rows * cols,
    )
    return FakeQuantResultTorch(reconstructed=recon, stats=stats)


def online_pack_escape_int6(
    weight: torch.Tensor,
    *,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    eps: float = 1e-6,
    escape_value_bits: int = 8,
) -> tuple[EscapeInt6GpuWeight, torch.Tensor | None]:
    """Online SINQ + ``escape_int6/7`` quantization directly into GPU cache-line layout."""
    import torch

    if weight.ndim != 2:
        raise ValueError(
            f"online_pack_escape_int6 expects a 2D weight, got shape {tuple(weight.shape)}"
        )
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    with torch.no_grad():
        n_rows, k_cols = int(weight.shape[0]), int(weight.shape[1])
        device = weight.device
        q_max = (
            120
            if (logical_bits == 7 and escape_value_bits == 6)
            else ((1 << (logical_bits - 1)) - 1)
        )

        if n_rows == 0 or k_cols == 0:
            empty_q = torch.empty((n_rows, k_cols), dtype=torch.int8, device=device)
            empty_s = torch.ones((n_rows,), dtype=torch.float32, device=device)
            packed = pack_escape_int6_for_gpu(
                empty_q,
                empty_s,
                logical_bits=logical_bits,
                k_group=k_group,
                escape_value_bits=escape_value_bits,
            )
            return packed, None

        if use_sinq:
            work, row_scales, col_scales = sinq_normalize_torch(
                weight, num_iters=sinq_iters, eps=eps
            )
        else:
            work = weight.detach().to(dtype=torch.float32)
            row_scales = torch.ones((n_rows,), dtype=torch.float32, device=device)
            col_scales = None

        step_sizes = compute_escape_step_sizes_torch(work.abs(), q_max, escape_target)
        q_f32, _ = _quantize_to_escape_grid_torch(
            work / step_sizes.unsqueeze(1),
            logical_bits=logical_bits,
            escape_value_bits=escape_value_bits,
        )
        q_int = q_f32.to(torch.int8)
        fused_row_scale = (row_scales * step_sizes).to(torch.float32)
        packed = pack_escape_int6_for_gpu(
            q_int,
            fused_row_scale,
            logical_bits=logical_bits,
            k_group=k_group,
            escape_value_bits=escape_value_bits,
        )

        input_scale: torch.Tensor | None = None
        if col_scales is not None:
            if not bool(torch.allclose(col_scales, torch.ones_like(col_scales), atol=1e-6)):
                input_scale = col_scales.to(device=device, dtype=torch.bfloat16).contiguous()

    return packed, input_scale


__all__ = [
    "FakeQuantResultTorch",
    "FakeQuantStats",
    "SinqResultTorch",
    "compute_escape_meta_bpw",
    "compute_escape_step_sizes_torch",
    "compute_sqnr_db_torch",
    "fake_quant_escape_int6_torch",
    "online_pack_escape_int6",
    "rowwise_quantile_torch",
    "sinq_normalize_torch",
]
