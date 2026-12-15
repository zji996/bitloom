"""Calibration-free escape_int6/7 encoder & dequantizer (Gate 1/2 reference)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bitloom_core.bitpack import (
    ESCAPE_INT7_POS_LUT32,
    VALID_ESCAPE_VALUE_BITS,
    EscapeInt6BlockPack,
    pack_escape_int6_matrix,
    unpack_escape_int6_matrix,
)
from bitloom_core.schema import VALID_K_GROUPS

from bitloom_packer.encoders.rd_waterfill import quantize_escape_rd_waterfill_numpy
from bitloom_packer.transforms.sinq import sinq_normalize

_NONNEG_INT7_ESC6_GRID = np.array((0, 1, 2, 3, 4, 5, 6, 7, *ESCAPE_INT7_POS_LUT32), dtype=np.int32)
_NONNEG_INT7_ESC6_MIDS = (0.5 * (_NONNEG_INT7_ESC6_GRID[:-1] + _NONNEG_INT7_ESC6_GRID[1:])).astype(
    np.float32
)


def quantize_to_escape_grid_numpy(
    scaled: np.ndarray,
    *,
    logical_bits: int,
    escape_value_bits: int = 8,
) -> np.ndarray:
    """Quantize pre-scaled float32 weights ``work / step`` onto the target escape_int6/7 grid."""
    if logical_bits == 7 and escape_value_bits == 6:
        idx = np.searchsorted(_NONNEG_INT7_ESC6_MIDS, np.abs(scaled), side="right")
        mag = _NONNEG_INT7_ESC6_GRID[idx]
        return np.where(scaled < 0.0, -mag, mag).astype(np.int32)
    q_max = (1 << (logical_bits - 1)) - 1
    return np.clip(np.rint(scaled), -q_max, q_max).astype(np.int32)


@dataclass(frozen=True)
class EscapeInt6Encoded:
    """Encoded escape_int6 tensor with exact packed bitstreams and reconstruction scales."""

    pack: EscapeInt6BlockPack
    row_scales: np.ndarray
    col_scales: np.ndarray
    step_sizes: np.ndarray
    sqnr_db: float
    effective_bpw_esc8: float
    effective_bpw_esc6: float
    sinq_used: bool


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    signal = float(np.mean(ref.astype(np.float64) ** 2))
    noise = float(np.mean((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if noise <= 0.0:
        return float("inf")
    if signal <= 0.0:
        return 0.0
    return 10.0 * float(np.log10(signal / noise))


def quantize_escape_int6(
    weight: np.ndarray,
    *,
    logical_bits: int = 6,
    escape_target: float = 0.15,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    escape_value_bits: int = 8,
    rd_waterfill: bool = True,
) -> EscapeInt6Encoded:
    """Quantize a 2D weight matrix into 1D K-block escape_int6/7 with target escape rate.

    When ``rd_waterfill=True`` (default, W064 zero-format-change upgrade), uses 17-candidate
    non-clipping lower-convex-hull water-filling under total escape budget
    ``floor(escape_target * N * K)`` followed by strictly non-inferior closed-form optimal
    row scales ``s_i*``. Set ``rd_waterfill=False`` for legacy per-row uniform quantile steps.
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"quantize_escape_int6 expects a 2D matrix, got shape {w.shape}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    q_max = (
        120 if (logical_bits == 7 and escape_value_bits == 6) else ((1 << (logical_bits - 1)) - 1)
    )
    if use_sinq:
        sinq = sinq_normalize(w, num_iters=sinq_iters)
        work = sinq.normalized
        row_scales = sinq.row_scales
        col_scales = sinq.col_scales
    else:
        work = w
        row_scales = np.ones(w.shape[0], dtype=np.float32)
        col_scales = np.ones(w.shape[1], dtype=np.float32)

    if rd_waterfill:
        q, fused_row_scale = quantize_escape_rd_waterfill_numpy(
            w,
            col_scales,
            logical_bits=logical_bits,
            escape_target=escape_target,
            escape_value_bits=escape_value_bits,
        )
        safe_rs = np.where(np.abs(row_scales) > 1e-12, row_scales, 1.0)
        step_sizes = np.where(
            np.abs(row_scales) > 1e-12, fused_row_scale / safe_rs, fused_row_scale
        ).astype(np.float32)
    else:
        abs_w = np.abs(work)
        row_max = np.max(abs_w, axis=1)
        # Minimum step size that prevents clipping at q_max.
        min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)

        if escape_target > 0.0:
            # |w / Delta| >= 7.5 triggers escape (|round| >= 8).
            quantile_val = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
            target_step = np.where(quantile_val > 0, quantile_val / 7.5, min_step).astype(
                np.float32
            )
            step_sizes = np.maximum(target_step, min_step)
        else:
            step_sizes = np.maximum(row_max / 7.0, 1e-8).astype(np.float32)

        q = quantize_to_escape_grid_numpy(
            work / step_sizes[:, None],
            logical_bits=logical_bits,
            escape_value_bits=escape_value_bits,
        )
    pack = pack_escape_int6_matrix(
        q.tolist(),
        k_group=k_group,
        logical_bits=logical_bits,
        escape_value_bits=escape_value_bits,
    )

    recon = ((q.astype(np.float32) * step_sizes[:, None]) * row_scales[:, None]) * col_scales[
        None, :
    ]
    sqnr = _sqnr_db(w, recon)

    return EscapeInt6Encoded(
        pack=pack,
        row_scales=row_scales,
        col_scales=col_scales,
        step_sizes=step_sizes,
        sqnr_db=sqnr,
        effective_bpw_esc8=pack.effective_bpw(escape_value_bits=8),
        effective_bpw_esc6=pack.effective_bpw(escape_value_bits=6),
        sinq_used=use_sinq,
    )


def dequantize_escape_int6(encoded: EscapeInt6Encoded) -> np.ndarray:
    """Unpack the exact bitstream and dequantize back to float32."""
    q = np.asarray(unpack_escape_int6_matrix(encoded.pack), dtype=np.float32)
    scaled = q * encoded.step_sizes[:, None]
    return (scaled * encoded.row_scales[:, None]) * encoded.col_scales[None, :]
