"""SINQ: Sinkhorn-Normalized dual-axis variance balancing (calibration-free).

Balances row and column standard deviations purely from the weight matrix without
any calibration dataset and without orthogonal Hadamard rotation, preserving
heavy-tail low-entropy structure for escape_int6 compression.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np

from bitloom_packer.safetensors_io import round_f32_to_bf16

ScaleMode = Literal["std", "rms", "winsorized_rms"]
VALID_SCALE_MODES: frozenset[str] = frozenset({"std", "rms", "winsorized_rms"})
_AUTO_RECENTER_SCALE_BOUND = 1e6
_EXTREME_F32_MAG = 1e18

# Activations/paths across which positive diagonal column scaling s > 0 commutes:
#   f(s * h) == s * f(h)
# - "linear" / "identity": pure linear path (e.g., direct linear-to-linear projection)
# - "gated_linear": multiplicative linear branch in SwiGLU/GEGLU (up_proj -> down_proj,
#   where silu(gate_proj(x)) * (s * up_proj(x)) == s * (silu(gate_proj(x)) * up_proj(x)))
# - "relu" / "leaky_relu": positively homogeneous of degree 1 (requires s > 0)
HOMOGENEOUS_ACTIVATIONS: frozenset[str] = frozenset(
    {"linear", "identity", "gated_linear", "relu", "leaky_relu"}
)


@dataclass(frozen=True)
class SinqResult:
    """Sinkhorn dual-axis normalization: W ≈ diag(row_scales) @ normalized @ diag(col_scales)."""

    normalized: np.ndarray
    row_scales: np.ndarray
    col_scales: np.ndarray
    imbalance_before: float
    imbalance_after: float
    iterations: int
    actual_iters: int | None = None

    def __post_init__(self) -> None:
        if self.actual_iters is None:
            object.__setattr__(self, "actual_iters", int(self.iterations))

    def reconstruct(self) -> np.ndarray:
        return (self.row_scales[:, None] * self.normalized) * self.col_scales[None, :]


@dataclass(frozen=True)
class ZeroCenteredRmsNormBf16Report:
    """Diagnostic report for BF16 storage of zero-centered RMSNorm after SINQ absorption."""

    is_safe: bool
    absorbed_f32: np.ndarray
    absorbed_bf16: np.ndarray
    target_gain: np.ndarray
    effective_gain_bf16: np.ndarray
    rel_error: np.ndarray
    max_rel_error: float
    max_rel_err_threshold: float
    num_zeroed: int
    num_sign_flipped: int
    num_rel_err_exceeded: int
    unsafe_indices: tuple[int, ...]
    recommendation: str


class SharedSinqResult(NamedTuple):
    """Joint SINQ normalization for sibling linear layers sharing a preceding RMSNorm.

    Supports both attribute access (``res.col_scales``, ``res.layers``) and tuple unpacking
    (``col_scales, layers = compute_shared_col_scales(...)``). Each element of ``layers`` is
    ``(normalized_i, row_scales_i)`` such that
    ``W_i ≈ diag(row_scales_i) @ normalized_i @ diag(col_scales)``.
    """

    col_scales: np.ndarray
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def reconstruct(self) -> list[np.ndarray]:
        return [
            (row_scales[:, None] * normalized) * self.col_scales[None, :]
            for normalized, row_scales in self.layers
        ]


def _validate_sinq_hyperparams(
    *,
    num_iters: int,
    eps: float,
    rel_eps: float,
    tol: float,
    min_iters: int,
    scale_mode: str,
    winsor_lambda: float,
    recenter_scales: bool | str,
) -> None:
    if num_iters <= 0:
        raise ValueError(f"num_iters must be positive, got {num_iters}")
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps must be a finite positive float, got {eps}")
    if not (math.isfinite(rel_eps) and rel_eps >= 0.0):
        raise ValueError(f"rel_eps must be a finite non-negative float, got {rel_eps}")
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"tol must be a finite non-negative float, got {tol}")
    if min_iters <= 0:
        raise ValueError(f"min_iters must be positive, got {min_iters}")
    if scale_mode not in VALID_SCALE_MODES:
        raise ValueError(
            f"unsupported scale_mode {scale_mode!r}; expected one of {sorted(VALID_SCALE_MODES)}"
        )
    if not (math.isfinite(winsor_lambda) and winsor_lambda > 0.0):
        raise ValueError(f"winsor_lambda must be a finite positive float, got {winsor_lambda}")
    if not isinstance(recenter_scales, bool) and recenter_scales not in (
        "auto",
        "always",
        "never",
    ):
        raise ValueError(
            f"recenter_scales must be bool or 'auto'/'always'/'never', got {recenter_scales!r}"
        )


def _axis_imbalance(w: np.ndarray, eps: float) -> float:
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps must be a finite positive float, got {eps}")
    if w.size == 0 or not bool(np.all(np.isfinite(w))):
        raise ValueError("weight matrix must be non-empty and contain only finite values")
    row_std = np.std(w, axis=1, dtype=np.float64)
    col_std = np.std(w, axis=0, dtype=np.float64)
    active_rows = row_std[row_std > eps]
    active_cols = col_std[col_std > eps]
    row_ratio = float(np.max(active_rows) / np.min(active_rows)) if active_rows.size > 0 else 1.0
    col_ratio = float(np.max(active_cols) / np.min(active_cols)) if active_cols.size > 0 else 1.0
    return max(row_ratio, col_ratio)


def _max_abs_without_alloc(arr: np.ndarray) -> float:
    return max(abs(float(np.max(arr))), abs(float(np.min(arr))))


def _compute_axis_stat_and_rms(
    cur: np.ndarray,
    *,
    axis: int,
    scale_mode: ScaleMode,
    winsor_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(stat_f64, rms_f64)`` along ``axis`` without clipping ``cur`` in-place."""
    max_abs = _max_abs_without_alloc(cur)
    use_f64_sq = max_abs > _EXTREME_F32_MAG or (0.0 < max_abs < (1.0 / _EXTREME_F32_MAG))

    if scale_mode == "std":
        mean64 = np.mean(cur, axis=axis, dtype=np.float64)
        if use_f64_sq:
            stat64 = np.std(cur, axis=axis, dtype=np.float64)
        else:
            mean32 = mean64.astype(np.float32)
            mean_view = mean32[:, None] if axis == 1 else mean32[None, :]
            diff32 = cur - mean_view
            np.square(diff32, out=diff32)
            stat64 = np.sqrt(np.mean(diff32, axis=axis, dtype=np.float64))
            del diff32
        rms64 = np.hypot(stat64, mean64)
        return stat64, rms64

    if use_f64_sq:
        cur64 = cur.astype(np.float64)
        sq = np.square(cur64)
        del cur64
    else:
        sq = np.square(cur, dtype=np.float32)

    rms2 = np.mean(sq, axis=axis, dtype=np.float64)
    rms64 = np.sqrt(rms2)
    if scale_mode == "rms":
        return rms64, rms64

    # scale_mode == "winsorized_rms": truncate only the squared statistic at (lambda * RMS)^2.
    tau2 = (winsor_lambda * winsor_lambda) * rms2
    tau2_cast = tau2.astype(sq.dtype, copy=False)
    tau2_view = tau2_cast[:, None] if axis == 1 else tau2_cast[None, :]
    np.minimum(sq, tau2_view, out=sq)
    stat64 = np.sqrt(np.mean(sq, axis=axis, dtype=np.float64))
    return stat64, rms64


def _guarded_scale_from_stat(
    stat64: np.ndarray,
    rms64: np.ndarray,
    *,
    eps: float,
    rel_eps: float,
) -> np.ndarray:
    """Apply absolute + relative near-constant channel floor ``s_min = max(eps, rel_eps * rms)``."""
    s_min = np.maximum(eps, rel_eps * rms64)
    return np.where(rms64 > eps, np.maximum(stat64, s_min), 1.0)


def _divide_axis_inplace(cur: np.ndarray, scale64: np.ndarray, *, axis: int) -> None:
    max_s = float(np.max(scale64))
    min_s = float(np.min(scale64))
    if min_s >= (1.0 / _EXTREME_F32_MAG) and max_s <= _EXTREME_F32_MAG:
        scale32 = scale64.astype(np.float32)
        if axis == 1:
            cur /= scale32[:, None]
        else:
            cur /= scale32[None, :]
    else:
        if axis == 1:
            cur[:] = (cur.astype(np.float64) / scale64[:, None]).astype(np.float32)
        else:
            cur[:] = (cur.astype(np.float64) / scale64[None, :]).astype(np.float32)


def _recenter_and_finalize_scales(
    row_scales64: np.ndarray,
    col_scales64: np.ndarray,
    *,
    active_rows: np.ndarray,
    active_cols: np.ndarray,
    recenter_scales: bool | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-center ``D_r' = a * D_r, D_c' = D_c / a`` when requested or near dynamic-range bounds."""
    if not (bool(np.all(np.isfinite(row_scales64))) and bool(np.all(np.isfinite(col_scales64)))):
        raise ValueError("non-finite cumulative SINQ scales encountered during normalization")
    if bool(np.any(row_scales64 <= 0.0)) or bool(np.any(col_scales64 <= 0.0)):
        raise ValueError("non-positive cumulative SINQ scales encountered during normalization")

    do_recenter = False
    if recenter_scales is True or recenter_scales == "always":
        do_recenter = True
    elif recenter_scales == "auto" and bool(np.any(active_rows)) and bool(np.any(active_cols)):
        act_r = row_scales64[active_rows]
        act_c = col_scales64[active_cols]
        max_sc = max(float(np.max(act_r)), float(np.max(act_c)))
        min_sc = min(float(np.min(act_r)), float(np.min(act_c)))
        if max_sc > _AUTO_RECENTER_SCALE_BOUND or min_sc < (1.0 / _AUTO_RECENTER_SCALE_BOUND):
            do_recenter = True

    if do_recenter and bool(np.any(active_rows)) and bool(np.any(active_cols)):
        mean_log_r = float(np.mean(np.log(row_scales64[active_rows])))
        mean_log_c = float(np.mean(np.log(col_scales64[active_cols])))
        log_a = 0.5 * (mean_log_c - mean_log_r)
        a = math.exp(log_a)
        # Re-center active scales while keeping dead zero-channel scales at 1.0 (0 * scale == 0).
        row_scales64 = np.where(active_rows, row_scales64 * a, 1.0)
        col_scales64 = np.where(active_cols, col_scales64 / a, 1.0)

    row_f32 = row_scales64.astype(np.float32)
    col_f32 = col_scales64.astype(np.float32)
    if not (bool(np.all(np.isfinite(row_f32))) and bool(np.all(np.isfinite(col_f32)))):
        raise ValueError("cumulative SINQ scales overflowed float32 even after gauge re-centering")
    if bool(np.any(row_f32 <= 0.0)) or bool(np.any(col_f32 <= 0.0)):
        raise ValueError("cumulative SINQ scales underflowed float32 even after gauge re-centering")
    return row_f32, col_f32


def sinq_normalize(
    weight: np.ndarray,
    *,
    num_iters: int = 8,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
    tol: float = 0.0,
    min_iters: int = 2,
    scale_mode: ScaleMode = "std",
    winsor_lambda: float = 3.0,
    recenter_scales: bool | Literal["auto", "always", "never"] = "auto",
) -> SinqResult:
    """Run Sinkhorn-Knopp style alternating row/column scale balancing on a 2D weight matrix."""
    _validate_sinq_hyperparams(
        num_iters=num_iters,
        eps=eps,
        rel_eps=rel_eps,
        tol=tol,
        min_iters=min_iters,
        scale_mode=scale_mode,
        winsor_lambda=winsor_lambda,
        recenter_scales=recenter_scales,
    )
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"sinq_normalize expects a 2D matrix, got shape {w.shape}")
    if w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"sinq_normalize expects a non-empty 2D matrix, got shape {w.shape}")
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("sinq_normalize expects all weight elements to be finite (no NaN/Inf)")

    imbalance_before = _axis_imbalance(w, eps)
    cur = w.copy()
    row_scales64 = np.ones(w.shape[0], dtype=np.float64)
    col_scales64 = np.ones(w.shape[1], dtype=np.float64)
    active_rows = np.zeros(w.shape[0], dtype=bool)
    active_cols = np.zeros(w.shape[1], dtype=bool)

    actual_iters = 0
    consecutive_converged = 0
    for it in range(1, num_iters + 1):
        r_stat, r_rms = _compute_axis_stat_and_rms(
            cur, axis=1, scale_mode=scale_mode, winsor_lambda=winsor_lambda
        )
        active_rows |= r_rms > eps
        r_scale64 = _guarded_scale_from_stat(r_stat, r_rms, eps=eps, rel_eps=rel_eps)
        _divide_axis_inplace(cur, r_scale64, axis=1)
        row_scales64 *= r_scale64

        c_stat, c_rms = _compute_axis_stat_and_rms(
            cur, axis=0, scale_mode=scale_mode, winsor_lambda=winsor_lambda
        )
        active_cols |= c_rms > eps
        c_scale64 = _guarded_scale_from_stat(c_stat, c_rms, eps=eps, rel_eps=rel_eps)
        _divide_axis_inplace(cur, c_scale64, axis=0)
        col_scales64 *= c_scale64

        actual_iters = it
        if tol > 0.0:
            row_delta = float(np.max(np.abs(np.log(r_scale64))))
            col_delta = float(np.max(np.abs(np.log(c_scale64))))
            if max(row_delta, col_delta) < tol:
                consecutive_converged += 1
            else:
                consecutive_converged = 0
            if it >= min_iters and consecutive_converged >= 2:
                break

    if not bool(np.all(np.isfinite(cur))):
        raise ValueError("non-finite normalized weights produced during sinq_normalize")

    row_scales, col_scales = _recenter_and_finalize_scales(
        row_scales64,
        col_scales64,
        active_rows=active_rows,
        active_cols=active_cols,
        recenter_scales=recenter_scales,
    )
    imbalance_after = _axis_imbalance(cur, eps)
    return SinqResult(
        normalized=cur,
        row_scales=row_scales,
        col_scales=col_scales,
        imbalance_before=imbalance_before,
        imbalance_after=imbalance_after,
        iterations=num_iters,
        actual_iters=actual_iters,
    )


def check_zero_centered_rmsnorm_bf16_absorption(
    norm_weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    max_rel_err: float = 0.05,
    eps_gain: float = 1e-12,
) -> ZeroCenteredRmsNormBf16Report:
    """Simulate BF16 storage ``g_hat = 1 + BF16((1 + w) * c - 1)`` for zero-centered RMSNorm.

    Detects channel zero-collapse (e.g. ``w=0, c=0.001 -> -0.999 -> BF16=-1.0 -> g_hat=0``),
    sign reversal, and severe precision loss near ``-1.0`` where BF16 spacing is ``2^-8``.
    """
    if not (math.isfinite(max_rel_err) and max_rel_err >= 0.0):
        raise ValueError(f"max_rel_err must be a finite non-negative float, got {max_rel_err}")
    if not (math.isfinite(eps_gain) and eps_gain >= 0.0):
        raise ValueError(f"eps_gain must be a finite non-negative float, got {eps_gain}")

    nw = np.asarray(norm_weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if nw.ndim != 1:
        raise ValueError(f"norm_weight must be 1D, got shape {nw.shape}")
    if cs.ndim != 1:
        raise ValueError(f"col_scales must be 1D, got shape {cs.shape}")
    if nw.shape != cs.shape:
        raise ValueError(f"shape mismatch between norm_weight {nw.shape} and col_scales {cs.shape}")
    if nw.size == 0:
        raise ValueError("norm_weight and col_scales must be non-empty")
    if not (bool(np.all(np.isfinite(nw))) and bool(np.all(np.isfinite(cs)))):
        raise ValueError("norm_weight and col_scales must contain only finite values")

    target_gain64 = (1.0 + nw.astype(np.float64)) * cs.astype(np.float64)
    absorbed_f32 = (target_gain64 - 1.0).astype(np.float32)
    absorbed_bf16 = round_f32_to_bf16(absorbed_f32)
    effective_gain64 = 1.0 + absorbed_bf16.astype(np.float64)

    active = np.abs(target_gain64) > eps_gain
    zeroed_mask = active & (effective_gain64 == 0.0)
    sign_flipped_mask = active & ((target_gain64 * effective_gain64) < 0.0)
    safe_denom = np.where(active, np.abs(target_gain64), 1.0)
    rel_err64 = np.where(
        active,
        np.abs(effective_gain64 - target_gain64) / safe_denom,
        0.0,
    )
    rel_exceeded_mask = active & (rel_err64 > max_rel_err)
    unsafe_mask = zeroed_mask | sign_flipped_mask | rel_exceeded_mask

    num_zeroed = int(np.sum(zeroed_mask))
    num_sign_flipped = int(np.sum(sign_flipped_mask))
    num_rel_exceeded = int(np.sum(rel_exceeded_mask))
    max_obs_rel = float(np.max(rel_err64)) if rel_err64.size > 0 else 0.0
    unsafe_indices = tuple(int(i) for i in np.flatnonzero(unsafe_mask).tolist())
    is_safe = len(unsafe_indices) == 0

    if is_safe:
        recommendation = "safe"
    else:
        recommendation = (
            f"Unsafe zero-centered RMSNorm BF16 absorption across {len(unsafe_indices)}/{nw.size} "
            f"channels (zeroed={num_zeroed}, sign_flipped={num_sign_flipped}, "
            f"rel_err>{max_rel_err:.3f}={num_rel_exceeded}, max_rel_error={max_obs_rel:.4f}); "
            "fallback to runtime input_scale instead of absorbing col_scales into BF16 RMSNorm."
        )

    return ZeroCenteredRmsNormBf16Report(
        is_safe=is_safe,
        absorbed_f32=absorbed_f32,
        absorbed_bf16=absorbed_bf16,
        target_gain=target_gain64.astype(np.float32),
        effective_gain_bf16=effective_gain64.astype(np.float32),
        rel_error=rel_err64.astype(np.float32),
        max_rel_error=max_obs_rel,
        max_rel_err_threshold=float(max_rel_err),
        num_zeroed=num_zeroed,
        num_sign_flipped=num_sign_flipped,
        num_rel_err_exceeded=num_rel_exceeded,
        unsafe_indices=unsafe_indices,
        recommendation=recommendation,
    )


def absorb_sinq_into_rmsnorm(
    norm_weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    zero_centered: bool = False,
    validate_bf16: bool = False,
    max_bf16_rel_err: float = 0.05,
) -> np.ndarray:
    """Absorb SINQ column scales into a preceding RMSNorm (or bias-free LayerNorm) weight.

    Mathematical equivalence for input activation ``x`` (post-RMS normalization):
    - Standard RMSNorm (``zero_centered=False``, e.g. Llama / Qwen2 / Qwen3 / DeepSeek):
      ``W @ (x * norm_weight) == (W / col_scales) @ (x * (norm_weight * col_scales))``
    - Zero-centered RMSNorm (``zero_centered=True``, e.g. Qwen3.5 / Qwen3Next / Gemma):
      ``W @ (x * (1 + norm_weight)) == (W / col_scales) @ (x * (1 + new_norm_weight))``,
      where ``new_norm_weight = (1 + norm_weight) * col_scales - 1``.

    When ``zero_centered=True`` and ``validate_bf16=True``, simulates ``1 + BF16(new_norm_weight)``
    and raises ``ValueError`` if BF16 rounding zeroes out, flips the sign of, or exceeds
    ``max_bf16_rel_err`` on any active channel.
    """
    nw = np.asarray(norm_weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if nw.ndim != 1:
        raise ValueError(f"norm_weight must be 1D, got shape {nw.shape}")
    if cs.ndim != 1:
        raise ValueError(f"col_scales must be 1D, got shape {cs.shape}")
    if nw.shape != cs.shape:
        raise ValueError(f"shape mismatch between norm_weight {nw.shape} and col_scales {cs.shape}")
    if not (bool(np.all(np.isfinite(nw))) and bool(np.all(np.isfinite(cs)))):
        raise ValueError("norm_weight and col_scales must contain only finite values")
    if zero_centered:
        if validate_bf16:
            report = check_zero_centered_rmsnorm_bf16_absorption(
                nw, cs, max_rel_err=max_bf16_rel_err
            )
            if not report.is_safe:
                raise ValueError(report.recommendation)
        return ((1.0 + nw.astype(np.float64)) * cs.astype(np.float64) - 1.0).astype(np.float32)
    return (nw * cs).astype(np.float32)


def _compute_joint_col_stat_and_rms(
    curs: Sequence[np.ndarray],
    *,
    total_rows: int,
    n_cols: int,
    scale_mode: ScaleMode,
    winsor_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact joint column statistic and RMS across ``curs`` without ``np.vstack``."""
    inv_n = 1.0 / float(total_rows)
    max_abs = max(_max_abs_without_alloc(cur_m) for cur_m in curs)
    use_f64_sq = max_abs > _EXTREME_F32_MAG or (0.0 < max_abs < (1.0 / _EXTREME_F32_MAG))

    if scale_mode == "std":
        col_sum = np.zeros(n_cols, dtype=np.float64)
        for cur_m in curs:
            col_sum += np.sum(cur_m, axis=0, dtype=np.float64)
        col_mean = col_sum * inv_n
        col_var_sum = np.zeros(n_cols, dtype=np.float64)
        if use_f64_sq:
            for cur_m in curs:
                diff = cur_m.astype(np.float64) - col_mean[None, :]
                np.square(diff, out=diff)
                col_var_sum += np.sum(diff, axis=0, dtype=np.float64)
                del diff
        else:
            col_mean32 = col_mean.astype(np.float32)
            for cur_m in curs:
                diff32 = cur_m - col_mean32[None, :]
                np.square(diff32, out=diff32)
                col_var_sum += np.sum(diff32, axis=0, dtype=np.float64)
                del diff32
        stat64 = np.sqrt(col_var_sum * inv_n)
        rms64 = np.hypot(stat64, col_mean)
        return stat64, rms64

    col_sq_sum = np.zeros(n_cols, dtype=np.float64)
    for cur_m in curs:
        if use_f64_sq:
            sq64 = np.square(cur_m.astype(np.float64))
            col_sq_sum += np.sum(sq64, axis=0, dtype=np.float64)
            del sq64
        else:
            sq32 = np.square(cur_m, dtype=np.float32)
            col_sq_sum += np.sum(sq32, axis=0, dtype=np.float64)
            del sq32
    rms2 = col_sq_sum * inv_n
    rms64 = np.sqrt(rms2)
    if scale_mode == "rms":
        return rms64, rms64

    tau2 = (winsor_lambda * winsor_lambda) * rms2
    col_win_sum = np.zeros(n_cols, dtype=np.float64)
    if use_f64_sq:
        for cur_m in curs:
            sq64 = np.square(cur_m.astype(np.float64))
            np.minimum(sq64, tau2[None, :], out=sq64)
            col_win_sum += np.sum(sq64, axis=0, dtype=np.float64)
            del sq64
    else:
        tau2_32 = tau2.astype(np.float32)
        for cur_m in curs:
            sq32 = np.square(cur_m, dtype=np.float32)
            np.minimum(sq32, tau2_32[None, :], out=sq32)
            col_win_sum += np.sum(sq32, axis=0, dtype=np.float64)
            del sq32
    stat64 = np.sqrt(col_win_sum * inv_n)
    return stat64, rms64


def compute_shared_col_scales(
    weights: Sequence[np.ndarray],
    num_iters: int = 8,
    *,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
    tol: float = 0.0,
    min_iters: int = 2,
    scale_mode: ScaleMode = "std",
    winsor_lambda: float = 3.0,
    recenter_scales: bool | Literal["auto", "always", "never"] = "auto",
) -> SharedSinqResult:
    """Compute joint SINQ column scales for sibling layers sharing one preceding RMSNorm.

    Operates directly in-place on a single per-layer float32 working copy without materializing
    ``np.vstack([W_1; W_2; ...])`` or slicing copies, cutting temporary memory footprint by >=50%
    while matching joint ``sinq_normalize(np.vstack(weights))`` mathematically.
    """
    if not weights:
        raise ValueError("weights must contain at least one 2D matrix")
    _validate_sinq_hyperparams(
        num_iters=num_iters,
        eps=eps,
        rel_eps=rel_eps,
        tol=tol,
        min_iters=min_iters,
        scale_mode=scale_mode,
        winsor_lambda=winsor_lambda,
        recenter_scales=recenter_scales,
    )

    curs: list[np.ndarray] = []
    expected_cols: int | None = None
    total_rows = 0
    for idx, weight in enumerate(weights):
        arr = np.asarray(weight)
        if arr.ndim != 2:
            raise ValueError(f"weights[{idx}] must be 2D, got shape {arr.shape}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"weights[{idx}] must be non-empty, got shape {arr.shape}")
        if expected_cols is None:
            expected_cols = int(arr.shape[1])
        elif int(arr.shape[1]) != expected_cols:
            raise ValueError(
                f"all weights must share the same column dimension; "
                f"expected {expected_cols}, got {arr.shape[1]} at index {idx}"
            )
        cur_m = np.array(arr, dtype=np.float32, copy=True)
        if not bool(np.all(np.isfinite(cur_m))):
            raise ValueError(f"weights[{idx}] must contain only finite values (no NaN/Inf)")
        curs.append(cur_m)
        total_rows += int(cur_m.shape[0])

    assert expected_cols is not None
    row_scales_list = [np.ones(cur_m.shape[0], dtype=np.float64) for cur_m in curs]
    active_rows_list = [np.zeros(cur_m.shape[0], dtype=bool) for cur_m in curs]
    col_scales64 = np.ones(expected_cols, dtype=np.float64)
    active_cols = np.zeros(expected_cols, dtype=bool)

    consecutive_converged = 0
    for it in range(1, num_iters + 1):
        row_delta = 0.0
        for m_idx, cur_m in enumerate(curs):
            r_stat, r_rms = _compute_axis_stat_and_rms(
                cur_m, axis=1, scale_mode=scale_mode, winsor_lambda=winsor_lambda
            )
            active_rows_list[m_idx] |= r_rms > eps
            r_scale64 = _guarded_scale_from_stat(r_stat, r_rms, eps=eps, rel_eps=rel_eps)
            _divide_axis_inplace(cur_m, r_scale64, axis=1)
            row_scales_list[m_idx] *= r_scale64
            if tol > 0.0:
                d_m = float(np.max(np.abs(np.log(r_scale64))))
                if d_m > row_delta:
                    row_delta = d_m

        c_stat, c_rms = _compute_joint_col_stat_and_rms(
            curs,
            total_rows=total_rows,
            n_cols=expected_cols,
            scale_mode=scale_mode,
            winsor_lambda=winsor_lambda,
        )
        active_cols |= c_rms > eps
        c_scale64 = _guarded_scale_from_stat(c_stat, c_rms, eps=eps, rel_eps=rel_eps)
        for cur_m in curs:
            _divide_axis_inplace(cur_m, c_scale64, axis=0)
        col_scales64 *= c_scale64

        if tol > 0.0:
            col_delta = float(np.max(np.abs(np.log(c_scale64))))
            if max(row_delta, col_delta) < tol:
                consecutive_converged += 1
            else:
                consecutive_converged = 0
            if it >= min_iters and consecutive_converged >= 2:
                break

    for idx, cur_m in enumerate(curs):
        if not bool(np.all(np.isfinite(cur_m))):
            raise ValueError(f"non-finite normalized weights produced for weights[{idx}]")

    joint_row_scales64 = np.concatenate(row_scales_list, axis=0)
    joint_active_rows = np.concatenate(active_rows_list, axis=0)
    joint_row_f32, col_scales_f32 = _recenter_and_finalize_scales(
        joint_row_scales64,
        col_scales64,
        active_rows=joint_active_rows,
        active_cols=active_cols,
        recenter_scales=recenter_scales,
    )

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    offset = 0
    for cur_m in curs:
        rows = int(cur_m.shape[0])
        row_scales_i = joint_row_f32[offset : offset + rows].copy()
        layers.append((cur_m, row_scales_i))
        offset += rows

    return SharedSinqResult(col_scales=col_scales_f32, layers=tuple(layers))


def absorb_sinq_into_prev_linear(
    prev_weight: np.ndarray,
    prev_bias: np.ndarray | None,
    col_scales: np.ndarray,
    *,
    activation: str = "linear",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Absorb downstream SINQ column scales into a preceding linear layer's output rows.

    Given ``h = prev_weight @ x + prev_bias`` followed by ``y = next_weight @ act(h)``,
    scaling ``prev_weight`` rows (and ``prev_bias``) by ``col_scales`` yields an equivalent
    output with ``next_weight / col_scales`` if and only if ``act(s * h) == s * act(h)``:

    - ``"linear"`` / ``"identity"``: exact for any scale ``s`` (e.g., direct linear chaining).
    - ``"gated_linear"``: exact for the linear branch of SwiGLU / GEGLU
      (``down_proj(silu(gate_proj(x)) * up_proj(x))`` -> absorb ``down_proj``'s
      ``col_scales`` into ``up_proj`` output rows, NOT into ``gate_proj``).
    - ``"relu"`` / ``"leaky_relu"``: positively homogeneous of degree 1; requires
      strictly positive ``col_scales > 0``.
    - Non-homogeneous activations (e.g., ``"silu"``, ``"gelu"``, ``"sigmoid"``, ``"tanh"``)
      are rejected with ``ValueError`` because column scaling does not commute through them.
    """
    act = activation.strip().lower()
    if act not in HOMOGENEOUS_ACTIVATIONS:
        raise ValueError(
            f"cannot safely absorb SINQ col_scales across non-homogeneous activation "
            f"{activation!r}; supported: {sorted(HOMOGENEOUS_ACTIVATIONS)}. "
            f"For SwiGLU/GEGLU, absorb into the linear up_proj branch with "
            f"activation='gated_linear', not gate_proj."
        )

    pw = np.asarray(prev_weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if pw.ndim != 2:
        raise ValueError(f"prev_weight must be 2D, got shape {pw.shape}")
    if cs.ndim != 1:
        raise ValueError(f"col_scales must be 1D, got shape {cs.shape}")
    if pw.shape[0] != cs.shape[0]:
        raise ValueError(
            f"prev_weight out_features ({pw.shape[0]}) does not match col_scales ({cs.shape[0]})"
        )
    if not (bool(np.all(np.isfinite(pw))) and bool(np.all(np.isfinite(cs)))):
        raise ValueError("prev_weight and col_scales must contain only finite values")
    if act in {"relu", "leaky_relu"} and bool(np.any(cs <= 0)):
        raise ValueError(
            f"positive homogeneity for activation={activation!r} requires col_scales > 0"
        )

    absorbed_weight = (pw * cs[:, None]).astype(np.float32)
    if prev_bias is None:
        return absorbed_weight, None

    pb = np.asarray(prev_bias, dtype=np.float32)
    if pb.ndim != 1:
        raise ValueError(f"prev_bias must be 1D, got shape {pb.shape}")
    if pb.shape != cs.shape:
        raise ValueError(f"prev_bias shape {pb.shape} does not match col_scales {cs.shape}")
    if not bool(np.all(np.isfinite(pb))):
        raise ValueError("prev_bias must contain only finite values")
    absorbed_bias = (pb * cs).astype(np.float32)
    return absorbed_weight, absorbed_bias
