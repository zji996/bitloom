"""Format v1 rate-distortion closed-form row scales and convex water-filling."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32, VALID_ESCAPE_VALUE_BITS

WATERFILL_ER_GRID: tuple[float, ...] = (
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.09,
    0.12,
    0.15,
    0.18,
    0.22,
    0.26,
    0.31,
    0.37,
    0.44,
)
WATERFILL_GLOBAL_MULTS: tuple[float, ...] = (0.85, 1.0)

_NONNEG_INT7_ESC6_GRID_NP = np.array(
    (0, 1, 2, 3, 4, 5, 6, 7, *ESCAPE_INT7_POS_LUT32), dtype=np.int32
)
_NONNEG_INT7_ESC6_MIDS_NP = (
    0.5 * (_NONNEG_INT7_ESC6_GRID_NP[:-1] + _NONNEG_INT7_ESC6_GRID_NP[1:])
).astype(np.float32)

_NONNEG_INT7_ESC6_GRID_TUPLE: tuple[float, ...] = tuple(
    float(x) for x in _NONNEG_INT7_ESC6_GRID_NP.tolist()
)
_NONNEG_INT7_ESC6_MIDS_TUPLE: tuple[float, ...] = tuple(
    float(x) for x in _NONNEG_INT7_ESC6_MIDS_NP.tolist()
)


def _q_max_for(logical_bits: int, escape_value_bits: int) -> int:
    if logical_bits == 7 and escape_value_bits == 6:
        return 120
    return (1 << (logical_bits - 1)) - 1


def _fast_int7_esc6_mag_np(abs_x: np.ndarray, *, min_mag: int = 0) -> np.ndarray:
    """Bit-exact piecewise quantization to non-negative INT7-esc6 LUT magnitudes.

    Matches ``searchsorted(_NONNEG_INT7_ESC6_MIDS_NP, abs_x, side='right')`` (when
    ``min_mag == 0``) or ``searchsorted(_V2_TAIL_MIDS_6B_NP, abs_x, side='right')``
    (when ``min_mag == 8``) without binary search overhead.
    """
    ax = np.asarray(abs_x, dtype=np.float32)
    out = np.empty(ax.shape, dtype=np.int32)
    m1 = ax < np.float32(15.5)
    m2 = (~m1) & (ax < np.float32(31.0))
    m3 = (~m1) & (~m2) & (ax < np.float32(62.0))
    m4 = (~m1) & (~m2) & (~m3)
    if np.any(m1):
        out[m1] = np.clip(np.floor(ax[m1] + np.float32(0.5)).astype(np.int32), min_mag, 15)
    if np.any(m2):
        out[m2] = np.clip(
            np.floor(ax[m2] * np.float32(0.5) + np.float32(0.5)).astype(np.int32) * 2,
            16,
            30,
        )
    if np.any(m3):
        out[m3] = np.clip(
            np.floor(ax[m3] * np.float32(0.25) + np.float32(0.5)).astype(np.int32) * 4,
            32,
            60,
        )
    if np.any(m4):
        clipped = np.minimum(ax[m4], np.float32(120.0))
        out[m4] = np.clip(
            np.floor(clipped * np.float32(0.125) + np.float32(0.5)).astype(np.int32) * 8,
            64,
            120,
        )
    return out


def _quantize_grid_np(
    scaled: np.ndarray,
    *,
    logical_bits: int,
    escape_value_bits: int,
) -> np.ndarray:
    if logical_bits == 7 and escape_value_bits == 6:
        mag = _fast_int7_esc6_mag_np(np.abs(scaled), min_mag=0)
        return np.where(scaled < 0.0, -mag, mag).astype(np.int32)
    q_max = (1 << (logical_bits - 1)) - 1
    return np.clip(np.rint(scaled), -q_max, q_max).astype(np.int32)


def closed_form_row_scales_numpy(
    weight: np.ndarray,
    q_int: np.ndarray,
    col_scales: np.ndarray,
    fallback_s: np.ndarray,
    *,
    eps_den: float = 1e-24,
    chunk_rows: int = 1024,
) -> tuple[np.ndarray, float]:
    """Compute strictly non-inferior closed-form optimal fused row scales ``s_i*`` (CPU NumPy).

    For each row ``i``, solves ``min_s sum_j (W_ij - s * c_j * q_ij)^2`` in ``float64`` and
    updates ``s_i`` only if ``den_i > eps_den``, the ``float32`` candidate is finite and
    strictly positive, and ``D(float32(s_i*)) < D(float32(s_0))``.

    Returns ``(s_opt_f32, min_row_mse_reduction)`` where ``min_row_mse_reduction >= 0.0``.
    """
    w = np.asarray(weight, dtype=np.float32)
    q = np.asarray(q_int)
    cs64 = np.asarray(col_scales, dtype=np.float64)
    s0_f32 = np.asarray(fallback_s, dtype=np.float32)
    n_rows = int(w.shape[0])
    if n_rows == 0 or int(w.shape[1]) == 0:
        return s0_f32.copy(), 0.0

    s_out = s0_f32.copy()
    min_red = float("inf")
    step_r = max(1, int(chunk_rows))
    for r0 in range(0, n_rows, step_r):
        r1 = min(n_rows, r0 + step_r)
        w64 = w[r0:r1].astype(np.float64)
        cq64 = q[r0:r1].astype(np.float64) * cs64[None, :]
        s0_c = s0_f32[r0:r1].astype(np.float64)

        num = np.sum(w64 * cq64, axis=1)
        den = np.sum(cq64 * cq64, axis=1)
        d0 = np.sum((w64 - s0_c[:, None] * cq64) ** 2, axis=1)

        safe_den = np.where(den > eps_den, den, 1.0)
        s_cand_f32 = np.where(den > eps_den, num / safe_den, s0_c).astype(np.float32)
        s_cand_64 = s_cand_f32.astype(np.float64)
        d1 = np.sum((w64 - s_cand_64[:, None] * cq64) ** 2, axis=1)

        accept = (den > eps_den) & np.isfinite(s_cand_f32) & (s_cand_f32 > 0.0) & (d1 < d0)
        s_out[r0:r1] = np.where(accept, s_cand_f32, s0_f32[r0:r1])
        d_final = np.where(accept, d1, d0)
        chunk_min = float(np.min(d0 - d_final))
        if chunk_min < min_red:
            min_red = chunk_min

    return s_out, (0.0 if not math.isfinite(min_red) else min_red)


def _solve_convex_waterfill_numpy(
    e_mat: np.ndarray,
    d_mat: np.ndarray,
    e_budget: int,
) -> np.ndarray:
    """Solve lower-convex-hull Lagrangian water-filling over ``(N, M)`` ``(E, D)`` tables.

    Finds a per-row candidate index ``sel[i] in [0, M)`` minimizing ``sum_i D[i, sel[i]]``
    subject to ``sum_i E[i, sel[i]] <= e_budget`` via exact Lagrangian ``lambda`` bisection
    (which selects exclusively lower-convex-hull vertices) followed by a residual greedy
    marginal-slope pass to absorb boundary ties without ever exceeding ``e_budget``.
    """
    n_rows, m_cands = e_mat.shape
    if n_rows == 0:
        return np.empty((0,), dtype=np.int64)
    if m_cands == 1:
        return np.zeros((n_rows,), dtype=np.int64)

    rows_idx = np.arange(n_rows, dtype=np.int64)
    e_f64 = e_mat.astype(np.float64)

    # Best minimum-escape point per row (break ties by lowest distortion).
    e_min_val = np.min(e_mat, axis=1, keepdims=True)
    d_masked_min_e = np.where(e_mat == e_min_val, d_mat, np.inf)
    idx_min_e = np.argmin(d_masked_min_e, axis=1)
    min_possible_e = int(e_mat[rows_idx, idx_min_e].sum())
    if min_possible_e >= e_budget:
        return idx_min_e

    # Unconstrained minimum-distortion point per row (break ties by fewest escapes).
    d_min_val = np.min(d_mat, axis=1, keepdims=True)
    e_masked_min_d = np.where(d_mat <= d_min_val * (1.0 + 1e-15), e_f64, np.inf)
    idx_min_d = np.argmin(e_masked_min_d, axis=1)
    if int(e_mat[rows_idx, idx_min_d].sum()) <= e_budget:
        return idx_min_d

    # Establish strict upper bound lambda_hi where sum(E) <= e_budget.
    d_span = np.max(d_mat, axis=1) - np.min(d_mat, axis=1)
    lam_hi = float(np.max(d_span)) * 2.0 + 1e-12
    best_idx = idx_min_e.copy()
    best_e = min_possible_e

    for _ in range(32):
        cand = np.argmin(d_mat + lam_hi * e_f64, axis=1)
        tot = int(e_mat[rows_idx, cand].sum())
        if tot <= e_budget:
            best_idx = cand
            best_e = tot
            break
        lam_hi *= 4.0

    lam_lo = 0.0
    for _ in range(56):
        mid = 0.5 * (lam_lo + lam_hi)
        if mid == lam_lo or mid == lam_hi:
            break
        cand = np.argmin(d_mat + mid * e_f64, axis=1)
        tot = int(e_mat[rows_idx, cand].sum())
        if tot <= e_budget:
            lam_hi = mid
            best_idx = cand
            best_e = tot
        else:
            lam_lo = mid

    # Residual greedy marginal-slope fill for boundary ties / discrete steps.
    rem = e_budget - best_e
    if rem > 0:
        sel = best_idx.copy()
        for _ in range(4):
            if rem <= 0:
                break
            cur_e = e_mat[rows_idx, sel]
            cur_d = d_mat[rows_idx, sel]
            de = e_mat - cur_e[:, None]
            dd = cur_d[:, None] - d_mat
            valid = (de > 0) & (de <= rem) & (dd > 0.0)
            if not np.any(valid):
                break
            slopes = np.where(valid, dd / np.where(valid, de, 1), -1.0)
            best_m_row = np.argmax(slopes, axis=1)
            best_slope_row = slopes[rows_idx, best_m_row]
            active_rows = np.flatnonzero(best_slope_row > 0.0)
            if active_rows.size == 0:
                break
            order = active_rows[np.argsort(-best_slope_row[active_rows], kind="stable")]
            progressed = False
            for r in order:
                m_next = int(best_m_row[r])
                step_de = int(e_mat[r, m_next] - e_mat[r, sel[r]])
                if 0 < step_de <= rem:
                    sel[r] = m_next
                    rem -= step_de
                    progressed = True
                    if rem <= 0:
                        break
            if not progressed:
                break
        best_idx = sel

    return best_idx


def quantize_escape_rd_waterfill_numpy(
    weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    escape_value_bits: int = 6,
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Rate-distortion ``C-convex`` water-filling + closed-form ``s_i*`` (CPU NumPy).

    Args:
        weight: Original 2D ``float32`` weight matrix ``[N, K]``.
        col_scales: Effective column scales ``[K]`` (SINQ ``col_scales`` or ones).
        logical_bits: ``6`` or ``7``.
        escape_target: Target global escape fraction in ``[0.0, 0.5)``.
        escape_value_bits: ``6`` (quasi-log ``[-120..120]`` LUT7 for INT7) or ``8``.
        chunk_rows: Streaming row chunk size to bound temporary memory.

    Returns:
        ``(q_int32, fused_row_scale_f32)`` with ``W ~= (q * fused_row_scale[:, None]) * col_scales``
        and ``sum(|q| >= 8) <= floor(escape_target * N * K)``.
    """
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    if n_rows == 0 or n_cols == 0:
        return np.empty((n_rows, n_cols), dtype=np.int32), np.ones((n_rows,), dtype=np.float32)

    q_max = _q_max_for(logical_bits, escape_value_bits)
    safe_cs = np.where(np.abs(cs) > 1e-12, cs, 1.0).astype(np.float32)
    u_wc = (w / safe_cs[None, :]).astype(np.float32)
    abs_u = np.abs(u_wc)
    row_max_u = np.max(abs_u, axis=1)
    min_step_u = np.where(row_max_u > 0.0, row_max_u / float(q_max), 1.0).astype(np.float32)

    if escape_target == 0.0:
        step_u = np.maximum(row_max_u / 7.0, 1e-8).astype(np.float32)
        q_out = _quantize_grid_np(
            u_wc / step_u[:, None],
            logical_bits=logical_bits,
            escape_value_bits=escape_value_bits,
        )
        s_opt, _ = closed_form_row_scales_numpy(
            w, q_out, cs, step_u, chunk_rows=max(chunk_rows, 512)
        )
        return q_out, s_opt

    e_budget = int(math.floor(float(escape_target) * float(n_rows * n_cols)))

    # 1. Build 17 non-clipping candidate step sizes per row (all >= min_step_u = row_max_u / q_max).
    probs = 1.0 - np.array(WATERFILL_ER_GRID, dtype=np.float64)
    q_vals = np.quantile(abs_u, probs, axis=1).astype(np.float32)  # [14, N]

    flat_abs = abs_u.ravel()
    k_glob = min(
        max(int(round((1.0 - float(escape_target)) * (flat_abs.size - 1))), 0), flat_abs.size - 1
    )
    g_val = float(np.partition(flat_abs, k_glob)[k_glob])
    s_global = max(g_val / 7.5, 1e-8)

    cand_list: list[np.ndarray] = []
    for idx_er in range(len(WATERFILL_ER_GRID)):
        qv = q_vals[idx_er]
        st_i = np.where(qv > 0.0, qv / 7.5, min_step_u).astype(np.float32)
        cand_list.append(np.maximum(st_i, min_step_u))
    cand_list.append(min_step_u)
    for mult in WATERFILL_GLOBAL_MULTS:
        st_g = np.full(n_rows, max(s_global * mult, 1e-8), dtype=np.float32)
        cand_list.append(np.maximum(st_g, min_step_u))
    if escape_target < 0.01:
        # Ensure a zero-escape anchor exists for ultra-low target budgets (< 1%).
        cand_list.append(np.maximum(row_max_u / 7.0, min_step_u).astype(np.float32))

    cand_steps = np.stack(cand_list, axis=1)  # [N, M]
    m_cands = int(cand_steps.shape[1])

    # 2. Stream row chunks to evaluate exact (E_im, D_im) without materializing M full Q matrices.
    e_mat = np.empty((n_rows, m_cands), dtype=np.int64)
    d_mat = np.empty((n_rows, m_cands), dtype=np.float64)
    cs64 = cs.astype(np.float64)
    step_r = max(1, int(chunk_rows))

    for r0 in range(0, n_rows, step_r):
        r1 = min(n_rows, r0 + step_r)
        w64 = w[r0:r1].astype(np.float64)
        u_c = u_wc[r0:r1]
        w_norm2 = np.sum(w64 * w64, axis=1)
        for m_idx in range(m_cands):
            st_vec = cand_steps[r0:r1, m_idx]
            q_m = _quantize_grid_np(
                u_c / st_vec[:, None],
                logical_bits=logical_bits,
                escape_value_bits=escape_value_bits,
            )
            e_mat[r0:r1, m_idx] = np.sum(np.abs(q_m) >= 8, axis=1)
            cq = q_m.astype(np.float64) * cs64[None, :]
            num = np.sum(w64 * cq, axis=1)
            den = np.sum(cq * cq, axis=1)
            s0 = st_vec.astype(np.float64)
            safe_den = np.where(den > 1e-24, den, 1.0)
            s1_f32 = np.where(den > 1e-24, num / safe_den, s0).astype(np.float32)
            s1 = s1_f32.astype(np.float64)
            d0 = np.maximum(0.0, w_norm2 - 2.0 * s0 * num + (s0 * s0) * den)
            d1 = np.maximum(0.0, w_norm2 - 2.0 * s1 * num + (s1 * s1) * den)
            use_s1 = (den > 1e-24) & np.isfinite(s1_f32) & (s1_f32 > 0.0) & (d1 < d0)
            d_mat[r0:r1, m_idx] = np.where(use_s1, d1, d0)

    # 3. Solve lower-convex-hull water-filling under total escape budget.
    sel = _solve_convex_waterfill_numpy(e_mat, d_mat, e_budget)
    chosen_step = cand_steps[np.arange(n_rows, dtype=np.int64), sel]

    # 4. Single final quantization pass + strictly non-inferior closed-form s_i* refinement.
    q_out = _quantize_grid_np(
        u_wc / chosen_step[:, None],
        logical_bits=logical_bits,
        escape_value_bits=escape_value_bits,
    )
    s_opt, _ = closed_form_row_scales_numpy(
        w, q_out, cs, chosen_step, chunk_rows=max(chunk_rows, 512)
    )
    return q_out, s_opt


def _quantize_grid_torch(
    scaled: Any,
    *,
    logical_bits: int,
    escape_value_bits: int,
    mids_t: Any | None = None,
    grid_t: Any | None = None,
) -> Any:
    import torch  # noqa: PLC0415

    if logical_bits == 7 and escape_value_bits == 6:
        if mids_t is None:
            mids_t = torch.tensor(
                _NONNEG_INT7_ESC6_MIDS_TUPLE, dtype=torch.float32, device=scaled.device
            )
        if grid_t is None:
            grid_t = torch.tensor(
                _NONNEG_INT7_ESC6_GRID_TUPLE, dtype=torch.float32, device=scaled.device
            )
        idx = torch.bucketize(scaled.abs(), mids_t, right=True)
        mag = grid_t[idx]
        return torch.where(scaled < 0.0, -mag, mag)
    q_max = float((1 << (logical_bits - 1)) - 1)
    return torch.clamp(torch.round(scaled), -q_max, q_max)


def closed_form_row_scales_torch(
    weight: Any,
    q_f32: Any,
    col_scales: Any,
    fallback_s: Any,
    *,
    eps_den: float = 1e-24,
    chunk_rows: int = 1024,
) -> Any:
    """Compute strictly non-inferior closed-form optimal fused row scales ``s_i*`` (PyTorch)."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        n_rows, n_cols = int(weight.shape[0]), int(weight.shape[1])
        s0_f32 = fallback_s.detach().to(dtype=torch.float32)
        if n_rows == 0 or n_cols == 0:
            return s0_f32.clone()

        cs64 = col_scales.detach().to(dtype=torch.float64)
        s_out = s0_f32.clone()
        step_r = max(1, int(chunk_rows))
        for r0 in range(0, n_rows, step_r):
            r1 = min(n_rows, r0 + step_r)
            w64 = weight[r0:r1].to(dtype=torch.float64)
            cq64 = q_f32[r0:r1].to(dtype=torch.float64) * cs64.unsqueeze(0)
            s0_c = s0_f32[r0:r1].to(dtype=torch.float64)

            num = torch.sum(w64 * cq64, dim=1)
            den = torch.sum(cq64 * cq64, dim=1)
            d0 = torch.sum((w64 - s0_c.unsqueeze(1) * cq64) ** 2, dim=1)

            valid_den = den > eps_den
            safe_den = torch.where(valid_den, den, torch.ones_like(den))
            s_cand_f32 = torch.where(valid_den, num / safe_den, s0_c).to(dtype=torch.float32)
            s_cand_64 = s_cand_f32.to(dtype=torch.float64)
            d1 = torch.sum((w64 - s_cand_64.unsqueeze(1) * cq64) ** 2, dim=1)

            accept = valid_den & torch.isfinite(s_cand_f32) & (s_cand_f32 > 0.0) & (d1 < d0)
            s_out[r0:r1] = torch.where(accept, s_cand_f32, s0_f32[r0:r1])
        return s_out


def _rowwise_multi_quantile_torch(
    abs_u: Any,
    probs: tuple[float, ...],
    *,
    chunk_rows: int = 1024,
) -> Any:
    """Compute multiple row-wise linear-interpolated quantiles via a single chunked sort."""
    import torch  # noqa: PLC0415

    n_rows, n_cols = int(abs_u.shape[0]), int(abs_u.shape[1])
    device = abs_u.device
    num_p = len(probs)
    out = torch.empty((num_p, n_rows), dtype=torch.float32, device=device)
    if n_rows == 0 or n_cols == 0:
        return out.zero_()

    lo_indices: list[int] = []
    hi_indices: list[int] = []
    fracs: list[float] = []
    for p in probs:
        pos = p * float(n_cols - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n_cols - 1)
        lo_indices.append(lo)
        hi_indices.append(hi)
        fracs.append(pos - float(lo))

    lo_t = torch.tensor(lo_indices, dtype=torch.long, device=device)
    hi_t = torch.tensor(hi_indices, dtype=torch.long, device=device)
    frac_t = torch.tensor(fracs, dtype=torch.float32, device=device).unsqueeze(0)

    step_r = max(1, int(chunk_rows))
    for r0 in range(0, n_rows, step_r):
        r1 = min(n_rows, r0 + step_r)
        sorted_c, _ = torch.sort(abs_u[r0:r1], dim=1)
        v_lo = sorted_c.index_select(1, lo_t)
        v_hi = sorted_c.index_select(1, hi_t)
        vals = v_lo + frac_t * (v_hi - v_lo)  # [chunk, num_p]
        out[:, r0:r1] = vals.transpose(0, 1)
    return out


def quantize_escape_rd_waterfill_torch(
    weight: Any,
    col_scales: Any,
    *,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    escape_value_bits: int = 6,
    chunk_rows: int = 512,
) -> tuple[Any, Any]:
    """Rate-distortion ``C-convex`` water-filling + closed-form ``s_i*`` (PyTorch GPU/CPU).

    Returns ``(q_int8, fused_row_scale_f32)`` on the same device as ``weight``.
    """
    import torch  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    with torch.no_grad():
        w = weight.detach().to(dtype=torch.float32)
        cs = col_scales.detach().to(dtype=torch.float32, device=w.device)
        n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
        device = w.device
        if n_rows == 0 or n_cols == 0:
            return (
                torch.empty((n_rows, n_cols), dtype=torch.int8, device=device),
                torch.ones((n_rows,), dtype=torch.float32, device=device),
            )

        q_max = _q_max_for(logical_bits, escape_value_bits)
        safe_cs = torch.where(cs.abs() > 1e-12, cs, torch.ones_like(cs))
        u_wc = w / safe_cs.unsqueeze(0)
        abs_u = u_wc.abs()
        row_max_u = abs_u.amax(dim=1)
        min_step_u = torch.where(
            row_max_u > 0.0, row_max_u / float(q_max), torch.ones_like(row_max_u)
        )

        mids_t = (
            torch.tensor(_NONNEG_INT7_ESC6_MIDS_TUPLE, dtype=torch.float32, device=device)
            if (logical_bits == 7 and escape_value_bits == 6)
            else None
        )
        grid_t = (
            torch.tensor(_NONNEG_INT7_ESC6_GRID_TUPLE, dtype=torch.float32, device=device)
            if (logical_bits == 7 and escape_value_bits == 6)
            else None
        )

        if escape_target == 0.0:
            step_u = torch.clamp(row_max_u / 7.0, min=1e-8)
            q_f = _quantize_grid_torch(
                u_wc / step_u.unsqueeze(1),
                logical_bits=logical_bits,
                escape_value_bits=escape_value_bits,
                mids_t=mids_t,
                grid_t=grid_t,
            )
            s_opt = closed_form_row_scales_torch(
                w, q_f, cs, step_u, chunk_rows=max(chunk_rows, 512)
            )
            return q_f.to(torch.int8), s_opt

        e_budget = int(math.floor(float(escape_target) * float(n_rows * n_cols)))

        # 1. Compute 14 per-row quantiles in a single chunked sort + global quantile.
        probs = tuple(1.0 - er for er in WATERFILL_ER_GRID)
        q_vals = _rowwise_multi_quantile_torch(abs_u, probs, chunk_rows=max(chunk_rows, 1024))

        flat_abs = abs_u.reshape(-1)
        numel = int(flat_abs.numel())
        if numel <= 16_000_000:
            k_1based = min(
                max(int(round((1.0 - float(escape_target)) * (numel - 1))) + 1, 1), numel
            )
            g_val = float(torch.kthvalue(flat_abs, k_1based).values.item())
        else:
            stride = (numel + 4_000_000 - 1) // 4_000_000
            sub = flat_abs[::stride]
            sub_n = int(sub.numel())
            k_1based = min(
                max(int(round((1.0 - float(escape_target)) * (sub_n - 1))) + 1, 1), sub_n
            )
            g_val = float(torch.kthvalue(sub, k_1based).values.item())
        s_global = max(g_val / 7.5, 1e-8)

        cand_list: list[Any] = []
        for idx_er in range(len(WATERFILL_ER_GRID)):
            qv = q_vals[idx_er]
            st_i = torch.where(qv > 0.0, qv / 7.5, min_step_u)
            cand_list.append(torch.maximum(st_i, min_step_u))
        cand_list.append(min_step_u)
        for mult in WATERFILL_GLOBAL_MULTS:
            st_g = torch.full(
                (n_rows,), max(s_global * mult, 1e-8), dtype=torch.float32, device=device
            )
            cand_list.append(torch.maximum(st_g, min_step_u))
        if escape_target < 0.01:
            cand_list.append(torch.maximum(row_max_u / 7.0, min_step_u))

        cand_steps = torch.stack(cand_list, dim=1)  # [N, M]
        m_cands = int(cand_steps.shape[1])

        # 2. Evaluate (E, D) per row per candidate in streaming row chunks.
        e_mat_t = torch.empty((n_rows, m_cands), dtype=torch.int64, device=device)
        d_mat_t = torch.empty((n_rows, m_cands), dtype=torch.float64, device=device)
        cs64 = cs.to(dtype=torch.float64)
        step_r = max(1, int(chunk_rows))

        for r0 in range(0, n_rows, step_r):
            r1 = min(n_rows, r0 + step_r)
            w64 = w[r0:r1].to(dtype=torch.float64)
            u_c = u_wc[r0:r1]
            w_norm2 = torch.sum(w64 * w64, dim=1)
            for m_idx in range(m_cands):
                st_vec = cand_steps[r0:r1, m_idx]
                q_m = _quantize_grid_torch(
                    u_c / st_vec.unsqueeze(1),
                    logical_bits=logical_bits,
                    escape_value_bits=escape_value_bits,
                    mids_t=mids_t,
                    grid_t=grid_t,
                )
                e_mat_t[r0:r1, m_idx] = torch.sum(q_m.abs() >= 8.0, dim=1, dtype=torch.int64)
                cq = q_m.to(dtype=torch.float64) * cs64.unsqueeze(0)
                num = torch.sum(w64 * cq, dim=1)
                den = torch.sum(cq * cq, dim=1)
                s0 = st_vec.to(dtype=torch.float64)
                valid_den = den > 1e-24
                safe_den = torch.where(valid_den, den, torch.ones_like(den))
                s1_f32 = torch.where(valid_den, num / safe_den, s0).to(dtype=torch.float32)
                s1 = s1_f32.to(dtype=torch.float64)
                d0 = torch.clamp(w_norm2 - 2.0 * s0 * num + (s0 * s0) * den, min=0.0)
                d1 = torch.clamp(w_norm2 - 2.0 * s1 * num + (s1 * s1) * den, min=0.0)
                use_s1 = valid_den & torch.isfinite(s1_f32) & (s1_f32 > 0.0) & (d1 < d0)
                d_mat_t[r0:r1, m_idx] = torch.where(use_s1, d1, d0)

        # 3. Solve tiny [N, 17] convex hull water-filling on CPU (exact parity with CPU path).
        sel_np = _solve_convex_waterfill_numpy(
            e_mat_t.cpu().numpy(), d_mat_t.cpu().numpy(), e_budget
        )
        sel_t = torch.as_tensor(sel_np, dtype=torch.long, device=device)
        chosen_step = cand_steps[torch.arange(n_rows, device=device), sel_t]

        # 4. Single final quantization pass + strictly non-inferior closed-form s_i* refinement.
        q_out_f = _quantize_grid_torch(
            u_wc / chosen_step.unsqueeze(1),
            logical_bits=logical_bits,
            escape_value_bits=escape_value_bits,
            mids_t=mids_t,
            grid_t=grid_t,
        )
        s_opt = closed_form_row_scales_torch(
            w, q_out_f, cs, chosen_step, chunk_rows=max(chunk_rows, 512)
        )
        return q_out_f.to(torch.int8), s_opt
