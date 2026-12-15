"""Rate-distortion optimal row-scale and lower-convex-hull water-filling for escape_int6/7.

Implements the two W063 Gate 1 GO zero-format-change upgrades (100% compatible with existing
v1 physical bitstreams and zero GPU runtime overhead):

1. Closed-form optimal row scale ``s_i*`` (Group B) for fixed discrete codes ``q_ij`` and
   column scales ``c_j``, with a per-row strict non-inferiority guard ``D(s*) <= D(s_0)``
   verified after ``float32`` storage rounding.
2. ``C-convex`` 17-step lower-convex-hull Lagrangian water-filling (Group C-convex) across
   rows under strict zero-saturation step bounds ``step_i >= max_j |W_ij / c_j| / q_max``
   and global escape budget ``sum_i E_i <= floor(escape_target * N * K)``, followed by
   closed-form ``s_i*`` refinement.

Both CPU NumPy and GPU PyTorch streaming chunked paths are provided. Heavy dependencies
(``torch``) are imported lazily inside the torch functions so CPU-only workflows remain
zero-overhead.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from bitloom_core.schema import VALID_K_GROUPS

from ._rd_curves import (
    _V2_POS_LUT_4B_NP as _V2_POS_LUT_4B_NP,
)
from ._rd_curves import (
    _V2_POS_LUT_5B_NP as _V2_POS_LUT_5B_NP,
)
from ._rd_curves import (
    _V2_POS_LUT_6B_NP as _V2_POS_LUT_6B_NP,
)
from ._rd_curves import (
    _V2_TAIL_MIDS_4B_NP as _V2_TAIL_MIDS_4B_NP,
)
from ._rd_curves import (
    _V2_TAIL_MIDS_5B_NP as _V2_TAIL_MIDS_5B_NP,
)
from ._rd_curves import (
    _V2_TAIL_MIDS_6B_NP as _V2_TAIL_MIDS_6B_NP,
)
from ._rd_curves import (
    _V2_WIDTH_TO_LUT_NP as _V2_WIDTH_TO_LUT_NP,
)
from ._rd_curves import (
    _V2_WIDTH_TO_LUT_TUPLES as _V2_WIDTH_TO_LUT_TUPLES,
)
from ._rd_curves import (
    DEFAULT_FULL_ATTN_MIN_BPW as DEFAULT_FULL_ATTN_MIN_BPW,
)
from ._rd_curves import (
    DEFAULT_MOE_ESCAPE_HEADROOM_BPW as DEFAULT_MOE_ESCAPE_HEADROOM_BPW,
)
from ._rd_curves import (
    DEFAULT_MOE_W2_MIN_BPW as DEFAULT_MOE_W2_MIN_BPW,
)
from ._rd_curves import (
    DEFAULT_OUTLIER_GUARD_RATIO as DEFAULT_OUTLIER_GUARD_RATIO,
)
from ._rd_curves import (
    EscapeV2NonlinearCurves as EscapeV2NonlinearCurves,
)
from ._rd_curves import (
    _normalize_guard_ratio as _normalize_guard_ratio,
)
from ._rd_curves import (
    _quantize_v2_tail_width_np as _quantize_v2_tail_width_np,
)
from ._rd_curves import (
    _quantize_v2_tail_width_torch as _quantize_v2_tail_width_torch,
)
from ._rd_curves import (
    _v2_block_bytes_from_q_np as _v2_block_bytes_from_q_np,
)
from ._rd_curves import (
    _v2_block_bytes_from_q_torch as _v2_block_bytes_from_q_torch,
)
from ._rd_curves import (
    _v2_target_escape_bytes_from_bpw as _v2_target_escape_bytes_from_bpw,
)
from ._rd_curves import (
    compute_escape_v2_physical_stats_numpy as compute_escape_v2_physical_stats_numpy,
)
from ._rd_curves import (
    prepare_escape_v2_nonlinear_curves_numpy as prepare_escape_v2_nonlinear_curves_numpy,
)
from ._rd_curves import (
    solve_moe_pair_target_bpw as solve_moe_pair_target_bpw,
)
from ._rd_curves import (
    v2_zero_escape_floor_bpw as v2_zero_escape_floor_bpw,
)
from ._rd_v1 import (
    _NONNEG_INT7_ESC6_GRID_NP as _NONNEG_INT7_ESC6_GRID_NP,
)
from ._rd_v1 import (
    _NONNEG_INT7_ESC6_GRID_TUPLE as _NONNEG_INT7_ESC6_GRID_TUPLE,
)
from ._rd_v1 import (
    _NONNEG_INT7_ESC6_MIDS_NP as _NONNEG_INT7_ESC6_MIDS_NP,
)
from ._rd_v1 import (
    _NONNEG_INT7_ESC6_MIDS_TUPLE as _NONNEG_INT7_ESC6_MIDS_TUPLE,
)
from ._rd_v1 import (
    WATERFILL_ER_GRID as WATERFILL_ER_GRID,
)
from ._rd_v1 import (
    WATERFILL_GLOBAL_MULTS as WATERFILL_GLOBAL_MULTS,
)
from ._rd_v1 import (
    _fast_int7_esc6_mag_np as _fast_int7_esc6_mag_np,
)
from ._rd_v1 import (
    _q_max_for as _q_max_for,
)
from ._rd_v1 import (
    _quantize_grid_np as _quantize_grid_np,
)
from ._rd_v1 import (
    _quantize_grid_torch as _quantize_grid_torch,
)
from ._rd_v1 import (
    _rowwise_multi_quantile_torch as _rowwise_multi_quantile_torch,
)
from ._rd_v1 import (
    _solve_convex_waterfill_numpy as _solve_convex_waterfill_numpy,
)
from ._rd_v1 import (
    closed_form_row_scales_numpy as closed_form_row_scales_numpy,
)
from ._rd_v1 import (
    closed_form_row_scales_torch as closed_form_row_scales_torch,
)
from ._rd_v1 import (
    quantize_escape_rd_waterfill_numpy as quantize_escape_rd_waterfill_numpy,
)
from ._rd_v1 import (
    quantize_escape_rd_waterfill_torch as quantize_escape_rd_waterfill_torch,
)


def solve_escape_v2_nonlinear_from_curves_numpy(
    curves: EscapeV2NonlinearCurves,
    *,
    escape_target: float = 0.18,
    target_escape_bytes: int | None = None,
    target_bpw: float | None = None,
    chunk_rows: int = 512,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve Format v2 nonlinear Lagrangian water-filling (Steps 3–6) from precomputed curves."""
    w = curves.weight
    cs = curves.col_scales
    u_wc = curves.u_wc
    row_max_u = curves.row_max_u
    k_group = curves.k_group
    guard_ratio = curves.guard_ratio

    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if target_escape_bytes is not None and int(target_escape_bytes) < 0:
        raise ValueError(f"target_escape_bytes must be non-negative, got {target_escape_bytes}")

    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    if n_rows == 0 or n_cols == 0:
        q_empty = np.empty((n_rows, n_cols), dtype=np.int32)
        s_empty = np.ones((n_rows,), dtype=np.float32)
        if return_diagnostics:
            return q_empty, s_empty, {"sc_init": s_empty.copy(), "raw_cand_scale": s_empty.copy()}
        return q_empty, s_empty

    explicit_budget: int | None = None
    if target_escape_bytes is not None:
        explicit_budget = int(target_escape_bytes)
    elif target_bpw is not None:
        explicit_budget = _v2_target_escape_bytes_from_bpw(n_rows, n_cols, k_group, target_bpw)

    if (explicit_budget is not None and explicit_budget == 0) or (
        explicit_budget is None and escape_target == 0.0
    ):
        step_u = np.maximum(row_max_u / 7.0, 1e-8).astype(np.float32)
        q_out = np.clip(np.rint(u_wc / step_u[:, None]), -7.0, 7.0).astype(np.int32)
        s_opt, _ = closed_form_row_scales_numpy(
            w, q_out, cs, step_u, chunk_rows=max(chunk_rows, 512)
        )
        if return_diagnostics:
            return q_out, s_opt, {"sc_init": step_u, "raw_cand_scale": step_u, "byte_budget": 0}
        return q_out, s_opt

    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    cols_p = num_kb * k_group
    pad_cols = cols_p - n_cols
    m_cands = int(curves.s_mat.shape[1])
    best_gain_list = curves.best_gain_list
    d_main_all = curves.d_main_all
    s_mat = curves.s_mat

    # 3. Determine exact logical escape byte budget.
    if explicit_budget is not None:
        byte_budget = explicit_budget
    else:
        if curves.e_mat is None or curves.d_mat is None or curves.cc_bytes_mat is None:
            raise ValueError(
                "curves were prepared with compute_cc_baseline=False; provide "
                "target_escape_bytes or target_bpw, or prepare with compute_cc_baseline=True"
            )
        e_budget_cc = int(math.floor(float(escape_target) * float(n_rows * n_cols)))
        sel_cc = _solve_convex_waterfill_numpy(curves.e_mat, curves.d_mat, e_budget_cc)
        byte_budget = int(curves.cc_bytes_mat[np.arange(n_rows, dtype=np.int64), sel_cc].sum())

    # 4. Solve nonlinear Lagrangian water-filling via exact lambda bisection.
    row_ar = np.arange(n_rows, dtype=np.int64)
    b_vecs = [np.arange(g.shape[1], dtype=np.float64) for g in best_gain_list]

    def _solve_for_mu(mu: float) -> tuple[int, np.ndarray, np.ndarray]:
        j_row = np.empty((m_cands, n_rows), dtype=np.float64)
        b_star_all = np.empty((m_cands, num_blocks), dtype=np.int32)
        for m_idx in range(m_cands):
            g_m = best_gain_list[m_idx]
            if mu == 0.0:
                # Deterministic smallest-B tie-break at mu == 0.
                g_max = np.max(g_m, axis=1, keepdims=True)
                tol = np.maximum(np.abs(g_max) * 1e-6, 1e-12)
                is_best = np.isfinite(g_m) & (g_m >= g_max - tol)
                b_s = np.argmax(is_best, axis=1).astype(np.int32)
                max_net = g_m[np.arange(num_blocks), b_s].astype(np.float64)
            else:
                net = g_m.astype(np.float64) - mu * b_vecs[m_idx][None, :]
                b_s = np.argmax(net, axis=1).astype(np.int32)
                max_net = net[np.arange(num_blocks), b_s]
            b_star_all[m_idx] = b_s
            j_blk = d_main_all[m_idx] - max_net
            j_row[m_idx] = np.sum(j_blk.reshape(n_rows, num_kb), axis=1)
        m_star = np.argmin(j_row, axis=0)
        b_star_3d = b_star_all.reshape(m_cands, n_rows, num_kb)
        chosen_b = b_star_3d[m_star, row_ar, :].reshape(num_blocks)
        return int(np.sum(chosen_b)), m_star, chosen_b

    def _min_feasible_bytes_solution() -> tuple[int, np.ndarray, np.ndarray]:
        b_min_all = np.empty((m_cands, num_blocks), dtype=np.int32)
        b_row_sum = np.empty((m_cands, n_rows), dtype=np.int64)
        d_row_min = np.empty((m_cands, n_rows), dtype=np.float64)
        for m_idx in range(m_cands):
            g_m = best_gain_list[m_idx]
            b_min = np.argmax(np.isfinite(g_m), axis=1).astype(np.int32)
            b_min_all[m_idx] = b_min
            b_row_sum[m_idx] = np.sum(b_min.reshape(n_rows, num_kb), axis=1, dtype=np.int64)
            g_at_min = g_m[np.arange(num_blocks), b_min].astype(np.float64)
            d_row_min[m_idx] = np.sum(
                (d_main_all[m_idx] - g_at_min).reshape(n_rows, num_kb), axis=1
            )
        min_b_per_row = np.min(b_row_sum, axis=0, keepdims=True)
        d_masked = np.where(b_row_sum == min_b_per_row, d_row_min, np.inf)
        m_star = np.argmin(d_masked, axis=0)
        chosen_b = b_min_all.reshape(m_cands, n_rows, num_kb)[m_star, row_ar, :].reshape(num_blocks)
        return int(np.sum(chosen_b)), m_star, chosen_b

    b_at_0, m_star_0, b_star_0 = _solve_for_mu(0.0)
    if b_at_0 <= byte_budget:
        m_sel, b_sel = m_star_0, b_star_0
    else:
        min_tot_b, m_min, b_min = _min_feasible_bytes_solution()
        if min_tot_b >= byte_budget:
            m_sel, b_sel = m_min, b_min
        else:
            max_slope = 1e-12
            for g_m in best_gain_list:
                if g_m.shape[1] >= 2:
                    fin = g_m[:, 1:]
                    valid_fin = fin[np.isfinite(fin)]
                    if valid_fin.size > 0:
                        max_slope = max(max_slope, float(np.max(valid_fin)))
            mu_lo = 0.0
            mu_hi = max(max_slope * 2.0, 1e-12)
            best_feasible: tuple[int, np.ndarray, np.ndarray] = (min_tot_b, m_min, b_min)
            for _ in range(32):
                tot_hi, m_hi, b_hi = _solve_for_mu(mu_hi)
                if tot_hi <= byte_budget:
                    best_feasible = (tot_hi, m_hi, b_hi)
                    break
                mu_hi *= 4.0
                if mu_hi > 1e30:
                    break
            for _ in range(36):
                mu_mid = 0.5 * (mu_lo + mu_hi)
                if mu_mid == mu_lo or mu_mid == mu_hi:
                    break
                tot_mid, m_mid, b_mid = _solve_for_mu(mu_mid)
                if tot_mid <= byte_budget:
                    mu_hi = mu_mid
                    best_feasible = (tot_mid, m_mid, b_mid)
                else:
                    mu_lo = mu_mid
            _, m_sel, b_sel = best_feasible

    # 5. Fully vectorized reconstruction for the winning (m_sel, b_sel).
    sc_init = s_mat[row_ar, m_sel].astype(np.float32)
    raw_cand_scale = curves.cand_steps[row_ar, m_sel].astype(np.float32)
    b_sel_2d = b_sel.reshape(n_rows, num_kb)
    q_out = np.empty((n_rows, n_cols), dtype=np.int32)
    cs64 = cs.astype(np.float64)
    cs_pad64 = cs64 if pad_cols == 0 else np.pad(cs64, (0, pad_cols), constant_values=0.0)
    step_r = max(1, int(chunk_rows))

    for r0 in range(0, n_rows, step_r):
        r1 = min(n_rows, r0 + step_r)
        rn = r1 - r0
        n_blk_c = rn * num_kb

        w_c64 = w[r0:r1].astype(np.float64)
        u_c = u_wc[r0:r1]
        sc_r = sc_init[r0:r1]
        b_blk_c = b_sel_2d[r0:r1].reshape(n_blk_c)

        if pad_cols > 0:
            w_pad64 = np.pad(w_c64, ((0, 0), (0, pad_cols)), constant_values=0.0)
            u_pad = np.pad(u_c, ((0, 0), (0, pad_cols)), constant_values=0.0)
        else:
            w_pad64 = w_c64
            u_pad = u_c

        sc_2d = sc_r.astype(np.float64)[:, None] * cs_pad64[None, :]
        scaled = u_pad / np.maximum(sc_r[:, None], np.float32(1e-12))
        abs_sc = np.abs(scaled)
        neg_sc = scaled < 0.0
        q_main_2d = np.clip(np.rint(scaled), -7.0, 7.0).astype(np.int32)
        err_main_abs_2d = np.abs(w_pad64 - q_main_2d * sc_2d)
        if pad_cols > 0:
            err_main_abs_2d[:, n_cols:] = 0.0
        err_main_abs = err_main_abs_2d.reshape(n_blk_c, k_group)
        d_main_el = err_main_abs * err_main_abs

        mag6 = _fast_int7_esc6_mag_np(abs_sc, min_mag=8)
        q_esc6_2d = np.where(neg_sc, -mag6, mag6)
        err_6_abs_2d = np.abs(w_pad64 - q_esc6_2d * sc_2d)
        if pad_cols > 0:
            err_6_abs_2d[:, n_cols:] = 0.0
        err_6_abs = err_6_abs_2d.reshape(n_blk_c, k_group)

        tau_el_rec: np.ndarray | None = None
        if guard_ratio is not None:
            err_ref_abs = np.minimum(err_main_abs, err_6_abs)
            local_half_2d = np.where(
                abs_sc <= 15.5,
                0.5,
                np.where(abs_sc <= 31.0, 1.0, np.where(abs_sc <= 62.0, 2.0, 4.0)),
            ) * np.abs(sc_2d)
            if pad_cols > 0:
                local_half_2d[:, n_cols:] = 0.0
            tau_el_rec = guard_ratio * np.maximum(
                local_half_2d.reshape(n_blk_c, k_group), err_ref_abs
            ) + 1e-6 * np.abs(w_pad64).reshape(n_blk_c, k_group)

        # Evaluate each width at exact chosen b_blk_c; tie-break prefers narrower width (4 < 5 < 6).
        best_blk_gain = np.full((n_blk_c,), -np.inf, dtype=np.float64)
        q_blk_out = q_main_2d.reshape(n_blk_c, k_group).copy()
        blk_ar_c = np.arange(n_blk_c, dtype=np.intp)[:, None]
        col_rank_ar = np.arange(k_group, dtype=np.int32)[None, :]

        for w_bits in (4, 5, 6):
            if w_bits == 6:
                q_esc_w = q_esc6_2d.reshape(n_blk_c, k_group)
                err_w_abs = err_6_abs
            else:
                cap = 15 if w_bits == 4 else 30
                mag_w = np.minimum(mag6, cap)
                q_esc_w_2d = np.where(neg_sc, -mag_w, mag_w)
                q_esc_w = q_esc_w_2d.reshape(n_blk_c, k_group)
                err_w_abs_2d = np.abs(w_pad64 - q_esc_w_2d * sc_2d)
                if pad_cols > 0:
                    err_w_abs_2d[:, n_cols:] = 0.0
                err_w_abs = err_w_abs_2d.reshape(n_blk_c, k_group)
            gain_blk = np.maximum(d_main_el - err_w_abs * err_w_abs, 0.0)
            e_allow = np.minimum(k_group, (8 * b_blk_c) // w_bits)

            if tau_el_rec is not None:
                best_w_err = np.minimum(err_main_abs, err_w_abs)
                width_ok = (
                    np.ones((n_blk_c,), dtype=bool)
                    if w_bits == 6
                    else np.all(best_w_err <= tau_el_rec, axis=1)
                )
                mand_mask = (err_main_abs > tau_el_rec) & (err_w_abs < err_main_abs)
                mand_count = np.sum(mand_mask, axis=1, dtype=np.int32)
                feas = width_ok & (e_allow >= mand_count)
                row_max_g = np.max(gain_blk, axis=1, keepdims=True) + 1.0
                priority = np.where(mand_mask, row_max_g + gain_blk, gain_blk)
                eligible = mand_mask | (gain_blk > 0.0)
            else:
                feas = np.ones((n_blk_c,), dtype=bool)
                priority = gain_blk
                eligible = gain_blk > 0.0

            # Vectorized top-e_allow selection per block.
            order = np.argsort(-priority, axis=1, kind="stable")
            sorted_elig = eligible[blk_ar_c, order]
            sorted_gain = gain_blk[blk_ar_c, order]
            take_sorted = (col_rank_ar < e_allow[:, None]) & sorted_elig
            tot_gain = np.where(
                feas, np.sum(np.where(take_sorted, sorted_gain, 0.0), axis=1), -np.inf
            )

            improve = tot_gain > (best_blk_gain + 1e-12)
            if np.any(improve):
                best_blk_gain = np.where(improve, tot_gain, best_blk_gain)
                # Scatter take_sorted back to original column order only for improved blocks.
                imp_idx = np.flatnonzero(improve)
                imp_order = order[imp_idx]
                imp_take = take_sorted[imp_idx]
                q_imp = q_main_2d.reshape(n_blk_c, k_group)[imp_idx].copy()
                q_esc_imp = q_esc_w[imp_idx]
                take_orig = np.zeros((imp_idx.size, k_group), dtype=bool)
                take_orig[np.arange(imp_idx.size)[:, None], imp_order] = imp_take
                q_blk_out[imp_idx] = np.where(take_orig, q_esc_imp, q_imp)

        q_out[r0:r1] = q_blk_out.reshape(rn, cols_p)[:, :n_cols]

    # 6. Strictly non-inferior closed-form row scale refinement.
    s_opt, _ = closed_form_row_scales_numpy(w, q_out, cs, sc_init, chunk_rows=max(chunk_rows, 512))
    if return_diagnostics:
        return (
            q_out,
            s_opt,
            {
                "sc_init": sc_init,
                "raw_cand_scale": raw_cand_scale,
                "byte_budget": byte_budget,
            },
        )
    return q_out, s_opt


def allocate_escape_v2_nonlinear_numpy(
    weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    k_group: int = 256,
    escape_target: float = 0.18,
    target_escape_bytes: int | None = None,
    target_bpw: float | None = None,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear block-byte cost RD Water-filling with outlier saturation guard (CPU NumPy).

    Solves the exact Format v2 ``escape_int7_v2`` block-level Lagrangian problem:

        ``J_b(lambda) = min_{w in {4, 5, 6}, c_b} [D_b(c_b, w) + lambda * ceil(c_b * w / 8)]``

    across ``k_group``-element blocks (``k_group in {128, 256}``) and the 17 non-clipping
    candidate row steps, bisecting ``lambda*`` to hit the exact physical escape byte budget
    (either ``target_escape_bytes``, ``target_bpw``, or by default the exact v2 escape bytes of
    W064 ``C-convex`` at ``escape_target``).

    When ``outlier_guard_ratio`` (``gamma >= 1.0``) is set, every element ``j`` enforces a strict
    per-element local-step saturation guard ``|W_j - q_j*s*c_j| <= gamma * max(h_j, err_ref_j)``
    where ``h_j`` is the element's own quasi-logarithmic grid half-step (``0.5 / 1 / 2 / 4 * s*c``)
    and ``err_ref_j`` is its non-clipping 6-bit reference error: any tail width ``w`` that would
    saturate a high-energy outlier past its local ceiling is disallowed (forcing an upgrade to the
    narrowest guard-satisfying width), and any element whose main-plane error exceeds its ceiling
    is reserved as a mandatory escape (preventing a single large outlier from weakening protection
    for the rest of the block).

    Returns ``(q_int32, fused_row_scale_f32)`` followed by strictly non-inferior ``s_i*`` refit.
    """
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if target_escape_bytes is not None and int(target_escape_bytes) < 0:
        raise ValueError(f"target_escape_bytes must be non-negative, got {target_escape_bytes}")
    _normalize_guard_ratio(outlier_guard_ratio)

    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    if n_rows == 0 or n_cols == 0:
        return np.empty((n_rows, n_cols), dtype=np.int32), np.ones((n_rows,), dtype=np.float32)

    explicit_budget: int | None = None
    if target_escape_bytes is not None:
        explicit_budget = int(target_escape_bytes)
    elif target_bpw is not None:
        explicit_budget = _v2_target_escape_bytes_from_bpw(n_rows, n_cols, k_group, target_bpw)

    if (explicit_budget is not None and explicit_budget == 0) or (
        explicit_budget is None and escape_target == 0.0
    ):
        safe_cs = np.where(np.abs(cs) > 1e-12, cs, 1.0).astype(np.float32)
        u_wc = (w / safe_cs[None, :]).astype(np.float32)
        row_max_u = np.max(np.abs(u_wc), axis=1)
        step_u = np.maximum(row_max_u / 7.0, 1e-8).astype(np.float32)
        q_out = np.clip(np.rint(u_wc / step_u[:, None]), -7.0, 7.0).astype(np.int32)
        s_opt, _ = closed_form_row_scales_numpy(
            w, q_out, cs, step_u, chunk_rows=max(chunk_rows, 512)
        )
        return q_out, s_opt

    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    include_zero = escape_target < 0.01 or (
        explicit_budget is not None and explicit_budget < num_blocks
    )
    curves = prepare_escape_v2_nonlinear_curves_numpy(
        w,
        cs,
        k_group=k_group,
        escape_target=escape_target,
        outlier_guard_ratio=outlier_guard_ratio,
        include_zero_escape_cand=include_zero,
        compute_cc_baseline=(explicit_budget is None),
        chunk_rows=chunk_rows,
    )
    q_out, s_opt = solve_escape_v2_nonlinear_from_curves_numpy(
        curves,
        escape_target=escape_target,
        target_escape_bytes=target_escape_bytes,
        target_bpw=target_bpw,
        chunk_rows=chunk_rows,
    )
    return q_out, s_opt


def allocate_escape_v2_nonlinear_torch(
    weight: Any,
    col_scales: Any,
    *,
    k_group: int = 256,
    escape_target: float = 0.18,
    target_escape_bytes: int | None = None,
    target_bpw: float | None = None,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    chunk_rows: int = 512,
) -> tuple[Any, Any]:
    """Nonlinear block-byte cost RD Water-filling with outlier guard (PyTorch GPU/CPU).

    Returns ``(q_int8, fused_row_scale_f32)`` on the same device as ``weight``.
    """
    import torch  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if target_escape_bytes is not None and int(target_escape_bytes) < 0:
        raise ValueError(f"target_escape_bytes must be non-negative, got {target_escape_bytes}")
    guard_ratio = _normalize_guard_ratio(outlier_guard_ratio)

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

        safe_cs = torch.where(cs.abs() > 1e-12, cs, torch.ones_like(cs))
        u_wc = w / safe_cs.unsqueeze(0)
        abs_u = u_wc.abs()
        row_max_u = abs_u.amax(dim=1)
        min_step_u = torch.where(row_max_u > 0.0, row_max_u / 120.0, torch.ones_like(row_max_u))

        explicit_budget: int | None = None
        if target_escape_bytes is not None:
            explicit_budget = int(target_escape_bytes)
        elif target_bpw is not None:
            explicit_budget = _v2_target_escape_bytes_from_bpw(n_rows, n_cols, k_group, target_bpw)

        if (explicit_budget is not None and explicit_budget == 0) or (
            explicit_budget is None and escape_target == 0.0
        ):
            step_u = torch.clamp(row_max_u / 7.0, min=1e-8)
            q_out_f = torch.clamp(torch.round(u_wc / step_u.unsqueeze(1)), -7.0, 7.0)
            s_opt = closed_form_row_scales_torch(
                w, q_out_f, cs, step_u, chunk_rows=max(chunk_rows, 512)
            )
            return q_out_f.to(torch.int8), s_opt

        num_kb = (n_cols + k_group - 1) // k_group
        num_blocks = n_rows * num_kb
        cols_p = num_kb * k_group
        pad_cols = cols_p - n_cols

        mids_t = torch.tensor(_NONNEG_INT7_ESC6_MIDS_TUPLE, dtype=torch.float32, device=device)
        grid_t = torch.tensor(_NONNEG_INT7_ESC6_GRID_TUPLE, dtype=torch.float32, device=device)
        v2_luts_t = {
            w_bits: (
                torch.tensor(lut_tup, dtype=torch.float32, device=device),
                torch.tensor(mids_tup, dtype=torch.float32, device=device),
            )
            for w_bits, (lut_tup, mids_tup) in _V2_WIDTH_TO_LUT_TUPLES.items()
        }

        # 1. Build the 17 non-clipping candidate row steps (exact parity with W064 C-convex).
        probs = tuple(1.0 - er for er in WATERFILL_ER_GRID)
        q_vals = _rowwise_multi_quantile_torch(abs_u, probs, chunk_rows=max(chunk_rows, 1024))

        flat_abs = abs_u.reshape(-1)
        numel = int(flat_abs.numel())
        eff_er_anchor = float(escape_target) if escape_target > 0.0 else 0.18
        if numel <= 16_000_000:
            k_1based = min(max(int(round((1.0 - eff_er_anchor) * (numel - 1))) + 1, 1), numel)
            g_val = float(torch.kthvalue(flat_abs, k_1based).values.item())
        else:
            stride = (numel + 4_000_000 - 1) // 4_000_000
            sub = flat_abs[::stride]
            sub_n = int(sub.numel())
            k_1based = min(max(int(round((1.0 - eff_er_anchor) * (sub_n - 1))) + 1, 1), sub_n)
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
        if escape_target < 0.01 or (explicit_budget is not None and explicit_budget < num_blocks):
            cand_list.append(torch.maximum(row_max_u / 7.0, min_step_u))

        cand_steps = torch.stack(cand_list, dim=1)  # [N, M]
        m_cands = int(cand_steps.shape[1])

        max_b_possible = (k_group * 6 + 7) // 8
        b_grid_t = torch.arange(max_b_possible + 1, dtype=torch.long, device=device)
        e_cap_by_w_t = {
            w_bits: torch.clamp((8 * b_grid_t) // w_bits, max=k_group) for w_bits in (4, 5, 6)
        }

        cs64 = cs.to(dtype=torch.float64)
        if pad_cols > 0:
            cs_pad32 = torch.cat([cs, torch.zeros((pad_cols,), dtype=torch.float32, device=device)])
        else:
            cs_pad32 = cs

        e_mat_t = torch.empty((n_rows, m_cands), dtype=torch.int64, device=device)
        d_mat_t = torch.empty((n_rows, m_cands), dtype=torch.float64, device=device)
        cc_bytes_t = torch.empty((n_rows, m_cands), dtype=torch.int64, device=device)
        s_mat_t = torch.empty((n_rows, m_cands), dtype=torch.float32, device=device)
        d_main_all_t = torch.empty((m_cands, num_blocks), dtype=torch.float64, device=device)
        best_gain_list: list[Any] = []

        step_r = max(1, int(chunk_rows))
        neg_inf = float("-inf")

        for m_idx in range(m_cands):
            cand_gain_chunks: list[Any] = []
            cand_max_b = 0

            for r0 in range(0, n_rows, step_r):
                r1 = min(n_rows, r0 + step_r)
                rn = r1 - r0
                b0 = r0 * num_kb
                b1 = r1 * num_kb
                n_blk_c = b1 - b0

                w_c64 = w[r0:r1].to(dtype=torch.float64)
                u_c = u_wc[r0:r1]
                st_vec = cand_steps[r0:r1, m_idx]

                # 2a. Closed-form s_i* for candidate m + C-convex baseline metrics
                q_ref_c = _quantize_grid_torch(
                    u_c / st_vec.unsqueeze(1),
                    logical_bits=7,
                    escape_value_bits=6,
                    mids_t=mids_t,
                    grid_t=grid_t,
                )
                cq = q_ref_c.to(dtype=torch.float64) * cs64.unsqueeze(0)
                w_norm2 = torch.sum(w_c64 * w_c64, dim=1)
                num = torch.sum(w_c64 * cq, dim=1)
                den = torch.sum(cq * cq, dim=1)
                s0 = st_vec.to(dtype=torch.float64)
                valid_den = den > 1e-24
                safe_den = torch.where(valid_den, den, torch.ones_like(den))
                s1_f32 = torch.where(valid_den, num / safe_den, s0).to(dtype=torch.float32)
                s1 = s1_f32.to(dtype=torch.float64)
                d0 = torch.clamp(w_norm2 - 2.0 * s0 * num + (s0 * s0) * den, min=0.0)
                d1 = torch.clamp(w_norm2 - 2.0 * s1 * num + (s1 * s1) * den, min=0.0)
                use_s1 = valid_den & torch.isfinite(s1_f32) & (s1_f32 > 0.0) & (d1 < d0)
                s_opt_f32 = torch.where(use_s1, s1_f32, st_vec).to(dtype=torch.float32)
                s_mat_t[r0:r1, m_idx] = s_opt_f32
                e_mat_t[r0:r1, m_idx] = torch.sum(q_ref_c.abs() >= 8.0, dim=1, dtype=torch.int64)
                d_mat_t[r0:r1, m_idx] = torch.where(use_s1, d1, d0)

                if pad_cols > 0:
                    z_pad_f32 = torch.zeros((rn, pad_cols), dtype=torch.float32, device=device)
                    q_ref_pad = torch.cat([q_ref_c, z_pad_f32], dim=1)
                    w_pad32 = torch.cat([w[r0:r1], z_pad_f32], dim=1)
                    u_pad = torch.cat([u_c, z_pad_f32], dim=1)
                else:
                    q_ref_pad = q_ref_c
                    w_pad32 = w[r0:r1]
                    u_pad = u_c
                cc_bytes_t[r0:r1, m_idx] = _v2_block_bytes_from_q_torch(q_ref_pad, num_kb, k_group)

                # 2b. Exact block-level distortion reduction curves across w in {4, 5, 6} (FP32)
                sc_2d = s_opt_f32.unsqueeze(1) * cs_pad32.unsqueeze(0)
                scaled = u_pad / torch.clamp(s_opt_f32.unsqueeze(1), min=1e-12)

                q_main = torch.clamp(torch.round(scaled), -7.0, 7.0)
                err_main_abs_2d = (w_pad32 - q_main * sc_2d).abs()
                if pad_cols > 0:
                    err_main_abs_2d[:, n_cols:] = 0.0
                err_main_abs = err_main_abs_2d.reshape(n_blk_c, k_group)
                d_main_el = err_main_abs * err_main_abs
                d_main_all_t[m_idx, b0:b1] = d_main_el.sum(dim=1, dtype=torch.float64)

                tau_el_t: Any | None = None
                if guard_ratio is not None:
                    q_esc6_ref = _quantize_v2_tail_width_torch(scaled, 6, luts_t=v2_luts_t)
                    err_6_abs_2d = (w_pad32 - q_esc6_ref * sc_2d).abs()
                    if pad_cols > 0:
                        err_6_abs_2d[:, n_cols:] = 0.0
                    err_6_abs = err_6_abs_2d.reshape(n_blk_c, k_group)
                    err_ref_abs = torch.minimum(err_main_abs, err_6_abs)
                    abs_sc = scaled.abs()
                    local_half_2d = (
                        torch.where(
                            abs_sc <= 15.5,
                            0.5,
                            torch.where(
                                abs_sc <= 31.0,
                                1.0,
                                torch.where(abs_sc <= 62.0, 2.0, 4.0),
                            ),
                        )
                        * sc_2d.abs()
                    )
                    if pad_cols > 0:
                        local_half_2d[:, n_cols:] = 0.0
                    tau_el_t = guard_ratio * torch.maximum(
                        local_half_2d.reshape(n_blk_c, k_group), err_ref_abs
                    ) + 1e-6 * w_pad32.abs().reshape(n_blk_c, k_group)

                chunk_best_gain = torch.full(
                    (n_blk_c, max_b_possible + 1), neg_inf, dtype=torch.float32, device=device
                )
                chunk_max_b = 0
                zero_col = torch.zeros((n_blk_c, 1), dtype=torch.float32, device=device)

                for w_bits in (4, 5, 6):
                    q_esc_w = _quantize_v2_tail_width_torch(scaled, w_bits, luts_t=v2_luts_t)
                    err_w_abs_2d = (w_pad32 - q_esc_w * sc_2d).abs()
                    if pad_cols > 0:
                        err_w_abs_2d[:, n_cols:] = 0.0
                    err_w_abs = err_w_abs_2d.reshape(n_blk_c, k_group)
                    gain_blk = torch.clamp(d_main_el - err_w_abs * err_w_abs, min=0.0)
                    e_caps_t = e_cap_by_w_t[w_bits]

                    if tau_el_t is not None:
                        best_w_err = torch.minimum(err_main_abs, err_w_abs)
                        if w_bits == 6:
                            width_ok = torch.ones((n_blk_c,), dtype=torch.bool, device=device)
                        else:
                            width_ok = (best_w_err <= tau_el_t).all(dim=1)
                        mand_mask = (err_main_abs > tau_el_t) & (err_w_abs < err_main_abs)
                        mand_count = mand_mask.sum(dim=1, dtype=torch.long)
                        mand_gain = torch.where(
                            mand_mask, gain_blk, torch.zeros_like(gain_blk)
                        ).sum(dim=1)
                        opt_gain = torch.where(mand_mask, torch.zeros_like(gain_blk), gain_blk)
                        opt_sorted, _ = torch.sort(opt_gain, dim=1, descending=True)
                        opt_prefix = torch.cat([zero_col, torch.cumsum(opt_sorted, dim=1)], dim=1)

                        rem_slots = e_caps_t.unsqueeze(0) - mand_count.unsqueeze(1)
                        feas = width_ok.unsqueeze(1) & (rem_slots >= 0)
                        safe_rem = rem_slots.clamp(min=0, max=k_group)
                        gathered = opt_prefix.gather(1, safe_rem)
                        gain_at_b = torch.where(
                            feas,
                            mand_gain.unsqueeze(1) + gathered,
                            torch.full_like(gathered, neg_inf),
                        )

                        opt_pos = (opt_sorted > 0.0).sum(dim=1)
                        eff_max_e = int((mand_count + opt_pos).amax().item()) if n_blk_c > 0 else 0
                    else:
                        gain_sorted, _ = torch.sort(gain_blk, dim=1, descending=True)
                        prefix = torch.cat([zero_col, torch.cumsum(gain_sorted, dim=1)], dim=1)
                        gain_at_b = prefix.index_select(1, e_caps_t)
                        eff_max_e = (
                            int((gain_sorted > 0.0).sum(dim=1).amax().item()) if n_blk_c > 0 else 0
                        )

                    need_b = (min(k_group, eff_max_e) * w_bits + 7) // 8
                    if need_b > chunk_max_b:
                        chunk_max_b = need_b
                    chunk_best_gain = torch.maximum(chunk_best_gain, gain_at_b)

                if chunk_max_b > cand_max_b:
                    cand_max_b = chunk_max_b
                cand_gain_chunks.append(chunk_best_gain)

            b_cap_m = min(max_b_possible, cand_max_b)
            best_gain_m = torch.cat(
                [c[:, : b_cap_m + 1] for c in cand_gain_chunks], dim=0
            ).contiguous()
            best_gain_list.append(best_gain_m)

        # 3. Determine exact logical escape byte budget.
        if explicit_budget is not None:
            byte_budget = explicit_budget
        else:
            e_budget_cc = int(math.floor(float(escape_target) * float(n_rows * n_cols)))
            sel_cc_np = _solve_convex_waterfill_numpy(
                e_mat_t.cpu().numpy(), d_mat_t.cpu().numpy(), e_budget_cc
            )
            cc_bytes_np = cc_bytes_t.cpu().numpy()
            byte_budget = int(cc_bytes_np[np.arange(n_rows, dtype=np.int64), sel_cc_np].sum())

        # 4. Solve nonlinear Lagrangian water-filling on GPU via exact lambda bisection.
        row_ar_t = torch.arange(n_rows, dtype=torch.long, device=device)
        b_vecs_f32 = [
            torch.arange(int(g.shape[1]), dtype=torch.float32, device=device)
            for g in best_gain_list
        ]
        b_vecs_i64 = [
            torch.arange(int(g.shape[1]), dtype=torch.long, device=device) for g in best_gain_list
        ]

        def _solve_for_mu_torch(mu: float) -> tuple[int, Any, Any]:
            j_row = torch.empty((m_cands, n_rows), dtype=torch.float64, device=device)
            b_star_all = torch.empty((m_cands, num_blocks), dtype=torch.long, device=device)
            for m_idx in range(m_cands):
                g_m = best_gain_list[m_idx]
                w_len = int(g_m.shape[1])
                if mu == 0.0:
                    g_max = g_m.amax(dim=1, keepdim=True)
                    tol = torch.clamp(g_max.abs() * 1e-6, min=1e-12)
                    is_best = torch.isfinite(g_m) & (g_m >= g_max - tol)
                    b_s = torch.where(
                        is_best,
                        b_vecs_i64[m_idx].unsqueeze(0),
                        torch.full((1, w_len), w_len, dtype=torch.long, device=device),
                    ).amin(dim=1)
                    max_net = g_m.gather(1, b_s.unsqueeze(1)).squeeze(1).to(dtype=torch.float64)
                else:
                    net = g_m - float(mu) * b_vecs_f32[m_idx].unsqueeze(0)
                    max_net_f32, b_s = net.max(dim=1)
                    max_net = max_net_f32.to(dtype=torch.float64)
                b_star_all[m_idx] = b_s
                j_blk = d_main_all_t[m_idx] - max_net
                j_row[m_idx] = j_blk.reshape(n_rows, num_kb).sum(dim=1)
            m_star = j_row.argmin(dim=0)
            chosen_b = b_star_all.reshape(m_cands, n_rows, num_kb)[m_star, row_ar_t, :].reshape(
                num_blocks
            )
            return int(chosen_b.sum().item()), m_star, chosen_b

        def _min_feasible_bytes_solution_torch() -> tuple[int, Any, Any]:
            b_min_all = torch.empty((m_cands, num_blocks), dtype=torch.long, device=device)
            b_row_sum = torch.empty((m_cands, n_rows), dtype=torch.long, device=device)
            d_row_min = torch.empty((m_cands, n_rows), dtype=torch.float64, device=device)
            for m_idx in range(m_cands):
                g_m = best_gain_list[m_idx]
                w_len = int(g_m.shape[1])
                b_min = torch.where(
                    torch.isfinite(g_m),
                    b_vecs_i64[m_idx].unsqueeze(0),
                    torch.full((1, w_len), w_len, dtype=torch.long, device=device),
                ).amin(dim=1)
                b_min_all[m_idx] = b_min
                b_row_sum[m_idx] = b_min.reshape(n_rows, num_kb).sum(dim=1)
                g_at_min = g_m.gather(1, b_min.unsqueeze(1)).squeeze(1).to(dtype=torch.float64)
                d_row_min[m_idx] = (
                    (d_main_all_t[m_idx] - g_at_min).reshape(n_rows, num_kb).sum(dim=1)
                )
            min_b_per_row = b_row_sum.amin(dim=0, keepdim=True)
            d_masked = torch.where(
                b_row_sum == min_b_per_row,
                d_row_min,
                torch.full_like(d_row_min, float("inf")),
            )
            m_star = d_masked.argmin(dim=0)
            chosen_b = b_min_all.reshape(m_cands, n_rows, num_kb)[m_star, row_ar_t, :].reshape(
                num_blocks
            )
            return int(chosen_b.sum().item()), m_star, chosen_b

        b_at_0, m_star_0, b_star_0 = _solve_for_mu_torch(0.0)
        if b_at_0 <= byte_budget:
            m_sel, b_sel = m_star_0, b_star_0
        else:
            min_tot_b, m_min, b_min = _min_feasible_bytes_solution_torch()
            if min_tot_b >= byte_budget:
                m_sel, b_sel = m_min, b_min
            else:
                max_slope = 1e-12
                for g_m in best_gain_list:
                    if int(g_m.shape[1]) >= 2:
                        fin = g_m[:, 1:]
                        fin_mask = torch.isfinite(fin)
                        if bool(fin_mask.any().item()):
                            fin_max = float(
                                torch.where(fin_mask, fin, torch.zeros_like(fin)).amax().item()
                            )
                            max_slope = max(max_slope, fin_max)
                mu_lo = 0.0
                mu_hi = max(max_slope * 2.0, 1e-12)
                best_feasible_t: tuple[int, Any, Any] = (min_tot_b, m_min, b_min)
                for _ in range(32):
                    tot_hi, m_hi, b_hi = _solve_for_mu_torch(mu_hi)
                    if tot_hi <= byte_budget:
                        best_feasible_t = (tot_hi, m_hi, b_hi)
                        break
                    mu_hi *= 4.0
                    if mu_hi > 1e30:
                        break
                for _ in range(36):
                    mu_mid = 0.5 * (mu_lo + mu_hi)
                    if mu_mid == mu_lo or mu_mid == mu_hi:
                        break
                    tot_mid, m_mid, b_mid = _solve_for_mu_torch(mu_mid)
                    if tot_mid <= byte_budget:
                        mu_hi = mu_mid
                        best_feasible_t = (tot_mid, m_mid, b_mid)
                    else:
                        mu_lo = mu_mid
                _, m_sel, b_sel = best_feasible_t

        # Free curve tables before reconstruction to keep peak VRAM low.
        best_gain_list.clear()

        # 5. Fully vectorized GPU reconstruction for winning (m_sel, b_sel).
        sc_init = s_mat_t[row_ar_t, m_sel]
        b_sel_2d = b_sel.reshape(n_rows, num_kb)
        q_out_f = torch.empty((n_rows, n_cols), dtype=torch.float32, device=device)
        col_rank_t = torch.arange(k_group, dtype=torch.long, device=device).unsqueeze(0)

        for r0 in range(0, n_rows, step_r):
            r1 = min(n_rows, r0 + step_r)
            rn = r1 - r0
            n_blk_c = rn * num_kb

            w_c64 = w[r0:r1].to(dtype=torch.float64)
            u_c = u_wc[r0:r1]
            sc_r = sc_init[r0:r1]
            b_blk_c = b_sel_2d[r0:r1].reshape(n_blk_c)

            if pad_cols > 0:
                z_pad_f32 = torch.zeros((rn, pad_cols), dtype=torch.float32, device=device)
                w_pad32 = torch.cat([w[r0:r1], z_pad_f32], dim=1)
                u_pad = torch.cat([u_c, z_pad_f32], dim=1)
            else:
                w_pad32 = w[r0:r1]
                u_pad = u_c

            sc_2d = sc_r.unsqueeze(1) * cs_pad32.unsqueeze(0)
            scaled = u_pad / torch.clamp(sc_r.unsqueeze(1), min=1e-12)
            q_main_2d = torch.clamp(torch.round(scaled), -7.0, 7.0)
            err_main_abs_2d = (w_pad32 - q_main_2d * sc_2d).abs()
            if pad_cols > 0:
                err_main_abs_2d[:, n_cols:] = 0.0
            err_main_abs = err_main_abs_2d.reshape(n_blk_c, k_group)
            d_main_el = err_main_abs * err_main_abs

            tau_el_rec: Any | None = None
            if guard_ratio is not None:
                q_esc6_ref = _quantize_v2_tail_width_torch(scaled, 6, luts_t=v2_luts_t)
                err_6_abs_2d = (w_pad32 - q_esc6_ref * sc_2d).abs()
                if pad_cols > 0:
                    err_6_abs_2d[:, n_cols:] = 0.0
                err_6_abs = err_6_abs_2d.reshape(n_blk_c, k_group)
                err_ref_abs = torch.minimum(err_main_abs, err_6_abs)
                abs_sc = scaled.abs()
                local_half_2d = (
                    torch.where(
                        abs_sc <= 15.5,
                        0.5,
                        torch.where(
                            abs_sc <= 31.0,
                            1.0,
                            torch.where(abs_sc <= 62.0, 2.0, 4.0),
                        ),
                    )
                    * sc_2d.abs()
                )
                if pad_cols > 0:
                    local_half_2d[:, n_cols:] = 0.0
                tau_el_rec = guard_ratio * torch.maximum(
                    local_half_2d.reshape(n_blk_c, k_group), err_ref_abs
                ) + 1e-6 * w_pad32.abs().reshape(n_blk_c, k_group)

            best_blk_gain = torch.full((n_blk_c,), neg_inf, dtype=torch.float64, device=device)
            q_main_blk = q_main_2d.reshape(n_blk_c, k_group)
            q_blk_out = q_main_blk.clone()

            for w_bits in (4, 5, 6):
                q_esc_w = _quantize_v2_tail_width_torch(scaled, w_bits, luts_t=v2_luts_t).reshape(
                    n_blk_c, k_group
                )
                err_w_abs_2d = (w_pad32 - q_esc_w.reshape(rn, cols_p) * sc_2d).abs()
                if pad_cols > 0:
                    err_w_abs_2d[:, n_cols:] = 0.0
                err_w_abs = err_w_abs_2d.reshape(n_blk_c, k_group)
                gain_blk = torch.clamp(d_main_el - err_w_abs * err_w_abs, min=0.0)
                e_allow = torch.clamp((8 * b_blk_c) // w_bits, max=k_group)

                if tau_el_rec is not None:
                    best_w_err = torch.minimum(err_main_abs, err_w_abs)
                    width_ok = (
                        torch.ones((n_blk_c,), dtype=torch.bool, device=device)
                        if w_bits == 6
                        else (best_w_err <= tau_el_rec).all(dim=1)
                    )
                    mand_mask = (err_main_abs > tau_el_rec) & (err_w_abs < err_main_abs)
                    mand_count = mand_mask.sum(dim=1, dtype=torch.long)
                    feas = width_ok & (e_allow >= mand_count)
                    row_max_g = gain_blk.amax(dim=1, keepdim=True) + 1.0
                    priority = torch.where(mand_mask, row_max_g + gain_blk, gain_blk)
                    eligible = mand_mask | (gain_blk > 0.0)
                else:
                    feas = torch.ones((n_blk_c,), dtype=torch.bool, device=device)
                    priority = gain_blk
                    eligible = gain_blk > 0.0

                _, order = torch.sort(priority, dim=1, descending=True)
                sorted_elig = eligible.gather(1, order)
                sorted_gain = gain_blk.gather(1, order)
                take_sorted = (col_rank_t < e_allow.unsqueeze(1)) & sorted_elig
                tot_gain = torch.where(
                    feas,
                    torch.where(take_sorted, sorted_gain, torch.zeros_like(sorted_gain)).sum(
                        dim=1, dtype=torch.float64
                    ),
                    torch.full((n_blk_c,), neg_inf, dtype=torch.float64, device=device),
                )

                improve = tot_gain > (best_blk_gain + 1e-12)
                if bool(improve.any().item()):
                    best_blk_gain = torch.where(improve, tot_gain, best_blk_gain)
                    take_orig = torch.zeros((n_blk_c, k_group), dtype=torch.bool, device=device)
                    take_orig.scatter_(1, order, take_sorted)
                    cand_q_blk = torch.where(take_orig, q_esc_w, q_main_blk)
                    q_blk_out = torch.where(improve.unsqueeze(1), cand_q_blk, q_blk_out)

            q_out_f[r0:r1] = q_blk_out.reshape(rn, cols_p)[:, :n_cols]

        # 6. Strictly non-inferior closed-form row scale refinement.
        s_opt = closed_form_row_scales_torch(
            w, q_out_f, cs, sc_init, chunk_rows=max(chunk_rows, 512)
        )
        return q_out_f.to(torch.int8), s_opt


def allocate_escape_v2_nonlinear(
    weight: Any,
    col_scales: Any,
    *,
    k_group: int = 256,
    escape_target: float = 0.18,
    target_escape_bytes: int | None = None,
    target_bpw: float | None = None,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    chunk_rows: int = 512,
) -> tuple[Any, Any]:
    """Dispatch Format v2 nonlinear block-byte Water-filling to NumPy (CPU) or PyTorch (GPU/CPU)."""
    if type(weight).__module__.startswith("torch") and hasattr(weight, "detach"):
        return allocate_escape_v2_nonlinear_torch(
            weight,
            col_scales,
            k_group=k_group,
            escape_target=escape_target,
            target_escape_bytes=target_escape_bytes,
            target_bpw=target_bpw,
            outlier_guard_ratio=outlier_guard_ratio,
            chunk_rows=chunk_rows,
        )
    return allocate_escape_v2_nonlinear_numpy(
        weight,
        col_scales,
        k_group=k_group,
        escape_target=escape_target,
        target_escape_bytes=target_escape_bytes,
        target_bpw=target_bpw,
        outlier_guard_ratio=outlier_guard_ratio,
        chunk_rows=chunk_rows,
    )


__all__ = [
    "DEFAULT_FULL_ATTN_MIN_BPW",
    "DEFAULT_MOE_ESCAPE_HEADROOM_BPW",
    "DEFAULT_MOE_W2_MIN_BPW",
    "DEFAULT_OUTLIER_GUARD_RATIO",
    "WATERFILL_ER_GRID",
    "WATERFILL_GLOBAL_MULTS",
    "EscapeV2NonlinearCurves",
    "allocate_escape_v2_nonlinear",
    "allocate_escape_v2_nonlinear_numpy",
    "allocate_escape_v2_nonlinear_torch",
    "closed_form_row_scales_numpy",
    "closed_form_row_scales_torch",
    "compute_escape_v2_physical_stats_numpy",
    "prepare_escape_v2_nonlinear_curves_numpy",
    "quantize_escape_rd_waterfill_numpy",
    "quantize_escape_rd_waterfill_torch",
    "solve_escape_v2_nonlinear_from_curves_numpy",
    "solve_moe_pair_target_bpw",
    "v2_zero_escape_floor_bpw",
]
