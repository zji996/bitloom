"""Format v2 nonlinear block-byte RD curve estimation and physical stats helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32
from bitloom_core.format_v2 import ESCAPE_V2_PAGE_BLOCKS, padded_varstream_byte_len
from bitloom_core.schema import VALID_K_GROUPS

from ._rd_v1 import (
    WATERFILL_ER_GRID,
    WATERFILL_GLOBAL_MULTS,
    _fast_int7_esc6_mag_np,
    _quantize_grid_np,
)

# ---------------------------------------------------------------------------
# Format v2 ("0.2"): Nonlinear block-byte cost Water-filling + Outlier Guard
# ---------------------------------------------------------------------------

DEFAULT_OUTLIER_GUARD_RATIO: float = 1.5
DEFAULT_MOE_ESCAPE_HEADROOM_BPW: float = 0.12
DEFAULT_MOE_W2_MIN_BPW: float = 4.60
DEFAULT_FULL_ATTN_MIN_BPW: float = 4.60

_V2_POS_LUT_4B_NP = np.asarray(ESCAPE_INT7_POS_LUT32[:8], dtype=np.int32)
_V2_POS_LUT_5B_NP = np.asarray(ESCAPE_INT7_POS_LUT32[:16], dtype=np.int32)
_V2_POS_LUT_6B_NP = np.asarray(ESCAPE_INT7_POS_LUT32[:32], dtype=np.int32)

_V2_TAIL_MIDS_4B_NP = (0.5 * (_V2_POS_LUT_4B_NP[:-1] + _V2_POS_LUT_4B_NP[1:])).astype(np.float32)
_V2_TAIL_MIDS_5B_NP = (0.5 * (_V2_POS_LUT_5B_NP[:-1] + _V2_POS_LUT_5B_NP[1:])).astype(np.float32)
_V2_TAIL_MIDS_6B_NP = (0.5 * (_V2_POS_LUT_6B_NP[:-1] + _V2_POS_LUT_6B_NP[1:])).astype(np.float32)

_V2_WIDTH_TO_LUT_NP: dict[int, tuple[np.ndarray, np.ndarray]] = {
    4: (_V2_POS_LUT_4B_NP, _V2_TAIL_MIDS_4B_NP),
    5: (_V2_POS_LUT_5B_NP, _V2_TAIL_MIDS_5B_NP),
    6: (_V2_POS_LUT_6B_NP, _V2_TAIL_MIDS_6B_NP),
}

_V2_WIDTH_TO_LUT_TUPLES: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    w_bits: (
        tuple(float(x) for x in lut.tolist()),
        tuple(float(x) for x in mids.tolist()),
    )
    for w_bits, (lut, mids) in _V2_WIDTH_TO_LUT_NP.items()
}


def _normalize_guard_ratio(outlier_guard_ratio: float | None) -> float | None:
    if outlier_guard_ratio is None:
        return None
    val = float(outlier_guard_ratio)
    if math.isnan(val):
        raise ValueError("outlier_guard_ratio must not be NaN")
    if math.isinf(val):
        if val < 0.0:
            raise ValueError(f"outlier_guard_ratio must be >= 1.0 or None, got {val}")
        return None
    if val < 1.0:
        raise ValueError(f"outlier_guard_ratio must be >= 1.0 or None, got {val}")
    return val


def v2_zero_escape_floor_bpw(
    n_rows: int,
    n_cols: int,
    k_group: int,
    *,
    scale_bytes_per_row: int = 4,
) -> float:
    """Return the exact zero-escape physical bpw floor for an ``escape_int7_v2`` matrix."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    n_elem = int(n_rows) * int(n_cols)
    if n_elem <= 0:
        return 0.0
    num_kb = (int(n_cols) + int(k_group) - 1) // int(k_group)
    num_blocks = int(n_rows) * num_kb
    main_bytes = num_blocks * (int(k_group) // 8) * 4
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = int(n_rows) * int(scale_bytes_per_row)
    zero_esc_bytes = main_bytes + offset_bytes + scale_bytes + padded_varstream_byte_len(0)
    return (float(zero_esc_bytes) * 8.0) / float(n_elem)


def solve_moe_pair_target_bpw(
    hidden_size: int,
    intermediate_size: int,
    target_bpw: float,
    *,
    k_group: int = 256,
    min_escape_headroom: float = DEFAULT_MOE_ESCAPE_HEADROOM_BPW,
    w2_min_bpw: float = DEFAULT_MOE_W2_MIN_BPW,
    scale_bytes_per_row: int = 4,
) -> tuple[float, float]:
    """Solve floor-aware ``(bpw_w13, bpw_w2)`` targets for an MoE ``(W13, W2)`` pair.

    Narrow-``K`` ``W2`` (``[H, I]``) is protected above ``max(bpw_floor(K_w2) + headroom,
    w2_min_bpw)`` so padded narrow-``K`` projections (e.g. Gemma 4 ``K=704`` with floor
    ``4.4794 bpw``) never collapse to 0% escapes. Wider-``K`` ``W13`` (``[2*I, H]``) absorbs
    the offset via parameter-weighted conservation ``(2*I*H * bpw_w13 + H*I * bpw_w2) / (3*H*I)
    == target_bpw``, safely clamped above ``bpw_floor(K_w13) + headroom``.
    """
    t_bpw = float(target_bpw)
    if not math.isfinite(t_bpw) or t_bpw <= 0.0:
        raise ValueError(f"target_bpw must be positive and finite, got {target_bpw}")
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError(
            f"hidden_size and intermediate_size must be positive, "
            f"got ({hidden_size}, {intermediate_size})"
        )
    headroom = float(min_escape_headroom)
    if not math.isfinite(headroom) or headroom < 0.0:
        raise ValueError(f"min_escape_headroom must be finite and >= 0, got {min_escape_headroom}")
    floor_w13 = v2_zero_escape_floor_bpw(
        2 * int(intermediate_size),
        int(hidden_size),
        k_group,
        scale_bytes_per_row=scale_bytes_per_row,
    )
    floor_w2 = v2_zero_escape_floor_bpw(
        int(hidden_size),
        int(intermediate_size),
        k_group,
        scale_bytes_per_row=scale_bytes_per_row,
    )
    min_w2 = max(floor_w2 + headroom, float(w2_min_bpw))
    min_w13 = floor_w13 + headroom

    bpw_w2 = max(t_bpw, min_w2)
    bpw_w13_conserved = (3.0 * t_bpw - bpw_w2) / 2.0
    bpw_w13 = max(bpw_w13_conserved, min_w13)
    return (float(bpw_w13), float(bpw_w2))


def _v2_target_escape_bytes_from_bpw(
    n_rows: int,
    n_cols: int,
    k_group: int,
    target_bpw: float,
    *,
    scale_bytes_per_row: int = 4,
) -> int:
    """Convert target ``escape_int7_v2`` physical bpw to exact logical escape byte budget."""
    if target_bpw <= 0.0 or not math.isfinite(target_bpw):
        raise ValueError(f"target_bpw must be positive and finite, got {target_bpw}")
    n_elem = n_rows * n_cols
    if n_elem == 0:
        return 0
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    main_bytes = num_blocks * (k_group // 8) * 4
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = n_rows * scale_bytes_per_row
    total_budget_bytes = int(math.floor(float(target_bpw) * float(n_elem) / 8.0))
    avail_padded = max(0, total_budget_bytes - main_bytes - offset_bytes - scale_bytes)
    if avail_padded < 4:
        return 0
    # Largest logical L with padded_varstream_byte_len(L) = ((L + 3) // 4 + 1) * 4 <= avail_padded.
    return max(0, ((avail_padded // 4) - 1) * 4)


def compute_escape_v2_physical_stats_numpy(
    q_int: np.ndarray,
    *,
    k_group: int = 256,
    scale_bytes_per_row: int = 4,
) -> dict[str, Any]:
    """Compute bit-exact ``escape_int7_v2`` physical byte footprint and mode histogram."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    q = np.asarray(q_int, dtype=np.int32)
    if q.ndim != 2:
        raise ValueError(f"Expected 2D quantized matrix, got shape {q.shape}")
    n_rows, n_cols = int(q.shape[0]), int(q.shape[1])
    n_elem = n_rows * n_cols
    if n_elem == 0:
        return {
            "num_blocks": 0,
            "num_escapes": 0,
            "escape_rate": 0.0,
            "logical_escape_bytes": 0,
            "padded_escape_bytes": 0,
            "total_bytes": 0,
            "physical_bpw": 0.0,
            "mode_counts": (0, 0, 0),
        }

    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    pad_cols = num_kb * k_group - n_cols
    abs_q = np.abs(q)
    if pad_cols > 0:
        abs_q = np.pad(abs_q, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0)
    blk_abs = abs_q.reshape(num_blocks, k_group)
    esc_mask = blk_abs >= 8
    e_counts = np.sum(esc_mask, axis=1)
    max_abs = np.max(np.where(esc_mask, blk_abs, 0), axis=1)
    modes = np.where(max_abs <= 15, 0, np.where(max_abs <= 30, 1, 2))
    widths = modes + 4
    blk_bytes = (e_counts * widths + 7) // 8

    logical_esc_bytes = int(np.sum(blk_bytes))
    padded_esc_bytes = padded_varstream_byte_len(logical_esc_bytes)
    main_bytes = num_blocks * (k_group // 8) * 4
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = n_rows * scale_bytes_per_row
    total_bytes = main_bytes + padded_esc_bytes + offset_bytes + scale_bytes

    c4 = int(np.sum(modes == 0))
    c5 = int(np.sum(modes == 1))
    c6 = int(np.sum(modes == 2))
    num_esc = int(np.sum(e_counts))
    return {
        "num_blocks": num_blocks,
        "num_escapes": num_esc,
        "escape_rate": float(num_esc) / float(n_elem),
        "logical_escape_bytes": logical_esc_bytes,
        "padded_escape_bytes": padded_esc_bytes,
        "total_bytes": total_bytes,
        "physical_bpw": (float(total_bytes) * 8.0) / float(n_elem),
        "mode_counts": (c4, c5, c6),
    }


def _quantize_v2_tail_width_np(scaled: np.ndarray, width: int) -> np.ndarray:
    mag6 = _fast_int7_esc6_mag_np(np.abs(scaled), min_mag=8)
    if width == 4:
        mag = np.minimum(mag6, 15)
    elif width == 5:
        mag = np.minimum(mag6, 30)
    elif width == 6:
        mag = mag6
    else:
        pos_lut, mids = _V2_WIDTH_TO_LUT_NP[width]
        idx = np.searchsorted(mids, np.abs(scaled), side="right")
        mag = pos_lut[idx]
    return np.where(scaled < 0.0, -mag, mag).astype(np.int32)


def _quantize_v2_tail_width_torch(
    scaled: Any,
    width: int,
    *,
    luts_t: dict[int, tuple[Any, Any]] | None = None,
) -> Any:
    import torch  # noqa: PLC0415

    if luts_t is not None:
        pos_lut_t, mids_t = luts_t[width]
    else:
        lut_tup, mids_tup = _V2_WIDTH_TO_LUT_TUPLES[width]
        pos_lut_t = torch.tensor(lut_tup, dtype=torch.float32, device=scaled.device)
        mids_t = torch.tensor(mids_tup, dtype=torch.float32, device=scaled.device)
    idx = torch.bucketize(scaled.abs(), mids_t, right=True)
    mag = pos_lut_t[idx]
    return torch.where(scaled < 0.0, -mag, mag)


def _v2_block_bytes_from_q_np(q_pad: np.ndarray, num_kb: int, k_group: int) -> np.ndarray:
    """Compute per-row exact ``escape_int7_v2`` logical escape bytes for padded ``q_pad``."""
    n_rows = int(q_pad.shape[0])
    blk_abs = np.abs(q_pad).reshape(n_rows, num_kb, k_group)
    esc_mask = blk_abs >= 8
    e_counts = np.sum(esc_mask, axis=2)
    max_abs = np.max(np.where(esc_mask, blk_abs, 0), axis=2)
    widths = np.where(max_abs <= 15, 4, np.where(max_abs <= 30, 5, 6))
    blk_bytes = (e_counts * widths + 7) // 8
    return np.sum(blk_bytes, axis=1, dtype=np.int64)


def _v2_block_bytes_from_q_torch(q_pad: Any, num_kb: int, k_group: int) -> Any:
    """Compute per-row exact ``escape_int7_v2`` logical escape bytes (PyTorch)."""
    import torch  # noqa: PLC0415

    n_rows = int(q_pad.shape[0])
    blk_abs = q_pad.abs().reshape(n_rows, num_kb, k_group)
    esc_mask = blk_abs >= 8.0
    e_counts = esc_mask.sum(dim=2, dtype=torch.int64)
    max_abs = torch.where(esc_mask, blk_abs, torch.zeros_like(blk_abs)).amax(dim=2)
    widths = torch.where(
        max_abs <= 15.0,
        torch.full_like(e_counts, 4),
        torch.where(max_abs <= 30.0, torch.full_like(e_counts, 5), torch.full_like(e_counts, 6)),
    )
    blk_bytes = (e_counts * widths + 7) // 8
    return blk_bytes.sum(dim=1, dtype=torch.int64)


@dataclass
class EscapeV2NonlinearCurves:
    """Precomputed per-block rate-distortion gain curves for Format v2 nonlinear water-filling.

    Independent of ``target_bpw`` / ``target_escape_bytes`` so callers sweeping multiple
    rate targets (or packing dual Silver tiers from the same weight matrix) pay Step 1–2
    cost once and only re-run Step 3–6 Lagrangian bisection and reconstruction.
    """

    weight: np.ndarray
    col_scales: np.ndarray
    u_wc: np.ndarray
    row_max_u: np.ndarray
    cand_steps: np.ndarray
    s_mat: np.ndarray
    e_mat: np.ndarray | None
    d_mat: np.ndarray | None
    cc_bytes_mat: np.ndarray | None
    d_main_all: np.ndarray
    best_gain_list: list[np.ndarray]
    k_group: int
    guard_ratio: float | None
    escape_target_anchor: float


def prepare_escape_v2_nonlinear_curves_numpy(
    weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    k_group: int = 256,
    escape_target: float = 0.18,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    include_zero_escape_cand: bool = False,
    compute_cc_baseline: bool = True,
    chunk_rows: int = 512,
) -> EscapeV2NonlinearCurves:
    """Precompute Format v2 nonlinear block-byte gain curves (Steps 1–2) on CPU NumPy."""
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    guard_ratio = _normalize_guard_ratio(outlier_guard_ratio)

    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    if n_rows == 0 or n_cols == 0:
        empty_f32 = np.empty((n_rows, 0), dtype=np.float32)
        return EscapeV2NonlinearCurves(
            weight=w,
            col_scales=cs,
            u_wc=np.empty((n_rows, n_cols), dtype=np.float32),
            row_max_u=np.zeros((n_rows,), dtype=np.float32),
            cand_steps=empty_f32,
            s_mat=empty_f32,
            e_mat=None,
            d_mat=None,
            cc_bytes_mat=None,
            d_main_all=np.empty((0, 0), dtype=np.float64),
            best_gain_list=[],
            k_group=k_group,
            guard_ratio=guard_ratio,
            escape_target_anchor=float(escape_target),
        )

    safe_cs = np.where(np.abs(cs) > 1e-12, cs, 1.0).astype(np.float32)
    u_wc = (w / safe_cs[None, :]).astype(np.float32)
    abs_u = np.abs(u_wc)
    row_max_u = np.max(abs_u, axis=1)
    min_step_u = np.where(row_max_u > 0.0, row_max_u / 120.0, 1.0).astype(np.float32)

    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    cols_p = num_kb * k_group
    pad_cols = cols_p - n_cols

    # 1. Build the 17 non-clipping candidate row steps (exact parity with W064 C-convex).
    probs = 1.0 - np.array(WATERFILL_ER_GRID, dtype=np.float64)
    q_vals = np.quantile(abs_u, probs, axis=1).astype(np.float32)

    flat_abs = abs_u.ravel()
    eff_er_anchor = float(escape_target) if escape_target > 0.0 else 0.18
    k_glob = min(
        max(int(round((1.0 - eff_er_anchor) * (flat_abs.size - 1))), 0),
        flat_abs.size - 1,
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
    if include_zero_escape_cand or escape_target < 0.01:
        cand_list.append(np.maximum(row_max_u / 7.0, min_step_u).astype(np.float32))

    cand_steps = np.stack(cand_list, axis=1)  # [N, M]
    m_cands = int(cand_steps.shape[1])

    max_b_possible = (k_group * 6 + 7) // 8
    b_grid_full = np.arange(max_b_possible + 1, dtype=np.int32)
    e_cap_by_w = {w_bits: np.minimum(k_group, (8 * b_grid_full) // w_bits) for w_bits in (4, 5, 6)}

    cs64 = cs.astype(np.float64)
    cs_pad64 = cs64 if pad_cols == 0 else np.pad(cs64, (0, pad_cols), constant_values=0.0)

    # 2. Evaluate closed-form s_mat [N, M], optional C-convex baseline stats, and block curves.
    e_mat = np.empty((n_rows, m_cands), dtype=np.int64) if compute_cc_baseline else None
    d_mat = np.empty((n_rows, m_cands), dtype=np.float64) if compute_cc_baseline else None
    cc_bytes_mat = np.empty((n_rows, m_cands), dtype=np.int64) if compute_cc_baseline else None
    s_mat = np.empty((n_rows, m_cands), dtype=np.float32)
    d_main_all = np.empty((m_cands, num_blocks), dtype=np.float64)
    best_gain_list: list[np.ndarray] = []

    step_r = max(1, int(chunk_rows))
    for m_idx in range(m_cands):
        cand_gain_chunks: list[np.ndarray] = []
        cand_max_b = 0

        for r0 in range(0, n_rows, step_r):
            r1 = min(n_rows, r0 + step_r)
            b0 = r0 * num_kb
            b1 = r1 * num_kb
            n_blk_c = b1 - b0

            w_c64 = w[r0:r1].astype(np.float64)
            u_c = u_wc[r0:r1]
            st_vec = cand_steps[r0:r1, m_idx]

            # 2a. Closed-form s_i* for candidate m + optional C-convex baseline metrics
            q_ref_c = _quantize_grid_np(u_c / st_vec[:, None], logical_bits=7, escape_value_bits=6)
            cq = q_ref_c.astype(np.float64) * cs64[None, :]
            w_norm2 = np.sum(w_c64 * w_c64, axis=1)
            num = np.sum(w_c64 * cq, axis=1)
            den = np.sum(cq * cq, axis=1)
            s0 = st_vec.astype(np.float64)
            safe_den = np.where(den > 1e-24, den, 1.0)
            s1_f32 = np.where(den > 1e-24, num / safe_den, s0).astype(np.float32)
            s1 = s1_f32.astype(np.float64)
            d0 = np.maximum(0.0, w_norm2 - 2.0 * s0 * num + (s0 * s0) * den)
            d1 = np.maximum(0.0, w_norm2 - 2.0 * s1 * num + (s1 * s1) * den)
            use_s1 = (den > 1e-24) & np.isfinite(s1_f32) & (s1_f32 > 0.0) & (d1 < d0)
            s_opt_f32 = np.where(use_s1, s1_f32, st_vec).astype(np.float32)
            s_mat[r0:r1, m_idx] = s_opt_f32
            if e_mat is not None and d_mat is not None and cc_bytes_mat is not None:
                e_mat[r0:r1, m_idx] = np.sum(np.abs(q_ref_c) >= 8, axis=1)
                d_mat[r0:r1, m_idx] = np.where(use_s1, d1, d0)

            if pad_cols > 0:
                w_pad64 = np.pad(w_c64, ((0, 0), (0, pad_cols)), constant_values=0.0)
                u_pad = np.pad(u_c, ((0, 0), (0, pad_cols)), constant_values=0.0)
                if cc_bytes_mat is not None:
                    q_ref_pad = np.pad(q_ref_c, ((0, 0), (0, pad_cols)), constant_values=0)
                    cc_bytes_mat[r0:r1, m_idx] = _v2_block_bytes_from_q_np(
                        q_ref_pad, num_kb, k_group
                    )
            else:
                w_pad64 = w_c64
                u_pad = u_c
                if cc_bytes_mat is not None:
                    cc_bytes_mat[r0:r1, m_idx] = _v2_block_bytes_from_q_np(q_ref_c, num_kb, k_group)

            # 2b. Exact block-level distortion reduction curves across w in {4, 5, 6}.
            # Prefix LUT property: mag4 = min(mag6, 15), mag5 = min(mag6, 30) (bit-exact).
            sc_row64 = s_opt_f32.astype(np.float64)
            sc_2d = sc_row64[:, None] * cs_pad64[None, :]
            scaled = u_pad / np.maximum(s_opt_f32[:, None], np.float32(1e-12))
            abs_sc = np.abs(scaled)
            neg_sc = scaled < 0.0

            q_main = np.clip(np.rint(scaled), -7.0, 7.0).astype(np.int32)
            err_main_abs_2d = np.abs(w_pad64 - q_main * sc_2d)
            if pad_cols > 0:
                err_main_abs_2d[:, n_cols:] = 0.0
            err_main_abs = err_main_abs_2d.reshape(n_blk_c, k_group)
            d_main_el = err_main_abs * err_main_abs
            d_main_all[m_idx, b0:b1] = np.sum(d_main_el, axis=1)

            mag6 = _fast_int7_esc6_mag_np(abs_sc, min_mag=8)
            q_esc6_2d = np.where(neg_sc, -mag6, mag6)
            err_6_abs_2d = np.abs(w_pad64 - q_esc6_2d * sc_2d)
            if pad_cols > 0:
                err_6_abs_2d[:, n_cols:] = 0.0
                mag6[:, n_cols:] = 0
            err_6_abs = err_6_abs_2d.reshape(n_blk_c, k_group)
            mag6_blk = mag6.reshape(n_blk_c, k_group)
            blk_max_mag6 = np.max(mag6_blk, axis=1)

            tau_el: np.ndarray | None = None
            if guard_ratio is not None:
                err_ref_abs = np.minimum(err_main_abs, err_6_abs)
                local_half_2d = np.where(
                    abs_sc <= 15.5,
                    0.5,
                    np.where(abs_sc <= 31.0, 1.0, np.where(abs_sc <= 62.0, 2.0, 4.0)),
                ) * np.abs(sc_2d)
                if pad_cols > 0:
                    local_half_2d[:, n_cols:] = 0.0
                local_half = local_half_2d.reshape(n_blk_c, k_group)
                tau_el = guard_ratio * np.maximum(local_half, err_ref_abs) + 1e-6 * np.abs(
                    w_pad64
                ).reshape(n_blk_c, k_group)

            chunk_best_gain = np.full((n_blk_c, max_b_possible + 1), -np.inf, dtype=np.float32)
            chunk_max_b = 0
            blk_ar = np.arange(n_blk_c, dtype=np.intp)[:, None]

            # Evaluate w=6 first so blocks with blk_max_mag6 <= 15 (or <= 30) reuse w=6
            # sorted prefix sums directly with zero recomputation (100% bit-exact).
            gain_blk_6 = np.maximum(d_main_el - err_6_abs * err_6_abs, 0.0)
            e_caps_6 = e_cap_by_w[6]
            if tau_el is not None:
                mand_mask_6 = (err_main_abs > tau_el) & (err_6_abs < err_main_abs)
                mand_count_6 = np.sum(mand_mask_6, axis=1, dtype=np.int32)
                mand_gain_6 = np.sum(np.where(mand_mask_6, gain_blk_6, 0.0), axis=1)
                opt_gain_6 = np.where(mand_mask_6, 0.0, gain_blk_6)
                opt_sorted_6 = np.sort(opt_gain_6, axis=1)[:, ::-1]
                opt_prefix_6 = np.zeros((n_blk_c, k_group + 1), dtype=np.float64)
                np.cumsum(opt_sorted_6, axis=1, out=opt_prefix_6[:, 1:])

                rem_slots_6 = e_caps_6[None, :] - mand_count_6[:, None]
                feas_6 = rem_slots_6 >= 0
                safe_rem_6 = np.clip(rem_slots_6, 0, k_group)
                gain_at_b_6 = np.where(
                    feas_6,
                    mand_gain_6[:, None] + opt_prefix_6[blk_ar, safe_rem_6],
                    -np.inf,
                ).astype(np.float32)
                opt_pos_6 = np.sum(opt_sorted_6 > 0.0, axis=1)
                eff_max_e_6 = int(np.max(mand_count_6 + opt_pos_6)) if n_blk_c > 0 else 0
            else:
                gain_sorted_6 = np.sort(gain_blk_6, axis=1)[:, ::-1]
                opt_prefix_6 = np.zeros((n_blk_c, k_group + 1), dtype=np.float64)
                np.cumsum(gain_sorted_6, axis=1, out=opt_prefix_6[:, 1:])
                gain_at_b_6 = opt_prefix_6[:, e_caps_6].astype(np.float32)
                opt_pos_6 = np.sum(gain_sorted_6 > 0.0, axis=1)
                eff_max_e_6 = int(np.max(opt_pos_6)) if n_blk_c > 0 else 0

            chunk_max_b = max(chunk_max_b, (min(k_group, eff_max_e_6) * 6 + 7) // 8)
            chunk_best_gain = np.maximum(chunk_best_gain, gain_at_b_6)

            w_blk_64 = w_pad64.reshape(n_blk_c, k_group)
            sc_blk_64 = sc_2d.reshape(n_blk_c, k_group)
            neg_blk = neg_sc.reshape(n_blk_c, k_group)

            for w_bits, cap in ((4, 15), (5, 30)):
                e_caps = e_cap_by_w[w_bits]
                same_idx = np.flatnonzero(blk_max_mag6 <= cap)
                if same_idx.size > 0:
                    if tau_el is not None:
                        rem_s = e_caps[None, :] - mand_count_6[same_idx, None]
                        feas_s = rem_s >= 0
                        safe_rem_s = np.clip(rem_s, 0, k_group)
                        gain_s = np.where(
                            feas_s,
                            mand_gain_6[same_idx, None]
                            + opt_prefix_6[same_idx[:, None], safe_rem_s],
                            -np.inf,
                        ).astype(np.float32)
                    else:
                        gain_s = opt_prefix_6[same_idx][:, e_caps].astype(np.float32)
                    chunk_best_gain[same_idx] = np.maximum(chunk_best_gain[same_idx], gain_s)

                diff_idx = np.flatnonzero(blk_max_mag6 > cap)
                if diff_idx.size > 0:
                    mag_d = np.minimum(mag6_blk[diff_idx], cap)
                    q_esc_d = np.where(neg_blk[diff_idx], -mag_d, mag_d)
                    err_w_d = np.abs(w_blk_64[diff_idx] - q_esc_d * sc_blk_64[diff_idx])
                    if pad_cols > 0:
                        # Zero out any padded tail columns in the last block of each row.
                        valid_blk = np.ones((n_blk_c, k_group), dtype=bool)
                        valid_blk.reshape(r1 - r0, cols_p)[:, n_cols:] = False
                        err_w_d = np.where(valid_blk[diff_idx], err_w_d, 0.0)
                    err_main_d = err_main_abs[diff_idx]
                    d_main_d = d_main_el[diff_idx]

                    if tau_el is not None:
                        tau_d = tau_el[diff_idx]
                        best_w_err_d = np.minimum(err_main_d, err_w_d)
                        ok_local = np.flatnonzero(np.all(best_w_err_d <= tau_d, axis=1))
                        if ok_local.size > 0:
                            ok_blk = diff_idx[ok_local]
                            err_w_ok = err_w_d[ok_local]
                            err_m_ok = err_main_d[ok_local]
                            tau_ok = tau_d[ok_local]
                            gain_ok = np.maximum(d_main_d[ok_local] - err_w_ok * err_w_ok, 0.0)
                            mand_m = (err_m_ok > tau_ok) & (err_w_ok < err_m_ok)
                            mand_c = np.sum(mand_m, axis=1, dtype=np.int32)
                            mand_g = np.sum(np.where(mand_m, gain_ok, 0.0), axis=1)
                            opt_g = np.where(mand_m, 0.0, gain_ok)
                            opt_s = np.sort(opt_g, axis=1)[:, ::-1]
                            opt_p = np.zeros((ok_local.size, k_group + 1), dtype=np.float64)
                            np.cumsum(opt_s, axis=1, out=opt_p[:, 1:])
                            rem_ok = e_caps[None, :] - mand_c[:, None]
                            feas_ok = rem_ok >= 0
                            safe_rem_ok = np.clip(rem_ok, 0, k_group)
                            ok_ar = np.arange(ok_local.size, dtype=np.intp)[:, None]
                            gain_d_b = np.where(
                                feas_ok,
                                mand_g[:, None] + opt_p[ok_ar, safe_rem_ok],
                                -np.inf,
                            ).astype(np.float32)
                            chunk_best_gain[ok_blk] = np.maximum(chunk_best_gain[ok_blk], gain_d_b)
                    else:
                        gain_d = np.maximum(d_main_d - err_w_d * err_w_d, 0.0)
                        gain_s_d = np.sort(gain_d, axis=1)[:, ::-1]
                        pref_d = np.zeros((diff_idx.size, k_group + 1), dtype=np.float64)
                        np.cumsum(gain_s_d, axis=1, out=pref_d[:, 1:])
                        gain_d_b = pref_d[:, e_caps].astype(np.float32)
                        chunk_best_gain[diff_idx] = np.maximum(chunk_best_gain[diff_idx], gain_d_b)

            if chunk_max_b > cand_max_b:
                cand_max_b = chunk_max_b
            cand_gain_chunks.append(chunk_best_gain)

        b_cap_m = min(max_b_possible, cand_max_b)
        best_gain_m = np.concatenate([c[:, : b_cap_m + 1] for c in cand_gain_chunks], axis=0)
        best_gain_list.append(best_gain_m)

    return EscapeV2NonlinearCurves(
        weight=w,
        col_scales=cs,
        u_wc=u_wc,
        row_max_u=row_max_u,
        cand_steps=cand_steps,
        s_mat=s_mat,
        e_mat=e_mat,
        d_mat=d_mat,
        cc_bytes_mat=cc_bytes_mat,
        d_main_all=d_main_all,
        best_gain_list=best_gain_list,
        k_group=k_group,
        guard_ratio=guard_ratio,
        escape_target_anchor=float(escape_target),
    )
