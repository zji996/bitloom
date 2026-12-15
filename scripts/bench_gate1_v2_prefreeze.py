#!/usr/bin/env python3
"""Gate 1 pre-freeze ablations for BitLoom Format v2 ("0.2").

Runs the three fast (< 5 min, pure CPU + NumPy) pre-freeze validation experiments recommended
before freezing Format v2 and launching W066 fused CUDA kernels:

1. **Block-level true physical byte cost nonlinear Water-filling** (``escape_int7_v2``):
   Compares W064 ``C-convex`` (linear ``6 * lambda`` escape-count cost) against true v2 block byte
   cost ``J_b(lambda) = min_{w in {4,5,6}, e} [D_b(w, e) + 8*lambda*ceil(w*e/8)]`` at matched
   exact ``escape_int7_v2`` physical bpw (including fused 64-block/page offsets + 4B guard word),
   measuring ``delta SQNR`` and ``P99 / max`` error.
2. **``bitmap_bf16_v2`` real block-level ``L3_count`` & identical-Raw8 coverage**:
   Measures exact block rates of ``L3 == 0``, ``L3 == 1``, ``L3 <= 1``, ``L3 >= 2 & all identical``,
   total rank-free coverage (``unique_L3 <= 1``), and paired 2-block warp rank-free rates across
   real embeddings, lm_head, PLE n-gram, draft heads, and Super Experts.
3. **BF16 merged stream candidate ``[packed L2][pos0, raw0]...`` (64 blocks/page) vs dual-stream
   ``bitmap_bf16_v2`` (256 blocks/page)**:
   Measures exact physical bpw difference, observed/P99/worst single-block record bytes, and page
   local offset headroom to issue an objective W066 B-series inclusion verdict.

Usage:
  # Synthetic pure-CPU smoke test (< 2 s, used by unit tests):
  python3 scripts/bench_gate1_v2_prefreeze.py --synthetic-smoke --out-json /tmp/smoke.json

  # Real checkpoints (streaming safetensors slice reads, strictly sanitized output):
  python3 scripts/bench_gate1_v2_prefreeze.py \\
      --qwen35-4b <PATH_TO_QWEN35_4B> \\
      --gemma4-26b <PATH_TO_GEMMA4_26B> \\
      --qwen4-35b <PATH_TO_QWEN4_35B> \\
      --zlab-dflash <PATH_TO_ZLAB_DFLASH_SAFETENSORS> \\
      --out-json benchmarks/data/2026-12-13-gate1-v2-prefreeze-ablations.json \\
      --out-md benchmarks/results/2026-12-13-gate1-v2-prefreeze-ablations.md
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    BITMAP_V2_PER_MATRIX_DICT_MAX_COLS,
    BITMAP_V2_TOTAL_DICT_SIZE,
    ESCAPE_V2_PAGE_BLOCKS,
    HIERARCHICAL_PAGE_BLOCKS,
    padded_varstream_byte_len,
)
from bitloom_packer.encoders.escape_int6 import quantize_to_escape_grid_numpy  # noqa: E402
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    discover_safetensors_shards,
    float32_to_bf16_u16,
    load_safetensor_entry,
    read_safetensors_header,
)
from bitloom_packer.transforms.sinq import sinq_normalize  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers & exact physical bit-cost accounting
# ---------------------------------------------------------------------------

_POS_LUT_4B = np.asarray(ESCAPE_INT7_POS_LUT32[:8], dtype=np.float32)  # 8..15
_POS_LUT_5B = np.asarray(ESCAPE_INT7_POS_LUT32[:16], dtype=np.float32)  # 8..30
_POS_LUT_6B = np.asarray(ESCAPE_INT7_POS_LUT32[:32], dtype=np.float32)  # 8..120
_WIDTH_TO_POS_LUT: dict[int, np.ndarray] = {4: _POS_LUT_4B, 5: _POS_LUT_5B, 6: _POS_LUT_6B}
_MERGED_BF16_PAGE_BLOCKS = 64
_MERGED_BF16_THEORETICAL_MAX_BYTES = 96 + 256 * 2  # 608 B for k_group=256


def _r(val: float, digits: int = 4) -> float:
    return round(float(val), digits)


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = np.asarray(ref, dtype=np.float64)
    err64 = ref64 - np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(ref64 * ref64))
    noise = float(np.sum(err64 * err64))
    if sig <= 0.0:
        return 0.0
    if noise <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(sig / noise))


def _effective_k_group(n_cols: int, k_group: int = 256) -> int:
    return 128 if (n_cols <= 128 and k_group == 256) else k_group


def closed_form_row_scales(
    w: np.ndarray,
    q_int: np.ndarray,
    col_scales: np.ndarray,
    fallback_s: np.ndarray,
) -> np.ndarray:
    """Exact closed-form optimal row scale s_i* for fixed (q, col_scales)."""
    w64 = np.asarray(w, dtype=np.float64)
    cq64 = np.asarray(q_int, dtype=np.float64) * np.asarray(col_scales, dtype=np.float64)[None, :]
    s0 = np.asarray(fallback_s, dtype=np.float64)
    num = np.sum(w64 * cq64, axis=1)
    den = np.sum(cq64 * cq64, axis=1)
    safe_den = np.where(den > 1e-24, den, 1.0)
    s_opt64 = np.where(den > 1e-24, num / safe_den, s0)
    return s_opt64.astype(np.float32)


def _hierarchical_offsets_bytes(num_blocks: int, page_blocks: int) -> int:
    num_pages = (num_blocks // page_blocks) + 1
    return num_pages * 4 + (num_blocks + 1) * 2


def escape_int7_v2_physical_stats(
    q_int: np.ndarray,
    *,
    k_group: int = 256,
    scale_bytes_per_row: int = 4,
) -> dict[str, Any]:
    """Compute bit-exact ``escape_int7_v2`` physical bytes & bpw (fused 64-blk/page + 4B guard).

    Matches ``EscapeInt7V2BlockPack.total_bytes()`` and ``effective_bpw()`` to the exact bit.
    """
    q = np.asarray(q_int, dtype=np.int32)
    n_rows, n_cols = int(q.shape[0]), int(q.shape[1])
    n_elem = n_rows * n_cols
    if n_elem == 0:
        return {
            "num_blocks": 0,
            "num_escapes": 0,
            "actual_er": 0.0,
            "logical_escape_bytes": 0,
            "padded_escape_bytes": 0,
            "total_bytes": 0,
            "physical_bpw": 0.0,
            "mode_counts": [0, 0, 0],
            "mode_fracs": [0.0, 0.0, 0.0],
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

    # Mode: 0 -> 4b (<=15 or 0 escapes), 1 -> 5b (16..30), 2 -> 6b (31..120)
    modes = np.where(max_abs <= 15, 0, np.where(max_abs <= 30, 1, 2))
    widths = modes + 4
    blk_bytes = (e_counts * widths + 7) // 8

    logical_esc_bytes = int(np.sum(blk_bytes))
    padded_esc_bytes = padded_varstream_byte_len(logical_esc_bytes)
    main_bytes = num_blocks * (k_group // 8) * 4
    offset_bytes = _hierarchical_offsets_bytes(num_blocks, ESCAPE_V2_PAGE_BLOCKS)
    scale_bytes = n_rows * scale_bytes_per_row
    total_bytes = main_bytes + padded_esc_bytes + offset_bytes + scale_bytes

    c4 = int(np.sum(modes == 0))
    c5 = int(np.sum(modes == 1))
    c6 = int(np.sum(modes == 2))
    num_esc = int(np.sum(e_counts))

    return {
        "num_blocks": num_blocks,
        "num_escapes": num_esc,
        "actual_er": _r(num_esc / float(n_elem), 6),
        "logical_escape_bytes": logical_esc_bytes,
        "padded_escape_bytes": padded_esc_bytes,
        "total_bytes": total_bytes,
        "physical_bpw": _r((total_bytes * 8.0) / float(n_elem), 5),
        "mode_counts": [c4, c5, c6],
        "mode_fracs": [
            _r(c4 / float(num_blocks), 4),
            _r(c5 / float(num_blocks), 4),
            _r(c6 / float(num_blocks), 4),
        ],
    }


def _quantize_tail_grid_width(scaled: np.ndarray, width: int) -> np.ndarray:
    """Map ``scaled`` to nearest legal signed tail value in the ``width``-bit subset."""
    pos_lut = _WIDTH_TO_POS_LUT[width]
    mids = 0.5 * (pos_lut[:-1] + pos_lut[1:])
    abs_s = np.abs(scaled)
    idx = np.searchsorted(mids, abs_s, side="right")
    mag = pos_lut[idx].astype(np.int32)
    return np.where(scaled < 0.0, -mag, mag)


def _lower_convex_hull(points: Sequence[tuple[int, float, int]]) -> list[tuple[int, float, int]]:
    """Compute strictly decreasing lower convex hull of ``(cost, dist, cand_idx)`` points."""
    best_by_c: dict[int, tuple[float, int]] = {}
    for cost, dist, idx in points:
        if cost not in best_by_c or dist < best_by_c[cost][0]:
            best_by_c[cost] = (dist, idx)
    ordered = [(c, d, idx) for c, (d, idx) in sorted(best_by_c.items())]
    monotone = [ordered[0]]
    for pt in ordered[1:]:
        if pt[1] < monotone[-1][1]:
            monotone.append(pt)
    hull: list[tuple[int, float, int]] = []
    for pt in monotone:
        while len(hull) >= 2:
            c1, d1, _ = hull[-2]
            c2, d2, _ = hull[-1]
            c3, d3, _ = pt
            if (d1 - d2) * (c3 - c2) <= (d2 - d3) * (c2 - c1):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def _build_17_candidate_steps(
    abs_u: np.ndarray,
    min_step_u: np.ndarray,
    escape_target: float,
) -> list[np.ndarray]:
    """Build the exact 17 non-clipping candidate row steps used by W064 C-convex."""
    er_grid = (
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
    n_rows = int(abs_u.shape[0])
    s_global = float(np.quantile(abs_u, 1.0 - escape_target) / 7.5)
    cand_steps: list[np.ndarray] = []
    for er in er_grid:
        qv = np.quantile(abs_u, 1.0 - er, axis=1).astype(np.float32)
        st_i = np.where(qv > 0.0, qv / 7.5, min_step_u).astype(np.float32)
        cand_steps.append(np.maximum(st_i, min_step_u))
    cand_steps.append(min_step_u)
    for mult in (0.85, 1.0):
        st_g = np.full(n_rows, max(s_global * mult, 1e-8), dtype=np.float32)
        cand_steps.append(np.maximum(st_g, min_step_u))
    return cand_steps


# ---------------------------------------------------------------------------
# Experiment 1: Block-level true physical byte cost nonlinear Water-filling
# ---------------------------------------------------------------------------


def run_exp1_nonlinear_waterfilling_on_matrix(
    name: str,
    w: np.ndarray,
    *,
    escape_target: float = 0.18,
    sinq_iters: int = 8,
    k_group: int = 256,
) -> dict[str, Any]:
    """Compare W064 ``C-convex`` (linear 6*lambda) vs v2 nonlinear block-byte Water-filling.

    Matches exact ``escape_int7_v2`` physical escape byte budget (``B_nl <= B_cc``, identical bpw)
    and uses the exact same 17 non-clipping candidate row steps for a pure apples-to-apples test.
    """
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    n_rows, n_cols = int(w32.shape[0]), int(w32.shape[1])
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    pad_cols = num_kb * k_group - n_cols

    sinq = sinq_normalize(w32, num_iters=sinq_iters)
    work, cs = sinq.normalized, sinq.col_scales
    u_wc = w32 / cs[None, :]
    abs_u = np.abs(u_wc)
    row_max_u = np.max(abs_u, axis=1)
    min_step_u = np.where(row_max_u > 0.0, row_max_u / 120.0, 1.0).astype(np.float32)

    # Group A / B baseline to establish W064 C-convex escape-count budget
    abs_w = np.abs(work)
    row_max_w = np.max(abs_w, axis=1)
    min_step_w = np.where(row_max_w > 0.0, row_max_w / 120.0, 1.0).astype(np.float32)
    qv_a = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
    step_a = np.maximum(np.where(qv_a > 0.0, qv_a / 7.5, min_step_w), min_step_w).astype(np.float32)
    q_a = quantize_to_escape_grid_numpy(work / step_a[:, None], logical_bits=7, escape_value_bits=6)
    e_budget_cc = int(np.sum(np.abs(q_a) >= 8))

    cand_steps = _build_17_candidate_steps(abs_u, min_step_u, escape_target)
    m_cands = len(cand_steps)
    w64 = w32.astype(np.float64)
    cs64 = cs.astype(np.float64)

    # --- 1A. W064 C-convex baseline (linear 6*lambda over escape count E) ---
    e_mat = np.zeros((n_rows, m_cands), dtype=np.int64)
    d_mat = np.zeros((n_rows, m_cands), dtype=np.float64)
    s_mat = np.zeros((n_rows, m_cands), dtype=np.float32)
    q_cc_cands: list[np.ndarray] = []

    for m_idx, st_vec in enumerate(cand_steps):
        q_m = quantize_to_escape_grid_numpy(
            u_wc / st_vec[:, None], logical_bits=7, escape_value_bits=6
        )
        s_opt = closed_form_row_scales(w32, q_m, cs, st_vec)
        diff = w64 - (s_opt.astype(np.float64)[:, None] * (q_m.astype(np.float64) * cs64[None, :]))
        d_mat[:, m_idx] = np.sum(diff * diff, axis=1)
        e_mat[:, m_idx] = np.sum(np.abs(q_m) >= 8, axis=1)
        s_mat[:, m_idx] = s_opt
        q_cc_cands.append(q_m)

    hulls: list[list[tuple[int, float, int]]] = []
    chosen_pos = [0] * n_rows
    cur_e = 0
    seg_heap: list[tuple[float, int, int, int]] = []
    for i in range(n_rows):
        h = _lower_convex_hull([(int(e_mat[i, m]), float(d_mat[i, m]), m) for m in range(m_cands)])
        hulls.append(h)
        cur_e += h[0][0]
        if len(h) > 1:
            de = h[1][0] - h[0][0]
            dd = h[0][1] - h[1][1]
            heapq.heappush(seg_heap, (-(dd / de), i, 1, de))

    while seg_heap:
        _, i, next_k, de = heapq.heappop(seg_heap)
        if cur_e + de <= e_budget_cc:
            chosen_pos[i] = next_k
            cur_e += de
            h = hulls[i]
            if next_k + 1 < len(h):
                de2 = h[next_k + 1][0] - h[next_k][0]
                dd2 = h[next_k][1] - h[next_k + 1][1]
                heapq.heappush(seg_heap, (-(dd2 / de2), i, next_k + 1, de2))

    q_cc = np.empty((n_rows, n_cols), dtype=np.int32)
    s_cc = np.empty(n_rows, dtype=np.float32)
    for i in range(n_rows):
        m_sel = hulls[i][chosen_pos[i]][2]
        q_cc[i] = q_cc_cands[m_sel][i]
        s_cc[i] = s_mat[i, m_sel]

    recon_cc = (q_cc.astype(np.float32) * s_cc[:, None]) * cs[None, :]
    cc_phys = escape_int7_v2_physical_stats(q_cc, k_group=k_group)
    cc_sqnr = _sqnr_db(w32, recon_cc)
    cc_err = np.abs(w32 - recon_cc)
    cc_p99 = float(np.percentile(cc_err, 99.0))
    cc_max = float(np.max(cc_err))
    target_escape_bytes = int(cc_phys["logical_escape_bytes"])

    # --- 1B. v2 nonlinear block-level true physical byte cost Water-filling ---
    # J_b(lambda) = min_{w in {4,5,6}, e} [ D_b(w, e) + 8*lambda*ceil(w*e/8) ]
    # Precompute exact per-(candidate, block, B) best distortion reduction across w in {4, 5, 6}.
    # With k_group=256 and max ER ~0.44, B_cap <= 192 covers all 256-elem 6-bit blocks exactly.
    max_b_possible = (k_group * 6 + 7) // 8  # 192 for k_group=256
    b_grid = np.arange(max_b_possible + 1, dtype=np.int32)
    e_cap_by_w = {w_bits: np.minimum(k_group, (8 * b_grid) // w_bits) for w_bits in (4, 5, 6)}

    # Pad valid mask for unaligned K
    valid_mask_2d = np.ones((n_rows, n_cols), dtype=bool)
    if pad_cols > 0:
        valid_mask_2d = np.pad(valid_mask_2d, ((0, 0), (0, pad_cols)), constant_values=False)

    w_pad = w64 if pad_cols == 0 else np.pad(w64, ((0, 0), (0, pad_cols)), constant_values=0.0)
    u_pad = u_wc if pad_cols == 0 else np.pad(u_wc, ((0, 0), (0, pad_cols)), constant_values=0.0)
    cs_pad = cs64 if pad_cols == 0 else np.pad(cs64, (0, pad_cols), constant_values=0.0)

    # First determine actual needed B_cap across all candidates to keep memory & search tiny
    # Store per-candidate: d_main_blk [num_blocks], best_gain [m, num_blocks, B_cap+1],
    # best_w [m, num_blocks, B_cap+1]
    d_main_all = np.empty((m_cands, num_blocks), dtype=np.float64)
    # Build gain curves up to per-matrix observed max beneficial bytes
    temp_gains: list[np.ndarray] = []
    temp_widths: list[np.ndarray] = []
    observed_max_b = 0

    for m_idx in range(m_cands):
        # Use C-convex closed-form row scale for candidate m (aligns with final s_i*)
        sc_row = s_mat[:, m_idx].astype(np.float64)
        sc_2d = sc_row[:, None] * cs_pad[None, :]
        scaled = u_pad / np.maximum(sc_row.astype(np.float32)[:, None], 1e-12)

        q_main = np.clip(np.rint(scaled), -7.0, 7.0).astype(np.int32)
        d_main_el = np.where(valid_mask_2d, (w_pad - q_main * sc_2d) ** 2, 0.0)
        d_main_blk = np.sum(d_main_el.reshape(num_blocks, k_group), axis=1)
        d_main_all[m_idx] = d_main_blk

        # Compute cumulative positive gains for each width w in {4, 5, 6}
        cand_best_gain = np.zeros((num_blocks, max_b_possible + 1), dtype=np.float64)
        cand_best_w = np.full((num_blocks, max_b_possible + 1), 4, dtype=np.uint8)
        cand_max_e = 0

        for w_bits in (4, 5, 6):
            q_esc_w = _quantize_tail_grid_width(scaled, w_bits)
            d_esc_el = np.where(valid_mask_2d, (w_pad - q_esc_w * sc_2d) ** 2, 0.0)
            gain_el = np.maximum(d_main_el - d_esc_el, 0.0)
            gain_blk = gain_el.reshape(num_blocks, k_group)
            # Sort descending per block
            gain_sorted = np.sort(gain_blk, axis=1)[:, ::-1]
            # Prefix sum with leading 0: shape [num_blocks, k_group + 1]
            prefix = np.zeros((num_blocks, k_group + 1), dtype=np.float64)
            np.cumsum(gain_sorted, axis=1, out=prefix[:, 1:])

            pos_counts = np.sum(gain_sorted > 0.0, axis=1)
            max_e_w = int(np.max(pos_counts)) if num_blocks > 0 else 0
            if max_e_w > cand_max_e:
                cand_max_e = max_e_w

            e_caps = e_cap_by_w[w_bits]
            gain_at_b = prefix[:, e_caps]  # [num_blocks, max_b_possible + 1]
            # Tie-break prefers narrower width (4 < 5 < 6) by requiring strict improvement
            better = gain_at_b > (cand_best_gain + 1e-18)
            cand_best_gain = np.where(better, gain_at_b, cand_best_gain)
            cand_best_w = np.where(better, np.uint8(w_bits), cand_best_w)

        cand_max_b = (cand_max_e * 6 + 7) // 8
        if cand_max_b > observed_max_b:
            observed_max_b = cand_max_b
        temp_gains.append(cand_best_gain)
        temp_widths.append(cand_best_w)

    b_cap = min(max_b_possible, max(1, observed_max_b))
    best_gain_all = np.stack([g[:, : b_cap + 1] for g in temp_gains], axis=0)  # [M, B_tot, b_cap+1]
    best_w_all = np.stack([w_a[:, : b_cap + 1] for w_a in temp_widths], axis=0)
    b_vec = np.arange(b_cap + 1, dtype=np.float64)  # [b_cap+1]

    def _solve_for_mu(mu: float) -> tuple[int, np.ndarray, np.ndarray]:
        """Return ``(total_bytes, chosen_m_per_row, chosen_b_per_block)`` for byte price ``mu``."""
        # For each (m, blk), pick B* = argmax_B (best_gain[m, blk, B] - mu * B)
        # Note: tie-break prefers smaller B (numpy.argmax returns first max)
        net = best_gain_all - mu * b_vec[None, None, :]
        b_star = np.argmax(net, axis=2)  # [M, num_blocks]
        max_net = np.take_along_axis(net, b_star[:, :, None], axis=2)[:, :, 0]
        j_blk = d_main_all - max_net  # [M, num_blocks]
        j_row = np.sum(j_blk.reshape(m_cands, n_rows, num_kb), axis=2)  # [M, n_rows]
        m_star = np.argmin(j_row, axis=0)  # [n_rows]
        row_idx = np.arange(n_rows)
        b_star_3d = b_star.reshape(m_cands, n_rows, num_kb)
        chosen_b = b_star_3d[m_star, row_idx, :].reshape(num_blocks)
        return int(np.sum(chosen_b)), m_star, chosen_b

    # Bracket mu: mu = 0 gives max bytes; increase mu until bytes <= target_escape_bytes
    b_at_0, m_star_0, b_star_0 = _solve_for_mu(0.0)
    if b_at_0 <= target_escape_bytes:
        m_sel_nl, b_sel_nl = m_star_0, b_star_0
        mu_star = 0.0
    else:
        # Upper bound on marginal distortion reduction per byte
        max_slope = float(np.max(best_gain_all[:, :, 1:])) if b_cap >= 1 else 1.0
        mu_lo = 0.0
        mu_hi = max(max_slope * 2.0, 1e-12)
        while _solve_for_mu(mu_hi)[0] > target_escape_bytes:
            mu_hi *= 4.0
            if mu_hi > 1e30:
                break
        best_feasible: tuple[int, np.ndarray, np.ndarray, float] = (
            *_solve_for_mu(mu_hi),
            mu_hi,
        )
        for _ in range(36):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            tot_b, m_mid, b_mid = _solve_for_mu(mu_mid)
            if tot_b <= target_escape_bytes:
                mu_hi = mu_mid
                best_feasible = (tot_b, m_mid, b_mid, mu_mid)
            else:
                mu_lo = mu_mid
        _, m_sel_nl, b_sel_nl, mu_star = best_feasible

    # Reconstruct exact quantized matrix q_nl using (m_sel_nl[row], best_w, e_cap(B, best_w))
    # First select per-block (w_blk, b_blk)
    b_sel_2d = b_sel_nl.reshape(n_rows, num_kb)
    w_sel_2d = np.empty((n_rows, num_kb), dtype=np.int32)
    for r in range(n_rows):
        m_r = int(m_sel_nl[r])
        for kb in range(num_kb):
            blk_idx = r * num_kb + kb
            b_k = int(b_sel_2d[r, kb])
            w_sel_2d[r, kb] = int(best_w_all[m_r, blk_idx, b_k])

    q_nl = np.empty((n_rows, n_cols), dtype=np.int32)
    sc_init_nl = np.empty(n_rows, dtype=np.float32)
    for r in range(n_rows):
        m_r = int(m_sel_nl[r])
        sc_r = float(s_mat[r, m_r])
        sc_init_nl[r] = sc_r
        sc_row_vec = sc_r * cs64
        scaled_r = u_wc[r] / max(sc_r, 1e-12)
        q_main_r = np.clip(np.rint(scaled_r), -7.0, 7.0).astype(np.int32)
        q_row_out = q_main_r.copy()
        d_main_r = (w64[r] - q_main_r * sc_row_vec) ** 2

        for kb in range(num_kb):
            c0 = kb * k_group
            c1 = min(c0 + k_group, n_cols)
            b_k = int(b_sel_2d[r, kb])
            if b_k == 0:
                continue
            w_bits = int(w_sel_2d[r, kb])
            e_allow = min(c1 - c0, (8 * b_k) // w_bits)
            if e_allow <= 0:
                continue
            q_esc_seg = _quantize_tail_grid_width(scaled_r[c0:c1], w_bits)
            d_esc_seg = (w64[r, c0:c1] - q_esc_seg * sc_row_vec[c0:c1]) ** 2
            gain_seg = d_main_r[c0:c1] - d_esc_seg
            pos_idx = np.flatnonzero(gain_seg > 0.0)
            if pos_idx.size == 0:
                continue
            if pos_idx.size > e_allow:
                # Pick top e_allow by descending gain
                order = np.argsort(-gain_seg[pos_idx], kind="stable")[:e_allow]
                pick = pos_idx[order]
            else:
                pick = pos_idx
            q_row_out[c0 + pick] = q_esc_seg[pick]
        q_nl[r] = q_row_out

    # Step 6: refit closed-form s_i* and verify exact distortion & physical bpw
    s_nl = closed_form_row_scales(w32, q_nl, cs, sc_init_nl)
    recon_nl = (q_nl.astype(np.float32) * s_nl[:, None]) * cs[None, :]
    nl_phys = escape_int7_v2_physical_stats(q_nl, k_group=k_group)
    nl_sqnr = _sqnr_db(w32, recon_nl)
    nl_err = np.abs(w32 - recon_nl)
    nl_p99 = float(np.percentile(nl_err, 99.0))
    nl_max = float(np.max(nl_err))

    p99_rel_pct = ((nl_p99 - cc_p99) / cc_p99 * 100.0) if cc_p99 > 0.0 else 0.0
    max_rel_pct = ((nl_max - cc_max) / cc_max * 100.0) if cc_max > 0.0 else 0.0

    # Quantify free tail-padding slot utilization & block mode shifts
    mode_shift_4b_pp = (nl_phys["mode_fracs"][0] - cc_phys["mode_fracs"][0]) * 100.0
    mode_shift_5b_pp = (nl_phys["mode_fracs"][1] - cc_phys["mode_fracs"][1]) * 100.0
    mode_shift_6b_pp = (nl_phys["mode_fracs"][2] - cc_phys["mode_fracs"][2]) * 100.0

    return {
        "name": name,
        "shape": [n_rows, n_cols],
        "k_group": k_group,
        "c_convex_v2": {
            "sqnr_db": _r(cc_sqnr, 4),
            "p99_abs_err": _r(cc_p99, 7),
            "max_abs_err": _r(cc_max, 7),
            **cc_phys,
        },
        "nonlinear_byte_wf_v2": {
            "sqnr_db": _r(nl_sqnr, 4),
            "p99_abs_err": _r(nl_p99, 7),
            "max_abs_err": _r(nl_max, 7),
            "mu_star_mse_per_byte": _r(mu_star, 10),
            **nl_phys,
        },
        "delta": {
            "delta_sqnr_db": _r(nl_sqnr - cc_sqnr, 4),
            "delta_physical_bpw": _r(nl_phys["physical_bpw"] - cc_phys["physical_bpw"], 5),
            "delta_logical_bytes": int(
                nl_phys["logical_escape_bytes"] - cc_phys["logical_escape_bytes"]
            ),
            "delta_p99_pct": _r(p99_rel_pct, 2),
            "delta_max_pct": _r(max_rel_pct, 2),
            "delta_escapes": int(nl_phys["num_escapes"] - cc_phys["num_escapes"]),
            "mode_shift_pp_4_5_6": [
                _r(mode_shift_4b_pp, 2),
                _r(mode_shift_5b_pp, 2),
                _r(mode_shift_6b_pp, 2),
            ],
        },
    }


# ---------------------------------------------------------------------------
# Experiments 2 & 3: bitmap_bf16_v2 L3 distribution & merged-stream candidate
# ---------------------------------------------------------------------------


def analyze_bf16_v2_l3_and_merged(
    name: str,
    u16: np.ndarray,
    *,
    k_group: int = 256,
) -> dict[str, Any]:
    """Measure Exp 2 (block L3_count + identical-Raw8) and Exp 3 (merged vs dual stream bpw)."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    n_elem = n_rows * n_cols
    eff_kg = _effective_k_group(n_cols, k_group)
    num_kb = (n_cols + eff_kg - 1) // eff_kg
    num_blocks = n_rows * num_kb
    per_row_dict = n_cols > BITMAP_V2_PER_MATRIX_DICT_MAX_COLS

    exps = ((arr >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)

    # Deterministic Top-10 dictionaries matching format_v2.top10_exponents_from_counts
    if not per_row_dict:
        g_counts = np.bincount(exps.ravel(), minlength=256)
        order_g = np.argsort(-g_counts, kind="stable")[:BITMAP_V2_TOTAL_DICT_SIZE]
        row_dicts = np.broadcast_to(order_g[None, :], (n_rows, BITMAP_V2_TOTAL_DICT_SIZE))
        dict_bytes = BITMAP_V2_TOTAL_DICT_SIZE
        v1_dict_bytes = 3
    else:
        row_dicts = np.empty((n_rows, BITMAP_V2_TOTAL_DICT_SIZE), dtype=np.int32)
        for r in range(n_rows):
            rc = np.bincount(exps[r], minlength=256)
            row_dicts[r] = np.argsort(-rc, kind="stable")[:BITMAP_V2_TOTAL_DICT_SIZE]
        dict_bytes = n_rows * BITMAP_V2_TOTAL_DICT_SIZE
        v1_dict_bytes = n_rows * 3

    # Vectorized L1 / L2 / L3 classification per element
    in_l1 = (exps == row_dicts[:, 0:1]) | (exps == row_dicts[:, 1:2]) | (exps == row_dicts[:, 2:3])
    in_l2 = np.zeros_like(in_l1)
    for d_i in range(3, BITMAP_V2_TOTAL_DICT_SIZE):
        in_l2 |= exps == row_dicts[:, d_i : d_i + 1]
    is_l1_esc = ~in_l1
    is_l3 = is_l1_esc & (~in_l2)

    e1_list: list[int] = []
    e3_list: list[int] = []
    l2_blk_bytes_list: list[int] = []
    merged_blk_bytes_list: list[int] = []

    cnt_l3_0 = 0
    cnt_l3_1 = 0
    cnt_l3_2 = 0
    cnt_l3_3 = 0
    cnt_l3_4_7 = 0
    cnt_l3_8p = 0
    cnt_ge2_all_ident = 0

    # Track per-block booleans for paired 2-block warp decode coverage
    blk_is_l3_0 = np.zeros((n_rows, num_kb), dtype=bool)
    blk_is_l3_le1 = np.zeros((n_rows, num_kb), dtype=bool)
    blk_is_rank_free = np.zeros((n_rows, num_kb), dtype=bool)

    for r in range(n_rows):
        row_e1 = is_l1_esc[r]
        row_l3 = is_l3[r]
        row_exps = exps[r]
        for kb in range(num_kb):
            c0 = kb * eff_kg
            c1 = min(c0 + eff_kg, n_cols)
            e1_b = int(np.sum(row_e1[c0:c1]))
            l3_idx = np.flatnonzero(row_l3[c0:c1])
            e3_b = int(l3_idx.size)

            e1_list.append(e1_b)
            e3_list.append(e3_b)
            l2_bytes_b = (3 * e1_b + 7) // 8
            l2_blk_bytes_list.append(l2_bytes_b)
            merged_blk_bytes_list.append(l2_bytes_b + 2 * e3_b)

            if e3_b == 0:
                cnt_l3_0 += 1
                blk_is_l3_0[r, kb] = True
                blk_is_l3_le1[r, kb] = True
                blk_is_rank_free[r, kb] = True
            elif e3_b == 1:
                cnt_l3_1 += 1
                blk_is_l3_le1[r, kb] = True
                blk_is_rank_free[r, kb] = True
            else:
                if e3_b == 2:
                    cnt_l3_2 += 1
                elif e3_b == 3:
                    cnt_l3_3 += 1
                elif e3_b <= 7:
                    cnt_l3_4_7 += 1
                else:
                    cnt_l3_8p += 1
                l3_vals = row_exps[c0 + l3_idx]
                if bool(np.all(l3_vals == l3_vals[0])):
                    cnt_ge2_all_ident += 1
                    blk_is_rank_free[r, kb] = True

    # Paired 2-block warp coverage (adjacent K-block pairs along K within each row)
    n_pairs = n_rows * (num_kb // 2)
    if n_pairs > 0:
        p_end = (num_kb // 2) * 2
        pair_l3_0 = float(np.mean(blk_is_l3_0[:, 0:p_end:2] & blk_is_l3_0[:, 1:p_end:2]))
        pair_l3_le1 = float(np.mean(blk_is_l3_le1[:, 0:p_end:2] & blk_is_l3_le1[:, 1:p_end:2]))
        pair_rank_free = float(
            np.mean(blk_is_rank_free[:, 0:p_end:2] & blk_is_rank_free[:, 1:p_end:2])
        )
    else:
        pair_l3_0 = cnt_l3_0 / float(num_blocks)
        pair_l3_le1 = (cnt_l3_0 + cnt_l3_1) / float(num_blocks)
        pair_rank_free = (cnt_l3_0 + cnt_l3_1 + cnt_ge2_all_ident) / float(num_blocks)

    # Exact physical byte calculations: v1, v2 dual-stream (256 blk/page), v2 merged (64 blk/page)
    sm_bytes = num_blocks * eff_kg
    bm_bytes = num_blocks * (eff_kg // 16) * 4

    total_e1 = int(sum(e1_list))
    total_e3 = int(sum(e3_list))

    # v1 exact physical bytes
    v1_off_bytes = (num_blocks + 1) * 4
    v1_total_bytes = sm_bytes + bm_bytes + v1_dict_bytes + total_e1 + v1_off_bytes
    v1_bpw = (v1_total_bytes * 8.0) / float(n_elem)

    # v2 dual-stream exact physical bytes (matches BitmapBf16V2BlockPack.effective_bpw bit-exactly)
    l2_logical_bytes = int(sum(l2_blk_bytes_list))
    l2_padded_bytes = padded_varstream_byte_len(l2_logical_bytes)
    v2_off_bytes_single = _hierarchical_offsets_bytes(num_blocks, HIERARCHICAL_PAGE_BLOCKS)
    v2_dual_total_bytes = (
        sm_bytes
        + bm_bytes
        + dict_bytes
        + l2_padded_bytes
        + v2_off_bytes_single
        + total_e3
        + v2_off_bytes_single
    )
    v2_dual_bpw = (v2_dual_total_bytes * 8.0) / float(n_elem)

    # v2 merged-stream candidate: [packed L2][pos0, raw0]... + single 64-block/page offset table
    merged_logical_bytes = int(sum(merged_blk_bytes_list))
    merged_padded_bytes = padded_varstream_byte_len(merged_logical_bytes)
    merged_off_bytes = _hierarchical_offsets_bytes(num_blocks, _MERGED_BF16_PAGE_BLOCKS)
    v2_merged_total_bytes = (
        sm_bytes + bm_bytes + dict_bytes + merged_padded_bytes + merged_off_bytes
    )
    v2_merged_bpw = (v2_merged_total_bytes * 8.0) / float(n_elem)

    # Check actual max 64-block page local offset in merged stream
    merged_arr = np.asarray(merged_blk_bytes_list, dtype=np.int64)
    max_page_local_offset = 0
    for p_start in range(0, num_blocks, _MERGED_BF16_PAGE_BLOCKS):
        # Local offset of the last entry in this page is sum of up to 63 blocks
        page_slice = merged_arr[p_start : min(p_start + _MERGED_BF16_PAGE_BLOCKS - 1, num_blocks)]
        if page_slice.size > 0:
            max_page_local_offset = max(max_page_local_offset, int(np.sum(page_slice)))

    e3_arr = np.asarray(e3_list, dtype=np.int64)
    nb_f = float(num_blocks)
    l3_le1_cnt = cnt_l3_0 + cnt_l3_1
    rank_free_cnt = l3_le1_cnt + cnt_ge2_all_ident

    return {
        "name": name,
        "shape": [n_rows, n_cols],
        "k_group": eff_kg,
        "per_row_dict": per_row_dict,
        "num_blocks": num_blocks,
        "top3_coverage": _r(1.0 - total_e1 / float(n_elem), 5),
        "top10_coverage": _r(1.0 - total_e3 / float(n_elem), 5),
        "l3_escape_rate": _r(total_e3 / float(n_elem), 6),
        "l3_block_stats": {
            "mean_e1_per_block": _r(total_e1 / nb_f, 2),
            "mean_e3_per_block": _r(total_e3 / nb_f, 3),
            "p95_e3_per_block": _r(float(np.percentile(e3_arr, 95.0)), 1),
            "max_e3_per_block": int(np.max(e3_arr)),
            "frac_l3_eq_0": _r(cnt_l3_0 / nb_f, 4),
            "frac_l3_eq_1": _r(cnt_l3_1 / nb_f, 4),
            "frac_l3_le_1": _r(l3_le1_cnt / nb_f, 4),
            "frac_l3_ge_2_all_identical": _r(cnt_ge2_all_ident / nb_f, 4),
            "frac_rank_free_total": _r(rank_free_cnt / nb_f, 4),
            "paired_warp_l3_eq_0": _r(pair_l3_0, 4),
            "paired_warp_l3_le_1": _r(pair_l3_le1, 4),
            "paired_warp_rank_free": _r(pair_rank_free, 4),
            "histogram_buckets": {
                "0": cnt_l3_0,
                "1": cnt_l3_1,
                "2": cnt_l3_2,
                "3": cnt_l3_3,
                "4_to_7": cnt_l3_4_7,
                "8_plus": cnt_l3_8p,
            },
        },
        "merged_vs_dual": {
            "v1_physical_bpw": _r(v1_bpw, 5),
            "v2_dual_physical_bpw": _r(v2_dual_bpw, 5),
            "v2_merged_physical_bpw": _r(v2_merged_bpw, 5),
            "delta_merged_vs_dual_bpw": _r(v2_merged_bpw - v2_dual_bpw, 5),
            "delta_v2_dual_vs_v1_bpw": _r(v2_dual_bpw - v1_bpw, 5),
            "mean_merged_block_bytes": _r(float(np.mean(merged_arr)), 2),
            "p99_merged_block_bytes": _r(float(np.percentile(merged_arr, 99.0)), 1),
            "max_merged_block_bytes": int(np.max(merged_arr)),
            "theoretical_max_merged_block_bytes": _MERGED_BF16_THEORETICAL_MAX_BYTES
            if eff_kg == 256
            else 48 + 128 * 2,
            "max_64blk_page_local_offset_bytes": max_page_local_offset,
            "page_local_u16_headroom_ratio": _r(max_page_local_offset / 65535.0, 4),
        },
    }


# ---------------------------------------------------------------------------
# Streaming dataset loaders (real weights & synthetic smoke)
# ---------------------------------------------------------------------------


def _build_model_index(model_dir: Path) -> dict[str, SafetensorEntry]:
    index: dict[str, SafetensorEntry] = {}
    for shard_path, allowed in discover_safetensors_shards(model_dir):
        _, entries = read_safetensors_header(shard_path)
        if allowed is None:
            index.update(entries)
        else:
            for name in allowed:
                if name in entries:
                    index[name] = entries[name]
    return index


def _read_bf16_slice_u16(
    entry: SafetensorEntry,
    *,
    expert_idx: int | None = None,
    row_start: int = 0,
    max_rows: int = 256,
) -> np.ndarray:
    if entry.dtype != "BF16":
        arr = load_safetensor_entry(entry)
        if expert_idx is not None:
            arr = arr[expert_idx]
        return float32_to_bf16_u16(arr[row_start : row_start + max_rows])

    if expert_idx is not None:
        _, n_rows, n_cols = entry.shape
        rows_to_read = min(max_rows, n_rows - row_start)
        byte_offset = ((expert_idx * n_rows + row_start) * n_cols) * 2
    else:
        n_rows, n_cols = entry.shape
        rows_to_read = min(max_rows, n_rows - row_start)
        byte_offset = (row_start * n_cols) * 2

    nbytes = rows_to_read * n_cols * 2
    with entry.shard_path.open("rb") as fh:
        fh.seek(entry.data_start + entry.data_offsets[0] + byte_offset)
        raw = fh.read(nbytes)
    return np.frombuffer(raw, dtype="<u2").reshape(rows_to_read, n_cols).copy()


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _read_bf16_slice_f32(
    entry: SafetensorEntry,
    *,
    expert_idx: int | None = None,
    row_start: int = 0,
    max_rows: int = 256,
) -> np.ndarray:
    return _bf16_u16_to_f32(
        _read_bf16_slice_u16(entry, expert_idx=expert_idx, row_start=row_start, max_rows=max_rows)
    )


def _find_super_expert_index(entry: SafetensorEntry, scan_experts: int = 16) -> int:
    n_exp = min(scan_experts, int(entry.shape[0]))
    best_idx = 0
    best_rms = -1.0
    for e_idx in range(n_exp):
        sl = _read_bf16_slice_f32(entry, expert_idx=e_idx, row_start=0, max_rows=64)
        rms = float(np.sqrt(np.mean(sl.astype(np.float64) ** 2)))
        if rms > best_rms:
            best_rms = rms
            best_idx = e_idx
    return best_idx


def _make_synthetic_datasets(seed: int = 20261213) -> dict[str, Any]:
    """Build deterministic heavy-tailed synthetic tensors for fast pure-CPU CI smoke tests."""
    rng = np.random.default_rng(seed)

    def _heavy_mat(n: int, k: int, scale: float = 0.03) -> np.ndarray:
        row_s = np.exp(rng.normal(0.0, 0.35, size=(n, 1)))
        col_s = np.exp(rng.normal(0.0, 0.25, size=(1, k)))
        base = rng.standard_t(df=4.5, size=(n, k)) * scale * row_s * col_s
        # Inject sparse heavy outliers so 4/5/6-bit modes all appear
        out_mask = rng.random((n, k)) < 0.0015
        base = np.where(out_mask, base * 4.5, base)
        return base.astype(np.float32)

    escape_mats = [
        ("Synth/attn.q_proj", _heavy_mat(64, 1024)),
        ("Synth/attn.o_proj", _heavy_mat(64, 1024, scale=0.025)),
        ("Synth/moe.expert0.down_proj", _heavy_mat(64, 1024, scale=0.04)),
    ]
    bf16_tensors = [
        ("Synth/embed_tokens", float32_to_bf16_u16(_heavy_mat(128, 1024, scale=0.02))),
        ("Synth/ple_ngram", float32_to_bf16_u16(_heavy_mat(256, 128, scale=0.02))),
        ("Synth/draft_head.fc", float32_to_bf16_u16(_heavy_mat(64, 1024, scale=0.035))),
    ]
    return {
        "mode": "synthetic_smoke",
        "model_refs": ["<SYNTHETIC_SMOKE>"],
        "escape_matrices": escape_mats,
        "bf16_tensors": bf16_tensors,
    }


def _load_real_datasets(args: argparse.Namespace) -> dict[str, Any]:
    """Stream-load the exact W063 representative BF16 slices from real checkpoints."""
    models_root = Path(args.models_root) if args.models_root else None

    def _resolve(override: str | None, rel_candidates: Sequence[str]) -> Path | None:
        if override:
            p = Path(override)
            return p if p.exists() else None
        if models_root is not None:
            for rel in rel_candidates:
                p = models_root / rel
                if p.exists():
                    return p
        return None

    q35_path = _resolve(args.qwen35_4b, ("Qwen/Qwen3.5-4B",))
    g4_path = _resolve(args.gemma4_26b, ("google/gemma-4-26B-A4B-it",))
    q4_path = _resolve(args.qwen4_35b, ("Qwen/Qwen4-35B-A3B",))
    dflash_path = _resolve(
        args.zlab_dflash, ("projects/dflash-gemma4/zlab-dflash/model.safetensors",)
    )

    missing = [
        label
        for label, p in (
            ("qwen35_4b", q35_path),
            ("gemma4_26b", g4_path),
            ("qwen4_35b", q4_path),
            ("zlab_dflash", dflash_path),
        )
        if p is None
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing real checkpoint path(s) for {missing}. Pass --qwen35-4b / --gemma4-26b / "
            f"--qwen4-35b / --zlab-dflash or --synthetic-smoke."
        )
    assert q35_path and g4_path and q4_path and dflash_path

    n_rows = int(args.slice_rows)
    bf16_rows = int(args.bf16_slice_rows)

    escape_mats: list[tuple[str, np.ndarray]] = []
    bf16_tensors: list[tuple[str, np.ndarray]] = []

    # 1. Qwen3.5-4B (BF16)
    idx_q35 = _build_model_index(q35_path)
    p3 = "model.language_model.layers.3"
    escape_mats.append(
        (
            "Qwen3.5-4B/L3.self_attn.q_proj",
            _read_bf16_slice_f32(idx_q35[f"{p3}.self_attn.q_proj.weight"], max_rows=n_rows),
        )
    )
    escape_mats.append(
        (
            "Qwen3.5-4B/L3.self_attn.o_proj",
            _read_bf16_slice_f32(idx_q35[f"{p3}.self_attn.o_proj.weight"], max_rows=n_rows),
        )
    )
    escape_mats.append(
        (
            "Qwen3.5-4B/L3.mlp.gate_proj",
            _read_bf16_slice_f32(idx_q35[f"{p3}.mlp.gate_proj.weight"], max_rows=n_rows),
        )
    )
    escape_mats.append(
        (
            "Qwen3.5-4B/L3.mlp.down_proj",
            _read_bf16_slice_f32(idx_q35[f"{p3}.mlp.down_proj.weight"], max_rows=n_rows),
        )
    )
    bf16_tensors.append(
        (
            "Qwen3.5-4B/embed_tokens",
            _read_bf16_slice_u16(
                idx_q35["model.language_model.embed_tokens.weight"], max_rows=bf16_rows
            ),
        )
    )

    # 2. Gemma-4-26B-A4B-it (BF16)
    idx_g4 = _build_model_index(g4_path)
    escape_mats.append(
        (
            "Gemma4-26B/L0.self_attn.q_proj",
            _read_bf16_slice_f32(
                idx_g4["model.language_model.layers.0.self_attn.q_proj.weight"], max_rows=n_rows
            ),
        )
    )
    g4_gu_entry = idx_g4["model.language_model.layers.0.experts.gate_up_proj"]
    g4_dn_entry = idx_g4["model.language_model.layers.0.experts.down_proj"]
    super_exp_idx = _find_super_expert_index(g4_gu_entry, scan_experts=16)
    escape_mats.append(
        (
            "Gemma4-26B/L0.expert0.gate_up_proj",
            _read_bf16_slice_f32(g4_gu_entry, expert_idx=0, max_rows=n_rows),
        )
    )
    escape_mats.append(
        (
            "Gemma4-26B/L0.expert0.down_proj",
            _read_bf16_slice_f32(g4_dn_entry, expert_idx=0, max_rows=n_rows),
        )
    )
    bf16_tensors.append(
        (
            "Gemma4-26B/embed_tokens",
            _read_bf16_slice_u16(
                idx_g4["model.language_model.embed_tokens.weight"], max_rows=bf16_rows
            ),
        )
    )
    bf16_tensors.append(
        (
            f"Gemma4-26B/L0.super_expert{super_exp_idx}.gate_up_proj",
            _read_bf16_slice_u16(g4_gu_entry, expert_idx=super_exp_idx, max_rows=1408),
        )
    )

    # 3. Qwen4-35B-A3B (BF16)
    idx_q4 = _build_model_index(q4_path)
    escape_mats.append(
        (
            "Qwen4-35B/L0.linear_attn.in_proj_qkv",
            _read_bf16_slice_f32(
                idx_q4["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"],
                max_rows=n_rows,
            ),
        )
    )
    escape_mats.append(
        (
            "Qwen4-35B/L0.linear_attn.out_proj",
            _read_bf16_slice_f32(
                idx_q4["model.language_model.layers.0.linear_attn.out_proj.weight"], max_rows=n_rows
            ),
        )
    )
    escape_mats.append(
        (
            "Qwen4-35B/L3.self_attn.q_proj",
            _read_bf16_slice_f32(
                idx_q4["model.language_model.layers.3.self_attn.q_proj.weight"], max_rows=n_rows
            ),
        )
    )
    q4_gu_entry = idx_q4["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    q4_dn_entry = idx_q4["model.language_model.layers.0.mlp.experts.down_proj"]
    escape_mats.append(
        (
            "Qwen4-35B/L0.expert0.gate_up_proj",
            _read_bf16_slice_f32(q4_gu_entry, expert_idx=0, max_rows=n_rows),
        )
    )
    escape_mats.append(
        (
            "Qwen4-35B/L0.expert0.down_proj",
            _read_bf16_slice_f32(q4_dn_entry, expert_idx=0, max_rows=n_rows),
        )
    )
    bf16_tensors.append(
        (
            "Qwen4-35B/embed_tokens",
            _read_bf16_slice_u16(
                idx_q4["model.language_model.embed_tokens.weight"], max_rows=bf16_rows
            ),
        )
    )
    bf16_tensors.append(
        ("Qwen4-35B/lm_head", _read_bf16_slice_u16(idx_q4["lm_head.weight"], max_rows=bf16_rows))
    )
    bf16_tensors.append(
        (
            "Qwen4-35B/L1.ple_ngram_shard0",
            _read_bf16_slice_u16(
                idx_q4[
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
                ],
                max_rows=8192,
            ),
        )
    )
    bf16_tensors.append(
        (
            "Qwen4-35B/L0.expert0.gate_up_proj",
            _read_bf16_slice_u16(q4_gu_entry, expert_idx=0, max_rows=1024),
        )
    )

    # 4. zlab-dflash (BF16 Draft Head)
    _, df_entries = read_safetensors_header(dflash_path)
    bf16_tensors.append(
        ("zlab-dflash/fc", _read_bf16_slice_u16(df_entries["fc.weight"], max_rows=256))
    )
    bf16_tensors.append(
        (
            "zlab-dflash/L0.self_attn.q_proj",
            _read_bf16_slice_u16(df_entries["layers.0.self_attn.q_proj.weight"], max_rows=512),
        )
    )
    bf16_tensors.append(
        (
            "zlab-dflash/L1.mlp.gate_proj",
            _read_bf16_slice_u16(df_entries["layers.1.mlp.gate_proj.weight"], max_rows=512),
        )
    )

    return {
        "mode": "real_weights",
        "model_refs": [
            "<SMR_MODELS_ROOT>/Qwen/Qwen3.5-4B",
            "<SMR_MODELS_ROOT>/google/gemma-4-26B-A4B-it",
            "<SMR_MODELS_ROOT>/Qwen/Qwen4-35B-A3B",
            "<SMR_MODELS_ROOT>/projects/dflash-gemma4/zlab-dflash/model.safetensors",
        ],
        "escape_matrices": escape_mats,
        "bf16_tensors": bf16_tensors,
    }


# ---------------------------------------------------------------------------
# Orchestration & Markdown report rendering
# ---------------------------------------------------------------------------


def run_all_prefreeze_ablations(
    datasets: dict[str, Any],
    *,
    escape_target: float = 0.18,
    sinq_iters: int = 8,
    k_group: int = 256,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Experiment 1
    exp1_rows = [
        run_exp1_nonlinear_waterfilling_on_matrix(
            name, mat, escape_target=escape_target, sinq_iters=sinq_iters, k_group=k_group
        )
        for name, mat in datasets["escape_matrices"]
    ]
    mean_dsqnr = float(np.mean([r["delta"]["delta_sqnr_db"] for r in exp1_rows]))
    min_dsqnr = float(np.min([r["delta"]["delta_sqnr_db"] for r in exp1_rows]))
    max_dsqnr = float(np.max([r["delta"]["delta_sqnr_db"] for r in exp1_rows]))
    mean_dp99 = float(np.mean([r["delta"]["delta_p99_pct"] for r in exp1_rows]))
    mean_dmax = float(np.mean([r["delta"]["delta_max_pct"] for r in exp1_rows]))
    mean_dbpw = float(np.mean([r["delta"]["delta_physical_bpw"] for r in exp1_rows]))
    mean_cc_bpw = float(np.mean([r["c_convex_v2"]["physical_bpw"] for r in exp1_rows]))
    mean_nl_bpw = float(np.mean([r["nonlinear_byte_wf_v2"]["physical_bpw"] for r in exp1_rows]))
    mean_cc_m4 = float(np.mean([r["c_convex_v2"]["mode_fracs"][0] for r in exp1_rows]))
    mean_cc_m5 = float(np.mean([r["c_convex_v2"]["mode_fracs"][1] for r in exp1_rows]))
    mean_cc_m6 = float(np.mean([r["c_convex_v2"]["mode_fracs"][2] for r in exp1_rows]))
    mean_nl_m4 = float(np.mean([r["nonlinear_byte_wf_v2"]["mode_fracs"][0] for r in exp1_rows]))
    mean_nl_m5 = float(np.mean([r["nonlinear_byte_wf_v2"]["mode_fracs"][1] for r in exp1_rows]))
    mean_nl_m6 = float(np.mean([r["nonlinear_byte_wf_v2"]["mode_fracs"][2] for r in exp1_rows]))

    # Experiments 2 & 3
    bf16_rows = [
        analyze_bf16_v2_l3_and_merged(name, u16, k_group=k_group)
        for name, u16 in datasets["bf16_tensors"]
    ]
    mean_l3_0 = float(np.mean([r["l3_block_stats"]["frac_l3_eq_0"] for r in bf16_rows]))
    mean_l3_1 = float(np.mean([r["l3_block_stats"]["frac_l3_eq_1"] for r in bf16_rows]))
    mean_l3_le1 = float(np.mean([r["l3_block_stats"]["frac_l3_le_1"] for r in bf16_rows]))
    mean_ge2_ident = float(
        np.mean([r["l3_block_stats"]["frac_l3_ge_2_all_identical"] for r in bf16_rows])
    )
    mean_rank_free = float(
        np.mean([r["l3_block_stats"]["frac_rank_free_total"] for r in bf16_rows])
    )
    mean_pair_0 = float(np.mean([r["l3_block_stats"]["paired_warp_l3_eq_0"] for r in bf16_rows]))
    mean_pair_le1 = float(np.mean([r["l3_block_stats"]["paired_warp_l3_le_1"] for r in bf16_rows]))
    mean_pair_rf = float(np.mean([r["l3_block_stats"]["paired_warp_rank_free"] for r in bf16_rows]))

    # Wide-matrix subset (K > 256, representative of primary BF16 GEMM targets)
    wide_rows = [r for r in bf16_rows if r["per_row_dict"]]
    wide_ref = wide_rows if wide_rows else bf16_rows
    wide_l3_0 = float(np.mean([r["l3_block_stats"]["frac_l3_eq_0"] for r in wide_ref]))
    wide_l3_le1 = float(np.mean([r["l3_block_stats"]["frac_l3_le_1"] for r in wide_ref]))
    wide_rank_free = float(np.mean([r["l3_block_stats"]["frac_rank_free_total"] for r in wide_ref]))
    wide_pair_0 = float(np.mean([r["l3_block_stats"]["paired_warp_l3_eq_0"] for r in wide_ref]))
    wide_pair_le1 = float(np.mean([r["l3_block_stats"]["paired_warp_l3_le_1"] for r in wide_ref]))
    wide_pair_rf = float(np.mean([r["l3_block_stats"]["paired_warp_rank_free"] for r in wide_ref]))

    mean_v1_bpw = float(np.mean([r["merged_vs_dual"]["v1_physical_bpw"] for r in bf16_rows]))
    mean_dual_bpw = float(np.mean([r["merged_vs_dual"]["v2_dual_physical_bpw"] for r in bf16_rows]))
    mean_merged_bpw = float(
        np.mean([r["merged_vs_dual"]["v2_merged_physical_bpw"] for r in bf16_rows])
    )
    mean_delta_merged = float(
        np.mean([r["merged_vs_dual"]["delta_merged_vs_dual_bpw"] for r in bf16_rows])
    )
    min_delta_merged = float(
        np.min([r["merged_vs_dual"]["delta_merged_vs_dual_bpw"] for r in bf16_rows])
    )
    max_delta_merged = float(
        np.max([r["merged_vs_dual"]["delta_merged_vs_dual_bpw"] for r in bf16_rows])
    )
    worst_merged_blk = int(max(r["merged_vs_dual"]["max_merged_block_bytes"] for r in bf16_rows))
    worst_page_off = int(
        max(r["merged_vs_dual"]["max_64blk_page_local_offset_bytes"] for r in bf16_rows)
    )

    # Objective verdicts based on measured metrics
    exp1_verdict = (
        "GO (离线零成本升级，纳入 v2 打包器默认路径)"
        if mean_dsqnr >= 0.05 and min_dsqnr >= -0.02
        else (
            "CONDITIONAL (增益温和或存在尾部取舍，需按层/P99 护栏评估)"
            if mean_dsqnr > 0.0
            else "NO-GO"
        )
    )
    exp2_verdict = (
        "GO (单块免 rank 覆盖率大幅跃升，W066 B2 必做)"
        if mean_l3_le1 >= 0.65 or wide_l3_le1 >= 0.65
        else "CONDITIONAL (单 Raw8 仍有显著抬升，W066 B2 按实测开销取舍)"
    )
    # Include merged stream in W066 B-series if it saves bpw on average AND worst block stays small
    # OR eliminates 2nd offset table + L3 rank without bpw regression (> +0.01 bpw)
    include_merged_in_w066 = (mean_delta_merged <= 0.01) and (worst_page_off < 65535)
    exp3_verdict = (
        "INCLUDE_IN_W066_B4 (保留当前双流为已冻结 v2 规范真源，将合并流纳入 W066 B4 原型 A/B 对比；仅在真实 SM86 kernel 稳赢 B2 后才讨论升版)"
        if include_merged_in_w066
        else "NO-GO (位费退化或最坏块过大，不纳入 W066)"
    )

    elapsed = time.perf_counter() - t0
    return {
        "schema_version": 1,
        "date": "2026-12-13",
        "mode": datasets["mode"],
        "model_refs": datasets["model_refs"],
        "config": {
            "escape_target": escape_target,
            "sinq_iters": sinq_iters,
            "k_group": k_group,
        },
        "elapsed_seconds": _r(elapsed, 2),
        "exp1_nonlinear_waterfilling": {
            "verdict": exp1_verdict,
            "summary": {
                "num_matrices": len(exp1_rows),
                "mean_c_convex_v2_bpw": _r(mean_cc_bpw, 5),
                "mean_nonlinear_v2_bpw": _r(mean_nl_bpw, 5),
                "mean_delta_physical_bpw": _r(mean_dbpw, 5),
                "mean_delta_sqnr_db": _r(mean_dsqnr, 4),
                "min_delta_sqnr_db": _r(min_dsqnr, 4),
                "max_delta_sqnr_db": _r(max_dsqnr, 4),
                "mean_delta_p99_pct": _r(mean_dp99, 2),
                "mean_delta_max_pct": _r(mean_dmax, 2),
                "c_convex_mean_mode_fracs_4_5_6": [
                    _r(mean_cc_m4, 4),
                    _r(mean_cc_m5, 4),
                    _r(mean_cc_m6, 4),
                ],
                "nonlinear_mean_mode_fracs_4_5_6": [
                    _r(mean_nl_m4, 4),
                    _r(mean_nl_m5, 4),
                    _r(mean_nl_m6, 4),
                ],
            },
            "matrices": exp1_rows,
        },
        "exp2_bf16_l3_distribution": {
            "verdict": exp2_verdict,
            "summary": {
                "num_tensors": len(bf16_rows),
                "all_tensors_mean": {
                    "frac_l3_eq_0": _r(mean_l3_0, 4),
                    "frac_l3_eq_1": _r(mean_l3_1, 4),
                    "frac_l3_le_1": _r(mean_l3_le1, 4),
                    "frac_l3_ge_2_all_identical": _r(mean_ge2_ident, 4),
                    "frac_rank_free_total": _r(mean_rank_free, 4),
                    "paired_warp_l3_eq_0": _r(mean_pair_0, 4),
                    "paired_warp_l3_le_1": _r(mean_pair_le1, 4),
                    "paired_warp_rank_free": _r(mean_pair_rf, 4),
                },
                "wide_tensors_mean": {
                    "num_wide_tensors": len(wide_ref),
                    "frac_l3_eq_0": _r(wide_l3_0, 4),
                    "frac_l3_le_1": _r(wide_l3_le1, 4),
                    "frac_rank_free_total": _r(wide_rank_free, 4),
                    "paired_warp_l3_eq_0": _r(wide_pair_0, 4),
                    "paired_warp_l3_le_1": _r(wide_pair_le1, 4),
                    "paired_warp_rank_free": _r(wide_pair_rf, 4),
                },
            },
        },
        "exp3_bf16_merged_vs_dual": {
            "verdict": exp3_verdict,
            "include_in_w066_b_series": include_merged_in_w066,
            "summary": {
                "num_tensors": len(bf16_rows),
                "mean_v1_physical_bpw": _r(mean_v1_bpw, 5),
                "mean_v2_dual_physical_bpw": _r(mean_dual_bpw, 5),
                "mean_v2_merged_physical_bpw": _r(mean_merged_bpw, 5),
                "mean_delta_merged_vs_dual_bpw": _r(mean_delta_merged, 5),
                "min_delta_merged_vs_dual_bpw": _r(min_delta_merged, 5),
                "max_delta_merged_vs_dual_bpw": _r(max_delta_merged, 5),
                "worst_observed_merged_block_bytes": worst_merged_blk,
                "theoretical_max_merged_block_bytes_k256": _MERGED_BF16_THEORETICAL_MAX_BYTES,
                "worst_observed_64blk_page_local_offset_bytes": worst_page_off,
                "u16_max_bytes": 65535,
            },
        },
        "bf16_tensors": bf16_rows,
    }


def render_markdown_report(res: dict[str, Any]) -> str:
    e1 = res["exp1_nonlinear_waterfilling"]
    e1s = e1["summary"]
    e2 = res["exp2_bf16_l3_distribution"]
    e2a = e2["summary"]["all_tensors_mean"]
    e2w = e2["summary"]["wide_tensors_mean"]
    e3 = res["exp3_bf16_merged_vs_dual"]
    e3s = e3["summary"]

    lines: list[str] = [
        "# BitLoom Format v2 冻结前 Gate 1 补测权威报告（W068）",
        "",
        f"- 日期：{res['date']}",
        f"- 环境：Pure CPU (NumPy)，总耗时 `{res['elapsed_seconds']:.2f} s`",
        f"- 数据口径：`{res['mode']}`（与 W063 相同抽样策略，路径已脱敏为 `<SMR_MODELS_ROOT>/...`）",
        "- 机器可读原始汇总：[2026-12-13-gate1-v2-prefreeze-ablations.json](../data/2026-12-13-gate1-v2-prefreeze-ablations.json)",
        "- 复现脚本：`scripts/bench_gate1_v2_prefreeze.py`",
        "",
        "## 执行摘要与总裁决",
        "",
        "| 补测项 | 核心实测数据 | 冻结前 / W066 裁决 |",
        "| --- | --- | --- |",
        (
            f"| 1. 块级真实物理字节成本非线性 Water-filling（`{e1s['num_matrices']}` 张真实矩阵，等 `escape_int7_v2` 物理 bpw） | "
            f"均值 **`{e1s['mean_delta_sqnr_db']:+.4f} dB`**（范围 `{e1s['min_delta_sqnr_db']:+.4f}` ~ `{e1s['max_delta_sqnr_db']:+.4f} dB`），"
            f"物理位宽 `{e1s['mean_c_convex_v2_bpw']:.4f} → {e1s['mean_nonlinear_v2_bpw']:.4f} bpw`（`{e1s['mean_delta_physical_bpw']:+.5f}`），"
            f"P99 误差均值 `{e1s['mean_delta_p99_pct']:+.2f}%`，6-bit 块占比 `{e1s['c_convex_mean_mode_fracs_4_5_6'][2] * 100:.2f}% → {e1s['nonlinear_mean_mode_fracs_4_5_6'][2] * 100:.2f}%` | "
            f"**{e1['verdict']}** |"
        ),
        (
            f"| 2. `bitmap_bf16_v2` 块级 `L3_count` 与相同 Raw8 覆盖率（`{e2['summary']['num_tensors']}` 张真实张量） | "
            f"全张量单块：`L3==0` `{e2a['frac_l3_eq_0'] * 100:.2f}%` → `L3<=1` **`{e2a['frac_l3_le_1'] * 100:.2f}%`** → 含相同 Raw8 **`{e2a['frac_rank_free_total'] * 100:.2f}%`**；"
            f"宽矩阵（$K>256$）：`L3==0` `{e2w['frac_l3_eq_0'] * 100:.2f}%` → `L3<=1` **`{e2w['frac_l3_le_1'] * 100:.2f}%`** → 总免 rank **`{e2w['frac_rank_free_total'] * 100:.2f}%`**；"
            f"Warp 双块同免 rank `{e2a['paired_warp_l3_eq_0'] * 100:.2f}% → {e2a['paired_warp_rank_free'] * 100:.2f}%` | "
            f"**{e2['verdict']}** |"
        ),
        (
            f"| 3. BF16 合并流 `[packed L2][pos0, raw0]...`（64 块/页）vs 双流 `bitmap_bf16_v2`（256 块/页） | "
            f"均值位宽 `{e3s['mean_v2_dual_physical_bpw']:.4f} → {e3s['mean_v2_merged_physical_bpw']:.4f} bpw`（净差 **`{e3s['mean_delta_merged_vs_dual_bpw']:+.4f} bpw`**，"
            f"范围 `{e3s['min_delta_merged_vs_dual_bpw']:+.4f}` ~ `{e3s['max_delta_merged_vs_dual_bpw']:+.4f}`）；"
            f"实测最坏单块 **`{e3s['worst_observed_merged_block_bytes']} B`**（理论最坏 `{e3s['theoretical_max_merged_block_bytes_k256']} B`），"
            f"64 块页最大局部偏移 `{e3s['worst_observed_64blk_page_local_offset_bytes']} B < 65,535` | "
            f"**{e3['verdict']}** |"
        ),
        "",
        "---",
        "",
        "## 补测 1：`escape_int7_v2` 块级真实物理字节成本非线性 Water-filling",
        "",
        "固定与 W064 `C-convex` 相同的 17 个非裁剪候选步长及 SINQ 列尺度，按融合 64 块/页 `escape_int7_v2` 精确物理字节口径（含 `pad4` 4B 保护字与 FP32 行尺度）对比：",
        "- **基线（W064 `C-convex`）**：按线性逃逸计数 $6\\lambda$ 建行下凸包，再打包为 `escape_int7_v2`；",
        "- **非线性块字节成本（`v2-nl-wf`）**：以 $J_b(\\lambda)=\\min_{w\\in\\{4,5,6\\}, e}[D_b(w,e)+8\\lambda\\lceil we/8\\rceil]$ 二分求 $\\lambda^*$ 使总逃逸字节严格 $\\le$ 基线，最后重算闭式最优行尺度 $s_i^*$。",
        "",
        "| 真实权重矩阵 | 形状 | `C-convex` bpw | `v2-nl` bpw | `C-convex` SQNR | `v2-nl` SQNR | ΔSQNR | ΔP99 误差 | ΔMax 误差 | 模式占比 4b/5b/6b (`C-convex` → `v2-nl`) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for r in e1["matrices"]:
        cc = r["c_convex_v2"]
        nl = r["nonlinear_byte_wf_v2"]
        dl = r["delta"]
        m_cc = "/".join(f"{x * 100:.1f}" for x in cc["mode_fracs"])
        m_nl = "/".join(f"{x * 100:.1f}" for x in nl["mode_fracs"])
        lines.append(
            f"| `{r['name']}` | `{r['shape'][0]}×{r['shape'][1]}` | "
            f"{cc['physical_bpw']:.4f} | {nl['physical_bpw']:.4f} | "
            f"{cc['sqnr_db']:.4f} | {nl['sqnr_db']:.4f} | "
            f"**{dl['delta_sqnr_db']:+.4f} dB** | {dl['delta_p99_pct']:+.2f}% | {dl['delta_max_pct']:+.2f}% | "
            f"`{m_cc}% → {m_nl}%` |"
        )

    lines.extend(
        [
            "",
            f"- **均值汇总**：同物理位宽下（`{e1s['mean_c_convex_v2_bpw']:.4f} → {e1s['mean_nonlinear_v2_bpw']:.4f} bpw`，`{e1s['mean_delta_physical_bpw']:+.5f} bpw`）"
            f"SQNR 净增益 **`{e1s['mean_delta_sqnr_db']:+.4f} dB`**（范围 `{e1s['min_delta_sqnr_db']:+.4f}` ~ `{e1s['max_delta_sqnr_db']:+.4f} dB`），"
            f"P99 绝对误差变化 `{e1s['mean_delta_p99_pct']:+.2f}%`，Max 绝对误差变化 `{e1s['mean_delta_max_pct']:+.2f}%`。",
            f"- **物理机理印证**：4-bit 块占比由 `{e1s['c_convex_mean_mode_fracs_4_5_6'][0] * 100:.2f}%` 升至 `{e1s['nonlinear_mean_mode_fracs_4_5_6'][0] * 100:.2f}%`，"
            f"5-bit 块由 `{e1s['c_convex_mean_mode_fracs_4_5_6'][1] * 100:.2f}%` 变为 `{e1s['nonlinear_mean_mode_fracs_4_5_6'][1] * 100:.2f}%`，"
            f"6-bit 块由 `{e1s['c_convex_mean_mode_fracs_4_5_6'][2] * 100:.2f}%` 变为 `{e1s['nonlinear_mean_mode_fracs_4_5_6'][2] * 100:.2f}%`；"
            "算法同时回收了块尾字节零边际空位并抑制了因单个离群值触发整块升档（`+48 bit`）的浪费，且全程离线、零 CUDA 成本、零格式改动。"
            "需注意在个别离群敏感层（如 `down_proj`）放宽单点升档会带来局部最大误差抬升，离线打包落地时建议配合现有饱和护栏与高敏层约束复核。",
            "",
            "---",
            "",
            "## 补测 2：`bitmap_bf16_v2` 真实块级 `L3_count` 分布与相同 Raw8 覆盖率",
            "",
            "按 `bitmap_bf16_v2` 精确物理契约（$K>256$ 用逐行 Top-10 字典、$K\\le 256$ 自动切 `per_matrix_dict`）统计每块 `L3_count` 与唯一 Raw8 覆盖率：",
            "",
            "| 真实 BF16 张量 | 形状 (`k_group`) | Top-10 覆盖 | 均值 `L3`/块 | `L3==0` | `L3==1` | **`L3<=1`** | `L3>=2` 同 Raw8 | **总免 rank (`uniq<=1`)** | Warp 双块免 rank (`0 → uniq<=1`) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for r in res["bf16_tensors"]:
        s = r["l3_block_stats"]
        lines.append(
            f"| `{r['name']}` | `{r['shape'][0]}×{r['shape'][1]}` (`{r['k_group']}`) | "
            f"{r['top10_coverage'] * 100:.2f}% | {s['mean_e3_per_block']:.2f} | "
            f"{s['frac_l3_eq_0'] * 100:.2f}% | {s['frac_l3_eq_1'] * 100:.2f}% | "
            f"**{s['frac_l3_le_1'] * 100:.2f}%** | {s['frac_l3_ge_2_all_identical'] * 100:.2f}% | "
            f"**{s['frac_rank_free_total'] * 100:.2f}%** | "
            f"`{s['paired_warp_l3_eq_0'] * 100:.1f}% → {s['paired_warp_rank_free'] * 100:.1f}%` |"
        )

    lines.extend(
        [
            "",
            f"- **核心验证结论**：全 {e2['summary']['num_tensors']} 张真实张量均值下，单块仅靠 `L3==0` 仅覆盖 `{e2a['frac_l3_eq_0'] * 100:.2f}%`，"
            f"扩展至 **`L3<=1`（将唯一 Raw8 填入 `dict_hi` 第 8 槽）后跃升至 `{e2a['frac_l3_le_1'] * 100:.2f}%`**（宽矩阵均值 `{e2w['frac_l3_le_1'] * 100:.2f}%`），"
            f"叠加 `L3>=2` 且 Raw8 全相同的块（`+{e2a['frac_l3_ge_2_all_identical'] * 100:.2f} pp`）后总免 rank 率达 **`{e2a['frac_rank_free_total'] * 100:.2f}%`**（宽矩阵 `{e2w['frac_rank_free_total'] * 100:.2f}%`）。",
            f"- **Warp 级收益**：双 K-block 并行 Warp 同时免 rank 概率从 `{e2a['paired_warp_l3_eq_0'] * 100:.2f}%` 暴涨至 **`{e2a['paired_warp_rank_free'] * 100:.2f}%`**"
            f"（宽矩阵 `{e2w['paired_warp_l3_eq_0'] * 100:.2f}% → {e2w['paired_warp_rank_free'] * 100:.2f}%`），且**零物理格式改动**，直接锁定为 W066 B2 必选优化。",
            "",
            "---",
            "",
            "## 补测 3：BF16 合并流候选 `[packed L2][pos0, raw0]...`（64 块/页）vs 双流 `bitmap_bf16_v2`",
            "",
            "对比当前已冻结双流 `bitmap_bf16_v2`（独立 `l2_offsets` + `l3_offsets`，256 块/页）与合并流候选（每块记录 `[packed L2][pos0, raw0]...` + 单张 64 块/页分层偏移表 + 4B 保护字）：",
            "",
            "| 真实 BF16 张量 | v1 bpw | v2 双流 bpw | 合并流 bpw | **Δbpw（合并 − 双流）** | 均值/P99/最坏单块字节 | 64 块页最大局部偏移 |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )

    for r in res["bf16_tensors"]:
        m = r["merged_vs_dual"]
        lines.append(
            f"| `{r['name']}` | {m['v1_physical_bpw']:.4f} | {m['v2_dual_physical_bpw']:.4f} | "
            f"{m['v2_merged_physical_bpw']:.4f} | **{m['delta_merged_vs_dual_bpw']:+.4f}** | "
            f"`{m['mean_merged_block_bytes']:.1f} / {m['p99_merged_block_bytes']:.0f} / {m['max_merged_block_bytes']} B` | "
            f"`{m['max_64blk_page_local_offset_bytes']} B` ({m['page_local_u16_headroom_ratio'] * 100:.1f}% of u16) |"
        )

    lines.extend(
        [
            "",
            f"- **精确位费汇总**：v1 均值 `{e3s['mean_v1_physical_bpw']:.4f} bpw` → v2 双流均值 **`{e3s['mean_v2_dual_physical_bpw']:.4f} bpw`** → "
            f"合并流均值 **`{e3s['mean_v2_merged_physical_bpw']:.4f} bpw`**（净差 **`{e3s['mean_delta_merged_vs_dual_bpw']:+.4f} bpw`**，"
            f"范围 `{e3s['min_delta_merged_vs_dual_bpw']:+.4f}` ~ `{e3s['max_delta_merged_vs_dual_bpw']:+.4f} bpw`）。",
            f"- **最坏单块与页偏移安全**：全真实权重实测最坏单块仅 **`{e3s['worst_observed_merged_block_bytes']} B`**（远低于理论最坏 `608 B`），"
            f"64 块页实测最大局部偏移仅 **`{e3s['worst_observed_64blk_page_local_offset_bytes']} B`**（占 `uint16` 上限 `65,535` 仅 `{e3s['worst_observed_64blk_page_local_offset_bytes'] / 65535.0 * 100:.1f}%`）。",
            f"- **W066 B-series 明确裁决**：**{e3['verdict']}**。原因："
            "(1) 合并流在几乎所有真实张量上进一步净省位费且彻底消灭 1 张分层偏移表、1 条独立 HBM 流和全部 L3 rank 逻辑；"
            '(2) 当前 v2 双流保持为已冻结 `"0.2"` 规范真源不动（避免未测先改），W066 在 B0(v1) / B1(双流+PRMT) / B2(B1+L3<=1) / B3(寄存器消费) 之外增设 **B4（合并流原型）** 实测 SM86 真实 kernel 带宽，若 B4 相对 B2 净胜 $\\ge 2\\%$ 再择机合入。',
            "",
            "---",
            "",
            "## 样本来源（脱敏）",
            "",
            *[f"- `{ref}`" for ref in res["model_refs"]],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BitLoom Format v2 pre-freeze Gate 1 ablations.")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast deterministic synthetic smoke mode (no external checkpoints required).",
    )
    parser.add_argument(
        "--models-root", type=str, default=None, help="Optional root directory for checkpoints."
    )
    parser.add_argument(
        "--qwen35-4b", type=str, default=None, help="Path to Qwen3.5-4B checkpoint dir."
    )
    parser.add_argument(
        "--gemma4-26b", type=str, default=None, help="Path to gemma-4-26B-A4B-it dir."
    )
    parser.add_argument("--qwen4-35b", type=str, default=None, help="Path to Qwen4-35B-A3B dir.")
    parser.add_argument(
        "--zlab-dflash", type=str, default=None, help="Path to zlab-dflash safetensors file."
    )
    parser.add_argument(
        "--slice-rows", type=int, default=256, help="Rows per escape matrix slice (default: 256)."
    )
    parser.add_argument(
        "--bf16-slice-rows", type=int, default=2048, help="Rows per BF16 embedding/lm_head slice."
    )
    parser.add_argument(
        "--escape-target", type=float, default=0.18, help="Target escape rate (default: 0.18)."
    )
    parser.add_argument("--sinq-iters", type=int, default=8, help="SINQ iterations (default: 8).")
    parser.add_argument(
        "--k-group", type=int, default=256, choices=(128, 256), help="K-block size."
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON summary path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        datasets = _make_synthetic_datasets()
    else:
        datasets = _load_real_datasets(args)

    res = run_all_prefreeze_ablations(
        datasets,
        escape_target=float(args.escape_target),
        sinq_iters=int(args.sinq_iters),
        k_group=int(args.k_group),
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    md = render_markdown_report(res)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    print(
        f"[gate1-v2-prefreeze] mode={res['mode']} elapsed={res['elapsed_seconds']:.2f}s | "
        f"Exp1 dSQNR={res['exp1_nonlinear_waterfilling']['summary']['mean_delta_sqnr_db']:+.4f} dB | "
        f"Exp2 L3<=1={res['exp2_bf16_l3_distribution']['summary']['all_tensors_mean']['frac_l3_le_1'] * 100:.2f}% "
        f"(rank-free={res['exp2_bf16_l3_distribution']['summary']['all_tensors_mean']['frac_rank_free_total'] * 100:.2f}%) | "
        f"Exp3 merged-dual={res['exp3_bf16_merged_vs_dual']['summary']['mean_delta_merged_vs_dual_bpw']:+.4f} bpw"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
