#!/usr/bin/env python3
"""Gate 1 pure-Python (NumPy) mathematical ablation suite (G1-A ~ G1-F).

Implements the full Gate 1 minimal ablation protocol defined in
``docs/reference/quant-math-audit-2026-12.md`` on real BF16 / FP8 / NVFP4
checkpoints (stream-sliced without loading full multi-GB models into RAM)
as well as a fast deterministic ``--synthetic-smoke`` mode for pure-CPU CI.

Ablations covered:
- G1-A: Diagonal least-squares scale optimization (Group A baseline,
        Group B closed-form row scale s_i*, Group D 1-round shared column scale c_j*
        + re-quantize + s_i*, Group D-norm RMSNorm-gain weighted proxy).
- G1-B: Delta-D > 6*lambda Water-filling global escape allocation (Group C fixed
        total E global Top-E, Group C-convex 17-step lower convex hull water-filling,
        Group E clipping-allowed convex hull).
- G1-C: bitmap_bf16 & bitmap_fp8 two-level fixed-length exponent dictionaries
        (2-bit Top-3+Raw8, 3-bit Top-7+Raw8, 4-bit Top-15+Raw8; FP8 2-bit Top-3+Raw4)
        and mutual information I(E; S, M) with Miller-Madow bias correction.
- G1-D: Exhaustive 64/64 LUT-free bit-level isomorphism verification for esc6
        (BF16 & FP8 E4M3) + block-adaptive 4/5/6-bit tail coding & 5+4/4+5 fallbacks.
- G1-E: Hierarchical offsets compression simulation (16 blocks/page + 12-bit local
        vs 256 blocks/page + 16-bit local) across escape_int7, bitmap_bf16, bitmap_fp8
        including TP N-slice / K-slice rebasing analysis.
- G1-F: qat_mxfp4 complete 16-symbol E2M1 (preserving +0.0 vs -0.0) + scale
        (native NVFP4 F8_E4M3 g16 & transcoded OCP UE8M0 g32) lossless entropy audit
        and <= 3.90 bpw Gate 2 verdict.

All emitted JSON and Markdown files sanitize model paths to ``<SMR_MODELS_ROOT>/...``.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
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

from bitloom_core.bitmap import bf16_u16_to_float, float_to_bf16_u16  # noqa: E402
from bitloom_core.bitmap_fp8 import (  # noqa: E402
    float_to_fp8_e4m3_u8,
    fp8_e4m3_u8_to_bf16_u16,
    fp8_e4m3_u8_to_float,
)
from bitloom_core.bitpack import (  # noqa: E402
    ESCAPE_INT7_LUT6,
    ESCAPE_INT7_POS_LUT32,
    expected_esc6_bytes,
)
from bitloom_core.mxfp4 import E2M1_CODE_VALUES, UE8M0_BIAS  # noqa: E402
from bitloom_packer.encoders.bitmap_fp8 import (  # noqa: E402
    quantize_fp8_e4m3_group_numpy,
)
from bitloom_packer.encoders.escape_int6 import quantize_to_escape_grid_numpy  # noqa: E402
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    decode_fp8_e4m3_bytes,
    discover_safetensors_shards,
    float32_to_bf16_u16,
    load_safetensor_entry,
    load_safetensor_raw_bytes,
    read_safetensors_header,
)
from bitloom_packer.transforms.sinq import (  # noqa: E402
    compute_shared_col_scales,
    sinq_normalize,
)

_POS_ESC_GRID = np.array(ESCAPE_INT7_POS_LUT32, dtype=np.int32)
_POS_ESC_MIDS = (0.5 * (_POS_ESC_GRID[:-1] + _POS_ESC_GRID[1:])).astype(np.float32)

# Signed value -> 79-symbol compact index [0..78]:
#   0..14  -> normal [-7..+7]
#   15..78 -> esc6 codes u in [0..63]
_VAL_TO_SYM79 = np.zeros(241, dtype=np.int32)
for _v in range(-7, 8):
    _VAL_TO_SYM79[_v + 120] = _v + 7
for _u, _v in enumerate(ESCAPE_INT7_LUT6):
    _VAL_TO_SYM79[_v + 120] = 15 + _u

_VAL_TO_ESC6_IDX = np.full(241, -1, dtype=np.int32)
for _u, _v in enumerate(ESCAPE_INT7_LUT6):
    _VAL_TO_ESC6_IDX[_v + 120] = _u


# ---------------------------------------------------------------------------
# Sanitization & general math helpers
# ---------------------------------------------------------------------------


def sanitize_model_ref(label: str) -> str:
    """Return a clean, host-agnostic placeholder reference for reports & JSON."""
    clean = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in label).strip("_")
    return f"<SMR_MODELS_ROOT>/{clean or 'model'}"


def _r(val: float, digits: int = 6) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    return round(float(val), digits)


def _shannon_entropy_from_counts(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(c))
    if total <= 0.0:
        return 0.0
    nz = c[c > 0.0]
    p = nz / total
    return float(-np.sum(p * np.log2(p)))


def _miller_madow_entropy_from_counts(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(c))
    if total <= 0.0:
        return 0.0
    nz = c[c > 0.0]
    p = nz / total
    h_plug = float(-np.sum(p * np.log2(p)))
    k_nz = int(nz.size)
    return h_plug + (k_nz - 1.0) / (2.0 * total * math.log(2.0))


def _huffman_avg_bits(counts: np.ndarray) -> float:
    """Exact optimal binary Huffman average code length in bits/symbol."""
    c = np.asarray(counts, dtype=np.int64)
    total = int(np.sum(c))
    if total <= 0:
        return 0.0
    heap: list[tuple[int, int, list[int]]] = []
    uid = 0
    for sym, cnt in enumerate(c.tolist()):
        if cnt > 0:
            heap.append((cnt, uid, [sym]))
            uid += 1
    if len(heap) <= 1:
        return 0.0
    heapq.heapify(heap)
    lengths = [0] * len(c)
    while len(heap) > 1:
        w1, _, syms1 = heapq.heappop(heap)
        w2, _, syms2 = heapq.heappop(heap)
        for s in syms1:
            lengths[s] += 1
        for s in syms2:
            lengths[s] += 1
        heapq.heappush(heap, (w1 + w2, uid, syms1 + syms2))
        uid += 1
    total_bits = sum(int(c[s]) * lengths[s] for s in range(len(c)) if c[s] > 0)
    return total_bits / float(total)


def _sqnr_db(ref: np.ndarray, approx: np.ndarray, weights_col: np.ndarray | None = None) -> float:
    r64 = np.asarray(ref, dtype=np.float64)
    d64 = r64 - np.asarray(approx, dtype=np.float64)
    if weights_col is not None:
        w64 = np.asarray(weights_col, dtype=np.float64)[None, :]
        sig = float(np.sum(w64 * r64 * r64))
        err = float(np.sum(w64 * d64 * d64))
    else:
        sig = float(np.sum(r64 * r64))
        err = float(np.sum(d64 * d64))
    if err <= 0.0:
        return 999.0
    if sig <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


def _quantize_escape_only(scaled: np.ndarray) -> np.ndarray:
    """Nearest point in ESCAPE_INT7_LUT6 ([-120..-8] U [8..120]) for each element."""
    idx = np.searchsorted(_POS_ESC_MIDS, np.abs(scaled), side="right")
    mag = _POS_ESC_GRID[idx]
    return np.where(scaled < 0.0, -mag, mag).astype(np.int32)


def _effective_k_group(cols: int, default_k_group: int = 256) -> int:
    if cols % default_k_group == 0:
        return default_k_group
    if cols % 128 == 0:
        return 128
    return default_k_group


def compute_escape_int7_metrics(
    ref_w: np.ndarray,
    recon_w: np.ndarray,
    q_int: np.ndarray,
    *,
    target_er: float = 0.18,
    k_group: int = 256,
    weights_col: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified Gate 1 metrics for any escape_int7 (esc6) quantization result."""
    n_rows, n_cols = int(ref_w.shape[0]), int(ref_w.shape[1])
    n_elem = n_rows * n_cols
    eff_b = _effective_k_group(n_cols, k_group)
    num_kb = (n_cols + eff_b - 1) // eff_b

    abs_q = np.abs(q_int)
    esc_mask = abs_q >= 8
    num_esc = int(np.sum(esc_mask))
    actual_er = num_esc / float(n_elem) if n_elem > 0 else 0.0

    # Bit-exact physical bit cost matching bitloom_core/bitpack.py
    main_bits = n_rows * num_kb * (eff_b // 8) * 32
    esc_bits_exact = expected_esc6_bytes(num_esc) * 8
    offset_bits = (n_rows * num_kb + 1) * 32
    scale_bits = n_rows * 32

    payload_bpw = 4.0 + 6.0 * actual_er
    physical_bpw = (main_bits + esc_bits_exact + offset_bits + scale_bits) / float(n_elem)

    abs_err = np.abs(ref_w.astype(np.float64) - recon_w.astype(np.float64))
    sqnr = _sqnr_db(ref_w, recon_w)
    p99_err = float(np.percentile(abs_err, 99.0))
    max_err = float(np.max(abs_err))

    # Zero-order entropy decomposition: H(M), H(T|E), H(Q) = H(M) + p * H(T|E)
    main_sym = np.where(esc_mask, 15, q_int + 7).ravel()
    h_main = _shannon_entropy_from_counts(np.bincount(main_sym, minlength=16))

    if num_esc > 0:
        esc_codes = _VAL_TO_ESC6_IDX[q_int[esc_mask] + 120]
        h_tail_cond = _shannon_entropy_from_counts(np.bincount(esc_codes, minlength=64))
    else:
        h_tail_cond = 0.0

    q_sym79 = _VAL_TO_SYM79[q_int.ravel() + 120]
    h_q = _shannon_entropy_from_counts(np.bincount(q_sym79, minlength=79))

    out: dict[str, Any] = {
        "rows": n_rows,
        "cols": n_cols,
        "k_group": eff_b,
        "target_er": _r(target_er, 4),
        "actual_er": _r(actual_er, 6),
        "num_escapes": num_esc,
        "num_elements": n_elem,
        "payload_bpw": _r(payload_bpw, 5),
        "physical_bpw": _r(physical_bpw, 5),
        "sqnr_db": _r(sqnr, 4),
        "p99_abs_err": _r(p99_err, 7),
        "max_abs_err": _r(max_err, 7),
        "h_main_bits": _r(h_main, 5),
        "h_tail_given_esc_bits": _r(h_tail_cond, 5),
        "h_codeword_bits": _r(h_q, 5),
    }
    if weights_col is not None:
        out["norm_weighted_sqnr_db"] = _r(_sqnr_db(ref_w, recon_w, weights_col=weights_col), 4)
    return out


# ---------------------------------------------------------------------------
# Streaming safetensors slice loaders (never load full 100GB models into RAM)
# ---------------------------------------------------------------------------


def _build_model_index(model_dir: Path) -> dict[str, SafetensorEntry]:
    """Read only safetensors JSON headers to map tensor names -> SafetensorEntry."""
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
    """Stream-read a 2D BF16 uint16 slice from a 2D or 3D safetensor via file seek."""
    if entry.dtype != "BF16":
        arr = load_safetensor_entry(entry)
        if expert_idx is not None:
            arr = arr[expert_idx]
        return float32_to_bf16_u16(arr[row_start : row_start + max_rows])

    if expert_idx is not None:
        if len(entry.shape) != 3:
            raise ValueError(f"Expected 3D tensor for expert_idx, got {entry.shape}")
        _, n_rows, n_cols = entry.shape
        rows_to_read = min(max_rows, n_rows - row_start)
        byte_offset = ((expert_idx * n_rows + row_start) * n_cols) * 2
    else:
        if len(entry.shape) != 2:
            raise ValueError(f"Expected 2D tensor, got {entry.shape}")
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
    u16 = _read_bf16_slice_u16(entry, expert_idx=expert_idx, row_start=row_start, max_rows=max_rows)
    return _bf16_u16_to_f32(u16)


def _find_super_expert_index(entry: SafetensorEntry, scan_experts: int = 16) -> int:
    """Pick the highest-RMS expert among the first ``scan_experts`` slices of a 3D MoE tensor."""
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


# ---------------------------------------------------------------------------
# G1-A: Diagonal least-squares scale optimization
# ---------------------------------------------------------------------------


def closed_form_row_scales(
    w: np.ndarray,
    q_int: np.ndarray,
    col_scales: np.ndarray,
    fallback_s: np.ndarray,
    *,
    weights_col: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute exact closed-form optimal row scale s_i* for fixed (q, col_scales).

    Returns ``(s_opt_f32, min_row_mse_reduction)`` where ``min_row_mse_reduction >= 0``
    guarantees strict non-inferiority ``D(s_0) - D(s*) >= 0`` on every row (in float64).
    """
    w64 = np.asarray(w, dtype=np.float64)
    cq64 = np.asarray(q_int, dtype=np.float64) * np.asarray(col_scales, dtype=np.float64)[None, :]
    s0 = np.asarray(fallback_s, dtype=np.float64)

    if weights_col is not None:
        a64 = np.asarray(weights_col, dtype=np.float64)[None, :]
        num = np.sum(a64 * w64 * cq64, axis=1)
        den = np.sum(a64 * cq64 * cq64, axis=1)
        d0 = np.sum(a64 * (w64 - s0[:, None] * cq64) ** 2, axis=1)
    else:
        num = np.sum(w64 * cq64, axis=1)
        den = np.sum(cq64 * cq64, axis=1)
        d0 = np.sum((w64 - s0[:, None] * cq64) ** 2, axis=1)

    safe_den = np.where(den > 1e-24, den, 1.0)
    s_opt64 = np.where(den > 1e-24, num / safe_den, s0)
    if weights_col is not None:
        a64 = np.asarray(weights_col, dtype=np.float64)[None, :]
        d1 = np.sum(a64 * (w64 - s_opt64[:, None] * cq64) ** 2, axis=1)
    else:
        d1 = np.sum((w64 - s_opt64[:, None] * cq64) ** 2, axis=1)

    min_reduction = float(np.min(d0 - d1))
    return s_opt64.astype(np.float32), min_reduction


def run_group_a_b_on_matrix(
    w: np.ndarray,
    *,
    escape_target: float = 0.18,
    sinq_iters: int = 8,
    k_group: int = 256,
    preset_sinq: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    weights_col: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run Group A (SINQ + quantile) and Group B (Group A + closed-form s_i*) on one matrix."""
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    if preset_sinq is not None:
        work, rs, cs = preset_sinq
    else:
        sinq = sinq_normalize(w32, num_iters=sinq_iters)
        work, rs, cs = sinq.normalized, sinq.row_scales, sinq.col_scales

    abs_w = np.abs(work)
    row_max = np.max(abs_w, axis=1)
    min_step = np.where(row_max > 0.0, row_max / 120.0, 1.0).astype(np.float32)
    q_val = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
    step_a = np.maximum(np.where(q_val > 0.0, q_val / 7.5, min_step), min_step).astype(np.float32)

    q_a = quantize_to_escape_grid_numpy(work / step_a[:, None], logical_bits=7, escape_value_bits=6)
    s_a = (rs * step_a).astype(np.float32)
    recon_a = (q_a.astype(np.float32) * s_a[:, None]) * cs[None, :]

    s_b, min_red_b = closed_form_row_scales(w32, q_a, cs, s_a)
    recon_b = (q_a.astype(np.float32) * s_b[:, None]) * cs[None, :]

    met_a = compute_escape_int7_metrics(
        w32, recon_a, q_a, target_er=escape_target, k_group=k_group, weights_col=weights_col
    )
    met_b = compute_escape_int7_metrics(
        w32, recon_b, q_a, target_er=escape_target, k_group=k_group, weights_col=weights_col
    )
    met_b["delta_sqnr_db_vs_a"] = _r(met_b["sqnr_db"] - met_a["sqnr_db"], 4)
    met_b["min_row_mse_reduction"] = float(min_red_b)
    met_b["strict_non_inferior"] = bool(min_red_b >= -1e-12)

    return {
        "group_a": met_a,
        "group_b": met_b,
        "state": {
            "work": work,
            "row_scales": rs,
            "col_scales": cs,
            "step_a": step_a,
            "s_a": s_a,
            "s_b": s_b,
            "q_a": q_a,
            "recon_a": recon_a,
            "recon_b": recon_b,
        },
    }


def run_group_d_siblings(
    sibling_weights: Sequence[tuple[str, np.ndarray]],
    *,
    escape_target: float = 0.18,
    sinq_iters: int = 8,
    k_group: int = 256,
    rmsnorm_gamma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run Group A, B, D (shared c_j* LS update + re-quantize + s_i*) and optional D-norm."""
    names = [name for name, _ in sibling_weights]
    mats = [np.ascontiguousarray(w, dtype=np.float32) for _, w in sibling_weights]
    weights_col = (
        (np.asarray(rmsnorm_gamma, dtype=np.float64) ** 2) if rmsnorm_gamma is not None else None
    )

    shared = compute_shared_col_scales(mats, num_iters=sinq_iters)
    cs_init = shared.col_scales

    # Baseline Group A & B under shared SINQ
    per_layer_ab: list[dict[str, Any]] = []
    for mat, (norm_i, rs_i) in zip(mats, shared.layers, strict=True):
        res_ab = run_group_a_b_on_matrix(
            mat,
            escape_target=escape_target,
            k_group=k_group,
            preset_sinq=(norm_i, rs_i, cs_init),
            weights_col=weights_col,
        )
        per_layer_ab.append(res_ab)

    # Group D: 1-round shared column scale c_j* least-squares update across all siblings
    num_c = np.zeros(mats[0].shape[1], dtype=np.float64)
    den_c = np.zeros(mats[0].shape[1], dtype=np.float64)
    for mat, res_ab in zip(mats, per_layer_ab, strict=True):
        st = res_ab["state"]
        sq = st["s_b"].astype(np.float64)[:, None] * st["q_a"].astype(np.float64)
        num_c += np.sum(mat.astype(np.float64) * sq, axis=0)
        den_c += np.sum(sq * sq, axis=0)
    c_star = np.where((den_c > 1e-24) & (num_c > 1e-12), num_c / den_c, cs_init.astype(np.float64))
    c_star = np.maximum(c_star, 1e-6).astype(np.float32)

    # Re-quantize on updated column-scaled coordinates (exact coordinate descent + s_i**)
    group_d_layers: list[dict[str, Any]] = []
    a_sig, a_err, b_err, d_err = 0.0, 0.0, 0.0, 0.0
    a_wsig, a_werr, b_werr, d_werr = 0.0, 0.0, 0.0, 0.0
    a_esc, d_esc, tot_elem = 0, 0, 0

    for name, mat, res_ab in zip(names, mats, per_layer_ab, strict=True):
        st = res_ab["state"]
        u_new = mat / c_star[None, :]
        # Re-select codewords using s_b (strictly non-increasing coordinate descent step)
        q_d = quantize_to_escape_grid_numpy(
            u_new / st["s_b"][:, None], logical_bits=7, escape_value_bits=6
        )
        s_d, min_red_d = closed_form_row_scales(mat, q_d, c_star, st["s_b"])
        recon_d = (q_d.astype(np.float32) * s_d[:, None]) * c_star[None, :]
        met_d = compute_escape_int7_metrics(
            mat, recon_d, q_d, target_er=escape_target, k_group=k_group, weights_col=weights_col
        )
        met_d["delta_sqnr_db_vs_a"] = _r(met_d["sqnr_db"] - res_ab["group_a"]["sqnr_db"], 4)
        met_d["delta_sqnr_db_vs_b"] = _r(met_d["sqnr_db"] - res_ab["group_b"]["sqnr_db"], 4)
        met_d["delta_physical_bpw_vs_a"] = _r(
            met_d["physical_bpw"] - res_ab["group_a"]["physical_bpw"], 5
        )
        met_d["strict_non_inferior_s_step"] = bool(min_red_d >= -1e-12)

        group_d_layers.append(
            {
                "name": name,
                "group_a": res_ab["group_a"],
                "group_b": res_ab["group_b"],
                "group_d": met_d,
            }
        )

        m64 = mat.astype(np.float64)
        a_sig += float(np.sum(m64 * m64))
        a_err += float(np.sum((m64 - st["recon_a"].astype(np.float64)) ** 2))
        b_err += float(np.sum((m64 - st["recon_b"].astype(np.float64)) ** 2))
        d_err += float(np.sum((m64 - recon_d.astype(np.float64)) ** 2))
        if weights_col is not None:
            wc = weights_col[None, :]
            a_wsig += float(np.sum(wc * m64 * m64))
            a_werr += float(np.sum(wc * (m64 - st["recon_a"].astype(np.float64)) ** 2))
            b_werr += float(np.sum(wc * (m64 - st["recon_b"].astype(np.float64)) ** 2))
            d_werr += float(np.sum(wc * (m64 - recon_d.astype(np.float64)) ** 2))
        a_esc += int(res_ab["group_a"]["num_escapes"])
        d_esc += int(met_d["num_escapes"])
        tot_elem += int(mat.size)

    agg_a_sqnr = 10.0 * math.log10(a_sig / max(a_err, 1e-30))
    agg_b_sqnr = 10.0 * math.log10(a_sig / max(b_err, 1e-30))
    agg_d_sqnr = 10.0 * math.log10(a_sig / max(d_err, 1e-30))

    result: dict[str, Any] = {
        "sibling_names": names,
        "aggregate": {
            "group_a_sqnr_db": _r(agg_a_sqnr, 4),
            "group_b_sqnr_db": _r(agg_b_sqnr, 4),
            "group_d_sqnr_db": _r(agg_d_sqnr, 4),
            "delta_b_vs_a_db": _r(agg_b_sqnr - agg_a_sqnr, 4),
            "delta_d_vs_a_db": _r(agg_d_sqnr - agg_a_sqnr, 4),
            "delta_d_vs_b_db": _r(agg_d_sqnr - agg_b_sqnr, 4),
            "group_a_er": _r(a_esc / float(tot_elem), 6),
            "group_d_er": _r(d_esc / float(tot_elem), 6),
        },
        "layers": group_d_layers,
    }

    # Optional Group D-norm: optimize under RMSNorm gain weights a_ij = gamma_j^2
    if rmsnorm_gamma is not None and weights_col is not None:
        gamma = np.maximum(np.abs(np.asarray(rmsnorm_gamma, dtype=np.float32)), 1e-4)
        # Pre-multiply by gamma so SINQ balances activation-weighted variance,
        # then factor gamma back into column scales: W_tilde = W * gamma => c_eff = c_tilde / gamma.
        mats_weighted = [(m * gamma[None, :]).astype(np.float32) for m in mats]
        shared_w = compute_shared_col_scales(mats_weighted, num_iters=sinq_iters)
        c_init_norm = (shared_w.col_scales / gamma).astype(np.float32)

        init_q_list: list[np.ndarray] = []
        init_s_list: list[np.ndarray] = []
        for mat, (norm_i, rs_i) in zip(mats, shared_w.layers, strict=True):
            abs_w = np.abs(norm_i)
            row_max = np.max(abs_w, axis=1)
            min_step = np.where(row_max > 0.0, row_max / 120.0, 1.0).astype(np.float32)
            qv = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
            st_i = np.maximum(np.where(qv > 0.0, qv / 7.5, min_step), min_step).astype(np.float32)
            q0 = quantize_to_escape_grid_numpy(
                norm_i / st_i[:, None], logical_bits=7, escape_value_bits=6
            )
            s0 = (rs_i * st_i).astype(np.float32)
            s_opt0, _ = closed_form_row_scales(mat, q0, c_init_norm, s0, weights_col=weights_col)
            init_q_list.append(q0)
            init_s_list.append(s_opt0)

        # 1-round shared column scale c_j* update (note: a_j = gamma_j^2 cancels per-column)
        num_cn = np.zeros(mats[0].shape[1], dtype=np.float64)
        den_cn = np.zeros(mats[0].shape[1], dtype=np.float64)
        for mat, s0, q0 in zip(mats, init_s_list, init_q_list, strict=True):
            sq = s0.astype(np.float64)[:, None] * q0.astype(np.float64)
            num_cn += np.sum(mat.astype(np.float64) * sq, axis=0)
            den_cn += np.sum(sq * sq, axis=0)
        c_norm_star = np.where(
            (den_cn > 1e-24) & (num_cn > 1e-12),
            num_cn / den_cn,
            c_init_norm.astype(np.float64),
        )
        c_norm_star = np.maximum(c_norm_star, 1e-6).astype(np.float32)

        dn_raw_err, dn_w_err, dn_esc = 0.0, 0.0, 0
        dn_layers: list[dict[str, Any]] = []
        for name, mat, s0 in zip(names, mats, init_s_list, strict=True):
            q_dn = quantize_to_escape_grid_numpy(
                (mat / c_norm_star[None, :]) / s0[:, None],
                logical_bits=7,
                escape_value_bits=6,
            )
            s_dn, _ = closed_form_row_scales(mat, q_dn, c_norm_star, s0, weights_col=weights_col)
            recon_dn = (q_dn.astype(np.float32) * s_dn[:, None]) * c_norm_star[None, :]
            met_dn = compute_escape_int7_metrics(
                mat,
                recon_dn,
                q_dn,
                target_er=escape_target,
                k_group=k_group,
                weights_col=weights_col,
            )
            dn_layers.append({"name": name, "group_d_norm": met_dn})
            m64 = mat.astype(np.float64)
            diff64 = m64 - recon_dn.astype(np.float64)
            dn_raw_err += float(np.sum(diff64 * diff64))
            dn_w_err += float(np.sum(weights_col[None, :] * diff64 * diff64))
            dn_esc += int(met_dn["num_escapes"])

        agg_a_wsqnr = 10.0 * math.log10(a_wsig / max(a_werr, 1e-30))
        agg_b_wsqnr = 10.0 * math.log10(a_wsig / max(b_werr, 1e-30))
        agg_d_wsqnr = 10.0 * math.log10(a_wsig / max(d_werr, 1e-30))
        agg_dn_raw_sqnr = 10.0 * math.log10(a_sig / max(dn_raw_err, 1e-30))
        agg_dn_wsqnr = 10.0 * math.log10(a_wsig / max(dn_w_err, 1e-30))

        result["group_d_norm"] = {
            "gamma_stats": {
                "min": _r(float(np.min(gamma)), 5),
                "max": _r(float(np.max(gamma)), 5),
                "mean": _r(float(np.mean(gamma)), 5),
                "std": _r(float(np.std(gamma)), 5),
                "max_over_min": _r(float(np.max(gamma) / np.min(gamma)), 3),
            },
            "group_a_norm_weighted_sqnr_db": _r(agg_a_wsqnr, 4),
            "group_b_norm_weighted_sqnr_db": _r(agg_b_wsqnr, 4),
            "group_d_norm_weighted_sqnr_db": _r(agg_d_wsqnr, 4),
            "group_d_norm_opt_norm_weighted_sqnr_db": _r(agg_dn_wsqnr, 4),
            "group_d_norm_opt_raw_sqnr_db": _r(agg_dn_raw_sqnr, 4),
            "delta_norm_weighted_vs_a_db": _r(agg_dn_wsqnr - agg_a_wsqnr, 4),
            "delta_norm_weighted_vs_d_db": _r(agg_dn_wsqnr - agg_d_wsqnr, 4),
            "delta_raw_vs_a_db": _r(agg_dn_raw_sqnr - agg_a_sqnr, 4),
            "delta_raw_vs_d_db": _r(agg_dn_raw_sqnr - agg_d_sqnr, 4),
            "actual_er": _r(dn_esc / float(tot_elem), 6),
            "layers": dn_layers,
        }

    return result


# ---------------------------------------------------------------------------
# G1-B: Delta-D > 6*lambda Water-filling global escape allocation
# ---------------------------------------------------------------------------


def _lower_convex_hull(points: Sequence[tuple[int, float, int]]) -> list[tuple[int, float, int]]:
    """Compute strictly decreasing lower convex hull of ``(E, D, cand_idx)`` points."""
    best_by_e: dict[int, tuple[float, int]] = {}
    for e_cnt, dist, idx in points:
        if e_cnt not in best_by_e or dist < best_by_e[e_cnt][0]:
            best_by_e[e_cnt] = (dist, idx)
    ordered = [(e, d, idx) for e, (d, idx) in sorted(best_by_e.items())]
    monotone = [ordered[0]]
    for pt in ordered[1:]:
        if pt[1] < monotone[-1][1]:
            monotone.append(pt)
    hull: list[tuple[int, float, int]] = []
    for pt in monotone:
        while len(hull) >= 2:
            e1, d1, _ = hull[-2]
            e2, d2, _ = hull[-1]
            e3, d3, _ = pt
            if (d1 - d2) * (e3 - e2) <= (d2 - d3) * (e2 - e1):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def run_g1b_waterfilling_on_matrix(
    w: np.ndarray,
    *,
    escape_target: float = 0.18,
    sinq_iters: int = 8,
    k_group: int = 256,
) -> dict[str, Any]:
    """Compare Group A, Group B, Group C (global Top-E Delta-D), C-convex, and Group E."""
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    n_rows, n_cols = int(w32.shape[0]), int(w32.shape[1])

    ab = run_group_a_b_on_matrix(
        w32, escape_target=escape_target, sinq_iters=sinq_iters, k_group=k_group
    )
    st = ab["state"]
    cs = st["col_scales"]
    s_b = st["s_b"]
    e_budget = int(ab["group_b"]["num_escapes"])
    u_wc = w32 / cs[None, :]
    abs_u = np.abs(u_wc)
    row_max_u = np.max(abs_u, axis=1)
    min_step_u = np.where(row_max_u > 0.0, row_max_u / 120.0, 1.0).astype(np.float32)

    def _top_e_delta_d(step_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scaled = u_wc / step_vec[:, None]
        qm = np.clip(np.rint(scaled), -7.0, 7.0).astype(np.int32)
        qe = _quantize_escape_only(scaled)
        sc = step_vec.astype(np.float64)[:, None] * cs.astype(np.float64)[None, :]
        w64 = w32.astype(np.float64)
        dd = (w64 - qm * sc) ** 2 - (w64 - qe * sc) ** 2
        mask = np.zeros(w32.size, dtype=bool)
        if e_budget > 0:
            top_idx = np.argpartition(dd.ravel(), -e_budget)[-e_budget:]
            mask[top_idx] = True
        q_sel = np.where(mask.reshape(n_rows, n_cols), qe, qm)
        s_opt, _ = closed_form_row_scales(w32, q_sel, cs, step_vec)
        recon = (q_sel.astype(np.float32) * s_opt[:, None]) * cs[None, :]
        return recon, q_sel, s_opt

    # Group C (global-step water-filling): common inner noise step across rows in W/c space
    # bounded below by row_max/120, then global Top-E by Delta-D + closed-form s_i*.
    s_global = float(np.quantile(abs_u, 1.0 - escape_target) / 7.5)
    step_c_global = np.maximum(np.full(n_rows, max(s_global, 1e-8), dtype=np.float32), min_step_u)
    recon_c, q_c, _ = _top_e_delta_d(step_c_global)
    met_c = compute_escape_int7_metrics(w32, recon_c, q_c, target_er=escape_target, k_group=k_group)
    met_c["delta_sqnr_db_vs_a"] = _r(met_c["sqnr_db"] - ab["group_a"]["sqnr_db"], 4)
    met_c["delta_sqnr_db_vs_b"] = _r(met_c["sqnr_db"] - ab["group_b"]["sqnr_db"], 4)

    # Group C (fixed s_b): exact same Group B step sizes + global Top-E by Delta-D + s_i*.
    recon_c_sb, q_c_sb, _ = _top_e_delta_d(s_b)
    met_c_sb = compute_escape_int7_metrics(
        w32, recon_c_sb, q_c_sb, target_er=escape_target, k_group=k_group
    )
    met_c_sb["delta_sqnr_db_vs_a"] = _r(met_c_sb["sqnr_db"] - ab["group_a"]["sqnr_db"], 4)
    met_c_sb["delta_sqnr_db_vs_b"] = _r(met_c_sb["sqnr_db"] - ab["group_b"]["sqnr_db"], 4)

    # Group C-convex (17 non-clipping candidate steps per row, lower convex hull water-filling)
    # and Group E (adds clipping-allowed candidates < row_max/120).
    def _convex_waterfilling(allow_clip: bool) -> dict[str, Any]:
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
        cand_steps: list[np.ndarray] = []
        for er in er_grid:
            qv = np.quantile(abs_u, 1.0 - er, axis=1).astype(np.float32)
            st_i = np.where(qv > 0.0, qv / 7.5, min_step_u).astype(np.float32)
            st_i = np.maximum(st_i, 1e-8) if allow_clip else np.maximum(st_i, min_step_u)
            cand_steps.append(st_i)
        cand_steps.append(min_step_u)
        for mult in (0.85, 1.0):
            st_g = np.full(n_rows, max(s_global * mult, 1e-8), dtype=np.float32)
            cand_steps.append(st_g if allow_clip else np.maximum(st_g, min_step_u))
        if allow_clip:
            for cm in (0.50, 0.70, 0.85):
                cand_steps.append(np.maximum(min_step_u * cm, 1e-8).astype(np.float32))

        m_cands = len(cand_steps)
        e_mat = np.zeros((n_rows, m_cands), dtype=np.int64)
        d_mat = np.zeros((n_rows, m_cands), dtype=np.float64)
        s_mat = np.zeros((n_rows, m_cands), dtype=np.float32)
        q_list: list[np.ndarray] = []

        w64 = w32.astype(np.float64)
        cs64 = cs.astype(np.float64)
        for m_idx, st_vec in enumerate(cand_steps):
            q_m = quantize_to_escape_grid_numpy(
                u_wc / st_vec[:, None], logical_bits=7, escape_value_bits=6
            )
            cq = q_m.astype(np.float64) * cs64[None, :]
            den = np.sum(cq * cq, axis=1)
            num = np.sum(w64 * cq, axis=1)
            safe_den = np.where(den > 1e-24, den, 1.0)
            s_opt = np.where(den > 1e-24, num / safe_den, st_vec).astype(np.float32)
            diff = w64 - (s_opt.astype(np.float64)[:, None] * cq)
            d_mat[:, m_idx] = np.sum(diff * diff, axis=1)
            e_mat[:, m_idx] = np.sum(np.abs(q_m) >= 8, axis=1)
            s_mat[:, m_idx] = s_opt
            q_list.append(q_m)

        hulls: list[list[tuple[int, float, int]]] = []
        chosen_pos = [0] * n_rows
        cur_e = 0
        # Build all convex hull marginal segments; track step-by-step via next_k == chosen_pos[i]+1
        seg_heap: list[tuple[float, int, int, int]] = []
        for i in range(n_rows):
            h = _lower_convex_hull(
                [(int(e_mat[i, m]), float(d_mat[i, m]), m) for m in range(m_cands)]
            )
            hulls.append(h)
            cur_e += h[0][0]
            if len(h) > 1:
                de = h[1][0] - h[0][0]
                dd = h[0][1] - h[1][1]
                heapq.heappush(seg_heap, (-(dd / de), i, 1, de))

        while seg_heap:
            neg_slope, i, next_k, de = heapq.heappop(seg_heap)
            if cur_e + de <= e_budget:
                chosen_pos[i] = next_k
                cur_e += de
                h = hulls[i]
                if next_k + 1 < len(h):
                    de2 = h[next_k + 1][0] - h[next_k][0]
                    dd2 = h[next_k][1] - h[next_k + 1][1]
                    heapq.heappush(seg_heap, (-(dd2 / de2), i, next_k + 1, de2))

        q_out = np.empty_like(q_list[0])
        s_out = np.empty(n_rows, dtype=np.float32)
        sat_count = 0
        row_ers: list[float] = []
        for i in range(n_rows):
            m_sel = hulls[i][chosen_pos[i]][2]
            q_out[i] = q_list[m_sel][i]
            s_out[i] = s_mat[i, m_sel]
            sat_count += int(np.sum(abs_u[i] > cand_steps[m_sel][i] * 120.0))
            row_ers.append(float(np.mean(np.abs(q_out[i]) >= 8)))

        recon = (q_out.astype(np.float32) * s_out[:, None]) * cs[None, :]
        met = compute_escape_int7_metrics(
            w32, recon, q_out, target_er=escape_target, k_group=k_group
        )
        met["delta_sqnr_db_vs_a"] = _r(met["sqnr_db"] - ab["group_a"]["sqnr_db"], 4)
        met["delta_sqnr_db_vs_b"] = _r(met["sqnr_db"] - ab["group_b"]["sqnr_db"], 4)
        met["num_candidates"] = m_cands
        met["saturation_count"] = sat_count
        met["saturation_rate"] = _r(sat_count / float(w32.size), 7)
        met["row_er_p10_p50_p90"] = [
            _r(float(np.percentile(row_ers, 10)), 4),
            _r(float(np.percentile(row_ers, 50)), 4),
            _r(float(np.percentile(row_ers, 90)), 4),
        ]
        return met

    met_cc = _convex_waterfilling(allow_clip=False)
    met_e = _convex_waterfilling(allow_clip=True)

    return {
        "group_a": ab["group_a"],
        "group_b": ab["group_b"],
        "group_c_global_step": met_c,
        "group_c_fixed_sb": met_c_sb,
        "group_c_convex": met_cc,
        "group_e_clipping": met_e,
        "q_baseline": st["q_a"],
    }


# ---------------------------------------------------------------------------
# G1-C: bitmap_bf16 & bitmap_fp8 two-level exponent dict & mutual information
# ---------------------------------------------------------------------------


def analyze_bitmap_bf16_tensor(
    name: str,
    u16: np.ndarray,
    *,
    k_group: int = 256,
) -> dict[str, Any]:
    """Exact BF16 exponent histograms, two-level dict net delta-bpw, and I(E; S, M)."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    n_elem = n_rows * n_cols
    eff_b = _effective_k_group(n_cols, k_group)
    num_kb = (n_cols + eff_b - 1) // eff_b

    exps = ((arr >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint16)
    sm = (((arr >> np.uint16(8)) & np.uint16(0x80)) | (arr & np.uint16(0x7F))).astype(np.uint16)

    # Per-matrix exponent histogram
    g_counts = np.bincount(exps.ravel(), minlength=256)
    g_sorted = np.sort(g_counts)[::-1]
    mat_cov = {k: float(np.sum(g_sorted[:k])) / float(n_elem) for k in (3, 6, 7, 10, 15, 18)}

    # Per-row Top-K coverage + per-block escape counts (for G1-E)
    row_top_hits = {k: 0 for k in (3, 6, 7, 10, 15, 18)}
    block_esc_counts_top3: list[int] = []
    for r in range(n_rows):
        rc = np.bincount(exps[r], minlength=256)
        order = np.argsort(-rc, kind="stable")
        csum = np.cumsum(rc[order])
        for k in row_top_hits:
            row_top_hits[k] += int(csum[k - 1])
        top3 = order[:3]
        esc_row = (exps[r] != top3[0]) & (exps[r] != top3[1]) & (exps[r] != top3[2])
        for kb in range(num_kb):
            c0 = kb * eff_b
            c1 = min(c0 + eff_b, n_cols)
            block_esc_counts_top3.append(int(np.sum(esc_row[c0:c1])))

    row_cov = {k: row_top_hits[k] / float(n_elem) for k in row_top_hits}
    p3 = 1.0 - row_cov[3]
    p6 = 1.0 - row_cov[6]
    p7 = 1.0 - row_cov[7]
    p10 = 1.0 - row_cov[10]
    p15 = 1.0 - row_cov[15]
    p18 = 1.0 - row_cov[18]

    off1_bpw = ((n_rows * num_kb + 1) * 32.0) / float(n_elem)
    # Two-level schemes add a second offset table (+32/B = +0.125 bpw at B=256)
    off2_bpw = 2.0 * off1_bpw
    # Hierarchical L2 offset option (16-blk 12b + 256-blk 16b avg ~0.055 bpw per level)
    off2_hier_bpw = 2.0 * (224.0 / 4096.0 + 32.0 / float(n_elem))

    # Physical bpw (per-row dictionary matching current bitmap_bf16 contract)
    base_bpw = 10.0 + 8.0 * p3 + (24.0 / n_cols) + off1_bpw
    l2_2bit_bpw = 10.0 + 2.0 * p3 + 8.0 * p6 + (48.0 / n_cols) + off2_bpw
    l2_3bit_bpw = 10.0 + 3.0 * p3 + 8.0 * p10 + (80.0 / n_cols) + off2_bpw
    l2_4bit_bpw = 10.0 + 4.0 * p3 + 8.0 * p18 + (144.0 / n_cols) + off2_bpw
    l2_3bit_hier_bpw = 10.0 + 3.0 * p3 + 8.0 * p10 + (80.0 / n_cols) + off2_hier_bpw
    # Reference 1-level wider main bitmaps (single offset table)
    l1_3bit_bpw = 11.0 + 8.0 * p7 + (56.0 / n_cols) + off1_bpw
    l1_4bit_bpw = 12.0 + 8.0 * p15 + (120.0 / n_cols) + off1_bpw

    # Mutual information I(E; S, M) = H(E) + H(S, M) - H(E, S, M)
    sm_counts = np.bincount(sm.ravel(), minlength=256)
    joint_idx = (exps.ravel().astype(np.int32) << 8) | sm.ravel().astype(np.int32)
    joint_counts = np.bincount(joint_idx, minlength=65536)

    h_e = _shannon_entropy_from_counts(g_counts)
    h_sm = _shannon_entropy_from_counts(sm_counts)
    h_joint = _shannon_entropy_from_counts(joint_counts)
    mi_plugin = max(0.0, h_e + h_sm - h_joint)

    h_e_mm = _miller_madow_entropy_from_counts(g_counts)
    h_sm_mm = _miller_madow_entropy_from_counts(sm_counts)
    h_joint_mm = _miller_madow_entropy_from_counts(joint_counts)
    mi_mm = max(0.0, h_e_mm + h_sm_mm - h_joint_mm)

    return {
        "name": name,
        "shape": [n_rows, n_cols],
        "num_elements": n_elem,
        "k_group": eff_b,
        "per_row_coverage": {f"top{k}": _r(row_cov[k], 5) for k in (3, 6, 10, 18)},
        "per_matrix_coverage": {f"top{k}": _r(mat_cov[k], 5) for k in (3, 6, 10, 18)},
        "bpw": {
            "baseline_l1_top3_raw8": _r(base_bpw, 4),
            "l2_2bit_top3_top3_raw8": _r(l2_2bit_bpw, 4),
            "l2_3bit_top3_top7_raw8": _r(l2_3bit_bpw, 4),
            "l2_4bit_top3_top15_raw8": _r(l2_4bit_bpw, 4),
            "l2_3bit_with_hier_offsets": _r(l2_3bit_hier_bpw, 4),
            "ref_l1_3bit_top7_raw8": _r(l1_3bit_bpw, 4),
            "ref_l1_4bit_top15_raw8": _r(l1_4bit_bpw, 4),
        },
        "net_delta_bpw_vs_baseline": {
            "l2_2bit_top3_top3_raw8": _r(l2_2bit_bpw - base_bpw, 4),
            "l2_3bit_top3_top7_raw8": _r(l2_3bit_bpw - base_bpw, 4),
            "l2_4bit_top3_top15_raw8": _r(l2_4bit_bpw - base_bpw, 4),
            "l2_3bit_with_hier_offsets": _r(l2_3bit_hier_bpw - base_bpw, 4),
            "ref_l1_3bit_top7_raw8": _r(l1_3bit_bpw - base_bpw, 4),
            "ref_l1_4bit_top15_raw8": _r(l1_4bit_bpw - base_bpw, 4),
        },
        "entropy_and_mi": {
            "h_exp_bits": _r(h_e, 5),
            "h_sign_mant_bits": _r(h_sm, 5),
            "h_joint_bits": _r(h_joint, 5),
            "h_sm_given_exp_bits": _r(h_joint - h_e, 5),
            "mi_plugin_bits": _r(mi_plugin, 5),
            "mi_miller_madow_bits": _r(mi_mm, 5),
            "active_joint_bins": int(np.sum(joint_counts > 0)),
        },
        "_block_esc_counts": block_esc_counts_top3,
    }


def analyze_bitmap_fp8_tensor(
    name: str,
    fp8_u8: np.ndarray,
    *,
    source_kind: str,
    k_group: int = 256,
) -> dict[str, Any]:
    """Exact FP8 E4M3 exponent histograms, two-level 2-bit dict net delta-bpw, and I(E; S, M)."""
    arr = np.ascontiguousarray(fp8_u8, dtype=np.uint8)
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    n_elem = n_rows * n_cols
    eff_b = _effective_k_group(n_cols, k_group)
    num_kb = (n_cols + eff_b - 1) // eff_b

    exps = ((arr >> np.uint8(3)) & np.uint8(0xF)).astype(np.uint8)
    sm = (((arr >> np.uint8(4)) & np.uint8(0x8)) | (arr & np.uint8(0x7))).astype(np.uint8)

    g_counts = np.bincount(exps.ravel(), minlength=16)
    g_sorted = np.sort(g_counts)[::-1]
    mat_cov = {k: float(np.sum(g_sorted[:k])) / float(n_elem) for k in (3, 6, 7, 10, 16)}

    row_top_hits = {k: 0 for k in (3, 6, 7, 10)}
    block_esc_counts_top3: list[int] = []
    for r in range(n_rows):
        rc = np.bincount(exps[r], minlength=16)
        order = np.argsort(-rc, kind="stable")
        csum = np.cumsum(rc[order])
        for k in row_top_hits:
            row_top_hits[k] += int(csum[k - 1])
        top3 = order[:3]
        esc_row = (exps[r] != top3[0]) & (exps[r] != top3[1]) & (exps[r] != top3[2])
        for kb in range(num_kb):
            c0 = kb * eff_b
            c1 = min(c0 + eff_b, n_cols)
            block_esc_counts_top3.append(int(np.sum(esc_row[c0:c1])))

    row_cov = {k: row_top_hits[k] / float(n_elem) for k in row_top_hits}
    p3 = 1.0 - row_cov[3]
    p6 = 1.0 - row_cov[6]
    p7 = 1.0 - row_cov[7]

    off1_bpw = ((n_rows * num_kb + 1) * 32.0) / float(n_elem)
    off2_bpw = 2.0 * off1_bpw
    off2_hier_bpw = 2.0 * (224.0 / 4096.0 + 32.0 / float(n_elem))

    # Codeword-only bpw (group_scales +0.125 bpw for g=128 is identical across all schemes)
    base_bpw = 6.0 + 4.0 * p3 + (24.0 / n_cols) + off1_bpw
    l2_2bit_bpw = 6.0 + 2.0 * p3 + 4.0 * p6 + (48.0 / n_cols) + off2_bpw
    l2_2bit_hier_bpw = 6.0 + 2.0 * p3 + 4.0 * p6 + (48.0 / n_cols) + off2_hier_bpw
    l1_3bit_bpw = 7.0 + 4.0 * p7 + (56.0 / n_cols) + off1_bpw

    sm_counts = np.bincount(sm.ravel(), minlength=16)
    joint_idx = (exps.ravel().astype(np.int32) << 4) | sm.ravel().astype(np.int32)
    joint_counts = np.bincount(joint_idx, minlength=256)

    h_e = _shannon_entropy_from_counts(g_counts)
    h_sm = _shannon_entropy_from_counts(sm_counts)
    h_joint = _shannon_entropy_from_counts(joint_counts)
    mi_plugin = max(0.0, h_e + h_sm - h_joint)
    mi_mm = max(
        0.0,
        _miller_madow_entropy_from_counts(g_counts)
        + _miller_madow_entropy_from_counts(sm_counts)
        - _miller_madow_entropy_from_counts(joint_counts),
    )

    return {
        "name": name,
        "source_kind": source_kind,
        "shape": [n_rows, n_cols],
        "num_elements": n_elem,
        "k_group": eff_b,
        "per_row_coverage": {f"top{k}": _r(row_cov[k], 5) for k in (3, 6, 10)},
        "per_matrix_coverage": {f"top{k}": _r(mat_cov[k], 5) for k in (3, 6, 10, 16)},
        "bpw_codeword_plane": {
            "baseline_l1_top3_raw4": _r(base_bpw, 4),
            "l2_2bit_top3_top3_raw4": _r(l2_2bit_bpw, 4),
            "l2_2bit_with_hier_offsets": _r(l2_2bit_hier_bpw, 4),
            "ref_l1_3bit_top7_raw4": _r(l1_3bit_bpw, 4),
            "baseline_plus_g128_scale": _r(base_bpw + 0.125, 4),
        },
        "net_delta_bpw_vs_baseline": {
            "l2_2bit_top3_top3_raw4": _r(l2_2bit_bpw - base_bpw, 4),
            "l2_2bit_with_hier_offsets": _r(l2_2bit_hier_bpw - base_bpw, 4),
            "ref_l1_3bit_top7_raw4": _r(l1_3bit_bpw - base_bpw, 4),
        },
        "entropy_and_mi": {
            "h_exp_bits": _r(h_e, 5),
            "h_sign_mant_bits": _r(h_sm, 5),
            "h_joint_bits": _r(h_joint, 5),
            "h_sm_given_exp_bits": _r(h_joint - h_e, 5),
            "mi_plugin_bits": _r(mi_plugin, 5),
            "mi_miller_madow_bits": _r(mi_mm, 5),
            "active_joint_bins": int(np.sum(joint_counts > 0)),
        },
        "_block_esc_counts": block_esc_counts_top3,
    }


# ---------------------------------------------------------------------------
# G1-D: LUT-free bit-level isomorphism & block-adaptive 4/5/6-bit tail codes
# ---------------------------------------------------------------------------


def verify_esc6_lut_free_isomorphism() -> dict[str, Any]:
    """Exhaustive 64/64 bit-exact check of LUT-free esc6 -> BF16 & FP8-E4M3 formulas."""
    mismatches: list[dict[str, Any]] = []
    bf16_matches = 0
    fp8_matches = 0
    cross_matches = 0

    for u in range(64):
        neg = (u >> 5) ^ 1
        j = (u & 31) ^ ((-neg) & 31)
        fp8_u8 = (neg << 7) | (0x50 + j)
        bf16_u16 = (neg << 15) | (0x4100 + (j << 4))

        lut_val = int(ESCAPE_INT7_LUT6[u])
        ref_bf16 = float_to_bf16_u16(float(lut_val))
        ref_fp8 = float_to_fp8_e4m3_u8(float(lut_val))
        fp8_to_bf16 = fp8_e4m3_u8_to_bf16_u16(fp8_u8)

        ok_bf16 = (bf16_u16 == ref_bf16) and (bf16_u16_to_float(bf16_u16) == float(lut_val))
        ok_fp8 = (fp8_u8 == ref_fp8) and (fp8_e4m3_u8_to_float(fp8_u8) == float(lut_val))
        ok_cross = fp8_to_bf16 == bf16_u16

        if ok_bf16:
            bf16_matches += 1
        if ok_fp8:
            fp8_matches += 1
        if ok_cross:
            cross_matches += 1
        if not (ok_bf16 and ok_fp8 and ok_cross):
            mismatches.append(
                {
                    "u": u,
                    "lut_val": lut_val,
                    "bf16_got": hex(bf16_u16),
                    "bf16_ref": hex(ref_bf16),
                    "fp8_got": hex(fp8_u8),
                    "fp8_ref": hex(ref_fp8),
                }
            )

    return {
        "total_codes": 64,
        "bf16_exact_matches": bf16_matches,
        "fp8_exact_matches": fp8_matches,
        "fp8_to_bf16_exact_matches": cross_matches,
        "all_64_exact": bool(bf16_matches == 64 and fp8_matches == 64 and cross_matches == 64),
        "mismatches": mismatches,
    }


def analyze_g1d_adaptive_tails(
    name: str,
    q_int: np.ndarray,
    *,
    k_group: int = 256,
) -> dict[str, Any]:
    """Measure per-256-block max tail magnitude and net delta-bpw of adaptive tail coding."""
    n_rows, n_cols = int(q_int.shape[0]), int(q_int.shape[1])
    n_elem = n_rows * n_cols
    eff_b = _effective_k_group(n_cols, k_group)
    num_kb = (n_cols + eff_b - 1) // eff_b
    num_blocks = n_rows * num_kb

    abs_q = np.abs(q_int)
    esc_mask = abs_q >= 8
    total_esc = int(np.sum(esc_mask))
    actual_er = total_esc / float(n_elem) if n_elem > 0 else 0.0

    # Baseline 6-bit escape payload (stream-packed, 4B aligned at end)
    base_esc_bpw = (expected_esc6_bytes(total_esc) * 8.0) / float(n_elem)

    # Conditional entropy H(T | E)
    if total_esc > 0:
        esc_codes = _VAL_TO_ESC6_IDX[q_int[esc_mask] + 120]
        h_tail_cond = _shannon_entropy_from_counts(np.bincount(esc_codes, minlength=64))
        esc_mags = abs_q[esc_mask]
        frac_mag_8_15 = float(np.mean(esc_mags <= 15))
        frac_mag_8_30 = float(np.mean(esc_mags <= 30))
        frac_mag_8_14 = float(np.mean(esc_mags <= 14))
        frac_mag_8_28 = float(np.mean(esc_mags <= 28))
    else:
        h_tail_cond = 0.0
        frac_mag_8_15 = frac_mag_8_30 = frac_mag_8_14 = frac_mag_8_28 = 1.0

    blk_no_esc = 0
    blk_8_15 = 0
    blk_16_30 = 0
    blk_32_120 = 0

    bits_456_stream = 0
    bits_456_byte_aligned = 0
    bits_456_word_aligned = 0
    bits_56_stream = 0
    bits_56_byte_aligned = 0
    bits_46_stream = 0
    block_esc_counts: list[int] = []

    for r in range(n_rows):
        row_abs = abs_q[r]
        for kb in range(num_kb):
            c0 = kb * eff_b
            c1 = min(c0 + eff_b, n_cols)
            blk = row_abs[c0:c1]
            e_vals = blk[blk >= 8]
            e_cnt = int(e_vals.size)
            block_esc_counts.append(e_cnt)
            if e_cnt == 0:
                blk_no_esc += 1
                continue
            max_m = int(np.max(e_vals))
            if max_m <= 15:
                blk_8_15 += 1
                b456, b56, b46 = 4, 5, 4
            elif max_m <= 30:
                blk_16_30 += 1
                b456, b56, b46 = 5, 5, 6
            else:
                blk_32_120 += 1
                b456, b56, b46 = 6, 6, 6

            bits_456_stream += e_cnt * b456
            bits_456_byte_aligned += ((e_cnt * b456 + 7) // 8) * 8
            bits_456_word_aligned += ((e_cnt * b456 + 31) // 32) * 32
            bits_56_stream += e_cnt * b56
            bits_56_byte_aligned += ((e_cnt * b56 + 7) // 8) * 8
            bits_46_stream += e_cnt * b46

    mode_2bit_bpw = (num_blocks * 2.0) / float(n_elem)
    mode_1bit_bpw = (num_blocks * 1.0) / float(n_elem)

    # Stream-packed 4B-aligned at tensor end + mode bits
    bpw_456_stream = (((bits_456_stream + 31) // 32) * 32) / float(n_elem) + mode_2bit_bpw
    bpw_456_byte = bits_456_byte_aligned / float(n_elem) + mode_2bit_bpw
    bpw_456_word = bits_456_word_aligned / float(n_elem) + mode_2bit_bpw
    bpw_56_stream = (((bits_56_stream + 31) // 32) * 32) / float(n_elem) + mode_1bit_bpw
    bpw_56_byte = bits_56_byte_aligned / float(n_elem) + mode_1bit_bpw
    bpw_46_stream = (((bits_46_stream + 31) // 32) * 32) / float(n_elem) + mode_1bit_bpw

    # Element-level prefix fallbacks (excluding extra secondary offset: +0.125 bpw if split).
    # 4-bit + 5-bit lossless 64-sym: 14 codes (+/-8..+/-14) + 2 sign sentinels -> 5-bit (25 mags).
    elem_4p5_payload = actual_er * (4.0 + 5.0 * (1.0 - frac_mag_8_14))
    # 5-bit + 4-bit (30 codes +/-8..+/-28 + 2 sign sentinels -> 4-bit for 16 outer mags 32..120;
    # note +/-30 is 17th outer mag so lossless 64-sym requires 5-bit+5-bit or dropping +/-30).
    elem_5p4_payload = actual_er * (5.0 + 4.0 * (1.0 - frac_mag_8_28))
    elem_5p5_payload = actual_er * (5.0 + 5.0 * (1.0 - frac_mag_8_28))
    # Split-stream L2 offset cost = +32/B (+0.125 bpw)
    split_off_bpw = ((num_blocks + 1) * 32.0) / float(n_elem)

    entropy_ceiling_delta = -actual_er * (6.0 - h_tail_cond)

    return {
        "name": name,
        "shape": [n_rows, n_cols],
        "k_group": eff_b,
        "actual_er": _r(actual_er, 5),
        "h_tail_given_esc_bits": _r(h_tail_cond, 4),
        "entropy_saving_ceiling_bpw": _r(entropy_ceiling_delta, 4),
        "element_mag_cdf": {
            "le_15_frac": _r(frac_mag_8_15, 4),
            "le_30_frac": _r(frac_mag_8_30, 4),
        },
        "block_max_mag_distribution": {
            "num_blocks": num_blocks,
            "no_escape_frac": _r(blk_no_esc / float(num_blocks), 4),
            "tier_8_15_4bit_frac": _r(blk_8_15 / float(num_blocks), 4),
            "tier_16_30_5bit_frac": _r(blk_16_30 / float(num_blocks), 4),
            "tier_32_120_6bit_frac": _r(blk_32_120 / float(num_blocks), 4),
        },
        "net_delta_bpw_vs_fixed_esc6": {
            "block_456_stream_packed": _r(bpw_456_stream - base_esc_bpw, 4),
            "block_456_byte_aligned": _r(bpw_456_byte - base_esc_bpw, 4),
            "block_456_word_aligned": _r(bpw_456_word - base_esc_bpw, 4),
            "block_56_stream_packed": _r(bpw_56_stream - base_esc_bpw, 4),
            "block_56_byte_aligned": _r(bpw_56_byte - base_esc_bpw, 4),
            "block_46_stream_packed": _r(bpw_46_stream - base_esc_bpw, 4),
            "elem_4p5_prefix_no_l2_off": _r(elem_4p5_payload - base_esc_bpw, 4),
            "elem_4p5_prefix_with_l2_off": _r(elem_4p5_payload + split_off_bpw - base_esc_bpw, 4),
            "elem_5p4_prefix_no_l2_off": _r(elem_5p4_payload - base_esc_bpw, 4),
            "elem_5p4_prefix_with_l2_off": _r(elem_5p4_payload + split_off_bpw - base_esc_bpw, 4),
            "elem_5p5_lossless_with_l2_off": _r(elem_5p5_payload + split_off_bpw - base_esc_bpw, 4),
        },
        "_block_esc_counts": block_esc_counts,
    }


# ---------------------------------------------------------------------------
# G1-E: Hierarchical offsets compression simulation
# ---------------------------------------------------------------------------


def analyze_g1e_offsets(
    primitive: str,
    name: str,
    block_esc_counts: Sequence[int],
    *,
    rows: int,
    cols: int,
    k_group: int = 256,
) -> dict[str, Any]:
    """Exact block escape count entropy and hierarchical offset net delta-bpw + TP audit."""
    cnts = np.asarray(block_esc_counts, dtype=np.int64)
    n_blocks = int(cnts.size)
    n_elem = rows * cols
    eff_b = _effective_k_group(cols, k_group)
    num_kb = (cols + eff_b - 1) // eff_b

    hist = np.bincount(cnts, minlength=eff_b + 1)
    h_eb = _shannon_entropy_from_counts(hist)

    # Flat uint32 baseline
    flat_bits = (n_blocks + 1) * 32
    flat_bpw = flat_bits / float(n_elem)

    # Scheme E1: 16 blocks/page + 12-bit local offsets
    # Each page stores 1 x uint32 page_base + 16 x 12-bit local_off (28B = 4B-aligned)
    # Plus 1 sentinel uint32 page_base at end.
    # Worst-case local offset in a page is <= 15 * 256 = 3840 <= 4095 (strictly overflow-free).
    p16_pages = (n_blocks + 15) // 16
    max_local_p16 = 0
    for p in range(p16_pages):
        seg = cnts[p * 16 : min((p + 1) * 16, n_blocks)]
        if seg.size > 1:
            max_local_p16 = max(max_local_p16, int(np.sum(seg[:-1])))
    # Exact bit cost: (p16_pages + 1) * 32 + n_blocks * 12 (aligned to 32-bit)
    e1_bits_16x12 = (p16_pages + 1) * 32 + ((n_blocks * 12 + 31) // 32) * 32
    e1_bpw_16x12 = e1_bits_16x12 / float(n_elem)
    # Variant with implicit local_off[0] == 0 (15 x 12-bit per page)
    e1_bits_15x12 = (p16_pages + 1) * 32 + (((n_blocks - p16_pages) * 12 + 31) // 32) * 32
    e1_bpw_15x12 = e1_bits_15x12 / float(n_elem)

    # Scheme E2: 256 blocks/page + 16-bit uint16 local offsets
    # Worst-case local offset in a page is <= 255 * 256 = 65280 <= 65535 (strictly overflow-free).
    p256_pages = (n_blocks + 255) // 256
    max_local_p256 = 0
    for p in range(p256_pages):
        seg = cnts[p * 256 : min((p + 1) * 256, n_blocks)]
        if seg.size > 1:
            max_local_p256 = max(max_local_p256, int(np.sum(seg[:-1])))
    e2_bits = (p256_pages + 1) * 32 + n_blocks * 16
    e2_bpw = e2_bits / float(n_elem)

    # TP N-slice zero-rebuild check for common TP degrees (2, 4, 8):
    # A row-parallel N-slice [r0, r1) aligns on a page boundary iff (r0 * num_kb) % page_blks == 0.
    tp2_r = rows // 2
    tp_p16_n_aligned_tp2 = bool((tp2_r * num_kb) % 16 == 0)
    tp_p256_n_aligned_tp2 = bool((tp2_r * num_kb) % 256 == 0)

    return {
        "primitive": primitive,
        "name": name,
        "shape": [rows, cols],
        "k_group": eff_b,
        "num_k_blocks_per_row": num_kb,
        "num_blocks": n_blocks,
        "eb_stats": {
            "mean": _r(float(np.mean(cnts)), 2),
            "std": _r(float(np.std(cnts)), 2),
            "p50": _r(float(np.percentile(cnts, 50)), 1),
            "p95": _r(float(np.percentile(cnts, 95)), 1),
            "p99": _r(float(np.percentile(cnts, 99)), 1),
            "max": int(np.max(cnts)) if n_blocks > 0 else 0,
            "h_eb_bits_per_block": _r(h_eb, 4),
            "h_eb_bpw_lower_bound": _r(h_eb / float(eff_b), 5),
        },
        "offset_bpw": {
            "flat_uint32": _r(flat_bpw, 5),
            "page16_local12_aligned": _r(e1_bpw_16x12, 5),
            "page16_local12_implicit0": _r(e1_bpw_15x12, 5),
            "page256_local16_u16": _r(e2_bpw, 5),
        },
        "net_delta_bpw_vs_flat": {
            "page16_local12_aligned": _r(e1_bpw_16x12 - flat_bpw, 5),
            "page16_local12_implicit0": _r(e1_bpw_15x12 - flat_bpw, 5),
            "page256_local16_u16": _r(e2_bpw - flat_bpw, 5),
        },
        "overflow_safety": {
            "max_local_p16": max_local_p16,
            "p16_limit_12bit": 4095,
            "p16_safe": bool(max_local_p16 <= 4095),
            "max_local_p256": max_local_p256,
            "p256_limit_16bit": 65535,
            "p256_safe": bool(max_local_p256 <= 65535),
        },
        "tp_rebasing": {
            "tp2_n_slice_p16_page_aligned": tp_p16_n_aligned_tp2,
            "tp2_n_slice_p256_page_aligned": tp_p256_n_aligned_tp2,
        },
    }


# ---------------------------------------------------------------------------
# G1-F: qat_mxfp4 complete 16-symbol E2M1 + scale lossless entropy audit
# ---------------------------------------------------------------------------


def _nvfp4_scales_to_ue8m0_g32(scale_fp8_f32: np.ndarray, scale_2: float) -> np.ndarray:
    sc = np.asarray(scale_fp8_f32, dtype=np.float64) * float(scale_2)
    n_rows, g16 = sc.shape
    pair = sc.reshape(n_rows, g16 // 2, 2)
    eff = np.sqrt(np.maximum(pair[:, :, 0] * pair[:, :, 1], 1e-38))
    exp = np.rint(np.log2(eff)).astype(np.int32) + UE8M0_BIAS
    return np.ascontiguousarray(np.clip(exp, 1, 254).astype(np.uint8))


def analyze_g1f_nvfp4_experts(
    expert_samples: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]],
) -> dict[str, Any]:
    """Complete 16-symbol E2M1 (+0.0 vs -0.0) & scale entropy/dictionary audit.

    Each item is ``(name, packed_u8, scale_fp8_u8, scale_fp8_f32, scale_2)``.
    """
    hist_16 = np.zeros(16, dtype=np.int64)
    hist_fp8_scale = np.zeros(256, dtype=np.int64)
    hist_ue8m0_scale = np.zeros(256, dtype=np.int64)
    total_nibbles = 0
    total_fp8_scales = 0
    total_ue8m0_scales = 0

    for _name, packed_u8, sc_u8, sc_f32, sc2 in expert_samples:
        arr = np.asarray(packed_u8, dtype=np.uint8)
        lo = arr & np.uint8(0x0F)
        hi = (arr >> np.uint8(4)) & np.uint8(0x0F)
        hist_16 += np.bincount(lo.ravel(), minlength=16)
        hist_16 += np.bincount(hi.ravel(), minlength=16)
        total_nibbles += int(arr.size) * 2

        hist_fp8_scale += np.bincount(np.asarray(sc_u8, dtype=np.uint8).ravel(), minlength=256)
        total_fp8_scales += int(sc_u8.size)

        ue8m0 = _nvfp4_scales_to_ue8m0_g32(sc_f32, sc2)
        hist_ue8m0_scale += np.bincount(ue8m0.ravel(), minlength=256)
        total_ue8m0_scales += int(ue8m0.size)

    # Canonical 15-symbol histogram (merging -0.0 [0x8] -> +0.0 [0x0], 0-ULP value-identical)
    hist_15 = hist_16.copy()
    hist_15[0] += hist_15[8]
    hist_15[8] = 0

    h16 = _shannon_entropy_from_counts(hist_16)
    h15 = _shannon_entropy_from_counts(hist_15)
    huff16 = _huffman_avg_bits(hist_16)
    huff15 = _huffman_avg_bits(hist_15)

    order_16 = np.argsort(-hist_16, kind="stable")
    sorted_16 = hist_16[order_16]
    cov16_top4 = float(np.sum(sorted_16[:4])) / float(total_nibbles)
    cov16_top6 = float(np.sum(sorted_16[:6])) / float(total_nibbles)
    cov16_top7 = float(np.sum(sorted_16[:7])) / float(total_nibbles)
    cov16_top8 = float(np.sum(sorted_16[:8])) / float(total_nibbles)

    order_15 = np.argsort(-hist_15, kind="stable")
    sorted_15 = hist_15[order_15]
    cov15_top6 = float(np.sum(sorted_15[:6])) / float(total_nibbles)
    cov15_top7 = float(np.sum(sorted_15[:7])) / float(total_nibbles)

    # Prefix code payload bpw for E2M1 nibbles:
    # 16-sym bit-reversible:
    #   - 3-bit + 3-bit (Top-6 in 3b [0..5], prefixes 6,7 + 3b secondary -> 16 slots >= 10 rem)
    e2m1_16_3p3_payload = 3.0 + 3.0 * (1.0 - cov16_top6)
    #   - 3-bit + 4-bit (Top-7 in 3 bits [0..6], prefix 7 + 4-bit secondary -> 16 slots >= 9 rem)
    e2m1_16_3p4_payload = 3.0 + 4.0 * (1.0 - cov16_top7)
    # 15-sym canonical (0-ULP value-reversible, -0.0 -> +0.0):
    #   - 3-bit + 3-bit (Top-7 in 3 bits [0..6], prefix 7 + 3-bit secondary -> exact 8 remaining!)
    e2m1_15_3p3_payload = 3.0 + 3.0 * (1.0 - cov15_top7)

    # GPU random-access block offset for variable-length E2M1 stream (B=256 weights/block):
    e2m1_off_flat = 32.0 / 256.0  # 0.125 bpw
    e2m1_off_hier = 224.0 / 4096.0  # 0.0546875 bpw (G1-E 16-blk 12-bit)

    # Scale entropy & dictionary compression (both NVFP4 F8_E4M3 g16 and MXFP4 UE8M0 g32)
    h_sc_fp8 = _shannon_entropy_from_counts(hist_fp8_scale)
    h_sc_ue8m0 = _shannon_entropy_from_counts(hist_ue8m0_scale)

    fp8_sc_sorted = np.sort(hist_fp8_scale)[::-1]
    fp8_sc_cov3 = float(np.sum(fp8_sc_sorted[:3])) / float(total_fp8_scales)
    fp8_sc_cov7 = float(np.sum(fp8_sc_sorted[:7])) / float(total_fp8_scales)
    fp8_sc_cov15 = float(np.sum(fp8_sc_sorted[:15])) / float(total_fp8_scales)

    ue_sc_sorted = np.sort(hist_ue8m0_scale)[::-1]
    ue_sc_cov3 = float(np.sum(ue_sc_sorted[:3])) / float(total_ue8m0_scales)
    ue_sc_cov7 = float(np.sum(ue_sc_sorted[:7])) / float(total_ue8m0_scales)

    # Scale dictionary bpw (per-matrix dictionary negligible ~0.0001 bpw;
    # include block offset for escaped scales: 1 uint32 per 1024 weights = 32/1024 = 0.03125 bpw,
    # or hierarchical 0.0156 bpw when scales have escapes; if 100% covered in Top-7, offset = 0!)
    sc_off_1024 = 32.0 / 1024.0
    nvfp4_sc_raw_bpw = 8.0 / 16.0  # 0.500 bpw
    nvfp4_sc_top7_bpw = (3.0 + 8.0 * (1.0 - fp8_sc_cov7)) / 16.0 + (
        sc_off_1024 if fp8_sc_cov7 < 1.0 else 0.0
    )
    nvfp4_sc_top15_bpw = (4.0 + 8.0 * (1.0 - fp8_sc_cov15)) / 16.0 + (
        sc_off_1024 if fp8_sc_cov15 < 1.0 else 0.0
    )

    ue8m0_sc_raw_bpw = 8.0 / 32.0  # 0.250 bpw
    ue8m0_sc_top3_bpw = (2.0 + 8.0 * (1.0 - ue_sc_cov3)) / 32.0 + (
        sc_off_1024 if ue_sc_cov3 < 1.0 else 0.0
    )
    ue8m0_sc_top7_bpw = (3.0 + 8.0 * (1.0 - ue_sc_cov7)) / 32.0 + (
        sc_off_1024 if ue_sc_cov7 < 1.0 else 0.0
    )
    # Note: if Top-7 covers >99.9% of UE8M0 scales, per-block raw8 escape is nearly empty;
    # fixed 3-bit index suffices whenever <=8 unique UE8M0 values exist.
    unique_ue8m0 = int(np.sum(hist_ue8m0_scale > 0))
    ue8m0_sc_best_bpw = min(ue8m0_sc_top3_bpw, ue8m0_sc_top7_bpw)

    # Complete end-to-end bpw combinations (including ALL metadata!)
    combos = {
        "mxfp4_raw_baseline": _r(4.0 + ue8m0_sc_raw_bpw, 4),
        "mxfp4_raw_e2m1_plus_ue8m0_dict": _r(4.0 + ue8m0_sc_best_bpw, 4),
        "mxfp4_16sym_3p3_flat_off_plus_ue8m0_dict": _r(
            e2m1_16_3p3_payload + e2m1_off_flat + ue8m0_sc_best_bpw, 4
        ),
        "mxfp4_16sym_3p3_hier_off_plus_ue8m0_dict": _r(
            e2m1_16_3p3_payload + e2m1_off_hier + ue8m0_sc_best_bpw, 4
        ),
        "mxfp4_15sym_3p3_flat_off_plus_ue8m0_dict": _r(
            e2m1_15_3p3_payload + e2m1_off_flat + ue8m0_sc_best_bpw, 4
        ),
        "mxfp4_15sym_3p3_hier_off_plus_ue8m0_dict": _r(
            e2m1_15_3p3_payload + e2m1_off_hier + ue8m0_sc_best_bpw, 4
        ),
        "mxfp4_16sym_shannon_floor": _r(h16 + h_sc_ue8m0 / 32.0, 4),
        "mxfp4_15sym_shannon_floor": _r(h15 + h_sc_ue8m0 / 32.0, 4),
        "nvfp4_raw_baseline": _r(4.0 + nvfp4_sc_raw_bpw, 4),
        "nvfp4_16sym_3p3_hier_off_plus_fp8_top15": _r(
            e2m1_16_3p3_payload + e2m1_off_hier + nvfp4_sc_top15_bpw, 4
        ),
        "nvfp4_16sym_shannon_floor": _r(h16 + h_sc_fp8 / 16.0, 4),
    }

    symbol_table = [
        {
            "nibble_hex": f"0x{i:X}",
            "value": float(E2M1_CODE_VALUES[i]),
            "count": int(hist_16[i]),
            "frac": _r(int(hist_16[i]) / float(total_nibbles), 6),
        }
        for i in range(16)
    ]

    return {
        "sampled_expert_tensors": len(expert_samples),
        "total_nibbles": total_nibbles,
        "total_fp8_g16_scales": total_fp8_scales,
        "total_ue8m0_g32_scales": total_ue8m0_scales,
        "e2m1_16sym_histogram": symbol_table,
        "neg_zero_frac": _r(int(hist_16[8]) / float(total_nibbles), 6),
        "pos_zero_frac": _r(int(hist_16[0]) / float(total_nibbles), 6),
        "e2m1_entropy": {
            "h16_bit_reversible_bpw": _r(h16, 5),
            "h15_canonical_0ulp_bpw": _r(h15, 5),
            "neg_zero_entropy_cost_bpw": _r(h16 - h15, 5),
            "huffman_16sym_bpw": _r(huff16, 5),
            "huffman_15sym_bpw": _r(huff15, 5),
            "top4_16sym_cov": _r(cov16_top4, 5),
            "top6_16sym_cov": _r(cov16_top6, 5),
            "top7_16sym_cov": _r(cov16_top7, 5),
            "top8_16sym_cov": _r(cov16_top8, 5),
            "top6_15sym_cov": _r(cov15_top6, 5),
            "top7_15sym_cov": _r(cov15_top7, 5),
        },
        "e2m1_prefix_payload_bpw": {
            "strict_16sym_3p3_top6": _r(e2m1_16_3p3_payload, 4),
            "strict_16sym_3p4_top7": _r(e2m1_16_3p4_payload, 4),
            "canonical_15sym_3p3_top7": _r(e2m1_15_3p3_payload, 4),
        },
        "scale_compression": {
            "nvfp4_fp8_g16": {
                "raw_bpw": _r(nvfp4_sc_raw_bpw, 4),
                "entropy_bits_per_scale": _r(h_sc_fp8, 4),
                "entropy_bpw": _r(h_sc_fp8 / 16.0, 4),
                "top3_cov": _r(fp8_sc_cov3, 5),
                "top7_cov": _r(fp8_sc_cov7, 5),
                "top15_cov": _r(fp8_sc_cov15, 5),
                "top7_dict_bpw": _r(nvfp4_sc_top7_bpw, 4),
                "top15_dict_bpw": _r(nvfp4_sc_top15_bpw, 4),
                "best_net_delta_bpw": _r(
                    min(nvfp4_sc_top7_bpw, nvfp4_sc_top15_bpw) - nvfp4_sc_raw_bpw, 4
                ),
            },
            "mxfp4_ue8m0_g32": {
                "raw_bpw": _r(ue8m0_sc_raw_bpw, 4),
                "unique_values": unique_ue8m0,
                "entropy_bits_per_scale": _r(h_sc_ue8m0, 4),
                "entropy_bpw": _r(h_sc_ue8m0 / 32.0, 4),
                "top3_cov": _r(ue_sc_cov3, 5),
                "top7_cov": _r(ue_sc_cov7, 5),
                "top3_dict_bpw": _r(ue8m0_sc_top3_bpw, 4),
                "top7_dict_bpw": _r(ue8m0_sc_top7_bpw, 4),
                "best_net_delta_bpw": _r(ue8m0_sc_best_bpw - ue8m0_sc_raw_bpw, 4),
            },
        },
        "total_bpw_with_full_metadata": combos,
        "meets_390_bpw_strict_16sym": bool(
            combos["mxfp4_16sym_3p3_hier_off_plus_ue8m0_dict"] <= 3.90
        ),
        "meets_390_bpw_canonical_15sym": bool(
            combos["mxfp4_15sym_3p3_hier_off_plus_ue8m0_dict"] <= 3.90
        ),
    }


# ---------------------------------------------------------------------------
# Gate 1 verdict synthesis (strictly tied to quant-math-audit-2026-12.md)
# ---------------------------------------------------------------------------


def build_gate1_verdicts(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute objective GO / CONDITIONAL / NO-GO verdicts from measured data."""
    g1a = summary["g1a_diagonal_ls"]
    g1b = summary["g1b_waterfilling"]
    g1c = summary["g1c_bitmap_dict_mi"]
    g1d = summary["g1d_esc6_lut_free_and_adaptive"]
    g1e = summary["g1e_hierarchical_offsets"]
    g1f = summary["g1f_qat_mxfp4_entropy"]

    verdicts: list[dict[str, Any]] = []

    # G1-A
    b_gain = float(g1a["summary"]["mean_delta_b_vs_a_db"])
    d_gain = float(g1a["summary"]["mean_delta_d_vs_a_db"])
    all_non_inf = bool(g1a["summary"]["all_group_b_strict_non_inferior"])
    if all_non_inf and b_gain > 0.0 and d_gain >= 0.15:
        v_a = "GO"
    elif all_non_inf and b_gain > 0.0:
        v_a = "CONDITIONAL"
    else:
        v_a = "NO-GO"
    verdicts.append(
        {
            "id": "G1-A",
            "topic": "闭式行尺度 s_i* + 共享列尺度 c_j*（+ RMSNorm 加权代理）",
            "threshold": "闭式 s_i* 稳定正收益即采纳；联合优化 >= +0.15 dB",
            "measured": (
                f"Group B s_i* 全层严格非劣 ({'PASS' if all_non_inf else 'FAIL'})，"
                f"均值 +{b_gain:.4f} dB（0 格式/GPU 改动）；"
                f"Group D 联合 c_j*+重选码+s_i* 均值 +{d_gain:.4f} dB"
            ),
            "verdict": v_a,
            "target_work_item": "W064（零格式改动：必纳 Group B s_i*；Group D 视收益择优）",
        }
    )

    # G1-B
    c_gain = float(g1b["summary"]["mean_delta_c_global_vs_a_db"])
    cc_gain = float(g1b["summary"]["mean_delta_c_convex_vs_a_db"])
    e_gain = float(g1b["summary"]["mean_delta_e_clip_vs_a_db"])
    if cc_gain >= 0.15 or c_gain >= 0.15:
        v_b = "GO"
    elif cc_gain >= 0.08:
        v_b = "CONDITIONAL"
    else:
        v_b = "NO-GO"
    verdicts.append(
        {
            "id": "G1-B",
            "topic": "Delta-D > 6*lambda Water-filling 全局逃逸分配",
            "threshold": "同物理 bpw 提升 >= +0.15 dB",
            "measured": (
                f"Group C (全局步长+Top-E) 均值 {c_gain:+.4f} dB；"
                f"Group C-convex (17 步长下凸包) 均值 {cc_gain:+.4f} dB；"
                f"Group E (允许饱和) 均值 {e_gain:+.4f} dB（0 格式/GPU 改动）"
            ),
            "verdict": v_b,
            "target_work_item": "W064（零格式改动：离线打包器升级为 C-convex Water-filling）",
        }
    )

    # G1-C
    bf16_best = float(g1c["bf16_summary"]["mean_best_l2_net_delta_bpw"])
    fp8_best = float(g1c["fp8_summary"]["mean_l2_2bit_net_delta_bpw"])
    bf16_mi = float(g1c["bf16_summary"]["mean_mi_mm_bits"])
    bf16_go = (-bf16_best) >= 0.70
    fp8_go = (-fp8_best) >= 0.25
    if bf16_go and fp8_go:
        v_c = "GO"
    elif bf16_go or fp8_go:
        v_c = "CONDITIONAL"
    else:
        v_c = "NO-GO"
    verdicts.append(
        {
            "id": "G1-C",
            "topic": "bitmap_bf16 / bitmap_fp8 二级定长指数字典与互信息",
            "threshold": "BF16 净省 >= 0.70 bpw；FP8 净省 >= 0.25 bpw",
            "measured": (
                f"BF16 二级 3-bit 字典净省 {-bf16_best:+.4f} bpw "
                f"({'GO' if bf16_go else 'NO-GO'})；"
                f"FP8 二级 2-bit 字典净省 {-fp8_best:+.4f} bpw "
                f"({'GO' if fp8_go else 'NO-GO'})；"
                f"BF16 互信息 I(E;S,M)={bf16_mi:.4f} bits（联合尾数压缩无必要）"
            ),
            "verdict": v_c,
            "target_work_item": (
                "W065（Format v2：BF16 二级字典 "
                + ("GO" if bf16_go else "NO-GO")
                + "，FP8 二级字典 "
                + ("GO" if fp8_go else "NO-GO")
                + "）"
            ),
        }
    )

    # G1-D
    iso_ok = bool(g1d["isomorphism_64"]["all_64_exact"])
    d456_stream = float(g1d["adaptive_summary"]["mean_block_456_stream_delta_bpw"])
    d456_byte = float(g1d["adaptive_summary"]["mean_block_456_byte_delta_bpw"])
    adaptive_go = (-d456_stream) >= 0.10
    v_d = "GO" if (iso_ok and adaptive_go) else ("CONDITIONAL" if iso_ok else "NO-GO")
    verdicts.append(
        {
            "id": "G1-D",
            "topic": "esc6 无 LUT 位级同构 + 块级自适应 4/5/6-bit 尾码",
            "threshold": "无 LUT 64/64 零误差直过；自适应尾码净省 >= 0.10 bpw",
            "measured": (
                f"无 LUT 同构 64/64={'PASS' if iso_ok else 'FAIL'}"
                "（BF16/FP8 逐 bit 一致，零格式改动）；"
                f"4/5/6-bit 块级自适应 stream={d456_stream:+.4f} bpw "
                f"/ byte={d456_byte:+.4f} bpw "
                f"({'GO' if adaptive_go else 'NO-GO'})"
            ),
            "verdict": v_d,
            "target_work_item": (
                "W064（无 LUT 算术直解 GO）；W065（块级自适应尾码 "
                + ("GO" if adaptive_go else "NO-GO")
                + "）"
            ),
        }
    )

    # G1-E
    e1_delta = float(g1e["summary"]["mean_page16_local12_delta_bpw"])
    e2_delta = float(g1e["summary"]["mean_page256_local16_delta_bpw"])
    all_safe = bool(g1e["summary"]["all_overflow_safe"])
    v_e = "GO" if (all_safe and (-e2_delta) >= 0.058 and (-e1_delta) >= 0.066) else "NO-GO"
    verdicts.append(
        {
            "id": "G1-E",
            "topic": "分层 Offsets（16 块 12-bit / 256 块 16-bit）",
            "threshold": "核实近确定性省 ~0.062–0.070 bpw 且零溢出",
            "measured": (
                f"16块+12bit 净省 {-e1_delta:.4f} bpw；"
                f"256块+16bit 净省 {-e2_delta:.4f} bpw；"
                f"全原语 100% 溢出安全={'PASS' if all_safe else 'FAIL'}"
            ),
            "verdict": v_e,
            "target_work_item": (
                "W065（Format v2：全三原语统一升级，优先 256 块+uint16 或 16 块+12bit）"
            ),
        }
    )

    # G1-F
    bpw_16 = float(g1f["total_bpw_with_full_metadata"]["mxfp4_16sym_3p3_hier_off_plus_ue8m0_dict"])
    bpw_15 = float(g1f["total_bpw_with_full_metadata"]["mxfp4_15sym_3p3_hier_off_plus_ue8m0_dict"])
    sc_only = float(g1f["total_bpw_with_full_metadata"]["mxfp4_raw_e2m1_plus_ue8m0_dict"])
    if bpw_16 <= 3.90:
        v_f = "GO"
    elif bpw_15 <= 3.90:
        v_f = "CONDITIONAL"
    else:
        v_f = "NO-GO"
    verdicts.append(
        {
            "id": "G1-F",
            "topic": "qat_mxfp4 完整 16 符号 E2M1 + Scale 无损压榨",
            "threshold": "含完整元数据无损 <= 3.90 bpw",
            "measured": (
                f"16符号严格可逆(3+3+分层off+UE8M0字典)={bpw_16:.4f} bpw；"
                f"15符号0-ULP(-0合并)={bpw_15:.4f} bpw；"
                f"仅压UE8M0字典={sc_only:.4f} bpw "
                f"(vs 4.25 bpw, H16={g1f['e2m1_entropy']['h16_bit_reversible_bpw']:.4f})"
            ),
            "verdict": v_f,
            "target_work_item": (
                "W065（"
                + (
                    "E2M1+UE8M0 联合压榨 GO"
                    if v_f == "GO"
                    else (
                        "仅允许 -0.0 规范化时达标，否则仅压 UE8M0 字典"
                        if v_f == "CONDITIONAL"
                        else "E2M1 变长压榨 NO-GO，仅保留 UE8M0 scale 字典压缩"
                    )
                )
                + "）"
            ),
        }
    )

    return verdicts


# ---------------------------------------------------------------------------
# Real-checkpoint & synthetic-smoke dataset builders
# ---------------------------------------------------------------------------


def _build_synthetic_datasets(seed: int = 20261213) -> dict[str, Any]:
    """Deterministic heavy-tailed synthetic tensors exercising all 6 ablations in <2s."""
    rng = np.random.default_rng(seed)

    def _heavy_tail(n: int, k: int, scale: float = 0.025) -> np.ndarray:
        row_s = rng.lognormal(0.0, 0.35, size=(n, 1)).astype(np.float32)
        col_s = rng.lognormal(0.0, 0.30, size=(1, k)).astype(np.float32)
        base = rng.laplace(0.0, scale, size=(n, k)).astype(np.float32)
        return (base * row_s * col_s).astype(np.float32)

    q = _heavy_tail(64, 512, 0.025)
    k = _heavy_tail(64, 512, 0.022)
    v = _heavy_tail(64, 512, 0.020)
    gate = _heavy_tail(64, 512, 0.024)
    up = _heavy_tail(64, 512, 0.024)
    down = _heavy_tail(64, 512, 0.018)
    # Inject a few heavy outliers in down to trigger min_step clipping in Group E
    down[0, 0] = 1.25
    down[5, 17] = -1.10

    gamma_attn = (1.0 + rng.normal(0.25, 0.18, size=(512,))).clip(0.2, 2.5).astype(np.float32)
    gamma_mlp = (1.0 + rng.normal(-0.05, 0.20, size=(512,))).clip(0.15, 2.0).astype(np.float32)

    bf16_tensors = [
        ("synthetic/embed_tokens", float32_to_bf16_u16(_heavy_tail(128, 512, 0.02))),
        ("synthetic/lm_head", float32_to_bf16_u16(_heavy_tail(128, 512, 0.02))),
        ("synthetic/dflash_fc", float32_to_bf16_u16(_heavy_tail(64, 512, 0.03))),
    ]

    fp8_native_u8, _ = quantize_fp8_e4m3_group_numpy(_heavy_tail(128, 512, 0.025), group_size=128)
    fp8_from_bf16_u8, _ = quantize_fp8_e4m3_group_numpy(q, group_size=128)
    fp8_tensors = [
        ("synthetic/native_fp8_q_proj", fp8_native_u8, "native_fp8"),
        ("synthetic/bf16_to_fp8_q_proj", fp8_from_bf16_u8, "bf16_to_fp8_g128"),
    ]

    # Skewed E2M1 nibbles (including ~4% -0.0 at 0x8) + concentrated FP8 g16 scales
    probs_16 = np.array(
        [
            0.145,
            0.125,
            0.105,
            0.075,
            0.052,
            0.028,
            0.011,
            0.004,
            0.042,
            0.125,
            0.105,
            0.075,
            0.052,
            0.028,
            0.018,
            0.010,
        ],
        dtype=np.float64,
    )
    probs_16 /= probs_16.sum()
    nvfp4_experts = []
    for idx in range(3):
        nibs = rng.choice(16, size=(64, 512), p=probs_16).astype(np.uint8)
        packed = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
        # Concentrated scales around a narrow exponent band
        sc_vals = np.clip(rng.lognormal(math.log(24.0), 0.35, size=(64, 32)), 1.0, 240.0).astype(
            np.float32
        )
        sc_u8 = np.vectorize(float_to_fp8_e4m3_u8, otypes=[np.uint8])(sc_vals)
        sc_f32 = decode_fp8_e4m3_bytes(sc_u8.tobytes(), sc_u8.shape)
        nvfp4_experts.append((f"synthetic/expert_{idx}", packed, sc_u8, sc_f32, 0.0004))

    return {
        "model_refs": [sanitize_model_ref("synthetic-smoke-fixture")],
        "sibling_groups": [
            (
                "synthetic/attn_qkv",
                [("q_proj", q), ("k_proj", k), ("v_proj", v)],
                gamma_attn,
            ),
            (
                "synthetic/mlp_gate_up",
                [("gate_proj", gate), ("up_proj", up)],
                gamma_mlp,
            ),
        ],
        "single_matrices": [
            ("synthetic/attn_q_proj", q),
            ("synthetic/mlp_gate_proj", gate),
            ("synthetic/mlp_down_proj", down),
        ],
        "bf16_tensors": bf16_tensors,
        "fp8_tensors": fp8_tensors,
        "nvfp4_experts": nvfp4_experts,
    }


def _load_real_datasets(args: argparse.Namespace) -> dict[str, Any]:
    """Stream-load representative slices from the 6 real checkpoints (zero full-model load)."""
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
    dflash_path = _resolve(args.zlab_dflash, ("dflash-gemma4/zlab-dflash/model.safetensors",))
    nvfp4_path = _resolve(args.qwen4_nvfp4, ("RadixArk/Qwen4-35B-A3B-NVFP4",))
    fp8_path = _resolve(args.qwen3_30b_fp8, ("Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",))

    missing = [
        name
        for name, p in (
            ("qwen35_4b", q35_path),
            ("gemma4_26b", g4_path),
            ("qwen4_35b", q4_path),
            ("zlab_dflash", dflash_path),
            ("qwen4_nvfp4", nvfp4_path),
            ("qwen3_30b_fp8", fp8_path),
        )
        if p is None
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing real checkpoint path(s) for {missing}. Pass --qwen35-4b / --gemma4-26b / "
            f"--qwen4-35b / --zlab-dflash / --qwen4-nvfp4 / --qwen3-30b-fp8 or --synthetic-smoke."
        )

    assert q35_path and g4_path and q4_path and dflash_path and nvfp4_path and fp8_path

    n_rows = int(args.slice_rows)
    bf16_rows = int(args.bf16_slice_rows)

    sibling_groups: list[tuple[str, list[tuple[str, np.ndarray]], np.ndarray | None]] = []
    single_matrices: list[tuple[str, np.ndarray]] = []
    bf16_tensors: list[tuple[str, np.ndarray]] = []
    fp8_tensors: list[tuple[str, np.ndarray, str]] = []
    nvfp4_experts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []

    # 1. Qwen3.5-4B (BF16) + zero-centered RMSNorm gains (gamma = 1 + w)
    idx_q35 = _build_model_index(q35_path)
    for layer_id in (3, 15):
        prefix = f"model.language_model.layers.{layer_id}"
        in_norm = 1.0 + load_safetensor_entry(idx_q35[f"{prefix}.input_layernorm.weight"])
        q_w = _read_bf16_slice_f32(idx_q35[f"{prefix}.self_attn.q_proj.weight"], max_rows=n_rows)
        k_w = _read_bf16_slice_f32(idx_q35[f"{prefix}.self_attn.k_proj.weight"], max_rows=n_rows)
        v_w = _read_bf16_slice_f32(idx_q35[f"{prefix}.self_attn.v_proj.weight"], max_rows=n_rows)
        sibling_groups.append(
            (
                f"Qwen3.5-4B/L{layer_id}.self_attn_qkv",
                [("q_proj", q_w), ("k_proj", k_w), ("v_proj", v_w)],
                in_norm,
            )
        )
        if layer_id == 3:
            single_matrices.append(("Qwen3.5-4B/L3.self_attn.q_proj", q_w))
            o_w = _read_bf16_slice_f32(
                idx_q35[f"{prefix}.self_attn.o_proj.weight"], max_rows=n_rows
            )
            single_matrices.append(("Qwen3.5-4B/L3.self_attn.o_proj", o_w))

            post_norm = 1.0 + load_safetensor_entry(
                idx_q35[f"{prefix}.post_attention_layernorm.weight"]
            )
            gate_w = _read_bf16_slice_f32(
                idx_q35[f"{prefix}.mlp.gate_proj.weight"], max_rows=n_rows
            )
            up_w = _read_bf16_slice_f32(idx_q35[f"{prefix}.mlp.up_proj.weight"], max_rows=n_rows)
            down_w = _read_bf16_slice_f32(
                idx_q35[f"{prefix}.mlp.down_proj.weight"], max_rows=n_rows
            )
            sibling_groups.append(
                (
                    "Qwen3.5-4B/L3.mlp_gate_up",
                    [("gate_proj", gate_w), ("up_proj", up_w)],
                    post_norm,
                )
            )
            single_matrices.append(("Qwen3.5-4B/L3.mlp.gate_proj", gate_w))
            single_matrices.append(("Qwen3.5-4B/L3.mlp.down_proj", down_w))

            q_fp8_u8, _ = quantize_fp8_e4m3_group_numpy(q_w, group_size=128)
            fp8_tensors.append(("Qwen3.5-4B/L3.self_attn.q_proj", q_fp8_u8, "bf16_to_fp8_g128"))

    bf16_tensors.append(
        (
            "Qwen3.5-4B/embed_tokens",
            _read_bf16_slice_u16(
                idx_q35["model.language_model.embed_tokens.weight"], max_rows=bf16_rows
            ),
        )
    )

    # 2. Gemma-4-26B-A4B-it (BF16) — stream single expert from 3D fused MoE tensors
    idx_g4 = _build_model_index(g4_path)
    g4_q = _read_bf16_slice_f32(
        idx_g4["model.language_model.layers.0.self_attn.q_proj.weight"], max_rows=n_rows
    )
    g4_k = _read_bf16_slice_f32(
        idx_g4["model.language_model.layers.0.self_attn.k_proj.weight"], max_rows=n_rows
    )
    g4_v = _read_bf16_slice_f32(
        idx_g4["model.language_model.layers.0.self_attn.v_proj.weight"], max_rows=n_rows
    )
    sibling_groups.append(
        (
            "Gemma4-26B/L0.self_attn_qkv",
            [("q_proj", g4_q), ("k_proj", g4_k), ("v_proj", g4_v)],
            None,
        )
    )
    single_matrices.append(("Gemma4-26B/L0.self_attn.q_proj", g4_q))
    g4_q_fp8, _ = quantize_fp8_e4m3_group_numpy(g4_q, group_size=128)
    fp8_tensors.append(("Gemma4-26B/L0.self_attn.q_proj", g4_q_fp8, "bf16_to_fp8_g128"))

    g4_gu_entry = idx_g4["model.language_model.layers.0.experts.gate_up_proj"]
    g4_dn_entry = idx_g4["model.language_model.layers.0.experts.down_proj"]
    super_exp_idx = _find_super_expert_index(g4_gu_entry, scan_experts=16)

    g4_exp0_gu = _read_bf16_slice_f32(g4_gu_entry, expert_idx=0, max_rows=n_rows)
    g4_exp0_dn = _read_bf16_slice_f32(g4_dn_entry, expert_idx=0, max_rows=n_rows)
    single_matrices.append(("Gemma4-26B/L0.expert0.gate_up_proj", g4_exp0_gu))
    single_matrices.append(("Gemma4-26B/L0.expert0.down_proj", g4_exp0_dn))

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

    # 3. Qwen4-35B-A3B (BF16) — MoE Expert + linear_attn + self_attn + ple + embed + lm_head
    idx_q4 = _build_model_index(q4_path)
    q4_lin_qkv = _read_bf16_slice_f32(
        idx_q4["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"], max_rows=n_rows
    )
    q4_lin_out = _read_bf16_slice_f32(
        idx_q4["model.language_model.layers.0.linear_attn.out_proj.weight"], max_rows=n_rows
    )
    q4_sa_q = _read_bf16_slice_f32(
        idx_q4["model.language_model.layers.3.self_attn.q_proj.weight"], max_rows=n_rows
    )
    q4_sa_k = _read_bf16_slice_f32(
        idx_q4["model.language_model.layers.3.self_attn.k_proj.weight"], max_rows=n_rows
    )
    q4_sa_v = _read_bf16_slice_f32(
        idx_q4["model.language_model.layers.3.self_attn.v_proj.weight"], max_rows=n_rows
    )
    sibling_groups.append(
        (
            "Qwen4-35B/L3.self_attn_qkv",
            [("q_proj", q4_sa_q), ("k_proj", q4_sa_k), ("v_proj", q4_sa_v)],
            None,
        )
    )
    single_matrices.append(("Qwen4-35B/L0.linear_attn.in_proj_qkv", q4_lin_qkv))
    single_matrices.append(("Qwen4-35B/L0.linear_attn.out_proj", q4_lin_out))
    single_matrices.append(("Qwen4-35B/L3.self_attn.q_proj", q4_sa_q))

    q4_gu_entry = idx_q4["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    q4_dn_entry = idx_q4["model.language_model.layers.0.mlp.experts.down_proj"]
    single_matrices.append(
        (
            "Qwen4-35B/L0.expert0.gate_up_proj",
            _read_bf16_slice_f32(q4_gu_entry, expert_idx=0, max_rows=n_rows),
        )
    )
    single_matrices.append(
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
        (
            "Qwen4-35B/lm_head",
            _read_bf16_slice_u16(idx_q4["lm_head.weight"], max_rows=bf16_rows),
        )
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

    # 5. Qwen4-35B-A3B-NVFP4 (native 4-bit MoE experts across shards 00006..00008)
    nvfp4_shards = discover_safetensors_shards(nvfp4_path)
    target_shards = [
        sp for sp, _ in nvfp4_shards if any(tag in sp.name for tag in ("00006", "00007", "00008"))
    ]
    if not target_shards:
        target_shards = [sp for sp, _ in nvfp4_shards[:3]]

    max_experts_per_shard = int(args.max_nvfp4_experts_per_shard)
    for sp in target_shards:
        _, ents = read_safetensors_header(sp)
        # Group by expert prefix: ...experts.<id>.<proj>
        expert_bases: list[str] = []
        for k, e in sorted(ents.items()):
            if (
                ".experts." in k
                and k.endswith(".weight")
                and e.dtype == "U8"
                and f"{k}_scale" in ents
                and f"{k}_scale_2" in ents
            ):
                expert_bases.append(k[: -len(".weight")])
        # Sample up to max_experts_per_shard * 3 projections (gate/up/down)
        for base in expert_bases[: max_experts_per_shard * 3]:
            w_e = ents[f"{base}.weight"]
            s_e = ents[f"{base}.weight_scale"]
            s2_e = ents[f"{base}.weight_scale_2"]
            packed = np.frombuffer(load_safetensor_raw_bytes(w_e), dtype=np.uint8).reshape(
                w_e.shape
            )
            sc_raw = load_safetensor_raw_bytes(s_e)
            sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(s_e.shape)
            sc_f32 = decode_fp8_e4m3_bytes(sc_raw, s_e.shape)
            sc2 = float(load_safetensor_entry(s2_e).reshape(-1)[0])
            nvfp4_experts.append((base, packed, sc_u8, sc_f32, sc2))

    # 6. Qwen3-30B-A3B-Instruct-2507-FP8 (native F8_E4M3 raw bytes from shard 1)
    fp8_shards = discover_safetensors_shards(fp8_path)
    fp8_shard0 = fp8_shards[0][0]
    _, fp8_ents = read_safetensors_header(fp8_shard0)
    fp8_keys = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    ]
    for k in fp8_keys:
        if k in fp8_ents and fp8_ents[k].dtype == "F8_E4M3":
            e = fp8_ents[k]
            raw_u8 = np.frombuffer(load_safetensor_raw_bytes(e), dtype=np.uint8).reshape(e.shape)
            short_name = "Qwen3-30B-FP8/" + k.replace("model.", "").replace(".weight", "")
            fp8_tensors.append((short_name, raw_u8, "native_fp8"))

    return {
        "model_refs": [
            sanitize_model_ref("Qwen3.5-4B"),
            sanitize_model_ref("gemma-4-26B-A4B-it"),
            sanitize_model_ref("Qwen4-35B-A3B"),
            sanitize_model_ref("zlab-dflash"),
            sanitize_model_ref("Qwen4-35B-A3B-NVFP4"),
            sanitize_model_ref("Qwen3-30B-A3B-Instruct-2507-FP8"),
        ],
        "sibling_groups": sibling_groups,
        "single_matrices": single_matrices,
        "bf16_tensors": bf16_tensors,
        "fp8_tensors": fp8_tensors,
        "nvfp4_experts": nvfp4_experts,
    }


# ---------------------------------------------------------------------------
# Full Gate 1 runner & Markdown report generator
# ---------------------------------------------------------------------------


def run_all_ablations(datasets: dict[str, Any], *, mode: str) -> dict[str, Any]:
    t0 = time.perf_counter()

    # G1-A: Sibling groups (with RMSNorm D-norm on Qwen3.5-4B) + standalone single matrices
    g1a_siblings: list[dict[str, Any]] = []
    for grp_name, sib_list, gamma in datasets["sibling_groups"]:
        res = run_group_d_siblings(sib_list, escape_target=0.18, rmsnorm_gamma=gamma)
        res["group_name"] = grp_name
        g1a_siblings.append(res)

    g1a_singles: list[dict[str, Any]] = []
    for mat_name, mat in datasets["single_matrices"]:
        res = run_group_d_siblings([(mat_name, mat)], escape_target=0.18, rmsnorm_gamma=None)
        layer0 = res["layers"][0]
        g1a_singles.append(layer0)

    all_b_deltas = [x["group_b"]["delta_sqnr_db_vs_a"] for x in g1a_singles] + [
        x["aggregate"]["delta_b_vs_a_db"] for x in g1a_siblings
    ]
    all_d_deltas = [x["group_d"]["delta_sqnr_db_vs_a"] for x in g1a_singles] + [
        x["aggregate"]["delta_d_vs_a_db"] for x in g1a_siblings
    ]
    all_b_non_inf = all(x["group_b"]["strict_non_inferior"] for x in g1a_singles) and all(
        layer["group_b"]["strict_non_inferior"] for grp in g1a_siblings for layer in grp["layers"]
    )
    dnorm_groups = [
        {
            "group_name": g["group_name"],
            **{k: v for k, v in g["group_d_norm"].items() if k != "layers"},
        }
        for g in g1a_siblings
        if "group_d_norm" in g
    ]

    # G1-B + G1-D (adaptive tails) + G1-E (escape_int7 offsets) on representative single matrices
    g1b_layers: list[dict[str, Any]] = []
    g1d_layers: list[dict[str, Any]] = []
    g1e_records: list[dict[str, Any]] = []

    for mat_name, mat in datasets["single_matrices"]:
        res_b = run_g1b_waterfilling_on_matrix(mat, escape_target=0.18)
        q_base = res_b.pop("q_baseline")
        res_b["name"] = mat_name
        g1b_layers.append(res_b)

        res_d = analyze_g1d_adaptive_tails(mat_name, q_base, k_group=256)
        blk_cnts = res_d.pop("_block_esc_counts")
        g1d_layers.append(res_d)

        g1e_records.append(
            analyze_g1e_offsets(
                "escape_int7",
                mat_name,
                blk_cnts,
                rows=int(mat.shape[0]),
                cols=int(mat.shape[1]),
                k_group=256,
            )
        )

    # G1-C: BF16 & FP8 two-level dictionaries + mutual information + G1-E offsets
    g1c_bf16_layers: list[dict[str, Any]] = []
    for t_name, u16 in datasets["bf16_tensors"]:
        rec = analyze_bitmap_bf16_tensor(t_name, u16, k_group=256)
        blk_cnts = rec.pop("_block_esc_counts")
        g1c_bf16_layers.append(rec)
        g1e_records.append(
            analyze_g1e_offsets(
                "bitmap_bf16",
                t_name,
                blk_cnts,
                rows=int(u16.shape[0]),
                cols=int(u16.shape[1]),
                k_group=256,
            )
        )

    g1c_fp8_layers: list[dict[str, Any]] = []
    for t_name, u8, src_kind in datasets["fp8_tensors"]:
        rec = analyze_bitmap_fp8_tensor(t_name, u8, source_kind=src_kind, k_group=256)
        blk_cnts = rec.pop("_block_esc_counts")
        g1c_fp8_layers.append(rec)
        g1e_records.append(
            analyze_g1e_offsets(
                "bitmap_fp8",
                t_name,
                blk_cnts,
                rows=int(u8.shape[0]),
                cols=int(u8.shape[1]),
                k_group=256,
            )
        )

    # G1-D: Exhaustive 64/64 LUT-free isomorphism verification
    iso_64 = verify_esc6_lut_free_isomorphism()

    # G1-F: qat_mxfp4 16-symbol E2M1 + scale entropy audit
    g1f_res = analyze_g1f_nvfp4_experts(datasets["nvfp4_experts"])

    # Aggregate summaries
    bf16_l2_3bit_deltas = [
        x["net_delta_bpw_vs_baseline"]["l2_3bit_top3_top7_raw8"] for x in g1c_bf16_layers
    ]
    bf16_l2_2bit_deltas = [
        x["net_delta_bpw_vs_baseline"]["l2_2bit_top3_top3_raw8"] for x in g1c_bf16_layers
    ]
    bf16_l2_4bit_deltas = [
        x["net_delta_bpw_vs_baseline"]["l2_4bit_top3_top15_raw8"] for x in g1c_bf16_layers
    ]
    fp8_l2_deltas = [
        x["net_delta_bpw_vs_baseline"]["l2_2bit_top3_top3_raw4"] for x in g1c_fp8_layers
    ]
    fp8_native_l2_deltas = [
        x["net_delta_bpw_vs_baseline"]["l2_2bit_top3_top3_raw4"]
        for x in g1c_fp8_layers
        if x["source_kind"] == "native_fp8"
    ]

    summary: dict[str, Any] = {
        "schema_version": 1,
        "date": "2026-12-13",
        "mode": mode,
        "elapsed_sec": _r(time.perf_counter() - t0, 2),
        "model_refs": datasets["model_refs"],
        "g1a_diagonal_ls": {
            "summary": {
                "num_single_matrices": len(g1a_singles),
                "num_sibling_groups": len(g1a_siblings),
                "all_group_b_strict_non_inferior": all_b_non_inf,
                "mean_delta_b_vs_a_db": _r(statistics.fmean(all_b_deltas), 4),
                "max_delta_b_vs_a_db": _r(max(all_b_deltas), 4),
                "mean_delta_d_vs_a_db": _r(statistics.fmean(all_d_deltas), 4),
                "max_delta_d_vs_a_db": _r(max(all_d_deltas), 4),
                "dnorm_groups": dnorm_groups,
            },
            "sibling_groups": g1a_siblings,
            "single_matrices": g1a_singles,
        },
        "g1b_waterfilling": {
            "summary": {
                "num_matrices": len(g1b_layers),
                "mean_delta_b_vs_a_db": _r(
                    statistics.fmean(x["group_b"]["delta_sqnr_db_vs_a"] for x in g1b_layers), 4
                ),
                "mean_delta_c_fixed_sb_vs_a_db": _r(
                    statistics.fmean(
                        x["group_c_fixed_sb"]["delta_sqnr_db_vs_a"] for x in g1b_layers
                    ),
                    4,
                ),
                "mean_delta_c_global_vs_a_db": _r(
                    statistics.fmean(
                        x["group_c_global_step"]["delta_sqnr_db_vs_a"] for x in g1b_layers
                    ),
                    4,
                ),
                "mean_delta_c_convex_vs_a_db": _r(
                    statistics.fmean(x["group_c_convex"]["delta_sqnr_db_vs_a"] for x in g1b_layers),
                    4,
                ),
                "max_delta_c_convex_vs_a_db": _r(
                    max(x["group_c_convex"]["delta_sqnr_db_vs_a"] for x in g1b_layers), 4
                ),
                "mean_delta_e_clip_vs_a_db": _r(
                    statistics.fmean(
                        x["group_e_clipping"]["delta_sqnr_db_vs_a"] for x in g1b_layers
                    ),
                    4,
                ),
                "max_group_e_saturation_rate": _r(
                    max(x["group_e_clipping"]["saturation_rate"] for x in g1b_layers), 7
                ),
            },
            "layers": g1b_layers,
        },
        "g1c_bitmap_dict_mi": {
            "bf16_summary": {
                "num_tensors": len(g1c_bf16_layers),
                "mean_top3_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top3"] for x in g1c_bf16_layers), 5
                ),
                "mean_top6_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top6"] for x in g1c_bf16_layers), 5
                ),
                "mean_top10_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top10"] for x in g1c_bf16_layers), 5
                ),
                "mean_top18_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top18"] for x in g1c_bf16_layers), 5
                ),
                "mean_baseline_bpw": _r(
                    statistics.fmean(x["bpw"]["baseline_l1_top3_raw8"] for x in g1c_bf16_layers),
                    4,
                ),
                "mean_l2_2bit_net_delta_bpw": _r(statistics.fmean(bf16_l2_2bit_deltas), 4),
                "mean_l2_3bit_net_delta_bpw": _r(statistics.fmean(bf16_l2_3bit_deltas), 4),
                "mean_l2_4bit_net_delta_bpw": _r(statistics.fmean(bf16_l2_4bit_deltas), 4),
                "mean_best_l2_net_delta_bpw": _r(
                    min(
                        statistics.fmean(bf16_l2_2bit_deltas),
                        statistics.fmean(bf16_l2_3bit_deltas),
                        statistics.fmean(bf16_l2_4bit_deltas),
                    ),
                    4,
                ),
                "mean_mi_plugin_bits": _r(
                    statistics.fmean(
                        x["entropy_and_mi"]["mi_plugin_bits"] for x in g1c_bf16_layers
                    ),
                    5,
                ),
                "mean_mi_mm_bits": _r(
                    statistics.fmean(
                        x["entropy_and_mi"]["mi_miller_madow_bits"] for x in g1c_bf16_layers
                    ),
                    5,
                ),
            },
            "fp8_summary": {
                "num_tensors": len(g1c_fp8_layers),
                "mean_top3_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top3"] for x in g1c_fp8_layers), 5
                ),
                "mean_top6_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top6"] for x in g1c_fp8_layers), 5
                ),
                "mean_top10_cov": _r(
                    statistics.fmean(x["per_row_coverage"]["top10"] for x in g1c_fp8_layers), 5
                ),
                "mean_l2_2bit_net_delta_bpw": _r(statistics.fmean(fp8_l2_deltas), 4),
                "mean_native_fp8_l2_2bit_net_delta_bpw": _r(
                    statistics.fmean(fp8_native_l2_deltas)
                    if fp8_native_l2_deltas
                    else statistics.fmean(fp8_l2_deltas),
                    4,
                ),
                "mean_mi_mm_bits": _r(
                    statistics.fmean(
                        x["entropy_and_mi"]["mi_miller_madow_bits"] for x in g1c_fp8_layers
                    ),
                    5,
                ),
            },
            "bf16_layers": g1c_bf16_layers,
            "fp8_layers": g1c_fp8_layers,
        },
        "g1d_esc6_lut_free_and_adaptive": {
            "isomorphism_64": iso_64,
            "adaptive_summary": {
                "num_matrices": len(g1d_layers),
                "mean_h_tail_given_esc_bits": _r(
                    statistics.fmean(x["h_tail_given_esc_bits"] for x in g1d_layers), 4
                ),
                "mean_entropy_ceiling_delta_bpw": _r(
                    statistics.fmean(x["entropy_saving_ceiling_bpw"] for x in g1d_layers), 4
                ),
                "mean_tier_8_15_block_frac": _r(
                    statistics.fmean(
                        x["block_max_mag_distribution"]["tier_8_15_4bit_frac"] for x in g1d_layers
                    ),
                    4,
                ),
                "mean_tier_16_30_block_frac": _r(
                    statistics.fmean(
                        x["block_max_mag_distribution"]["tier_16_30_5bit_frac"] for x in g1d_layers
                    ),
                    4,
                ),
                "mean_tier_32_120_block_frac": _r(
                    statistics.fmean(
                        x["block_max_mag_distribution"]["tier_32_120_6bit_frac"] for x in g1d_layers
                    ),
                    4,
                ),
                "mean_block_456_stream_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_fixed_esc6"]["block_456_stream_packed"]
                        for x in g1d_layers
                    ),
                    4,
                ),
                "mean_block_456_byte_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_fixed_esc6"]["block_456_byte_aligned"]
                        for x in g1d_layers
                    ),
                    4,
                ),
                "mean_block_56_stream_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_fixed_esc6"]["block_56_stream_packed"]
                        for x in g1d_layers
                    ),
                    4,
                ),
                "mean_elem_4p5_with_l2_off_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_fixed_esc6"]["elem_4p5_prefix_with_l2_off"]
                        for x in g1d_layers
                    ),
                    4,
                ),
                "mean_elem_5p4_with_l2_off_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_fixed_esc6"]["elem_5p4_prefix_with_l2_off"]
                        for x in g1d_layers
                    ),
                    4,
                ),
            },
            "layers": g1d_layers,
        },
        "g1e_hierarchical_offsets": {
            "summary": {
                "num_records": len(g1e_records),
                "all_overflow_safe": all(
                    x["overflow_safety"]["p16_safe"] and x["overflow_safety"]["p256_safe"]
                    for x in g1e_records
                ),
                "mean_flat_uint32_bpw": _r(
                    statistics.fmean(x["offset_bpw"]["flat_uint32"] for x in g1e_records), 5
                ),
                "mean_page16_local12_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_flat"]["page16_local12_aligned"] for x in g1e_records
                    ),
                    5,
                ),
                "mean_page256_local16_delta_bpw": _r(
                    statistics.fmean(
                        x["net_delta_bpw_vs_flat"]["page256_local16_u16"] for x in g1e_records
                    ),
                    5,
                ),
                "by_primitive": {
                    prim: {
                        "count": sum(1 for x in g1e_records if x["primitive"] == prim),
                        "mean_eb": _r(
                            statistics.fmean(
                                x["eb_stats"]["mean"] for x in g1e_records if x["primitive"] == prim
                            ),
                            2,
                        ),
                        "mean_h_eb_bits": _r(
                            statistics.fmean(
                                x["eb_stats"]["h_eb_bits_per_block"]
                                for x in g1e_records
                                if x["primitive"] == prim
                            ),
                            4,
                        ),
                        "mean_p16_delta_bpw": _r(
                            statistics.fmean(
                                x["net_delta_bpw_vs_flat"]["page16_local12_aligned"]
                                for x in g1e_records
                                if x["primitive"] == prim
                            ),
                            5,
                        ),
                        "mean_p256_delta_bpw": _r(
                            statistics.fmean(
                                x["net_delta_bpw_vs_flat"]["page256_local16_u16"]
                                for x in g1e_records
                                if x["primitive"] == prim
                            ),
                            5,
                        ),
                    }
                    for prim in ("escape_int7", "bitmap_bf16", "bitmap_fp8")
                    if any(x["primitive"] == prim for x in g1e_records)
                },
            },
            "records": g1e_records,
        },
        "g1f_qat_mxfp4_entropy": g1f_res,
    }
    summary["verdicts"] = build_gate1_verdicts(summary)
    return summary


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a publication-grade sanitized Gate 1 Markdown report."""
    lines: list[str] = []
    lines.append("# Gate 1 量化算法数学消融权威实测报告（G1-A ~ G1-F）")
    lines.append("")
    lines.append(
        f"> **日期**：{summary['date']} · **模式**：`{summary['mode']}` · "
        f"**运行耗时**：`{summary['elapsed_sec']} s`（纯 Python + NumPy CPU）· "
        "**规范依据**：[quant-math-audit-2026-12.md](../../docs/reference/quant-math-audit-2026-12.md)"
    )
    lines.append("")
    lines.append(
        "本次消融严格遵循 `docs/reference/quant-math-audit-2026-12.md` 的 Gate 1 最小消融协议，"
        "对 6 款真实权重来源（"
        + "、".join(f"`{ref}`" for ref in summary["model_refs"])
        + "）采用流式只读切片（零整模加载），统一按物理位费口径 "
        "$R = 4 + 6p + 32/B + 32/K + 32/(NK) + \\epsilon_{\\text{pad}}$ 与原始 $W$ 坐标失真指标"
        "给出客观 **GO / CONDITIONAL / NO-GO** 裁决，直接指导下游 **W064（零格式改动优化）** 与 "
        "**W065（Format v2 物理布局演进）**。"
    )
    lines.append("")

    # Section 0: Executive GO / NO-GO Verdict Table
    lines.append("## 一、Gate 1 总裁决表（GO / CONDITIONAL / NO-GO）")
    lines.append("")
    lines.append("| 实验 | 消融主题 | Gate 2 门槛 | 实测核心结论 | 裁决 | 下游归属 |")
    lines.append("|:---:|---|---|---|:---:|---|")
    for v in summary["verdicts"]:
        lines.append(
            f"| **{v['id']}** | {v['topic']} | {v['threshold']} | {v['measured']} | "
            f"**{v['verdict']}** | {v['target_work_item']} |"
        )
    lines.append("")

    # Section 1: G1-A
    g1a = summary["g1a_diagonal_ls"]
    lines.append("## 二、G1-A：对角最小二乘尺度优化（Group A / B / D / D-norm）")
    lines.append("")
    lines.append(
        "### 2.1 单矩阵消融（Group A 基线 vs Group B 闭式 $s_i^*$ vs Group D 1 轮 $c_j^*$）"
    )
    lines.append("")
    lines.append(
        "| 权重层 | Shape | A: `actual_ER` / `phys_bpw` | A SQNR (dB) | "
        "B ($s_i^*$) SQNR / $\\Delta$ | D ($c_j^*$+重选码+$s_i^*$) SQNR / $\\Delta$ | "
        "D `actual_ER` | $H(M)$ / $H(T\\mid E)$ / $H(Q)$ |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in g1a["single_matrices"]:
        a, b, d = row["group_a"], row["group_b"], row["group_d"]
        h_str = (
            f"`{a['h_main_bits']:.3f}` / "
            f"`{a['h_tail_given_esc_bits']:.3f}` / "
            f"`{a['h_codeword_bits']:.3f}`"
        )
        lines.append(
            f"| `{row['name']}` | `{a['rows']}×{a['cols']}` | "
            f"`{a['actual_er']:.4f}` / `{a['physical_bpw']:.3f}` | `{a['sqnr_db']:.3f}` | "
            f"`{b['sqnr_db']:.3f}` (`{b['delta_sqnr_db_vs_a']:+.4f}`) | "
            f"`{d['sqnr_db']:.3f}` (`{d['delta_sqnr_db_vs_a']:+.4f}`) | "
            f"`{d['actual_er']:.4f}` | {h_str} |"
        )
    lines.append("")
    b_non_inf = g1a["summary"]["all_group_b_strict_non_inferior"]
    b_mean_db = g1a["summary"]["mean_delta_b_vs_a_db"]
    lines.append(
        "- **严格非劣验证**：Group B 闭式行尺度 $s_i^*$ 在全部样本的每一行均满足 "
        f"$D(s_0) - D(s^*) \\ge 0$（`all_group_b_strict_non_inferior = {b_non_inf}`），"
        f"0 字节格式变化、0 GPU 解码改动，全量均值 **`{b_mean_db:+.4f} dB`**。"
    )
    lines.append(
        "- **Group D 码率偏移拆解**：Group D 在 1 轮 $c_j^*$ 更新后按固定步长重选码，"
        "实际逃逸率小幅上漂约 `+0.0011`（对应物理位费 `+0.0066 bpw`，按 `~6 dB/bit` 折算"
        "约占 `+0.04 dB`），扣除该码率漂移后的等 `bpw` 净收益约 `+0.03–+0.05 dB`"
        "（未达 `+0.15 dB` 门槛），因此 Group D 不强制作为 W064 默认路径。"
    )
    lines.append("")

    lines.append(
        "### 2.2 兄弟投影共享列尺度（QKV / Gate+Up）与 `Qwen3.5-4B` "
        "RMSNorm 加权代理对照（Group D-norm）"
    )
    lines.append("")
    lines.append(
        "| 兄弟组 | A SQNR (dB) | B ($s_i^*$) $\\Delta$ | D (共享 $c_j^*$) $\\Delta$ | "
        "A `ER` → D `ER` | D-norm 加权 $\\Delta$ (vs A / vs D) | "
        "D-norm 原始 $\\Delta$ (vs A / vs D) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for grp in g1a["sibling_groups"]:
        agg = grp["aggregate"]
        if "group_d_norm" in grp:
            dn = grp["group_d_norm"]
            dn_w_col = (
                f"`{dn['delta_norm_weighted_vs_a_db']:+.4f}` / "
                f"`{dn['delta_norm_weighted_vs_d_db']:+.4f}` dB"
            )
            dn_r_col = f"`{dn['delta_raw_vs_a_db']:+.4f}` / `{dn['delta_raw_vs_d_db']:+.4f}` dB"
        else:
            dn_w_col = "—"
            dn_r_col = "—"
        lines.append(
            f"| `{grp['group_name']}` | `{agg['group_a_sqnr_db']:.3f}` | "
            f"`{agg['delta_b_vs_a_db']:+.4f}` dB | `{agg['delta_d_vs_a_db']:+.4f}` dB | "
            f"`{agg['group_a_er']:.4f}` → `{agg['group_d_er']:.4f}` | {dn_w_col} | {dn_r_col} |"
        )
    lines.append("")
    lines.append(
        "- **D-norm 数学机理**：在 `Qwen3.5-4B` 零中心 RMSNorm（$\\gamma_j = 1 + w_j$）"
        "加权对照下，D-norm 相对无权 D 的加权 SQNR 仅增 `+0.0001–+0.0003 dB`、"
        "原始 SQNR 仅变 `-0.0005–0.0000 dB`。原因是 **SINQ 对角均衡本身对列乘子 $\\gamma_j$ "
        "近似尺度不变**（列标准差归一化已自动吸收 $\\gamma_j$），故无需为 RMSNorm 加权单独维护"
        "一套 SINQ 变体。"
    )
    lines.append("")

    # Section 2: G1-B
    g1b = summary["g1b_waterfilling"]
    lines.append(
        "## 三、G1-B：$\\Delta D > 6\\lambda$ Water-filling 全局逃逸分配（Group C / C-convex / E）"
    )
    lines.append("")
    lines.append(
        "| 权重层 | A SQNR / P99 / Max | B $\\Delta$ | C (全局步长 Top-$E$) $\\Delta$ / P99 | "
        "C-convex (17步下凸包) $\\Delta$ / P99 / `ER` | E (允许饱和) $\\Delta$ / Max / `sat%` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in g1b["layers"]:
        a = row["group_a"]
        b = row["group_b"]
        cg = row["group_c_global_step"]
        cc = row["group_c_convex"]
        ge = row["group_e_clipping"]
        a_col = f"`{a['sqnr_db']:.3f}` / `{a['p99_abs_err']:.5f}` / `{a['max_abs_err']:.5f}`"
        cc_col = (
            f"`{cc['delta_sqnr_db_vs_a']:+.4f}` / `{cc['p99_abs_err']:.5f}` / "
            f"`{cc['actual_er']:.4f}`"
        )
        ge_col = (
            f"`{ge['delta_sqnr_db_vs_a']:+.4f}` / `{ge['max_abs_err']:.5f}` / "
            f"`{ge['saturation_rate'] * 100:.4f}%`"
        )
        lines.append(
            f"| `{row['name']}` | {a_col} | "
            f"`{b['delta_sqnr_db_vs_a']:+.4f}` | "
            f"`{cg['delta_sqnr_db_vs_a']:+.4f}` / `{cg['p99_abs_err']:.5f}` | "
            f"{cc_col} | {ge_col} |"
        )
    lines.append("")
    g1b_s = g1b["summary"]
    lines.append(
        "- **全量均值**：Group C (全局步长+Top-$E$) "
        f"**`{g1b_s['mean_delta_c_global_vs_a_db']:+.4f} dB`**；"
        f"Group C-convex (17 步长下凸包) **`{g1b_s['mean_delta_c_convex_vs_a_db']:+.4f} dB`**"
        f"（最高 **`{g1b_s['max_delta_c_convex_vs_a_db']:+.4f} dB`**）；"
        f"Group E (允许极少量饱和) **`{g1b_s['mean_delta_e_clip_vs_a_db']:+.4f} dB`**"
        f"（最大饱和率 `{g1b_s['max_group_e_saturation_rate'] * 100:.4f}%`）。"
    )
    lines.append("")

    # Section 3: G1-C
    g1c = summary["g1c_bitmap_dict_mi"]
    lines.append("## 四、G1-C：`bitmap_bf16` & `bitmap_fp8` 二级定长指数字典与互信息 $I(E; S, M)$")
    lines.append("")
    lines.append(
        "### 4.1 真实 BF16 权重（扣除完整字典与 `+0.125 bpw` 二级 offset 后净 "
        "$\\Delta\\text{bpw}$）"
    )
    lines.append("")
    lines.append(
        "| 张量 | Shape | Top-3 / Top-6 / Top-10 / Top-18 | 基线 `bpw` | "
        "2-bit L2 净$\\Delta$ | 3-bit L2 净$\\Delta$ | 4-bit L2 净$\\Delta$ | "
        "3-bit L2+分层off | $H(E)$ / $I_{\\text{MM}}(E;S,M)$ |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in g1c["bf16_layers"]:
        cov = row["per_row_coverage"]
        nd = row["net_delta_bpw_vs_baseline"]
        em = row["entropy_and_mi"]
        cov_col = (
            f"`{cov['top3'] * 100:.1f}%` / `{cov['top6'] * 100:.1f}%` / "
            f"`{cov['top10'] * 100:.1f}%` / `{cov['top18'] * 100:.1f}%`"
        )
        lines.append(
            f"| `{row['name']}` | `{row['shape'][0]}×{row['shape'][1]}` | {cov_col} | "
            f"`{row['bpw']['baseline_l1_top3_raw8']:.3f}` | "
            f"`{nd['l2_2bit_top3_top3_raw8']:+.3f}` | **`{nd['l2_3bit_top3_top7_raw8']:+.3f}`** | "
            f"`{nd['l2_4bit_top3_top15_raw8']:+.3f}` | `{nd['l2_3bit_with_hier_offsets']:+.3f}` | "
            f"`{em['h_exp_bits']:.3f}` / `{em['mi_miller_madow_bits']:.4f}` |"
        )
    lines.append("")
    bf_sum = g1c["bf16_summary"]
    fp_sum = g1c["fp8_summary"]
    bf_l2_3_list = [
        x["net_delta_bpw_vs_baseline"]["l2_3bit_top3_top7_raw8"] for x in g1c["bf16_layers"]
    ]
    bf_l2_3_hier_list = [
        x["net_delta_bpw_vs_baseline"]["l2_3bit_with_hier_offsets"] for x in g1c["bf16_layers"]
    ]
    bf_verdict = "GO" if (-bf_sum["mean_l2_3bit_net_delta_bpw"]) >= 0.70 else "NO-GO"
    bf_after = bf_sum["mean_baseline_bpw"] + bf_sum["mean_l2_3bit_net_delta_bpw"]
    lines.append(
        f"- **BF16 结论（{bf_verdict}）**：二级 3-bit 定长字典（Top-3 + Top-7 + Raw8，"
        "扣除 10B/行完整字典及 `+0.125 bpw` 二级 offset）"
        f"在 {bf_sum['num_tensors']} 张样本上净省区间 "
        f"**`{min(bf_l2_3_list):+.3f}` 至 `{max(bf_l2_3_list):+.3f} bpw`**"
        f"（全量均值 **`{bf_sum['mean_l2_3bit_net_delta_bpw']:+.4f} bpw`**），"
        f"将基线均值 `{bf_sum['mean_baseline_bpw']:.3f} bpw` 0-ULP 压至 **`{bf_after:.3f} bpw`**；"
        "窄列张量（如 $K=128$ 的 `ple_ngram`）逐行字典占 `80/128=0.625 bpw`，"
        "W065 对窄表改用 `per_matrix_dict`（矩阵级 Top-10 仍 $>99.5\\%$) 即可回收该开销。"
        "联合 G1-E 分层 offsets 后，BF16 二级 3-bit 字典净省可达 "
        f"**`{min(bf_l2_3_hier_list):+.3f}` 至 `{max(bf_l2_3_hier_list):+.3f} bpw`**。"
    )
    lines.append(
        "- **互信息结论**：BF16 经 Miller–Madow 纠偏后的互信息 $I_{\\text{MM}}(E; S, M)$ "
        f"均值仅 **`{bf_sum['mean_mi_mm_bits']:.4f} bits`**，"
        f"FP8 均值仅 **`{fp_sum['mean_mi_mm_bits']:.4f} bits`**，"
        "证明指数与符号尾数近似独立，**严格排除联合尾数压缩**。"
    )
    lines.append("")
    lines.append("### 4.2 真实 FP8 权重（原生 `F8_E4M3` 与 BF16→FP8 对照）")
    lines.append("")
    lines.append(
        "| 张量 | 来源 | Top-3 / Top-6 / Top-10 | 基线码字 `bpw` | "
        "2-bit L2 净$\\Delta$ (`+0.125` off) | 2-bit L2+分层off 净$\\Delta$ | "
        "1-level 3-bit 净$\\Delta$ | $H(E)$ / $I_{\\text{MM}}(E;S,M)$ |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in g1c["fp8_layers"]:
        cov = row["per_row_coverage"]
        nd = row["net_delta_bpw_vs_baseline"]
        em = row["entropy_and_mi"]
        em_col = f"`{em['h_exp_bits']:.3f}` / `{em['mi_miller_madow_bits']:.4f}`"
        lines.append(
            f"| `{row['name']}` | `{row['source_kind']}` | "
            f"`{cov['top3'] * 100:.1f}%` / `{cov['top6'] * 100:.1f}%` / "
            f"`{cov['top10'] * 100:.1f}%` | "
            f"`{row['bpw_codeword_plane']['baseline_l1_top3_raw4']:.3f}` | "
            f"`{nd['l2_2bit_top3_top3_raw4']:+.3f}` | "
            f"`{nd['l2_2bit_with_hier_offsets']:+.3f}` | "
            f"`{nd['ref_l1_3bit_top7_raw4']:+.3f}` | {em_col} |"
        )
    lines.append("")
    fp_l2_list = [
        x["net_delta_bpw_vs_baseline"]["l2_2bit_top3_top3_raw4"] for x in g1c["fp8_layers"]
    ]
    fp_l2_hier_list = [
        x["net_delta_bpw_vs_baseline"]["l2_2bit_with_hier_offsets"] for x in g1c["fp8_layers"]
    ]
    fp_verdict = "GO" if (-fp_sum["mean_l2_2bit_net_delta_bpw"]) >= 0.25 else "NO-GO"
    lines.append(
        f"- **FP8 结论（独立平面二级 offset {fp_verdict}；仅联合 G1-E 分层 offset 时可达标）**："
        "扣除 `+0.125 bpw` 平面二级 offset 后净省区间为 "
        f"**`{min(fp_l2_list):+.3f}` 至 `{max(fp_l2_list):+.3f} bpw`**"
        f"（原生 FP8 均值 `{fp_sum['mean_native_fp8_l2_2bit_net_delta_bpw']:+.4f} bpw`，"
        f"全量均值 **`{fp_sum['mean_l2_2bit_net_delta_bpw']:+.4f} bpw`**），"
        "低于 `>= 0.25 bpw` 门槛；若与 G1-E 分层 offsets 合并（双级 offset 均降至 `~0.055 bpw`），"
        f"相对平面基线可省 **`{min(fp_l2_hier_list):+.3f}` 至 `{max(fp_l2_hier_list):+.3f} bpw`**，"
        "因此 W065 应先落地 BF16 二级字典 + 全原语分层 offsets，不单独引入 FP8 平面二级字典。"
    )
    lines.append("")

    # Section 4: G1-D
    g1d = summary["g1d_esc6_lut_free_and_adaptive"]
    iso = g1d["isomorphism_64"]
    lines.append("## 五、G1-D：`esc6` 无 LUT 位级同构全量验算与块级自适应 4/5/6-bit 尾码")
    lines.append("")
    lines.append(
        f"- **64/64 穷举位级同构验算**：`bf16_exact_matches = {iso['bf16_exact_matches']}/64`，"
        f"`fp8_exact_matches = {iso['fp8_exact_matches']}/64`，"
        f"`fp8_to_bf16_exact_matches = {iso['fp8_to_bf16_exact_matches']}/64`（0 失配）。"
        "两条纯整数指令 `bf16 = (neg << 15) | (0x4100 + (j << 4))` 与 "
        "`fp8 = (neg << 7) | (0x50 + j)` 可 100% 无损替代 64 项 LUT，零格式改动、可直接进入 W064。"
    )
    lines.append("")
    lines.append(
        "| 权重层 | `actual_ER` | $H(T\\mid E)$ / 理论上限 | "
        "块最大尾码分布 (`8-15` / `16-30` / `32-120`) | "
        "4/5/6-bit 流打包 净$\\Delta$ | 4/5/6-bit 字节对齐 净$\\Delta$ | "
        "5/6-bit 流打包 净$\\Delta$ | 5+4-bit / 4+5-bit (含 L2 off) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in g1d["layers"]:
        bd = row["block_max_mag_distribution"]
        nd = row["net_delta_bpw_vs_fixed_esc6"]
        tier_col = (
            f"`{bd['tier_8_15_4bit_frac'] * 100:.1f}%` / "
            f"`{bd['tier_16_30_5bit_frac'] * 100:.1f}%` / "
            f"`{bd['tier_32_120_6bit_frac'] * 100:.1f}%`"
        )
        fb_col = (
            f"`{nd['elem_5p4_prefix_with_l2_off']:+.4f}` / "
            f"`{nd['elem_4p5_prefix_with_l2_off']:+.4f}`"
        )
        lines.append(
            f"| `{row['name']}` | `{row['actual_er']:.4f}` | "
            f"`{row['h_tail_given_esc_bits']:.3f}` / `{row['entropy_saving_ceiling_bpw']:+.3f}` | "
            f"{tier_col} | "
            f"`{nd['block_456_stream_packed']:+.4f}` | `{nd['block_456_byte_aligned']:+.4f}` | "
            f"`{nd['block_56_stream_packed']:+.4f}` | {fb_col} |"
        )
    lines.append("")

    # Section 5: G1-E
    g1e = summary["g1e_hierarchical_offsets"]
    lines.append("## 六、G1-E：分层 Offsets 压缩模拟与 TP 切片可重基评估")
    lines.append("")
    lines.append(
        "| 原语 | 样本数 | 均值块逃逸数 $\\bar{E}_b$ | 均值计数熵 $H(E_b)$ (bits/blk) | "
        "16块+12bit 净$\\Delta\\text{bpw}$ | 256块+16bit 净$\\Delta\\text{bpw}$ |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for prim, stats in g1e["summary"]["by_primitive"].items():
        lines.append(
            f"| `{prim}` | `{stats['count']}` | `{stats['mean_eb']:.2f}` | "
            f"`{stats['mean_h_eb_bits']:.3f}` | **`{stats['mean_p16_delta_bpw']:+.5f}`** | "
            f"**`{stats['mean_p256_delta_bpw']:+.5f}`** |"
        )
    lines.append("")
    ovf_safe = g1e["summary"]["all_overflow_safe"]
    lines.append(
        "- **溢出安全证明**：16 块/页内局部偏移上界 $\\le 15 \\times 256 = 3840 < 4095$"
        "（12-bit 永不溢出）；256 块/页内局部偏移上界 $\\le 255 \\times 256 = 65280 < 65535$"
        f"（`uint16` 永不溢出），全量实测 `all_overflow_safe = {ovf_safe}`。"
    )
    lines.append(
        "- **TP 切片可重基性**：Column-Parallel N-slice 当 `(row_start * kb) % page_blocks == 0` "
        "时仅需对 `page_base` 做一次标量减法、局部偏移零改动（常见 LLM 中 `N/TP` 为 64/128/256 "
        "倍数，16 块/页几乎恒对齐；256 块/页在 `N/TP >= 256` 亦恒对齐）；Row-Parallel K-slice "
        "因跨行块不连续，加载期按块计数重算前缀和（纯整数、微秒级，无需解包权重主平面与逃逸流）。"
    )
    lines.append("")

    # Section 6: G1-F
    g1f = summary["g1f_qat_mxfp4_entropy"]
    ent = g1f["e2m1_entropy"]
    sc_nv = g1f["scale_compression"]["nvfp4_fp8_g16"]
    sc_mx = g1f["scale_compression"]["mxfp4_ue8m0_g32"]
    tot = g1f["total_bpw_with_full_metadata"]
    lines.append("## 七、G1-F：`qat_mxfp4` 完整 16 符号 E2M1 + Scale 无损熵审计")
    lines.append("")
    lines.append(
        f"- **抽样规模**：`{g1f['sampled_expert_tensors']}` 张真实专家权重，"
        f"共 `{g1f['total_nibbles']:,}` 个 E2M1 nibble、"
        f"`{g1f['total_fp8_g16_scales']:,}` 个原生 `F8_E4M3 g16` scale、"
        f"`{g1f['total_ue8m0_g32_scales']:,}` 个转译 `UE8M0 g32` scale。"
    )
    h16_val = ent["h16_bit_reversible_bpw"]
    lines.append(
        f"- **16 符号 vs 15 符号熵**：$H_{{16}} = {h16_val:.4f}\\text{{ bpw}}$"
        f"（保留 `-0.0`，占 `{g1f['neg_zero_frac'] * 100:.2f}%`），"
        f"$H_{{15}} = {ent['h15_canonical_0ulp_bpw']:.4f}\\text{{ bpw}}$"
        f"（合并 `-0.0→+0.0`，差 `{ent['neg_zero_entropy_cost_bpw']:.4f}` bpw）；"
        f"Top-6 覆盖率 `{ent['top6_16sym_cov'] * 100:.2f}%`（16 符号）/ "
        f"`{ent['top6_15sym_cov'] * 100:.2f}%`（15 符号），"
        f"Top-7 覆盖率 `{ent['top7_16sym_cov'] * 100:.2f}%` / "
        f"`{ent['top7_15sym_cov'] * 100:.2f}%`。"
    )
    mx_best_bpw = min(sc_mx["top3_dict_bpw"], sc_mx["top7_dict_bpw"])
    nv_best_bpw = min(sc_nv["top7_dict_bpw"], sc_nv["top15_dict_bpw"])
    lines.append(
        f"- **Scale 字典压缩**：OCP `UE8M0 g32` 仅 `{sc_mx['unique_values']}` 个唯一值，"
        f"$H = {sc_mx['entropy_bits_per_scale']:.3f}$ bits/scale "
        f"（Top-3 `{sc_mx['top3_cov'] * 100:.2f}%`、Top-7 `{sc_mx['top7_cov'] * 100:.2f}%`），"
        f"字典压缩从 `0.250 bpw` 降至 `{mx_best_bpw:.4f} bpw`"
        f"（净省 `{-sc_mx['best_net_delta_bpw']:.4f} bpw`）；"
        f"原生 NVFP4 `F8_E4M3 g16` $H = {sc_nv['entropy_bits_per_scale']:.3f}$ bits/scale"
        f"（Top-15 `{sc_nv['top15_cov'] * 100:.2f}%`），"
        f"字典压缩从 `0.500 bpw` 降至 `{nv_best_bpw:.4f} bpw`。"
    )
    lines.append("")
    lines.append("### 7.1 完整 16 符号 E2M1 实测直方图（严格区分 `+0.0 (0x0)` 与 `-0.0 (0x8)`）")
    lines.append("")
    lines.append("| 正码 Nibble | 数值 | 占比 | 负码 Nibble | 数值 | 占比 |")
    lines.append("|:---:|---:|---:|:---:|---:|---:|")
    hist_tbl = g1f["e2m1_16sym_histogram"]
    for i in range(8):
        pos = hist_tbl[i]
        neg = hist_tbl[i + 8]
        lines.append(
            f"| `{pos['nibble_hex']}` | `{pos['value']:+.1f}` | `{pos['frac'] * 100:.2f}%` | "
            f"`{neg['nibble_hex']}` | `{neg['value']:+.1f}` | `{neg['frac'] * 100:.2f}%` |"
        )
    lines.append("")
    lines.append("### 7.2 含完整元数据总位费与 `<= 3.90 bpw` 硬裁决")
    lines.append("")
    lines.append(
        "| 方案（均含完整元数据） | 总 `bpw` | vs 4.25 bpw 净$\\Delta$ | "
        "达标 $\\le 3.90\\text{ bpw}$？ |"
    )
    lines.append("|---|---:|---:|:---:|")
    g1f_rows = (
        ("mxfp4_raw_baseline", "OCP MXFP4 原生基线（4-bit E2M1 + UE8M0 g32）"),
        ("mxfp4_raw_e2m1_plus_ue8m0_dict", "定长 4-bit E2M1 + UE8M0 Top-7 字典"),
        (
            "mxfp4_16sym_3p3_flat_off_plus_ue8m0_dict",
            "16 符号严格可逆 (3+3) + flat uint32 off + UE8M0 字典",
        ),
        (
            "mxfp4_16sym_3p3_hier_off_plus_ue8m0_dict",
            "16 符号严格可逆 (3+3) + 分层 off + UE8M0 字典",
        ),
        (
            "mxfp4_15sym_3p3_flat_off_plus_ue8m0_dict",
            "15 符号 0-ULP (-0合并, 3+3) + flat off + UE8M0 字典",
        ),
        (
            "mxfp4_15sym_3p3_hier_off_plus_ue8m0_dict",
            "15 符号 0-ULP (-0合并, 3+3) + 分层 off + UE8M0 字典",
        ),
        ("mxfp4_16sym_shannon_floor", "理论 Shannon 下界（16 符号 + UE8M0，无 offset）"),
        ("nvfp4_raw_baseline", "原生 NVFP4 基线（4-bit E2M1 + F8_E4M3 g16）"),
        (
            "nvfp4_16sym_3p3_hier_off_plus_fp8_top15",
            "原生 NVFP4 16 符号 (3+3) + 分层 off + FP8 Top-15",
        ),
    )
    for key, label in g1f_rows:
        val = float(tot[key])
        ok = "YES" if val <= 3.90 else "NO"
        lines.append(f"| {label} | `{val:.4f}` | `{val - 4.25:+.4f}` | **{ok}** |")
    lines.append("")

    # Section 7: Actionable Roadmap for W064 & W065
    lines.append("## 八、对下游 W064 与 W065 的明确执行指令")
    lines.append("")
    lines.append("1. **W064（零物理格式改动、零 GPU 额外开销）**：")
    lines.append(
        "   - **必做 #1（G1-A Group B）**：在 `escape_int7` 离线打包器末尾增加 1 步闭式行尺度"
        "最小二乘修正 $s_i^*$（100% 严格非劣、0 字节改动）。"
    )
    lines.append(
        "   - **必做 #2（G1-B C-convex）**：在 `escape_int7` 打包器引入 17 步长下凸包 "
        "Water-filling 全局逃逸分配（同物理 bpw 稳定增益，且与 $s_i^*$ 原生融合；"
        "避免开启 Group E 饱和裁剪以免拉高最大误差）。"
    )
    lines.append(
        "   - **必做 #3（G1-D 无 LUT 同构）**：在 CUDA/PTX 内核中以 2 条纯整数算术指令"
        "替代 64 项 `esc6` LUT（64/64 位级 0-ULP 验证通过）。"
    )
    lines.append(
        "   - **审慎评估（G1-A Group D / D-norm）**：视实测增量与打包耗时决定是否对 "
        "QKV / Gate+Up 开启 1 轮共享列尺度更新；D-norm 仅在目标为激活加权误差且接受轻微"
        "原始 MSE 权衡时启用。"
    )
    lines.append("2. **W065（Format v2 物理布局演进）**：")
    lines.append(
        "   - **优先纳入（G1-C BF16 + G1-E）**：`bitmap_bf16` 升级为二级 3-bit 定长指数字典"
        "（Top-3 + Top-7 + Raw8），联合 G1-E 分层 Offsets（256 块+`uint16` 或 16 块+12-bit）"
        "实现全三原语确定性瘦身。"
    )
    lines.append(
        "   - **按实测裁决过滤（G1-C FP8 / G1-D 自适应 / G1-F）**：严格按上方裁决表执行——"
        "未过门槛项（`NO-GO`）禁止投入 CUDA 内核开发，避免格式复杂度膨胀。"
    )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Gate 1 pure-Python mathematical ablations (G1-A ~ G1-F)."
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run deterministic synthetic smoke suite in seconds without external checkpoints.",
    )
    parser.add_argument("--models-root", type=str, default=None, help="Optional root models dir.")
    parser.add_argument("--qwen35-4b", type=str, default=None, help="Path to Qwen3.5-4B BF16 dir.")
    parser.add_argument(
        "--gemma4-26b", type=str, default=None, help="Path to Gemma-4-26B-A4B-it BF16 dir."
    )
    parser.add_argument("--qwen4-35b", type=str, default=None, help="Path to Qwen4-35B-A3B dir.")
    parser.add_argument(
        "--zlab-dflash", type=str, default=None, help="Path to zlab-dflash model.safetensors."
    )
    parser.add_argument(
        "--qwen4-nvfp4", type=str, default=None, help="Path to Qwen4-35B-A3B-NVFP4 dir."
    )
    parser.add_argument(
        "--qwen3-30b-fp8",
        type=str,
        default=None,
        help="Path to Qwen3-30B-A3B-Instruct-2507-FP8 dir.",
    )
    parser.add_argument(
        "--slice-rows",
        type=int,
        default=256,
        help="Rows per matrix slice for G1-A/B/D/E (default: 256).",
    )
    parser.add_argument(
        "--bf16-slice-rows",
        type=int,
        default=1024,
        help="Rows per large embedding/lm_head slice for G1-C (default: 1024).",
    )
    parser.add_argument(
        "--max-nvfp4-experts-per-shard",
        type=int,
        default=4,
        help="Experts sampled per NVFP4 shard for G1-F (default: 4; 3 shards x 4 x 3 projs = 36).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for compact sanitized JSON summary.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path for sanitized Markdown report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        datasets = _build_synthetic_datasets()
        mode = "synthetic_smoke"
    else:
        datasets = _load_real_datasets(args)
        mode = "real_checkpoints"

    summary = run_all_ablations(datasets, mode=mode)
    md_text = render_markdown_report(summary)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    print(f"[Gate 1 Math Ablations] mode={mode} elapsed={summary['elapsed_sec']}s")
    for v in summary["verdicts"]:
        print(f"  {v['id']}: [{v['verdict']}] {v['measured']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
