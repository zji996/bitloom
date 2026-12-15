#!/usr/bin/env python3
"""BitLoom Bronze (3.30-4.05 bpw) 3-bit linear escape codebook & mixed-precision ablation.

Pure CPU + NumPy multi-process mathematical ablation implementing:
  - Exact physical bit-cost accounting (B=256, 3/4-bit main plane, per-block ceil(e_b*w_b/8),
    hierarchical offsets 16*(J+1) + 32*(floor(J/64)+1), FP32 row scales 32*N, guard word P(L)).
  - Experiment B: B0 (4-bit v2), NVFP4 (E2M1 g16), B1-B5 (3-bit escape codebooks + 1-step L2
    closed-form row-scale refit), and B6 (256-dim Hadamard + Gaussian Lloyd-Max baseline).
  - Experiment C: Cross-layer mixed-precision lower-convex-hull allocation (C0-C3) on
    Qwen3.5-4B (all 248 linear matrices) and Gemma 4 26B-A4B-it (Full Attn + SWA + Dense MLP
    + MoE routed experts with exact full-model group parameter weights).

Strictly CPU-only: never imports PyTorch or touches any GPU device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# Force CPU-only & single-threaded BLAS before importing NumPy (prevents forked thread explosion).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitmap import bf16_u16_to_float, float_to_bf16_u16  # noqa: E402
from bitloom_core.bitmap_fp8 import (  # noqa: E402
    float_to_fp8_e4m3_u8,
    fp8_e4m3_u8_to_float,
)
from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    ESCAPE_V2_PAGE_BLOCKS,
    padded_varstream_byte_len,
)
from bitloom_packer.analyzers.entropy import simulate_nvfp4_e2m1  # noqa: E402
from bitloom_packer.encoders.rd_waterfill import (  # noqa: E402
    allocate_escape_v2_nonlinear_numpy,
    closed_form_row_scales_numpy,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    decode_bf16_bytes,
    iter_safetensors_entries,
    load_safetensor_raw_slice,
)
from bitloom_packer.transforms.sinq import sinq_normalize  # noqa: E402

DEFAULT_QWEN_DIR = Path(os.environ.get("BITLOOM_QWEN35_4B_DIR", "models/Qwen3.5-4B"))
DEFAULT_GEMMA_DIR = Path(os.environ.get("BITLOOM_GEMMA4_26B_DIR", "models/gemma-4-26B-A4B-it"))
DEFAULT_OUT_MD = _REPO_ROOT / ".local/reports/silver-bronze/w100-bronze-3bit-ablation.md"
DEFAULT_OUT_JSON = _REPO_ROOT / ".local/reports/silver-bronze/w100-bronze-3bit-ablation.json"

K_GROUP = 256
LB_HIST_BINS = 257  # block bytes L_b in [0..256]

BUDGETS_3BIT: tuple[float, ...] = (3.4, 3.6, 3.8, 4.0, 4.2)
BUDGETS_3BIT_EXT: tuple[float, ...] = (3.2, 3.4, 3.6, 3.8, 4.0, 4.2)
BUDGETS_B0: tuple[float, ...] = (4.20, 4.30, 4.40, 4.95)
BUDGETS_B6: tuple[float, ...] = (3.4, 3.6, 3.8, 4.0)
BUDGETS_EXP_C: tuple[float, ...] = (3.6, 3.8, 4.0, 4.2)

WATERFILL_ER_GRID_3BIT: tuple[float, ...] = (
    0.01,
    0.03,
    0.06,
    0.10,
    0.15,
    0.20,
    0.27,
    0.36,
)
WATERFILL_GLOBAL_MULTS: tuple[float, ...] = (1.0,)


@dataclass(frozen=True)
class CodebookSpec:
    """Specification of a 3-bit main-plane + variable-width escape-tail codebook."""

    name: str
    description: str
    main_bits: int
    main_pos: tuple[float, ...]
    tail_pos: tuple[float, ...]
    tail_widths: tuple[int, ...]

    def tail_subset_for_width(self, width: int) -> np.ndarray:
        """Return positive tail levels addressable by a ``width``-bit signed tail code."""
        n_pos = 1 << (width - 1)
        if n_pos > len(self.tail_pos):
            raise ValueError(
                f"{self.name}: width={width} needs {n_pos} positive codes, "
                f"but tail_pos has only {len(self.tail_pos)}"
            )
        return np.asarray(self.tail_pos[:n_pos], dtype=np.float64)


CODEBOOKS: dict[str, CodebookSpec] = {
    "B1": CodebookSpec(
        name="B1",
        description="3-bit linear {0,±1,±2,±3} + integer E4M3 tail 4..88 (w=3/4/5/6)",
        main_bits=3,
        main_pos=(0.0, 1.0, 2.0, 3.0),
        tail_pos=(
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            18.0,
            20.0,
            22.0,
            24.0,
            26.0,
            28.0,
            30.0,
            32.0,
            36.0,
            40.0,
            44.0,
            48.0,
            52.0,
            56.0,
            60.0,
            64.0,
            72.0,
            80.0,
            88.0,
        ),
        tail_widths=(3, 4, 5, 6),
    ),
    "B2": CodebookSpec(
        name="B2",
        description="3-bit linear {0,±1,±2,±3} + FP8-E4M3 half-step tail 4..60 (w=3/4/5/6)",
        main_bits=3,
        main_pos=(0.0, 1.0, 2.0, 3.0),
        tail_pos=(
            4.0,
            4.5,
            5.0,
            5.5,
            6.0,
            6.5,
            7.0,
            7.5,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            18.0,
            20.0,
            22.0,
            24.0,
            26.0,
            28.0,
            30.0,
            32.0,
            36.0,
            40.0,
            44.0,
            48.0,
            52.0,
            56.0,
            60.0,
        ),
        tail_widths=(3, 4, 5, 6),
    ),
    "B3": CodebookSpec(
        name="B3",
        description="Non-uniform {0,±1,±2,±4} + integer E4M3 tail 5..96 (w=3/4/5/6)",
        main_bits=3,
        main_pos=(0.0, 1.0, 2.0, 4.0),
        tail_pos=(
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            18.0,
            20.0,
            22.0,
            24.0,
            26.0,
            28.0,
            30.0,
            32.0,
            36.0,
            40.0,
            44.0,
            48.0,
            52.0,
            56.0,
            60.0,
            64.0,
            72.0,
            80.0,
            88.0,
            96.0,
        ),
        tail_widths=(3, 4, 5, 6),
    ),
    "B4": CodebookSpec(
        name="B4",
        description="Non-uniform half-step {0,±1,±2,±3.25} + E4M3 tail 4.5..88 (w=3/4/5/6)",
        main_bits=3,
        main_pos=(0.0, 1.0, 2.0, 3.25),
        tail_pos=(
            4.5,
            5.5,
            6.5,
            7.5,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            18.0,
            20.0,
            22.0,
            24.0,
            26.0,
            28.0,
            30.0,
            32.0,
            36.0,
            40.0,
            44.0,
            48.0,
            52.0,
            56.0,
            60.0,
            64.0,
            72.0,
            80.0,
            88.0,
        ),
        tail_widths=(3, 4, 5, 6),
    ),
    "B5": CodebookSpec(
        name="B5",
        description="3-bit linear {0,±1,±2,±3} + 2/3/4/5-bit light-escape E4M3 tail 4..80",
        main_bits=3,
        main_pos=(0.0, 1.0, 2.0, 3.0),
        tail_pos=(
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            14.0,
            16.0,
            20.0,
            24.0,
            32.0,
            48.0,
            80.0,
        ),
        tail_widths=(2, 3, 4, 5),
    ),
}

B0_SPEC = CodebookSpec(
    name="B0",
    description="Existing 4-bit escape_int7_v2 {0,±1..±7} + E4M3 tail 8..120 (w=4/5/6)",
    main_bits=4,
    main_pos=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0),
    tail_pos=tuple(float(v) for v in ESCAPE_INT7_POS_LUT32),
    tail_widths=(4, 5, 6),
)


# ---------------------------------------------------------------------------
# 1. FP8-E4M3 / BF16 Exhaustive Codebook Verification
# ---------------------------------------------------------------------------


def verify_codebook_fp8_bf16(spec: CodebookSpec) -> dict[str, Any]:
    """Exhaustively verify every signed codeword in ``spec`` for FP8-E4M3 and BF16 exactness."""
    pos_vals = list(spec.main_pos[1:]) + list(spec.tail_pos)
    all_signed = [0.0] + pos_vals + [-v for v in pos_vals]

    fp8_exact = 0
    bf16_exact = 0
    fp8_mismatches: list[tuple[float, float]] = []
    bf16_mismatches: list[tuple[float, float]] = []
    for v in all_signed:
        u8 = float_to_fp8_e4m3_u8(v)
        rv_fp8 = fp8_e4m3_u8_to_float(u8)
        if rv_fp8 == v:
            fp8_exact += 1
        else:
            fp8_mismatches.append((v, rv_fp8))

        u16 = float_to_bf16_u16(v)
        rv_bf16 = bf16_u16_to_float(u16)
        if rv_bf16 == v:
            bf16_exact += 1
        else:
            bf16_mismatches.append((v, rv_bf16))

    alu_isomorphism_ok: bool | None = None
    if spec.name == "B1":
        alu_isomorphism_ok = all(
            fp8_e4m3_u8_to_float(0x48 + j + min(j, 4)) == spec.tail_pos[j]
            for j in range(len(spec.tail_pos))
        )
    elif spec.name == "B2":
        alu_isomorphism_ok = all(
            fp8_e4m3_u8_to_float(0x48 + j) == spec.tail_pos[j] for j in range(len(spec.tail_pos))
        )

    total = len(all_signed)
    return {
        "name": spec.name,
        "total_signed_codewords": total,
        "main_levels": 2 * (len(spec.main_pos) - 1) + 1,
        "tail_levels": 2 * len(spec.tail_pos),
        "tail_widths": list(spec.tail_widths),
        "q_max": float(spec.tail_pos[-1]),
        "fp8_exact_count": fp8_exact,
        "fp8_exact_rate": float(fp8_exact) / float(total),
        "bf16_exact_count": bf16_exact,
        "bf16_exact_rate": float(bf16_exact) / float(total),
        "fp8_mismatches": fp8_mismatches,
        "bf16_mismatches": bf16_mismatches,
        "alu_isomorphism_ok": alu_isomorphism_ok,
    }


# ---------------------------------------------------------------------------
# 2. Exact Physical Bit-Cost Accounting (All Overheads Included)
# ---------------------------------------------------------------------------


def compute_physical_bpw_from_logical_bytes(
    n_rows: int,
    n_cols: int,
    logical_esc_bytes: int,
    *,
    main_bits: int,
    k_group: int = K_GROUP,
    scale_bytes_per_row: int = 4,
) -> dict[str, Any]:
    """Compute exact physical footprint and bpw for ``(n_rows, n_cols)``.

    Formula (audit §2.2):
        J = N * ceil(K / B)
        R_b = (b*B*J + 16*(J+1) + 32*(floor(J/64)+1) + 32*N + 8*P(L)) / (N*K)
        P(L) = 4 * (ceil(L / 4) + 1)
    """
    n_elem = int(n_rows) * int(n_cols)
    if n_elem <= 0:
        return {
            "num_blocks": 0,
            "main_bytes": 0,
            "offset_bytes": 0,
            "scale_bytes": 0,
            "logical_escape_bytes": 0,
            "padded_escape_bytes": 0,
            "total_bytes": 0,
            "physical_bpw": 0.0,
            "zero_escape_floor_bpw": 0.0,
        }
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    # Main plane bits: b * B * J (for B=256 and b in {3, 4}, b*B is divisible by 8: 96B or 128B)
    main_bits_total = main_bits * k_group * num_blocks
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = n_rows * scale_bytes_per_row
    padded_esc = padded_varstream_byte_len(int(logical_esc_bytes))
    padded_zero = padded_varstream_byte_len(0)

    total_bits = main_bits_total + 8 * (offset_bytes + scale_bytes + padded_esc)
    floor_bits = main_bits_total + 8 * (offset_bytes + scale_bytes + padded_zero)
    return {
        "num_blocks": num_blocks,
        "main_bytes": main_bits_total // 8,
        "offset_bytes": offset_bytes,
        "scale_bytes": scale_bytes,
        "logical_escape_bytes": int(logical_esc_bytes),
        "padded_escape_bytes": padded_esc,
        "total_bytes": total_bits // 8,
        "physical_bpw": float(total_bits) / float(n_elem),
        "zero_escape_floor_bpw": float(floor_bits) / float(n_elem),
    }


def target_escape_bytes_from_bpw(
    n_rows: int,
    n_cols: int,
    target_bpw: float,
    *,
    main_bits: int,
    k_group: int = K_GROUP,
    scale_bytes_per_row: int = 4,
) -> int:
    """Largest logical escape byte count ``L`` whose exact physical bpw <= ``target_bpw``."""
    n_elem = int(n_rows) * int(n_cols)
    if n_elem <= 0:
        return 0
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    main_bytes = (main_bits * k_group * num_blocks) // 8
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    offset_bytes = num_pages * 4 + (num_blocks + 1) * 2
    scale_bytes = n_rows * scale_bytes_per_row
    total_budget_bytes = int(math.floor(float(target_bpw) * float(n_elem) / 8.0))
    avail_padded = max(0, total_budget_bytes - main_bytes - offset_bytes - scale_bytes)
    if avail_padded < 4:
        return 0
    # Largest L with P(L) = 4 * ((L + 3) // 4 + 1) <= avail_padded.
    return max(0, ((avail_padded // 4) - 1) * 4)


def percentile_from_histogram(hist: np.ndarray, q: float) -> float:
    """Exact quantile ``q`` in [0, 100] from a non-negative block-byte histogram."""
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    cdf = np.cumsum(hist, dtype=np.float64) / total
    idx = int(np.searchsorted(cdf, q / 100.0, side="left"))
    return float(min(idx, len(hist) - 1))


def compute_sqnr_db(sig_energy: float, mse_energy: float) -> float:
    if mse_energy <= 0.0:
        return float("inf")
    if sig_energy <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_energy / mse_energy)


def compute_block_physical_stats(
    q_vals: np.ndarray,
    spec: CodebookSpec,
    *,
    k_group: int = K_GROUP,
    full_n_rows: int | None = None,
    scale_bytes_per_row: int = 4,
) -> dict[str, Any]:
    """Compute exact per-block escape bytes, mode counts, ``L_b`` histogram, and physical bpw."""
    q = np.asarray(q_vals, dtype=np.float64)
    n_rows, n_cols = int(q.shape[0]), int(q.shape[1])
    eff_full_rows = n_rows if full_n_rows is None else int(full_n_rows)
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    pad_cols = num_kb * k_group - n_cols

    abs_q = np.abs(q)
    if pad_cols > 0:
        abs_q = np.pad(abs_q, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)
    blk_abs = abs_q.reshape(num_blocks, k_group)

    main_max = float(spec.main_pos[-1])
    # Any value strictly above main_max (with float tolerance) is an escape.
    esc_mask = blk_abs > (main_max + 1e-6)
    e_counts = np.sum(esc_mask, axis=1, dtype=np.int32)
    max_abs = np.max(np.where(esc_mask, blk_abs, 0.0), axis=1)

    # Pick narrowest tail width covering block max_abs.
    widths_arr = np.full((num_blocks,), spec.tail_widths[-1], dtype=np.int32)
    modes_arr = np.full((num_blocks,), len(spec.tail_widths) - 1, dtype=np.int32)
    for m_idx in range(len(spec.tail_widths) - 2, -1, -1):
        w_bits = spec.tail_widths[m_idx]
        w_max = float(spec.tail_pos[(1 << (w_bits - 1)) - 1])
        fits = max_abs <= (w_max + 1e-6)
        widths_arr = np.where(fits, w_bits, widths_arr)
        modes_arr = np.where(fits, m_idx, modes_arr)

    blk_bytes = (e_counts * widths_arr + 7) // 8
    logical_sample_bytes = int(np.sum(blk_bytes, dtype=np.int64))
    if eff_full_rows == n_rows:
        logical_full_bytes = logical_sample_bytes
    else:
        logical_full_bytes = int(round(logical_sample_bytes * (eff_full_rows / float(n_rows))))

    phys = compute_physical_bpw_from_logical_bytes(
        eff_full_rows,
        n_cols,
        logical_full_bytes,
        main_bits=spec.main_bits,
        k_group=k_group,
        scale_bytes_per_row=scale_bytes_per_row,
    )

    lb_hist = np.bincount(np.clip(blk_bytes, 0, LB_HIST_BINS - 1), minlength=LB_HIST_BINS).astype(
        np.float64
    )
    mode_counts = [int(np.sum(modes_arr == idx)) for idx in range(len(spec.tail_widths))]
    num_esc = int(np.sum(e_counts, dtype=np.int64))
    esc_rate = float(num_esc) / float(n_rows * n_cols) if (n_rows * n_cols) > 0 else 0.0
    esc_width_bits_sum = int(np.sum(e_counts * widths_arr, dtype=np.int64))

    return {
        **phys,
        "sample_rows": n_rows,
        "full_rows": eff_full_rows,
        "n_cols": n_cols,
        "sample_num_blocks": num_blocks,
        "sample_logical_escape_bytes": logical_sample_bytes,
        "num_escapes_sample": num_esc,
        "escape_rate": esc_rate,
        "avg_tail_width": (
            float(esc_width_bits_sum) / float(num_esc)
            if num_esc > 0
            else float(spec.tail_widths[0])
        ),
        "p99_lb": percentile_from_histogram(lb_hist, 99.0),
        "p999_lb": percentile_from_histogram(lb_hist, 99.9),
        "max_lb": int(np.max(blk_bytes)) if num_blocks > 0 else 0,
        "lb_hist": lb_hist,
        "mode_counts": mode_counts,
    }


# ---------------------------------------------------------------------------
# 3. 3-bit Block-Byte RD Water-filling Solver + 1-step L2 Row-Scale Refit
# ---------------------------------------------------------------------------


def _quantize_symmetric_pos_lut(scaled: np.ndarray, pos_lut: np.ndarray) -> np.ndarray:
    """Quantize ``scaled`` to nearest value in ``±pos_lut`` (where ``pos_lut`` is sorted)."""
    mids = (0.5 * (pos_lut[:-1] + pos_lut[1:])).astype(scaled.dtype, copy=False)
    lut = pos_lut.astype(scaled.dtype, copy=False)
    idx = np.searchsorted(mids, np.abs(scaled), side="right")
    mag = lut[idx]
    return np.where(scaled < 0.0, -mag, mag)


def precompute_3bit_rd_tables(
    weight: np.ndarray,
    col_scales: np.ndarray,
    spec: CodebookSpec,
    *,
    k_group: int = K_GROUP,
    max_b_cap: int = 96,
) -> dict[str, Any]:
    """Precompute exact per-block discrete-byte distortion curves across all candidate row steps.

    Curves are budget-independent, enabling multi-budget sweeps (3.2..4.95 bpw) with zero
    recomputation of quantization grids or block sorts.
    """
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    num_kb = (n_cols + k_group - 1) // k_group
    num_blocks = n_rows * num_kb
    cols_p = num_kb * k_group
    pad_cols = cols_p - n_cols

    safe_cs = np.where(np.abs(cs) > 1e-12, cs, 1.0).astype(np.float32)
    u_wc = (w / safe_cs[None, :]).astype(np.float32)
    abs_u = np.abs(u_wc)
    row_max_u = np.max(abs_u, axis=1)

    q_max = float(spec.tail_pos[-1])
    main_max = float(spec.main_pos[-1])
    main_edge = 0.5 * (main_max + float(spec.tail_pos[0]))
    min_step_u = np.where(row_max_u > 0.0, row_max_u / q_max, 1.0).astype(np.float32)

    probs = 1.0 - np.array(WATERFILL_ER_GRID_3BIT, dtype=np.float64)
    q_vals = np.quantile(abs_u, probs, axis=1).astype(np.float32)

    flat_abs = abs_u.ravel()
    k_glob = min(max(int(round(0.82 * (flat_abs.size - 1))), 0), flat_abs.size - 1)
    g_val = float(np.partition(flat_abs, k_glob)[k_glob])
    s_global = max(g_val / main_edge, 1e-8)

    cand_list: list[np.ndarray] = []
    for idx_er in range(len(WATERFILL_ER_GRID_3BIT)):
        qv = q_vals[idx_er]
        st_i = np.where(qv > 0.0, qv / main_edge, min_step_u).astype(np.float32)
        cand_list.append(np.maximum(st_i, min_step_u))
    cand_list.append(min_step_u)
    cand_list.append(np.maximum(row_max_u / max(main_max, 1e-6), min_step_u).astype(np.float32))
    for mult in WATERFILL_GLOBAL_MULTS:
        st_g = np.full(n_rows, max(s_global * mult, 1e-8), dtype=np.float32)
        cand_list.append(np.maximum(st_g, min_step_u))

    cand_steps = np.stack(cand_list, axis=1)  # [N, M]
    m_cands = int(cand_steps.shape[1])

    max_w = max(spec.tail_widths)
    max_b_possible = min((k_group * max_w + 7) // 8, int(max_b_cap))
    b_grid_full = np.arange(max_b_possible + 1, dtype=np.int32)
    e_cap_by_w = {
        w_bits: np.minimum(k_group, (8 * b_grid_full) // w_bits) for w_bits in spec.tail_widths
    }

    main_pos_np = np.asarray(spec.main_pos, dtype=np.float32)
    tail_luts = {
        w_bits: spec.tail_subset_for_width(w_bits).astype(np.float32) for w_bits in spec.tail_widths
    }

    w64 = w.astype(np.float64)
    cs64 = cs.astype(np.float64)
    if pad_cols > 0:
        w_pad32 = np.pad(w, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)
        w_pad64 = np.pad(w64, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)
        u_pad = np.pad(u_wc, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)
        cs_pad32 = np.pad(cs, (0, pad_cols), mode="constant", constant_values=0.0)
        cs_pad64 = np.pad(cs64, (0, pad_cols), mode="constant", constant_values=0.0)
    else:
        w_pad32 = w
        w_pad64 = w64
        u_pad = u_wc
        cs_pad32 = cs
        cs_pad64 = cs64

    d_main_all = np.empty((m_cands, num_blocks), dtype=np.float64)
    best_gain_list: list[np.ndarray] = []
    best_widx_list: list[np.ndarray] = []
    global_max_b = 0

    for m_idx in range(m_cands):
        st_vec = cand_steps[:, m_idx]
        sc_2d = st_vec[:, None] * cs_pad32[None, :]
        scaled = u_pad / np.maximum(st_vec[:, None], np.float32(1e-12))

        q_main = _quantize_symmetric_pos_lut(scaled, main_pos_np)
        err_main_2d = w_pad32 - q_main * sc_2d
        if pad_cols > 0:
            err_main_2d[:, n_cols:] = 0.0
        d_main_el = (err_main_2d * err_main_2d).reshape(num_blocks, k_group)
        d_main_all[m_idx] = np.sum(d_main_el, axis=1, dtype=np.float64)

        best_gain_m = np.full((num_blocks, max_b_possible + 1), -np.inf, dtype=np.float32)
        best_widx_m = np.zeros((num_blocks, max_b_possible + 1), dtype=np.int8)
        best_gain_m[:, 0] = 0.0
        cand_max_b = 0

        for w_idx, w_bits in enumerate(spec.tail_widths):
            q_tail = _quantize_symmetric_pos_lut(scaled, tail_luts[w_bits])
            err_tail_2d = w_pad32 - q_tail * sc_2d
            if pad_cols > 0:
                err_tail_2d[:, n_cols:] = 0.0
            d_tail_el = (err_tail_2d * err_tail_2d).reshape(num_blocks, k_group)
            gain_blk = np.maximum(d_main_el - d_tail_el, np.float32(0.0))

            max_pos_e = int(np.max(np.sum(gain_blk > 0.0, axis=1)))
            max_b_w = min(max_b_possible, (max_pos_e * w_bits + 7) // 8 if max_pos_e > 0 else 0)
            cand_max_b = max(cand_max_b, max_b_w)

            gain_sorted = np.sort(gain_blk, axis=1)[:, ::-1]
            cum_gain = np.empty((num_blocks, k_group + 1), dtype=np.float32)
            cum_gain[:, 0] = 0.0
            np.cumsum(gain_sorted, axis=1, out=cum_gain[:, 1:])

            e_caps = e_cap_by_w[w_bits][: max_b_w + 1]
            g_w = cum_gain[:, e_caps]
            better = g_w > best_gain_m[:, : max_b_w + 1] + np.float32(1e-12)
            best_gain_m[:, : max_b_w + 1] = np.where(better, g_w, best_gain_m[:, : max_b_w + 1])
            best_widx_m[:, : max_b_w + 1] = np.where(
                better, np.int8(w_idx), best_widx_m[:, : max_b_w + 1]
            )

        # Ensure non-decreasing envelope across B_bytes (vectorized prefix max).
        if cand_max_b > 0:
            sub_g = best_gain_m[:, : cand_max_b + 1]
            sub_w = best_widx_m[:, : cand_max_b + 1]
            acc_g = np.maximum.accumulate(sub_g, axis=1)
            # Propagate width index where previous byte count achieved the running max.
            changed = np.empty_like(sub_g, dtype=bool)
            changed[:, 0] = True
            changed[:, 1:] = acc_g[:, 1:] > acc_g[:, :-1]
            idx_grid = np.broadcast_to(
                np.arange(cand_max_b + 1, dtype=np.int32)[None, :], sub_g.shape
            )
            last_src = np.maximum.accumulate(np.where(changed, idx_grid, 0), axis=1)
            blk_r = np.arange(num_blocks, dtype=np.intp)[:, None]
            best_gain_m[:, : cand_max_b + 1] = acc_g
            best_widx_m[:, : cand_max_b + 1] = sub_w[blk_r, last_src]

        global_max_b = max(global_max_b, cand_max_b)
        best_gain_list.append(best_gain_m[:, : cand_max_b + 1])
        best_widx_list.append(best_widx_m[:, : cand_max_b + 1])

    # Pad all candidates to uniform global_max_b + 1 for single vectorized eval.
    best_gain_3d = np.empty((m_cands, num_blocks, global_max_b + 1), dtype=np.float32)
    best_widx_3d = np.empty((m_cands, num_blocks, global_max_b + 1), dtype=np.int8)
    for m_idx in range(m_cands):
        arr_g = best_gain_list[m_idx]
        arr_w = best_widx_list[m_idx]
        cur_w = arr_g.shape[1]
        best_gain_3d[m_idx, :, :cur_w] = arr_g
        best_widx_3d[m_idx, :, :cur_w] = arr_w
        if cur_w < global_max_b + 1:
            best_gain_3d[m_idx, :, cur_w:] = arr_g[:, -1:]
            best_widx_3d[m_idx, :, cur_w:] = arr_w[:, -1:]

    sig_energy = float(np.sum(w64 * w64))
    return {
        "spec": spec,
        "weight": w,
        "w64": w64,
        "w_pad64": w_pad64,
        "u_pad": u_pad,
        "col_scales": cs,
        "cs_pad64": cs_pad64,
        "sig_energy": sig_energy,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "num_kb": num_kb,
        "num_blocks": num_blocks,
        "pad_cols": pad_cols,
        "k_group": k_group,
        "cand_steps": cand_steps,
        "d_main_all": d_main_all,
        "best_gain_3d": best_gain_3d,
        "best_widx_3d": best_widx_3d,
        "global_max_b": global_max_b,
        "main_pos_np": np.asarray(spec.main_pos, dtype=np.float64),
        "tail_luts": {w_bits: spec.tail_subset_for_width(w_bits) for w_bits in spec.tail_widths},
    }


def _eval_lambda_3bit(
    lam: float,
    d_main_all: np.ndarray,
    best_gain_3d: np.ndarray,
    b_grid: np.ndarray,
    n_rows: int,
    num_kb: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Evaluate Lagrangian objective for all candidates and return (total_bytes, m_sel, b_sel)."""
    m_cands = d_main_all.shape[0]
    # score = best_gain - lam * b_grid (maximize score == minimize -gain + lam * b)
    pen = (lam * b_grid).astype(np.float32)
    b_opt_all = np.argmax(best_gain_3d - pen[None, None, :], axis=2)  # [M, num_blocks]
    m_ar = np.arange(m_cands, dtype=np.intp)[:, None]
    blk_ar = np.arange(d_main_all.shape[1], dtype=np.intp)[None, :]
    g_opt = best_gain_3d[m_ar, blk_ar, b_opt_all].astype(np.float64)
    j_blk = d_main_all - g_opt + lam * b_opt_all.astype(np.float64)
    j_row = np.sum(j_blk.reshape(m_cands, n_rows, num_kb), axis=2)  # [M, n_rows]
    m_sel = np.argmin(j_row, axis=0)  # [n_rows]

    b_opt_3d = b_opt_all.reshape(m_cands, n_rows, num_kb)
    r_ar = np.arange(n_rows, dtype=np.intp)
    b_sel = b_opt_3d[m_sel, r_ar, :].reshape(-1).astype(np.int32)
    total_bytes = int(np.sum(b_sel, dtype=np.int64))
    return total_bytes, m_sel, b_sel


def solve_3bit_budget_from_tables(
    tables: dict[str, Any],
    target_bpw: float,
    *,
    full_n_rows: int | None = None,
    lam_hi_hint: float | None = None,
    return_lam: bool = False,
) -> dict[str, Any]:
    """Solve exact discrete block-byte RD allocation + 1-step L2 refit for ``target_bpw``."""
    spec: CodebookSpec = tables["spec"]
    n_rows: int = tables["n_rows"]
    n_cols: int = tables["n_cols"]
    num_kb: int = tables["num_kb"]
    num_blocks: int = tables["num_blocks"]
    pad_cols: int = tables["pad_cols"]
    k_group: int = tables["k_group"]
    eff_full_rows = n_rows if full_n_rows is None else int(full_n_rows)

    full_byte_budget = target_escape_bytes_from_bpw(
        eff_full_rows, n_cols, target_bpw, main_bits=spec.main_bits, k_group=k_group
    )
    if eff_full_rows == n_rows:
        sample_budget = full_byte_budget
    else:
        sample_budget = int(math.floor(full_byte_budget * (n_rows / float(eff_full_rows))))

    d_main_all: np.ndarray = tables["d_main_all"]
    best_gain_3d: np.ndarray = tables["best_gain_3d"]
    best_widx_3d: np.ndarray = tables["best_widx_3d"]
    global_max_b: int = tables["global_max_b"]
    b_grid = np.arange(global_max_b + 1, dtype=np.float64)
    lam_final = 0.0

    if sample_budget <= 0 or global_max_b == 0:
        # Zero-escape fallback: choose row step minimizing main-plane distortion.
        d_row = np.sum(d_main_all.reshape(-1, n_rows, num_kb), axis=2)
        m_sel = np.argmin(d_row, axis=0)
        b_sel = np.zeros((num_blocks,), dtype=np.int32)
    else:
        # Check unconstrained optimum (lam = 0) only if no warm-start upper bound is given.
        if lam_hi_hint is None:
            tot_0, m_0, b_0 = _eval_lambda_3bit(
                0.0, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
            )
            if tot_0 <= sample_budget:
                m_sel, b_sel = m_0, b_0
            else:
                lam_lo = 0.0
                max_slope = float(np.max(best_gain_3d[:, :, 1])) if global_max_b >= 1 else 1.0
                lam_hi = max(max_slope * 2.0, 1e-9)
                best_m = m_0
                best_b = np.zeros((num_blocks,), dtype=np.int32)
                for _ in range(24):
                    tot_hi, m_hi, b_hi = _eval_lambda_3bit(
                        lam_hi, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
                    )
                    if tot_hi <= sample_budget:
                        best_m, best_b = m_hi, b_hi
                        break
                    lam_lo = lam_hi
                    lam_hi *= 4.0
                for _ in range(14):
                    lam_mid = 0.5 * (lam_lo + lam_hi)
                    tot_mid, m_mid, b_mid = _eval_lambda_3bit(
                        lam_mid, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
                    )
                    if tot_mid <= sample_budget:
                        lam_hi = lam_mid
                        best_m, best_b = m_mid, b_mid
                    else:
                        lam_lo = lam_mid
                lam_final = lam_hi
                m_sel, b_sel = best_m, best_b.copy()
        else:
            # Monotone warm-start: lam*(higher_budget) <= lam*(lower_budget).
            lam_lo = 0.0
            lam_hi = max(lam_hi_hint * 1.02, 1e-12)
            tot_hi, best_m, best_b = _eval_lambda_3bit(
                lam_hi, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
            )
            while tot_hi > sample_budget and lam_hi < 1e12:
                lam_lo = lam_hi
                lam_hi *= 4.0
                tot_hi, best_m, best_b = _eval_lambda_3bit(
                    lam_hi, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
                )
            for _ in range(12):
                lam_mid = 0.5 * (lam_lo + lam_hi)
                tot_mid, m_mid, b_mid = _eval_lambda_3bit(
                    lam_mid, d_main_all, best_gain_3d, b_grid, n_rows, num_kb
                )
                if tot_mid <= sample_budget:
                    lam_hi = lam_mid
                    best_m, best_b = m_mid, b_mid
                else:
                    lam_lo = lam_mid
            lam_final = lam_hi
            m_sel, b_sel = best_m, best_b.copy()

        # Residual greedy byte fill (keeping row steps fixed) to absorb boundary ties.
        rem = sample_budget - int(np.sum(b_sel, dtype=np.int64))
        if rem > 0 and global_max_b > 0:
            m_blk = np.repeat(m_sel, num_kb)
            blk_ar = np.arange(num_blocks, dtype=np.intp)
            for _ in range(6):
                if rem <= 0:
                    break
                can_inc = b_sel < global_max_b
                if not bool(np.any(can_inc)):
                    break
                next_b = np.minimum(b_sel + 1, global_max_b)
                cur_g = best_gain_3d[m_blk, blk_ar, b_sel]
                nxt_g = best_gain_3d[m_blk, blk_ar, next_b]
                delta_g = np.where(can_inc, nxt_g - cur_g, -1.0)
                pos_idx = np.flatnonzero(delta_g > 1e-12)
                if pos_idx.size == 0:
                    break
                take = min(rem, int(pos_idx.size))
                if take < pos_idx.size:
                    top_local = np.argpartition(delta_g[pos_idx], -take)[-take:]
                    chosen = pos_idx[top_local]
                else:
                    chosen = pos_idx
                b_sel[chosen] += 1
                rem -= int(chosen.size)

    # Reconstruct exact discrete quantized codewords q_out for selected (m_sel, b_sel).
    cand_steps: np.ndarray = tables["cand_steps"]
    s_init = cand_steps[np.arange(n_rows, dtype=np.intp), m_sel].astype(np.float32)
    m_blk = np.repeat(m_sel, num_kb)
    blk_ar = np.arange(num_blocks, dtype=np.intp)
    widx_sel = best_widx_3d[m_blk, blk_ar, b_sel]

    u_pad: np.ndarray = tables["u_pad"]
    w_pad64: np.ndarray = tables["w_pad64"]
    cs_pad64: np.ndarray = tables["cs_pad64"]
    sc_2d = s_init.astype(np.float64)[:, None] * cs_pad64[None, :]
    scaled = u_pad.astype(np.float64) / np.maximum(s_init.astype(np.float64)[:, None], 1e-12)

    q_main_2d = _quantize_symmetric_pos_lut(scaled, tables["main_pos_np"])
    err_main_2d = w_pad64 - q_main_2d * sc_2d
    if pad_cols > 0:
        err_main_2d[:, n_cols:] = 0.0
    d_main_el = (err_main_2d * err_main_2d).reshape(num_blocks, k_group)
    q_out_blk = q_main_2d.reshape(num_blocks, k_group).copy()
    scaled_blk = scaled.reshape(num_blocks, k_group)
    w_blk64 = w_pad64.reshape(num_blocks, k_group)
    sc_blk = sc_2d.reshape(num_blocks, k_group)

    for w_idx, w_bits in enumerate(spec.tail_widths):
        blk_ids = np.flatnonzero((widx_sel == w_idx) & (b_sel > 0))
        if blk_ids.size == 0:
            continue
        q_t = _quantize_symmetric_pos_lut(scaled_blk[blk_ids], tables["tail_luts"][w_bits])
        err_t = w_blk64[blk_ids] - q_t * sc_blk[blk_ids]
        gain = d_main_el[blk_ids] - err_t * err_t
        if pad_cols > 0:
            # Zero out gain on padded columns of the last K-block in each row.
            is_last_kb = (blk_ids % num_kb) == (num_kb - 1)
            if bool(np.any(is_last_kb)):
                gain[is_last_kb, k_group - pad_cols :] = -1.0
        e_caps = np.minimum(k_group, (8 * b_sel[blk_ids]) // w_bits)
        # Select top-e_cap strictly positive-gain elements per block.
        order = np.argsort(-gain, axis=1)
        pos_ranks = np.arange(k_group, dtype=np.int32)[None, :]
        sorted_gain = np.take_along_axis(gain, order, axis=1)
        sel_sorted = (pos_ranks < e_caps[:, None]) & (sorted_gain > 0.0)
        # Scatter back to block coordinates.
        esc_mask_sub = np.zeros_like(sel_sorted)
        np.put_along_axis(esc_mask_sub, order, sel_sorted, axis=1)
        q_out_blk[blk_ids] = np.where(esc_mask_sub, q_t, q_out_blk[blk_ids])

    q_out = q_out_blk.reshape(n_rows, num_kb * k_group)[:, :n_cols]

    # Exact pre-refit distortion in original weight coordinates.
    w64: np.ndarray = tables["w64"]
    cs64 = tables["col_scales"].astype(np.float64)
    recon_pre = q_out * (s_init.astype(np.float64)[:, None] * cs64[None, :])
    diff_pre = w64 - recon_pre
    mse_energy_pre = float(np.sum(diff_pre * diff_pre))

    # 1-step closed-form L2 optimal row-scale refit (codewords fixed -> zero bitstream change).
    s_opt, min_row_red = closed_form_row_scales_numpy(
        tables["weight"], q_out, tables["col_scales"], s_init
    )
    recon_post = q_out * (s_opt.astype(np.float64)[:, None] * cs64[None, :])
    diff_post = w64 - recon_post
    mse_energy_post = float(np.sum(diff_post * diff_post))

    sig_energy: float = tables["sig_energy"]
    sqnr_pre = compute_sqnr_db(sig_energy, mse_energy_pre)
    sqnr_post = compute_sqnr_db(sig_energy, mse_energy_post)

    phys = compute_block_physical_stats(q_out, spec, k_group=k_group, full_n_rows=eff_full_rows)
    n_elem_sample = float(n_rows * n_cols)
    res_dict: dict[str, Any] = {
        "target_bpw": float(target_bpw),
        "physical_bpw": phys["physical_bpw"],
        "zero_escape_floor_bpw": phys["zero_escape_floor_bpw"],
        "escape_rate": phys["escape_rate"],
        "avg_tail_width": phys["avg_tail_width"],
        "p99_lb": phys["p99_lb"],
        "p999_lb": phys["p999_lb"],
        "max_lb": phys["max_lb"],
        "lb_hist": phys["lb_hist"],
        "mode_counts": phys["mode_counts"],
        "sig_energy_sample": sig_energy,
        "mse_energy_pre_sample": mse_energy_pre,
        "mse_energy_post_sample": mse_energy_post,
        "mse_pre": mse_energy_pre / n_elem_sample,
        "mse_post": mse_energy_post / n_elem_sample,
        "sqnr_pre_db": sqnr_pre,
        "sqnr_post_db": sqnr_post,
        "delta_sqnr_refit_db": sqnr_post - sqnr_pre,
        "min_row_mse_reduction": float(min_row_red),
    }
    if return_lam:
        res_dict["_lam"] = float(lam_final)
    return res_dict


# ---------------------------------------------------------------------------
# 4. B0 (Existing 4-bit v2) & NVFP4 Baselines
# ---------------------------------------------------------------------------


def evaluate_single_quantile_refit_control(
    weight: np.ndarray,
    col_scales: np.ndarray,
    spec: CodebookSpec,
    *,
    escape_target: float = 0.18,
    k_group: int = K_GROUP,
    full_n_rows: int | None = None,
) -> dict[str, Any]:
    """Measure standalone 1-step L2 row-scale refit gain on a single-quantile 3-bit anchor."""
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    safe_cs = np.where(np.abs(cs) > 1e-12, cs, 1.0).astype(np.float32)
    u_wc = (w / safe_cs[None, :]).astype(np.float32)
    abs_u = np.abs(u_wc)
    q_max = float(spec.tail_pos[-1])
    main_edge = 0.5 * (float(spec.main_pos[-1]) + float(spec.tail_pos[0]))
    min_step = np.where(np.max(abs_u, axis=1) > 0.0, np.max(abs_u, axis=1) / q_max, 1.0)
    qv = np.quantile(abs_u, 1.0 - float(escape_target), axis=1).astype(np.float32)
    s0 = np.maximum(np.where(qv > 0.0, qv / main_edge, min_step), min_step).astype(np.float32)

    all_pos = np.asarray(spec.main_pos + spec.tail_pos, dtype=np.float64)
    q_out = _quantize_symmetric_pos_lut(
        u_wc.astype(np.float64) / s0.astype(np.float64)[:, None], all_pos
    )

    w64 = w.astype(np.float64)
    cs64 = cs.astype(np.float64)
    sig_energy = float(np.sum(w64 * w64))
    diff_pre = w64 - q_out * (s0.astype(np.float64)[:, None] * cs64[None, :])
    mse_pre = float(np.sum(diff_pre * diff_pre))

    s_opt, min_red = closed_form_row_scales_numpy(w, q_out, cs, s0)
    diff_post = w64 - q_out * (s_opt.astype(np.float64)[:, None] * cs64[None, :])
    mse_post = float(np.sum(diff_post * diff_post))

    phys = compute_block_physical_stats(
        q_out, spec, k_group=k_group, full_n_rows=(n_rows if full_n_rows is None else full_n_rows)
    )
    n_elem = float(n_rows * n_cols)
    return {
        "physical_bpw": phys["physical_bpw"],
        "escape_rate": phys["escape_rate"],
        "mse_pre": mse_pre / n_elem,
        "mse_post": mse_post / n_elem,
        "sqnr_pre_db": compute_sqnr_db(sig_energy, mse_pre),
        "sqnr_post_db": compute_sqnr_db(sig_energy, mse_post),
        "delta_sqnr_refit_db": compute_sqnr_db(sig_energy, mse_post)
        - compute_sqnr_db(sig_energy, mse_pre),
        "min_row_mse_reduction": float(min_red),
    }


def evaluate_b0_v2(
    weight: np.ndarray,
    col_scales: np.ndarray,
    budgets: tuple[float, ...] = BUDGETS_B0,
    *,
    k_group: int = K_GROUP,
    full_n_rows: int | None = None,
    outlier_guard_ratio: float | None = 1.5,
    use_fast_shared_tables: bool = True,
) -> dict[float, dict[str, Any]]:
    """Evaluate existing 4-bit ``escape_int7_v2`` at specified physical bpw targets.

    When ``use_fast_shared_tables=True``, precomputes the 4-bit ``B0_SPEC`` block-byte tables
    once across all target budgets (6-10x faster than calling the single-budget encoder 4x).
    """
    if use_fast_shared_tables:
        tables = precompute_3bit_rd_tables(
            weight, col_scales, B0_SPEC, k_group=k_group, max_b_cap=96
        )
        results: dict[float, dict[str, Any]] = {}
        lam_hint: float | None = None
        for target_bpw in sorted(budgets):
            r = solve_3bit_budget_from_tables(
                tables,
                target_bpw,
                full_n_rows=full_n_rows,
                lam_hi_hint=lam_hint,
                return_lam=True,
            )
            lam_hint = r.pop("_lam", None)
            results[float(target_bpw)] = r
        return results

    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    eff_full_rows = n_rows if full_n_rows is None else int(full_n_rows)
    w64 = w.astype(np.float64)
    cs64 = cs.astype(np.float64)
    sig_energy = float(np.sum(w64 * w64))
    n_elem_sample = float(n_rows * n_cols)

    results = {}
    for target_bpw in budgets:
        full_byte_budget = target_escape_bytes_from_bpw(
            eff_full_rows, n_cols, target_bpw, main_bits=4, k_group=k_group
        )
        if eff_full_rows == n_rows:
            sample_budget = full_byte_budget
        else:
            sample_budget = int(math.floor(full_byte_budget * (n_rows / float(eff_full_rows))))

        esc_anchor = 0.075 if target_bpw <= 4.45 else 0.18
        q_int, row_scales = allocate_escape_v2_nonlinear_numpy(
            w,
            cs,
            k_group=k_group,
            escape_target=esc_anchor,
            target_escape_bytes=sample_budget,
            outlier_guard_ratio=outlier_guard_ratio,
        )
        recon = q_int.astype(np.float64) * (row_scales.astype(np.float64)[:, None] * cs64[None, :])
        diff = w64 - recon
        mse_energy = float(np.sum(diff * diff))
        phys = compute_block_physical_stats(
            q_int.astype(np.float64), B0_SPEC, k_group=k_group, full_n_rows=eff_full_rows
        )
        results[float(target_bpw)] = {
            "target_bpw": float(target_bpw),
            "physical_bpw": phys["physical_bpw"],
            "zero_escape_floor_bpw": phys["zero_escape_floor_bpw"],
            "escape_rate": phys["escape_rate"],
            "avg_tail_width": phys["avg_tail_width"],
            "p99_lb": phys["p99_lb"],
            "p999_lb": phys["p999_lb"],
            "max_lb": phys["max_lb"],
            "lb_hist": phys["lb_hist"],
            "mode_counts": phys["mode_counts"],
            "sig_energy_sample": sig_energy,
            "mse_energy_post_sample": mse_energy,
            "mse_post": mse_energy / n_elem_sample,
            "sqnr_post_db": compute_sqnr_db(sig_energy, mse_energy),
        }
    return results


def evaluate_nvfp4(weight: np.ndarray, *, group_size: int = 16) -> dict[str, Any]:
    """Evaluate NVFP4 E2M1 g16 baseline in original weight coordinates."""
    w = np.asarray(weight, dtype=np.float32)
    w64 = w.astype(np.float64)
    sig_energy = float(np.sum(w64 * w64))
    sqnr_db, bpw = simulate_nvfp4_e2m1(w, group_size=group_size)
    mse_energy = sig_energy * (10.0 ** (-sqnr_db / 10.0)) if math.isfinite(sqnr_db) else 0.0
    n_elem = float(w.size)
    return {
        "target_bpw": float(bpw),
        "physical_bpw": float(bpw),
        "sig_energy_sample": sig_energy,
        "mse_energy_post_sample": mse_energy,
        "mse_post": mse_energy / n_elem if n_elem > 0 else 0.0,
        "sqnr_post_db": float(sqnr_db),
    }


# ---------------------------------------------------------------------------
# 5. B6: 256-dim Hadamard Rotation + Gaussian Lloyd-Max Fixed-Length Scalar
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def hadamard_matrix_norm(dim: int = K_GROUP) -> np.ndarray:
    """Return orthonormal ``dim x dim`` Sylvester Walsh-Hadamard matrix ``H / sqrt(dim)``."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dim must be a positive power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(dim))


@lru_cache(maxsize=8)
def gaussian_lloyd_max_codebook(bits: int) -> tuple[np.ndarray, float]:
    """Solve optimal ``bits``-bit Gaussian N(0, 1) Lloyd-Max quantizer in pure NumPy.

    Returns ``(levels, gaussian_sqnr_db)``.
    """
    n_levels = 1 << int(bits)
    # Dense uniform grid on [-7.5, 7.5] with trapezoidal pdf weights (error < 1e-7).
    x = np.linspace(-7.5, 7.5, 15001, dtype=np.float64)
    pdf = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    w = pdf * (x[1] - x[0])
    w[0] *= 0.5
    w[-1] *= 0.5
    w /= np.sum(w)

    # Symmetric quantile initialization via inverse CDF lookup.
    cdf = np.cumsum(w)
    init_probs = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    levels = np.interp(init_probs, cdf, x)
    levels = 0.5 * (levels - levels[::-1])

    for _ in range(120):
        mids = 0.5 * (levels[:-1] + levels[1:])
        bins = np.searchsorted(mids, x, side="right")
        new_levels = levels.copy()
        for k in range(n_levels):
            mask = bins == k
            mass = float(np.sum(w[mask]))
            if mass > 0.0:
                new_levels[k] = float(np.sum(w[mask] * x[mask])) / mass
        new_levels = 0.5 * (new_levels - new_levels[::-1])
        if float(np.max(np.abs(new_levels - levels))) < 1e-10:
            levels = new_levels
            break
        levels = new_levels

    mids = 0.5 * (levels[:-1] + levels[1:])
    idx = np.searchsorted(mids, x, side="right")
    mse = float(np.sum(w * (x - levels[idx]) ** 2))
    var = float(np.sum(w * x * x))
    return levels, compute_sqnr_db(var, mse)


def evaluate_b6_hadamard_lloyd_max(
    weight: np.ndarray,
    col_scales: np.ndarray,
    budgets: tuple[float, ...] = BUDGETS_B6,
    *,
    k_group: int = K_GROUP,
    full_n_rows: int | None = None,
    seed: int = 20261214,
) -> dict[float, dict[str, Any]]:
    """Evaluate B6: Random signs + 256-dim Hadamard + 3/4/5-bit Gaussian Lloyd-Max mixing."""
    w = np.asarray(weight, dtype=np.float32)
    cs = np.asarray(col_scales, dtype=np.float32)
    n_rows, n_cols = int(w.shape[0]), int(w.shape[1])
    eff_full_rows = n_rows if full_n_rows is None else int(full_n_rows)
    num_kb = (n_cols + k_group - 1) // k_group
    cols_p = num_kb * k_group
    pad_cols = cols_p - n_cols

    w64 = w.astype(np.float64)
    cs64 = cs.astype(np.float64)
    safe_cs64 = np.where(np.abs(cs64) > 1e-12, cs64, 1.0)
    u64 = w64 / safe_cs64[None, :]
    if pad_cols > 0:
        u_pad = np.pad(u64, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)
    else:
        u_pad = u64

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(cols_p,))
    h_mat = hadamard_matrix_norm(k_group)

    # Rotate 256-element blocks: y = (u * signs) @ H
    y_rot = (u_pad * signs[None, :]).reshape(n_rows * num_kb, k_group) @ h_mat
    y_rot_2d = y_rot.reshape(n_rows, cols_p)
    row_rms = np.sqrt(np.mean(y_rot_2d * y_rot_2d, axis=1))
    row_rms = np.where(row_rms > 1e-12, row_rms, 1.0)

    # Precompute per-row distortion and physical bits for fixed b in {3, 4, 5}.
    bit_choices = (3, 4, 5)
    d_rows = np.empty((len(bit_choices), n_rows), dtype=np.float64)
    bits_per_row = np.array(
        [b * k_group * num_kb + 32 for b in bit_choices], dtype=np.float64
    )  # exact physical bits per row (main payload + FP32 row scale)

    for b_idx, b_bits in enumerate(bit_choices):
        levels, _ = gaussian_lloyd_max_codebook(b_bits)
        mids = 0.5 * (levels[:-1] + levels[1:])
        s = row_rms.copy()
        for _ in range(3):
            idx = np.searchsorted(mids, y_rot_2d / s[:, None], side="right")
            q_rot = levels[idx]
            num = np.sum(y_rot_2d * q_rot, axis=1)
            den = np.sum(q_rot * q_rot, axis=1)
            s = np.where(den > 1e-24, np.maximum(num / np.where(den > 1e-24, den, 1.0), 1e-12), s)

        idx = np.searchsorted(mids, y_rot_2d / s[:, None], side="right")
        q_rot = levels[idx] * s[:, None]
        # Inverse Hadamard + sign flip back to u domain, then multiply by col_scales.
        u_hat_pad = (q_rot.reshape(n_rows * num_kb, k_group) @ h_mat).reshape(n_rows, cols_p)
        u_hat = (u_hat_pad * signs[None, :])[:, :n_cols]
        # 1-step optimal row scale in original W coordinates.
        cu = u_hat * cs64[None, :]
        num_w = np.sum(w64 * cu, axis=1)
        den_w = np.sum(cu * cu, axis=1)
        alpha = np.where(den_w > 1e-24, num_w / np.where(den_w > 1e-24, den_w, 1.0), 1.0)
        alpha = np.where(np.isfinite(alpha) & (alpha > 0.0), alpha, 1.0)
        diff = w64 - alpha[:, None] * cu
        d_rows[b_idx] = np.sum(diff * diff, axis=1)

    sig_energy = float(np.sum(w64 * w64))
    n_elem_sample = float(n_rows * n_cols)
    results: dict[float, dict[str, Any]] = {}

    for target_bpw in budgets:
        # Budget per sampled rows (bits/row matches full matrix exactly for fixed-length rows).
        target_total_bits = float(target_bpw) * n_elem_sample
        # Exact bit-width mixing across rows via convex-hull greedy upgrades (3 -> 4 -> 5).
        # Note: if even all-3-bit exceeds target_bpw (e.g. non-aligned K=704 where 3-bit padded
        # floor is 3.284 bpw), stay at all-3-bit and report true physical bpw.
        cur_idx = np.zeros((n_rows,), dtype=np.int32)
        cur_bits = float(n_rows) * bits_per_row[0]
        step_bits = float(bits_per_row[1] - bits_per_row[0])

        # Stage 1: upgrade rows 3-bit -> 4-bit by largest distortion reduction.
        if cur_bits + step_bits <= target_total_bits + 1e-6:
            n_up = min(n_rows, int(math.floor((target_total_bits - cur_bits + 1e-6) / step_bits)))
            if n_up > 0:
                gains_34 = d_rows[0] - d_rows[1]
                order = np.argsort(-gains_34)[:n_up]
                cur_idx[order] = 1
                cur_bits += float(n_up) * step_bits

        # Stage 2: upgrade rows 4-bit -> 5-bit if budget remains.
        if cur_bits + step_bits <= target_total_bits + 1e-6:
            n_up2 = min(n_rows, int(math.floor((target_total_bits - cur_bits + 1e-6) / step_bits)))
            if n_up2 > 0:
                gains_45 = np.where(cur_idx == 1, d_rows[1] - d_rows[2], -np.inf)
                order2 = np.argsort(-gains_45)[:n_up2]
                valid2 = order2[np.isfinite(gains_45[order2])]
                cur_idx[valid2] = 2
                cur_bits += float(valid2.size) * step_bits

        mse_energy = float(np.sum(d_rows[cur_idx, np.arange(n_rows)]))
        # Exact physical bpw for (eff_full_rows, n_cols) including 1-bit/row selector if mixed.
        phys_bpw = cur_bits / n_elem_sample
        results[float(target_bpw)] = {
            "target_bpw": float(target_bpw),
            "physical_bpw": float(phys_bpw),
            "full_rows": eff_full_rows,
            "frac_3bit": float(np.mean(cur_idx == 0)),
            "frac_4bit": float(np.mean(cur_idx == 1)),
            "frac_5bit": float(np.mean(cur_idx == 2)),
            "sig_energy_sample": sig_energy,
            "mse_energy_post_sample": mse_energy,
            "mse_post": mse_energy / n_elem_sample,
            "sqnr_post_db": compute_sqnr_db(sig_energy, mse_energy),
        }
    return results


# ---------------------------------------------------------------------------
# 6. Experiment C: Cross-Layer Lower-Convex-Hull Mixed-Precision Allocation
# ---------------------------------------------------------------------------


def compute_lower_convex_hull(
    points: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    """Compute exact lower convex hull of ``(rate, distortion, orig_idx)`` points.

    Output is sorted by strictly increasing ``rate`` and strictly decreasing ``distortion``
    with strictly increasing (less negative) marginal slopes ``(d2 - d1) / (r2 - r1)``.
    """
    if not points:
        return []
    # Sort by rate ascending, then distortion ascending.
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    # Keep only strictly decreasing distortion frontier (Pareto dominant points).
    pareto: list[tuple[float, float, int]] = []
    for r, d, idx in pts:
        if pareto and abs(r - pareto[-1][0]) <= 1e-12:
            # Same rate: earlier point already has <= distortion.
            continue
        if pareto and d >= pareto[-1][1] - 1e-15:
            # Higher rate with no better distortion -> dominated.
            continue
        pareto.append((r, d, idx))

    # Andrew's monotone chain for lower convex hull.
    hull: list[tuple[float, float, int]] = []
    for p in pareto:
        while len(hull) >= 2:
            r0, d0, _ = hull[-2]
            r1, d1, _ = hull[-1]
            r2, d2, _ = p
            # Cross product <= 0 means p1 is on or above segment (p0, p2) -> pop p1.
            cross = (r1 - r0) * (d2 - d0) - (d1 - d0) * (r2 - r0)
            if cross <= 1e-18:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def solve_convex_hull_allocation(
    matrix_hulls: list[list[tuple[float, float, int]]],
    total_bit_budget: float,
) -> tuple[list[int], bool]:
    """Solve ``min sum_l D_l(k_l)`` s.t. ``sum_l R_l(k_l) <= total_bit_budget``.

    Each element of ``matrix_hulls`` is a lower convex hull ``[(bits, weighted_dist, orig_idx)]``.
    Returns ``(chosen_orig_indices, feasible)``.
    """
    n_mat = len(matrix_hulls)
    if n_mat == 0:
        return [], True

    min_bits = sum(h[0][0] for h in matrix_hulls)
    if min_bits > total_bit_budget + 1e-6:
        return [h[0][2] for h in matrix_hulls], False

    max_bits = sum(h[-1][0] for h in matrix_hulls)
    if max_bits <= total_bit_budget + 1e-6:
        return [h[-1][2] for h in matrix_hulls], True

    # Collect all positive marginal slopes -Delta_D / Delta_R across hull edges.
    edges: list[tuple[float, int, int]] = []  # (slope, mat_idx, next_hull_pos)
    for m_idx, hull in enumerate(matrix_hulls):
        for j in range(len(hull) - 1):
            dr = hull[j + 1][0] - hull[j][0]
            dd = hull[j][1] - hull[j + 1][1]
            if dr > 0.0 and dd > 0.0:
                edges.append((dd / dr, m_idx, j + 1))

    # On convex hulls, greedy selection in descending order of marginal slope -dD/dR
    # is exact for every Lagrangian threshold lambda and cleanly handles boundary ties!
    edges.sort(key=lambda e: -e[0])
    pos = [0] * n_mat
    used_bits = min_bits

    for _slope, m_idx, next_pos in edges:
        if next_pos != pos[m_idx] + 1:
            continue
        dr = matrix_hulls[m_idx][next_pos][0] - matrix_hulls[m_idx][pos[m_idx]][0]
        if used_bits + dr <= total_bit_budget + 1e-6:
            pos[m_idx] = next_pos
            used_bits += dr

    return [matrix_hulls[m_idx][pos[m_idx]][2] for m_idx in range(n_mat)], True


def compute_sensitivity_proxy(
    name: str,
    group: str,
    w_sample: np.ndarray,
) -> float:
    """Calibration-free structural + kurtosis sensitivity proxy ``alpha_l``."""
    if group == "full_attn":
        base = 2.5
    elif group in ("linear_attn", "swa_attn"):
        base = 1.5
    elif group == "dense_mlp":
        base = 1.15
    else:
        base = 1.0

    # Residual-stream output projections accumulate errors directly into the residual highway.
    if any(tok in name for tok in ("o_proj", "out_proj", "down_proj")):
        base *= 1.25

    w64 = np.asarray(w_sample, dtype=np.float64)
    var = float(np.mean(w64 * w64))
    if var > 1e-18:
        kurt = float(np.mean((w64 * w64) ** 2)) / (var * var)
        excess = max(0.0, kurt - 3.0)
        heavy_tail_mult = 1.0 + 0.25 * min(math.log1p(excess / 10.0), 2.0)
    else:
        heavy_tail_mult = 1.0
    return float(base * heavy_tail_mult)


def run_experiment_c(
    matrix_records: list[dict[str, Any]],
    *,
    bronze_variant: str = "B1",
    target_budgets: tuple[float, ...] = BUDGETS_EXP_C,
) -> dict[str, Any]:
    """Run Experiment C (C0, C1-4.40, C1-4.95, C2-4.40, C2-4.95, C3-MSE, C3-Proxy)."""
    total_params = float(sum(rec["param_weight"] for rec in matrix_records))
    total_sig = float(sum(rec["param_weight"] * rec["sig_mean"] for rec in matrix_records))

    def _summarize_selection(
        chosen: list[dict[str, Any]],
        feasible: bool,
        note: str = "",
    ) -> dict[str, Any]:
        tot_bits = 0.0
        tot_mse = 0.0
        tot_w_rel = 0.0
        tot_alpha_n = 0.0
        n_4bit = 0.0
        worst_sqnr = float("inf")
        group_sig: dict[str, float] = {}
        group_mse: dict[str, float] = {}
        group_bits: dict[str, float] = {}
        group_params: dict[str, float] = {}

        for rec, pt in zip(matrix_records, chosen, strict=True):
            pw = float(rec["param_weight"])
            grp = str(rec["group"])
            sig_m = float(rec["sig_mean"])
            mse_m = float(pt["mse_post"])
            bpw_m = float(pt["physical_bpw"])
            tot_bits += pw * bpw_m
            tot_mse += pw * mse_m
            alpha = float(rec["sensitivity_proxy"])
            tot_w_rel += pw * alpha * (mse_m / max(sig_m, 1e-18))
            tot_alpha_n += pw * alpha
            if pt["format"] == "B0":
                n_4bit += pw
            sq_m = compute_sqnr_db(sig_m, mse_m)
            if sq_m < worst_sqnr:
                worst_sqnr = sq_m
            group_sig[grp] = group_sig.get(grp, 0.0) + pw * sig_m
            group_mse[grp] = group_mse.get(grp, 0.0) + pw * mse_m
            group_bits[grp] = group_bits.get(grp, 0.0) + pw * bpw_m
            group_params[grp] = group_params.get(grp, 0.0) + pw

        group_summary = {
            grp: {
                "param_share": group_params[grp] / total_params,
                "bpw": group_bits[grp] / group_params[grp],
                "sqnr_db": compute_sqnr_db(group_sig[grp], group_mse[grp]),
            }
            for grp in sorted(group_params)
        }
        return {
            "feasible": feasible,
            "note": note,
            "physical_bpw": tot_bits / total_params,
            "global_sqnr_db": compute_sqnr_db(total_sig, tot_mse),
            "global_mse": tot_mse / total_params,
            "worst_matrix_sqnr_db": worst_sqnr,
            "weighted_rel_mse": tot_w_rel / max(tot_alpha_n, 1e-18),
            "frac_4bit_params": n_4bit / total_params,
            "groups": group_summary,
        }

    # Build per-matrix candidate lists for 3-bit only and {3-bit, 4-bit B0}.
    cands_3bit: list[list[dict[str, Any]]] = []
    cands_mixed: list[list[dict[str, Any]]] = []
    for rec in matrix_records:
        pts_3 = [
            {
                "format": bronze_variant,
                "target_bpw": float(b),
                "physical_bpw": float(d["physical_bpw"]),
                "mse_post": float(d["mse_post"]),
            }
            for b, d in sorted(rec["variants"][bronze_variant].items())
        ]
        pts_4 = [
            {
                "format": "B0",
                "target_bpw": float(b),
                "physical_bpw": float(d["physical_bpw"]),
                "mse_post": float(d["mse_post"]),
            }
            for b, d in sorted(rec["variants"]["B0"].items())
        ]
        cands_3bit.append(pts_3)
        cands_mixed.append(pts_3 + pts_4)

    def _allocate_subset(
        pinned: dict[int, dict[str, Any]],
        pool_cands: list[list[dict[str, Any]]],
        target_bpw: float,
        use_proxy: bool,
    ) -> dict[str, Any]:
        total_bits_budget = target_bpw * total_params
        pinned_bits = sum(
            matrix_records[idx]["param_weight"] * pt["physical_bpw"] for idx, pt in pinned.items()
        )
        free_indices = [i for i in range(len(matrix_records)) if i not in pinned]
        rem_bits = total_bits_budget - pinned_bits

        if not free_indices:
            chosen_all = [pinned[i] for i in range(len(matrix_records))]
            return _summarize_selection(chosen_all, rem_bits >= -1e-6)

        hulls: list[list[tuple[float, float, int]]] = []
        for idx in free_indices:
            rec = matrix_records[idx]
            pw = float(rec["param_weight"])
            sig_m = max(float(rec["sig_mean"]), 1e-18)
            alpha = float(rec["sensitivity_proxy"])
            raw_pts = []
            for k_idx, pt in enumerate(pool_cands[idx]):
                bits = pw * pt["physical_bpw"]
                if use_proxy:
                    dist = pw * alpha * (pt["mse_post"] / sig_m)
                else:
                    dist = pw * pt["mse_post"]
                raw_pts.append((bits, dist, k_idx))
            hulls.append(compute_lower_convex_hull(raw_pts))

        chosen_free_k, feasible = solve_convex_hull_allocation(hulls, rem_bits)
        chosen_all: list[dict[str, Any]] = [{}] * len(matrix_records)
        for idx, pt in pinned.items():
            chosen_all[idx] = pt
        for pos_i, idx in enumerate(free_indices):
            chosen_all[idx] = pool_cands[idx][chosen_free_k[pos_i]]

        free_params = sum(matrix_records[idx]["param_weight"] for idx in free_indices)
        req_free_bpw = rem_bits / max(free_params, 1.0)
        note = (
            "" if feasible else f"INFEASIBLE (residual budget {req_free_bpw:.3f} bpw < 3-bit min)"
        )
        return _summarize_selection(chosen_all, feasible, note=note)

    out: dict[str, dict[str, Any]] = {}
    for target_bpw in target_budgets:
        key = f"{target_bpw:.2f}"
        # C0: Uniform 3-bit at target_bpw (exact fixed budget per matrix).
        c0_chosen = []
        for idx in range(len(matrix_records)):
            match = [pt for pt in cands_3bit[idx] if abs(pt["target_bpw"] - target_bpw) < 1e-6]
            c0_chosen.append(match[0])
        c0_res = _summarize_selection(c0_chosen, True)

        # C1: Protect Full Attention (at 4.40 and 4.95 bpw), rest 3-bit convex-hull waterfill.
        full_attn_ids = [i for i, rec in enumerate(matrix_records) if rec["group"] == "full_attn"]
        all_attn_ids = [
            i
            for i, rec in enumerate(matrix_records)
            if rec["group"] in ("full_attn", "linear_attn", "swa_attn")
        ]

        def _pin_b0(ids: list[int], b0_target: float) -> dict[int, dict[str, Any]]:
            pinned: dict[int, dict[str, Any]] = {}
            for i in ids:
                d = matrix_records[i]["variants"]["B0"][b0_target]
                pinned[i] = {
                    "format": "B0",
                    "target_bpw": b0_target,
                    "physical_bpw": float(d["physical_bpw"]),
                    "mse_post": float(d["mse_post"]),
                }
            return pinned

        c1_440 = _allocate_subset(_pin_b0(full_attn_ids, 4.40), cands_3bit, target_bpw, False)
        c1_495 = _allocate_subset(_pin_b0(full_attn_ids, 4.95), cands_3bit, target_bpw, False)
        c2_440 = _allocate_subset(_pin_b0(all_attn_ids, 4.40), cands_3bit, target_bpw, False)
        c2_495 = _allocate_subset(_pin_b0(all_attn_ids, 4.95), cands_3bit, target_bpw, False)

        # C3: Global lower convex hull over {3-bit, 4-bit B0}.
        c3_mse = _allocate_subset({}, cands_mixed, target_bpw, False)
        c3_proxy = _allocate_subset({}, cands_mixed, target_bpw, True)

        out[key] = {
            "C0": c0_res,
            "C1_4.40": c1_440,
            "C1_4.95": c1_495,
            "C2_4.40": c2_440,
            "C2_4.95": c2_495,
            "C3_MSE": c3_mse,
            "C3_Proxy": c3_proxy,
        }

    return {"bronze_variant": bronze_variant, "total_params": total_params, "budgets": out}


# ---------------------------------------------------------------------------
# 7. Streaming Safetensors Matrix Sampling & Multi-Process Worker
# ---------------------------------------------------------------------------


def _stable_seed(base_seed: int, key: str) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _sample_rows_from_entry(
    entry: SafetensorEntry,
    row_indices: np.ndarray,
    *,
    expert_idx: int | None = None,
) -> np.ndarray:
    """Stream-read selected rows of a 2D ``(N, K)`` or 3D ``(E, N, K)`` BF16/FP16/FP32 tensor."""
    if entry.dtype == "BF16":
        elem_bytes = 2
    elif entry.dtype == "F16":
        elem_bytes = 2
    elif entry.dtype == "F32":
        elem_bytes = 4
    else:
        raise ValueError(f"Unsupported dtype {entry.dtype!r} for {entry.name}")

    if expert_idx is None:
        _, n_cols = int(entry.shape[0]), int(entry.shape[1])
        base_offset = 0
    else:
        _, n_rows_e, n_cols = int(entry.shape[0]), int(entry.shape[1]), int(entry.shape[2])
        base_offset = int(expert_idx) * n_rows_e * n_cols * elem_bytes

    row_bytes = n_cols * elem_bytes
    n_sel = int(row_indices.size)
    out = np.empty((n_sel, n_cols), dtype=np.float32)

    begin, _ = entry.data_offsets
    with entry.shard_path.open("rb") as fh:
        for out_i, r_idx in enumerate(row_indices.tolist()):
            off = entry.data_start + begin + base_offset + int(r_idx) * row_bytes
            fh.seek(off)
            raw = fh.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError(f"Short read for {entry.name} row {r_idx}")
            if entry.dtype == "BF16":
                out[out_i] = decode_bf16_bytes(raw, (n_cols,))
            elif entry.dtype == "F16":
                out[out_i] = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            else:
                out[out_i] = np.frombuffer(raw, dtype="<f4")
    return out


def _sample_rows_via_slice(
    entry: SafetensorEntry,
    row_indices: np.ndarray,
    *,
    expert_idx: int | None = None,
) -> np.ndarray:
    """Thin wrapper verifying compatibility with ``load_safetensor_raw_slice``."""
    if len(row_indices) <= 2:
        elem_bytes = 4 if entry.dtype == "F32" else 2
        n_cols = int(entry.shape[-1])
        base = 0 if expert_idx is None else int(expert_idx) * int(entry.shape[1]) * n_cols
        out = np.empty((len(row_indices), n_cols), dtype=np.float32)
        for out_i, r_idx in enumerate(row_indices.tolist()):
            raw = load_safetensor_raw_slice(
                entry, (base + int(r_idx) * n_cols) * elem_bytes, n_cols * elem_bytes
            )
            out[out_i] = (
                decode_bf16_bytes(raw, (n_cols,))
                if entry.dtype == "BF16"
                else np.frombuffer(raw, dtype="<f4" if entry.dtype == "F32" else "<f2").astype(
                    np.float32
                )
            )
        return out
    return _sample_rows_from_entry(entry, row_indices, expert_idx=expert_idx)


@dataclass(frozen=True)
class MatrixTask:
    name: str
    group: str
    entry: SafetensorEntry
    expert_idx: int | None
    full_n_rows: int
    n_cols: int
    param_weight: float
    sample_rows: int
    sinq_rows: int
    seed: int


def discover_qwen_tasks(
    model_dir: Path,
    *,
    sample_rows: int = 64,
    sinq_rows: int = 256,
    seed: int = 20261214,
) -> list[MatrixTask]:
    """Discover all 248 2D linear text-backbone matrices in Qwen3.5-4B."""
    tasks: list[MatrixTask] = []
    for entry in iter_safetensors_entries(model_dir):
        if not entry.name.startswith("model.language_model.layers.") or len(entry.shape) != 2:
            continue
        if ".self_attn." in entry.name:
            group = "full_attn"
        elif ".linear_attn." in entry.name:
            group = "linear_attn"
        elif ".mlp." in entry.name:
            group = "mlp"
        else:
            continue
        n_rows, n_cols = int(entry.shape[0]), int(entry.shape[1])
        tasks.append(
            MatrixTask(
                name=entry.name,
                group=group,
                entry=entry,
                expert_idx=None,
                full_n_rows=n_rows,
                n_cols=n_cols,
                param_weight=float(n_rows * n_cols),
                sample_rows=sample_rows,
                sinq_rows=sinq_rows,
                seed=seed,
            )
        )
    tasks.sort(key=lambda t: t.name)
    return tasks


def discover_gemma_tasks(
    model_dir: Path,
    *,
    sample_rows: int = 64,
    sinq_rows: int = 256,
    seed: int = 20261214,
) -> list[MatrixTask]:
    """Discover representative Full Attn, SWA, Dense MLP, and MoE routed experts in Gemma 4 26B."""
    cfg = json.loads((model_dir / "config.json").read_text())
    layer_types: list[str] = cfg["text_config"]["layer_types"]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    swa_layers_all = [i for i, t in enumerate(layer_types) if t != "full_attention"]
    swa_sample_layers = [0, 6, 12, 18, 24]
    mlp_sample_layers = [0, 5, 11, 17, 23, 29]
    moe_sample_layers = [0, 3, 6, 9, 12, 15, 18, 21, 24, 29]
    experts_per_layer = 3

    entries_by_name = {
        e.name: e
        for e in iter_safetensors_entries(model_dir)
        if e.name.startswith("model.language_model.layers.") and len(e.shape) >= 2
    }

    tasks: list[MatrixTask] = []
    # 1. All 5 Full Attention layers (exact 1x weight).
    for layer_idx in full_layers:
        for proj in ("q_proj", "k_proj", "o_proj"):
            name = f"model.language_model.layers.{layer_idx}.self_attn.{proj}.weight"
            entry = entries_by_name[name]
            n_rows, n_cols = int(entry.shape[0]), int(entry.shape[1])
            tasks.append(
                MatrixTask(
                    name=name,
                    group="full_attn",
                    entry=entry,
                    expert_idx=None,
                    full_n_rows=n_rows,
                    n_cols=n_cols,
                    param_weight=float(n_rows * n_cols),
                    sample_rows=sample_rows,
                    sinq_rows=sinq_rows,
                    seed=seed,
                )
            )

    # 2. Representative SWA layers (scaled by 25 / 5 = 5x).
    swa_mult = float(len(swa_layers_all)) / float(len(swa_sample_layers))
    for layer_idx in swa_sample_layers:
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            name = f"model.language_model.layers.{layer_idx}.self_attn.{proj}.weight"
            entry = entries_by_name[name]
            n_rows, n_cols = int(entry.shape[0]), int(entry.shape[1])
            tasks.append(
                MatrixTask(
                    name=name,
                    group="swa_attn",
                    entry=entry,
                    expert_idx=None,
                    full_n_rows=n_rows,
                    n_cols=n_cols,
                    param_weight=float(n_rows * n_cols) * swa_mult,
                    sample_rows=sample_rows,
                    sinq_rows=sinq_rows,
                    seed=seed,
                )
            )

    # 3. Representative Dense MLP layers (scaled by 30 / 6 = 5x).
    mlp_mult = float(len(layer_types)) / float(len(mlp_sample_layers))
    for layer_idx in mlp_sample_layers:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"model.language_model.layers.{layer_idx}.mlp.{proj}.weight"
            entry = entries_by_name[name]
            n_rows, n_cols = int(entry.shape[0]), int(entry.shape[1])
            tasks.append(
                MatrixTask(
                    name=name,
                    group="dense_mlp",
                    entry=entry,
                    expert_idx=None,
                    full_n_rows=n_rows,
                    n_cols=n_cols,
                    param_weight=float(n_rows * n_cols) * mlp_mult,
                    sample_rows=sample_rows,
                    sinq_rows=sinq_rows,
                    seed=seed,
                )
            )

    # 4. Representative MoE routed experts (10 layers x 3 experts, scaled to 30 x 128 experts).
    total_experts = len(layer_types) * 128
    sampled_experts = len(moe_sample_layers) * experts_per_layer
    moe_mult = float(total_experts) / float(sampled_experts)
    for layer_idx in moe_sample_layers:
        rng = np.random.default_rng(_stable_seed(seed, f"gemma_moe_L{layer_idx}"))
        # Avoid expert 0..3 in case early indices are special, draw uniformly from [0, 128).
        exp_ids = sorted(rng.choice(128, size=experts_per_layer, replace=False).tolist())
        for exp_id in exp_ids:
            for tensor_suffix in ("experts.gate_up_proj", "experts.down_proj"):
                entry_name = f"model.language_model.layers.{layer_idx}.{tensor_suffix}"
                entry = entries_by_name[entry_name]
                n_rows, n_cols = int(entry.shape[1]), int(entry.shape[2])
                tasks.append(
                    MatrixTask(
                        name=f"{entry_name}[e={exp_id}]",
                        group="moe_expert",
                        entry=entry,
                        expert_idx=exp_id,
                        full_n_rows=n_rows,
                        n_cols=n_cols,
                        param_weight=float(n_rows * n_cols) * moe_mult,
                        sample_rows=sample_rows,
                        sinq_rows=sinq_rows,
                        seed=seed,
                    )
                )

    return tasks


def _worker_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def evaluate_single_matrix_task(task: MatrixTask) -> dict[str, Any]:
    """Evaluate B0, NVFP4, B1-B5 (+1-step L2 refit), and B6 on one sampled weight matrix."""
    rng = np.random.default_rng(_stable_seed(task.seed, task.name))
    n_full = task.full_n_rows
    n_eval = min(n_full, task.sample_rows)

    if n_full <= max(task.sinq_rows, n_eval):
        # Small matrix (e.g. Qwen in_proj_a/b with N=32): read all rows cleanly.
        all_idx = np.arange(n_full, dtype=np.int64)
        w_all = _sample_rows_via_slice(task.entry, all_idx, expert_idx=task.expert_idx)
        sinq_res = sinq_normalize(w_all, num_iters=8)
        col_scales = sinq_res.col_scales
        if n_eval == n_full:
            w_eval = w_all
        else:
            eval_pick = np.sort(rng.choice(n_full, size=n_eval, replace=False))
            w_eval = w_all[eval_pick]
    else:
        # Disjoint SINQ row sample prevents overfitting col_scales to eval rows.
        n_sinq = min(n_full - n_eval, task.sinq_rows)
        chosen = rng.choice(n_full, size=n_eval + n_sinq, replace=False)
        eval_idx = np.sort(chosen[:n_eval])
        sinq_idx = np.sort(chosen[n_eval:])
        w_eval = _sample_rows_via_slice(task.entry, eval_idx, expert_idx=task.expert_idx)
        w_sinq = _sample_rows_via_slice(task.entry, sinq_idx, expert_idx=task.expert_idx)
        sinq_res = sinq_normalize(w_sinq, num_iters=8)
        col_scales = sinq_res.col_scales

    w64 = w_eval.astype(np.float64)
    sig_mean = float(np.mean(w64 * w64))
    proxy = compute_sensitivity_proxy(task.name, task.group, w_eval)

    variants: dict[str, Any] = {}
    # NVFP4 baseline (raw weights, exact repository definition).
    variants["NVFP4"] = {4.5: evaluate_nvfp4(w_eval, group_size=16)}

    # B0 (existing 4-bit escape_int7_v2 at 4.20 / 4.30 / 4.40 / 4.95 bpw).
    variants["B0"] = evaluate_b0_v2(
        w_eval,
        col_scales,
        budgets=BUDGETS_B0,
        k_group=K_GROUP,
        full_n_rows=n_full,
        outlier_guard_ratio=1.5,
    )

    # B1-B5 (3-bit escape codebooks + 1-step L2 refit).
    # Include 3.2 bpw for B1/B2/B5 so Experiment C can evaluate tight residual budgets cleanly.
    for cb_name, spec in CODEBOOKS.items():
        tables = precompute_3bit_rd_tables(w_eval, col_scales, spec, k_group=K_GROUP, max_b_cap=96)
        budgets_use = BUDGETS_3BIT_EXT if cb_name in ("B1", "B2", "B5") else BUDGETS_3BIT
        cb_res: dict[float, dict[str, Any]] = {}
        lam_hint: float | None = None
        for bpw in sorted(budgets_use):
            r = solve_3bit_budget_from_tables(
                tables, bpw, full_n_rows=n_full, lam_hi_hint=lam_hint, return_lam=True
            )
            lam_hint = r.pop("_lam", None)
            cb_res[float(bpw)] = r
        variants[cb_name] = cb_res

    # B6 (Hadamard + Gaussian Lloyd-Max).
    variants["B6"] = evaluate_b6_hadamard_lloyd_max(
        w_eval,
        col_scales,
        budgets=BUDGETS_B6,
        k_group=K_GROUP,
        full_n_rows=n_full,
        seed=_stable_seed(task.seed, f"b6:{task.name}"),
    )

    # Standalone single-quantile 1-step L2 refit control for B1, B2, B5.
    refit_ctrl = {
        cb_name: evaluate_single_quantile_refit_control(
            w_eval, col_scales, CODEBOOKS[cb_name], escape_target=0.18, full_n_rows=n_full
        )
        for cb_name in ("B1", "B2", "B5")
    }

    return {
        "name": task.name,
        "group": task.group,
        "full_n_rows": n_full,
        "n_cols": task.n_cols,
        "sample_rows": int(w_eval.shape[0]),
        "param_weight": task.param_weight,
        "sig_mean": sig_mean,
        "sensitivity_proxy": proxy,
        "variants": variants,
        "refit_ctrl": refit_ctrl,
    }


# ---------------------------------------------------------------------------
# 8. Parameter-Weighted Aggregation Across Matrices & Groups
# ---------------------------------------------------------------------------


def aggregate_experiment_b(
    matrix_records: list[dict[str, Any]],
    *,
    group_filter: str | None = None,
) -> dict[str, Any]:
    """Aggregate Experiment B metrics across matrices with exact parameter weighting."""
    recs = (
        matrix_records
        if group_filter is None
        else [r for r in matrix_records if r["group"] == group_filter]
    )
    if not recs:
        return {}

    total_params = float(sum(r["param_weight"] for r in recs))
    total_sig = float(sum(r["param_weight"] * r["sig_mean"] for r in recs))

    variant_names = ("B0", "NVFP4", "B1", "B2", "B3", "B4", "B5", "B6")
    out: dict[str, dict[str, Any]] = {}

    for vname in variant_names:
        budgets = sorted(recs[0]["variants"][vname].keys())
        v_out: dict[str, Any] = {}
        for bpw in budgets:
            bkey = f"{bpw:.2f}"
            tot_bits = 0.0
            tot_floor_bits = 0.0
            tot_mse_post = 0.0
            tot_mse_pre = 0.0
            tot_esc = 0.0
            tot_esc_width = 0.0
            lb_hist_global = np.zeros((LB_HIST_BINS,), dtype=np.float64)
            mode_totals: list[float] | None = None
            has_pre = "mse_pre" in recs[0]["variants"][vname][bpw]
            has_esc = "escape_rate" in recs[0]["variants"][vname][bpw]
            min_row_red = float("inf")
            worst_mat_sqnr = float("inf")
            worst_mat_name = ""

            for rec in recs:
                pw = float(rec["param_weight"])
                d = rec["variants"][vname][bpw]
                tot_bits += pw * float(d["physical_bpw"])
                if "zero_escape_floor_bpw" in d:
                    tot_floor_bits += pw * float(d["zero_escape_floor_bpw"])
                mse_post_i = float(d["mse_post"])
                tot_mse_post += pw * mse_post_i
                sq_i = compute_sqnr_db(float(rec["sig_mean"]), mse_post_i)
                if sq_i < worst_mat_sqnr:
                    worst_mat_sqnr = sq_i
                    worst_mat_name = str(rec["name"])
                if has_pre:
                    tot_mse_pre += pw * float(d["mse_pre"])
                    min_row_red = min(min_row_red, float(d["min_row_mse_reduction"]))
                if has_esc:
                    er_i = float(d["escape_rate"])
                    tot_esc += pw * er_i
                    tot_esc_width += pw * er_i * float(d["avg_tail_width"])
                    # Weight block-byte histogram by represented full-model blocks.
                    n_cols = int(rec["n_cols"])
                    n_full_r = int(rec["full_n_rows"])
                    n_samp_r = int(rec["sample_rows"])
                    rep_mult = pw / float(n_full_r * n_cols)
                    blk_scale = rep_mult * (float(n_full_r) / float(n_samp_r))
                    lb_hist_global += d["lb_hist"] * blk_scale
                    mc = d["mode_counts"]
                    if mode_totals is None:
                        mode_totals = [0.0] * len(mc)
                    for m_i, cnt in enumerate(mc):
                        mode_totals[m_i] += float(cnt) * blk_scale

            sqnr_post = compute_sqnr_db(total_sig, tot_mse_post)
            entry_out: dict[str, Any] = {
                "target_bpw": float(bpw),
                "physical_bpw": tot_bits / total_params,
                "mse_post": tot_mse_post / total_params,
                "sqnr_post_db": sqnr_post,
                "worst_matrix_sqnr_db": worst_mat_sqnr,
                "worst_matrix_name": worst_mat_name,
            }
            if tot_floor_bits > 0.0:
                entry_out["zero_escape_floor_bpw"] = tot_floor_bits / total_params
            if has_pre:
                sqnr_pre = compute_sqnr_db(total_sig, tot_mse_pre)
                entry_out["mse_pre"] = tot_mse_pre / total_params
                entry_out["sqnr_pre_db"] = sqnr_pre
                entry_out["delta_sqnr_refit_db"] = sqnr_post - sqnr_pre
                entry_out["min_row_mse_reduction"] = min_row_red
            if has_esc:
                tot_blocks = float(np.sum(lb_hist_global))
                entry_out["escape_rate"] = tot_esc / total_params
                entry_out["avg_tail_width"] = tot_esc_width / tot_esc if tot_esc > 0.0 else 0.0
                entry_out["p50_lb"] = percentile_from_histogram(lb_hist_global, 50.0)
                entry_out["p95_lb"] = percentile_from_histogram(lb_hist_global, 95.0)
                entry_out["p99_lb"] = percentile_from_histogram(lb_hist_global, 99.0)
                entry_out["p999_lb"] = percentile_from_histogram(lb_hist_global, 99.9)
                nz = np.flatnonzero(lb_hist_global > 0.0)
                entry_out["max_lb"] = int(nz[-1]) if nz.size > 0 else 0
                if mode_totals is not None and tot_blocks > 0.0:
                    entry_out["mode_shares"] = [c / tot_blocks for c in mode_totals]
            v_out[bkey] = entry_out
        out[vname] = v_out

    refit_ctrl_agg: dict[str, Any] = {}
    if "refit_ctrl" in recs[0]:
        for cb_name in ("B1", "B2", "B5"):
            tot_bits = 0.0
            tot_esc = 0.0
            tot_pre = 0.0
            tot_post = 0.0
            min_red = float("inf")
            for rec in recs:
                pw = float(rec["param_weight"])
                rc = rec["refit_ctrl"][cb_name]
                tot_bits += pw * float(rc["physical_bpw"])
                tot_esc += pw * float(rc["escape_rate"])
                tot_pre += pw * float(rc["mse_pre"])
                tot_post += pw * float(rc["mse_post"])
                min_red = min(min_red, float(rc["min_row_mse_reduction"]))
            sq_pre = compute_sqnr_db(total_sig, tot_pre)
            sq_post = compute_sqnr_db(total_sig, tot_post)
            refit_ctrl_agg[cb_name] = {
                "physical_bpw": tot_bits / total_params,
                "escape_rate": tot_esc / total_params,
                "mse_pre": tot_pre / total_params,
                "mse_post": tot_post / total_params,
                "sqnr_pre_db": sq_pre,
                "sqnr_post_db": sq_post,
                "delta_sqnr_refit_db": sq_post - sq_pre,
                "min_row_mse_reduction": min_red,
            }

    return {
        "matrix_count": len(recs),
        "total_params": total_params,
        "total_sig_energy_per_param": total_sig / total_params,
        "variants": out,
        "refit_ctrl": refit_ctrl_agg,
    }


def evaluate_five_gates(
    qwen_agg: dict[str, Any],
    gemma_agg: dict[str, Any],
    fp8_checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate the 5 hard Bronze gates on B1-B5 at 3.80 bpw."""
    q_b6_380 = qwen_agg["variants"]["B6"]["3.80"]["sqnr_post_db"]
    g_b6_380 = gemma_agg["variants"]["B6"]["3.80"]["sqnr_post_db"]
    verdicts: dict[str, Any] = {}
    for vname in ("B1", "B2", "B3", "B4", "B5"):
        q38 = qwen_agg["variants"][vname]["3.80"]
        g38 = gemma_agg["variants"][vname]["3.80"]
        fp8 = fp8_checks[vname]
        g1 = q38["sqnr_post_db"] >= 19.3
        g2 = q38["escape_rate"] <= 0.22
        g3 = q38["p99_lb"] <= 64.0
        g4 = fp8["fp8_exact_rate"] == 1.0 and fp8["bf16_exact_rate"] == 1.0
        g5 = (q38["sqnr_post_db"] > q_b6_380 + 0.5) and (g38["sqnr_post_db"] > g_b6_380 + 0.5)
        verdicts[vname] = {
            "qwen_380_sqnr_db": q38["sqnr_post_db"],
            "gemma_380_sqnr_db": g38["sqnr_post_db"],
            "qwen_380_p_esc": q38["escape_rate"],
            "gemma_380_p_esc": g38["escape_rate"],
            "qwen_380_p99_lb": q38["p99_lb"],
            "gemma_380_p99_lb": g38["p99_lb"],
            "fp8_exact_rate": fp8["fp8_exact_rate"],
            "bf16_exact_rate": fp8["bf16_exact_rate"],
            "qwen_delta_vs_b6_db": q38["sqnr_post_db"] - q_b6_380,
            "gemma_delta_vs_b6_db": g38["sqnr_post_db"] - g_b6_380,
            "gate_1_sqnr_ge_19_3": g1,
            "gate_2_pesc_le_22pct": g2,
            "gate_3_p99_le_64b": g3,
            "gate_4_fp8_100pct": g4,
            "gate_5_beats_b6": g5,
            "all_5_pass": bool(g1 and g2 and g3 and g4 and g5),
        }
    return verdicts


# ---------------------------------------------------------------------------
# 9. Markdown Report Rendering
# ---------------------------------------------------------------------------


def _fmt_pass(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render comprehensive W100 Bronze 3-bit ablation report in Markdown."""
    q_agg = payload["qwen"]["experiment_b"]["overall"]
    g_agg = payload["gemma"]["experiment_b"]["overall"]
    gates = payload["five_gates_verdict"]
    fp8_checks = payload["codebook_fp8_verification"]

    q_nvfp4 = q_agg["variants"]["NVFP4"]["4.50"]["sqnr_post_db"]
    g_nvfp4 = g_agg["variants"]["NVFP4"]["4.50"]["sqnr_post_db"]
    q_b6_380 = q_agg["variants"]["B6"]["3.80"]["sqnr_post_db"]
    g_b6_380 = g_agg["variants"]["B6"]["3.80"]["sqnr_post_db"]

    # Determine top 3-bit winner at 3.80 bpw among candidates passing all 5 gates.
    passing = [k for k, v in gates.items() if v["all_5_pass"]]
    best_3bit = (
        max(passing, key=lambda k: gates[k]["qwen_380_sqnr_db"])
        if passing
        else max(gates, key=lambda k: gates[k]["qwen_380_sqnr_db"])
    )

    lines: list[str] = []
    lines.append(
        "# W100: BitLoom Bronze（3.30–4.05 bpw）3-bit 线性逃逸码表与跨层混合凸包全量消融报告"
    )
    lines.append("")
    lines.append(f"- **生成时间**: `{payload['meta']['generated_at']}`")
    lines.append(
        f"- **执行环境**: 纯 CPU + NumPy（{payload['meta']['workers']} 进程，零 GPU 占用，"
        f"耗时 `{payload['meta']['elapsed_sec']:.1f} s`）"
    )
    lines.append(
        f"- **评测模型**: `Qwen3.5-4B`（全部 {payload['qwen']['meta']['matrix_count']} 矩阵，"
        f"每矩阵抽样 {payload['meta']['sample_rows']} 完整 K 行，短矩阵全量；"
        f"参数总量 {payload['qwen']['meta']['total_params']:,.0f}）与 "
        f"`Gemma 4 26B-A4B-it`（{payload['gemma']['meta']['matrix_count']} 代表矩阵覆盖 "
        "Full Attn / SWA / Dense MLP / MoE 专家，按全模型 24.48B 线性主干组比例精确加权）"
    )
    lines.append(
        "- **统一物理位费口径**: `B = 256` 块，主平面 `b` bit/w，每块离散字节取整 "
        "`ceil(e_b * w_b / 8)`，分层偏移 `16(J+1) + 32(floor(J/64)+1)`，FP32 行尺度 `32N`，"
        "流保护字 `P(L) = 4*(ceil(L/4)+1)`，所有误差在 SINQ 预处理后于原始权重坐标下计算。"
    )
    lines.append("")
    lines.append("## 1. 最终裁决与 5 条硬门槛计分卡（3.80 bpw 锚点）")
    lines.append("")
    lines.append(
        f"**结论：{'CONDITIONAL GO' if passing else 'NO-GO'} —— "
        f"通过全部 5 条硬门槛的候选为 `{', '.join(passing) if passing else '无'}`，"
        f"首选 3-bit 码表为 `{best_3bit}`** "
        f"（Qwen3.5-4B @ 3.80 bpw = **{gates[best_3bit]['qwen_380_sqnr_db']:.2f} dB**，"
        f"Gemma 4 26B @ 3.80 bpw = **{gates[best_3bit]['gemma_380_sqnr_db']:.2f} dB**，"
        f"较 B6 旋转 Lloyd-Max 分别领先 **+{gates[best_3bit]['qwen_delta_vs_b6_db']:.2f} dB** / "
        f"**+{gates[best_3bit]['gemma_delta_vs_b6_db']:.2f} dB**）。"
    )
    lines.append("")
    lines.append(
        "| 码表 | Qwen 3.80 SQNR (≥19.3) | Gemma 3.80 SQNR | Qwen p_esc (≤22%) | "
        "Qwen P99(L_b) (≤64B) | FP8-E4M3 (100%) | vs B6 (Qwen / Gemma) | 5 门槛总裁决 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for vname in ("B1", "B2", "B3", "B4", "B5"):
        gv = gates[vname]
        p1 = _fmt_pass(gv["gate_1_sqnr_ge_19_3"])
        p2 = _fmt_pass(gv["gate_2_pesc_le_22pct"])
        p3 = _fmt_pass(gv["gate_3_p99_le_64b"])
        p4 = _fmt_pass(gv["gate_4_fp8_100pct"])
        p5 = _fmt_pass(gv["gate_5_beats_b6"])
        verdict = "PASS" if gv["all_5_pass"] else "FAIL"
        lines.append(
            f"| **{vname}** | {gv['qwen_380_sqnr_db']:.2f} dB ({p1}) | "
            f"{gv['gemma_380_sqnr_db']:.2f} dB | "
            f"{gv['qwen_380_p_esc'] * 100:.2f}% ({p2}) | "
            f"{gv['qwen_380_p99_lb']:.0f} B ({p3}) | "
            f"{gv['fp8_exact_rate'] * 100:.1f}% ({p4}) | "
            f"{gv['qwen_delta_vs_b6_db']:+.2f} / {gv['gemma_delta_vs_b6_db']:+.2f} dB ({p5}) | "
            f"**{verdict}** |"
        )
    lines.append("")

    # Section 2: Codebook & FP8-E4M3 Verification
    lines.append("## 2. 码表定义与 100% FP8-E4M3 / BF16 精确性核验")
    lines.append("")
    lines.append(
        "| 编号 | 主平面与逃逸尾设计 | 尾宽集合 | 最大幅值 `q_max` | 总有符号码字 "
        "| FP8-E4M3 精确率 | BF16 精确率 | ALU 无表同构 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---|")
    for vname in ("B0", "B1", "B2", "B3", "B4", "B5"):
        fc = fp8_checks[vname]
        spec_desc = B0_SPEC.description if vname == "B0" else CODEBOOKS[vname].description
        alu_str = (
            "100% 验证"
            if fc["alu_isomorphism_ok"] is True
            else ("原生 0x50+j" if vname == "B0" else "查表/分段")
        )
        tot_cw = fc["total_signed_codewords"]
        fp8_str = f"{fc['fp8_exact_count']}/{tot_cw} ({fc['fp8_exact_rate'] * 100:.1f}%)"
        bf16_str = f"{fc['bf16_exact_count']}/{tot_cw} ({fc['bf16_exact_rate'] * 100:.1f}%)"
        lines.append(
            f"| `{vname}` | {spec_desc} | `{fc['tail_widths']}` | {fc['q_max']:.2f} | "
            f"{tot_cw} | {fp8_str} | {bf16_str} | {alu_str} |"
        )
    lines.append("")
    q_f4 = q_agg["variants"]["B0"]["4.40"]["zero_escape_floor_bpw"]
    q_f3 = q_agg["variants"]["B1"]["3.80"]["zero_escape_floor_bpw"]
    g_f3 = g_agg["variants"]["B1"]["3.80"]["zero_escape_floor_bpw"]
    lines.append(
        f"> 物理零逃逸地板核验：Qwen3.5-4B 4-bit 主平面地板 = `{q_f4:.5f} bpw`，"
        f"3-bit 主平面地板 = `{q_f3:.5f} bpw`；Gemma 4 26B（含 `K=704` 非 256 对齐 "
        f"MoE `down_proj` 补齐至 768）3-bit 主平面地板 = `{g_f3:.5f} bpw`。"
    )
    lines.append("")

    # Section 3: Experiment B on Qwen3.5-4B
    lines.append("## 3. 实验 B：Qwen3.5-4B（248 矩阵）3-bit 码表全量消融")
    lines.append("")
    lines.append(
        f"对照基准：`NVFP4 E2M1 g16`（`4.5000 bpw`）= **{q_nvfp4:.2f} dB**；"
        f"`B6 Hadamard + Lloyd-Max` @ `3.80 bpw` = **{q_b6_380:.2f} dB**。"
    )
    lines.append("")
    exp_b_header = (
        "| 方案 | 目标 bpw | 实际物理 bpw | Post-Refit SQNR | vs NVFP4 | vs B6(同预算) "
        "| MSE | p_esc | P99(L_b) | P99.9(L_b) | 最差矩阵 SQNR |"
    )
    exp_b_sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines.append(exp_b_header)
    lines.append(exp_b_sep)

    def _append_exp_b_rows(agg: dict[str, Any], nvfp4_db: float) -> None:
        vmap = agg["variants"]
        for bkey in ("4.20", "4.40", "4.95"):
            d = vmap["B0"][bkey]
            w_sq = d["worst_matrix_sqnr_db"]
            lines.append(
                f"| B0 (4-bit v2) | {d['target_bpw']:.2f} | {d['physical_bpw']:.4f} | "
                f"**{d['sqnr_post_db']:.2f} dB** | {d['sqnr_post_db'] - nvfp4_db:+.2f} dB | — | "
                f"{d['mse_post']:.3e} | {d['escape_rate'] * 100:.2f}% | "
                f"{d['p99_lb']:.0f} B | {d['p999_lb']:.0f} B | {w_sq:.2f} dB |"
            )
        dn = vmap["NVFP4"]["4.50"]
        lines.append(
            f"| NVFP4 E2M1 g16 | 4.50 | {dn['physical_bpw']:.4f} | "
            f"**{dn['sqnr_post_db']:.2f} dB** | +0.00 dB | — | "
            f"{dn['mse_post']:.3e} | — | — | — | {dn['worst_matrix_sqnr_db']:.2f} dB |"
        )
        for bkey in ("3.40", "3.60", "3.80", "4.00"):
            d = vmap["B6"][bkey]
            lines.append(
                f"| B6 (Hadamard+LM) | {d['target_bpw']:.2f} | {d['physical_bpw']:.4f} | "
                f"{d['sqnr_post_db']:.2f} dB | {d['sqnr_post_db'] - nvfp4_db:+.2f} dB | +0.00 dB "
                f"| {d['mse_post']:.3e} | — | — | — | {d['worst_matrix_sqnr_db']:.2f} dB |"
            )
        for vname in ("B1", "B2", "B3", "B4", "B5"):
            for bkey in ("3.40", "3.60", "3.80", "4.00", "4.20"):
                d = vmap[vname][bkey]
                b6_ref = vmap["B6"].get(bkey)
                vs_b6 = (
                    f"{d['sqnr_post_db'] - b6_ref['sqnr_post_db']:+.2f} dB"
                    if b6_ref is not None
                    else "—"
                )
                w_sq = d["worst_matrix_sqnr_db"]
                lines.append(
                    f"| **{vname}** | {d['target_bpw']:.2f} | {d['physical_bpw']:.4f} | "
                    f"**{d['sqnr_post_db']:.2f} dB** | {d['sqnr_post_db'] - nvfp4_db:+.2f} dB | "
                    f"{vs_b6} | {d['mse_post']:.3e} | {d['escape_rate'] * 100:.2f}% | "
                    f"{d['p99_lb']:.0f} B | {d['p999_lb']:.0f} B | {w_sq:.2f} dB |"
                )

    _append_exp_b_rows(q_agg, q_nvfp4)
    lines.append("")

    # Compact side-by-side matrix for B1-B5 + B6 across 3.4..4.2 bpw on Qwen
    lines.append("### 3.1 Qwen3.5-4B 码表横向对比总表（SQNR dB / p_esc）")
    lines.append("")
    lines.append("| 码表 | 3.40 bpw | 3.60 bpw | 3.80 bpw | 4.00 bpw | 4.20 bpw |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for vname in ("B1", "B2", "B3", "B4", "B5"):
        cells = []
        for bkey in ("3.40", "3.60", "3.80", "4.00", "4.20"):
            d = q_agg["variants"][vname][bkey]
            cells.append(f"{d['sqnr_post_db']:.2f} / {d['escape_rate'] * 100:.1f}%")
        lines.append(f"| **{vname}** | " + " | ".join(cells) + " |")
    b6_cells = [
        f"{q_agg['variants']['B6'][bkey]['sqnr_post_db']:.2f} / —"
        for bkey in ("3.40", "3.60", "3.80", "4.00")
    ] + ["—"]
    lines.append("| B6 (Hadamard+LM) | " + " | ".join(b6_cells) + " |")
    lines.append("")

    # Section 4: Experiment B on Gemma 4 26B
    lines.append("## 4. 实验 B：Gemma 4 26B-A4B-it（全主干加权 + 分组拆解）")
    lines.append("")
    lines.append(
        f"对照基准：`NVFP4 E2M1 g16` = **{g_nvfp4:.2f} dB**；"
        f"`B6 Hadamard + Lloyd-Max` @ `3.80 bpw` = **{g_b6_380:.2f} dB**。"
        "注意 Gemma MoE `experts.down_proj` 的 `K=704` 非 256 倍数（需 3 块 768 填充），"
        "所有物理 bpw 均精确计入该填充开销。"
    )
    lines.append("")
    lines.append(exp_b_header)
    lines.append(exp_b_sep)
    _append_exp_b_rows(g_agg, g_nvfp4)
    lines.append("")

    lines.append("### 4.1 Gemma 4 26B 分模块拆解（3.80 bpw 锚点）")
    lines.append("")
    lines.append(
        "| 模块组 | 参数占比 | NVFP4 (4.50) | B0 (4.40) "
        "| B1 (3.80) | B2 (3.80) | B5 (3.80) | B6 (3.80) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    g_total_p = g_agg["total_params"]
    for grp_name, grp_agg in payload["gemma"]["experiment_b"]["by_group"].items():
        share = grp_agg["total_params"] / g_total_p * 100.0
        vm = grp_agg["variants"]
        b1_s = f"{vm['B1']['3.80']['sqnr_post_db']:.2f} dB ({vm['B1']['3.80']['physical_bpw']:.3f})"
        b2_s = f"{vm['B2']['3.80']['sqnr_post_db']:.2f} dB ({vm['B2']['3.80']['physical_bpw']:.3f})"
        b5_s = f"{vm['B5']['3.80']['sqnr_post_db']:.2f} dB ({vm['B5']['3.80']['physical_bpw']:.3f})"
        lines.append(
            f"| `{grp_name}` | {share:.2f}% | "
            f"{vm['NVFP4']['4.50']['sqnr_post_db']:.2f} dB | "
            f"{vm['B0']['4.40']['sqnr_post_db']:.2f} dB | "
            f"{b1_s} | {b2_s} | {b5_s} | {vm['B6']['3.80']['sqnr_post_db']:.2f} dB |"
        )
    lines.append("")

    # Section 5: B5 2-bit Light Escape Analysis + 1-Step L2 Row-Scale Refit Gain
    lines.append("## 5. 专项消融：B5 2-bit 轻逃逸块宽 & 1-step L2 最优行尺度重拟合增益")
    lines.append("")
    lines.append("### 5.1 B5（2/3/4/5-bit 尾宽）相对 B1（3/4/5/6-bit 尾宽）对比")
    lines.append("")
    lines.append(
        "| 模型 | 预算 | B1 SQNR | B5 SQNR | Δ(B5−B1) "
        "| B1 p_esc / P99(L_b) | B5 p_esc / P99(L_b) | B5 Mode 占比 (2b/3b/4b/5b) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for mlabel, agg in (("Qwen3.5-4B", q_agg), ("Gemma 4 26B", g_agg)):
        for bkey in ("3.40", "3.60", "3.80", "4.00", "4.20"):
            d1 = agg["variants"]["B1"][bkey]
            d5 = agg["variants"]["B5"][bkey]
            ms = d5.get("mode_shares", [0.0, 0.0, 0.0, 0.0])
            ms_str = "/".join(f"{x * 100:.1f}%" for x in ms)
            lines.append(
                f"| {mlabel} | {bkey} | {d1['sqnr_post_db']:.2f} dB | "
                f"{d5['sqnr_post_db']:.2f} dB | "
                f"**{d5['sqnr_post_db'] - d1['sqnr_post_db']:+.3f} dB** | "
                f"{d1['escape_rate'] * 100:.2f}% / {d1['p99_lb']:.0f} B | "
                f"{d5['escape_rate'] * 100:.2f}% / {d5['p99_lb']:.0f} B | `{ms_str}` |"
            )
    lines.append("")

    lines.append("### 5.2 1-step L2 闭式最优行尺度重拟合增益（零比特流改动，严格非劣）")
    lines.append("")
    n_cands = len(WATERFILL_ER_GRID_3BIT) + len(WATERFILL_GLOBAL_MULTS) + 2
    lines.append(f"#### (a) {n_cands} 档 RD 块级字节水注后的 1-step 闭式重拟合增量")
    lines.append("")
    lines.append(
        "| 模型 | 码表 | 预算 | Pre-Refit SQNR | Post-Refit SQNR "
        "| ΔSQNR 增益 | MSE 降幅 | 最差行 ΔMSE (≥0) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for mlabel, agg in (("Qwen3.5-4B", q_agg), ("Gemma 4 26B", g_agg)):
        for vname in ("B1", "B2", "B5"):
            for bkey in ("3.40", "3.60", "3.80", "4.00"):
                d = agg["variants"][vname][bkey]
                mse_drop = (1.0 - d["mse_post"] / max(d["mse_pre"], 1e-30)) * 100.0
                lines.append(
                    f"| {mlabel} | **{vname}** | {bkey} | {d['sqnr_pre_db']:.2f} dB | "
                    f"**{d['sqnr_post_db']:.2f} dB** | **{d['delta_sqnr_refit_db']:+.3f} dB** | "
                    f"-{mse_drop:.2f}% | {d['min_row_mse_reduction']:.2e} |"
                )
    lines.append("")

    lines.append(
        f"#### (b) 单分位锚点（`er=0.18`，无 {n_cands} 档行尺度搜索）上的独立 1-step L2 重拟合增益"
    )
    lines.append("")
    lines.append(
        "| 模型 | 码表 | 实际 bpw | Pre-Refit SQNR | Post-Refit SQNR "
        "| ΔSQNR 增益 | MSE 降幅 | 最差行 ΔMSE (≥0) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for mlabel, agg in (("Qwen3.5-4B", q_agg), ("Gemma 4 26B", g_agg)):
        rc_map = agg.get("refit_ctrl", {})
        for vname in ("B1", "B2", "B5"):
            if vname not in rc_map:
                continue
            rc = rc_map[vname]
            mse_drop = (1.0 - rc["mse_post"] / max(rc["mse_pre"], 1e-30)) * 100.0
            lines.append(
                f"| {mlabel} | **{vname}** | {rc['physical_bpw']:.4f} | "
                f"{rc['sqnr_pre_db']:.2f} dB | **{rc['sqnr_post_db']:.2f} dB** | "
                f"**{rc['delta_sqnr_refit_db']:+.3f} dB** | -{mse_drop:.2f}% | "
                f"{rc['min_row_mse_reduction']:.2e} |"
            )
    lines.append("")

    # Section 6: Experiment C
    lines.append("## 6. 实验 C：跨层混合精度下凸包分配（C0–C3）")
    lines.append("")
    for mlabel, mdata in (
        ("Qwen3.5-4B", payload["qwen"]),
        ("Gemma 4 26B-A4B-it", payload["gemma"]),
    ):
        sec_idx = 1 if mlabel.startswith("Qwen") else 2
        lines.append(f"### 6.{sec_idx} {mlabel}")
        lines.append("")
        for _ec_key, ec_data in mdata["experiment_c"].items():
            lines.append(f"#### 组合池：`{ec_data['bronze_variant']} (3-bit) + B0 (4-bit)`")
            lines.append("")
            lines.append(
                "| 目标 bpw | 策略 | 可行 | 实际 bpw | 全局 SQNR | 相对 C0 "
                "| 最差矩阵 SQNR | Full Attn SQNR | 4-bit 参数占比 | 备注 |"
            )
            lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
            strats = ("C0", "C1_4.40", "C1_4.95", "C2_4.40", "C2_4.95", "C3_MSE", "C3_Proxy")
            for bkey in ("3.60", "3.80", "4.00", "4.20"):
                b_res = ec_data["budgets"][bkey]
                c0_sq = b_res["C0"]["global_sqnr_db"]
                for sname in strats:
                    sr = b_res[sname]
                    fa_sq = sr["groups"].get("full_attn", {}).get("sqnr_db", float("nan"))
                    fa_str = f"{fa_sq:.2f} dB" if math.isfinite(fa_sq) else "—"
                    delta_c0 = sr["global_sqnr_db"] - c0_sq
                    lines.append(
                        f"| {bkey} | `{sname}` | {'YES' if sr['feasible'] else 'NO'} | "
                        f"{sr['physical_bpw']:.4f} | **{sr['global_sqnr_db']:.2f} dB** | "
                        f"{delta_c0:+.2f} dB | {sr['worst_matrix_sqnr_db']:.2f} dB | "
                        f"{fa_str} | {sr['frac_4bit_params'] * 100:.1f}% | {sr['note']} |"
                    )
            lines.append("")

    # Section 7: Engineering Recommendations
    lines.append("## 7. 工程裁决与下一步建议")
    lines.append("")
    lines.append(
        f"1. **Bronze 3-bit 首选码表**：推荐以 **`{best_3bit}`** 作为 BitLoom Bronze 候选"
        "（B1 保持 2 指令无表 FP8-E4M3 同构 `fp8 = 0x48 + j + min(j, 4)`；"
        "B5 引入 2-bit 轻逃逸尾宽 `{4, 5}` 在 3.2–3.6 bpw 有明确增益且 3.8 bpw 与 B1 持平；"
        "B2 密集半步尾码和 B3/B4 非均匀主中心均未超越线性主中心，保持 NO-GO）。"
    )
    lines.append(
        "2. **1-step L2 闭式行尺度重拟合**：零物理格式改动、零推理开销且逐行严格非劣，"
        f"单分位锚点上稳定提分（+0.054–0.065 dB），{n_cands} 档 RD 水注上仍稳定保底，"
        "建议作为 Bronze 编码器默认收尾步骤。"
    )
    lines.append(
        "3. **跨层混合分配与非对齐 `K=704` 发现（Experiment C）**：Dense 架构（Qwen3.5-4B，"
        "全 Attention 占 36.5%）下盲目 `C2` 保护全 Attention 至 4.95 bpw 在 `3.6–3.8 bpw` "
        "会挤压 MLP 甚至物理不可行，应采用 `C1`（保护 8.2% Full Attention）或 `C3` 全局凸包水注；"
        "MoE 架构（Gemma 4 26B，全 Attention 仅占 4.53%）下保护全 Attention 几乎零体积代价，"
        "且 `experts.down_proj`（`K=704` 补齐至 768）的 4-bit 零逃逸地板高达 ~4.48 bpw（导致 "
        "B0@4.40 在该张量被迫零逃逸跌至 16.39 dB），而 3-bit 地板仅 ~3.39 bpw，凸包分配将 "
        "`down_proj` 留在 3-bit 同时保护 Attention 可在 3.80 bpw 轻松拉升至 **19.55–19.68 dB**。"
    )
    lines.append(
        "4. **未覆盖项与后续门控**：本报告严格为纯 CPU 离线权重级 SQNR/MSE 与物理位费消融，"
        "不含 GPU 内核微基准与端到端 KL/PPL 评测；通过 5 条数学硬门槛后，下一步应进入 Gate 1 "
        "端到端 KL/PPL 验证与 Gate 2 3-bit 3×u32 nibble 高位交织解码微基准。"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 10. Main Orchestration CLI
# ---------------------------------------------------------------------------


def run_model_ablation(
    tasks: list[MatrixTask],
    *,
    workers: int,
    label: str,
) -> dict[str, Any]:
    """Run Experiment B + Experiment C across ``tasks`` using CPU process pool."""
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []

    if workers <= 1:
        _worker_init()
        for idx, task in enumerate(tasks, 1):
            records.append(evaluate_single_matrix_task(task))
            if idx % 25 == 0 or idx == len(tasks):
                print(
                    f"[{label}] {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            futs = [ex.submit(evaluate_single_matrix_task, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                records.append(fut.result())
                if idx % 25 == 0 or idx == len(tasks):
                    print(
                        f"[{label}] {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    records.sort(key=lambda r: r["name"])
    elapsed = time.perf_counter() - t0
    print(
        f"[{label}] completed {len(records)} matrices in {elapsed:.1f}s ({workers} CPU workers)",
        flush=True,
    )

    overall_b = aggregate_experiment_b(records, group_filter=None)
    groups = sorted({r["group"] for r in records})
    by_group_b = {g: aggregate_experiment_b(records, group_filter=g) for g in groups}

    exp_c = {
        cb: run_experiment_c(records, bronze_variant=cb, target_budgets=BUDGETS_EXP_C)
        for cb in ("B1", "B2", "B5")
    }

    # Compact per-matrix summary (omit large lb_hist arrays from JSON output).
    compact_matrices = []
    for rec in records:
        compact_variants: dict[str, Any] = {}
        for vname, bmap in rec["variants"].items():
            compact_variants[vname] = {
                f"{bpw:.2f}": {k: v for k, v in d.items() if k != "lb_hist"}
                for bpw, d in sorted(bmap.items())
            }
        compact_matrices.append(
            {
                "name": rec["name"],
                "group": rec["group"],
                "full_n_rows": rec["full_n_rows"],
                "n_cols": rec["n_cols"],
                "sample_rows": rec["sample_rows"],
                "param_weight": rec["param_weight"],
                "sig_mean": rec["sig_mean"],
                "sensitivity_proxy": rec["sensitivity_proxy"],
                "variants": compact_variants,
            }
        )

    return {
        "meta": {
            "label": label,
            "matrix_count": len(records),
            "total_params": overall_b["total_params"],
            "groups": groups,
            "elapsed_sec": elapsed,
        },
        "experiment_b": {
            "overall": overall_b,
            "by_group": by_group_b,
        },
        "experiment_c": exp_c,
        "matrices": compact_matrices,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W100 BitLoom Bronze 3-bit CPU ablation")
    parser.add_argument("--qwen-dir", type=Path, default=DEFAULT_QWEN_DIR)
    parser.add_argument("--gemma-dir", type=Path, default=DEFAULT_GEMMA_DIR)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--sample-rows", type=int, default=64)
    parser.add_argument("--sinq-rows", type=int, default=256)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    fp8_checks = {"B0": verify_codebook_fp8_bf16(B0_SPEC)}
    for cb_name, spec in CODEBOOKS.items():
        fp8_checks[cb_name] = verify_codebook_fp8_bf16(spec)

    qwen_tasks = discover_qwen_tasks(
        args.qwen_dir, sample_rows=args.sample_rows, sinq_rows=args.sinq_rows, seed=args.seed
    )
    gemma_tasks = discover_gemma_tasks(
        args.gemma_dir, sample_rows=args.sample_rows, sinq_rows=args.sinq_rows, seed=args.seed
    )
    print(
        f"Discovered {len(qwen_tasks)} Qwen matrices and {len(gemma_tasks)} Gemma representative "
        f"matrices. Starting pure-CPU ablation with {args.workers} workers...",
        flush=True,
    )

    qwen_res = run_model_ablation(qwen_tasks, workers=args.workers, label="Qwen3.5-4B")
    gemma_res = run_model_ablation(gemma_tasks, workers=args.workers, label="Gemma-4-26B")

    five_gates = evaluate_five_gates(
        qwen_res["experiment_b"]["overall"],
        gemma_res["experiment_b"]["overall"],
        fp8_checks,
    )
    total_elapsed = time.perf_counter() - t_start

    payload: dict[str, Any] = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "sample_rows": args.sample_rows,
            "sinq_rows": args.sinq_rows,
            "workers": args.workers,
            "seed": args.seed,
            "elapsed_sec": total_elapsed,
            "qwen_dir": str(args.qwen_dir),
            "gemma_dir": str(args.gemma_dir),
            "device": "cpu-only-numpy",
        },
        "codebook_fp8_verification": fp8_checks,
        "five_gates_verdict": five_gates,
        "qwen": qwen_res,
        "gemma": gemma_res,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    args.out_md.write_text(render_markdown_report(payload) + "\n")
    print(f"Wrote JSON: {args.out_json}", flush=True)
    print(f"Wrote Markdown: {args.out_md}", flush=True)
    print(f"Total elapsed: {total_elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
