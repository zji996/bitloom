"""Pure-CPU unit tests for W100 BitLoom Bronze 3-bit codebook & mixed-precision ablation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_BENCH_DIR = str(_REPO_ROOT / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import ablate_bronze_3bit as bronze  # noqa: E402
from bitloom_core.format_v2 import padded_varstream_byte_len  # noqa: E402
from bitloom_packer.encoders.rd_waterfill import (  # noqa: E402
    compute_escape_v2_physical_stats_numpy,
)
from bitloom_packer.transforms.sinq import sinq_normalize  # noqa: E402


def _make_synthetic_matrix(
    n_rows: int = 32,
    n_cols: int = 512,
    *,
    seed: int = 42,
    scale: float = 0.03,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.laplace(0.0, scale, size=(n_rows, n_cols)).astype(np.float32)
    row_mult = rng.lognormal(0.0, 0.35, size=(n_rows, 1)).astype(np.float32)
    col_mult = rng.lognormal(0.0, 0.35, size=(1, n_cols)).astype(np.float32)
    return (w * row_mult * col_mult).astype(np.float32)


def test_all_codebooks_100pct_fp8_e4m3_and_bf16_exact() -> None:
    """Every signed codeword in B0 and B1-B5 must round-trip 100% exactly in FP8-E4M3 & BF16."""
    for spec in (bronze.B0_SPEC, *bronze.CODEBOOKS.values()):
        res = bronze.verify_codebook_fp8_bf16(spec)
        assert res["fp8_exact_rate"] == 1.0, f"{spec.name} FP8 mismatches: {res['fp8_mismatches']}"
        assert res["bf16_exact_rate"] == 1.0, (
            f"{spec.name} BF16 mismatches: {res['bf16_mismatches']}"
        )
        assert res["fp8_mismatches"] == []
        assert res["bf16_mismatches"] == []
        if spec.name in ("B1", "B2"):
            assert res["alu_isomorphism_ok"] is True


def test_physical_bpw_formula_exact_parity_with_v2_and_non_aligned_k() -> None:
    """Physical bit-cost accounting must match format_v2 bit-for-bit and handle K=704."""
    rng = np.random.default_rng(7)
    for shape in ((32, 512), (48, 704), (64, 2560)):
        n_rows, n_cols = shape
        # Build random quantized matrix in v2 range [-30, 30].
        q = rng.integers(-24, 25, size=shape, dtype=np.int32)
        v2_ref = compute_escape_v2_physical_stats_numpy(q, k_group=256)
        ours = bronze.compute_block_physical_stats(
            q.astype(np.float64), bronze.B0_SPEC, k_group=256
        )
        assert ours["total_bytes"] == v2_ref["total_bytes"]
        assert ours["logical_escape_bytes"] == v2_ref["logical_escape_bytes"]
        assert ours["padded_escape_bytes"] == v2_ref["padded_escape_bytes"]
        assert abs(ours["physical_bpw"] - v2_ref["physical_bpw"]) < 1e-12
        assert tuple(ours["mode_counts"]) == tuple(v2_ref["mode_counts"])

        # Independent closed-form verification of 3-bit formula R_3 for arbitrary L.
        logical_l = 137
        j_blocks = n_rows * math.ceil(n_cols / 256)
        expected_bits = (
            3 * 256 * j_blocks
            + 16 * (j_blocks + 1)
            + 32 * (j_blocks // 64 + 1)
            + 32 * n_rows
            + 8 * padded_varstream_byte_len(logical_l)
        )
        phys3 = bronze.compute_physical_bpw_from_logical_bytes(
            n_rows, n_cols, logical_l, main_bits=3, k_group=256
        )
        assert abs(phys3["physical_bpw"] - expected_bits / (n_rows * n_cols)) < 1e-12

        # Verify target_escape_bytes_from_bpw never exceeds target_bpw.
        for target in (3.4, 3.8, 4.0):
            budget_l = bronze.target_escape_bytes_from_bpw(
                n_rows, n_cols, target, main_bits=3, k_group=256
            )
            achieved = bronze.compute_physical_bpw_from_logical_bytes(
                n_rows, n_cols, budget_l, main_bits=3, k_group=256
            )
            if budget_l > 0:
                assert achieved["physical_bpw"] <= target + 1e-9


def test_3bit_codebooks_b1_to_b5_and_1step_refit_strict_non_inferiority() -> None:
    """B1-B5 solver must hit physical budgets monotonically and keep 1-step L2 non-inferior."""
    w = _make_synthetic_matrix(n_rows=32, n_cols=704, seed=101)  # non-256-aligned K=704
    sinq_res = sinq_normalize(w, num_iters=8)

    for cb_name, spec in bronze.CODEBOOKS.items():
        tables = bronze.precompute_3bit_rd_tables(w, sinq_res.col_scales, spec, k_group=256)
        prev_sqnr = -float("inf")
        for target_bpw in (3.4, 3.6, 3.8, 4.0, 4.2):
            res = bronze.solve_3bit_budget_from_tables(tables, target_bpw)
            assert res["physical_bpw"] <= target_bpw + 0.015, (
                f"{cb_name}@{target_bpw} overshot: {res['physical_bpw']}"
            )
            assert res["sqnr_post_db"] >= res["sqnr_pre_db"] - 1e-9
            assert res["min_row_mse_reduction"] >= -1e-12
            assert res["sqnr_post_db"] >= prev_sqnr - 0.05
            assert 0.0 <= res["escape_rate"] <= 1.0
            assert 0.0 <= res["p99_lb"] <= res["p999_lb"] <= res["max_lb"]
            prev_sqnr = res["sqnr_post_db"]

            # B5 at low/mid budgets should actively utilize 2-bit light-escape blocks.
            if cb_name == "B5" and target_bpw == 3.6:
                assert res["mode_counts"][0] > 0


def test_b6_hadamard_and_gaussian_lloyd_max_accuracy() -> None:
    """Verify Sylvester Hadamard orthonormality, Gaussian Lloyd-Max SQNR, and B6 monotonicity."""
    h = bronze.hadamard_matrix_norm(256)
    err_ortho = float(np.max(np.abs(h @ h.T - np.eye(256))))
    assert err_ortho < 1e-12

    _, sqnr3 = bronze.gaussian_lloyd_max_codebook(3)
    _, sqnr4 = bronze.gaussian_lloyd_max_codebook(4)
    assert abs(sqnr3 - 14.616) < 0.02
    assert abs(sqnr4 - 20.222) < 0.02

    w = _make_synthetic_matrix(n_rows=32, n_cols=512, seed=202)
    sinq_res = sinq_normalize(w, num_iters=8)
    b6 = bronze.evaluate_b6_hadamard_lloyd_max(
        w, sinq_res.col_scales, budgets=(3.4, 3.6, 3.8, 4.0), seed=99
    )
    sqnrs = [b6[b]["sqnr_post_db"] for b in (3.4, 3.6, 3.8, 4.0)]
    assert sqnrs[0] < sqnrs[1] < sqnrs[2] < sqnrs[3]
    for b in (3.4, 3.6, 3.8, 4.0):
        assert b6[b]["physical_bpw"] <= b + 0.03


def test_experiment_c_lower_convex_hull_and_mixed_precision_allocation() -> None:
    """Lower convex hull & C0-C3 solver must beat uniform C0 and detect infeasible C2."""
    # 1. Exact lower convex hull unit test (interior non-convex point and dominated point removed).
    pts = [
        (3.4, 10.0, 0),
        (3.6, 8.5, 1),  # above chord between (3.4, 10.0) and (3.8, 6.0) -> non-convex!
        (3.7, 9.0, 2),  # dominated by (3.6, 8.5)
        (3.8, 6.0, 3),
        (4.2, 4.0, 4),
        (4.95, 2.0, 5),
    ]
    hull = bronze.compute_lower_convex_hull(pts)
    hull_ids = [p[2] for p in hull]
    assert hull_ids == [0, 3, 4, 5]

    # 2. End-to-end synthetic Experiment C with heterogeneous matrix variance & groups.
    specs = [
        ("layer0.self_attn.q_proj", "full_attn", 0.08, 1000.0, 11),
        ("layer0.linear_attn.qkv", "linear_attn", 0.05, 3000.0, 22),
        ("layer0.mlp.gate_proj", "mlp", 0.02, 4000.0, 33),
        ("layer0.mlp.down_proj", "mlp", 0.015, 2000.0, 44),
    ]
    records = []
    for name, group, scale, param_w, seed in specs:
        w = _make_synthetic_matrix(n_rows=24, n_cols=512, seed=seed, scale=scale)
        sinq_res = sinq_normalize(w, num_iters=8)
        t_b1 = bronze.precompute_3bit_rd_tables(w, sinq_res.col_scales, bronze.CODEBOOKS["B1"])
        b1_map = {
            b: bronze.solve_3bit_budget_from_tables(t_b1, b) for b in (3.2, 3.4, 3.6, 3.8, 4.0, 4.2)
        }
        b0_map = bronze.evaluate_b0_v2(w, sinq_res.col_scales, budgets=(4.20, 4.40, 4.95))
        records.append(
            {
                "name": name,
                "group": group,
                "full_n_rows": 24,
                "n_cols": 512,
                "sample_rows": 24,
                "param_weight": param_w,
                "sig_mean": float(np.mean(w.astype(np.float64) ** 2)),
                "sensitivity_proxy": bronze.compute_sensitivity_proxy(name, group, w),
                "variants": {"B1": b1_map, "B0": b0_map},
            }
        )

    exp_c = bronze.run_experiment_c(records, bronze_variant="B1", target_budgets=(3.6, 3.8, 4.0))
    for bkey in ("3.60", "3.80", "4.00"):
        b_res = exp_c["budgets"][bkey]
        assert b_res["C0"]["feasible"] is True
        assert b_res["C3_MSE"]["feasible"] is True
        assert b_res["C3_Proxy"]["feasible"] is True
        assert b_res["C3_MSE"]["physical_bpw"] <= float(bkey) + 1e-4
        assert b_res["C3_Proxy"]["physical_bpw"] <= float(bkey) + 1e-4
        # Global MSE-optimal convex hull must be >= uniform C0 SQNR.
        assert b_res["C3_MSE"]["global_sqnr_db"] >= b_res["C0"]["global_sqnr_db"] - 1e-6

    # At 3.60 bpw, pinning 40% Attention (1000+3000)/10000 to 4.95 leaves (3.6 - 0.4*4.95)/0.6
    # = 2.70 bpw for MLP, which is below the 3-bit floor -> C2_4.95 MUST be marked infeasible!
    assert exp_c["budgets"]["3.60"]["C2_4.95"]["feasible"] is False
    assert "INFEASIBLE" in exp_c["budgets"]["3.60"]["C2_4.95"]["note"]


def test_single_quantile_1step_refit_control_strictly_non_inferior() -> None:
    """Standalone 1-step L2 row-scale refit control must improve or preserve SQNR."""
    w = _make_synthetic_matrix(n_rows=32, n_cols=512, seed=303)
    sinq_res = sinq_normalize(w, num_iters=8)
    for cb_name in ("B1", "B2", "B5"):
        res = bronze.evaluate_single_quantile_refit_control(
            w, sinq_res.col_scales, bronze.CODEBOOKS[cb_name], escape_target=0.18
        )
        assert res["sqnr_post_db"] >= res["sqnr_pre_db"] - 1e-9
        assert res["delta_sqnr_refit_db"] >= -1e-9
        assert res["min_row_mse_reduction"] >= -1e-12
        assert 3.0 < res["physical_bpw"] < 4.5
