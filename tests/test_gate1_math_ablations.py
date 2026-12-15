"""Pure-CPU unit tests for Gate 1 mathematical ablations."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_SCRIPTS_DIR = str(_REPO_ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import bench_gate1_math_ablations as g1  # noqa: E402
import check_sanitization as sanitizer  # noqa: E402
from bitloom_core.bitmap import bf16_u16_to_float, float_to_bf16_u16  # noqa: E402
from bitloom_core.bitmap_fp8 import (  # noqa: E402
    float_to_fp8_e4m3_u8,
    fp8_e4m3_u8_to_bf16_u16,
    fp8_e4m3_u8_to_float,
)
from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402


def test_g1d_esc6_lut_free_isomorphism_exhaustive_64_of_64() -> None:
    """Every esc6 index u in [0..63] must match BF16 & FP8-E4M3 bit-for-bit with zero LUT."""
    res = g1.verify_esc6_lut_free_isomorphism()
    assert res["total_codes"] == 64
    assert res["bf16_exact_matches"] == 64
    assert res["fp8_exact_matches"] == 64
    assert res["fp8_to_bf16_exact_matches"] == 64
    assert res["all_64_exact"] is True
    assert res["mismatches"] == []

    # Independent bit-level check for all 64 indices
    for u in range(64):
        neg = (u >> 5) ^ 1
        j = (u & 31) ^ ((-neg) & 31)
        fp8 = (neg << 7) | (0x50 + j)
        bf16 = (neg << 15) | (0x4100 + (j << 4))
        expected = int(ESCAPE_INT7_LUT6[u])
        assert bf16 == float_to_bf16_u16(float(expected))
        assert bf16_u16_to_float(bf16) == float(expected)
        assert fp8 == float_to_fp8_e4m3_u8(float(expected))
        assert fp8_e4m3_u8_to_float(fp8) == float(expected)
        assert fp8_e4m3_u8_to_bf16_u16(fp8) == bf16


def test_g1a_closed_form_row_scale_strict_non_inferiority() -> None:
    """Closed-form s_i* must satisfy D(s*) <= D(s_0) on every row."""
    rng = np.random.default_rng(42)
    w = rng.laplace(0.0, 0.03, size=(64, 512)).astype(np.float32)
    # Include an all-zero row to test denominator guard
    w[0, :] = 0.0
    # Inject heterogeneous row/col scales
    row_mult = rng.lognormal(0.0, 0.5, size=(64, 1)).astype(np.float32)
    row_mult[0, 0] = 1.0
    col_mult = rng.lognormal(0.0, 0.4, size=(1, 512)).astype(np.float32)
    w = (w * row_mult * col_mult).astype(np.float32)

    ab = g1.run_group_a_b_on_matrix(w, escape_target=0.18)
    assert ab["group_b"]["strict_non_inferior"] is True
    assert ab["group_b"]["min_row_mse_reduction"] >= -1e-12
    assert ab["group_b"]["sqnr_db"] >= ab["group_a"]["sqnr_db"]
    # Identical codewords -> identical ER & physical bpw (zero format change)
    assert ab["group_b"]["num_escapes"] == ab["group_a"]["num_escapes"]
    assert ab["group_b"]["physical_bpw"] == ab["group_a"]["physical_bpw"]

    # Entropy identity: H(Q) == H(M) + p * H(T | E)
    met_a = ab["group_a"]
    rhs = met_a["h_main_bits"] + met_a["actual_er"] * met_a["h_tail_given_esc_bits"]
    assert abs(met_a["h_codeword_bits"] - rhs) < 5e-4

    # Weighted non-inferiority under arbitrary positive RMSNorm gain weights a_j = gamma_j^2
    st = ab["state"]
    gamma = rng.uniform(0.3, 2.2, size=(512,)).astype(np.float32)
    w_col = gamma.astype(np.float64) ** 2
    s_opt_w, min_red_w = g1.closed_form_row_scales(
        w, st["q_a"], st["col_scales"], st["s_a"], weights_col=w_col
    )
    assert min_red_w >= -1e-12
    recon_a = (st["q_a"].astype(np.float32) * st["s_a"][:, None]) * st["col_scales"][None, :]
    recon_w = (st["q_a"].astype(np.float32) * s_opt_w[:, None]) * st["col_scales"][None, :]
    assert g1._sqnr_db(w, recon_w, weights_col=w_col) >= g1._sqnr_db(w, recon_a, weights_col=w_col)


def test_g1b_waterfilling_strictly_beats_uniform_truncation() -> None:
    """Delta-D water-filling (Group C & C-convex) must outperform uniform per-row t=0.18 at <= E."""
    rng = np.random.default_rng(123)
    # Construct strongly heterogeneous row variances so uniform per-row t=0.18 is suboptimal
    row_scales = np.concatenate(
        [np.full(32, 0.005, dtype=np.float32), np.full(32, 0.08, dtype=np.float32)]
    )
    w = (rng.laplace(0.0, 1.0, size=(64, 512)).astype(np.float32)) * row_scales[:, None]

    res = g1.run_g1b_waterfilling_on_matrix(w, escape_target=0.18)
    a = res["group_a"]
    b = res["group_b"]
    cg = res["group_c_global_step"]
    cc = res["group_c_convex"]

    assert cg["num_escapes"] == a["num_escapes"]
    assert cg["physical_bpw"] == a["physical_bpw"]
    assert cg["sqnr_db"] > b["sqnr_db"] + 0.1

    assert cc["num_escapes"] <= a["num_escapes"]
    assert cc["physical_bpw"] <= a["physical_bpw"] + 1e-5
    assert cc["sqnr_db"] > b["sqnr_db"] + 0.2
    assert cc["saturation_count"] == 0


def test_g1e_hierarchical_offsets_safety_and_savings() -> None:
    """Hierarchical offsets must be strictly overflow-free even at 100% escape rate."""
    # Worst case: every 256-block has 256 escapes!
    counts = [256] * 512
    rec = g1.analyze_g1e_offsets(
        "escape_int7", "worst_case", counts, rows=64, cols=2048, k_group=256
    )
    assert rec["overflow_safety"]["p16_safe"] is True
    assert rec["overflow_safety"]["max_local_p16"] == 15 * 256
    assert rec["overflow_safety"]["p256_safe"] is True
    assert rec["overflow_safety"]["max_local_p256"] == 255 * 256
    assert rec["net_delta_bpw_vs_flat"]["page16_local12_aligned"] < -0.068
    assert rec["net_delta_bpw_vs_flat"]["page256_local16_u16"] < -0.060


def test_synthetic_smoke_cli_schema_and_sanitization(tmp_path: Path) -> None:
    """CLI --synthetic-smoke must produce valid schema and zero sanitization violations."""
    out_json = tmp_path / "gate1_smoke.json"
    out_md = tmp_path / "gate1_smoke.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "bench_gate1_math_ablations.py"),
            "--synthetic-smoke",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "[Gate 1 Math Ablations]" in proc.stdout
    assert out_json.is_file()
    assert out_md.is_file()

    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    assert sanitizer.scan_text(json_text, "gate1_smoke.json") == []
    assert sanitizer.scan_text(md_text, "gate1_smoke.md") == []

    payload = json.loads(json_text)
    assert payload["schema_version"] == 1
    assert payload["mode"] == "synthetic_smoke"
    assert len(payload["verdicts"]) == 6
    assert [v["id"] for v in payload["verdicts"]] == [
        "G1-A",
        "G1-B",
        "G1-C",
        "G1-D",
        "G1-E",
        "G1-F",
    ]
    for v in payload["verdicts"]:
        assert v["verdict"] in {"GO", "CONDITIONAL", "NO-GO"}

    assert payload["g1a_diagonal_ls"]["summary"]["all_group_b_strict_non_inferior"] is True
    assert payload["g1d_esc6_lut_free_and_adaptive"]["isomorphism_64"]["all_64_exact"] is True
    assert payload["g1e_hierarchical_offsets"]["summary"]["all_overflow_safe"] is True
    assert len(payload["g1f_qat_mxfp4_entropy"]["e2m1_16sym_histogram"]) == 16
