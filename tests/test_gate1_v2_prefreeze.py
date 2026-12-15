"""Pure-CPU unit tests for scripts/bench_gate1_v2_prefreeze.py."""

from __future__ import annotations

import json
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

import bench_gate1_v2_prefreeze as prefreeze  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    pack_bitmap_bf16_v2_matrix,
    pack_escape_int7_v2_matrix,
)
from bitloom_packer.safetensors_io import float32_to_bf16_u16  # noqa: E402
from check_sanitization import scan_text  # noqa: E402


def test_escape_v2_physical_stats_matches_codec_bit_exact() -> None:
    """Fast NumPy physical byte counter must match EscapeInt7V2BlockPack bit-for-bit."""
    rng = np.random.default_rng(12345)
    for rows, cols in ((8, 512), (5, 267)):
        raw = np.clip(np.rint(rng.normal(0.0, 5.8, size=(rows, cols))).astype(np.int32), -120, 120)
        raw[0, 3] = 64
        raw[rows - 1, cols - 1] = -96
        # Snap to legal escape_int7_v2 values via pack/unpack roundtrip
        pack = pack_escape_int7_v2_matrix(raw.tolist(), k_group=256)
        from bitloom_core.format_v2 import unpack_escape_int7_v2_matrix

        legal_q = np.asarray(unpack_escape_int7_v2_matrix(pack), dtype=np.int32)
        stats = prefreeze.escape_int7_v2_physical_stats(legal_q, k_group=256)
        assert stats["total_bytes"] == pack.total_bytes()
        assert abs(stats["physical_bpw"] - pack.effective_bpw()) < 1e-4
        assert stats["num_escapes"] == pack.num_escapes
        assert tuple(stats["mode_counts"]) == pack.mode_histogram()


def test_bf16_v2_dual_stream_bpw_matches_codec_bit_exact() -> None:
    """Fast NumPy BF16 dual-stream accounting must match BitmapBf16V2BlockPack bit-for-bit."""
    rng = np.random.default_rng(2026)
    for rows, cols, kg in ((12, 512, 256), (16, 128, 128)):
        w_f32 = (rng.standard_normal((rows, cols)) * 0.025).astype(np.float32)
        u16 = float32_to_bf16_u16(w_f32)
        pack = pack_bitmap_bf16_v2_matrix(u16.tolist(), k_group=kg)
        res = prefreeze.analyze_bf16_v2_l3_and_merged("unit", u16, k_group=256)
        assert res["k_group"] == kg
        assert res["per_row_dict"] == pack.per_row_dict
        assert abs(res["merged_vs_dual"]["v2_dual_physical_bpw"] - pack.effective_bpw()) < 1e-4
        s = res["l3_block_stats"]
        assert 0.0 <= s["frac_l3_eq_0"] <= s["frac_l3_le_1"] <= s["frac_rank_free_total"] <= 1.0
        assert (
            0.0
            <= s["paired_warp_l3_eq_0"]
            <= s["paired_warp_l3_le_1"]
            <= s["paired_warp_rank_free"]
            <= 1.0
        )


def test_prefreeze_cli_synthetic_smoke_and_sanitization(tmp_path: Path) -> None:
    """CLI --synthetic-smoke must run fast on CPU, respect byte budget, and emit clean outputs."""
    out_json = tmp_path / "smoke.json"
    out_md = tmp_path / "smoke.md"
    rc = prefreeze.main(
        [
            "--synthetic-smoke",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file() and out_md.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    md_text = out_md.read_text(encoding="utf-8")

    assert payload["mode"] == "synthetic_smoke"
    exp1 = payload["exp1_nonlinear_waterfilling"]
    assert exp1["summary"]["num_matrices"] == 3
    assert exp1["summary"]["mean_delta_sqnr_db"] >= 0.0
    for row in exp1["matrices"]:
        assert row["delta"]["delta_logical_bytes"] <= 0
        assert row["delta"]["delta_physical_bpw"] <= 1e-5

    exp2 = payload["exp2_bf16_l3_distribution"]["summary"]["all_tensors_mean"]
    assert exp2["frac_l3_le_1"] >= exp2["frac_l3_eq_0"]
    assert exp2["frac_rank_free_total"] >= exp2["frac_l3_le_1"]

    exp3 = payload["exp3_bf16_merged_vs_dual"]["summary"]
    assert (
        exp3["worst_observed_merged_block_bytes"] <= exp3["theoretical_max_merged_block_bytes_k256"]
    )
    assert exp3["worst_observed_64blk_page_local_offset_bytes"] < 65535

    # Strict sanitization guard on emitted artifacts
    assert scan_text(out_json.read_text(encoding="utf-8"), "smoke.json") == []
    assert scan_text(md_text, "smoke.md") == []
