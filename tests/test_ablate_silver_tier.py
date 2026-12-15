"""Pure-CPU unit tests for W099 BitLoom Silver RD ablation, water-filling & v2 packing."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from bitloom_core.schema import FORMAT_VERSION_V2
from bitloom_packer.encoders.moe_checkpoint import pack_gold_checkpoint
from bitloom_packer.encoders.rd_waterfill import (
    allocate_escape_v2_nonlinear_numpy,
    prepare_escape_v2_nonlinear_curves_numpy,
    solve_escape_v2_nonlinear_from_curves_numpy,
)
from bitloom_packer.safetensors_io import (
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    write_safetensors_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.ablate_silver_tier import (  # noqa: E402
    NOMINAL_BITMAP_BF16_BPW,
    NOMINAL_BITMAP_FP8_BPW,
    RDPoint,
    aggregate_grid_results,
    classify_gemma_layer,
    classify_qwen_text_layer,
    compute_throat_roi_table,
    evaluate_matrix_silver_grid,
    format_silver_ablation_markdown,
    lower_convex_hull_rd,
    pack_silver_v2_dual_checkpoints_cpu,
    solve_cross_layer_rd_waterfill,
    verify_packed_silver_checkpoint_cpu,
)
from bench.bench_v2_matrix_accuracy import validate_bitloom_v2_checkpoint  # noqa: E402


def _make_heavy_tail_weight(seed: int, shape: tuple[int, int], scale: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows, cols = shape
    row_mult = rng.lognormal(0.0, 0.45, size=(rows, 1))
    col_mult = rng.lognormal(0.0, 0.30, size=(1, cols))
    base = rng.laplace(0.0, scale, size=shape)
    return (base * row_mult * col_mult).astype(np.float32)


def test_curve_reuse_matches_allocate_v2_bit_exact() -> None:
    w = _make_heavy_tail_weight(seed=7, shape=(48, 512))
    cs = np.linspace(0.7, 1.4, 512, dtype=np.float32)

    curves = prepare_escape_v2_nonlinear_curves_numpy(
        w, cs, k_group=256, escape_target=0.18, outlier_guard_ratio=1.5, compute_cc_baseline=False
    )
    for t_bpw in (4.25, 4.40, 4.60, 4.95):
        q_fast, s_fast, diag = solve_escape_v2_nonlinear_from_curves_numpy(
            curves, target_bpw=t_bpw, return_diagnostics=True
        )
        q_ref, s_ref = allocate_escape_v2_nonlinear_numpy(
            w, cs, k_group=256, target_bpw=t_bpw, outlier_guard_ratio=1.5
        )
        np.testing.assert_array_equal(q_fast, q_ref)
        np.testing.assert_array_equal(s_fast, s_ref)
        assert diag["sc_init"].shape == (48,)
        assert diag["raw_cand_scale"].shape == (48,)


def test_evaluate_matrix_silver_grid_and_l2_refit_non_inferior() -> None:
    w = _make_heavy_tail_weight(seed=19, shape=(64, 512))
    res = evaluate_matrix_silver_grid(
        w,
        name="model.language_model.layers.3.self_attn.q_proj.weight",
        layer_type="full_attention",
        projection="q_proj",
        target_bpws=(4.25, 4.40, 4.95),
        gammas=(1.0, 1.5),
        sample_rows=32,
        k_group=256,
        sinq_iters=4,
    )
    assert res["sampled_rows"] == 32
    assert len(res["points"]) == 6

    g15 = [p for p in res["points"] if math.isclose(p["gamma"], 1.5)]
    sqnrs = [p["sqnr_db"] for p in g15]
    # Higher bpw budget should yield strictly higher SQNR on non-degenerate matrices.
    assert sqnrs[2] > sqnrs[1] > sqnrs[0]
    for pt in res["points"]:
        assert pt["physical_bpw"] <= pt["target_bpw"] + 0.02
        # Closed-form L2 row scale refit is strictly non-inferior.
        assert pt["l2_refit_step6_gain_db"] >= -1e-6
        mode_sum = pt["mode_4b_frac"] + pt["mode_5b_frac"] + pt["mode_6b_frac"]
        assert math.isclose(mode_sum, 1.0, abs_tol=1e-6)

    agg = aggregate_grid_results([res])
    assert len(agg["overall"]) == 6
    assert "full_attention" in agg["by_layer_type"]
    assert "full_attention.q_proj" in agg["by_projection"]


def test_lower_convex_hull_and_cross_layer_waterfill() -> None:
    # Hull prunes dominated (rate=2.0, dist=12.0) and concave middle (rate=2.0, dist=9.0).
    pts = [
        RDPoint(4.15, 4.15, 1.0, 10.0, 20.0, 10.0, 1000.0),
        RDPoint(4.25, 4.25, 2.0, 12.0, 19.0, 12.0, 1000.0),  # dominated
        RDPoint(4.35, 4.35, 2.0, 9.0, 20.5, 9.0, 1000.0),  # above chord (1,10)->(3,4) (y=7)
        RDPoint(4.60, 4.60, 3.0, 4.0, 24.0, 4.0, 1000.0),
        RDPoint(4.95, 4.95, 4.0, 2.0, 27.0, 2.0, 1000.0),
    ]
    hull = lower_convex_hull_rd(pts)
    assert [p.target_bpw for p in hull] == [4.15, 4.60, 4.95]

    # Build 2 synthetic layers: Full Attn sensitive (steep RD slope) vs MLP flat slope.
    def _make_layer(name: str, lt: str, numel: int, sqnr_map: dict[float, float]) -> dict:
        sig_sum = float(numel) * 1.0
        pts_list = []
        for bpw, sqnr in sqnr_map.items():
            rel_mse = 10.0 ** (-sqnr / 10.0)
            pts_list.append(
                {
                    "gamma": 1.5,
                    "target_bpw": bpw,
                    "physical_bpw": bpw,
                    "sqnr_db": sqnr,
                    "err_sum_full": rel_mse * sig_sum,
                    "rel_mse": rel_mse,
                }
            )
        return {
            "name": name,
            "layer_type": lt,
            "projection": "proj",
            "numel": numel,
            "sig_sum_full": sig_sum,
            "points": pts_list,
        }

    layer_attn = _make_layer(
        "attn", "full_attention", 1000, {4.15: 18.0, 4.35: 20.5, 4.60: 25.0, 4.95: 27.0}
    )
    layer_mlp = _make_layer("mlp", "mlp", 1000, {4.15: 24.0, 4.35: 24.3, 4.60: 24.5, 4.95: 24.7})

    wf = solve_cross_layer_rd_waterfill(
        [layer_attn, layer_mlp], target_backbone_bpw=4.38, gamma=1.5, objective="rel_mse"
    )
    # Water-filling should give 4.60 to sensitive attn and 4.15 to flat mlp (avg 4.375 <= 4.38).
    assert wf["layer_target_bpws"]["attn"] == 4.60
    assert wf["layer_target_bpws"]["mlp"] == 4.15
    assert wf["achieved_bpw"] <= 4.38 + 1e-6
    uniform_sqnr_435 = 0.5 * (20.5 + 24.3)
    assert wf["weighted_sqnr_db"] > uniform_sqnr_435 + 1.5

    # Floor constraint test: force full_attention >= 4.95
    wf_prot = solve_cross_layer_rd_waterfill(
        [layer_attn, layer_mlp],
        target_backbone_bpw=4.55,
        gamma=1.5,
        objective="rel_mse",
        min_bpw_by_layer_type={"full_attention": 4.95},
    )
    assert wf_prot["layer_target_bpws"]["attn"] == 4.95


def test_throat_roi_table_and_classifiers() -> None:
    assert classify_qwen_text_layer("model.language_model.layers.3.self_attn.q_proj.weight") == (
        "full_attention",
        "q_proj",
    )
    assert classify_qwen_text_layer(
        "model.language_model.layers.0.linear_attn.out_proj.weight"
    ) == (
        "linear_attention",
        "out_proj",
    )
    assert classify_gemma_layer(
        "model.language_model.layers.5.self_attn.q_proj.weight",
        ["sliding_attention"] * 5 + ["full_attention"],
    ) == ("full_attention", "q_proj")
    assert classify_gemma_layer(
        "model.language_model.layers.0.experts.down_proj",
        ["sliding_attention"],
    ) == ("moe_expert", "down_proj")

    inv = {
        "backbone_total_params": 4_000_000_000,
        "embed_params": 640_000_000,
        "mtp_params": 0,
        "vision_params": 0,
        "control_params": 0,
        "total_params": 4_640_000_000,
        "embed_measured_bitmap_bf16_bpw": 12.15,
        "embed_measured_bitmap_fp8_bpw": 7.25,
    }
    rows = compute_throat_roi_table(inv, backbone_bpws=(4.40,))
    assert len(rows) == 1
    r = rows[0]
    expected_delta_bytes = 640_000_000 * (NOMINAL_BITMAP_BF16_BPW - NOMINAL_BITMAP_FP8_BPW) / 8.0
    assert math.isclose(r["delta_gib_nom"], expected_delta_bytes / (1024**3), rel_tol=1e-3)
    assert r["whole_bpw_bf16_nom"] > r["whole_bpw_fp8_nom"]


def test_dual_cpu_packer_bit_exact_with_pack_gold_v2_and_passes_guard(tmp_path: Path) -> None:
    """Verify pack_gold_checkpoint(target_bpw=...) and dual packer match bit-for-bit."""
    src_dir = tmp_path / "mini_qwen"
    src_dir.mkdir()
    h = 256
    inter = 512
    vocab = 128

    rng = np.random.default_rng(2026)
    tensors = {
        "model.language_model.embed_tokens.weight": rng.normal(0.0, 0.03, (vocab, h)).astype(
            np.float32
        ),
        "model.language_model.layers.3.input_layernorm.weight": np.ones((h,), dtype=np.float32),
        "model.language_model.layers.3.self_attn.q_proj.weight": _make_heavy_tail_weight(1, (h, h)),
        "model.language_model.layers.3.self_attn.o_proj.weight": _make_heavy_tail_weight(2, (h, h)),
        "model.language_model.layers.3.post_attention_layernorm.weight": np.ones(
            (h,), dtype=np.float32
        ),
        "model.language_model.layers.3.mlp.gate_proj.weight": _make_heavy_tail_weight(
            3, (inter, h)
        ),
        "model.language_model.layers.3.mlp.up_proj.weight": _make_heavy_tail_weight(4, (inter, h)),
        "model.language_model.layers.3.mlp.down_proj.weight": _make_heavy_tail_weight(
            5, (h, inter)
        ),
    }
    write_safetensors_file(
        src_dir / "model.safetensors",
        tensors,
        bf16_keys=set(tensors.keys()),
    )
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "tie_word_embeddings": True,
                "text_config": {"model_type": "qwen3_5_text", "hidden_size": h},
            }
        ),
        encoding="utf-8",
    )
    (src_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}\n')
    (src_dir / "tokenizer.json").write_text('{"version": "1.0"}\n')

    ref_440 = tmp_path / "ref_440"
    pack_gold_checkpoint(
        src_dir,
        ref_440,
        format_version=FORMAT_VERSION_V2,
        target_bpw=4.40,
        device="cpu",
        k_group=256,
        sinq_iters=4,
    )
    guard_ref = validate_bitloom_v2_checkpoint(ref_440, is_draft=False)
    assert guard_ref["format_version"] == FORMAT_VERSION_V2
    assert guard_ref["verified_lossy_prefixes"] == 5

    dual_440 = tmp_path / "dual_440"
    dual_425 = tmp_path / "dual_425"
    pack_silver_v2_dual_checkpoints_cpu(
        src_dir,
        {4.40: dual_440, 4.25: dual_425},
        workers=2,
        k_group=256,
        sinq_iters=4,
    )

    # Verify both dual checkpoints pass strict Format v2 guard + CPU dequantization roundtrip.
    v440 = verify_packed_silver_checkpoint_cpu(dual_440, expected_target_bpw=4.40)
    v425 = verify_packed_silver_checkpoint_cpu(dual_425, expected_target_bpw=4.25)
    assert v440["dequant_roundtrip_ok"] is True
    assert v425["dequant_roundtrip_ok"] is True
    assert v440["bitloom_config_target_bpw"] == 4.40
    assert v425["bitloom_config_target_bpw"] == 4.25
    assert "tokenizer.json" in v440["tokenizer_files"]
    assert v425["dense_effective_bpw"] < v440["dense_effective_bpw"]

    # Byte-for-byte comparison of ALL tensors between pack_gold_checkpoint and dual CPU packer!
    ref_entries = {e.name: e for e in iter_safetensors_entries(ref_440)}
    dual_entries = {e.name: e for e in iter_safetensors_entries(dual_440)}
    assert set(ref_entries.keys()) == set(dual_entries.keys())
    for k in ref_entries:
        assert dual_entries[k].dtype == ref_entries[k].dtype, f"Dtype mismatch on {k}"
        assert dual_entries[k].shape == ref_entries[k].shape, f"Shape mismatch on {k}"
        assert load_safetensor_raw_bytes(dual_entries[k]) == load_safetensor_raw_bytes(
            ref_entries[k]
        ), f"Byte mismatch on {k}"


def test_format_silver_ablation_markdown_smoke() -> None:
    dummy_report = {
        "exp1_qwen35_4b": {
            "num_matrices": 248,
            "total_params": 3_569_000_000,
            "sample_rows": 64,
            "sinq_tol": 0.01,
            "elapsed_sec": 12.3,
            "target_bpws": [4.25, 4.40],
            "summary": {
                "overall": [
                    {
                        "gamma": 1.5,
                        "target_bpw": 4.25,
                        "physical_bpw": 4.248,
                        "escape_rate": 0.032,
                        "weighted_sqnr_db": 22.1,
                        "global_sqnr_db": 22.0,
                        "l2_refit_step6_gain_db": 0.12,
                        "l2_refit_total_gain_db": 0.35,
                        "mode_4b_frac": 0.85,
                        "mode_5b_frac": 0.12,
                        "mode_6b_frac": 0.03,
                        "max_abs_err": 0.012,
                    }
                ],
                "by_layer_type": {
                    "full_attention": [
                        {
                            "gamma": 1.5,
                            "target_bpw": 4.25,
                            "weighted_sqnr_db": 21.5,
                            "physical_bpw": 4.248,
                        }
                    ]
                },
            },
        }
    }
    md = format_silver_ablation_markdown(dummy_report)
    assert "# W099: BitLoom Silver" in md
    assert "4.25" in md
    assert "+0.1200" in md


@pytest.mark.parametrize("bad_bpw", [0.0, -1.0, float("nan"), float("inf")])
def test_pack_gold_rejects_invalid_target_bpw(tmp_path: Path, bad_bpw: float) -> None:
    with pytest.raises(ValueError, match="target_bpw"):
        pack_gold_checkpoint(
            tmp_path,
            tmp_path / "out",
            format_version=FORMAT_VERSION_V2,
            target_bpw=bad_bpw,
            device="cpu",
        )
