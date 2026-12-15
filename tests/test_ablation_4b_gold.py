"""Fast CPU unit tests for eval/ablation_4b_bitloom_gold.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.ablation_4b_bitloom_gold import (  # noqa: E402
    LayerAblationSummary,
    aggregate_ablation_summaries,
    build_ablation_schemes,
    classify_layer_type,
    compute_bitmap_fp8_bpw,
    extract_projection_name,
    format_ablation_markdown_report,
)


def test_ablation_schemes_match_11_row_matrix() -> None:
    schemes = build_ablation_schemes()
    assert len(schemes) == 11
    names = [s.name for s in schemes]
    assert names == [
        "bf16",
        "nvfp4_e2m1_g16",
        "rtn_int6",
        "escape_int6_esc6_t0.18_sinq",
        "escape_int7_esc8_t0.18_sinq",
        "escape_int7_esc6_fp8lut_t0.15_sinq",
        "escape_int7_esc6_fp8lut_t0.18_sinq",
        "escape_int7_esc6_fp8lut_t0.22_sinq",
        "mixed_gold_full_attn_bitmap_fp8",
        "mixed_gold_all_attn_bitmap_fp8",
        "bitmap_fp8_g128_all",
    ]

    mix_full = schemes[8]
    assert mix_full.policy_for_layer("full_attention").method == "bitmap_fp8"
    assert mix_full.policy_for_layer("linear_attention").method == "escape_int"
    assert mix_full.policy_for_layer("mlp").method == "escape_int"

    mix_all = schemes[9]
    assert mix_all.policy_for_layer("full_attention").method == "bitmap_fp8"
    assert mix_all.policy_for_layer("linear_attention").method == "bitmap_fp8"
    assert mix_all.policy_for_layer("mlp").method == "escape_int"


def test_classify_layer_type_and_bitmap_fp8_bpw() -> None:
    assert classify_layer_type("model.layers.3.self_attn.q_proj") == "full_attention"
    assert classify_layer_type("model.layers.0.linear_attn.in_proj_qkv") == "linear_attention"
    assert classify_layer_type("model.layers.1.mlp.down_proj") == "mlp"
    assert classify_layer_type("model.misc.proj") == "other"
    assert extract_projection_name("model.layers.3.self_attn.q_proj") == "q_proj"

    # For 2560x2560 (divisible by 128 and 256) with top3_cov = 0.72 -> ~7.379 bpw.
    rows, cols = 2560, 2560
    numel = rows * cols
    num_escapes = int(round(numel * 0.28))
    bpw = compute_bitmap_fp8_bpw(rows, cols, num_escapes=num_escapes, group_size=128, k_group=256)
    expected = 4.0 + 2.0 + 4.0 * (num_escapes / numel) + 32.0 / 256.0 + 16.0 / 128.0 + 24.0 / cols
    assert math.isclose(bpw, expected, rel_tol=1e-5, abs_tol=1e-4)


def test_aggregate_and_format_report_cpu() -> None:
    layers = [
        LayerAblationSummary(
            name="model.layers.3.self_attn.q_proj",
            layer_type="full_attention",
            projection="q_proj",
            policy_method="bitmap_fp8",
            shape=(256, 256),
            numel=65536,
            sqnr_db=31.8,
            effective_bpw=7.35,
            escape_rate=0.27,
            top3_coverage=0.73,
            clipped_fraction=0.0,
        ),
        LayerAblationSummary(
            name="model.layers.0.mlp.gate_proj",
            layer_type="mlp",
            projection="gate_proj",
            policy_method="escape_int7_esc6",
            shape=(512, 256),
            numel=131072,
            sqnr_db=25.8,
            effective_bpw=5.09,
            escape_rate=0.18,
            top3_coverage=None,
            clipped_fraction=0.0,
        ),
    ]
    overall, by_lt, by_proj = aggregate_ablation_summaries(layers, total_params=262144)
    assert math.isclose(overall["avg_bpw"], (7.35 + 2 * 5.09) / 3.0, rel_tol=1e-6)
    assert math.isclose(overall["avg_top3_coverage"], 0.73, rel_tol=1e-6)
    assert set(by_lt) == {"full_attention", "mlp"}
    assert set(by_proj) == {"full_attention.q_proj", "mlp.gate_proj"}

    report = {
        "metadata": {
            "model": "dummy-4b",
            "model_class": "DummyModel",
            "device": "cpu",
            "dtype": "bfloat16",
            "corpus_source": "builtin_multi_domain",
            "skip_patterns": ["lm_head"],
            "total_model_params": 262144,
            "quantized_params": 196608,
            "unquantized_params": 65536,
            "quantized_layers": 2,
            "skipped_linear_layers": 1,
            "eval_tokens": 100,
            "eval_samples": 1,
            "layer_taxonomy": {
                "full_attention": {
                    "transformer_layers": 1,
                    "layer_indices": [3],
                    "linear_modules": 1,
                    "numel": 65536,
                    "param_share_quantized": 1.0 / 3.0,
                    "param_share_total": 0.25,
                },
                "mlp": {
                    "transformer_layers": 1,
                    "layer_indices": [0],
                    "linear_modules": 1,
                    "numel": 131072,
                    "param_share_quantized": 2.0 / 3.0,
                    "param_share_total": 0.50,
                },
            },
        },
        "results": [
            {
                "order": 1,
                "scheme": "bf16",
                "description": "baseline",
                "ppl": 4.37,
                "delta_ppl": 0.0,
                "kl_mean": 0.0,
                "kl_p95": 0.0,
                "top1_match_rate": 1.0,
                "avg_sqnr_db": float("inf"),
                "effective_bpw": 16.0,
                "whole_model_bpw": 16.0,
                "avg_escape_rate": 0.0,
                "avg_top3_coverage": None,
                "by_layer_type": by_lt,
                "by_projection": by_proj,
            }
        ],
    }
    md = format_ablation_markdown_report(report)
    assert "# Qwen3.5-4B BitLoom Gold" in md
    assert "`bf16`" in md
