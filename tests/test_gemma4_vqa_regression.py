"""Fast pure-CPU unit tests for bench/bench_gemma4_vqa_regression.py."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.bench_gemma4_vqa_regression import (  # noqa: E402
    _diff_spec_metrics,
    _parse_spec_prom_metrics,
    build_chat_payload,
    build_vqa_samples,
    encode_solid_png_stdlib,
    extract_json_object,
    grade_vqa_response,
    parse_png_dimensions,
    render_image_spec,
    summarize_vqa_results,
)


def test_canonical_vqa_suite_covers_all_required_modalities() -> None:
    samples = build_vqa_samples()
    assert len(samples) == 8

    ids = [s.sample_id for s in samples]
    assert len(set(ids)) == len(ids)
    assert set(ids) == {
        "ocr_receipt",
        "ocr_code_traceback",
        "chart_bar_math",
        "chart_line_trend",
        "spatial_geometry",
        "multi_image_diff",
        "vision_thinking_tool",
        "highres_1024_detail",
    }

    by_id = {s.sample_id: s for s in samples}
    assert len(by_id["multi_image_diff"].images) == 2

    hr = by_id["highres_1024_detail"].images[0]
    assert (hr.width, hr.height) == (1024, 1024)

    vt = by_id["vision_thinking_tool"]
    assert vt.enable_thinking is True
    assert vt.tools is not None and len(vt.tools) == 1
    assert vt.tools[0]["function"]["name"] == "get_weather"
    assert vt.tool_choice == "auto"


def test_stdlib_png_encoder_and_dimension_parser() -> None:
    png = encode_solid_png_stdlib(64, 48, (12, 34, 56))
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert parse_png_dimensions(png) == (64, 48)

    with pytest.raises(ValueError):
        encode_solid_png_stdlib(0, 10)
    with pytest.raises(ValueError):
        parse_png_dimensions(b"not-a-png")


def test_build_chat_payload_all_samples_cpu() -> None:
    samples = build_vqa_samples()
    for sample in samples:
        payload, meta = build_chat_payload(
            sample,
            model_name="gemma",
            allow_stdlib_fallback=True,
        )
        assert payload["model"] == "gemma"
        assert payload["temperature"] == 0.0
        assert payload["chat_template_kwargs"]["enable_thinking"] == sample.enable_thinking

        content = payload["messages"][0]["content"]
        assert len(content) == len(sample.images) + 1
        assert content[-1] == {"type": "text", "text": sample.prompt}

        assert len(meta) == len(sample.images)
        for idx, spec in enumerate(sample.images):
            item = content[idx]
            assert item["type"] == "image_url"
            url = item["image_url"]["url"]
            assert url.startswith("data:image/png;base64,")
            raw = base64.b64decode(url.split(",", 1)[1])
            assert parse_png_dimensions(raw) == (spec.width, spec.height)
            assert meta[idx]["width"] == spec.width
            assert meta[idx]["height"] == spec.height
            assert meta[idx]["backend"] in {"pillow", "stdlib_fallback"}


def test_render_unknown_renderer_raises() -> None:
    sample = build_vqa_samples()[0]
    bad_spec = type(sample.images[0])(
        image_id="bad",
        width=64,
        height=64,
        renderer="nonexistent_renderer",
        description="invalid",
    )
    with pytest.raises(ValueError, match="Unknown VQA image renderer"):
        render_image_spec(bad_spec, allow_stdlib_fallback=True)


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('```json\n{"x": "ok"}\n```') == {"x": "ok"}
    assert extract_json_object('Here is the result:\n{"k": 42}\nDone.') == {"k": 42}
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2, 3]") is None


def test_grade_all_8_samples_pass_and_fail_cases() -> None:
    by_id = {s.sample_id: s for s in build_vqa_samples()}

    # 1. ocr_receipt (fenced JSON + currency string tolerance)
    g1 = grade_vqa_response(
        by_id["ocr_receipt"],
        content=(
            '```json\n{"order_id": "ORD-2026-7491", "gpu_qty": 2, "total_due": "$1,679.94"}\n```'
        ),
    )
    assert g1["passed"] is True
    assert g1["score"] == 1.0
    g1_fail = grade_vqa_response(
        by_id["ocr_receipt"],
        content='{"order_id": "ORD-2026-7491", "gpu_qty": 1, "total_due": 1679.94}',
    )
    assert g1_fail["passed"] is False
    assert g1_fail["checks"]["gpu_qty"] is False

    # 2. ocr_code_traceback
    g2 = grade_vqa_response(
        by_id["ocr_code_traceback"],
        content=(
            '{"file": "kernel_dispatch.py", "error_line": 44, "error_type": "ZeroDivisionError"}'
        ),
    )
    assert g2["passed"] is True
    assert grade_vqa_response(by_id["ocr_code_traceback"], content="invalid")["passed"] is False

    # 3. chart_bar_math
    g3 = grade_vqa_response(
        by_id["chart_bar_math"],
        content=json.dumps(
            {
                "Q1": 120,
                "Q2": 185,
                "Q3": 150,
                "Q4": 260,
                "max_quarter": "q4",
                "diff_q4_q1": 140,
                "sum_q2_q3": 335,
            }
        ),
    )
    assert g3["passed"] is True
    g3_bad = grade_vqa_response(
        by_id["chart_bar_math"],
        content=json.dumps(
            {
                "Q1": 120,
                "Q2": 185,
                "Q3": 150,
                "Q4": 260,
                "max_quarter": "Q4",
                "diff_q4_q1": 130,
                "sum_q2_q3": 335,
            }
        ),
    )
    assert g3_bad["passed"] is False

    # 4. chart_line_trend
    g4 = grade_vqa_response(
        by_id["chart_line_trend"],
        content=(
            '{"M1": 42, "M2": 68, "M3": 55, "M4": 94, "min_val": 42, "max_val": 94, "range": 52}'
        ),
    )
    assert g4["passed"] is True

    # 5. spatial_geometry
    g5 = grade_vqa_response(
        by_id["spatial_geometry"],
        content=json.dumps(
            {
                "red_circles": 3,
                "blue_squares": 2,
                "green_triangles": 1,
                "total_shapes": 6,
                "red_circles_side": "Left",
                "green_triangle_relative_to_blue_squares": "BELOW",
            }
        ),
    )
    assert g5["passed"] is True

    # 6. multi_image_diff (order-insensitive changed_fields)
    g6 = grade_vqa_response(
        by_id["multi_image_diff"],
        content=json.dumps(
            {
                "changed_fields": ["precision", "port"],
                "v1_precision": "BF16",
                "v2_precision": "GOLD",
                "v1_port": 8000,
                "v2_port": 8080,
            }
        ),
    )
    assert g6["passed"] is True
    g6_bad = grade_vqa_response(
        by_id["multi_image_diff"],
        content=json.dumps(
            {
                "changed_fields": ["PORT"],
                "v1_precision": "BF16",
                "v2_precision": "GOLD",
                "v1_port": 8000,
                "v2_port": 8080,
            }
        ),
    )
    assert g6_bad["passed"] is False

    # 7. vision_thinking_tool
    g7 = grade_vqa_response(
        by_id["vision_thinking_tool"],
        content=None,
        reasoning="The board shows Kyoto at 27 C, which exceeds 25 C. Unit is celsius.",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Kyoto", "unit": "celsius"}',
                },
            }
        ],
    )
    assert g7["passed"] is True
    g7_no_think = grade_vqa_response(
        by_id["vision_thinking_tool"],
        content=None,
        reasoning="",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Kyoto", "unit": "celsius"}',
                },
            }
        ],
    )
    assert g7_no_think["passed"] is False
    assert g7_no_think["checks"]["reasoning_nonempty"] is False

    # 8. highres_1024_detail
    g8 = grade_vqa_response(
        by_id["highres_1024_detail"],
        content='{"A": "K74", "B": "M39", "C": "P82", "D": "X56", "checksum": 251}',
    )
    assert g8["passed"] is True


def test_summarize_vqa_and_prom_metrics_diff() -> None:
    before_txt = """
# HELP vllm:spec_decode_num_drafts_total drafts
vllm:spec_decode_num_drafts_total{engine="0"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 20.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 12.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 4.0
"""
    after_txt = """
vllm:spec_decode_num_drafts_total{engine="0"} 30.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 60.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 40.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 24.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 16.0
"""
    diff = _diff_spec_metrics(
        _parse_spec_prom_metrics(before_txt),
        _parse_spec_prom_metrics(after_txt),
    )
    assert diff["num_drafts"] == 20
    assert diff["num_draft_tokens"] == 40
    assert diff["num_accepted_tokens"] == 28
    assert diff["acceptance_rate_alpha"] == 0.7
    assert diff["mean_accepted_length"] == 2.4
    assert diff["per_pos_acceptance"] == {"0": 0.8, "1": 0.6}

    summary = summarize_vqa_results(
        [
            {
                "passed": True,
                "ttft_ms": 120.0,
                "decode_tok_per_s": 180.0,
                "prompt_tokens": 310,
                "completion_tokens": 40,
            },
            {
                "passed": False,
                "ttft_ms": 140.0,
                "decode_tok_per_s": 160.0,
                "prompt_tokens": 590,
                "completion_tokens": 60,
            },
        ],
        aggregate_mtp=diff,
    )
    assert summary["passed"] == 1
    assert summary["total"] == 2
    assert summary["pass_rate"] == 0.5
    assert summary["mean_ttft_ms"] == 130.0
    assert summary["mean_decode_tok_per_s"] == 170.0
    assert summary["total_prompt_tokens"] == 900
    assert summary["total_completion_tokens"] == 100
    assert summary["mtp_stats"]["acceptance_rate_alpha"] == 0.7
