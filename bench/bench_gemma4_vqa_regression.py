#!/usr/bin/env python3
"""Multimodal VQA End-to-End Regression Suite for Gemma 4 26B-A4B (2x RTX 3080).

Verifies Vision Tower BF16 passthrough + BitLoom Gold language backbone + MTP=2 against
RedHatAI NVFP4 under identical `vllm serve` serving parameters (`temperature=0.0`,
`--limit-mm-per-prompt '{"image":16}'`).

All 8 visual test samples are programmatically generated with zero external network
dependencies and 100% deterministic objective grading:
  1. `ocr_receipt`        - High-density OCR receipt (order ID, total due, item quantity)
  2. `ocr_code_traceback` - Dark-theme code & Python traceback screenshot (file, line, error)
  3. `chart_bar_math`     - 4-column bar chart value extraction & arithmetic
  4. `chart_line_trend`   - 4-point line chart value extraction & min/max/range math
  5. `spatial_geometry`   - Colored geometric shape counting & spatial relations
  6. `multi_image_diff`   - Dual-image (`multi-image`) configuration diff -> strict JSON
  7. `vision_thinking_tool` - Vision + Thinking + `get_weather` tool-calling joint task
  8. `highres_1024_detail`  - 1024x1024 4-quadrant high-resolution detail & VRAM safety

Note: `PIL` (Pillow) is imported lazily so CPU unit tests in environments without Pillow
can still validate sample specs, payload generation, graders, and report rendering.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_MODEL_ROOT = os.environ.get("BITLOOM_MODEL_DIR", "/models")
DEFAULT_GOLD_DIR = os.environ.get(
    "BITLOOM_GOLD_DIR", os.path.join(_MODEL_ROOT, "bitloom", "gemma-4-26B-A4B-it-gold")
)
DEFAULT_NVFP4_DIR = os.path.join(_MODEL_ROOT, "RedHatAI", "gemma-4-26B-A4B-it-NVFP4")
DEFAULT_ASSISTANT_DIR = os.path.join(_MODEL_ROOT, "google", "gemma-4-26B-A4B-it-assistant")

FONT_PATHS_BOLD = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
FONT_PATHS_REGULAR = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONT_PATHS_MONO = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


@dataclass(frozen=True)
class VqaImageSpec:
    """Declarative specification for a single programmatically rendered test image."""

    image_id: str
    width: int
    height: int
    renderer: str
    description: str


@dataclass(frozen=True)
class VqaSample:
    """Deterministic multimodal VQA test sample with objective ground truth."""

    sample_id: str
    category: str
    title: str
    images: tuple[VqaImageSpec, ...]
    prompt: str
    expected: dict[str, Any]
    enable_thinking: bool = False
    max_tokens: int = 256
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)


GET_WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Fetch current weather telemetry for a given city and temperature unit.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name extracted from the sensor board.",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit shown on the sensor board.",
                },
            },
            "required": ["city", "unit"],
        },
    },
}


def build_vqa_samples() -> list[VqaSample]:
    """Return the canonical 8-sample deterministic Gemma 4 multimodal VQA suite."""
    return [
        VqaSample(
            sample_id="ocr_receipt",
            category="ocr_document",
            title="High-density hardware invoice OCR",
            images=(
                VqaImageSpec(
                    image_id="receipt_01",
                    width=840,
                    height=640,
                    renderer="render_ocr_receipt",
                    description="White receipt with order ID, itemized GPUs/NVMe, tax, total due",
                ),
            ),
            prompt=(
                "Read the receipt image carefully and return ONLY a valid JSON object with "
                "exact keys: "
                '{"order_id": "<string>", "gpu_qty": <integer>, "total_due": <number>}. '
                "Do not include any extra text."
            ),
            expected={
                "order_id": "ORD-2026-7491",
                "gpu_qty": 2,
                "total_due": 1679.94,
            },
            max_tokens=160,
            tags=("ocr", "receipt", "json"),
        ),
        VqaSample(
            sample_id="ocr_code_traceback",
            category="ocr_code",
            title="Dark-theme Python code & error traceback OCR",
            images=(
                VqaImageSpec(
                    image_id="traceback_01",
                    width=900,
                    height=600,
                    renderer="render_ocr_code_traceback",
                    description="Dark terminal code snippet with highlighted line 44 traceback",
                ),
            ),
            prompt=(
                "Inspect this code and traceback screenshot. Return ONLY a valid JSON object "
                "with exact keys: "
                '{"file": "<filename>", "error_line": <integer>, "error_type": "<exception>"}. '
                "Do not include any explanation."
            ),
            expected={
                "file": "kernel_dispatch.py",
                "error_line": 44,
                "error_type": "ZeroDivisionError",
            },
            max_tokens=160,
            tags=("ocr", "code", "json"),
        ),
        VqaSample(
            sample_id="chart_bar_math",
            category="chart_reasoning",
            title="4-column bar chart value extraction & arithmetic",
            images=(
                VqaImageSpec(
                    image_id="bar_chart_01",
                    width=880,
                    height=620,
                    renderer="render_chart_bar_math",
                    description="4-bar quarterly throughput chart (Q1=120, Q2=185, Q3=150, Q4=260)",
                ),
            ),
            prompt=(
                "Read all four bar values (Q1, Q2, Q3, Q4) from the chart, find the quarter "
                "with the maximum value, compute (Q4 - Q1), and compute (Q2 + Q3). "
                "Return ONLY a valid JSON object with exact keys: "
                '{"Q1": <int>, "Q2": <int>, "Q3": <int>, "Q4": <int>, '
                '"max_quarter": "<Q1|Q2|Q3|Q4>", "diff_q4_q1": <int>, "sum_q2_q3": <int>}.'
            ),
            expected={
                "Q1": 120,
                "Q2": 185,
                "Q3": 150,
                "Q4": 260,
                "max_quarter": "Q4",
                "diff_q4_q1": 140,
                "sum_q2_q3": 335,
            },
            max_tokens=192,
            tags=("chart", "bar", "math", "json"),
        ),
        VqaSample(
            sample_id="chart_line_trend",
            category="chart_reasoning",
            title="4-point line chart extraction & min/max/range math",
            images=(
                VqaImageSpec(
                    image_id="line_chart_01",
                    width=880,
                    height=620,
                    renderer="render_chart_line_trend",
                    description="4-point latency trend line chart (M1=42, M2=68, M3=55, M4=94)",
                ),
            ),
            prompt=(
                "Read the four labeled data points (M1, M2, M3, M4) from the line chart, "
                "then compute min_val, max_val, and range (max_val - min_val). "
                "Return ONLY a valid JSON object with exact keys: "
                '{"M1": <int>, "M2": <int>, "M3": <int>, "M4": <int>, '
                '"min_val": <int>, "max_val": <int>, "range": <int>}.'
            ),
            expected={
                "M1": 42,
                "M2": 68,
                "M3": 55,
                "M4": 94,
                "min_val": 42,
                "max_val": 94,
                "range": 52,
            },
            max_tokens=192,
            tags=("chart", "line", "math", "json"),
        ),
        VqaSample(
            sample_id="spatial_geometry",
            category="spatial_counting",
            title="Colored geometric shape counting & spatial relations",
            images=(
                VqaImageSpec(
                    image_id="geometry_01",
                    width=840,
                    height=600,
                    renderer="render_spatial_geometry",
                    description=(
                        "3 red circles on left; 2 blue squares top-right; "
                        "1 green triangle bottom-right"
                    ),
                ),
            ),
            prompt=(
                "Count the colored geometric shapes in the image and determine their spatial "
                "positions. Return ONLY a valid JSON object with exact keys: "
                '{"red_circles": <int>, "blue_squares": <int>, "green_triangles": <int>, '
                '"total_shapes": <int>, "red_circles_side": "left"|"right", '
                '"green_triangle_relative_to_blue_squares": "above"|"below"}.'
            ),
            expected={
                "red_circles": 3,
                "blue_squares": 2,
                "green_triangles": 1,
                "total_shapes": 6,
                "red_circles_side": "left",
                "green_triangle_relative_to_blue_squares": "below",
            },
            max_tokens=192,
            tags=("geometry", "counting", "spatial", "json"),
        ),
        VqaSample(
            sample_id="multi_image_diff",
            category="multi_image",
            title="Dual-image server configuration diff to strict JSON",
            images=(
                VqaImageSpec(
                    image_id="rack_v1",
                    width=800,
                    height=540,
                    renderer="render_multi_image_v1",
                    description=(
                        "Server Config V1 panel (GPU=RTX 3080, VRAM=20, PRECISION=BF16, PORT=8000)"
                    ),
                ),
                VqaImageSpec(
                    image_id="rack_v2",
                    width=800,
                    height=540,
                    renderer="render_multi_image_v2",
                    description=(
                        "Server Config V2 panel (GPU=RTX 3080, VRAM=20, PRECISION=GOLD, PORT=8080)"
                    ),
                ),
            ),
            prompt=(
                "Compare Image 1 (CONFIG V1) and Image 2 (CONFIG V2). Identify which "
                "configuration fields changed between V1 and V2. Return ONLY a valid JSON "
                "object with exact keys: "
                '{"changed_fields": ["<FIELD1>", "<FIELD2>"], '
                '"v1_precision": "<string>", "v2_precision": "<string>", '
                '"v1_port": <int>, "v2_port": <int>}.'
            ),
            expected={
                "changed_fields": ["PORT", "PRECISION"],
                "v1_precision": "BF16",
                "v2_precision": "GOLD",
                "v1_port": 8000,
                "v2_port": 8080,
            },
            max_tokens=200,
            tags=("multi_image", "diff", "json"),
        ),
        VqaSample(
            sample_id="vision_thinking_tool",
            category="vision_thinking_tool",
            title="Vision + Thinking + get_weather tool-calling joint task",
            images=(
                VqaImageSpec(
                    image_id="weather_board_01",
                    width=840,
                    height=560,
                    renderer="render_vision_thinking_tool",
                    description=(
                        "Weather alert board showing CITY: Kyoto, SENSOR TEMP: 27 C, UNIT: celsius"
                    ),
                ),
            ),
            prompt=(
                "Look at the weather sensor board image. First reason briefly about the city, "
                "unit, and whether the sensor temperature exceeds 25 C. Then call the "
                "`get_weather` tool using the exact city name and temperature unit shown on "
                "the board."
            ),
            expected={
                "tool_name": "get_weather",
                "city": "Kyoto",
                "unit": "celsius",
                "require_reasoning": True,
            },
            enable_thinking=True,
            max_tokens=384,
            tools=[GET_WEATHER_TOOL],
            tool_choice="auto",
            tags=("vision", "thinking", "tool_calling"),
        ),
        VqaSample(
            sample_id="highres_1024_detail",
            category="highres_detail",
            title="1024x1024 high-resolution 4-quadrant detail & checksum",
            images=(
                VqaImageSpec(
                    image_id="highres_1024_01",
                    width=1024,
                    height=1024,
                    renderer="render_highres_1024_detail",
                    description=(
                        "1024x1024 4-sector panel (A=K74, B=M39, C=P82, D=X56, CHECKSUM=251)"
                    ),
                ),
            ),
            prompt=(
                "Inspect all four quadrants (SECTOR A, SECTOR B, SECTOR C, SECTOR D) and the "
                "center badge in this 1024x1024 image. Return ONLY a valid JSON object with "
                "exact keys: "
                '{"A": "<codeA>", "B": "<codeB>", "C": "<codeC>", "D": "<codeD>", '
                '"checksum": <int>}.'
            ),
            expected={
                "A": "K74",
                "B": "M39",
                "C": "P82",
                "D": "X56",
                "checksum": 251,
            },
            max_tokens=192,
            tags=("highres", "1024x1024", "detail", "json"),
        ),
    ]


# ---------------------------------------------------------------------------
# Programmatic Image Rendering (Pillow primary + stdlib PNG fallback for CPU tests)
# ---------------------------------------------------------------------------


def _try_import_pil() -> tuple[Any, Any, Any] | None:
    try:
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

        return Image, ImageDraw, ImageFont
    except ImportError:
        return None


def _load_font(image_font_mod: Any, size: int, *, style: str = "regular") -> Any:
    candidates = {
        "bold": FONT_PATHS_BOLD,
        "mono": FONT_PATHS_MONO,
        "regular": FONT_PATHS_REGULAR,
    }.get(style, FONT_PATHS_REGULAR)
    for fp in candidates:
        if os.path.isfile(fp):
            return image_font_mod.truetype(fp, size=size)
    return image_font_mod.load_default()


def encode_solid_png_stdlib(
    width: int,
    height: int,
    rgb: tuple[int, int, int] = (240, 244, 248),
) -> bytes:
    """Create a valid RGB PNG image using only Python's standard library (zlib + struct)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=1))
        + _chunk(b"IEND", b"")
    )


def parse_png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Validate PNG signature and return (width, height) from the IHDR chunk."""
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG header signature")
    if png_bytes[12:16] != b"IHDR":
        raise ValueError("Missing IHDR chunk")
    width, height = struct.unpack("!II", png_bytes[16:24])
    return int(width), int(height)


def _img_to_png_bytes(img: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _render_ocr_receipt(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (840, 640), (255, 255, 255))
    d = draw_mod.Draw(img)
    f_title = _load_font(font_mod, 36, style="bold")
    f_head = _load_font(font_mod, 30, style="bold")
    f_mono = _load_font(font_mod, 28, style="mono")
    f_total = _load_font(font_mod, 36, style="bold")

    d.rectangle([28, 24, 812, 616], outline=(30, 41, 59), width=4)
    d.rectangle([28, 24, 812, 108], fill=(15, 23, 42))
    d.text((56, 46), "BITLOOM CLOUD HARDWARE", fill=(255, 255, 255), font=f_title)

    d.text((56, 134), "ORDER ID: ORD-2026-7491", fill=(15, 23, 42), font=f_head)
    d.text((56, 182), "DATE:     2026-12-11", fill=(51, 65, 85), font=f_mono)
    d.line([56, 232, 784, 232], fill=(148, 163, 184), width=3)

    d.text((56, 254), "ITEM 1: RTX 3080 20GB x2   $1240.00", fill=(15, 23, 42), font=f_mono)
    d.text((56, 306), "ITEM 2: NVMe Gen4 4TB x1    $315.50", fill=(15, 23, 42), font=f_mono)
    d.text((56, 358), "TAX (8%):                   $124.44", fill=(51, 65, 85), font=f_mono)
    d.line([56, 416, 784, 416], fill=(30, 41, 59), width=4)

    d.rectangle([52, 444, 788, 534], fill=(239, 246, 255), outline=(37, 99, 235), width=3)
    d.text((76, 468), "TOTAL DUE:  $1679.94", fill=(29, 78, 216), font=f_total)
    d.text((56, 558), "STATUS: PAID IN FULL", fill=(22, 101, 52), font=f_head)
    return _img_to_png_bytes(img)


def _render_ocr_code_traceback(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (900, 600), (15, 23, 42))
    d = draw_mod.Draw(img)
    f_head = _load_font(font_mod, 32, style="bold")
    f_code = _load_font(font_mod, 28, style="mono")
    f_err = _load_font(font_mod, 28, style="bold")

    d.rectangle([24, 20, 876, 94], fill=(30, 41, 59), outline=(71, 85, 105), width=2)
    d.text((48, 38), "FILE: kernel_dispatch.py", fill=(248, 250, 252), font=f_head)

    lines = [
        ("41: def select_tile(m, n):", (226, 232, 240), False),
        ("42:     if m <= 0:", (226, 232, 240), False),
        ('43:         raise ValueError("BAD_M")', (226, 232, 240), False),
        ("44:     return 1024 // n", (254, 226, 226), True),
        ("45: # Runtime output:", (148, 163, 184), False),
    ]
    y = 124
    for text, color, highlight in lines:
        if highlight:
            d.rectangle(
                [32, y - 6, 868, y + 42], fill=(127, 29, 29), outline=(248, 113, 113), width=3
            )
        d.text((48, y), text, fill=color, font=f_code)
        y += 60

    d.rectangle([32, 436, 868, 566], fill=(69, 10, 10), outline=(239, 68, 68), width=3)
    d.text(
        (48, 454), 'Traceback: File "kernel_dispatch.py", line 44', fill=(254, 202, 202), font=f_err
    )
    d.text(
        (48, 504), "ZeroDivisionError: integer division by zero", fill=(254, 240, 138), font=f_err
    )
    return _img_to_png_bytes(img)


def _render_chart_bar_math(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (880, 620), (255, 255, 255))
    d = draw_mod.Draw(img)
    f_title = _load_font(font_mod, 34, style="bold")
    f_label = _load_font(font_mod, 30, style="bold")
    f_val = _load_font(font_mod, 32, style="bold")
    f_axis = _load_font(font_mod, 24, style="regular")

    d.text((56, 28), "QUARTERLY THROUGHPUT (GB/s)", fill=(15, 23, 42), font=f_title)
    left, right, top, bottom = 110, 820, 110, 520
    d.line([left, top, left, bottom], fill=(30, 41, 59), width=4)
    d.line([left, bottom, right, bottom], fill=(30, 41, 59), width=4)

    max_y = 300
    for tick in (0, 100, 200, 300):
        yt = bottom - int((tick / max_y) * (bottom - top))
        d.line([left, yt, right, yt], fill=(226, 232, 240), width=2)
        d.text((38, yt - 14), f"{tick}", fill=(71, 85, 105), font=f_axis)

    bars = [
        ("Q1", 120, (37, 99, 235)),
        ("Q2", 185, (22, 163, 74)),
        ("Q3", 150, (217, 119, 6)),
        ("Q4", 260, (220, 38, 38)),
    ]
    bar_w = 110
    gap = 55
    x0 = left + 45
    for idx, (lbl, val, color) in enumerate(bars):
        bx0 = x0 + idx * (bar_w + gap)
        bx1 = bx0 + bar_w
        by0 = bottom - int((val / max_y) * (bottom - top))
        d.rectangle([bx0, by0, bx1, bottom], fill=color, outline=(15, 23, 42), width=3)
        d.text((bx0 + 18, by0 - 44), str(val), fill=(15, 23, 42), font=f_val)
        d.text((bx0 + 30, bottom + 18), lbl, fill=(15, 23, 42), font=f_label)
    return _img_to_png_bytes(img)


def _render_chart_line_trend(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (880, 620), (255, 255, 255))
    d = draw_mod.Draw(img)
    f_title = _load_font(font_mod, 34, style="bold")
    f_label = _load_font(font_mod, 30, style="bold")
    f_val = _load_font(font_mod, 32, style="bold")
    f_axis = _load_font(font_mod, 24, style="regular")

    d.text((56, 28), "MONTHLY LATENCY TREND (ms)", fill=(15, 23, 42), font=f_title)
    left, right, top, bottom = 110, 820, 115, 520
    d.line([left, top, left, bottom], fill=(30, 41, 59), width=4)
    d.line([left, bottom, right, bottom], fill=(30, 41, 59), width=4)

    max_y = 120
    for tick in (0, 30, 60, 90, 120):
        yt = bottom - int((tick / max_y) * (bottom - top))
        d.line([left, yt, right, yt], fill=(226, 232, 240), width=2)
        d.text((42, yt - 14), f"{tick}", fill=(71, 85, 105), font=f_axis)

    points_spec = [("M1", 42), ("M2", 68), ("M3", 55), ("M4", 94)]
    coords: list[tuple[int, int, str, int]] = []
    for idx, (lbl, val) in enumerate(points_spec):
        px = left + 95 + idx * 175
        py = bottom - int((val / max_y) * (bottom - top))
        coords.append((px, py, lbl, val))

    for i in range(len(coords) - 1):
        d.line(
            [coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1]],
            fill=(37, 99, 235),
            width=6,
        )

    for px, py, lbl, val in coords:
        r = 14
        d.ellipse(
            [px - r, py - r, px + r, py + r], fill=(220, 38, 38), outline=(15, 23, 42), width=3
        )
        d.text((px - 22, py - 54), str(val), fill=(15, 23, 42), font=f_val)
        d.text((px - 26, bottom + 18), lbl, fill=(15, 23, 42), font=f_label)
    return _img_to_png_bytes(img)


def _render_spatial_geometry(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (840, 600), (255, 255, 255))
    d = draw_mod.Draw(img)
    _ = font_mod  # pure visual shape+spatial test without text labels

    d.rectangle([20, 20, 820, 580], outline=(30, 41, 59), width=4)
    # Subtle center divider to clarify left/right halves
    for y in range(36, 564, 28):
        d.line([420, y, 420, min(y + 14, 564)], fill=(203, 213, 225), width=3)

    # Left half: 3 solid red circles
    for cy in (130, 300, 470):
        cx, r = 210, 56
        d.ellipse(
            [cx - r, cy - r, cx + r, cy + r], fill=(220, 38, 38), outline=(127, 29, 29), width=4
        )

    # Right-top: 2 solid blue squares
    for cx in (545, 700):
        cy, half = 155, 50
        d.rectangle(
            [cx - half, cy - half, cx + half, cy + half],
            fill=(37, 99, 235),
            outline=(30, 58, 138),
            width=4,
        )

    # Right-bottom: 1 large solid green triangle
    tri = [(622, 355), (520, 520), (724, 520)]
    d.polygon(tri, fill=(22, 163, 74), outline=(20, 83, 45))
    d.line([tri[0], tri[1], tri[2], tri[0]], fill=(20, 83, 45), width=4)
    return _img_to_png_bytes(img)


def _render_config_card(
    image_mod: Any,
    draw_mod: Any,
    font_mod: Any,
    *,
    header: str,
    header_bg: tuple[int, int, int],
    precision: str,
    port: int,
    badge_is_circle: bool,
) -> bytes:
    img = image_mod.new("RGB", (800, 540), (255, 255, 255))
    d = draw_mod.Draw(img)
    f_title = _load_font(font_mod, 36, style="bold")
    f_key = _load_font(font_mod, 32, style="bold")
    f_val = _load_font(font_mod, 34, style="bold")

    d.rectangle([24, 24, 776, 516], outline=(30, 41, 59), width=4)
    d.rectangle([24, 24, 776, 114], fill=header_bg)
    d.text((52, 48), header, fill=(255, 255, 255), font=f_title)

    if badge_is_circle:
        d.ellipse([696, 44, 746, 94], fill=(34, 197, 94), outline=(255, 255, 255), width=3)
    else:
        d.rectangle([696, 44, 746, 94], fill=(239, 68, 68), outline=(255, 255, 255), width=3)

    rows = [
        ("GPU_MODEL", "RTX 3080"),
        ("VRAM_GB", "20"),
        ("PRECISION", precision),
        ("PORT", str(port)),
    ]
    y = 150
    for k, v in rows:
        d.rectangle(
            [52, y - 10, 748, y + 58], fill=(248, 250, 252), outline=(203, 213, 225), width=2
        )
        d.text((76, y + 6), f"{k}:", fill=(15, 23, 42), font=f_key)
        d.text((390, y + 6), v, fill=(29, 78, 216), font=f_val)
        y += 88
    return _img_to_png_bytes(img)


def _render_multi_image_v1(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    return _render_config_card(
        image_mod,
        draw_mod,
        font_mod,
        header="SERVER RACK — CONFIG V1",
        header_bg=(30, 58, 138),
        precision="BF16",
        port=8000,
        badge_is_circle=True,
    )


def _render_multi_image_v2(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    return _render_config_card(
        image_mod,
        draw_mod,
        font_mod,
        header="SERVER RACK — CONFIG V2",
        header_bg=(153, 27, 27),
        precision="GOLD",
        port=8080,
        badge_is_circle=False,
    )


def _render_vision_thinking_tool(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (840, 560), (248, 250, 252))
    d = draw_mod.Draw(img)
    f_title = _load_font(font_mod, 38, style="bold")
    f_big = _load_font(font_mod, 36, style="bold")
    f_sub = _load_font(font_mod, 30, style="regular")

    d.rectangle([28, 24, 812, 536], fill=(255, 255, 255), outline=(15, 23, 42), width=4)
    d.rectangle([28, 24, 812, 114], fill=(14, 116, 144))
    d.text((56, 46), "WEATHER SENSOR BOARD", fill=(255, 255, 255), font=f_title)

    d.text((64, 154), "CITY: Kyoto", fill=(15, 23, 42), font=f_big)
    d.text((64, 232), "SENSOR TEMP: 27 C", fill=(185, 28, 28), font=f_big)
    d.text((64, 310), "UNIT: celsius", fill=(15, 23, 42), font=f_big)

    d.rectangle([60, 396, 780, 492], fill=(254, 249, 195), outline=(202, 138, 4), width=3)
    d.text((84, 426), "ACTION: CALL get_weather FOR Kyoto", fill=(113, 63, 18), font=f_sub)
    return _img_to_png_bytes(img)


def _render_highres_1024_detail(image_mod: Any, draw_mod: Any, font_mod: Any) -> bytes:
    img = image_mod.new("RGB", (1024, 1024), (255, 255, 255))
    d = draw_mod.Draw(img)
    f_sec = _load_font(font_mod, 42, style="bold")
    f_code = _load_font(font_mod, 56, style="bold")
    f_mid = _load_font(font_mod, 42, style="bold")

    quads = [
        ((32, 28, 492, 400), (37, 99, 235), "SECTOR A", "CODE: K74"),
        ((532, 28, 992, 400), (22, 163, 74), "SECTOR B", "CODE: M39"),
        ((32, 624, 492, 996), (217, 119, 6), "SECTOR C", "CODE: P82"),
        ((532, 624, 992, 996), (220, 38, 38), "SECTOR D", "CODE: X56"),
    ]
    for (x0, y0, x1, y1), hdr_col, sec_lbl, code_lbl in quads:
        d.rectangle([x0, y0, x1, y1], fill=(248, 250, 252), outline=(30, 41, 59), width=5)
        d.rectangle([x0, y0, x1, y0 + 92], fill=hdr_col)
        d.text((x0 + 36, y0 + 20), sec_lbl, fill=(255, 255, 255), font=f_sec)
        d.text((x0 + 36, y0 + 186), code_lbl, fill=(15, 23, 42), font=f_code)

    # Center checksum banner cleanly separated between top & bottom quadrants (74+39+82+56=251)
    d.rectangle([160, 434, 864, 590], fill=(15, 23, 42), outline=(250, 204, 21), width=6)
    d.text((224, 452), "RESOLUTION: 1024x1024", fill=(226, 232, 240), font=f_mid)
    d.text((224, 518), "CHECKSUM: 251", fill=(250, 204, 21), font=f_mid)
    return _img_to_png_bytes(img)


_RENDERERS: dict[str, Any] = {
    "render_ocr_receipt": _render_ocr_receipt,
    "render_ocr_code_traceback": _render_ocr_code_traceback,
    "render_chart_bar_math": _render_chart_bar_math,
    "render_chart_line_trend": _render_chart_line_trend,
    "render_spatial_geometry": _render_spatial_geometry,
    "render_multi_image_v1": _render_multi_image_v1,
    "render_multi_image_v2": _render_multi_image_v2,
    "render_vision_thinking_tool": _render_vision_thinking_tool,
    "render_highres_1024_detail": _render_highres_1024_detail,
}


def render_image_spec(
    spec: VqaImageSpec,
    *,
    allow_stdlib_fallback: bool = False,
) -> tuple[bytes, str]:
    """Render a `VqaImageSpec` to PNG bytes and return `(png_bytes, backend_name)`."""
    if spec.renderer not in _RENDERERS:
        raise ValueError(f"Unknown VQA image renderer: {spec.renderer}")

    pil = _try_import_pil()
    if pil is not None:
        png_bytes = _RENDERERS[spec.renderer](*pil)
        w, h = parse_png_dimensions(png_bytes)
        if (w, h) != (spec.width, spec.height):
            raise RuntimeError(
                f"Renderer {spec.renderer} produced {w}x{h}, expected {spec.width}x{spec.height}"
            )
        return png_bytes, "pillow"

    if not allow_stdlib_fallback:
        raise RuntimeError(
            "Pillow (`PIL`) is required for real VQA rendering; install Pillow or run with "
            "vllm-venv Python."
        )
    png_bytes = encode_solid_png_stdlib(spec.width, spec.height)
    return png_bytes, "stdlib_fallback"


def png_bytes_to_data_url(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_chat_payload(
    sample: VqaSample,
    *,
    model_name: str,
    allow_stdlib_fallback: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build an OpenAI-compatible multimodal chat payload for a VQA sample."""
    content: list[dict[str, Any]] = []
    image_meta: list[dict[str, Any]] = []

    for spec in sample.images:
        png_bytes, backend = render_image_spec(spec, allow_stdlib_fallback=allow_stdlib_fallback)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": png_bytes_to_data_url(png_bytes)},
            }
        )
        image_meta.append(
            {
                "image_id": spec.image_id,
                "width": spec.width,
                "height": spec.height,
                "png_bytes": len(png_bytes),
                "backend": backend,
            }
        )

    content.append({"type": "text", "text": sample.prompt})
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": sample.max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": sample.enable_thinking},
    }
    if sample.tools is not None:
        payload["tools"] = sample.tools
    if sample.tool_choice is not None:
        payload["tool_choice"] = sample.tool_choice
    return payload, image_meta


# ---------------------------------------------------------------------------
# Objective Graders
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw model output (handling code fences)."""
    raw = text.strip()
    if not raw:
        return None

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fence_match.group(1)] if fence_match else []
    candidates.append(raw)

    # Also try slicing from first '{' to last '}'
    first_brace = raw.find("{")
    last_brace = raw.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        try:
            return int(cleaned)
        except ValueError:
            return None
    return None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace("$", "").replace(",", "")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def grade_vqa_response(
    sample: VqaSample,
    *,
    content: str | None,
    reasoning: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Objectively score a single VQA model response against `sample.expected`."""
    exp = sample.expected
    text = (content or "").strip()

    if sample.sample_id == "vision_thinking_tool":
        tcs = tool_calls or []
        has_reasoning = bool((reasoning or "").strip())
        matched_call: dict[str, Any] | None = None
        for tc in tcs:
            fn = tc.get("function") or {}
            if fn.get("name") == exp["tool_name"]:
                matched_call = tc
                break
        parsed_args: dict[str, Any] = {}
        if matched_call is not None:
            raw_args = (matched_call.get("function") or {}).get("arguments", "")
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except json.JSONDecodeError:
                    parsed_args = {}

        city_ok = str(parsed_args.get("city", "")).strip().lower() == exp["city"].lower()
        unit_ok = str(parsed_args.get("unit", "")).strip().lower() == exp["unit"].lower()
        checks = {
            "reasoning_nonempty": has_reasoning,
            "tool_name_match": matched_call is not None,
            "city_match": city_ok,
            "unit_match": unit_ok,
        }
        hits = sum(1 for v in checks.values() if v)
        passed = all(checks.values())
        return {
            "passed": passed,
            "score": round(hits / len(checks), 4),
            "checks": checks,
            "detail": (
                f"reasoning_len={len((reasoning or '').strip())}, "
                f"tool_calls={len(tcs)}, args={parsed_args}"
            ),
        }

    obj = extract_json_object(text)
    if obj is None:
        return {
            "passed": False,
            "score": 0.0,
            "checks": {"valid_json": False},
            "detail": f"failed to parse JSON from output: {text[:160]!r}",
        }

    checks: dict[str, bool] = {}
    if sample.sample_id == "ocr_receipt":
        checks["order_id"] = str(obj.get("order_id", "")).strip() == exp["order_id"]
        checks["gpu_qty"] = _as_int(obj.get("gpu_qty")) == exp["gpu_qty"]
        tot = _as_float(obj.get("total_due"))
        checks["total_due"] = tot is not None and abs(tot - float(exp["total_due"])) < 0.01

    elif sample.sample_id == "ocr_code_traceback":
        checks["file"] = str(obj.get("file", "")).strip() == exp["file"]
        checks["error_line"] = _as_int(obj.get("error_line")) == exp["error_line"]
        checks["error_type"] = str(obj.get("error_type", "")).strip() == exp["error_type"]

    elif sample.sample_id == "chart_bar_math":
        for k in ("Q1", "Q2", "Q3", "Q4", "diff_q4_q1", "sum_q2_q3"):
            checks[k] = _as_int(obj.get(k)) == exp[k]
        checks["max_quarter"] = (
            str(obj.get("max_quarter", "")).strip().upper() == exp["max_quarter"]
        )

    elif sample.sample_id == "chart_line_trend":
        for k in ("M1", "M2", "M3", "M4", "min_val", "max_val", "range"):
            checks[k] = _as_int(obj.get(k)) == exp[k]

    elif sample.sample_id == "spatial_geometry":
        for k in ("red_circles", "blue_squares", "green_triangles", "total_shapes"):
            checks[k] = _as_int(obj.get(k)) == exp[k]
        checks["red_circles_side"] = (
            str(obj.get("red_circles_side", "")).strip().lower() == exp["red_circles_side"]
        )
        checks["green_triangle_relative_to_blue_squares"] = (
            str(obj.get("green_triangle_relative_to_blue_squares", "")).strip().lower()
            == exp["green_triangle_relative_to_blue_squares"]
        )

    elif sample.sample_id == "multi_image_diff":
        raw_cf = obj.get("changed_fields")
        got_cf = (
            sorted({str(x).strip().upper() for x in raw_cf}) if isinstance(raw_cf, list) else []
        )
        checks["changed_fields"] = got_cf == sorted(exp["changed_fields"])
        checks["v1_precision"] = (
            str(obj.get("v1_precision", "")).strip().upper() == exp["v1_precision"]
        )
        checks["v2_precision"] = (
            str(obj.get("v2_precision", "")).strip().upper() == exp["v2_precision"]
        )
        checks["v1_port"] = _as_int(obj.get("v1_port")) == exp["v1_port"]
        checks["v2_port"] = _as_int(obj.get("v2_port")) == exp["v2_port"]

    elif sample.sample_id == "highres_1024_detail":
        for k in ("A", "B", "C", "D"):
            checks[k] = str(obj.get(k, "")).strip().upper() == exp[k]
        checks["checksum"] = _as_int(obj.get("checksum")) == exp["checksum"]

    else:
        raise ValueError(f"No grader registered for sample_id={sample.sample_id}")

    hits = sum(1 for v in checks.values() if v)
    total = len(checks)
    passed = hits == total
    failed_keys = [k for k, v in checks.items() if not v]
    detail = (
        f"valid JSON, {hits}/{total} fields matched"
        if passed
        else f"JSON parsed, {hits}/{total} matched; failed={failed_keys}; got={obj}"
    )
    return {
        "passed": passed,
        "score": round(hits / total, 4) if total else 0.0,
        "checks": checks,
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# HTTP SSE Client, Prometheus MTP Metrics & Isolated vllm serve Runner
# ---------------------------------------------------------------------------


def _http_get_text(url: str, timeout: int = 10) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_spec_prom_metrics(metrics_text: str) -> dict[str, Any]:
    drafts = 0.0
    draft_tokens = 0.0
    accepted_tokens = 0.0
    per_pos: dict[int, float] = {}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            drafts += float(line.split()[-1])
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total"):
            draft_tokens += float(line.split()[-1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            accepted_tokens += float(line.split()[-1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            m_pos = re.search(r'position="(\d+)"', line)
            if m_pos:
                pos_idx = int(m_pos.group(1))
                per_pos[pos_idx] = per_pos.get(pos_idx, 0.0) + float(line.split()[-1])
    return {
        "num_drafts": drafts,
        "num_draft_tokens": draft_tokens,
        "num_accepted_tokens": accepted_tokens,
        "per_pos": per_pos,
    }


def _diff_spec_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    d_drafts = max(0.0, after["num_drafts"] - before["num_drafts"])
    d_dtoks = max(0.0, after["num_draft_tokens"] - before["num_draft_tokens"])
    d_acc = max(0.0, after["num_accepted_tokens"] - before["num_accepted_tokens"])
    pos_rates: dict[str, float] = {}
    for pos, val in sorted(after["per_pos"].items()):
        d_p = max(0.0, val - before["per_pos"].get(pos, 0.0))
        pos_rates[str(pos)] = round(d_p / d_drafts, 4) if d_drafts > 0 else 0.0
    return {
        "num_drafts": int(round(d_drafts)),
        "num_draft_tokens": int(round(d_dtoks)),
        "num_accepted_tokens": int(round(d_acc)),
        "acceptance_rate_alpha": round(d_acc / d_dtoks, 4) if d_dtoks > 0 else None,
        "mean_accepted_length": round(1.0 + (d_acc / d_drafts), 4) if d_drafts > 0 else None,
        "per_pos_acceptance": pos_rates,
    }


def _parse_startup_log(log_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_memory_gib_per_gpu": None,
        "model_load_time_s": None,
        "kv_cache_gib": None,
        "kv_cache_tokens": None,
        "max_concurrency": None,
        "max_concurrency_len": None,
        "cuda_graph_capture_s": None,
    }
    m_a = re.search(
        r"Model loading took\s+([0-9.]+)\s+GiB(?:\s+memory)?\s+and\s+([0-9.]+)\s+seconds",
        log_text,
    )
    m_b = re.search(
        r"Model loading took\s+([0-9.]+)\s+seconds\s+and\s+([0-9.]+)\s+GiB",
        log_text,
    )
    if m_a:
        out["model_memory_gib_per_gpu"] = float(m_a.group(1))
        out["model_load_time_s"] = float(m_a.group(2))
    elif m_b:
        out["model_load_time_s"] = float(m_b.group(1))
        out["model_memory_gib_per_gpu"] = float(m_b.group(2))

    m_kv_mem = re.search(r"Available KV cache memory:\s*([0-9.]+)\s+GiB", log_text)
    if m_kv_mem:
        out["kv_cache_gib"] = float(m_kv_mem.group(1))
    m_kv_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s+tokens", log_text)
    if m_kv_tok:
        out["kv_cache_tokens"] = int(m_kv_tok.group(1).replace(",", ""))
    m_conc = re.search(
        r"Maximum concurrency for\s+([0-9,]+)\s+tokens per request:\s*([0-9.]+)x",
        log_text,
    )
    if m_conc:
        out["max_concurrency_len"] = int(m_conc.group(1).replace(",", ""))
        out["max_concurrency"] = float(m_conc.group(2))
    m_cg = re.search(r"Graph capturing finished in\s+([0-9.]+)\s+secs?", log_text)
    if m_cg:
        out["cuda_graph_capture_s"] = float(m_cg.group(1))
    return out


def _query_gpu_vram_mib() -> list[int]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [int(x.strip()) for x in proc.stdout.strip().splitlines() if x.strip().isdigit()]


def _chat_stream_timed(
    base_url: str, payload: dict[str, Any], timeout: int = 180
) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish = None
    usage = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            chunk = json.loads(data)
            chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            has_tok = False
            if delta.get("content"):
                content_parts.append(delta["content"])
                has_tok = True
            for k in ("reasoning", "reasoning_content"):
                if delta.get(k):
                    reasoning_parts.append(delta[k])
                    has_tok = True
                    break
            for tc in delta.get("tool_calls") or []:
                has_tok = True
                idx = tc.get("index", 0)
                slot = tool_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if has_tok and t_first is None:
                t_first = time.perf_counter()

    t_end = time.perf_counter()
    tool_calls = [tool_acc[i] for i in sorted(tool_acc)]
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts) or None,
                    "reasoning": "".join(reasoning_parts) or None,
                    "tool_calls": tool_calls or None,
                },
            }
        ],
        "usage": usage or {},
        "_stream_chunks": chunks,
        "_ttft_s": (t_first - t_start) if t_first is not None else (t_end - t_start),
        "_total_s": t_end - t_start,
        "_decode_s": (t_end - t_first) if t_first is not None else 0.0,
    }


def _terminate_recorded_pid_group(pid: int) -> None:
    """Cleanly terminate ONLY the server process group started by us (`pid`)."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.3)
        except ProcessLookupError:
            break
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def summarize_vqa_results(
    sample_results: list[dict[str, Any]],
    *,
    aggregate_mtp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate pass rate, visual TTFT, decode tok/s, and MTP=2 stats across VQA samples."""
    total = len(sample_results)
    passed = sum(1 for r in sample_results if r.get("passed"))
    ttfts = [float(r["ttft_ms"]) for r in sample_results if r.get("ttft_ms") is not None]
    decs = [
        float(r["decode_tok_per_s"])
        for r in sample_results
        if r.get("decode_tok_per_s") is not None and float(r["decode_tok_per_s"]) > 0
    ]
    total_out_toks = sum(int(r.get("completion_tokens") or 0) for r in sample_results)
    total_prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in sample_results)

    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "mean_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
        "median_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "mean_decode_tok_per_s": round(statistics.mean(decs), 2) if decs else None,
        "median_decode_tok_per_s": round(statistics.median(decs), 2) if decs else None,
        "total_prompt_tokens": total_prompt_toks,
        "total_completion_tokens": total_out_toks,
        "mtp_stats": aggregate_mtp or {},
    }


def run_vqa_suite_against_server(
    base_url: str,
    model_name: str,
    *,
    samples: list[VqaSample] | None = None,
    measure_vqa_throughput: bool = True,
) -> dict[str, Any]:
    """Run all VQA samples (and optional long-form multimodal decode throughput check)."""
    suite = samples if samples is not None else build_vqa_samples()

    # Warmup with a dedicated synthetic 256x256 image so vision encoder / CUDA kernels are hot
    # without pre-populating prefix cache for Sample 1 (`ocr_receipt`).
    warmup_png = encode_solid_png_stdlib(256, 256, (200, 210, 220))
    warmup_payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_bytes_to_data_url(warmup_png)}},
                    {"type": "text", "text": "Warmup: reply ok."},
                ],
            }
        ],
        "max_tokens": 12,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    _chat_stream_timed(base_url, warmup_payload, timeout=180)

    suite_mtp_before = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
    sample_results: list[dict[str, Any]] = []

    for idx, sample in enumerate(suite):
        payload, image_meta = build_chat_payload(sample, model_name=model_name)
        m_before = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        resp = _chat_stream_timed(base_url, payload, timeout=180)
        m_after = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        mtp_delta = _diff_spec_metrics(m_before, m_after)

        msg = resp["choices"][0]["message"]
        usage = resp.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        comp_toks = int(usage.get("completion_tokens") or 0)
        ttft_ms = round(float(resp["_ttft_s"]) * 1000.0, 2)
        decode_s = float(resp["_decode_s"])
        total_s = float(resp["_total_s"])
        decode_tok_s = (
            round((comp_toks - 1) / decode_s, 2)
            if (decode_s > 0.0 and comp_toks > 1)
            else (round(comp_toks / total_s, 2) if total_s > 0 else 0.0)
        )
        tpot_ms = round(decode_s * 1000.0 / max(comp_toks - 1, 1), 3) if decode_s > 0 else None

        grade = grade_vqa_response(
            sample,
            content=msg.get("content"),
            reasoning=msg.get("reasoning"),
            tool_calls=msg.get("tool_calls"),
        )
        vram_after = _query_gpu_vram_mib() if sample.sample_id == "highres_1024_detail" else None

        entry: dict[str, Any] = {
            "index": idx + 1,
            "sample_id": sample.sample_id,
            "category": sample.category,
            "title": sample.title,
            "num_images": len(sample.images),
            "images": image_meta,
            "enable_thinking": sample.enable_thinking,
            "passed": grade["passed"],
            "score": grade["score"],
            "checks": grade["checks"],
            "detail": grade["detail"],
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "ttft_ms": ttft_ms,
            "total_s": round(total_s, 4),
            "decode_tok_per_s": decode_tok_s,
            "tpot_ms": tpot_ms,
            "mtp_stats": mtp_delta,
            "raw_content": (msg.get("content") or "")[:400],
            "raw_reasoning": (msg.get("reasoning") or "")[:300] if msg.get("reasoning") else None,
            "tool_calls": msg.get("tool_calls"),
        }
        if vram_after is not None:
            entry["nvidia_smi_used_mib"] = vram_after
        sample_results.append(entry)
        print(
            f"  [VQA {idx + 1}/{len(suite)}] {sample.sample_id:22s}: "
            f"{'PASS' if grade['passed'] else 'FAIL'} | "
            f"p_tok={prompt_toks:4d} out={comp_toks:3d} | "
            f"TTFT={ttft_ms:6.1f} ms | dec={decode_tok_s:6.1f} tok/s | "
            f"MTP alpha={mtp_delta['acceptance_rate_alpha']}",
            flush=True,
        )

    suite_mtp_after = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
    agg_mtp = _diff_spec_metrics(suite_mtp_before, suite_mtp_after)
    summary = summarize_vqa_results(sample_results, aggregate_mtp=agg_mtp)

    mm_throughput: dict[str, Any] | None = None
    if measure_vqa_throughput:
        # Sustained 192-token multimodal description on the 1024x1024 image (3 trials)
        # to measure clean visual TTFT, steady-state decode tok/s, and MTP=2 acceptance rate.
        hr_sample = next(s for s in suite if s.sample_id == "highres_1024_detail")
        ttft_list: list[float] = []
        dec_list: list[float] = []
        tot_list: list[float] = []
        ctok_list: list[int] = []
        ptok_list: list[int] = []

        t_mtp_before = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        for trial in range(3):
            pl, _ = build_chat_payload(hr_sample, model_name=model_name)
            pl["messages"][0]["content"][-1] = {
                "type": "text",
                "text": (
                    f"[MM-Throughput-Trial-{trial + 1:02d}] Provide a detailed technical "
                    "description of all four quadrants, color coding, sector codes, and the "
                    "center checksum badge in this 1024x1024 engineering diagram."
                ),
            }
            pl["max_tokens"] = 192
            pl["min_tokens"] = 192
            pl["ignore_eos"] = True
            r = _chat_stream_timed(base_url, pl, timeout=180)
            u = r.get("usage") or {}
            ptok_list.append(int(u.get("prompt_tokens") or 0))
            ctok_list.append(int(u.get("completion_tokens") or 192))
            ttft_list.append(float(r["_ttft_s"]))
            dec_list.append(float(r["_decode_s"]))
            tot_list.append(float(r["_total_s"]))
        t_mtp_after = _parse_spec_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        med_dec = statistics.median(dec_list)
        med_tot = statistics.median(tot_list)
        med_ttft = statistics.median(ttft_list)
        med_ctoks = int(statistics.median(ctok_list))
        mm_throughput = {
            "image_id": hr_sample.images[0].image_id,
            "resolution": f"{hr_sample.images[0].width}x{hr_sample.images[0].height}",
            "trials": 3,
            "prompt_tokens_mean": round(statistics.mean(ptok_list), 1),
            "output_tokens_per_trial": med_ctoks,
            "ttft_ms": round(med_ttft * 1000.0, 2),
            "decode_tok_per_s": round((med_ctoks - 1) / med_dec, 2) if med_dec > 0 else 0.0,
            "e2e_tok_per_s": round(med_ctoks / med_tot, 2) if med_tot > 0 else 0.0,
            "tpot_ms": round(med_dec * 1000.0 / max(med_ctoks - 1, 1), 3) if med_dec > 0 else None,
            "mtp_stats": _diff_spec_metrics(t_mtp_before, t_mtp_after),
        }
        print(
            f"  [VQA 1024x1024 sustained 192t] TTFT={mm_throughput['ttft_ms']} ms | "
            f"decode={mm_throughput['decode_tok_per_s']} tok/s | "
            f"tpot={mm_throughput['tpot_ms']} ms | "
            f"MTP alpha={mm_throughput['mtp_stats']['acceptance_rate_alpha']} "
            f"(mean_len={mm_throughput['mtp_stats']['mean_accepted_length']})",
            flush=True,
        )

    return {
        "summary": summary,
        "samples": sample_results,
        "sustained_1024_decode": mm_throughput,
    }


def run_serve_vqa_stage(args: argparse.Namespace) -> dict[str, Any]:
    vllm_bin = Path(
        os.environ.get("BITLOOM_VLLM_BIN")
        or shutil.which("vllm")
        or str(Path(sys.executable).parent / "vllm")
    )
    log_path = Path(args.log_file)
    out_json = Path(args.out_json)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    port = int(args.port)
    base_url = f"http://127.0.0.1:{port}"
    served_name = "gemma"
    mm_kwargs = json.dumps({"max_soft_tokens": int(args.max_soft_tokens)})

    cmd: list[str] = [
        str(vllm_bin),
        "serve",
        str(args.model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_name,
        "--tensor-parallel-size",
        str(args.tp_size),
        "--gpu-memory-utilization",
        str(args.gpu_mem),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--limit-mm-per-prompt",
        '{"image":16}',
        "--mm-processor-cache-type",
        "shm",
        "--mm-processor-kwargs",
        mm_kwargs,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--enable-prefix-caching",
    ]
    if int(args.num_spec_tokens) > 0:
        spec_cfg = json.dumps(
            {
                "method": "mtp",
                "model": str(args.assistant_dir),
                "num_speculative_tokens": int(args.num_spec_tokens),
            }
        )
        cmd.extend(["--speculative-config", spec_cfg])

    repo_root = Path(__file__).resolve().parents[1]
    py_paths = [
        str(repo_root / "packages" / p / "src")
        for p in ("core", "packer", "kernels", "vllm-plugin")
    ]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join([*py_paths, *([existing_pp] if existing_pp else [])])
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0,1")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "0"
    if args.overlap is not None:
        env["VLLM_BITLOOM_GEMMA4_OVERLAP"] = str(args.overlap)
    if args.moe_ep is not None:
        env["VLLM_BITLOOM_GEMMA4_MOE_EP"] = str(args.moe_ep)

    t0 = time.perf_counter()
    print(
        f"[vqa-serve] starting label={args.label} port={port} overlap={args.overlap} "
        f"ep={args.moe_ep} spec={args.num_spec_tokens} max_soft_tokens={args.max_soft_tokens} ...",
        flush=True,
    )
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    server_pid = proc.pid
    print(f"[vqa-serve] recorded vllm serve pid={server_pid}", flush=True)

    try:
        ready_deadline = time.monotonic() + float(args.startup_timeout)
        is_ready = False
        while time.monotonic() < ready_deadline:
            if proc.poll() is not None:
                log_fh.flush()
                tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-50:])
                raise RuntimeError(
                    f"vllm serve exited prematurely (code={proc.returncode}):\n{tail}"
                )
            try:
                _http_get_text(f"{base_url}/health", timeout=3)
                is_ready = True
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.5)

        if not is_ready:
            log_fh.flush()
            tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-50:])
            raise TimeoutError(
                f"vllm serve did not become ready within {args.startup_timeout}s:\n{tail}"
            )

        startup_wall_s = round(time.perf_counter() - t0, 2)
        log_fh.flush()
        startup_metrics = _parse_startup_log(log_path.read_text(encoding="utf-8"))
        startup_metrics["startup_wall_s"] = startup_wall_s
        startup_metrics["nvidia_smi_used_mib"] = _query_gpu_vram_mib()
        print(f"[vqa-serve] server ready: {startup_metrics}", flush=True)

        vqa_eval = run_vqa_suite_against_server(base_url, served_name)

        log_fh.flush()
        final_startup = _parse_startup_log(log_path.read_text(encoding="utf-8"))
        for k, v in final_startup.items():
            if v is not None:
                startup_metrics[k] = v

        payload = {
            "label": args.label,
            "model_dir": str(args.model_dir),
            "assistant_dir": str(args.assistant_dir) if int(args.num_spec_tokens) > 0 else None,
            "tp_size": int(args.tp_size),
            "num_spec_tokens": int(args.num_spec_tokens),
            "max_model_len": int(args.max_model_len),
            "gpu_mem": float(args.gpu_mem),
            "max_soft_tokens": int(args.max_soft_tokens),
            "env_tuning": {
                "VLLM_BITLOOM_GEMMA4_OVERLAP": args.overlap,
                "VLLM_BITLOOM_GEMMA4_MOE_EP": args.moe_ep,
            },
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "startup": startup_metrics,
            "vqa": vqa_eval,
        }
        out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return payload
    finally:
        _terminate_recorded_pid_group(server_pid)
        log_fh.close()
        time.sleep(1.5)


def run_export_samples_stage(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for sample in build_vqa_samples():
        img_entries: list[dict[str, Any]] = []
        for spec in sample.images:
            png_bytes, backend = render_image_spec(
                spec, allow_stdlib_fallback=bool(args.allow_stdlib_fallback)
            )
            fp = out_dir / f"{sample.sample_id}__{spec.image_id}.png"
            fp.write_bytes(png_bytes)
            img_entries.append(
                {
                    "image_id": spec.image_id,
                    "path": str(fp),
                    "width": spec.width,
                    "height": spec.height,
                    "bytes": len(png_bytes),
                    "backend": backend,
                }
            )
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "category": sample.category,
                "title": sample.title,
                "images": img_entries,
            }
        )
    return {"count": len(manifest), "samples": manifest}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gemma 4 26B-A4B Multimodal VQA End-to-End Regression Suite"
    )
    sub = p.add_subparsers(dest="stage", required=True)

    p1 = sub.add_parser("serve-vqa", help="Launch vllm serve and run all 8 VQA samples")
    p1.add_argument("--label", required=True)
    p1.add_argument("--model-dir", required=True)
    p1.add_argument("--assistant-dir", default=DEFAULT_ASSISTANT_DIR)
    p1.add_argument("--port", type=int, default=18920)
    p1.add_argument("--tp-size", type=int, default=2)
    p1.add_argument("--num-spec-tokens", type=int, default=2)
    p1.add_argument("--max-model-len", type=int, default=131072)
    p1.add_argument("--max-num-seqs", type=int, default=16)
    p1.add_argument("--gpu-mem", type=float, default=0.90)
    p1.add_argument("--max-soft-tokens", type=int, default=280)
    p1.add_argument("--overlap", default=None)
    p1.add_argument("--moe-ep", default=None)
    p1.add_argument("--startup-timeout", type=int, default=360)
    p1.add_argument("--log-file", required=True)
    p1.add_argument("--out-json", required=True)

    p2 = sub.add_parser("export-samples", help="Render all VQA PNG images to a directory")
    p2.add_argument("--out-dir", default=".local/vqa_samples")
    p2.add_argument("--allow-stdlib-fallback", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "serve-vqa":
        run_serve_vqa_stage(args)
        return 0
    if args.stage == "export-samples":
        res = run_export_samples_stage(args)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
