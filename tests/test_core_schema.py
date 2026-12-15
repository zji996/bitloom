"""Tests for bitloom_core.schema IR validation, serialization, and recipes."""

from __future__ import annotations

from pathlib import Path

import pytest
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ROW_SCALE,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)

RECIPES_DIR = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "packer"
    / "src"
    / "bitloom_packer"
    / "recipes"
)


def test_unified_tensor_suffix_constants() -> None:
    assert TENSOR_SUFFIX_MAIN_PLANE == "main_plane"
    assert TENSOR_SUFFIX_ESCAPE_VALUES == "escape_values"
    assert TENSOR_SUFFIX_BLOCK_OFFSETS == "block_escape_offsets"
    assert TENSOR_SUFFIX_ROW_SCALE == "row_scale"
    assert TENSOR_SUFFIX_INPUT_SCALE == "input_scale"


def test_escape_int6_forbids_hadamard_and_validates_k_group() -> None:
    with pytest.raises(ValueError, match="Hadamard"):
        LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, use_hadamard=True)

    for valid_kg in (128, 256):
        spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, k_group=valid_kg)
        assert spec.k_group == valid_kg

    for bad_kg in (0, -16, 64, 512):
        with pytest.raises(ValueError, match="k_group"):
            LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, k_group=bad_kg)


def test_legacy_tile_fields_compat_and_canonical_serialization() -> None:
    # Legacy 64x64 JSON safely maps to default k_group=256 and drops tile_m/tile_k on write
    spec_64 = LayerFormatSpec.from_dict(
        {"primitive": "escape_int6", "logical_bits": 7, "tile_m": 64, "tile_k": 64}
    )
    assert spec_64.k_group == 256
    d64 = spec_64.to_dict()
    assert d64["k_group"] == 256
    assert "tile_m" not in d64
    assert "tile_k" not in d64

    # Legacy tile_k in {128, 256} maps cleanly when k_group is absent
    spec_128 = LayerFormatSpec.from_dict(
        {"primitive": "escape_int6", "logical_bits": 7, "tile_m": 1, "tile_k": 128}
    )
    assert spec_128.k_group == 128


def test_bitmap_forbids_hadamard_and_validates_bits() -> None:
    with pytest.raises(ValueError, match="Hadamard"):
        LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16, use_hadamard=True
        )
    with pytest.raises(ValueError, match="8 .* 16"):
        LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=4)


def test_qat_mxfp4_requires_4bit_group32() -> None:
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.QAT_MXFP4,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_32,
    )
    assert spec.primitive is FormatPrimitive.QAT_MXFP4

    with pytest.raises(ValueError, match="group_32"):
        LayerFormatSpec(
            primitive=FormatPrimitive.QAT_MXFP4,
            logical_bits=4,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
        )


def test_config_roundtrip_online_packing_and_prefix_resolution() -> None:
    cfg = BitLoomConfig(
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6),
        layer_overrides={
            "lm_head": LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16),
            "model.layers.0": LayerFormatSpec(primitive=FormatPrimitive.PLAIN_INT, logical_bits=6),
            "model.layers.0.mlp.down_proj": LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16
            ),
        },
        super_expert_policy=SuperExpertPolicy(
            enabled=True,
            max_super_experts_per_layer=4,
            super_expert_indices={"model.layers.5.mlp.experts": [12, 87]},
        ),
    )

    reloaded = BitLoomConfig.from_json(cfg.to_json())
    assert reloaded == cfg
    assert reloaded.online_packing is False
    assert reloaded.spec_for_layer("lm_head").primitive is FormatPrimitive.BITMAP_BF16_FP8
    assert (
        reloaded.spec_for_layer("model.layers.0.self_attn.q_proj").primitive
        is FormatPrimitive.PLAIN_INT
    )
    assert (
        reloaded.spec_for_layer("model.layers.0.mlp.down_proj").primitive
        is FormatPrimitive.BITMAP_BF16_FP8
    )
    assert (
        reloaded.spec_for_layer("model.layers.9.mlp.gate_proj").primitive
        is FormatPrimitive.ESCAPE_INT6
    )

    online_cfg = BitLoomConfig(
        default_layer_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7),
        online_packing=True,
    )
    assert BitLoomConfig.from_json(online_cfg.to_json()).online_packing is True


def test_builtin_recipes_parse_cleanly() -> None:
    recipe_files = sorted(RECIPES_DIR.glob("*.json"))
    assert len(recipe_files) == 3
    for path in recipe_files:
        cfg = BitLoomConfig.from_json(path.read_text(encoding="utf-8"))
        assert cfg.activation_dtype is ActivationDtype.BF16
        assert cfg.quant_method == "bitloom"
        assert cfg.online_packing is False
        assert cfg.default_layer_spec.k_group == 256
