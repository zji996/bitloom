"""Unified format IR schema for BitLoom single-path WxA16 execution."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

try:
    from enum import StrEnum
except ImportError:  # pragma: no cover - Python 3.10 compatibility

    class StrEnum(str, Enum):
        """Backport of `enum.StrEnum` for Python 3.10."""

        def __str__(self) -> str:
            return str(self.value)


FORMAT_VERSION = "0.1"
FORMAT_VERSION_V2 = "0.2"
FORMAT_VERSION_V3 = "0.3"
SUPPORTED_FORMAT_VERSIONS: tuple[str, ...] = (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
)
VALID_K_GROUPS: tuple[int, ...] = (128, 256)
VALID_LUT5_K_GROUPS: tuple[int, ...] = (32, 64)
VALID_LUT4_K_GROUPS: tuple[int, ...] = (64,)
HIERARCHICAL_OFFSET_PAGE_BLOCKS = 256
ESCAPE_V2_OFFSET_PAGE_BLOCKS = 64
ESCAPE_V2_LOCAL_OFFSET_MASK = 0x3FFF

# Unified physical tensor suffix contract shared across core, packer, kernels, and vllm-plugin.
TENSOR_SUFFIX_MAIN_PLANE = "main_plane"
TENSOR_SUFFIX_ESCAPE_VALUES = "escape_values"
TENSOR_SUFFIX_BLOCK_OFFSETS = "block_escape_offsets"
TENSOR_SUFFIX_ROW_SCALE = "row_scale"
TENSOR_SUFFIX_INPUT_SCALE = "input_scale"
TENSOR_SUFFIX_SIGN_MANT = "sign_mant"
TENSOR_SUFFIX_EXP_BITMAP = "exp_bitmap"
TENSOR_SUFFIX_EXP_DICT = "exp_dict"
TENSOR_SUFFIX_ESCAPE_EXPS = "escape_exps"
TENSOR_SUFFIX_GROUP_SCALES = "group_scales"
TENSOR_SUFFIX_QWEIGHT = "qweight"
TENSOR_SUFFIX_UE8M0_SCALES = "ue8m0_scales"

# Format v2 (format_version="0.2") physical tensor suffixes (strictly additive; v1 unchanged).
TENSOR_SUFFIX_OFFSET_PAGE_BASES = "offset_page_bases"
TENSOR_SUFFIX_OFFSET_LOCAL_U16 = "offset_local_u16"
TENSOR_SUFFIX_L2_EXP_INDICES = "l2_exp_indices"
TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES = "l2_offset_page_bases"
TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16 = "l2_offset_local_u16"
TENSOR_SUFFIX_L3_ESCAPE_EXPS = "l3_escape_exps"
TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES = "l3_offset_page_bases"
TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16 = "l3_offset_local_u16"
TENSOR_SUFFIX_UE8M0_SCALE_DICT = "ue8m0_scale_dict"
TENSOR_SUFFIX_UE8M0_SCALE_INDICES = "ue8m0_scale_indices"
TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES = "ue8m0_scale_escapes"
TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS = "ue8m0_scale_escape_offsets"

# Format v3 (format_version="0.3", lut5_sel) physical tensor suffixes (strictly additive).
TENSOR_SUFFIX_LUT5_MAG = "q_mag"
TENSOR_SUFFIX_LUT5_SIGN = "q_sign"
TENSOR_SUFFIX_LUT5_SEL = "q_sel"
TENSOR_SUFFIX_LUT5_ROW_SCALE = TENSOR_SUFFIX_ROW_SCALE

# Format v3 (format_version="0.3", lut4_silver / lut4_shared11) physical tensor suffixes.
TENSOR_SUFFIX_LUT4_NIB = "q_nib"
TENSOR_SUFFIX_LUT4_SEL = "q_sel"
TENSOR_SUFFIX_LUT4_ROW_SCALE = TENSOR_SUFFIX_ROW_SCALE

# Global 256-byte 16x16 positive-normal FP8 E4M3 codebook V for Format v3 `lut5_sel`.
LUT5_E4M3_HEX: str = """
334045494c4f5152545658595a5b5d60
3340464a4d5052545658595a5b5d5f61
3743494c5052545658595a5b5c5e6062
3743494c5052545658595a5b5d5f6163
38444a4e51535557595a5b5c5e606163
38444a4e51535557595a5b5c5e606165
39454b4f525457595a5c5e6061626467
3b484d515457595a5c5e606162636568
3b484e5255585a5c5e60616263656769
3f4b5154585a5c5e606162636466686a
3f4b5154585a5c5e606162636567696b
404c5256595b5d5f6162646668696b6d
435055595c5f6162646668696a6b6d70
48545a5e61636567696a6b6c6e707173
4b585e6265686a6c6e70717273757779
515d63676a6c6f7172747678797a7c7e
"""
LUT5_CODEBOOK_SHA256: str = hashlib.sha256(bytes.fromhex(LUT5_E4M3_HEX)).hexdigest()

# Global 512-byte 64x8 positive-normal FP8 E4M3 codebook V for Format v3 `lut4_silver`.
LUT4_E4M3_B64: str = (
    "O0tSVllbXmM8SVBUV1pcYkJOVFhbX2FkQE5TWFtfYmZCTlRZXGBiaEBMUlZaXF5jOUhPVFhaXGFC"
    "TlNWW11hZERRVVhaX2FjOUdOU1daXWA7SlFVWVteYUJMU1lcYGJjPUxSWFteYWM9S1JWWVxfYkZQ"
    "VllcXmFkQU1TV1pcYWVBTFJWW11gYkNNU1hbXmFlRFBVWVxfYmRDT1RXWlxgZUJQVVlcXmFmPElQ"
    "VFlcXmA9SlBTVllcYT9LUVRXWVthO0tSV1peYGRFT1NYW19hY0NNU1daXWJmOEdNUlZZW2A6SU9T"
    "V1pcXkBPVFhaXWBiP0tRVVlcX2NCTlVZW11gZTpKU1dZXmBkPUxSVlpcYGM6SlFVWFpcYEBKUVRX"
    "Wl1gPEpRVVlbXWJBS1FVWFpdYTtJT1NWWVtfPkxRVVhaXmA6SlBUWFtdYUBMUlZZW15hQ09UWFtd"
    "YGNBTFNXWl1gYjtJUVVYW11gOklQVFhbXmI+TFNXWl1hYz1LUldZXF9hOUdOU1dZW15BTFRYW15g"
    "YUNMUVRYWlxfP1BVWVteYmRCTlVZW11hY0BNUldaXWBhP05TWFxeYmM+TVJWWV1fZD9PVVpcX2Fj"
    "PUpRVVlbYGM8SlJXWl1gaUBNUlZZXWJqQlBUWFteYW08SlJWWl1hcENNUlZZXGByQUtRVllcYHY="
)
LUT4_CODEBOOK_SHA256: str = hashlib.sha256(base64.b64decode(LUT4_E4M3_B64)).hexdigest()


class ActivationDtype(StrEnum):
    """Single-path WxA16 activation contract (BF16 primary, FP16 thin fallback)."""

    BF16 = "bf16"
    FP16 = "fp16"


class FormatPrimitive(StrEnum):
    """Stable physical weight storage primitives decoupled from offline algorithms."""

    ESCAPE_INT6 = "escape_int6"
    QAT_MXFP4 = "qat_mxfp4"
    BITMAP_BF16_FP8 = "bitmap_bf16_fp8"
    PLAIN_INT = "plain_int"
    LUT5_SEL = "lut5_sel"
    LUT4_SILVER = "lut4_silver"


class ScaleGranularity(StrEnum):
    """Weight scaling granularity."""

    PER_CHANNEL = "per_channel"
    GROUP_32 = "group_32"
    GROUP_64 = "group_64"
    GROUP_128 = "group_128"
    GROUP_256 = "group_256"


@dataclass(frozen=True)
class LayerFormatSpec:
    """Physical format specification for a linear or MoE layer."""

    primitive: FormatPrimitive
    logical_bits: int = 6
    scale_granularity: ScaleGranularity = ScaleGranularity.PER_CHANNEL
    k_group: int = 256
    sinq_absorbed: bool = True
    use_hadamard: bool = False
    escape_value_bits: int = 8

    def __post_init__(self) -> None:
        if self.primitive is FormatPrimitive.LUT4_SILVER:
            if self.k_group not in VALID_LUT4_K_GROUPS:
                raise ValueError(
                    f"lut4_silver k_group must be one of {VALID_LUT4_K_GROUPS}, got {self.k_group}"
                )
            if self.use_hadamard:
                raise ValueError("lut4_silver forbids Hadamard rotation")
            if self.logical_bits != 4:
                raise ValueError(f"lut4_silver logical_bits must be 4, got {self.logical_bits}")
            return

        if self.primitive is FormatPrimitive.LUT5_SEL:
            if self.k_group not in VALID_LUT5_K_GROUPS:
                raise ValueError(
                    f"lut5_sel k_group must be one of {VALID_LUT5_K_GROUPS}, got {self.k_group}"
                )
            if self.use_hadamard:
                raise ValueError("lut5_sel forbids Hadamard rotation")
            if self.logical_bits not in (5, 6):
                raise ValueError(
                    f"lut5_sel logical_bits must be 5 (or default 6), got {self.logical_bits}"
                )
            return

        if self.k_group not in VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {self.k_group}")
        if self.primitive is FormatPrimitive.ESCAPE_INT6:
            if self.use_hadamard:
                raise ValueError(
                    "escape_int6 forbids Hadamard rotation (destroys heavy-tail low entropy)"
                )
            if self.logical_bits not in (6, 7):
                raise ValueError("escape_int6 logical_bits must be 6 or 7")
            if self.escape_value_bits not in (6, 8):
                raise ValueError("escape_int6 escape_value_bits must be 6 or 8")
        elif self.primitive is FormatPrimitive.BITMAP_BF16_FP8:
            if self.use_hadamard:
                raise ValueError("bitmap_bf16_fp8 forbids Hadamard rotation")
            if self.logical_bits not in (8, 16):
                raise ValueError("bitmap_bf16_fp8 logical_bits must be 8 (FP8) or 16 (BF16)")
        elif self.primitive is FormatPrimitive.QAT_MXFP4:
            if self.logical_bits != 4:
                raise ValueError("qat_mxfp4 logical_bits must be 4 (E2M1)")
            if self.scale_granularity is not ScaleGranularity.GROUP_32:
                raise ValueError("qat_mxfp4 requires group_32 (UE8M0) granularity")
        elif self.primitive is FormatPrimitive.PLAIN_INT:
            if not (4 <= self.logical_bits <= 8):
                raise ValueError("plain_int logical_bits must be in [4, 8]")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["primitive"] = self.primitive.value
        data["scale_granularity"] = self.scale_granularity.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerFormatSpec:
        primitive = FormatPrimitive(data["primitive"])
        if primitive is FormatPrimitive.LUT4_SILVER:
            k_group = int(data.get("k_group", 64))
            return cls(
                primitive=primitive,
                logical_bits=int(data.get("logical_bits", 4)),
                scale_granularity=ScaleGranularity(
                    data.get("scale_granularity", ScaleGranularity.GROUP_64.value)
                ),
                k_group=k_group,
                sinq_absorbed=bool(data.get("sinq_absorbed", False)),
                use_hadamard=bool(data.get("use_hadamard", False)),
                escape_value_bits=int(data.get("escape_value_bits", 8)),
            )

        if primitive is FormatPrimitive.LUT5_SEL:
            k_group = int(data.get("k_group", 32))
            default_gran = (
                ScaleGranularity.GROUP_32.value
                if k_group == 32
                else ScaleGranularity.GROUP_64.value
            )
            return cls(
                primitive=primitive,
                logical_bits=int(data.get("logical_bits", 5)),
                scale_granularity=ScaleGranularity(data.get("scale_granularity", default_gran)),
                k_group=k_group,
                sinq_absorbed=bool(data.get("sinq_absorbed", False)),
                use_hadamard=bool(data.get("use_hadamard", False)),
                escape_value_bits=int(data.get("escape_value_bits", 8)),
            )

        # Smooth backward compatibility: map legacy tile_k in {128, 256} and ignore legacy tile_m.
        if "k_group" in data:
            k_group = int(data["k_group"])
        elif "tile_k" in data and int(data["tile_k"]) in VALID_K_GROUPS:
            k_group = int(data["tile_k"])
        else:
            k_group = 256

        return cls(
            primitive=primitive,
            logical_bits=int(data.get("logical_bits", 6)),
            scale_granularity=ScaleGranularity(
                data.get("scale_granularity", ScaleGranularity.PER_CHANNEL.value)
            ),
            k_group=k_group,
            sinq_absorbed=bool(data.get("sinq_absorbed", True)),
            use_hadamard=bool(data.get("use_hadamard", False)),
            escape_value_bits=int(data.get("escape_value_bits", 8)),
        )


@dataclass(frozen=True)
class SuperExpertPolicy:
    """Reverse MoE mixed-precision policy for outlier-sensitive routed experts."""

    enabled: bool = False
    max_super_experts_per_layer: int = 4
    quantize_shared_experts: bool = True
    super_expert_primitive: FormatPrimitive = FormatPrimitive.BITMAP_BF16_FP8
    super_expert_indices: dict[str, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_super_experts_per_layer < 0:
            raise ValueError("max_super_experts_per_layer must be non-negative")
        for layer, ids in self.super_expert_indices.items():
            if len(ids) > self.max_super_experts_per_layer:
                raise ValueError(
                    f"layer {layer} has {len(ids)} super experts, "
                    f"exceeding max_super_experts_per_layer={self.max_super_experts_per_layer}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_super_experts_per_layer": self.max_super_experts_per_layer,
            "quantize_shared_experts": self.quantize_shared_experts,
            "super_expert_primitive": self.super_expert_primitive.value,
            "super_expert_indices": {k: list(v) for k, v in self.super_expert_indices.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuperExpertPolicy:
        return cls(
            enabled=bool(data.get("enabled", False)),
            max_super_experts_per_layer=int(data.get("max_super_experts_per_layer", 4)),
            quantize_shared_experts=bool(data.get("quantize_shared_experts", True)),
            super_expert_primitive=FormatPrimitive(
                data.get("super_expert_primitive", FormatPrimitive.BITMAP_BF16_FP8.value)
            ),
            super_expert_indices={
                str(k): [int(x) for x in v] for k, v in data.get("super_expert_indices", {}).items()
            },
        )


@dataclass(frozen=True)
class BitLoomConfig:
    """Top-level BitLoom IR checkpoint contract."""

    default_layer_spec: LayerFormatSpec
    activation_dtype: ActivationDtype = ActivationDtype.BF16
    online_packing: bool = False
    layer_overrides: dict[str, LayerFormatSpec] = field(default_factory=dict)
    super_expert_policy: SuperExpertPolicy = field(default_factory=SuperExpertPolicy)
    quant_method: str = "bitloom"
    format_version: str = FORMAT_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.quant_method != "bitloom":
            raise ValueError(f"quant_method must be 'bitloom', got {self.quant_method!r}")
        if self.format_version not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(
                f"unsupported format_version {self.format_version!r}; "
                f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
            )
        if self.format_version == FORMAT_VERSION_V2:
            specs_to_check: list[tuple[str, LayerFormatSpec]] = [
                ("default_layer_spec", self.default_layer_spec),
                *(
                    (f"layer_overrides[{name!r}]", spec)
                    for name, spec in self.layer_overrides.items()
                ),
            ]
            for label, spec in specs_to_check:
                if spec.primitive is FormatPrimitive.ESCAPE_INT6 and not (
                    spec.logical_bits == 7 and spec.escape_value_bits == 6
                ):
                    raise ValueError(
                        f"format_version {FORMAT_VERSION_V2!r} requires escape_int6 layers to "
                        f"use logical_bits=7 and escape_value_bits=6; {label} has "
                        f"logical_bits={spec.logical_bits}, "
                        f"escape_value_bits={spec.escape_value_bits}"
                    )

    def ensure_version(self, expected: str | Collection[str]) -> None:
        """Validate that ``self.format_version`` matches ``expected`` (single version or set)."""
        allowed = (expected,) if isinstance(expected, str) else tuple(expected)
        if not allowed:
            raise ValueError("expected format_version set must be non-empty")
        for ver in allowed:
            if ver not in SUPPORTED_FORMAT_VERSIONS:
                raise ValueError(
                    f"unknown expected format_version {ver!r}; "
                    f"supported versions: {SUPPORTED_FORMAT_VERSIONS!r}"
                )
        if self.format_version not in allowed:
            expected_desc = repr(allowed[0]) if len(allowed) == 1 else repr(allowed)
            raise ValueError(
                f"BitLoomConfig format_version mismatch: got {self.format_version!r}, "
                f"expected {expected_desc}"
            )

    def spec_for_layer(self, layer_name: str) -> LayerFormatSpec:
        """Resolve layer spec by exact match, then longest prefix match, then default."""
        if layer_name in self.layer_overrides:
            return self.layer_overrides[layer_name]
        best_prefix = ""
        best_spec: LayerFormatSpec | None = None
        for prefix, spec in self.layer_overrides.items():
            if layer_name.startswith(prefix) and len(prefix) > len(best_prefix):
                best_prefix = prefix
                best_spec = spec
        return best_spec if best_spec is not None else self.default_layer_spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "quant_method": self.quant_method,
            "activation_dtype": self.activation_dtype.value,
            "online_packing": self.online_packing,
            "default_layer_spec": self.default_layer_spec.to_dict(),
            "layer_overrides": {k: v.to_dict() for k, v in self.layer_overrides.items()},
            "super_expert_policy": self.super_expert_policy.to_dict(),
            "metadata": dict(self.metadata),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BitLoomConfig:
        meta = dict(data.get("metadata", {}))
        online_packing = (
            bool(data["online_packing"])
            if "online_packing" in data
            else bool(meta.get("online_packing", False))
        )
        return cls(
            format_version=str(data.get("format_version", FORMAT_VERSION)),
            quant_method=str(data.get("quant_method", "bitloom")),
            activation_dtype=ActivationDtype(
                data.get("activation_dtype", ActivationDtype.BF16.value)
            ),
            online_packing=online_packing,
            default_layer_spec=LayerFormatSpec.from_dict(data["default_layer_spec"]),
            layer_overrides={
                str(k): LayerFormatSpec.from_dict(v)
                for k, v in data.get("layer_overrides", {}).items()
            },
            super_expert_policy=SuperExpertPolicy.from_dict(data.get("super_expert_policy", {})),
            metadata=meta,
        )

    @classmethod
    def from_json(cls, payload: str) -> BitLoomConfig:
        return cls.from_dict(json.loads(payload))
