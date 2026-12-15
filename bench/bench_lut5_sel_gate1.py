#!/usr/bin/env python3
"""Gate 1 whole-model streaming evaluator for Selectable E4M3 LUT5.

Implements four Gate 1 verification components without touching production `packages/`:
  1. Exhaustive bit-exact algebra verification of the 256-byte `16x16` positive-normal
     FP8 E4M3 codebook `V`, including 0-ULP FP8/BF16 round-trip checks and exhaustive
     simulation of PTX `PRMT` + `LOP3` decode across all 65,536 4-nibble patterns x
     16 codebooks x 16 sign4 patterns.
  2. Exact physical byte ledger accounting for `lut5_sel`, `lut5_sel_g64`, `lut5_sel_z0`,
     `lut5_sel_g32_all`, and `int5_g64` (handling arbitrary `K` including `K % g != 0`
     with zero padding to 256, plus manifest-matched throat/passthrough/Super Expert
     bytes from Gold checkpoints).
  3. GPU streaming on-the-fly quantize-dequantize evaluator reusing
     `bench.bench_v2_matrix_accuracy` (`prepare_eval_samples`, `_score_hiddens_exact`,
     `validate_teacher_cache_metadata`) and `bitloom_kernels.quantize.sinq_normalize_torch`,
     with 1-step closed-form L2 row-scale refinement at 0 extra bits.
  4. Per-projection-family SQNR, outlier, zero-weight, and codebook usage telemetry.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import UserDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_GIB = float(1024**3)
_GB = float(10**9)

# 256-byte globally shared 16 x 16 positive-normal FP8 E4M3 codebook V.
LUT5_E4M3_HEX = """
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


@dataclass(frozen=True)
class VariantSpec:
    """Configuration for a Gate 1 fixed-width quantization variant."""

    name: str
    kind: str  # "lut5" or "int5"
    dense_group: int
    moe_group: int
    zero_slot: bool = False
    refine_l2: bool = True
    codebook_bytes: int = 256


VARIANT_SPECS: dict[str, VariantSpec] = {
    "lut5_sel": VariantSpec(
        name="lut5_sel",
        kind="lut5",
        dense_group=32,
        moe_group=64,
        zero_slot=False,
        refine_l2=True,
        codebook_bytes=256,
    ),
    "lut5_sel_g64": VariantSpec(
        name="lut5_sel_g64",
        kind="lut5",
        dense_group=64,
        moe_group=64,
        zero_slot=False,
        refine_l2=True,
        codebook_bytes=256,
    ),
    "lut5_sel_z0": VariantSpec(
        name="lut5_sel_z0",
        kind="lut5",
        dense_group=32,
        moe_group=64,
        zero_slot=True,
        refine_l2=True,
        codebook_bytes=256,
    ),
    "lut5_sel_g32_all": VariantSpec(
        name="lut5_sel_g32_all",
        kind="lut5",
        dense_group=32,
        moe_group=32,
        zero_slot=False,
        refine_l2=True,
        codebook_bytes=256,
    ),
    "int5_g64": VariantSpec(
        name="int5_g64",
        kind="int5",
        dense_group=64,
        moe_group=64,
        zero_slot=True,
        refine_l2=True,
        codebook_bytes=0,
    ),
}


# ---------------------------------------------------------------------------
# Part 1: Pure-NumPy FP8 E4M3 / BF16 Bit Conversion & Exhaustive PRMT+LOP3 Check
# ---------------------------------------------------------------------------


def parse_lut5_e4m3_bytes(hex_str: str = LUT5_E4M3_HEX) -> np.ndarray:
    """Parse the 256-byte `16x16` FP8 E4M3 codebook into a `(16, 16)` uint8 array."""
    raw = bytes.fromhex(hex_str)
    if len(raw) != 256:
        raise ValueError(f"Expected 256 codebook bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(16, 16).copy()


def make_lut5_z0_bytes(v_u8: np.ndarray | None = None) -> np.ndarray:
    """Create the zero-preserving `lut5_sel_z0` codebook replacing slot `a=0` with `0x00`."""
    base = parse_lut5_e4m3_bytes() if v_u8 is None else np.array(v_u8, dtype=np.uint8, copy=True)
    if base.shape != (16, 16):
        raise ValueError(f"Expected (16, 16) codebook, got {base.shape}")
    base[:, 0] = np.uint8(0x00)
    return base


def decode_e4m3fn_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3FN uint8 bytes to exact float32 values in pure NumPy."""
    arr = np.asarray(u8, dtype=np.uint8)
    sign = np.where((arr & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    exp = ((arr >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mant = (arr & np.uint8(0x07)).astype(np.int32)

    is_nan = (exp == 15) & (mant == 7)
    is_sub = exp == 0
    normal_val = np.ldexp(1.0 + mant.astype(np.float64) / 8.0, exp - 7)
    sub_val = np.ldexp(mant.astype(np.float64) / 8.0, -6)
    mag = np.where(is_sub, sub_val, normal_val).astype(np.float32)
    out = sign * mag
    return np.where(is_nan, np.float32(np.nan), out)


def f32_to_bf16_u16(val: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16 bit pattern in pure NumPy."""
    f32 = np.asarray(val, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    return np.where(is_nan, np.uint16(0x7FC0), bf16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Zero-extend BF16 uint16 bit patterns to exact float32 values."""
    bits = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32)


def e4m3_normal_u8_to_bf16_u16(fp8_u8: np.ndarray) -> np.ndarray:
    """Branchless PTX formula converting finite normal FP8 E4M3 bytes to BF16 uint16."""
    u = np.asarray(fp8_u8, dtype=np.uint16)
    return (
        (((u & np.uint16(0x7F)) << np.uint16(4)) + np.uint16(0x3C00))
        | ((u & np.uint16(0x80)) << np.uint16(8))
    ).astype(np.uint16)


def e4m3_z0_u8_to_bf16_u16(fp8_u8: np.ndarray) -> np.ndarray:
    """Zero-guarded formula converting normal-or-zero FP8 E4M3 bytes to BF16 uint16."""
    u = np.asarray(fp8_u8, dtype=np.uint16)
    normal = e4m3_normal_u8_to_bf16_u16(fp8_u8)
    is_zero = (u & np.uint16(0x7F)) == np.uint16(0)
    return np.where(is_zero, (u & np.uint16(0x80)) << np.uint16(8), normal).astype(np.uint16)


def ptx_prmt_b32_np(a: np.ndarray | int, b: np.ndarray | int, sel: np.ndarray) -> np.ndarray:
    """Exact bit-level simulator of NVIDIA PTX `prmt.b32` (default generic mode).

    Packs the 8 input bytes from `(a, b)` (`a` bytes 0..3, `b` bytes 4..7). For each
    output byte `k in 0..3`, nibble `c_k = (sel >> (4*k)) & 0xF` selects `idx = c_k & 7`;
    if bit 3 of `c_k` is set, output byte `k` is sign-extended from bit 7 of `bytes8[idx]`
    (`0xFF` if negative else `0x00`).
    """
    a_u32 = np.uint32(a)
    b_u32 = np.uint32(b)
    bytes8 = np.array(
        [
            (a_u32 >> np.uint32(0)) & np.uint32(0xFF),
            (a_u32 >> np.uint32(8)) & np.uint32(0xFF),
            (a_u32 >> np.uint32(16)) & np.uint32(0xFF),
            (a_u32 >> np.uint32(24)) & np.uint32(0xFF),
            (b_u32 >> np.uint32(0)) & np.uint32(0xFF),
            (b_u32 >> np.uint32(8)) & np.uint32(0xFF),
            (b_u32 >> np.uint32(16)) & np.uint32(0xFF),
            (b_u32 >> np.uint32(24)) & np.uint32(0xFF),
        ],
        dtype=np.uint32,
    )
    sel_u32 = np.asarray(sel, dtype=np.uint32)
    out = np.zeros_like(sel_u32, dtype=np.uint32)
    for k in range(4):
        nib = (sel_u32 >> np.uint32(4 * k)) & np.uint32(0xF)
        idx = nib & np.uint32(0x7)
        val = bytes8[idx]
        sign_ext = (nib & np.uint32(0x8)) != np.uint32(0)
        ext_byte = np.where(
            (val & np.uint32(0x80)) != np.uint32(0), np.uint32(0xFF), np.uint32(0x00)
        )
        byte_k = np.where(sign_ext, ext_byte, val)
        out |= byte_k << np.uint32(8 * k)
    return out


def verify_codebook_exactness(v_u8: np.ndarray | None = None) -> dict[str, Any]:
    """Verify all 256 codebook entries are positive, normal, finite, and 0-ULP in FP8 & BF16."""
    table = parse_lut5_e4m3_bytes() if v_u8 is None else np.asarray(v_u8, dtype=np.uint8)
    if table.shape != (16, 16):
        raise ValueError(f"Expected (16, 16) codebook, got {table.shape}")

    if bool(np.any((table & np.uint8(0x80)) != 0)):
        raise AssertionError("Codebook contains negative E4M3 entry")
    exps = (table >> np.uint8(3)) & np.uint8(0x0F)
    mants = table & np.uint8(0x07)
    if bool(np.any(exps == 0)):
        raise AssertionError("Codebook contains zero or subnormal E4M3 entry")
    if bool(np.any((exps == 15) & (mants == 7))):
        raise AssertionError("Codebook contains E4M3 NaN (0x7f)")

    vals_f32 = decode_e4m3fn_u8_to_f32(table)
    if not bool(np.all(np.isfinite(vals_f32) & (vals_f32 > 0.0))):
        raise AssertionError("Decoded codebook values are not strictly positive finite")
    if not bool(np.all(np.diff(vals_f32, axis=1) > 0.0)):
        raise AssertionError("Codebook rows must be strictly increasing")

    # 0-ULP BF16 round-trip for both positive and negative signs.
    for sign_mask, sign_val in (
        (np.uint8(0x00), np.float32(1.0)),
        (np.uint8(0x80), np.float32(-1.0)),
    ):
        signed_u8 = table | sign_mask
        signed_f32 = vals_f32 * sign_val
        bf16_ref = f32_to_bf16_u16(signed_f32)
        bf16_fast = e4m3_normal_u8_to_bf16_u16(signed_u8)
        if not np.array_equal(bf16_ref, bf16_fast):
            raise AssertionError(f"BF16 bit mismatch for sign_mask=0x{int(sign_mask):02x}")
        rt_f32 = bf16_u16_to_f32(bf16_fast)
        if not np.array_equal(rt_f32.view(np.uint32), signed_f32.view(np.uint32)):
            raise AssertionError("BF16 -> FP32 round-trip is not 0-ULP exact")

    return {
        "entries": 256,
        "all_positive_normal_finite": True,
        "strictly_increasing_rows": True,
        "min_val": float(vals_f32.min()),
        "max_val": float(vals_f32.max()),
        "fp8_bf16_0ulp_exact": True,
    }


def verify_prmt_lop3_exhaustive(
    v_u8: np.ndarray | None = None,
    *,
    include_zero: bool = False,
) -> dict[str, Any]:
    """Exhaustively verify PRMT+LOP3 decode over all 65,536 x 16 x 16 = 16,777,216 states."""
    if v_u8 is None:
        table = make_lut5_z0_bytes() if include_zero else parse_lut5_e4m3_bytes()
    else:
        table = np.asarray(v_u8, dtype=np.uint8)
    if table.shape != (16, 16):
        raise ValueError(f"Expected (16, 16) codebook, got {table.shape}")

    # All 65,536 4-nibble patterns (n0 at bits 0..3, ..., n3 at bits 12..15).
    nibbles = np.arange(65536, dtype=np.uint32)
    j = nibbles & np.uint32(0x7777)
    mask = ptx_prmt_b32_np(0x80808080, 0x80808080, nibbles)
    not_mask = (~mask) & np.uint32(0xFFFFFFFF)

    n0 = (nibbles >> np.uint32(0)) & np.uint32(0xF)
    n1 = (nibbles >> np.uint32(4)) & np.uint32(0xF)
    n2 = (nibbles >> np.uint32(8)) & np.uint32(0xF)
    n3 = (nibbles >> np.uint32(12)) & np.uint32(0xF)

    # All 16 4-bit sign patterns mapped via `(sign4 * 0x10204080) & 0x80808080`.
    sign4 = np.arange(16, dtype=np.uint32)
    sign_words = ((sign4 * np.uint32(0x10204080)) & np.uint32(0x80808080)).astype(np.uint32)
    expected_sign_words = (
        (((sign4 >> np.uint32(0)) & np.uint32(1)) << np.uint32(7))
        | (((sign4 >> np.uint32(1)) & np.uint32(1)) << np.uint32(15))
        | (((sign4 >> np.uint32(2)) & np.uint32(1)) << np.uint32(23))
        | (((sign4 >> np.uint32(3)) & np.uint32(1)) << np.uint32(31))
    )
    if not np.array_equal(sign_words, expected_sign_words):
        raise AssertionError("sign4 * 0x10204080 & 0x80808080 did not match expected sign bits")

    # Precompute expected BF16 uint16 for every possible signed E4M3 byte in `table` (with +/-).
    bf16_conv = e4m3_z0_u8_to_bf16_u16 if include_zero else e4m3_normal_u8_to_bf16_u16

    checked_packs = 0
    for u in range(16):
        row = table[u]
        t0, t1, t2, t3 = np.frombuffer(row.tobytes(), dtype="<u4")
        lo = ptx_prmt_b32_np(int(t0), int(t1), j)
        hi = ptx_prmt_b32_np(int(t2), int(t3), j)
        mag = (lo & not_mask) | (hi & mask)

        gt_mag = (
            row[n0].astype(np.uint32)
            | (row[n1].astype(np.uint32) << np.uint32(8))
            | (row[n2].astype(np.uint32) << np.uint32(16))
            | (row[n3].astype(np.uint32) << np.uint32(24))
        )
        if not np.array_equal(mag, gt_mag):
            raise AssertionError(f"PRMT+LOP3 magnitude mismatch on codebook row u={u}")

        # Combine with ALL 16 sign4 patterns -> shape (16, 65536) uint32 = 1,048,576 4-weight packs.
        fp8_words = mag[None, :] | sign_words[:, None]
        gt_fp8_words = gt_mag[None, :] | expected_sign_words[:, None]
        if not np.array_equal(fp8_words, gt_fp8_words):
            raise AssertionError(f"Signed FP8 pack mismatch on codebook row u={u}")

        # Verify BF16 bit-exactness for every single byte in the (16, 65536, 4) pack.
        fp8_bytes = fp8_words.view(np.uint8)
        bf16_fast = bf16_conv(fp8_bytes)
        gt_f32 = decode_e4m3fn_u8_to_f32(fp8_bytes)
        bf16_ref = f32_to_bf16_u16(gt_f32)
        if not np.array_equal(bf16_fast, bf16_ref):
            raise AssertionError(f"BF16 bit mismatch on codebook row u={u}")
        checked_packs += int(fp8_words.size)

    return {
        "nibble_patterns": 65536,
        "codebooks": 16,
        "sign_patterns": 16,
        "total_4weight_packs_checked": checked_packs,
        "total_weights_checked": checked_packs * 4,
        "include_zero": include_zero,
        "fp8_bit_exact": True,
        "bf16_bit_exact": True,
    }


# ---------------------------------------------------------------------------
# Part 2: Exact Physical Byte Ledger & Gold Protection Manifest Parity
# ---------------------------------------------------------------------------


def compute_tensor_physical_bytes(
    rows: int,
    cols: int,
    *,
    variant: str,
    group_size: int,
    has_input_scale: bool,
) -> dict[str, Any]:
    """Compute exact physical weight bytes for a 2D `[N, K]` matrix without K-to-256 padding.

    Payload storage:
      - 4-bit magnitude/low plane: `rows * ceil(cols / 2)` bytes
      - 1-bit sign/high plane:     `rows * ceil(cols / 8)` bytes
      - Group metadata (`num_groups = ceil(cols / group_size)`):
          * `lut5_*`: 4-bit codebook selector -> `ceil(rows * num_groups * 4 / 8)` bytes
          * `int5_*`: 8-bit FP8 E4M3 group scale -> `rows * num_groups` bytes
      - FP32 row scale:            `4 * rows` bytes
      - Optional BF16 input scale: `2 * cols` bytes (when `has_input_scale=True`)
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive, got ({rows}, {cols})")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {tuple(VARIANT_SPECS)}")

    spec = VARIANT_SPECS[variant]
    num_groups = (cols + group_size - 1) // group_size
    mag_bytes = rows * ((cols + 1) // 2)
    sign_bytes = rows * ((cols + 7) // 8)
    if spec.kind == "lut5":
        group_meta_bytes = (rows * num_groups * 4 + 7) // 8
    else:
        group_meta_bytes = rows * num_groups
    row_scale_bytes = 4 * rows
    input_scale_bytes = 2 * cols if has_input_scale else 0
    total_bytes = mag_bytes + sign_bytes + group_meta_bytes + row_scale_bytes + input_scale_bytes
    numel = rows * cols
    return {
        "rows": rows,
        "cols": cols,
        "numel": numel,
        "group_size": group_size,
        "num_groups": num_groups,
        "partial_last_group": (cols % group_size) != 0,
        "mag_bytes": mag_bytes,
        "sign_bytes": sign_bytes,
        "group_meta_bytes": group_meta_bytes,
        "row_scale_bytes": row_scale_bytes,
        "input_scale_bytes": input_scale_bytes,
        "total_bytes": total_bytes,
        "bpw": (total_bytes * 8.0) / float(numel),
    }


def load_gold_protection_spec(gold_dir: Path) -> dict[str, Any]:
    """Load exact lossy tensor list, Super Expert IDs, and non-lossy GPU bytes from Gold v2."""
    from bitloom_packer.safetensors_io import iter_safetensors_entries  # noqa: PLC0415

    gold_dir = Path(gold_dir)
    manifest = json.loads((gold_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    bcfg = json.loads((gold_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    summary = manifest.get("summary") or {}

    dense_specs: dict[str, dict[str, Any]] = {}
    for item in manifest.get("dense_layers", []):
        dense_specs[str(item["tensor"])] = {
            "prefix": str(item["prefix"]),
            "layer_type": str(item.get("layer_type", "unknown")),
            "shape": tuple(int(x) for x in item["shape"]),
            "has_input_scale": bool(item.get("has_input_scale", False)),
            "gold_packed_bytes": int(item.get("packed_bytes", 0)),
            "gold_sqnr_db": float(item["sqnr_db"]) if item.get("sqnr_db") is not None else None,
        }

    moe_specs: dict[str, dict[str, Any]] = {}
    se_policy = (bcfg.get("super_expert_policy") or {}).get("super_expert_indices") or {}
    for item in manifest.get("moe_layers", []):
        pref = str(item["prefix"])
        se_ids = sorted(int(x) for x in item.get("super_expert_ids", se_policy.get(pref, [])))
        moe_specs[pref] = {
            "num_experts": int(item["num_experts"]),
            "hidden_size": int(item["hidden_size"]),
            "intermediate_size": int(item["intermediate_size"]),
            "super_expert_ids": se_ids,
            "gold_packed_bytes": int(item.get("packed_bytes", 0)),
        }

    # Separate MoE Super Expert bytes from lossy MoE backbone bytes via safetensors headers.
    moe_backbone_bytes = 0
    moe_super_bytes = 0
    if moe_specs:
        for ent in iter_safetensors_entries(gold_dir):
            if ".experts." not in ent.name:
                continue
            nbytes = int(ent.data_offsets[1] - ent.data_offsets[0])
            if "super" in ent.name or any(
                s in ent.name for s in ("sign_mant", "exp_bitmap", "exp_dict", "escape_exps")
            ):
                moe_super_bytes += nbytes
            else:
                moe_backbone_bytes += nbytes

    embed_packed_bytes = int(summary.get("embed_packed_bytes") or 0)
    bitmap_linear_packed_bytes = int(summary.get("bitmap_linear_packed_bytes") or 0)
    passthrough_bytes = int(summary.get("passthrough_gpu_resident_bytes") or 0)
    fixed_non_lossy_bytes = (
        embed_packed_bytes + bitmap_linear_packed_bytes + passthrough_bytes + moe_super_bytes
    )

    gold_dense_bytes = int(summary.get("dense_packed_bytes") or 0)
    gold_dense_params = int(summary.get("dense_params") or 0)
    gold_moe_bb_params = int(summary.get("moe_backbone_params") or 0)
    gold_lossy_bytes = gold_dense_bytes + moe_backbone_bytes
    gold_lossy_params = gold_dense_params + gold_moe_bb_params
    gold_gpu_bytes = int(
        summary.get("gpu_resident_bytes") or (fixed_non_lossy_bytes + gold_lossy_bytes)
    )

    return {
        "dense_specs": dense_specs,
        "moe_specs": moe_specs,
        "fixed_non_lossy_bytes": fixed_non_lossy_bytes,
        "embed_packed_bytes": embed_packed_bytes,
        "bitmap_linear_packed_bytes": bitmap_linear_packed_bytes,
        "passthrough_bytes": passthrough_bytes,
        "moe_super_bytes": moe_super_bytes,
        "gold_dense_bytes": gold_dense_bytes,
        "gold_moe_backbone_bytes": moe_backbone_bytes,
        "gold_lossy_bytes": gold_lossy_bytes,
        "gold_lossy_params": gold_lossy_params,
        "gold_true_lossy_bpw": (
            (gold_lossy_bytes * 8.0) / float(gold_lossy_params) if gold_lossy_params > 0 else 0.0
        ),
        "gold_gpu_resident_bytes": gold_gpu_bytes,
        "gold_gpu_resident_gib": gold_gpu_bytes / _GIB,
        "total_packed_params": int(summary.get("total_packed_params") or 0),
    }


def classify_projection_family(
    tensor_name: str,
    *,
    model_slug: str,
    layer_types: Sequence[str] | None = None,
) -> str:
    """Classify a quantized tensor into a reporting projection family."""
    if ".experts.gate_up_proj" in tensor_name:
        return "MoE W13"
    if ".experts.down_proj" in tensor_name:
        return "MoE W2"
    if ".mlp." in tensor_name:
        return "Dense MLP"
    if ".linear_attn." in tensor_name:
        return "GDN"
    if ".self_attn." in tensor_name:
        if model_slug == "gemma4-26b" and layer_types is not None:
            parts = tensor_name.split(".layers.")
            if len(parts) == 2:
                idx_str = parts[1].split(".", 1)[0]
                if idx_str.isdigit():
                    lidx = int(idx_str)
                    if 0 <= lidx < len(layer_types) and layer_types[lidx] == "sliding_attention":
                        return "Sliding-Attn"
        return "Attention"
    return "Other"


# ---------------------------------------------------------------------------
# Part 2B: PyTorch Quantizers (`lut5_sel`, `lut5_sel_z0`, `int5_g64`)
# ---------------------------------------------------------------------------


def _sinq_col_scales_bf16_torch(
    weight: Any,
    *,
    num_iters: int = 8,
) -> Any:
    """Compute BF16-rounded SINQ column scales matching `sinq_normalize_torch`."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.quantize import sinq_normalize_torch  # noqa: PLC0415

    res = sinq_normalize_torch(weight, num_iters=num_iters)
    return res.col_scales.to(dtype=torch.bfloat16).to(dtype=torch.float32)


def _sinq_col_scales_bf16_batched_torch(
    weights_3d: Any,
    *,
    num_iters: int = 8,
    eps: float = 1e-6,
    rel_eps: float = 1e-2,
) -> Any:
    """Batched SINQ column scales over `[E, N, K]` matching `sinq_normalize_torch` per expert."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        cur = weights_3d.detach().to(dtype=torch.float32).clone()
        num_e, rows, cols = cur.shape
        dev = cur.device
        row_scales64 = torch.ones((num_e, rows), dtype=torch.float64, device=dev)
        col_scales64 = torch.ones((num_e, cols), dtype=torch.float64, device=dev)
        active_rows = torch.zeros((num_e, rows), dtype=torch.bool, device=dev)
        active_cols = torch.zeros((num_e, cols), dtype=torch.bool, device=dev)
        ones_r64 = torch.ones_like(row_scales64)
        ones_c64 = torch.ones_like(col_scales64)

        for _ in range(num_iters):
            r_mean64 = cur.mean(dim=2, dtype=torch.float64)
            r_diff = cur - r_mean64.to(dtype=torch.float32).unsqueeze(2)
            r_diff.square_()
            r_stat64 = r_diff.mean(dim=2, dtype=torch.float64).sqrt()
            r_rms64 = torch.hypot(r_stat64, r_mean64)
            active_rows |= r_rms64 > eps
            r_smin = torch.clamp(r_rms64 * rel_eps, min=eps)
            r_sc64 = torch.where(r_rms64 > eps, torch.maximum(r_stat64, r_smin), ones_r64)
            cur.div_(r_sc64.to(dtype=torch.float32).unsqueeze(2))
            row_scales64.mul_(r_sc64)

            c_mean64 = cur.mean(dim=1, dtype=torch.float64)
            c_diff = cur - c_mean64.to(dtype=torch.float32).unsqueeze(1)
            c_diff.square_()
            c_stat64 = c_diff.mean(dim=1, dtype=torch.float64).sqrt()
            c_rms64 = torch.hypot(c_stat64, c_mean64)
            active_cols |= c_rms64 > eps
            c_smin = torch.clamp(c_rms64 * rel_eps, min=eps)
            c_sc64 = torch.where(c_rms64 > eps, torch.maximum(c_stat64, c_smin), ones_c64)
            cur.div_(c_sc64.to(dtype=torch.float32).unsqueeze(1))
            col_scales64.mul_(c_sc64)

        # Match sinq_normalize_torch auto recenter check per expert.
        for e in range(num_e):
            if bool(active_rows[e].any().item()) and bool(active_cols[e].any().item()):
                ar = row_scales64[e, active_rows[e]]
                ac = col_scales64[e, active_cols[e]]
                max_sc = max(float(ar.amax().item()), float(ac.amax().item()))
                min_sc = min(float(ar.amin().item()), float(ac.amin().item()))
                if max_sc > 1e6 or min_sc < 1e-6:
                    mlr = float(torch.log(ar).mean().item())
                    mlc = float(torch.log(ac).mean().item())
                    a = math.exp(0.5 * (mlc - mlr))
                    col_scales64[e] = torch.where(active_cols[e], col_scales64[e] / a, ones_c64[e])

        return col_scales64.to(dtype=torch.float32).to(dtype=torch.bfloat16).to(dtype=torch.float32)


def _build_lut5_table_torch(device: Any, *, zero_slot: bool = False) -> Any:
    """Return `(16, 16)` float32 codebook tensor on `device` from exact E4M3 bytes."""
    import torch  # noqa: PLC0415

    v_u8 = make_lut5_z0_bytes() if zero_slot else parse_lut5_e4m3_bytes()
    v_f32 = decode_e4m3fn_u8_to_f32(v_u8)
    return torch.from_numpy(v_f32).to(device=device, dtype=torch.float32).contiguous()


def _build_e4m3_pos_table_torch(device: Any) -> Any:
    """Return all 126 positive finite FP8 E4M3FN values sorted ascending on `device`."""
    import torch  # noqa: PLC0415

    u8 = np.arange(1, 0x7F, dtype=np.uint8)
    vals = decode_e4m3fn_u8_to_f32(u8)
    return torch.from_numpy(vals).to(device=device, dtype=torch.float32).contiguous()


def quantize_dequantize_lut5_torch(
    weight: Any,
    col_scales: Any,
    *,
    group_size: int,
    zero_slot: bool = False,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 5,
    chunk_rows: int = 256,
    v_table: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Quantize and dequantize 2D `[N, K]` weight with Selectable E4M3 LUT5.

    Supports arbitrary `K` (including `K % group_size != 0` via masked partial last group),
    exact BF16-rounded SINQ column scales `c_j`, per-row scale grid search `2^(j/16)`,
    and 1-step closed-form L2 row-scale refinement at 0 extra bits.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    v_t = _build_lut5_table_torch(dev, zero_slot=zero_slot) if v_table is None else v_table
    h_t = (0.5 * (v_t[:, 1:] + v_t[:, :-1])).contiguous()  # [16, 15]

    with torch.no_grad():
        w_f32 = weight.to(dtype=torch.float32)
        c_f32 = col_scales.to(device=dev, dtype=torch.bfloat16).to(dtype=torch.float32)
        abs_w = w_f32.abs()
        x_full = abs_w / c_f32.unsqueeze(0)

        pad_k = (group_size - (cols % group_size)) % group_size
        k_pad = cols + pad_k
        num_groups = k_pad // group_size
        c_pad = F.pad(c_f32, (0, pad_k), value=0.0) if pad_k > 0 else c_f32

        # RMS row reference over true K columns (never diluted by padding).
        row_rms = x_full.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-20) / 16.0

        out = torch.empty((rows, cols), dtype=torch.float32, device=dev)
        sig_sum = 0.0
        err_sum = 0.0
        err_pre_sum = 0.0
        max_abs_err = 0.0
        exact_zeros = int((w_f32 == 0.0).sum().item())
        near_zeros = int((abs_w < 1e-4).sum().item())
        near_zero_err_sum = 0.0
        codebook_counts = torch.zeros((16,), dtype=torch.int64, device=dev)

        j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max)]

        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            bsz = r1 - r0
            w_c = w_f32[r0:r1]
            abs_c = abs_w[r0:r1]
            x_c = x_full[r0:r1]
            r_c = row_rms[r0:r1]

            if pad_k > 0:
                abs_pad = F.pad(abs_c, (0, pad_k), value=0.0)
                x_pad = F.pad(x_c, (0, pad_k), value=0.0)
            else:
                abs_pad = abs_c
                x_pad = x_c

            best_loss = torch.full((bsz, 1), float("inf"), dtype=torch.float32, device=dev)
            best_u = torch.zeros((bsz, num_groups), dtype=torch.int64, device=dev)
            best_s = torch.ones((bsz, 1), dtype=torch.float32, device=dev)

            for mult in j_exps:
                s = r_c * mult  # [B, 1]
                z_flat = (x_pad / s).reshape(1, -1).expand(16, -1).contiguous()
                idx = torch.searchsorted(h_t, z_flat)  # [16, B*K_pad]
                q = (
                    v_t.gather(1, idx).view(16, bsz, k_pad)
                    * s.unsqueeze(0)
                    * c_pad.view(1, 1, k_pad)
                )
                diff = q - abs_pad.unsqueeze(0)
                e = diff.square().view(16, bsz, num_groups, group_size).sum(dim=-1)  # [16, B, G]
                min_e, arg_u = e.min(dim=0)  # [B, G]
                loss = min_e.sum(dim=1, keepdim=True)  # [B, 1]
                better = loss < best_loss
                best_loss = torch.where(better, loss, best_loss)
                best_s = torch.where(better, s, best_s)
                best_u = torch.where(better, arg_u, best_u)

            # Reconstruct exact winning (best_u, best_a) unit magnitudes for this chunk.
            codebook_counts += torch.bincount(best_u.reshape(-1), minlength=16)
            h_sel = h_t[best_u]  # [B, G, 15]
            v_sel = v_t[best_u]  # [B, G, 16]
            z_best = (x_pad / best_s).view(bsz, num_groups, group_size).contiguous()
            a_best = torch.searchsorted(h_sel, z_best)  # [B, G, g]
            v_mag = v_sel.gather(2, a_best).view(bsz, k_pad)[:, :cols]  # [B, cols]
            q_unit = v_mag * c_f32.unsqueeze(0)  # [B, cols]

            y_pre = torch.copysign(q_unit * best_s, w_c)
            diff_pre = w_c.to(torch.float64) - y_pre.to(torch.float64)
            err_pre_sum += float((diff_pre * diff_pre).sum().item())

            if refine_l2:
                num64 = (abs_c.to(torch.float64) * q_unit.to(torch.float64)).sum(
                    dim=1, keepdim=True
                )
                den64 = (q_unit.to(torch.float64) * q_unit.to(torch.float64)).sum(
                    dim=1, keepdim=True
                )
                s_ref = torch.where(den64 > 0.0, (num64 / den64).to(torch.float32), best_s)
                y_chunk = torch.copysign(q_unit * s_ref, w_c)
            else:
                y_chunk = y_pre

            out[r0:r1] = y_chunk

            w64 = w_c.to(torch.float64)
            y64 = y_chunk.to(torch.float64)
            diff64 = w64 - y64
            sig_sum += float((w64 * w64).sum().item())
            err_sum += float((diff64 * diff64).sum().item())
            c_max_err = float(diff64.abs().amax().item())
            if c_max_err > max_abs_err:
                max_abs_err = c_max_err
            nz_mask = abs_c < 1e-4
            if bool(nz_mask.any().item()):
                near_zero_err_sum += float((diff64[nz_mask] ** 2).sum().item())

        sqnr_db = (
            10.0 * math.log10(sig_sum / err_sum)
            if err_sum > 0.0 and sig_sum > 0.0
            else float("inf")
        )
        sqnr_pre_db = (
            10.0 * math.log10(sig_sum / err_pre_sum)
            if err_pre_sum > 0.0 and sig_sum > 0.0
            else float("inf")
        )
        stats = {
            "numel": rows * cols,
            "signal_power": sig_sum,
            "error_power": err_sum,
            "error_power_pre_refine": err_pre_sum,
            "sqnr_db": sqnr_db,
            "sqnr_db_pre_refine": sqnr_pre_db,
            "max_abs_err": max_abs_err,
            "exact_zeros": exact_zeros,
            "near_zeros": near_zeros,
            "near_zero_err_power": near_zero_err_sum,
            "codebook_counts": [int(v) for v in codebook_counts.cpu().tolist()],
        }
        return out, stats


def quantize_dequantize_int5_g64_torch(
    weight: Any,
    col_scales: Any,
    *,
    group_size: int = 64,
    refine_l2: bool = True,
    chunk_rows: int = 512,
    e4m3_table: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Cheap control: signed INT5 `[-16, 15]` + FP8 E4M3 per-group-64 micro-scale + SINQ."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    e4m3_t = _build_e4m3_pos_table_torch(dev) if e4m3_table is None else e4m3_table
    n_e4m3 = int(e4m3_t.numel())

    with torch.no_grad():
        w_f32 = weight.to(dtype=torch.float32)
        c_f32 = col_scales.to(device=dev, dtype=torch.bfloat16).to(dtype=torch.float32)
        x_full = w_f32 / c_f32.unsqueeze(0)

        pad_k = (group_size - (cols % group_size)) % group_size
        k_pad = cols + pad_k
        num_groups = k_pad // group_size
        c_pad = F.pad(c_f32, (0, pad_k), value=0.0) if pad_k > 0 else c_f32

        # Row scale places largest non-clipping group scale near E4M3 max (448.0).
        row_amax = x_full.abs().amax(dim=1, keepdim=True).clamp_min(1e-20)
        s_row_init = row_amax / (15.0 * 448.0)

        offsets = list(range(-10, 3))  # 13 discrete E4M3 scale candidates around absmax
        out = torch.empty((rows, cols), dtype=torch.float32, device=dev)
        sig_sum = 0.0
        err_sum = 0.0
        err_pre_sum = 0.0
        max_abs_err = 0.0
        exact_zeros = int((w_f32 == 0.0).sum().item())
        near_zeros = int((w_f32.abs() < 1e-4).sum().item())
        near_zero_err_sum = 0.0

        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            bsz = r1 - r0
            w_c = w_f32[r0:r1]
            x_c = x_full[r0:r1]
            s_c = s_row_init[r0:r1]  # [B, 1]

            if pad_k > 0:
                w_pad = F.pad(w_c, (0, pad_k), value=0.0)
                x_pad = F.pad(x_c, (0, pad_k), value=0.0)
            else:
                w_pad = w_c
                x_pad = x_c

            x_g = x_pad.view(bsz, num_groups, group_size)
            w_g = w_pad.view(bsz, num_groups, group_size)
            c_g = c_pad.view(1, num_groups, group_size)

            pos_max = x_g.amax(dim=-1).clamp_min(0.0) / 15.0
            neg_max = (-x_g.amin(dim=-1)).clamp_min(0.0) / 16.0
            req_delta = torch.maximum(pos_max, neg_max) / s_c  # [B, G]
            idx0 = torch.searchsorted(e4m3_t, req_delta).clamp(0, n_e4m3 - 1)

            best_g_err = torch.full(
                (bsz, num_groups), float("inf"), dtype=torch.float32, device=dev
            )
            best_q_unit = torch.zeros_like(x_g)

            for off in offsets:
                cand_idx = (idx0 + off).clamp(0, n_e4m3 - 1)
                delta = e4m3_t[cand_idx]  # [B, G]
                step = (s_c * delta).unsqueeze(-1)  # [B, G, 1]
                q_int = torch.round(x_g / step).clamp(-16.0, 15.0)
                q_u = q_int * delta.unsqueeze(-1) * c_g
                rec = q_u * s_c.unsqueeze(-1)
                g_err = (rec - w_g).square().sum(dim=-1)  # [B, G]
                better = g_err < best_g_err
                best_g_err = torch.where(better, g_err, best_g_err)
                best_q_unit = torch.where(better.unsqueeze(-1), q_u, best_q_unit)

            q_unit = best_q_unit.view(bsz, k_pad)[:, :cols]
            y_pre = q_unit * s_c
            diff_pre = w_c.to(torch.float64) - y_pre.to(torch.float64)
            err_pre_sum += float((diff_pre * diff_pre).sum().item())

            if refine_l2:
                num64 = (w_c.to(torch.float64) * q_unit.to(torch.float64)).sum(dim=1, keepdim=True)
                den64 = (q_unit.to(torch.float64) * q_unit.to(torch.float64)).sum(
                    dim=1, keepdim=True
                )
                s_ref = torch.where(den64 > 0.0, (num64 / den64).to(torch.float32), s_c)
                y_chunk = q_unit * s_ref
            else:
                y_chunk = y_pre

            out[r0:r1] = y_chunk

            w64 = w_c.to(torch.float64)
            y64 = y_chunk.to(torch.float64)
            diff64 = w64 - y64
            sig_sum += float((w64 * w64).sum().item())
            err_sum += float((diff64 * diff64).sum().item())
            c_max_err = float(diff64.abs().amax().item())
            if c_max_err > max_abs_err:
                max_abs_err = c_max_err
            nz_mask = w_c.abs() < 1e-4
            if bool(nz_mask.any().item()):
                near_zero_err_sum += float((diff64[nz_mask] ** 2).sum().item())

        sqnr_db = (
            10.0 * math.log10(sig_sum / err_sum)
            if err_sum > 0.0 and sig_sum > 0.0
            else float("inf")
        )
        sqnr_pre_db = (
            10.0 * math.log10(sig_sum / err_pre_sum)
            if err_pre_sum > 0.0 and sig_sum > 0.0
            else float("inf")
        )
        stats = {
            "numel": rows * cols,
            "signal_power": sig_sum,
            "error_power": err_sum,
            "error_power_pre_refine": err_pre_sum,
            "sqnr_db": sqnr_db,
            "sqnr_db_pre_refine": sqnr_pre_db,
            "max_abs_err": max_abs_err,
            "exact_zeros": exact_zeros,
            "near_zeros": near_zeros,
            "near_zero_err_power": near_zero_err_sum,
            "codebook_counts": [],
        }
        return out, stats


def quantize_dequantize_lut5_numpy(
    weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    group_size: int,
    zero_slot: bool = False,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy CPU reference quantize-dequantize for Selectable E4M3 LUT5."""
    w_f32 = np.asarray(weight, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    c_f32 = bf16_u16_to_f32(f32_to_bf16_u16(np.asarray(col_scales, dtype=np.float32)))
    v_u8 = make_lut5_z0_bytes() if zero_slot else parse_lut5_e4m3_bytes()
    v_np = decode_e4m3fn_u8_to_f32(v_u8)  # [16, 16]
    h_np = 0.5 * (v_np[:, 1:] + v_np[:, :-1])  # [16, 15]

    abs_w = np.abs(w_f32)
    x_full = abs_w / c_f32[None, :]
    pad_k = (group_size - (cols % group_size)) % group_size
    k_pad = cols + pad_k
    num_groups = k_pad // group_size
    if pad_k > 0:
        abs_pad = np.pad(abs_w, ((0, 0), (0, pad_k)), mode="constant")
        x_pad = np.pad(x_full, ((0, 0), (0, pad_k)), mode="constant")
        c_pad = np.pad(c_f32, (0, pad_k), mode="constant")
    else:
        abs_pad = abs_w
        x_pad = x_full
        c_pad = c_f32

    row_rms = np.maximum(np.sqrt(np.mean(x_full * x_full, axis=1, keepdims=True)), 1e-20) / 16.0
    best_loss = np.full((rows, 1), np.inf, dtype=np.float32)
    best_u = np.zeros((rows, num_groups), dtype=np.int64)
    best_s = np.ones((rows, 1), dtype=np.float32)

    for j in range(j_min, j_max):
        s = (row_rms * (2.0 ** (j / 16.0))).astype(np.float32)
        z = x_pad / s  # [N, K_pad]
        err_g = np.empty((16, rows, num_groups), dtype=np.float32)
        for u in range(16):
            idx = np.searchsorted(h_np[u], z, side="left")
            q = v_np[u][idx] * s * c_pad[None, :]
            diff = q - abs_pad
            err_g[u] = (diff * diff).reshape(rows, num_groups, group_size).sum(axis=-1)
        arg_u = np.argmin(err_g, axis=0)
        min_e = np.min(err_g, axis=0)
        loss = min_e.sum(axis=1, keepdims=True)
        better = loss < best_loss
        best_loss = np.where(better, loss, best_loss)
        best_s = np.where(better, s, best_s)
        best_u = np.where(better, arg_u, best_u)

    z_best = (x_pad / best_s).reshape(rows, num_groups, group_size)
    v_mag = np.empty((rows, num_groups, group_size), dtype=np.float32)
    for r in range(rows):
        for g_idx in range(num_groups):
            u = int(best_u[r, g_idx])
            a = np.searchsorted(h_np[u], z_best[r, g_idx], side="left")
            v_mag[r, g_idx] = v_np[u][a]
    q_unit = v_mag.reshape(rows, k_pad)[:, :cols] * c_f32[None, :]

    y_pre = np.copysign(q_unit * best_s, w_f32).astype(np.float32)
    err_pre = float(np.sum((w_f32.astype(np.float64) - y_pre.astype(np.float64)) ** 2))

    if refine_l2:
        num64 = np.sum(abs_w.astype(np.float64) * q_unit.astype(np.float64), axis=1, keepdims=True)
        den64 = np.sum(q_unit.astype(np.float64) ** 2, axis=1, keepdims=True)
        s_ref = np.where(
            den64 > 0.0, (num64 / np.where(den64 > 0.0, den64, 1.0)).astype(np.float32), best_s
        )
        y = np.copysign(q_unit * s_ref, w_f32).astype(np.float32)
    else:
        y = y_pre

    sig = float(np.sum(w_f32.astype(np.float64) ** 2))
    err = float(np.sum((w_f32.astype(np.float64) - y.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig / err) if err > 0.0 and sig > 0.0 else float("inf")
    sqnr_pre = 10.0 * math.log10(sig / err_pre) if err_pre > 0.0 and sig > 0.0 else float("inf")
    return y, {
        "numel": rows * cols,
        "signal_power": sig,
        "error_power": err,
        "error_power_pre_refine": err_pre,
        "sqnr_db": sqnr,
        "sqnr_db_pre_refine": sqnr_pre,
    }


def quantize_dequantize_int5_g64_numpy(
    weight: np.ndarray,
    col_scales: np.ndarray,
    *,
    group_size: int = 64,
    refine_l2: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy CPU reference for signed INT5 `[-16, 15]` + FP8 E4M3 group-64 scale."""
    w_f32 = np.asarray(weight, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    c_f32 = bf16_u16_to_f32(f32_to_bf16_u16(np.asarray(col_scales, dtype=np.float32)))
    e4m3_np = decode_e4m3fn_u8_to_f32(np.arange(1, 0x7F, dtype=np.uint8))
    n_e4m3 = len(e4m3_np)

    x_full = w_f32 / c_f32[None, :]
    pad_k = (group_size - (cols % group_size)) % group_size
    k_pad = cols + pad_k
    num_groups = k_pad // group_size
    if pad_k > 0:
        w_pad = np.pad(w_f32, ((0, 0), (0, pad_k)), mode="constant")
        x_pad = np.pad(x_full, ((0, 0), (0, pad_k)), mode="constant")
        c_pad = np.pad(c_f32, (0, pad_k), mode="constant")
    else:
        w_pad = w_f32
        x_pad = x_full
        c_pad = c_f32

    s_row = np.maximum(np.max(np.abs(x_full), axis=1, keepdims=True), 1e-20) / (15.0 * 448.0)
    x_g = x_pad.reshape(rows, num_groups, group_size)
    w_g = w_pad.reshape(rows, num_groups, group_size)
    c_g = c_pad.reshape(1, num_groups, group_size)

    pos_max = np.maximum(np.max(x_g, axis=-1), 0.0) / 15.0
    neg_max = np.maximum(-np.min(x_g, axis=-1), 0.0) / 16.0
    req_delta = np.maximum(pos_max, neg_max) / s_row
    idx0 = np.clip(np.searchsorted(e4m3_np, req_delta, side="left"), 0, n_e4m3 - 1)

    best_err = np.full((rows, num_groups), np.inf, dtype=np.float32)
    best_q_unit = np.zeros_like(x_g, dtype=np.float32)
    for off in range(-10, 3):
        cand_idx = np.clip(idx0 + off, 0, n_e4m3 - 1)
        delta = e4m3_np[cand_idx]
        step = (s_row * delta)[..., None]
        q_int = np.clip(np.round(x_g / step), -16.0, 15.0)
        q_u = (q_int * delta[..., None] * c_g).astype(np.float32)
        rec = q_u * s_row[..., None]
        g_err = np.sum((rec - w_g) ** 2, axis=-1)
        better = g_err < best_err
        best_err = np.where(better, g_err, best_err)
        best_q_unit = np.where(better[..., None], q_u, best_q_unit)

    q_unit = best_q_unit.reshape(rows, k_pad)[:, :cols]
    y_pre = (q_unit * s_row).astype(np.float32)
    err_pre = float(np.sum((w_f32.astype(np.float64) - y_pre.astype(np.float64)) ** 2))
    if refine_l2:
        num64 = np.sum(w_f32.astype(np.float64) * q_unit.astype(np.float64), axis=1, keepdims=True)
        den64 = np.sum(q_unit.astype(np.float64) ** 2, axis=1, keepdims=True)
        s_ref = np.where(
            den64 > 0.0, (num64 / np.where(den64 > 0.0, den64, 1.0)).astype(np.float32), s_row
        )
        y = (q_unit * s_ref).astype(np.float32)
    else:
        y = y_pre

    sig = float(np.sum(w_f32.astype(np.float64) ** 2))
    err = float(np.sum((w_f32.astype(np.float64) - y.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig / err) if err > 0.0 and sig > 0.0 else float("inf")
    sqnr_pre = 10.0 * math.log10(sig / err_pre) if err_pre > 0.0 and sig > 0.0 else float("inf")
    return y, {
        "numel": rows * cols,
        "signal_power": sig,
        "error_power": err,
        "error_power_pre_refine": err_pre,
        "sqnr_db": sqnr,
        "sqnr_db_pre_refine": sqnr_pre,
    }


def quantize_dequantize_tensor_torch(
    weight: Any,
    col_scales: Any,
    *,
    variant: str,
    is_moe: bool = False,
    v_table: Any | None = None,
    e4m3_table: Any | None = None,
    chunk_rows: int = 256,
) -> tuple[Any, dict[str, Any]]:
    """Dispatch `weight` to the requested Gate 1 variant quantizer."""
    spec = VARIANT_SPECS[variant]
    g = spec.moe_group if is_moe else spec.dense_group
    if spec.kind == "lut5":
        return quantize_dequantize_lut5_torch(
            weight,
            col_scales,
            group_size=g,
            zero_slot=spec.zero_slot,
            refine_l2=spec.refine_l2,
            chunk_rows=chunk_rows,
            v_table=v_table,
        )
    return quantize_dequantize_int5_g64_torch(
        weight,
        col_scales,
        group_size=g,
        refine_l2=spec.refine_l2,
        chunk_rows=max(chunk_rows, 512),
        e4m3_table=e4m3_table,
    )


# ---------------------------------------------------------------------------
# Part 3: Whole-Model Streaming GPU Evaluator (Zero Checkpoint Writes)
# ---------------------------------------------------------------------------


def _accumulate_family_stats(
    families: dict[str, dict[str, Any]],
    family: str,
    stats: Mapping[str, Any],
    phys: Mapping[str, Any],
) -> None:
    acc = families.setdefault(
        family,
        {
            "tensors": 0,
            "numel": 0,
            "physical_bytes": 0,
            "signal_power": 0.0,
            "error_power": 0.0,
            "error_power_pre_refine": 0.0,
            "param_weighted_sqnr_sum": 0.0,
            "min_tensor_sqnr_db": float("inf"),
            "max_tensor_sqnr_db": float("-inf"),
            "max_abs_err": 0.0,
            "exact_zeros": 0,
            "near_zeros": 0,
            "near_zero_err_power": 0.0,
            "codebook_counts": [0] * 16,
        },
    )
    acc["tensors"] += 1
    acc["numel"] += int(stats["numel"])
    acc["physical_bytes"] += int(phys["total_bytes"])
    acc["signal_power"] += float(stats["signal_power"])
    acc["error_power"] += float(stats["error_power"])
    acc["error_power_pre_refine"] += float(stats["error_power_pre_refine"])
    sqnr = float(stats["sqnr_db"])
    if math.isfinite(sqnr):
        acc["param_weighted_sqnr_sum"] += sqnr * int(stats["numel"])
        acc["min_tensor_sqnr_db"] = min(acc["min_tensor_sqnr_db"], sqnr)
        acc["max_tensor_sqnr_db"] = max(acc["max_tensor_sqnr_db"], sqnr)
    acc["max_abs_err"] = max(acc["max_abs_err"], float(stats["max_abs_err"]))
    acc["exact_zeros"] += int(stats["exact_zeros"])
    acc["near_zeros"] += int(stats["near_zeros"])
    acc["near_zero_err_power"] += float(stats["near_zero_err_power"])
    cb = stats.get("codebook_counts") or []
    if len(cb) == 16:
        for i in range(16):
            acc["codebook_counts"][i] += int(cb[i])


def _finalize_family_stats(families: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam, acc in sorted(families.items()):
        numel = max(int(acc["numel"]), 1)
        sig = float(acc["signal_power"])
        err = float(acc["error_power"])
        err_pre = float(acc["error_power_pre_refine"])
        sig_sqnr = 10.0 * math.log10(sig / err) if err > 0.0 and sig > 0.0 else float("inf")
        sig_sqnr_pre = (
            10.0 * math.log10(sig / err_pre) if err_pre > 0.0 and sig > 0.0 else float("inf")
        )
        cb_counts = list(acc["codebook_counts"])
        cb_total = sum(cb_counts)
        out[fam] = {
            "tensors": int(acc["tensors"]),
            "numel": int(acc["numel"]),
            "physical_bytes": int(acc["physical_bytes"]),
            "physical_bpw": round((int(acc["physical_bytes"]) * 8.0) / float(numel), 5),
            "param_weighted_sqnr_db": round(
                float(acc["param_weighted_sqnr_sum"]) / float(numel), 4
            ),
            "signal_weighted_sqnr_db": round(sig_sqnr, 4),
            "signal_weighted_sqnr_pre_refine_db": round(sig_sqnr_pre, 4),
            "l2_refine_gain_db": round(sig_sqnr - sig_sqnr_pre, 4),
            "min_tensor_sqnr_db": round(float(acc["min_tensor_sqnr_db"]), 4),
            "max_tensor_sqnr_db": round(float(acc["max_tensor_sqnr_db"]), 4),
            "max_abs_err": round(float(acc["max_abs_err"]), 6),
            "exact_zero_frac": round(int(acc["exact_zeros"]) / float(numel), 6),
            "near_zero_frac": round(int(acc["near_zeros"]) / float(numel), 6),
            "near_zero_rmse": round(
                math.sqrt(float(acc["near_zero_err_power"]) / max(int(acc["near_zeros"]), 1)), 7
            ),
            "codebook_usage_pct": (
                [round(100.0 * c / cb_total, 2) for c in cb_counts] if cb_total > 0 else []
            ),
        }
    return out


def run_whole_model_streaming_lut5(
    *,
    model_slug: str,
    variant: str,
    bf16_dir: Path,
    gold_dir: Path,
    teacher_cache: Path | None,
    corpus_path: Path,
    eval_mode: str,
    max_seq_len: int,
    device_str: str,
    out_json: Path,
    chunk_rows: int = 256,
    moe_sinq_batch: int = 31,
    sinq_mode: str = "all",
) -> dict[str, Any]:
    """Run 100% whole-model streaming GPU Gate 1 evaluation for a LUT5/INT5 variant."""
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415
    from transformers.masking_utils import (  # noqa: PLC0415
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    import bench.bench_v2_matrix_accuracy as v2  # noqa: PLC0415

    t_start = time.perf_counter()
    bf16_dir = Path(bf16_dir).resolve()
    gold_dir = Path(gold_dir).resolve()
    corpus_path = Path(corpus_path).resolve()
    out_json = Path(out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if sinq_mode not in ("all", "none"):
        raise ValueError(f"Unsupported sinq_mode {sinq_mode!r}; expected 'all' or 'none'")
    vspec = VARIANT_SPECS[variant]
    mspec = v2.MODEL_SPECS[model_slug]
    gold_spec = load_gold_protection_spec(gold_dir)

    corpus_raw = corpus_path.read_text(encoding="utf-8")
    corpus_sha = hashlib.sha256(corpus_raw.encode("utf-8")).hexdigest()
    samples = json.loads(corpus_raw)

    tokenizer = AutoTokenizer.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    id_lists, score_starts, resolved_eval_mode = v2.prepare_eval_samples(
        tokenizer,
        samples,
        max_length=int(max_seq_len),
        eval_mode=eval_mode,
        model_key=model_slug,
    )
    token_seqs = [torch.tensor([ids], dtype=torch.long) for ids in id_lists]

    # Load or build exact BF16 teacher cache.
    if teacher_cache is not None and Path(teacher_cache).is_file():
        cached = torch.load(Path(teacher_cache), map_location="cpu", weights_only=False)
        if cached.get("eval_mode") is not None:
            v2.validate_teacher_cache_metadata(
                cached,
                resolved_eval_mode=resolved_eval_mode,
                corpus_sha=corpus_sha,
                score_starts=score_starts,
                cache_path=teacher_cache,
            )
        else:
            # Legacy v2-matrix raw teacher cache (e.g., Qwen3.5-4B raw mode): verify corpus & lens.
            if resolved_eval_mode != "raw":
                raise ValueError(
                    f"Legacy teacher cache {teacher_cache} lacks eval_mode; "
                    f"cannot use for {resolved_eval_mode!r}"
                )
            if cached.get("corpus_sha256") != corpus_sha:
                raise ValueError(f"Teacher cache corpus_sha256 mismatch for {teacher_cache}")
            cached_lens = [int(h.shape[0]) for h in cached["teacher_h"]]
            expected_lens = [len(ids) for ids in id_lists]
            if cached_lens != expected_lens:
                raise ValueError(
                    f"Teacher cache seq lens {cached_lens} != expected {expected_lens}"
                )
        teacher_h = cached["teacher_h"]
        w_teacher_cpu = cached["w_teacher"]
        base_ppl = float(cached["bf16_ppl"])
    else:
        teacher_h, _ = v2._run_streaming_forward(
            model_slug,
            "bf16",
            model_dir=bf16_dir,
            bf16_dir=bf16_dir,
            token_seqs=token_seqs,
            device_str=device_str,
        )
        bf_rd = v2._LazyShardReader(bf16_dir, device="cpu")
        try:
            _, m_pref = v2._detect_layer_prefix(bf_rd)
            h_key = (
                "lm_head.weight" if bf_rd.has("lm_head.weight") else f"{m_pref}embed_tokens.weight"
            )
            w_teacher_cpu = bf_rd.get(h_key).to(dtype=torch.bfloat16)
        finally:
            bf_rd.close()
        bf16_scores = v2._score_hiddens_exact(
            "bf16",
            teacher_h,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=bf16_dir,
            device_str=device_str,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        base_ppl = float(bf16_scores["ppl"])
        if teacher_cache is not None:
            Path(teacher_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "teacher_h": teacher_h,
                    "w_teacher": w_teacher_cpu,
                    "bf16_ppl": base_ppl,
                    "bf16_scores": bf16_scores,
                    "corpus_sha256": corpus_sha,
                    "eval_mode": resolved_eval_mode,
                    "score_starts": list(score_starts),
                },
                Path(teacher_cache),
            )

    dev = torch.device(device_str)
    v_table = (
        _build_lut5_table_torch(dev, zero_slot=vspec.zero_slot) if vspec.kind == "lut5" else None
    )
    e4m3_table = _build_e4m3_pos_table_torch(dev) if vspec.kind == "int5" else None

    hf_cfg = AutoConfig.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    tcfg._attn_implementation = "sdpa"
    layer_types = list(getattr(tcfg, "layer_types", ["full_attention"] * tcfg.num_hidden_layers))

    reader = v2._LazyShardReader(bf16_dir, device="cpu")
    layers_prefix, model_prefix = v2._detect_layer_prefix(reader)

    families: dict[str, dict[str, Any]] = {}
    dense_quantized_count = 0
    moe_experts_quantized_count = 0
    moe_super_experts_kept_count = 0
    lossy_dense_bytes = 0
    lossy_dense_bytes_conservative = 0
    lossy_dense_params = 0
    lossy_moe_bytes = 0
    lossy_moe_params = 0
    dense_sig_sum = 0.0
    dense_err_sum = 0.0
    dense_param_sqnr_sum = 0.0
    all_sig_sum = 0.0
    all_err_sum = 0.0
    all_err_pre_sum = 0.0
    all_param_sqnr_sum = 0.0
    worst_tensors: list[tuple[float, str]] = []

    t_fwd_start = time.perf_counter()
    quant_seconds = 0.0
    try:
        with torch.no_grad():
            with torch.device("meta"):
                meta_text = AutoModel.from_config(tcfg, trust_remote_code=True)

            # 1. Embed tokens (0-ULP parity with Gold bitmap_bf16).
            emb_pref = f"{model_prefix}embed_tokens"
            embed_scale = (
                float(tcfg.hidden_size) ** 0.5 if mspec["embed_scale_sqrt_hidden"] else 1.0
            )
            emb_w = reader.get(f"{emb_pref}.weight").to(device=dev, dtype=torch.bfloat16)
            sc_t = torch.tensor(embed_scale, dtype=torch.bfloat16, device=dev)
            hidden_list = [
                torch.nn.functional.embedding(ids.to(dev), emb_w) * sc_t for ids in token_seqs
            ]
            del emb_w, sc_t
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 2. Precompute RoPE & masks.
            rotary_cls = type(meta_text.rotary_emb)
            try:
                rotary = rotary_cls(config=tcfg, device=dev)
            except TypeError:
                try:
                    rotary = rotary_cls(config=tcfg).to(dev)
                except TypeError:
                    rotary = rotary_cls(tcfg).to(dev)
            unique_ltypes = set(layer_types)
            seq_meta: list[tuple[torch.Tensor, dict[str, Any], dict[str, Any]]] = []
            for h in hidden_list:
                pos_ids = torch.arange(h.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
                mask_kw = {
                    "config": tcfg,
                    "inputs_embeds": h,
                    "attention_mask": None,
                    "past_key_values": None,
                    "position_ids": pos_ids,
                }
                masks = {"full_attention": create_causal_mask(**mask_kw)}
                if "sliding_attention" in unique_ltypes:
                    masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kw)
                pos_embs: dict[str, Any] = {}
                for lt in unique_ltypes:
                    try:
                        pos_embs[lt] = rotary(h, pos_ids, lt)
                    except TypeError:
                        pos_embs[lt] = rotary(h, pos_ids)
                seq_meta.append((pos_ids, masks, pos_embs))

            # 3. Stream decoder layers, quantize-dequantize every Gold-lossy weight on GPU.
            num_layers = int(tcfg.num_hidden_layers)
            dense_specs = gold_spec["dense_specs"]
            moe_specs = gold_spec["moe_specs"]

            for layer_idx in range(num_layers):
                t_layer = time.perf_counter()
                layer = meta_text.layers[layer_idx]
                layer.to_empty(device=dev)
                layer.to(dtype=torch.bfloat16)
                layer.eval()
                lpref = f"{layers_prefix}{layer_idx}."
                sd: dict[str, Any] = {}

                t_q0 = time.perf_counter()
                for full_key in reader.keys_with_prefix(lpref):
                    if v2._is_ple_ngram_tensor(full_key):
                        continue
                    rel = full_key[len(lpref) :]
                    tensor = reader.get(full_key).to(device=dev, dtype=torch.bfloat16)

                    # Case A: 2D dense lossy linear layer in Gold manifest.
                    if full_key in dense_specs:
                        d_info = dense_specs[full_key]
                        use_sinq = sinq_mode == "all"
                        col_sc = (
                            _sinq_col_scales_bf16_torch(tensor, num_iters=8)
                            if use_sinq
                            else torch.ones(
                                (int(tensor.shape[1]),), device=dev, dtype=torch.float32
                            )
                        )
                        q_f32, q_stats = quantize_dequantize_tensor_torch(
                            tensor,
                            col_sc,
                            variant=variant,
                            is_moe=False,
                            v_table=v_table,
                            e4m3_table=e4m3_table,
                            chunk_rows=chunk_rows,
                        )
                        tensor = q_f32.to(dtype=torch.bfloat16)
                        del q_f32, col_sc

                        phys = compute_tensor_physical_bytes(
                            int(tensor.shape[0]),
                            int(tensor.shape[1]),
                            variant=variant,
                            group_size=vspec.dense_group,
                            has_input_scale=bool(d_info["has_input_scale"]) and use_sinq,
                        )
                        phys_cons = compute_tensor_physical_bytes(
                            int(tensor.shape[0]),
                            int(tensor.shape[1]),
                            variant=variant,
                            group_size=vspec.dense_group,
                            has_input_scale=use_sinq,
                        )
                        fam = classify_projection_family(
                            full_key, model_slug=model_slug, layer_types=layer_types
                        )
                        _accumulate_family_stats(families, fam, q_stats, phys)

                        dense_quantized_count += 1
                        lossy_dense_bytes += int(phys["total_bytes"])
                        lossy_dense_bytes_conservative += int(phys_cons["total_bytes"])
                        lossy_dense_params += int(q_stats["numel"])
                        dense_sig_sum += float(q_stats["signal_power"])
                        dense_err_sum += float(q_stats["error_power"])
                        all_sig_sum += float(q_stats["signal_power"])
                        all_err_sum += float(q_stats["error_power"])
                        all_err_pre_sum += float(q_stats["error_power_pre_refine"])
                        if math.isfinite(float(q_stats["sqnr_db"])):
                            dense_param_sqnr_sum += float(q_stats["sqnr_db"]) * int(
                                q_stats["numel"]
                            )
                            all_param_sqnr_sum += float(q_stats["sqnr_db"]) * int(q_stats["numel"])
                            worst_tensors.append((float(q_stats["sqnr_db"]), full_key))

                    # Case B: 3D MoE routed experts (protect exact Super Expert IDs at 0-ULP BF16).
                    elif tensor.ndim == 3 and ".experts." in full_key:
                        exp_pref = full_key.rsplit(".", 1)[0]
                        if exp_pref in moe_specs:
                            m_info = moe_specs[exp_pref]
                            se_set = set(m_info["super_expert_ids"])
                            num_e = int(tensor.shape[0])
                            bb_ids = [e for e in range(num_e) if e not in se_set]
                            if full_key.endswith(".gate_up_proj"):
                                moe_super_experts_kept_count += len(se_set)
                                moe_experts_quantized_count += len(bb_ids)

                            # Batched SINQ in bounded chunks (when enabled), then per-expert QDQ.
                            fam = classify_projection_family(
                                full_key, model_slug=model_slug, layer_types=layer_types
                            )
                            use_sinq = sinq_mode == "all"
                            rows_e, cols_e = int(tensor.shape[1]), int(tensor.shape[2])
                            phys_e = compute_tensor_physical_bytes(
                                rows_e,
                                cols_e,
                                variant=variant,
                                group_size=vspec.moe_group,
                                has_input_scale=use_sinq,
                            )
                            ones_c = (
                                None
                                if use_sinq
                                else torch.ones((cols_e,), device=dev, dtype=torch.float32)
                            )
                            for b0 in range(0, len(bb_ids), moe_sinq_batch):
                                batch_ids = bb_ids[b0 : b0 + moe_sinq_batch]
                                idx_t = torch.tensor(batch_ids, dtype=torch.long, device=dev)
                                sub_w = tensor.index_select(0, idx_t)
                                sub_c = (
                                    _sinq_col_scales_bf16_batched_torch(sub_w, num_iters=8)
                                    if use_sinq
                                    else None
                                )
                                for pos, eid in enumerate(batch_ids):
                                    q_f32, q_stats = quantize_dequantize_tensor_torch(
                                        sub_w[pos],
                                        sub_c[pos] if sub_c is not None else ones_c,
                                        variant=variant,
                                        is_moe=True,
                                        v_table=v_table,
                                        e4m3_table=e4m3_table,
                                        chunk_rows=chunk_rows,
                                    )
                                    tensor[eid].copy_(q_f32.to(dtype=torch.bfloat16))
                                    del q_f32

                                    _accumulate_family_stats(families, fam, q_stats, phys_e)
                                    lossy_moe_bytes += int(phys_e["total_bytes"])
                                    lossy_moe_params += int(q_stats["numel"])
                                    all_sig_sum += float(q_stats["signal_power"])
                                    all_err_sum += float(q_stats["error_power"])
                                    all_err_pre_sum += float(q_stats["error_power_pre_refine"])
                                    if math.isfinite(float(q_stats["sqnr_db"])):
                                        all_param_sqnr_sum += float(q_stats["sqnr_db"]) * int(
                                            q_stats["numel"]
                                        )
                                        worst_tensors.append(
                                            (float(q_stats["sqnr_db"]), f"{full_key}[{eid}]")
                                        )
                                del sub_w, sub_c, idx_t

                    sd[rel] = tensor

                quant_seconds += time.perf_counter() - t_q0
                layer.load_state_dict(sd, strict=False)
                del sd

                ltype = layer_types[layer_idx]
                for s_idx, h in enumerate(hidden_list):
                    pos_ids, masks, pos_embs = seq_meta[s_idx]
                    attn_mask = masks.get(ltype, masks["full_attention"])
                    if model_slug == "gemma4-26b":
                        out = layer(
                            h,
                            None,
                            shared_kv_states=UserDict(),
                            position_embeddings=pos_embs[ltype],
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            past_key_values=None,
                        )
                    else:
                        out = layer(
                            h,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            position_embeddings=pos_embs[ltype],
                            past_key_values=None,
                        )
                    hidden_list[s_idx] = out[0] if isinstance(out, tuple) else out

                meta_text.layers[layer_idx] = torch.nn.Identity()
                del layer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if (layer_idx + 1) % 6 == 0 or layer_idx == num_layers - 1:
                    elapsed = time.perf_counter() - t_fwd_start
                    cur_sqnr = (
                        10.0 * math.log10(all_sig_sum / all_err_sum) if all_err_sum > 0.0 else 0.0
                    )
                    print(
                        f"[lut5-g1] {model_slug}/{variant} layer {layer_idx + 1}/{num_layers} "
                        f"({time.perf_counter() - t_layer:.1f}s, total {elapsed:.1f}s) "
                        f"cum_sig_sqnr={cur_sqnr:.3f} dB",
                        flush=True,
                    )

            # 4. Final RMSNorm.
            norm = meta_text.norm
            norm.to_empty(device=dev)
            norm.to(dtype=torch.bfloat16)
            norm_w = reader.get(f"{model_prefix}norm.weight").to(device=dev, dtype=torch.bfloat16)
            norm.load_state_dict({"weight": norm_w}, strict=False)
            student_h = [norm(h).squeeze(0).detach().cpu() for h in hidden_list]
    finally:
        reader.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fwd_seconds = round(time.perf_counter() - t_fwd_start, 2)

    # Assert 100% Gold protection parity.
    expected_dense = len(gold_spec["dense_specs"])
    if dense_quantized_count != expected_dense:
        raise RuntimeError(
            f"Quantized dense tensor count {dense_quantized_count} "
            f"!= Gold manifest {expected_dense}"
        )

    # 5. Exact full-vocabulary scoring against BF16 teacher.
    scores = v2._score_hiddens_exact(
        variant,
        student_h,
        teacher_h,
        samples,
        token_seqs,
        bf16_dir=bf16_dir,
        model_dir=bf16_dir,
        device_str=device_str,
        cached_w_teacher=w_teacher_cpu,
        score_starts=score_starts,
    )
    scores["delta_ppl_vs_bf16"] = round(float(scores["ppl"]) - base_ppl, 4)
    scores["bf16_teacher_ppl"] = round(base_ppl, 4)
    scores["activation_precision"] = "bf16"

    # 6. Physical byte ledger.
    lossy_total_bytes = lossy_dense_bytes + lossy_moe_bytes + vspec.codebook_bytes
    lossy_total_bytes_cons = lossy_dense_bytes_conservative + lossy_moe_bytes + vspec.codebook_bytes
    lossy_total_params = lossy_dense_params + lossy_moe_params
    gpu_resident_bytes = gold_spec["fixed_non_lossy_bytes"] + lossy_total_bytes
    gpu_resident_bytes_cons = gold_spec["fixed_non_lossy_bytes"] + lossy_total_bytes_cons

    all_sig_sqnr = (
        10.0 * math.log10(all_sig_sum / all_err_sum)
        if all_err_sum > 0.0 and all_sig_sum > 0.0
        else 0.0
    )
    all_sig_sqnr_pre = (
        10.0 * math.log10(all_sig_sum / all_err_pre_sum)
        if all_err_pre_sum > 0.0 and all_sig_sum > 0.0
        else 0.0
    )
    dense_sig_sqnr = (
        10.0 * math.log10(dense_sig_sum / dense_err_sum)
        if dense_err_sum > 0.0 and dense_sig_sum > 0.0
        else 0.0
    )

    worst_tensors.sort(key=lambda pair: pair[0])
    fam_summary = _finalize_family_stats(families)

    ledger = {
        "gpu_resident_bytes": gpu_resident_bytes,
        "gpu_resident_gib": round(gpu_resident_bytes / _GIB, 4),
        "gpu_resident_gb": round(gpu_resident_bytes / _GB, 4),
        "gpu_resident_gib_conservative_unabsorbed": round(gpu_resident_bytes_cons / _GIB, 4),
        "fixed_non_lossy_bytes": gold_spec["fixed_non_lossy_bytes"],
        "lossy_dense_bytes": lossy_dense_bytes,
        "lossy_moe_backbone_bytes": lossy_moe_bytes,
        "global_codebook_bytes": vspec.codebook_bytes,
        "lossy_total_bytes": lossy_total_bytes,
        "lossy_total_params": lossy_total_params,
        "lossy_bpw": round((lossy_total_bytes * 8.0) / float(max(lossy_total_params, 1)), 5),
        "lossy_bpw_conservative_unabsorbed": round(
            (lossy_total_bytes_cons * 8.0) / float(max(lossy_total_params, 1)), 5
        ),
        "dense_lossy_bpw": round((lossy_dense_bytes * 8.0) / float(max(lossy_dense_params, 1)), 5),
        "moe_lossy_bpw": (
            round((lossy_moe_bytes * 8.0) / float(lossy_moe_params), 5)
            if lossy_moe_params > 0
            else None
        ),
        "gold_ref_gpu_resident_gib": round(gold_spec["gold_gpu_resident_gib"], 4),
        "gold_ref_true_lossy_bpw": round(gold_spec["gold_true_lossy_bpw"], 5),
        "delta_gpu_resident_mib_vs_gold": round(
            (gpu_resident_bytes - gold_spec["gold_gpu_resident_bytes"]) / float(1024**2), 2
        ),
        "weighted_sqnr_db": round(all_param_sqnr_sum / float(max(lossy_total_params, 1)), 4),
        "signal_weighted_sqnr_db": round(all_sig_sqnr, 4),
        "signal_weighted_sqnr_pre_refine_db": round(all_sig_sqnr_pre, 4),
        "l2_refine_gain_db": round(all_sig_sqnr - all_sig_sqnr_pre, 4),
        "dense_weighted_sqnr_db": round(
            dense_param_sqnr_sum / float(max(lossy_dense_params, 1)), 4
        ),
        "dense_signal_weighted_sqnr_db": round(dense_sig_sqnr, 4),
    }

    payload = {
        "schema_version": "bitloom.lut5_sel.gate1.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_slug,
        "variant": variant,
        "sinq_mode": sinq_mode,
        "variant_config": {
            "kind": vspec.kind,
            "dense_group": vspec.dense_group,
            "moe_group": vspec.moe_group,
            "zero_slot": vspec.zero_slot,
            "refine_l2": vspec.refine_l2,
        },
        "eval_mode": resolved_eval_mode,
        "corpus_sha256": corpus_sha,
        "max_seq_len": int(max_seq_len),
        "quant_seconds": round(quant_seconds, 2),
        "forward_seconds": fwd_seconds,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "parity_counts": {
            "dense_tensors_quantized": dense_quantized_count,
            "moe_backbone_experts_quantized": moe_experts_quantized_count,
            "moe_super_experts_protected_bf16": moe_super_experts_kept_count,
        },
        "weights": ledger,
        "offline_accuracy": scores,
        "projection_families": fam_summary,
        "worst_10_tensors": [{"sqnr_db": round(s, 4), "tensor": t} for s, t in worst_tensors[:10]],
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[lut5-g1] DONE {model_slug}/{variant}: PPL={scores['ppl']} "
        f"(dPPL={scores['delta_ppl_vs_bf16']:+.4f}), KL={scores['kl_mean']}, "
        f"KL_p95={scores['kl_p95']}, Top1={scores['top1_match_pct']}%, "
        f"SQNR={ledger['weighted_sqnr_db']:.3f} dB "
        f"(sig={ledger['signal_weighted_sqnr_db']:.3f} dB, "
        f"L2_gain={ledger['l2_refine_gain_db']:+.4f} dB), "
        f"lossy_bpw={ledger['lossy_bpw']:.4f}, GPU={ledger['gpu_resident_gib']:.4f} GiB",
        flush=True,
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gate 1 whole-model streaming evaluator & algebra verifier for Selectable E4M3 LUT5."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_alg = sub.add_parser(
        "verify-algebra", help="Run exhaustive 65,536 x 16 x 16 PRMT+LOP3 check."
    )
    p_alg.add_argument("--include-zero", action="store_true")

    p_eval = sub.add_parser("eval", help="Run whole-model streaming GPU Gate 1 evaluation.")
    p_eval.add_argument("--model", choices=("qwen35-4b", "gemma4-26b"), required=True)
    p_eval.add_argument("--variant", choices=tuple(VARIANT_SPECS.keys()), required=True)
    p_eval.add_argument("--bf16-dir", type=Path, required=True)
    p_eval.add_argument("--gold-dir", type=Path, required=True)
    p_eval.add_argument("--teacher-cache", type=Path, default=None)
    p_eval.add_argument(
        "--corpus", type=Path, default=Path("eval/corpora/builtin_multi_domain.json")
    )
    p_eval.add_argument("--eval-mode", choices=("auto", "raw", "chat_model_turn"), default="auto")
    p_eval.add_argument("--max-seq-len", type=int, default=1024)
    p_eval.add_argument("--device", type=str, default="cuda:0")
    p_eval.add_argument("--chunk-rows", type=int, default=256)
    p_eval.add_argument("--moe-sinq-batch", type=int, default=31)
    p_eval.add_argument("--sinq-mode", choices=("all", "none"), default="all")
    p_eval.add_argument("--out-json", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "verify-algebra":
        cb_res = verify_codebook_exactness()
        prmt_res = verify_prmt_lop3_exhaustive(include_zero=bool(args.include_zero))
        print(json.dumps({"codebook": cb_res, "prmt_lop3": prmt_res}, indent=2))
        return 0

    run_whole_model_streaming_lut5(
        model_slug=args.model,
        variant=args.variant,
        bf16_dir=args.bf16_dir,
        gold_dir=args.gold_dir,
        teacher_cache=args.teacher_cache,
        corpus_path=args.corpus,
        eval_mode=args.eval_mode,
        max_seq_len=args.max_seq_len,
        device_str=args.device,
        out_json=args.out_json,
        chunk_rows=args.chunk_rows,
        moe_sinq_batch=args.moe_sinq_batch,
        sinq_mode=args.sinq_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
