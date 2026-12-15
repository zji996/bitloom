#!/usr/bin/env python3
"""Gate 1 whole-model streaming evaluator for 64-Profile Shared-Selector E4M3 LUT4.

Implements Gate 1 verification for the fixed-width BitLoom Silver candidate without
modifying production `packages/`:
  1. Codebook verification for the 512-byte `64 x 8` positive-normal FP8 E4M3 codebook `V`
     (SHA-256 assertion, positive/finite/normal checks, 0-ULP FP8 <-> BF16 round-trip).
  2. Exhaustive bit-exact hardware decode verification across all `64 x 65,536` 4-nibble
     patterns (`4,194,304` packs / `16,777,216` weights) using the branchless PTX
     `PRMT` + `LOP3` FP8 formula and split high/low-byte `PRMT` BF16 decode.
  3. MMA-interleaved `g=16` (`Group A = K[0:8]+K[16:24]`, `Group B = K[8:16]+K[24:32]`)
     quantizers (`NO_SINQ`, FP32 row scale with `RMS/16 * 2^(j/16)` for `j=-10..10` and
     1-step closed-form L2 refinement) for both `lut4_ind6` (4.375 bpw payload+sel) and
     `lut4_shared11` (4.34375 bpw payload+sel), plus pack/unpack reference & byte ledger.
  4. Whole-model streaming GPU evaluation reusing `bench.bench_lut5_sel_gate1` and
     `bench.bench_v2_matrix_accuracy` for apples-to-apples full-vocabulary KL/PPL/Top-1.
"""

from __future__ import annotations

import argparse
import base64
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

import bench.bench_lut5_sel_gate1 as g1  # noqa: E402

_GIB = float(1024**3)
_GB = float(10**9)

# 512-byte globally shared 64 x 8 positive-normal FP8 E4M3 codebook V (row-major Base64).
LUT4_E4M3_B64 = (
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
LUT4_E4M3_SHA256 = "c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb"
LUT4_CODEBOOK_BYTES = 512
LUT5_CODEBOOK_BYTES = 256

# MMA interleaved K32 grouping (matching lut5_sel_ckpt._HALF_COL_MAP):
#   Group A = K[0:8] + K[16:24]
#   Group B = K[8:16] + K[24:32]
MMA_GROUP_A_OFFSETS = tuple(list(range(0, 8)) + list(range(16, 24)))
MMA_GROUP_B_OFFSETS = tuple(list(range(8, 16)) + list(range(24, 32)))
_MMA_CHUNK_PERM = (0, 2, 1, 3)  # involution on (num_k32, 4, 8) -> (num_k32, 2, 16)


@dataclass(frozen=True)
class SilverPreset:
    """Configuration for a Gate 1 LUT4 Silver whole-model experiment."""

    name: str
    model_slug: str
    dense_mode: str  # "lut4_ind6", "lut4_shared11", or "lut5_gold"
    moe_mode: str | None  # "lut4_ind6", "lut4_shared11", or None
    default_gold_suffixes: tuple[str, ...] = ()


SILVER_PRESETS: dict[str, SilverPreset] = {
    "qwen_lut4_ind6_l0gold": SilverPreset(
        name="qwen_lut4_ind6_l0gold",
        model_slug="qwen35-4b",
        dense_mode="lut4_ind6",
        moe_mode=None,
        default_gold_suffixes=("layers.0.linear_attn.out_proj.weight",),
    ),
    "qwen_lut4_ind6_all": SilverPreset(
        name="qwen_lut4_ind6_all",
        model_slug="qwen35-4b",
        dense_mode="lut4_ind6",
        moe_mode=None,
        default_gold_suffixes=(),
    ),
    "gemma_lut4_shared11_densegold": SilverPreset(
        name="gemma_lut4_shared11_densegold",
        model_slug="gemma4-26b",
        dense_mode="lut5_gold",
        moe_mode="lut4_shared11",
        default_gold_suffixes=(),
    ),
    "gemma_lut4_ind6_densegold": SilverPreset(
        name="gemma_lut4_ind6_densegold",
        model_slug="gemma4-26b",
        dense_mode="lut5_gold",
        moe_mode="lut4_ind6",
        default_gold_suffixes=(),
    ),
}


# ---------------------------------------------------------------------------
# Part 1: 64x8 E4M3 Codebook Verification & Exhaustive 16,777,216 PRMT+LOP3 Check
# ---------------------------------------------------------------------------


def parse_lut4_e4m3_bytes(b64_str: str = LUT4_E4M3_B64) -> np.ndarray:
    """Decode and SHA-256-verify the 512-byte `64 x 8` FP8 E4M3 codebook `V`."""
    raw = base64.b64decode(b64_str)
    if len(raw) != LUT4_CODEBOOK_BYTES:
        raise ValueError(f"Expected {LUT4_CODEBOOK_BYTES} codebook bytes, got {len(raw)}")
    digest = hashlib.sha256(raw).hexdigest()
    if b64_str == LUT4_E4M3_B64 and digest != LUT4_E4M3_SHA256:
        raise AssertionError(
            f"LUT4 codebook SHA-256 mismatch: got {digest}, expected {LUT4_E4M3_SHA256}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(64, 8).copy()


def verify_lut4_codebook_exactness(v_u8: np.ndarray | None = None) -> dict[str, Any]:
    """Verify SHA-256, positive/finite/normal E4M3 bounds, and 0-ULP FP8 <-> BF16 round-trip."""
    table = parse_lut4_e4m3_bytes() if v_u8 is None else np.asarray(v_u8, dtype=np.uint8)
    if table.shape != (64, 8):
        raise ValueError(f"Expected (64, 8) codebook, got {table.shape}")

    digest = hashlib.sha256(table.tobytes()).hexdigest()
    if v_u8 is None and digest != LUT4_E4M3_SHA256:
        raise AssertionError(f"Codebook SHA-256 mismatch: {digest} != {LUT4_E4M3_SHA256}")

    if bool(np.any((table & np.uint8(0x80)) != 0)):
        raise AssertionError("Codebook contains negative FP8 E4M3 entry")
    exps = (table >> np.uint8(3)) & np.uint8(0x0F)
    mants = table & np.uint8(0x07)
    if bool(np.any(exps == 0)):
        raise AssertionError("Codebook contains zero or subnormal FP8 E4M3 entry")
    if bool(np.any((exps == 15) & (mants == 7))):
        raise AssertionError("Codebook contains FP8 E4M3 NaN (0x7f)")

    vals_f32 = g1.decode_e4m3fn_u8_to_f32(table)
    if not bool(np.all(np.isfinite(vals_f32) & (vals_f32 > 0.0))):
        raise AssertionError("Decoded codebook values are not strictly positive finite")
    if not bool(np.all(np.diff(vals_f32, axis=1) > 0.0)):
        raise AssertionError("Codebook rows must be strictly increasing")

    for sign_mask, sign_val in (
        (np.uint8(0x00), np.float32(1.0)),
        (np.uint8(0x80), np.float32(-1.0)),
    ):
        signed_u8 = table | sign_mask
        signed_f32 = vals_f32 * sign_val
        bf16_ref = g1.f32_to_bf16_u16(signed_f32)
        bf16_fast = g1.e4m3_normal_u8_to_bf16_u16(signed_u8)
        if not np.array_equal(bf16_ref, bf16_fast):
            raise AssertionError(f"BF16 bit mismatch for sign_mask=0x{int(sign_mask):02x}")
        rt_f32 = g1.bf16_u16_to_f32(bf16_fast)
        if not np.array_equal(rt_f32.view(np.uint32), signed_f32.view(np.uint32)):
            raise AssertionError("BF16 -> FP32 round-trip is not 0-ULP exact")

    return {
        "entries": 512,
        "shape": [64, 8],
        "sha256": digest,
        "min_u8_hex": f"0x{int(table.min()):02x}",
        "max_u8_hex": f"0x{int(table.max()):02x}",
        "min_val": float(vals_f32.min()),
        "max_val": float(vals_f32.max()),
        "all_positive_normal_finite": True,
        "strictly_increasing_rows": True,
        "fp8_bf16_0ulp_exact": True,
    }


def verify_lut4_prmt_lop3_exhaustive(v_u8: np.ndarray | None = None) -> dict[str, Any]:
    """Exhaustively verify branchless PRMT+LOP3 FP8 & BF16 decode on all 16,777,216 weights.

    Checks every profile `u in 0..63` and every 16-bit 4-nibble word `n in 0..65,535`
    (`64 * 65,536 = 4,194,304` 4-weight packs = `16,777,216` weights):
      - FP8 E4M3:
          j    = n & 0x7777
          mag  = PRMT(Vlo, Vhi, j)
          mask = PRMT(0x80808080, 0x80808080, n)
          sign = (mask << 1) & 0x80808080
          fp8  = mag | sign
      - BF16 (split low/high byte PRMT):
          bf16_lo4 = PRMT(Blo0, Blo1, j)
          bf16_hi4 = PRMT(Bhi0, Bhi1, j) | sign
          w01      = PRMT(bf16_lo4, bf16_hi4, 0x5140)
          w23      = PRMT(bf16_lo4, bf16_hi4, 0x7362)
    """
    table = parse_lut4_e4m3_bytes() if v_u8 is None else np.asarray(v_u8, dtype=np.uint8)
    if table.shape != (64, 8):
        raise ValueError(f"Expected (64, 8) codebook, got {table.shape}")

    nibbles = np.arange(65536, dtype=np.uint32)
    j = nibbles & np.uint32(0x7777)
    mask = g1.ptx_prmt_b32_np(0x80808080, 0x80808080, nibbles)
    sign = (mask << np.uint32(1)) & np.uint32(0x80808080)

    # Extract 3-bit magnitudes and 1-bit signs per nibble for ground-truth reference.
    m0 = (nibbles >> np.uint32(0)) & np.uint32(0x7)
    m1 = (nibbles >> np.uint32(4)) & np.uint32(0x7)
    m2 = (nibbles >> np.uint32(8)) & np.uint32(0x7)
    m3 = (nibbles >> np.uint32(12)) & np.uint32(0x7)
    s0 = ((nibbles >> np.uint32(3)) & np.uint32(1)) << np.uint32(7)
    s1 = ((nibbles >> np.uint32(7)) & np.uint32(1)) << np.uint32(15)
    s2 = ((nibbles >> np.uint32(11)) & np.uint32(1)) << np.uint32(23)
    s3 = ((nibbles >> np.uint32(15)) & np.uint32(1)) << np.uint32(31)
    gt_sign_words = s0 | s1 | s2 | s3
    if not np.array_equal(sign, gt_sign_words):
        raise AssertionError("PRMT sign extraction `(mask << 1) & 0x80808080` mismatch")

    checked_packs = 0
    for u in range(64):
        row = table[u]
        v_lo, v_hi = np.frombuffer(row.tobytes(), dtype="<u4")

        # 1. FP8 E4M3 PRMT+LOP3 decode
        mag = g1.ptx_prmt_b32_np(int(v_lo), int(v_hi), j)
        fp8_words = mag | sign

        gt_mag = (
            row[m0].astype(np.uint32)
            | (row[m1].astype(np.uint32) << np.uint32(8))
            | (row[m2].astype(np.uint32) << np.uint32(16))
            | (row[m3].astype(np.uint32) << np.uint32(24))
        )
        gt_fp8_words = gt_mag | gt_sign_words
        if not np.array_equal(fp8_words, gt_fp8_words):
            raise AssertionError(f"FP8 PRMT+LOP3 mismatch on profile u={u}")

        # 2. BF16 split low/high byte PRMT decode + PRMT byte interleave
        bf16_row = g1.e4m3_normal_u8_to_bf16_u16(row)
        b_lo = (bf16_row & np.uint16(0xFF)).astype(np.uint8)
        b_hi = ((bf16_row >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
        blo0, blo1 = np.frombuffer(b_lo.tobytes(), dtype="<u4")
        bhi0, bhi1 = np.frombuffer(b_hi.tobytes(), dtype="<u4")

        bf16_lo4 = g1.ptx_prmt_b32_np(int(blo0), int(blo1), j)
        bf16_hi4 = g1.ptx_prmt_b32_np(int(bhi0), int(bhi1), j) | sign

        # Reconstruct 4 BF16 uint16 values via exact byte-interleave (matching prmt 0x5140 / 0x7362)
        w01 = (
            ((bf16_lo4 & np.uint32(0x000000FF)) << np.uint32(0))
            | ((bf16_hi4 & np.uint32(0x000000FF)) << np.uint32(8))
            | ((bf16_lo4 & np.uint32(0x0000FF00)) << np.uint32(8))
            | ((bf16_hi4 & np.uint32(0x0000FF00)) << np.uint32(16))
        )
        w23 = (
            ((bf16_lo4 & np.uint32(0x00FF0000)) >> np.uint32(16))
            | ((bf16_hi4 & np.uint32(0x00FF0000)) >> np.uint32(8))
            | ((bf16_lo4 & np.uint32(0xFF000000)) >> np.uint32(8))
            | ((bf16_hi4 & np.uint32(0xFF000000)) << np.uint32(0))
        )
        bf16_packed = np.stack([w01, w23], axis=1).view(np.uint16).reshape(-1)

        fp8_bytes = fp8_words.view(np.uint8)
        bf16_ref = g1.f32_to_bf16_u16(g1.decode_e4m3fn_u8_to_f32(fp8_bytes))
        if not np.array_equal(bf16_packed, bf16_ref):
            raise AssertionError(f"BF16 high/low PRMT decode mismatch on profile u={u}")

        checked_packs += int(fp8_words.size)

    return {
        "profiles": 64,
        "nibble_patterns": 65536,
        "total_4weight_packs_checked": checked_packs,
        "total_weights_checked": checked_packs * 4,
        "fp8_bit_exact": True,
        "bf16_bit_exact": True,
    }


# ---------------------------------------------------------------------------
# Part 2: Exact Physical Byte Ledger & Pure-NumPy Pack / Unpack Reference
# ---------------------------------------------------------------------------


def compute_lut4_physical_bytes(
    rows: int,
    cols: int,
    *,
    mode: str,
) -> dict[str, Any]:
    """Compute exact physical weight bytes for `lut4_ind6` or `lut4_shared11` (`NO_SINQ`).

    Storage layout (zero K-to-256 padding):
      - 4-bit weights (3b mag + 1b sign): `rows * ceil(cols / 2)` bytes
      - Selectors:
          * `lut4_ind6`:     6 bit / g16 (`48 B` per `N16 x K64` tile)
                             -> `ceil(rows * ceil(cols / 16) * 6 / 8)` bytes
          * `lut4_shared11`: 11 bit / K32 (`44 B` per `N16 x K64` tile)
                             -> `ceil(rows * ceil(cols / 32) * 11 / 8)` bytes
      - FP32 row scale: `4 * rows` bytes
      - Input scale: `0` bytes (`NO_SINQ`)
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive, got ({rows}, {cols})")
    if mode not in ("lut4_ind6", "lut4_shared11"):
        raise ValueError(f"Unknown LUT4 mode {mode!r}; expected 'lut4_ind6' or 'lut4_shared11'")

    payload_bytes = rows * ((cols + 1) // 2)
    num_g16 = (cols + 15) // 16
    num_k32 = (cols + 31) // 32
    if mode == "lut4_ind6":
        selector_bytes = (rows * num_g16 * 6 + 7) // 8
    else:
        selector_bytes = (rows * num_k32 * 11 + 7) // 8
    row_scale_bytes = 4 * rows
    total_bytes = payload_bytes + selector_bytes + row_scale_bytes
    numel = rows * cols
    return {
        "mode": mode,
        "rows": rows,
        "cols": cols,
        "numel": numel,
        "num_g16": num_g16,
        "num_k32": num_k32,
        "partial_last_k32": (cols % 32) != 0,
        "payload_bytes": payload_bytes,
        "selector_bytes": selector_bytes,
        "row_scale_bytes": row_scale_bytes,
        "input_scale_bytes": 0,
        "total_bytes": total_bytes,
        "payload_plus_sel_bpw": ((payload_bytes + selector_bytes) * 8.0) / float(numel),
        "bpw": (total_bytes * 8.0) / float(numel),
    }


def _pack_bits_le(values: np.ndarray, bits_per_value: int) -> np.ndarray:
    """Pack unsigned integer array into a dense little-endian bitstream."""
    vals = np.asarray(values, dtype=np.uint64).reshape(-1)
    n = int(vals.size)
    total_bytes = (n * bits_per_value + 7) // 8
    bit_offsets = np.arange(bits_per_value, dtype=np.uint64)
    bits = ((vals[:, None] >> bit_offsets[None, :]) & np.uint64(1)).astype(np.uint8).reshape(-1)
    pad = total_bytes * 8 - bits.size
    if pad > 0:
        bits = np.pad(bits, (0, pad), mode="constant")
    return np.packbits(bits, bitorder="little")


def _unpack_bits_le(packed: np.ndarray, count: int, bits_per_value: int) -> np.ndarray:
    """Unpack `count` unsigned integers of width `bits_per_value` from a little-endian bitstream."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), bitorder="little")[
        : count * bits_per_value
    ].reshape(count, bits_per_value)
    weights = (np.uint64(1) << np.arange(bits_per_value, dtype=np.uint64))[None, :]
    return np.sum(bits.astype(np.uint64) * weights, axis=1).astype(np.uint16)


def pack_lut4_reference_numpy(
    nibbles: np.ndarray,
    selectors: np.ndarray,
    row_scales: np.ndarray,
    *,
    mode: str,
) -> dict[str, Any]:
    """Pack quantized LUT4 nibbles (`[N, K]`), selectors (`[N, num_k32, 2]`), and FP32 row scales.

    Returns exact byte buffers matching `compute_lut4_physical_bytes(N, K, mode=mode)`.
    """
    nib = np.asarray(nibbles, dtype=np.uint8)
    sel = np.asarray(selectors, dtype=np.uint16)
    scales = np.asarray(row_scales, dtype=np.float32)
    rows, cols = nib.shape
    num_k32 = (cols + 31) // 32
    if sel.shape != (rows, num_k32, 2):
        raise ValueError(f"Expected selectors shape {(rows, num_k32, 2)}, got {sel.shape}")
    if scales.shape != (rows,):
        raise ValueError(f"Expected row_scales shape {(rows,)}, got {scales.shape}")

    # Pack 2 x 4-bit nibbles per byte along K (per row).
    if cols % 2 == 1:
        nib_even = np.pad(nib, ((0, 0), (0, 1)), mode="constant")
    else:
        nib_even = nib
    payload = (nib_even[:, 0::2] | (nib_even[:, 1::2] << np.uint8(4))).astype(np.uint8)

    if mode == "lut4_ind6":
        num_g16 = (cols + 15) // 16
        sel_flat = sel.reshape(rows, num_k32 * 2)[:, :num_g16]
        if int(sel_flat.max()) >= 64:
            raise ValueError("lut4_ind6 selector out of [0, 63]")
        sel_bytes = _pack_bits_le(sel_flat, 6)
    elif mode == "lut4_shared11":
        u_a = sel[:, :, 0]
        u_b = sel[:, :, 1]
        if not np.array_equal(u_a & 1, u_b & 1):
            raise ValueError("lut4_shared11 requires u_A % 2 == u_B % 2 for every K32 block")
        h = u_a & np.uint16(1)
        a = u_a >> np.uint16(1)
        b = u_b >> np.uint16(1)
        codes11 = (h | (a << np.uint16(1)) | (b << np.uint16(6))).astype(np.uint16)
        sel_bytes = _pack_bits_le(codes11, 11)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    return {
        "mode": mode,
        "shape": (rows, cols),
        "payload": payload,
        "selectors": sel_bytes,
        "row_scales": scales.copy(),
    }


def unpack_lut4_reference_numpy(
    packed: Mapping[str, Any],
    v_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize a packed LUT4 reference tensor back to exact FP32 weights."""
    mode = str(packed["mode"])
    rows, cols = tuple(int(x) for x in packed["shape"])
    payload = np.asarray(packed["payload"], dtype=np.uint8)
    sel_bytes = np.asarray(packed["selectors"], dtype=np.uint8)
    row_scales = np.asarray(packed["row_scales"], dtype=np.float32)

    table_u8 = parse_lut4_e4m3_bytes() if v_u8 is None else np.asarray(v_u8, dtype=np.uint8)
    v_f32 = g1.decode_e4m3fn_u8_to_f32(table_u8)

    # Unpack nibbles [rows, cols]
    lo = payload & np.uint8(0x0F)
    hi = (payload >> np.uint8(4)) & np.uint8(0x0F)
    nib_full = np.empty((rows, payload.shape[1] * 2), dtype=np.uint8)
    nib_full[:, 0::2] = lo
    nib_full[:, 1::2] = hi
    nib = nib_full[:, :cols]

    num_k32 = (cols + 31) // 32
    if mode == "lut4_ind6":
        num_g16 = (cols + 15) // 16
        sel_raw = _unpack_bits_le(sel_bytes, rows * num_g16, 6).reshape(rows, num_g16)
        sel = np.zeros((rows, num_k32 * 2), dtype=np.uint16)
        sel[:, :num_g16] = sel_raw
        sel = sel.reshape(rows, num_k32, 2)
    elif mode == "lut4_shared11":
        codes11 = _unpack_bits_le(sel_bytes, rows * num_k32, 11).reshape(rows, num_k32)
        h = codes11 & np.uint16(1)
        a = (codes11 >> np.uint16(1)) & np.uint16(31)
        b = (codes11 >> np.uint16(6)) & np.uint16(31)
        sel = np.stack([(a << np.uint16(1)) | h, (b << np.uint16(1)) | h], axis=-1)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    # Expand per-K32 (u_A, u_B) back to per-column profile indices via MMA interleaved map.
    k_pad = num_k32 * 32
    sel_mma = np.repeat(sel, 16, axis=-1).reshape(rows, num_k32, 4, 8)
    u_cols = sel_mma[:, :, _MMA_CHUNK_PERM, :].reshape(rows, k_pad)[:, :cols]

    mag_idx = (nib & np.uint8(0x7)).astype(np.int64)
    is_neg = (nib & np.uint8(0x8)) != 0
    mag_val = v_f32[u_cols.astype(np.int64), mag_idx]
    signed_unit = np.where(is_neg, -mag_val, mag_val)
    return (signed_unit * row_scales[:, None]).astype(np.float32)


# ---------------------------------------------------------------------------
# Part 3: Pure-NumPy & GPU (Triton / PyTorch) LUT4 Quantizers (NO_SINQ)
# ---------------------------------------------------------------------------


def quantize_dequantize_lut4_numpy(
    weight: np.ndarray,
    *,
    mode: str,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 10,
    return_packed: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy CPU reference quantize-dequantize for `lut4_ind6` & `lut4_shared11`.

    Uses exact MMA-interleaved `g=16` sub-groups (`Group A = K[0:8]+K[16:24]`,
    `Group B = K[8:16]+K[24:32]`), `NO_SINQ`, row-scale grid `RMS/16 * 2^(j/16)`
    over `j = j_min..j_max` (inclusive), and 1-step closed-form L2 row-scale refinement.
    """
    if mode not in ("lut4_ind6", "lut4_shared11"):
        raise ValueError(f"Unknown LUT4 mode {mode!r}")
    w_f32 = np.asarray(weight, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    v_u8 = parse_lut4_e4m3_bytes()
    v_np = g1.decode_e4m3fn_u8_to_f32(v_u8)  # [64, 8]
    h_np = 0.5 * (v_np[:, 1:] + v_np[:, :-1])  # [64, 7]

    abs_w = np.abs(w_f32)
    pad_k = (32 - (cols % 32)) % 32
    k_pad = cols + pad_k
    num_k32 = k_pad // 32

    if pad_k > 0:
        abs_pad = np.pad(abs_w, ((0, 0), (0, pad_k)), mode="constant")
        mask_pad = np.concatenate(
            [np.ones((cols,), dtype=np.float32), np.zeros((pad_k,), dtype=np.float32)]
        )
    else:
        abs_pad = abs_w
        mask_pad = np.ones((cols,), dtype=np.float32)

    # Permute K32 blocks to MMA interleaved layout: [N, num_k32, 2, 16]
    abs_mma = (
        abs_pad.reshape(rows, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :]
        .reshape(rows, num_k32, 2, 16)
        .copy()
    )
    mask_mma = (
        mask_pad.reshape(num_k32, 4, 8)[:, _MMA_CHUNK_PERM, :].reshape(1, num_k32, 2, 16).copy()
    )

    row_rms = np.maximum(np.sqrt(np.mean(abs_w * abs_w, axis=1, keepdims=True)), 1e-20) / 16.0
    best_loss = np.full((rows, 1), np.inf, dtype=np.float32)
    best_u = np.zeros((rows, num_k32, 2), dtype=np.int64)
    best_s = np.ones((rows, 1), dtype=np.float32)

    for j in range(j_min, j_max + 1):
        s = (row_rms * (2.0 ** (j / 16.0))).astype(np.float32)  # [N, 1]
        z = abs_mma / s[:, :, None, None]  # [N, num_k32, 2, 16]
        err_g = np.empty((64, rows, num_k32, 2), dtype=np.float32)
        for u in range(64):
            idx = np.searchsorted(h_np[u], z, side="left")
            q = v_np[u][idx] * s[:, :, None, None]
            diff = (q - abs_mma) * mask_mma
            err_g[u] = np.sum(diff * diff, axis=-1)

        if mode == "lut4_ind6":
            arg_u = np.argmin(err_g, axis=0)  # [N, num_k32, 2]
            min_e = np.min(err_g, axis=0)  # [N, num_k32, 2]
            loss = np.sum(min_e, axis=(1, 2), keepdims=False)[:, None]
        else:
            err_p = err_g.reshape(32, 2, rows, num_k32, 2)
            arg_a = np.argmin(err_p[..., 0], axis=0)  # [2, N, num_k32]
            min_a = np.min(err_p[..., 0], axis=0)
            arg_b = np.argmin(err_p[..., 1], axis=0)
            min_b = np.min(err_p[..., 1], axis=0)
            joint = min_a + min_b  # [2, N, num_k32]
            bh = (joint[1] < joint[0]).astype(np.int64)  # [N, num_k32]
            min_j = np.where(bh == 1, joint[1], joint[0])
            best_a = np.where(bh == 1, arg_a[1], arg_a[0])
            best_b = np.where(bh == 1, arg_b[1], arg_b[0])
            arg_u = np.stack([2 * best_a + bh, 2 * best_b + bh], axis=-1)
            loss = np.sum(min_j, axis=1, keepdims=True)

        better = loss < best_loss
        best_loss = np.where(better, loss, best_loss)
        best_s = np.where(better, s, best_s)
        best_u = np.where(better[:, :, None], arg_u, best_u)

    # Reconstruct winning magnitudes and 3-bit indices in MMA layout, then invert permutation.
    z_best = abs_mma / best_s[:, :, None, None]  # [N, num_k32, 2, 16]
    a_mma = np.empty((rows, num_k32, 2, 16), dtype=np.uint8)
    v_mma = np.empty((rows, num_k32, 2, 16), dtype=np.float32)
    for r in range(rows):
        for k in range(num_k32):
            for ab in range(2):
                u = int(best_u[r, k, ab])
                idx = np.searchsorted(h_np[u], z_best[r, k, ab], side="left").astype(np.uint8)
                a_mma[r, k, ab] = idx
                v_mma[r, k, ab] = v_np[u][idx]

    q_unit = v_mma.reshape(rows, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :].reshape(rows, k_pad)[
        :, :cols
    ]
    a_cols = a_mma.reshape(rows, num_k32, 4, 8)[:, :, _MMA_CHUNK_PERM, :].reshape(rows, k_pad)[
        :, :cols
    ]

    is_neg = np.signbit(w_f32)
    signed_unit = np.where(is_neg, -q_unit, q_unit)
    y_pre = (signed_unit * best_s).astype(np.float32)
    err_pre = float(np.sum((w_f32.astype(np.float64) - y_pre.astype(np.float64)) ** 2))

    if refine_l2:
        num64 = np.sum(abs_w.astype(np.float64) * q_unit.astype(np.float64), axis=1, keepdims=True)
        den64 = np.sum(q_unit.astype(np.float64) ** 2, axis=1, keepdims=True)
        s_ref = np.where(
            den64 > 0.0, (num64 / np.where(den64 > 0.0, den64, 1.0)).astype(np.float32), best_s
        )
        y = (signed_unit * s_ref).astype(np.float32)
        final_s = s_ref.reshape(-1)
    else:
        y = y_pre
        final_s = best_s.reshape(-1)

    sig = float(np.sum(w_f32.astype(np.float64) ** 2))
    err = float(np.sum((w_f32.astype(np.float64) - y.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig / err) if err > 0.0 and sig > 0.0 else float("inf")
    sqnr_pre = 10.0 * math.log10(sig / err_pre) if err_pre > 0.0 and sig > 0.0 else float("inf")
    max_abs_err = float(np.max(np.abs(w_f32.astype(np.float64) - y.astype(np.float64))))
    profile_counts = np.bincount(best_u.reshape(-1), minlength=64).tolist()

    stats: dict[str, Any] = {
        "numel": rows * cols,
        "signal_power": sig,
        "error_power": err,
        "error_power_pre_refine": err_pre,
        "sqnr_db": sqnr,
        "sqnr_db_pre_refine": sqnr_pre,
        "max_abs_err": max_abs_err,
        "profile_counts": [int(c) for c in profile_counts],
    }
    if return_packed:
        nibbles = (a_cols | (is_neg.astype(np.uint8) << np.uint8(3))).astype(np.uint8)
        stats["packed"] = pack_lut4_reference_numpy(
            nibbles, best_u.astype(np.uint16), final_s, mode=mode
        )
    return y, stats


def _build_lut4_table_torch(device: Any) -> Any:
    """Return `(64, 8)` float32 LUT4 codebook tensor on `device` from exact E4M3 bytes."""
    import torch  # noqa: PLC0415

    v_f32 = g1.decode_e4m3fn_u8_to_f32(parse_lut4_e4m3_bytes())
    return torch.from_numpy(v_f32).to(device=device, dtype=torch.float32).contiguous()


_TRITON_LUT4_KERNEL_CACHE: dict[str, Any] = {}


def _get_triton_lut4_kernel() -> Any | None:
    """Lazily compile/cache the fused single-launch Triton LUT4 grid-search kernel."""
    if "kernel" in _TRITON_LUT4_KERNEL_CACHE:
        return _TRITON_LUT4_KERNEL_CACHE["kernel"]
    try:
        import triton  # noqa: PLC0415
        import triton.language as tl  # noqa: PLC0415
    except ImportError:
        _TRITON_LUT4_KERNEL_CACHE["kernel"] = None
        return None

    @triton.jit
    def _lut4_all_j_kernel(
        abs_mma_ptr,
        mask_mma_ptr,
        row_rms_ptr,
        j_mult_ptr,
        v_ptr,
        h_ptr,
        out_e_ptr,
        out_u_ptr,
        n_rows,
        num_k32,
        num_j: tl.constexpr,
        shared11: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // num_k32
        k32 = pid % num_k32
        if row >= n_rows:
            return

        r_rms = tl.load(row_rms_ptr + row)
        base = (row * num_k32 + k32) * 32
        mbase = k32 * 32
        offs16 = tl.arange(0, 16)
        a_a = tl.load(abs_mma_ptr + base + offs16)
        a_b = tl.load(abs_mma_ptr + base + 16 + offs16)
        m_a = tl.load(mask_mma_ptr + mbase + offs16)[None, :]
        m_b = tl.load(mask_mma_ptr + mbase + 16 + offs16)[None, :]

        u = tl.arange(0, 64)
        v0 = tl.load(v_ptr + u * 8 + 0)[:, None]
        v1 = tl.load(v_ptr + u * 8 + 1)[:, None]
        v2 = tl.load(v_ptr + u * 8 + 2)[:, None]
        v3 = tl.load(v_ptr + u * 8 + 3)[:, None]
        v4 = tl.load(v_ptr + u * 8 + 4)[:, None]
        v5 = tl.load(v_ptr + u * 8 + 5)[:, None]
        v6 = tl.load(v_ptr + u * 8 + 6)[:, None]
        v7 = tl.load(v_ptr + u * 8 + 7)[:, None]

        h0 = tl.load(h_ptr + u * 7 + 0)[:, None]
        h1 = tl.load(h_ptr + u * 7 + 1)[:, None]
        h2 = tl.load(h_ptr + u * 7 + 2)[:, None]
        h3 = tl.load(h_ptr + u * 7 + 3)[:, None]
        h4 = tl.load(h_ptr + u * 7 + 4)[:, None]
        h5 = tl.load(h_ptr + u * 7 + 5)[:, None]
        h6 = tl.load(h_ptr + u * 7 + 6)[:, None]

        stride_j = n_rows * num_k32
        is_odd = (u & 1) == 1

        for ji in range(num_j):
            mult = tl.load(j_mult_ptr + ji)
            s = r_rms * mult
            inv_s = 1.0 / s

            za2 = (a_a * inv_s)[None, :]
            qa = tl.where(
                za2 <= h0,
                v0,
                tl.where(
                    za2 <= h1,
                    v1,
                    tl.where(
                        za2 <= h2,
                        v2,
                        tl.where(
                            za2 <= h3,
                            v3,
                            tl.where(
                                za2 <= h4,
                                v4,
                                tl.where(za2 <= h5, v5, tl.where(za2 <= h6, v6, v7)),
                            ),
                        ),
                    ),
                ),
            )
            da = (qa * s - a_a[None, :]) * m_a
            ea = tl.sum(da * da, axis=1)

            zb2 = (a_b * inv_s)[None, :]
            qb = tl.where(
                zb2 <= h0,
                v0,
                tl.where(
                    zb2 <= h1,
                    v1,
                    tl.where(
                        zb2 <= h2,
                        v2,
                        tl.where(
                            zb2 <= h3,
                            v3,
                            tl.where(
                                zb2 <= h4,
                                v4,
                                tl.where(zb2 <= h5, v5, tl.where(zb2 <= h6, v6, v7)),
                            ),
                        ),
                    ),
                ),
            )
            db = (qb * s - a_b[None, :]) * m_b
            eb = tl.sum(db * db, axis=1)

            if shared11:
                ea0 = tl.where(is_odd, float("inf"), ea)
                eb0 = tl.where(is_odd, float("inf"), eb)
                ea1 = tl.where(is_odd, ea, float("inf"))
                eb1 = tl.where(is_odd, eb, float("inf"))
                mina0, ua0 = tl.min(ea0, axis=0, return_indices=True)
                minb0, ub0 = tl.min(eb0, axis=0, return_indices=True)
                mina1, ua1 = tl.min(ea1, axis=0, return_indices=True)
                minb1, ub1 = tl.min(eb1, axis=0, return_indices=True)
                j0 = mina0 + minb0
                j1 = mina1 + minb1
                pick1 = j1 < j0
                min_e = tl.where(pick1, j1, j0)
                ua = tl.where(pick1, ua1, ua0)
                ub = tl.where(pick1, ub1, ub0)
            else:
                mina, ua = tl.min(ea, axis=0, return_indices=True)
                minb, ub = tl.min(eb, axis=0, return_indices=True)
                min_e = mina + minb

            idx_out = ji * stride_j + pid
            tl.store(out_e_ptr + idx_out, min_e)
            tl.store(out_u_ptr + idx_out * 2 + 0, ua.to(tl.int16))
            tl.store(out_u_ptr + idx_out * 2 + 1, ub.to(tl.int16))

    _TRITON_LUT4_KERNEL_CACHE["kernel"] = _lut4_all_j_kernel
    return _lut4_all_j_kernel


def quantize_dequantize_lut4_torch(
    weight: Any,
    *,
    mode: str,
    refine_l2: bool = True,
    j_min: int = -10,
    j_max: int = 10,
    chunk_rows: int = 256,
    v_table: Any | None = None,
    use_triton: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Quantize-dequantize 2D `[N, K]` weight with `lut4_ind6` or `lut4_shared11` (`NO_SINQ`).

    Uses the fused Triton kernel on CUDA when available (15x faster, bit-exact equivalent),
    with a pure-PyTorch fallback for CPU / non-Triton environments.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if mode not in ("lut4_ind6", "lut4_shared11"):
        raise ValueError(f"Unknown LUT4 mode {mode!r}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")

    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    v_t = _build_lut4_table_torch(dev) if v_table is None else v_table
    h_t = (0.5 * (v_t[:, 1:] + v_t[:, :-1])).contiguous()  # [64, 7]

    triton_kernel = _get_triton_lut4_kernel() if (use_triton and dev.type == "cuda") else None
    j_exps = [2.0 ** (j / 16.0) for j in range(j_min, j_max + 1)]
    num_j = len(j_exps)
    j_mults_t = torch.tensor(j_exps, device=dev, dtype=torch.float32)

    with torch.no_grad():
        w_f32 = weight.to(dtype=torch.float32)
        abs_w = w_f32.abs()
        pad_k = (32 - (cols % 32)) % 32
        k_pad = cols + pad_k
        num_k32 = k_pad // 32

        if pad_k > 0:
            mask_full = torch.cat(
                [
                    torch.ones((cols,), device=dev, dtype=torch.float32),
                    torch.zeros((pad_k,), device=dev, dtype=torch.float32),
                ]
            )
        else:
            mask_full = torch.ones((cols,), device=dev, dtype=torch.float32)

        perm_idx = torch.tensor(_MMA_CHUNK_PERM, device=dev, dtype=torch.long)
        mask_mma = (
            mask_full.view(num_k32, 4, 8)
            .index_select(1, perm_idx)
            .reshape(num_k32, 32)
            .contiguous()
        )
        row_rms = abs_w.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-20) / 16.0

        out = torch.empty((rows, cols), dtype=torch.float32, device=dev)
        sig_sum = 0.0
        err_sum = 0.0
        err_pre_sum = 0.0
        max_abs_err = 0.0
        exact_zeros = int((w_f32 == 0.0).sum().item())
        near_zeros = int((abs_w < 1e-4).sum().item())
        near_zero_err_sum = 0.0
        profile_counts = torch.zeros((64,), dtype=torch.int64, device=dev)

        eff_chunk = max(chunk_rows, 2048) if triton_kernel is not None else chunk_rows
        for r0 in range(0, rows, eff_chunk):
            r1 = min(r0 + eff_chunk, rows)
            bsz = r1 - r0
            w_c = w_f32[r0:r1]
            abs_c = abs_w[r0:r1]
            r_c = row_rms[r0:r1]

            abs_pad = F.pad(abs_c, (0, pad_k), value=0.0) if pad_k > 0 else abs_c
            abs_mma = (
                abs_pad.view(bsz, num_k32, 4, 8)
                .index_select(2, perm_idx)
                .reshape(bsz, num_k32, 32)
                .contiguous()
            )

            if triton_kernel is not None:
                out_e = torch.empty((num_j, bsz, num_k32), device=dev, dtype=torch.float32)
                out_u = torch.empty((num_j, bsz, num_k32, 2), device=dev, dtype=torch.int16)
                triton_kernel[(bsz * num_k32,)](
                    abs_mma,
                    mask_mma,
                    r_c.squeeze(1).contiguous(),
                    j_mults_t,
                    v_t,
                    h_t,
                    out_e,
                    out_u,
                    bsz,
                    num_k32,
                    num_j=num_j,
                    shared11=(mode == "lut4_shared11"),
                )
                row_losses = out_e.sum(dim=2)  # [num_j, bsz]
                best_ji = row_losses.argmin(dim=0)  # [bsz]
                best_s = r_c * j_mults_t[best_ji].unsqueeze(1)  # [bsz, 1]
                row_idx = torch.arange(bsz, device=dev)
                best_u = out_u[best_ji, row_idx].to(dtype=torch.int64)  # [bsz, num_k32, 2]
            else:
                best_loss = torch.full((bsz, 1), float("inf"), dtype=torch.float32, device=dev)
                best_u = torch.zeros((bsz, num_k32, 2), dtype=torch.int64, device=dev)
                best_s = torch.ones((bsz, 1), dtype=torch.float32, device=dev)
                mask_bcast = mask_mma.view(1, 1, num_k32, 2, 16)
                abs_mma_5d = abs_mma.view(1, bsz, num_k32, 2, 16)

                for mult in j_exps:
                    s = r_c * mult  # [B, 1]
                    z_flat = (
                        (abs_mma.view(bsz, k_pad) / s).reshape(1, -1).expand(64, -1).contiguous()
                    )
                    idx = torch.searchsorted(h_t, z_flat)
                    q = v_t.gather(1, idx).view(64, bsz, num_k32, 2, 16) * s.view(1, bsz, 1, 1, 1)
                    diff = (q - abs_mma_5d) * mask_bcast
                    e = diff.square().sum(dim=-1)  # [64, B, num_k32, 2]
                    if mode == "lut4_ind6":
                        min_e, arg_u = e.min(dim=0)  # [B, num_k32, 2]
                        loss = min_e.sum(dim=(1, 2)).unsqueeze(1)
                    else:
                        e_p = e.view(32, 2, bsz, num_k32, 2)
                        min_a, arg_a = e_p[..., 0].min(dim=0)  # [2, B, num_k32]
                        min_b, arg_b = e_p[..., 1].min(dim=0)
                        joint = min_a + min_b
                        bh = (joint[1] < joint[0]).to(torch.int64)
                        min_j = torch.where(bh == 1, joint[1], joint[0])
                        best_a = torch.where(bh == 1, arg_a[1], arg_a[0])
                        best_b = torch.where(bh == 1, arg_b[1], arg_b[0])
                        arg_u = torch.stack([2 * best_a + bh, 2 * best_b + bh], dim=-1)
                        loss = min_j.sum(dim=1, keepdim=True)
                    better = loss < best_loss
                    best_loss = torch.where(better, loss, best_loss)
                    best_s = torch.where(better, s, best_s)
                    best_u = torch.where(better.unsqueeze(-1), arg_u, best_u)

            # Reconstruct winning magnitudes in MMA layout and invert permutation.
            profile_counts += torch.bincount(best_u.reshape(-1), minlength=64)
            h_sel = h_t[best_u]  # [B, num_k32, 2, 7]
            v_sel = v_t[best_u]  # [B, num_k32, 2, 8]
            z_best = (abs_mma / best_s.unsqueeze(-1)).view(bsz, num_k32, 2, 16).contiguous()
            a_best = torch.searchsorted(h_sel, z_best)  # [B, num_k32, 2, 16]
            v_mma = v_sel.gather(3, a_best)  # [B, num_k32, 2, 16]
            q_unit = (
                v_mma.view(bsz, num_k32, 4, 8)
                .index_select(2, perm_idx)
                .reshape(bsz, k_pad)[:, :cols]
            )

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
            "profile_counts": [int(v) for v in profile_counts.cpu().tolist()],
        }
        return out, stats


# ---------------------------------------------------------------------------
# Part 4: Whole-Model Streaming GPU Evaluator
# ---------------------------------------------------------------------------


def _accumulate_silver_family_stats(
    families: dict[str, dict[str, Any]],
    family: str,
    stats: Mapping[str, Any],
    phys: Mapping[str, Any],
    *,
    quant_kind: str,
) -> None:
    acc = families.setdefault(
        family,
        {
            "tensors": 0,
            "gold_protected_tensors": 0,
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
            "profile_counts": [0] * 64,
        },
    )
    acc["tensors"] += 1
    if quant_kind == "lut5_gold":
        acc["gold_protected_tensors"] += 1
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
    pc = stats.get("profile_counts") or []
    if len(pc) == 64:
        for i in range(64):
            acc["profile_counts"][i] += int(pc[i])


def _finalize_silver_family_stats(families: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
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
        pc = list(acc["profile_counts"])
        pc_total = sum(pc)
        out[fam] = {
            "tensors": int(acc["tensors"]),
            "gold_protected_tensors": int(acc["gold_protected_tensors"]),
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
            "active_lut4_profiles": sum(1 for c in pc if c > 0) if pc_total > 0 else 0,
            "top5_lut4_profile_pct": (
                sorted(
                    [(round(100.0 * c / pc_total, 2), i) for i, c in enumerate(pc)],
                    reverse=True,
                )[:5]
                if pc_total > 0
                else []
            ),
        }
    return out


def run_whole_model_streaming_lut4_silver(
    *,
    preset_name: str,
    bf16_dir: Path,
    gold_dir: Path,
    teacher_cache: Path | None,
    corpus_path: Path,
    eval_mode: str,
    max_seq_len: int,
    device_str: str,
    out_json: Path,
    extra_gold_suffixes: Sequence[str] = (),
    chunk_rows: int = 256,
) -> dict[str, Any]:
    """Run whole-model streaming GPU Gate 1 evaluation for a LUT4 Silver preset."""
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415
    from transformers.masking_utils import (  # noqa: PLC0415
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    import bench.bench_v2_matrix_accuracy as v2  # noqa: PLC0415

    t_start = time.perf_counter()
    preset = SILVER_PRESETS[preset_name]
    model_slug = preset.model_slug
    gold_suffixes = tuple(dict.fromkeys((*preset.default_gold_suffixes, *extra_gold_suffixes)))

    bf16_dir = Path(bf16_dir).resolve()
    gold_dir = Path(gold_dir).resolve()
    corpus_path = Path(corpus_path).resolve()
    out_json = Path(out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    mspec = v2.MODEL_SPECS[model_slug]
    gold_spec = g1.load_gold_protection_spec(gold_dir)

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

    # Load or verify exact BF16 teacher cache (same contract as bench_lut5_sel_gate1).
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
        raise FileNotFoundError(
            f"Matched BF16 teacher cache required for apples-to-apples Gate 1: {teacher_cache}"
        )

    dev = torch.device(device_str)
    v4_table = _build_lut4_table_torch(dev)
    v5_table = g1._build_lut5_table_torch(dev, zero_slot=False)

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
    dense_gold_protected_keys: list[str] = []
    moe_experts_quantized_count = 0
    moe_super_experts_kept_count = 0
    used_lut4 = False
    used_lut5 = False

    lossy_dense_bytes = 0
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
    all_max_abs_err = 0.0
    all_min_tensor_sqnr = float("inf")
    worst_tensors: list[dict[str, Any]] = []

    t_fwd_start = time.perf_counter()
    quant_seconds = 0.0
    try:
        with torch.no_grad():
            with torch.device("meta"):
                meta_text = AutoModel.from_config(tcfg, trust_remote_code=True)

            # 1. Embed tokens (0-ULP parity with bitmap_bf16).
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

            # 3. Stream decoder layers.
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
                        rows_d, cols_d = int(tensor.shape[0]), int(tensor.shape[1])
                        is_gold_protected = preset.dense_mode == "lut5_gold" or any(
                            full_key.endswith(suf) for suf in gold_suffixes
                        )
                        if is_gold_protected:
                            used_lut5 = True
                            ones_c = torch.ones((cols_d,), device=dev, dtype=torch.float32)
                            q_f32, q_stats = g1.quantize_dequantize_lut5_torch(
                                tensor,
                                ones_c,
                                group_size=32,
                                zero_slot=False,
                                refine_l2=True,
                                chunk_rows=chunk_rows,
                                v_table=v5_table,
                            )
                            del ones_c
                            phys = g1.compute_tensor_physical_bytes(
                                rows_d,
                                cols_d,
                                variant="lut5_sel",
                                group_size=32,
                                has_input_scale=False,
                            )
                            q_kind = "lut5_gold"
                            if preset.dense_mode != "lut5_gold":
                                dense_gold_protected_keys.append(full_key)
                        else:
                            used_lut4 = True
                            q_f32, q_stats = quantize_dequantize_lut4_torch(
                                tensor,
                                mode=preset.dense_mode,
                                refine_l2=True,
                                chunk_rows=chunk_rows,
                                v_table=v4_table,
                            )
                            phys = compute_lut4_physical_bytes(
                                rows_d, cols_d, mode=preset.dense_mode
                            )
                            q_kind = preset.dense_mode

                        tensor = q_f32.to(dtype=torch.bfloat16)
                        del q_f32

                        fam = g1.classify_projection_family(
                            full_key, model_slug=model_slug, layer_types=layer_types
                        )
                        _accumulate_silver_family_stats(
                            families, fam, q_stats, phys, quant_kind=q_kind
                        )

                        dense_quantized_count += 1
                        lossy_dense_bytes += int(phys["total_bytes"])
                        lossy_dense_params += int(q_stats["numel"])
                        dense_sig_sum += float(q_stats["signal_power"])
                        dense_err_sum += float(q_stats["error_power"])
                        all_sig_sum += float(q_stats["signal_power"])
                        all_err_sum += float(q_stats["error_power"])
                        all_err_pre_sum += float(q_stats["error_power_pre_refine"])
                        all_max_abs_err = max(all_max_abs_err, float(q_stats["max_abs_err"]))
                        sqnr_val = float(q_stats["sqnr_db"])
                        if math.isfinite(sqnr_val):
                            dense_param_sqnr_sum += sqnr_val * int(q_stats["numel"])
                            all_param_sqnr_sum += sqnr_val * int(q_stats["numel"])
                            all_min_tensor_sqnr = min(all_min_tensor_sqnr, sqnr_val)
                            gold_alt = g1.compute_tensor_physical_bytes(
                                rows_d,
                                cols_d,
                                variant="lut5_sel",
                                group_size=32,
                                has_input_scale=False,
                            )
                            worst_tensors.append(
                                {
                                    "sqnr_db": round(sqnr_val, 4),
                                    "max_abs_err": round(float(q_stats["max_abs_err"]), 6),
                                    "tensor": full_key,
                                    "family": fam,
                                    "shape": [rows_d, cols_d],
                                    "quant_kind": q_kind,
                                    "delta_mib_if_gold": round(
                                        (int(gold_alt["total_bytes"]) - int(phys["total_bytes"]))
                                        / float(1024**2),
                                        3,
                                    ),
                                }
                            )

                    # Case B: 3D MoE routed experts (protect exact Super Expert IDs at 0-ULP BF16).
                    elif tensor.ndim == 3 and ".experts." in full_key:
                        exp_pref = full_key.rsplit(".", 1)[0]
                        if exp_pref in moe_specs and preset.moe_mode is not None:
                            used_lut4 = True
                            m_info = moe_specs[exp_pref]
                            se_set = set(m_info["super_expert_ids"])
                            num_e = int(tensor.shape[0])
                            bb_ids = [e for e in range(num_e) if e not in se_set]
                            if full_key.endswith(".gate_up_proj"):
                                moe_super_experts_kept_count += len(se_set)
                                moe_experts_quantized_count += len(bb_ids)

                            fam = g1.classify_projection_family(
                                full_key, model_slug=model_slug, layer_types=layer_types
                            )
                            rows_e, cols_e = int(tensor.shape[1]), int(tensor.shape[2])
                            phys_e = compute_lut4_physical_bytes(
                                rows_e, cols_e, mode=preset.moe_mode
                            )

                            for eid in bb_ids:
                                q_f32, q_stats = quantize_dequantize_lut4_torch(
                                    tensor[eid],
                                    mode=preset.moe_mode,
                                    refine_l2=True,
                                    chunk_rows=chunk_rows,
                                    v_table=v4_table,
                                )
                                tensor[eid].copy_(q_f32.to(dtype=torch.bfloat16))
                                del q_f32

                                _accumulate_silver_family_stats(
                                    families, fam, q_stats, phys_e, quant_kind=preset.moe_mode
                                )
                                lossy_moe_bytes += int(phys_e["total_bytes"])
                                lossy_moe_params += int(q_stats["numel"])
                                all_sig_sum += float(q_stats["signal_power"])
                                all_err_sum += float(q_stats["error_power"])
                                all_err_pre_sum += float(q_stats["error_power_pre_refine"])
                                all_max_abs_err = max(
                                    all_max_abs_err, float(q_stats["max_abs_err"])
                                )
                                sqnr_val = float(q_stats["sqnr_db"])
                                if math.isfinite(sqnr_val):
                                    all_param_sqnr_sum += sqnr_val * int(q_stats["numel"])
                                    all_min_tensor_sqnr = min(all_min_tensor_sqnr, sqnr_val)
                                    worst_tensors.append(
                                        {
                                            "sqnr_db": round(sqnr_val, 4),
                                            "max_abs_err": round(float(q_stats["max_abs_err"]), 6),
                                            "tensor": f"{full_key}[{eid}]",
                                            "family": fam,
                                            "shape": [rows_e, cols_e],
                                            "quant_kind": preset.moe_mode,
                                        }
                                    )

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
                        f"[lut4-g1] {preset_name} layer {layer_idx + 1}/{num_layers} "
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

    expected_dense = len(gold_spec["dense_specs"])
    if dense_quantized_count != expected_dense:
        raise RuntimeError(
            f"Quantized dense tensor count {dense_quantized_count} "
            f"!= Gold manifest {expected_dense}"
        )

    # 5. Exact full-vocabulary scoring against BF16 teacher.
    scores = v2._score_hiddens_exact(
        preset_name,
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
    codebook_bytes = (LUT4_CODEBOOK_BYTES if used_lut4 else 0) + (
        LUT5_CODEBOOK_BYTES if used_lut5 else 0
    )
    lossy_total_bytes = lossy_dense_bytes + lossy_moe_bytes + codebook_bytes
    lossy_total_params = lossy_dense_params + lossy_moe_params
    gpu_resident_bytes = gold_spec["fixed_non_lossy_bytes"] + lossy_total_bytes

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

    worst_tensors.sort(key=lambda item: float(item["sqnr_db"]))
    fam_summary = _finalize_silver_family_stats(families)

    ledger = {
        "gpu_resident_bytes": gpu_resident_bytes,
        "gpu_resident_gib": round(gpu_resident_bytes / _GIB, 4),
        "gpu_resident_gb": round(gpu_resident_bytes / _GB, 4),
        "fixed_non_lossy_bytes": gold_spec["fixed_non_lossy_bytes"],
        "lossy_dense_bytes": lossy_dense_bytes,
        "lossy_moe_backbone_bytes": lossy_moe_bytes,
        "global_codebook_bytes": codebook_bytes,
        "lossy_total_bytes": lossy_total_bytes,
        "lossy_total_params": lossy_total_params,
        "lossy_bpw": round((lossy_total_bytes * 8.0) / float(max(lossy_total_params, 1)), 5),
        "dense_lossy_bpw": round((lossy_dense_bytes * 8.0) / float(max(lossy_dense_params, 1)), 5),
        "moe_lossy_bpw": (
            round((lossy_moe_bytes * 8.0) / float(lossy_moe_params), 5)
            if lossy_moe_params > 0
            else None
        ),
        "gold_ref_gpu_resident_gib": round(gold_spec["gold_gpu_resident_gib"], 4),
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
        "min_tensor_sqnr_db": round(all_min_tensor_sqnr, 4),
        "max_abs_err": round(all_max_abs_err, 6),
    }

    payload = {
        "schema_version": "bitloom.lut4_shared_silver.gate1.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_slug,
        "preset": preset_name,
        "preset_config": {
            "dense_mode": preset.dense_mode,
            "moe_mode": preset.moe_mode,
            "gold_protected_suffixes": list(gold_suffixes),
            "gold_protected_tensors": dense_gold_protected_keys,
            "sinq_mode": "none",
            "j_grid": [-10, 10],
            "refine_l2": True,
        },
        "codebook_sha256": LUT4_E4M3_SHA256,
        "eval_mode": resolved_eval_mode,
        "corpus_sha256": corpus_sha,
        "max_seq_len": int(max_seq_len),
        "quant_seconds": round(quant_seconds, 2),
        "forward_seconds": fwd_seconds,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "parity_counts": {
            "dense_tensors_quantized": dense_quantized_count,
            "dense_tensors_gold_protected": len(dense_gold_protected_keys),
            "moe_backbone_experts_quantized": moe_experts_quantized_count,
            "moe_super_experts_protected_bf16": moe_super_experts_kept_count,
        },
        "weights": ledger,
        "offline_accuracy": scores,
        "projection_families": fam_summary,
        "worst_20_tensors": worst_tensors[:20],
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[lut4-g1] DONE {preset_name}: PPL={scores['ppl']} "
        f"(dPPL={scores['delta_ppl_vs_bf16']:+.4f}), KL={scores['kl_mean']}, "
        f"KL_p95={scores['kl_p95']}, Top1={scores['top1_match_pct']}%, "
        f"SQNR={ledger['weighted_sqnr_db']:.3f} dB (min={ledger['min_tensor_sqnr_db']:.3f} dB, "
        f"max_err={ledger['max_abs_err']:.5f}), "
        f"lossy_bpw={ledger['lossy_bpw']:.4f}, GPU={ledger['gpu_resident_gib']:.4f} GiB",
        flush=True,
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gate 1 whole-model streaming evaluator & algebra verifier for "
            "64-Profile Shared-Selector E4M3 LUT4."
        )
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "verify-algebra",
        help="Run codebook SHA-256 / 0-ULP check and exhaustive 16,777,216 PRMT+LOP3 decode check.",
    )

    p_eval = sub.add_parser("eval", help="Run whole-model streaming GPU Gate 1 evaluation.")
    p_eval.add_argument("--preset", choices=tuple(SILVER_PRESETS.keys()), required=True)
    p_eval.add_argument("--bf16-dir", type=Path, required=True)
    p_eval.add_argument("--gold-dir", type=Path, required=True)
    p_eval.add_argument("--teacher-cache", type=Path, required=True)
    p_eval.add_argument(
        "--corpus", type=Path, default=Path("eval/corpora/builtin_multi_domain.json")
    )
    p_eval.add_argument("--eval-mode", choices=("auto", "raw", "chat_model_turn"), default="auto")
    p_eval.add_argument("--max-seq-len", type=int, default=1024)
    p_eval.add_argument("--device", type=str, default="cuda:0")
    p_eval.add_argument("--chunk-rows", type=int, default=256)
    p_eval.add_argument(
        "--gold-protect-suffix",
        action="append",
        default=[],
        help="Additional tensor key suffix to protect with LUT5 Gold (g=32, NO_SINQ).",
    )
    p_eval.add_argument("--out-json", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "verify-algebra":
        cb_res = verify_lut4_codebook_exactness()
        prmt_res = verify_lut4_prmt_lop3_exhaustive()
        print(json.dumps({"codebook": cb_res, "prmt_lop3": prmt_res}, indent=2))
        return 0

    run_whole_model_streaming_lut4_silver(
        preset_name=args.preset,
        bf16_dir=args.bf16_dir,
        gold_dir=args.gold_dir,
        teacher_cache=args.teacher_cache,
        corpus_path=args.corpus,
        eval_mode=args.eval_mode,
        max_seq_len=args.max_seq_len,
        device_str=args.device,
        out_json=args.out_json,
        extra_gold_suffixes=args.gold_protect_suffix,
        chunk_rows=args.chunk_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
