"""Bit-exact pure-Python reference bit-packing for single-pass ``bitmap_fp8`` (1D K-block layout).

This module is zero-dependency pure Python and defines the ground-truth bit-level contract
matching the SM86 GPU layout byte-for-byte (`FormatPrimitive.BITMAP_BF16_FP8`, `logical_bits=8`,
`scale_granularity=ScaleGranularity.GROUP_128`):
- ``sign_mant``: ``uint8 [N, kb, k_group // 2]`` packing 2 consecutive 4-bit ``(sign1 << 3) | mant``
  nibbles per byte (low = even K, high = odd K; 128 elements = 64 bytes, 128-bit aligned).
- ``exp_bitmap``: little-endian ``uint32 [N, kb, k_group // 16]`` (16 x 2-bit exponent codes/word;
  ``0..2`` -> ``exp_dict[..., code]``, ``3`` -> escaped 4-bit exponent).
- ``exp_dict``: ``uint8 [N, 3]`` (per-row Top-3 4-bit FP8 E4M3 exponents) or ``uint8 [3]``.
- ``escape_exps``: ``uint8 [(E + 1) // 2]`` packing 2 consecutive 4-bit escaped exponents per byte
  (low nibble = even escape index, high nibble = odd escape index).
- ``block_escape_offsets``: ``uint32 [N * kb + 1]`` cumulative escape nibble offsets + end sentinel.
- ``group_scales``: little-endian ``uint16 [N, ceil(K / 128)]`` raw BF16 per-group scale factors.

The Top-3 4-bit exponent bitmap stage is strictly 0-ULP / 0-bit lossless over all 256 OCP
``float8_e4m3fn`` codewords (normals, subnormals, ``+-0.0``, and ``NaN`` ``0x7F``/``0xFF``).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core.bitmap import BITMAP_ESCAPE_CODE, bf16_u16_to_float, float_to_bf16_u16
from bitloom_core.schema import VALID_K_GROUPS

FP8_E4M3_MAX = 448.0
FP8_E4M3_BIAS = 7
BF16_BIAS = 127
FP8_E4M3_TO_BF16_EXP_OFFSET = BF16_BIAS - FP8_E4M3_BIAS  # 120
BITMAP_FP8_GROUP_SIZE = 128

# Exact unsigned BF16 bit patterns for subnormal/zero FP8 E4M3 (exp4 == 0, mant3 in 0..7):
# value = 2^-6 * (mant3 / 8) = mant3 * 2^-9.
FP8_E4M3_SUBNORMAL_BF16_LUT: tuple[int, ...] = (
    0x0000,  # m=0: +0.0
    0x3B00,  # m=1: 2^-9  (BF16 exp=118, mant=0x00)
    0x3B80,  # m=2: 2^-8  (BF16 exp=119, mant=0x00)
    0x3BC0,  # m=3: 1.5 * 2^-8 (BF16 exp=119, mant=0x40)
    0x3C00,  # m=4: 2^-7  (BF16 exp=120, mant=0x00)
    0x3C20,  # m=5: 1.25 * 2^-7 (BF16 exp=120, mant=0x20)
    0x3C40,  # m=6: 1.5 * 2^-7  (BF16 exp=120, mant=0x40)
    0x3C60,  # m=7: 1.75 * 2^-7 (BF16 exp=120, mant=0x60)
)


def _f32_round(val: float) -> float:
    """Round a Python float64 to exact IEEE-754 single precision float32."""
    (f32,) = struct.unpack("<f", struct.pack("<f", float(val)))
    return float(f32)


def split_fp8_e4m3_u8(u8: int) -> tuple[int, int]:
    """Split a raw 8-bit ``float8_e4m3fn`` byte into ``(sign_mant_u4, exp_u4)``."""
    if not (0 <= u8 <= 0xFF):
        raise ValueError(f"FP8 E4M3 raw uint8 out of range [0, 0xFF]: {u8:#x}")
    sign_mant = ((u8 >> 4) & 0x8) | (u8 & 0x7)
    exp4 = (u8 >> 3) & 0xF
    return sign_mant, exp4


def reconstruct_fp8_e4m3_u8(sign_mant_u4: int, exp_u4: int) -> int:
    """Reconstruct a raw 8-bit ``float8_e4m3fn`` byte from ``(sign_mant_u4, exp_u4)``."""
    if not (0 <= sign_mant_u4 <= 0xF):
        raise ValueError(f"sign_mant_u4 out of range [0, 0xF]: {sign_mant_u4:#x}")
    if not (0 <= exp_u4 <= 0xF):
        raise ValueError(f"exp_u4 out of range [0, 0xF]: {exp_u4:#x}")
    return ((sign_mant_u4 & 0x8) << 4) | ((exp_u4 & 0xF) << 3) | (sign_mant_u4 & 0x7)


def fp8_e4m3_parts_to_bf16_u16(sign_mant_u4: int, exp_u4: int) -> int:
    """Convert ``(sign_mant_u4, exp_u4)`` directly to exact IEEE-754 BF16 ``uint16`` (zero FP ops).

    Matches ``torch.float8_e4m3fn -> torch.bfloat16`` bit-for-bit across all 256 codewords:
    - ``exp_u4 == 0`` -> ``(sign << 15) | FP8_E4M3_SUBNORMAL_BF16_LUT[mant3]`` (preserves ``-0.0``).
    - ``exp_u4 == 15 and mant3 == 7`` (``0x7F``/``0xFF``) -> ``0x7FC0`` (canonical quiet NaN).
    - Otherwise -> ``(sign << 15) | ((exp_u4 + 120) << 7) | (mant3 << 4)``.
    """
    if not (0 <= sign_mant_u4 <= 0xF):
        raise ValueError(f"sign_mant_u4 out of range [0, 0xF]: {sign_mant_u4:#x}")
    if not (0 <= exp_u4 <= 0xF):
        raise ValueError(f"exp_u4 out of range [0, 0xF]: {exp_u4:#x}")

    sign16 = (sign_mant_u4 & 0x8) << 12
    mant3 = sign_mant_u4 & 0x7
    if exp_u4 == 0:
        return sign16 | FP8_E4M3_SUBNORMAL_BF16_LUT[mant3]
    if exp_u4 == 15 and mant3 == 7:
        return 0x7FC0
    return sign16 | ((exp_u4 + FP8_E4M3_TO_BF16_EXP_OFFSET) << 7) | (mant3 << 4)


def fp8_e4m3_u8_to_bf16_u16(u8: int) -> int:
    """Convert a raw 8-bit ``float8_e4m3fn`` byte to exact IEEE-754 BF16 ``uint16``."""
    sm4, exp4 = split_fp8_e4m3_u8(u8)
    return fp8_e4m3_parts_to_bf16_u16(sm4, exp4)


def fp8_e4m3_u8_to_float(u8: int) -> float:
    """Convert a raw 8-bit ``float8_e4m3fn`` byte to an exact Python ``float``."""
    return bf16_u16_to_float(fp8_e4m3_u8_to_bf16_u16(u8))


def float_to_fp8_e4m3_u8(value: float) -> int:
    """Convert a Python ``float`` to saturating OCP ``float8_e4m3fn`` ``uint8`` (RNE).

    Bit-exact with ``torch.tensor([value], dtype=torch.float32).to(torch.float8_e4m3fn)``.
    """
    fval = float(value)
    if math.isnan(fval):
        sign8 = 0x80 if math.copysign(1.0, fval) < 0.0 else 0x00
        return sign8 | 0x7F
    sign8 = 0x80 if math.copysign(1.0, fval) < 0.0 else 0x00
    if math.isinf(fval) or abs(fval) >= FP8_E4M3_MAX:
        return sign8 | 0x7E

    (u32,) = struct.unpack("<I", struct.pack("<f", fval))
    abs_u32 = u32 & 0x7FFFFFFF

    if abs_u32 < 0x3C800000:
        # Subnormal / zero region (|x| < 2^-6): quantum is 2^-9.
        if abs_u32 < 0x3A000000:
            return sign8
        exp_f32 = abs_u32 >> 23
        mant24 = 0x800000 | (abs_u32 & 0x7FFFFF)
        shift = 141 - exp_f32  # in [21, 25]
        q = mant24 >> shift
        rem = mant24 & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1) != 0):
            q += 1
        return sign8 | (q & 0x7F)

    lsb = (abs_u32 >> 20) & 1
    rounded = abs_u32 + 0x7FFFF + lsb
    if rounded >= 0x43E00000:
        return sign8 | 0x7E
    mag7 = ((rounded - 0x3C000000) >> 20) & 0x7F
    return sign8 | mag7


def top3_fp8_exponents_from_counts(counts: Sequence[int]) -> tuple[int, int, int]:
    """Select the Top-3 distinct 4-bit exponents sorted by ``(-count[e], e)``."""
    if len(counts) != 16:
        raise ValueError(f"counts must have length 16, got {len(counts)}")
    ordered = sorted(range(16), key=lambda e: (-int(counts[e]), e))
    return ordered[0], ordered[1], ordered[2]


def _pack_escape_nibbles(nibbles: Sequence[int]) -> bytes:
    num_esc = len(nibbles)
    if num_esc == 0:
        return b""
    out = bytearray((num_esc + 1) // 2)
    for idx, val in enumerate(nibbles):
        v = int(val)
        if not (0 <= v <= 0xF):
            raise ValueError(f"escape exponent nibble out of range [0, 15] at {idx}: {v}")
        if (idx & 1) == 0:
            out[idx >> 1] = v
        else:
            out[idx >> 1] |= v << 4
    return bytes(out)


def _unpack_escape_nibbles(buf: bytes, num_esc: int) -> list[int]:
    expected_bytes = (num_esc + 1) // 2
    if len(buf) != expected_bytes:
        raise ValueError(
            f"escape_exps byte length mismatch: expected {expected_bytes} bytes "
            f"for {num_esc} escapes, got {len(buf)}"
        )
    if num_esc == 0:
        return []
    if (num_esc & 1) == 1 and ((buf[-1] >> 4) & 0xF) != 0:
        raise ValueError("non-zero high-nibble padding in trailing odd escape_exps byte")
    out = [0] * num_esc
    for idx in range(num_esc):
        b = buf[idx >> 1]
        out[idx] = (b & 0xF) if ((idx & 1) == 0) else ((b >> 4) & 0xF)
    return out


@dataclass(frozen=True)
class BitmapFp8BlockPack:
    """Bit-exact 1D K-block packed representation of a group-scaled FP8 E4M3 weight matrix."""

    rows: int
    cols: int
    k_group: int
    group_size: int
    per_row_dict: bool
    sign_mant: bytes
    exp_bitmap: bytes
    exp_dict: bytes
    escape_exps: bytes
    block_escape_offsets: tuple[int, ...]
    group_scales: bytes

    @property
    def num_k_blocks(self) -> int:
        if self.rows == 0 or self.cols == 0:
            return 0
        return (self.cols + self.k_group - 1) // self.k_group

    @property
    def num_scale_groups(self) -> int:
        if self.rows == 0 or self.cols == 0:
            return 0
        return (self.cols + self.group_size - 1) // self.group_size

    @property
    def sign_mant_bytes_per_block(self) -> int:
        return self.k_group // 2

    @property
    def bitmap_words_per_block(self) -> int:
        return self.k_group // 16

    @property
    def num_blocks(self) -> int:
        return self.rows * self.num_k_blocks

    @property
    def num_elements(self) -> int:
        return self.rows * self.cols

    @property
    def num_escapes(self) -> int:
        return int(self.block_escape_offsets[-1]) if self.block_escape_offsets else 0

    @property
    def escape_rate(self) -> float:
        return self.num_escapes / self.num_elements if self.num_elements else 0.0

    @property
    def top3_coverage(self) -> float:
        return 1.0 - self.escape_rate if self.num_elements else 0.0

    @property
    def total_bytes(self) -> int:
        return (
            len(self.sign_mant)
            + len(self.exp_bitmap)
            + len(self.exp_dict)
            + len(self.escape_exps)
            + len(self.block_escape_offsets) * 4
            + len(self.group_scales)
        )

    def effective_bpw(self) -> float:
        """Compute physical bits-per-weight including all 6 planes."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        """Compute compression ratio relative to 16-bit dense BF16."""
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0


def quantize_fp8_e4m3_group_matrix(
    weight_matrix: Sequence[Sequence[float]],
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
) -> tuple[list[list[int]], list[list[int]]]:
    """Quantize a 2D float matrix to ``(fp8_e4m3_u8 [N, K], group_scales_bf16_u16 [N, G])``."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    rows = len(weight_matrix)
    cols = len(weight_matrix[0]) if rows else 0
    if any(len(row) != cols for row in weight_matrix):
        raise ValueError("weight_matrix must be rectangular")
    if rows == 0 or cols == 0:
        return ([[] for _ in range(rows)], [[] for _ in range(rows)])

    num_groups = (cols + group_size - 1) // group_size
    fp8_out = [[0] * cols for _ in range(rows)]
    scales_out = [[0] * num_groups for _ in range(rows)]

    for r in range(rows):
        row = weight_matrix[r]
        f32_row = [_f32_round(v) for v in row]
        q_row = fp8_out[r]
        s_row = scales_out[r]
        for g in range(num_groups):
            c0 = g * group_size
            c1 = min(c0 + group_size, cols)
            amax = 0.0
            has_nan = False
            for c in range(c0, c1):
                av = abs(f32_row[c])
                if math.isnan(av):
                    has_nan = True
                elif av > amax:
                    amax = av

            if has_nan or amax <= 0.0:
                sc_u16 = 0x3F80  # 1.0 in BF16
            else:
                sc_raw = _f32_round(amax / FP8_E4M3_MAX)
                sc_u16 = float_to_bf16_u16(sc_raw)
                if (sc_u16 & 0x7FFF) == 0:
                    sc_u16 = 0x0080  # min positive normal BF16 (2^-126)

            s_row[g] = sc_u16
            sc_eff = bf16_u16_to_float(sc_u16)
            for c in range(c0, c1):
                v = f32_row[c]
                if math.isnan(v):
                    q_row[c] = float_to_fp8_e4m3_u8(v)
                else:
                    norm = _f32_round(v / sc_eff)
                    if norm > FP8_E4M3_MAX:
                        norm = FP8_E4M3_MAX
                    elif norm < -FP8_E4M3_MAX:
                        norm = -FP8_E4M3_MAX
                    q_row[c] = float_to_fp8_e4m3_u8(norm)

    return fp8_out, scales_out


def pack_bitmap_fp8_codes(
    fp8_u8_matrix: Sequence[Sequence[int]],
    group_scales_bf16_u16: Sequence[Sequence[int]] | None = None,
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapFp8BlockPack:
    """Pack a 2D raw ``float8_e4m3fn`` ``uint8`` matrix and BF16 ``uint16`` scales (0-bit)."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    rows = len(fp8_u8_matrix)
    cols = len(fp8_u8_matrix[0]) if rows else 0
    if any(len(row) != cols for row in fp8_u8_matrix):
        raise ValueError("fp8_u8_matrix must be rectangular")

    if rows == 0 or cols == 0:
        empty_dict = bytes([0, 1, 2]) * rows if per_row_dict else bytes([0, 1, 2])
        if group_scales_bf16_u16 is not None and (
            len(group_scales_bf16_u16) != rows
            or any(len(srow) != 0 for srow in group_scales_bf16_u16)
        ):
            raise ValueError("group_scales_bf16_u16 shape mismatch for empty matrix")
        return BitmapFp8BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            group_size=group_size,
            per_row_dict=per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=empty_dict,
            escape_exps=b"",
            block_escape_offsets=(0,),
            group_scales=b"",
        )

    num_scale_groups = (cols + group_size - 1) // group_size
    gs_bytes = bytearray(rows * num_scale_groups * 2)
    if group_scales_bf16_u16 is None:
        for idx in range(rows * num_scale_groups):
            struct.pack_into("<H", gs_bytes, idx * 2, 0x3F80)
    else:
        if len(group_scales_bf16_u16) != rows or any(
            len(srow) != num_scale_groups for srow in group_scales_bf16_u16
        ):
            raise ValueError(f"group_scales_bf16_u16 must have shape [{rows}, {num_scale_groups}]")
        for r in range(rows):
            srow = group_scales_bf16_u16[r]
            for g in range(num_scale_groups):
                sv = int(srow[g])
                if not (0 <= sv <= 0xFFFF):
                    raise ValueError(
                        f"BF16 group_scale uint16 out of range [0, 0xFFFF] at ({r}, {g}): {sv:#x}"
                    )
                struct.pack_into("<H", gs_bytes, (r * num_scale_groups + g) * 2, sv)

    num_k_blocks = (cols + k_group - 1) // k_group
    sm_bytes_per_block = k_group // 2
    bm_words_per_block = k_group // 16
    bm_bytes_per_block = bm_words_per_block * 4

    if not per_row_dict:
        global_counts = [0] * 16
        for r in range(rows):
            row = fp8_u8_matrix[r]
            for c in range(cols):
                v = int(row[c])
                if not (0 <= v <= 0xFF):
                    raise ValueError(
                        f"FP8 E4M3 raw uint8 out of range [0, 0xFF] at ({r}, {c}): {v:#x}"
                    )
                global_counts[(v >> 3) & 0xF] += 1
        gd0, gd1, gd2 = top3_fp8_exponents_from_counts(global_counts)
        dict_bytes = bytearray((gd0, gd1, gd2))
        row_dicts: list[tuple[int, int, int]] = [(gd0, gd1, gd2)] * rows
    else:
        dict_bytes = bytearray(rows * 3)
        row_dicts = []
        for r in range(rows):
            row = fp8_u8_matrix[r]
            rcounts = [0] * 16
            for c in range(cols):
                v = int(row[c])
                if not (0 <= v <= 0xFF):
                    raise ValueError(
                        f"FP8 E4M3 raw uint8 out of range [0, 0xFF] at ({r}, {c}): {v:#x}"
                    )
                rcounts[(v >> 3) & 0xF] += 1
            d0, d1, d2 = top3_fp8_exponents_from_counts(rcounts)
            dict_bytes[r * 3] = d0
            dict_bytes[r * 3 + 1] = d1
            dict_bytes[r * 3 + 2] = d2
            row_dicts.append((d0, d1, d2))

    packed_sm = bytearray(rows * num_k_blocks * sm_bytes_per_block)
    packed_bm = bytearray(rows * num_k_blocks * bm_bytes_per_block)
    escape_nibbles: list[int] = []
    block_offsets: list[int] = [0]

    for r in range(rows):
        row = fp8_u8_matrix[r]
        d0, d1, d2 = row_dicts[r]
        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            c_base = kb * k_group
            sm_base = blk_idx * sm_bytes_per_block
            bm_base = blk_idx * bm_bytes_per_block

            for w_idx in range(bm_words_per_block):
                word = 0
                for j in range(16):
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    if c < cols:
                        u8 = int(row[c])
                        sm4 = ((u8 >> 4) & 0x8) | (u8 & 0x7)
                        if (k_in_blk & 1) == 0:
                            packed_sm[sm_base + (k_in_blk >> 1)] = sm4
                        else:
                            packed_sm[sm_base + (k_in_blk >> 1)] |= sm4 << 4
                        exp4 = (u8 >> 3) & 0xF
                        if exp4 == d0:
                            code = 0
                        elif exp4 == d1:
                            code = 1
                        elif exp4 == d2:
                            code = 2
                        else:
                            code = BITMAP_ESCAPE_CODE
                            escape_nibbles.append(exp4)
                    else:
                        code = 0
                    word |= code << (2 * j)
                struct.pack_into("<I", packed_bm, bm_base + w_idx * 4, word)
            block_offsets.append(len(escape_nibbles))

    return BitmapFp8BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        group_size=group_size,
        per_row_dict=per_row_dict,
        sign_mant=bytes(packed_sm),
        exp_bitmap=bytes(packed_bm),
        exp_dict=bytes(dict_bytes),
        escape_exps=_pack_escape_nibbles(escape_nibbles),
        block_escape_offsets=tuple(block_offsets),
        group_scales=bytes(gs_bytes),
    )


def pack_bitmap_fp8_matrix(
    weight_matrix: Sequence[Sequence[float]],
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapFp8BlockPack:
    """Quantize a 2D float matrix per-group (``g=128``) to FP8 E4M3 and pack into block format."""
    fp8_u8, scales_u16 = quantize_fp8_e4m3_group_matrix(weight_matrix, group_size=group_size)
    return pack_bitmap_fp8_codes(
        fp8_u8,
        scales_u16,
        group_size=group_size,
        k_group=k_group,
        per_row_dict=per_row_dict,
    )


def unpack_bitmap_fp8_codes(
    pack: BitmapFp8BlockPack,
) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack ``BitmapFp8BlockPack`` back to exact ``(fp8_u8 [N, K], group_scales_u16 [N, G])``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")
    if pack.group_size <= 0:
        raise ValueError(f"group_size must be positive, got {pack.group_size}")

    expected_dict_len = pack.rows * 3 if pack.per_row_dict else 3
    if len(pack.exp_dict) != expected_dict_len:
        raise ValueError(
            f"exp_dict byte length mismatch: expected {expected_dict_len}, got {len(pack.exp_dict)}"
        )
    if any(b > 0xF for b in pack.exp_dict):
        raise ValueError("exp_dict entry exceeds 4-bit FP8 exponent range [0, 15]")

    if pack.rows == 0 or pack.cols == 0:
        if (
            pack.sign_mant != b""
            or pack.exp_bitmap != b""
            or pack.escape_exps != b""
            or pack.group_scales != b""
        ):
            raise ValueError("empty BitmapFp8BlockPack must have empty plane/escape/scale buffers")
        if pack.block_escape_offsets != (0,):
            raise ValueError(
                f"empty BitmapFp8BlockPack must have block_escape_offsets=(0,), "
                f"got {pack.block_escape_offsets}"
            )
        return ([[] for _ in range(pack.rows)], [[] for _ in range(pack.rows)])

    num_k_blocks = pack.num_k_blocks
    num_scale_groups = pack.num_scale_groups
    sm_bytes_per_block = pack.sign_mant_bytes_per_block
    bm_words_per_block = pack.bitmap_words_per_block
    bm_bytes_per_block = bm_words_per_block * 4
    num_blocks = pack.num_blocks

    expected_sm_bytes = num_blocks * sm_bytes_per_block
    expected_bm_bytes = num_blocks * bm_bytes_per_block
    expected_offsets_len = num_blocks + 1
    expected_gs_bytes = pack.rows * num_scale_groups * 2

    if len(pack.sign_mant) != expected_sm_bytes:
        raise ValueError(
            f"sign_mant byte length mismatch: expected {expected_sm_bytes}, "
            f"got {len(pack.sign_mant)}"
        )
    if len(pack.exp_bitmap) != expected_bm_bytes:
        raise ValueError(
            f"exp_bitmap byte length mismatch: expected {expected_bm_bytes}, "
            f"got {len(pack.exp_bitmap)}"
        )
    if len(pack.block_escape_offsets) != expected_offsets_len:
        raise ValueError(
            f"block_escape_offsets length mismatch: expected {expected_offsets_len}, "
            f"got {len(pack.block_escape_offsets)}"
        )
    if len(pack.group_scales) != expected_gs_bytes:
        raise ValueError(
            f"group_scales byte length mismatch: expected {expected_gs_bytes}, "
            f"got {len(pack.group_scales)}"
        )
    if pack.block_escape_offsets[0] != 0:
        raise ValueError(f"block_escape_offsets[0] must be 0, got {pack.block_escape_offsets[0]}")

    total_escapes = int(pack.block_escape_offsets[-1])
    escape_nibbles = _unpack_escape_nibbles(pack.escape_exps, total_escapes)

    scales_out = [[0] * num_scale_groups for _ in range(pack.rows)]
    for r in range(pack.rows):
        srow = scales_out[r]
        for g in range(num_scale_groups):
            (sv,) = struct.unpack_from("<H", pack.group_scales, (r * num_scale_groups + g) * 2)
            srow[g] = sv

    fp8_out = [[0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        row_out = fp8_out[r]
        d_off = r * 3 if pack.per_row_dict else 0
        lut = (
            pack.exp_dict[d_off],
            pack.exp_dict[d_off + 1],
            pack.exp_dict[d_off + 2],
        )

        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            esc_cursor = int(pack.block_escape_offsets[blk_idx])
            esc_end = int(pack.block_escape_offsets[blk_idx + 1])
            if esc_end < esc_cursor:
                raise ValueError(f"non-monotonic block_escape_offsets at block {blk_idx}")
            sm_base = blk_idx * sm_bytes_per_block
            bm_base = blk_idx * bm_bytes_per_block
            c_base = kb * pack.k_group

            for w_idx in range(bm_words_per_block):
                (word,) = struct.unpack_from("<I", pack.exp_bitmap, bm_base + w_idx * 4)
                for j in range(16):
                    code = (word >> (2 * j)) & 0x3
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    sm_byte = pack.sign_mant[sm_base + (k_in_blk >> 1)]
                    sm4 = (sm_byte & 0xF) if ((k_in_blk & 1) == 0) else ((sm_byte >> 4) & 0xF)
                    if c < pack.cols:
                        if code == BITMAP_ESCAPE_CODE:
                            if esc_cursor >= esc_end:
                                raise ValueError(f"corrupt escape_exps stream in block {blk_idx}")
                            exp4 = escape_nibbles[esc_cursor]
                            esc_cursor += 1
                        else:
                            exp4 = lut[code]
                        row_out[c] = ((sm4 & 0x8) << 4) | (exp4 << 3) | (sm4 & 0x7)
                    elif code != 0 or sm4 != 0:
                        raise ValueError(
                            f"non-zero K-tail padding (code={code}, sm4={sm4:#x}) "
                            f"in block {blk_idx} at col {c}"
                        )

            if esc_cursor != esc_end:
                raise ValueError(
                    f"block {blk_idx} escape_exps mismatch: read {esc_cursor}, expected {esc_end}"
                )

    return fp8_out, scales_out


def unpack_bitmap_fp8_matrix(pack: BitmapFp8BlockPack) -> list[list[float]]:
    """Unpack and dequantize ``BitmapFp8BlockPack`` into exact 2D Python ``float``s."""
    fp8_u8, scales_u16 = unpack_bitmap_fp8_codes(pack)
    if pack.rows == 0 or pack.cols == 0:
        return [[] for _ in range(pack.rows)]

    gsize = pack.group_size
    out = [[0.0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        qrow = fp8_u8[r]
        srow = scales_u16[r]
        orow = out[r]
        scale_f = [bf16_u16_to_float(sv) for sv in srow]
        for c in range(pack.cols):
            val = fp8_e4m3_u8_to_float(qrow[c])
            orow[c] = _f32_round(val * scale_f[c // gsize])
    return out


def slice_bitmap_fp8_blocks_n(
    pack: BitmapFp8BlockPack,
    row_start: int,
    row_end: int,
) -> BitmapFp8BlockPack:
    """Slice rows ``[row_start, row_end)`` without FP8 decoding (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    dict_slice = pack.exp_dict[row_start * 3 : row_end * 3] if pack.per_row_dict else pack.exp_dict

    if new_rows == 0 or pack.cols == 0:
        return BitmapFp8BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            group_size=pack.group_size,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=dict_slice,
            escape_exps=b"",
            block_escape_offsets=(0,),
            group_scales=b"",
        )

    num_kb = pack.num_k_blocks
    num_sg = pack.num_scale_groups
    sm_bpb = pack.sign_mant_bytes_per_block
    bm_bpb = pack.bitmap_words_per_block * 4
    gs_row_bytes = num_sg * 2

    b0 = row_start * num_kb
    b1 = row_end * num_kb
    sm_slice = pack.sign_mant[b0 * sm_bpb : b1 * sm_bpb]
    bm_slice = pack.exp_bitmap[b0 * bm_bpb : b1 * bm_bpb]
    gs_slice = pack.group_scales[row_start * gs_row_bytes : row_end * gs_row_bytes]

    all_nibbles = _unpack_escape_nibbles(pack.escape_exps, pack.num_escapes)
    esc_start = int(pack.block_escape_offsets[b0])
    esc_end = int(pack.block_escape_offsets[b1])
    esc_slice = _pack_escape_nibbles(all_nibbles[esc_start:esc_end])
    rebased_offsets = tuple(int(off) - esc_start for off in pack.block_escape_offsets[b0 : b1 + 1])

    return BitmapFp8BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        group_size=pack.group_size,
        per_row_dict=pack.per_row_dict,
        sign_mant=sm_slice,
        exp_bitmap=bm_slice,
        exp_dict=dict_slice,
        escape_exps=esc_slice,
        block_escape_offsets=rebased_offsets,
        group_scales=gs_slice,
    )


def slice_bitmap_fp8_blocks_k(
    pack: BitmapFp8BlockPack,
    col_start: int,
    col_end: int,
) -> BitmapFp8BlockPack:
    """Slice ``k_group`` & ``group_size`` aligned columns ``[col_start, col_end)`` zero-decode."""
    if not (0 <= col_start <= col_end <= pack.cols):
        raise ValueError(
            f"invalid col slice [{col_start}, {col_end}) for pack with {pack.cols} cols"
        )
    align = math.lcm(pack.k_group, pack.group_size)
    if col_start % align != 0:
        raise ValueError(
            f"col_start ({col_start}) must be divisible by lcm(k_group, group_size)={align}"
        )
    if col_end != pack.cols and col_end % align != 0:
        raise ValueError(
            f"col_end ({col_end}) must equal cols ({pack.cols}) or be divisible by {align}"
        )

    new_cols = col_end - col_start
    if pack.rows == 0 or new_cols == 0:
        return BitmapFp8BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            group_size=pack.group_size,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=pack.exp_dict,
            escape_exps=b"",
            block_escape_offsets=(0,),
            group_scales=b"",
        )

    num_kb = pack.num_k_blocks
    num_sg = pack.num_scale_groups
    sm_bpb = pack.sign_mant_bytes_per_block
    bm_bpb = pack.bitmap_words_per_block * 4

    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    slice_kb = kb1 - kb0

    sg0 = col_start // pack.group_size
    sg1 = (col_end + pack.group_size - 1) // pack.group_size
    slice_sg = sg1 - sg0

    new_sm = bytearray(pack.rows * slice_kb * sm_bpb)
    new_bm = bytearray(pack.rows * slice_kb * bm_bpb)
    new_gs = bytearray(pack.rows * slice_sg * 2)
    all_nibbles = _unpack_escape_nibbles(pack.escape_exps, pack.num_escapes)
    new_nibbles: list[int] = []
    new_offsets: list[int] = [0]

    for r in range(pack.rows):
        b_start = r * num_kb + kb0
        b_end = r * num_kb + kb1
        new_sm[r * slice_kb * sm_bpb : (r + 1) * slice_kb * sm_bpb] = pack.sign_mant[
            b_start * sm_bpb : b_end * sm_bpb
        ]
        new_bm[r * slice_kb * bm_bpb : (r + 1) * slice_kb * bm_bpb] = pack.exp_bitmap[
            b_start * bm_bpb : b_end * bm_bpb
        ]
        new_gs[r * slice_sg * 2 : (r + 1) * slice_sg * 2] = pack.group_scales[
            (r * num_sg + sg0) * 2 : (r * num_sg + sg1) * 2
        ]

        row_esc_start = int(pack.block_escape_offsets[b_start])
        row_esc_end = int(pack.block_escape_offsets[b_end])
        base_cursor = len(new_nibbles)
        new_nibbles.extend(all_nibbles[row_esc_start:row_esc_end])
        for b in range(b_start + 1, b_end + 1):
            new_offsets.append(base_cursor + (int(pack.block_escape_offsets[b]) - row_esc_start))

    return BitmapFp8BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        group_size=pack.group_size,
        per_row_dict=pack.per_row_dict,
        sign_mant=bytes(new_sm),
        exp_bitmap=bytes(new_bm),
        exp_dict=pack.exp_dict,
        escape_exps=_pack_escape_nibbles(new_nibbles),
        block_escape_offsets=tuple(new_offsets),
        group_scales=bytes(new_gs),
    )
