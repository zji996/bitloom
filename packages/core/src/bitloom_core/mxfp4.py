"""Bit-exact pure-Python OCP MXFP4 (E2M1 + group_32 UE8M0) specification and BF16 oracle.

This module is zero-dependency pure Python and defines the ground-truth bit-level contract
for ``FormatPrimitive.QAT_MXFP4``:
- ``qweight``: little-endian ``uint32 [N, K // 8]`` packing 8 consecutive 4-bit E2M1 nibbles
  per word (``nibble i`` in bits ``[4*i .. 4*i+3]``; 4 ``uint32`` words = 1 ``group_32``).
- ``ue8m0_scales``: ``uint8 [N, K // 32]`` storing one unsigned 8-bit power-of-two shared
  exponent ``2^(ue8m0 - 127)`` per 32-element group (``255`` reserved for OCP NaN).
- Zero-FP-multiply BF16 reconstruction: exact ``uint16`` BF16 bit patterns constructed strictly
  via base LUT + BF16 exponent integer addition + branchless bitmasks for ``±0.0``, underflow
  flush-to-zero, finite overflow clamping (``±0x7F7F``), and ``ue8m0 == 255`` quiet NaN.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

MXFP4_GROUP_SIZE = 32
MXFP4_PHYSICAL_BPW = 4.25
UE8M0_BIAS = 127
UE8M0_NAN = 255

BF16_QUIET_NAN_BITS = 0x7FC0
BF16_MAX_FINITE_MAG_BITS = 0x7F7F

# All 16 OCP E2M1 4-bit codewords (1 sign + 2 exp + 1 mant, bias = 1):
# 0x0..0x7 -> +{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
# 0x8..0xF -> -{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
E2M1_CODE_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Exact BF16 bit patterns for E2M1 codes 0x0..0xF at unit scale (ue8m0 = 127, 2^0 = 1.0).
# Both +0.0 (0x0) and -0.0 (0x8) canonicalize to +0.0 (0x0000).
E2M1_BASE_BF16_LUT: tuple[int, ...] = (
    0x0000,  # 0x0: +0.0
    0x3F00,  # 0x1: +0.5 (subnormal E2M1 -> normal BF16 exp=126, mant=0x00)
    0x3F80,  # 0x2: +1.0 (exp=127, mant=0x00)
    0x3FC0,  # 0x3: +1.5 (exp=127, mant=0x40)
    0x4000,  # 0x4: +2.0 (exp=128, mant=0x00)
    0x4040,  # 0x5: +3.0 (exp=128, mant=0x40)
    0x4080,  # 0x6: +4.0 (exp=129, mant=0x00)
    0x40C0,  # 0x7: +6.0 (exp=129, mant=0x40)
    0x0000,  # 0x8: -0.0 -> canonical +0.0
    0xBF00,  # 0x9: -0.5
    0xBF80,  # 0xA: -1.0
    0xBFC0,  # 0xB: -1.5
    0xC000,  # 0xC: -2.0
    0xC040,  # 0xD: -3.0
    0xC080,  # 0xE: -4.0
    0xC0C0,  # 0xF: -6.0
)

# Magnitude-indexed (mag = nibble & 0x7) BF16 biased exponent and 7-bit mantissa at ue8m0 = 127.
E2M1_BASE_EXP_LUT: tuple[int, ...] = (0, 126, 127, 127, 128, 128, 129, 129)
E2M1_BASE_MANT_LUT: tuple[int, ...] = (0x00, 0x00, 0x00, 0x40, 0x00, 0x40, 0x00, 0x40)


def e2m1_ue8m0_to_bf16_bits(nibble: int, ue8m0: int) -> int:
    """Construct exact IEEE 754 BF16 ``uint16`` bits from an E2M1 nibble and UE8M0 scale.

    Strictly uses integer LUT lookup, BF16 exponent-field integer addition, and branchless
    bitmask selection — zero floating-point multiplications or ``pow(2, ...)`` calls:
    - ``ue8m0 == 255`` -> ``0x7FC0`` (canonical BF16 quiet NaN, per OCP MX v1.0).
    - ``nibble in {0x0, 0x8}`` or ``exp_out <= 0`` -> ``0x0000`` (canonical ``+0.0`` / FTZ).
    - ``exp_out >= 255`` (with ``ue8m0 < 255``) -> ``sign | 0x7F7F`` (max finite BF16,
      preventing accidental overflow into ``±Inf`` or ``NaN``).
    - Otherwise -> ``E2M1_BASE_BF16_LUT[nibble] + ((ue8m0 - 127) << 7)``.
    """
    if not (0 <= nibble <= 0xF):
        raise ValueError(f"E2M1 nibble must be in [0, 15], got {nibble}")
    if not (0 <= ue8m0 <= 0xFF):
        raise ValueError(f"UE8M0 scale must be in [0, 255], got {ue8m0}")

    mag = nibble & 0x7
    sign_bit = (nibble & 0x8) << 12
    exp_delta = ue8m0 - UE8M0_BIAS
    exp_out = E2M1_BASE_EXP_LUT[mag] + exp_delta

    normal_bits = (E2M1_BASE_BF16_LUT[nibble] + (exp_delta << 7)) & 0xFFFF
    clamped_ovf = sign_bit | BF16_MAX_FINITE_MAG_BITS

    nan_mask = 0xFFFF if ue8m0 == UE8M0_NAN else 0x0000
    zero_or_udf_mask = 0xFFFF if (mag == 0 or exp_out <= 0) else 0x0000
    ovf_mask = 0xFFFF if exp_out >= 255 else 0x0000

    res = (normal_bits & (~ovf_mask & 0xFFFF)) | (clamped_ovf & ovf_mask)
    res &= ~zero_or_udf_mask & 0xFFFF
    res = (res & (~nan_mask & 0xFFFF)) | (BF16_QUIET_NAN_BITS & nan_mask)
    return res


def bf16_bits_to_float(bf16_bits: int) -> float:
    """Convert a 16-bit IEEE 754 BF16 bit pattern into a Python ``float``."""
    if not (0 <= bf16_bits <= 0xFFFF):
        raise ValueError(f"bf16_bits must be a uint16 in [0, 65535], got {bf16_bits}")
    (val,) = struct.unpack("<f", struct.pack("<I", bf16_bits << 16))
    return float(val)


def float_to_bf16_bits(value: float) -> int:
    """Round a Python ``float`` to IEEE 754 BF16 ``uint16`` bits (round-to-nearest-even)."""
    if math.isnan(value):
        return BF16_QUIET_NAN_BITS
    if math.isinf(value):
        return 0xFF80 if value < 0.0 else 0x7F80
    try:
        (u32,) = struct.unpack("<I", struct.pack("<f", value))
    except OverflowError:
        return 0xFF80 if value < 0.0 else 0x7F80
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


@dataclass(frozen=True)
class Mxfp4MatrixPack:
    """Bit-exact physical representation of an ``[N, K]`` OCP MXFP4 weight matrix.

    Matches SM86 GPU HBM tensors byte-for-byte:
    - ``qweight``: little-endian ``uint32 [rows, cols // 8]`` raw bytes (8 nibbles per word,
      low nibble = lowest K index).
    - ``ue8m0_scales``: ``uint8 [rows, cols // 32]`` raw bytes (1 UE8M0 byte per 32 weights).
    """

    rows: int
    cols: int
    qweight: bytes
    ue8m0_scales: bytes

    @property
    def words_per_row(self) -> int:
        return self.cols // 8

    @property
    def groups_per_row(self) -> int:
        return self.cols // MXFP4_GROUP_SIZE

    @property
    def num_elements(self) -> int:
        return self.rows * self.cols

    @property
    def total_bytes(self) -> int:
        return len(self.qweight) + len(self.ue8m0_scales)

    def effective_bpw(self) -> float:
        """Compute physical bits-per-weight (exact ``4.25`` bpw for non-empty matrices)."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements


def pack_mxfp4_matrix(
    nibbles: Sequence[Sequence[int]],
    ue8m0_scales: Sequence[Sequence[int]],
    *,
    canonicalize_neg_zero: bool = False,
) -> Mxfp4MatrixPack:
    """Pack a 2D ``[N, K]`` E2M1 nibble matrix and ``[N, K // 32]`` UE8M0 scale matrix."""
    rows = len(nibbles)
    cols = len(nibbles[0]) if rows else 0
    if any(len(row) != cols for row in nibbles):
        raise ValueError("nibbles matrix must be rectangular")
    if cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires K % {MXFP4_GROUP_SIZE} == 0, got K={cols}")
    if len(ue8m0_scales) != rows:
        raise ValueError(
            f"ue8m0_scales row count ({len(ue8m0_scales)}) must match nibbles ({rows})"
        )

    groups_per_row = cols // MXFP4_GROUP_SIZE
    if any(len(srow) != groups_per_row for srow in ue8m0_scales):
        raise ValueError(f"each ue8m0_scales row must have length K // 32 = {groups_per_row}")

    if rows == 0 or cols == 0:
        return Mxfp4MatrixPack(rows=rows, cols=cols, qweight=b"", ue8m0_scales=b"")

    words_per_row = cols // 8
    qw_buf = bytearray(rows * words_per_row * 4)
    sc_buf = bytearray(rows * groups_per_row)

    for r in range(rows):
        nrow = nibbles[r]
        srow = ue8m0_scales[r]
        sc_base = r * groups_per_row
        for g in range(groups_per_row):
            sc = int(srow[g])
            if not (0 <= sc <= 0xFF):
                raise ValueError(f"UE8M0 scale {sc} at ({r}, {g}) out of range [0, 255]")
            sc_buf[sc_base + g] = sc

        row_byte_base = r * words_per_row * 4
        for w_idx in range(words_per_row):
            word = 0
            c_base = w_idx * 8
            for j in range(8):
                nib = int(nrow[c_base + j])
                if not (0 <= nib <= 0xF):
                    raise ValueError(f"E2M1 nibble {nib} at ({r}, {c_base + j}) out of [0, 15]")
                if canonicalize_neg_zero and nib == 0x8:
                    nib = 0x0
                word |= nib << (4 * j)
            struct.pack_into("<I", qw_buf, row_byte_base + w_idx * 4, word)

    return Mxfp4MatrixPack(
        rows=rows,
        cols=cols,
        qweight=bytes(qw_buf),
        ue8m0_scales=bytes(sc_buf),
    )


def unpack_mxfp4_matrix(
    pack: Mxfp4MatrixPack,
) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack an ``Mxfp4MatrixPack`` back into ``(nibbles, ue8m0_scales)`` 2D integer lists."""
    if pack.cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires cols % {MXFP4_GROUP_SIZE} == 0, got {pack.cols}")

    if pack.rows == 0 or pack.cols == 0:
        if pack.qweight != b"" or pack.ue8m0_scales != b"":
            raise ValueError("empty Mxfp4MatrixPack must have empty qweight and ue8m0_scales")
        return ([[] for _ in range(pack.rows)], [[] for _ in range(pack.rows)])

    words_per_row = pack.cols // 8
    groups_per_row = pack.cols // MXFP4_GROUP_SIZE
    expected_qw_bytes = pack.rows * words_per_row * 4
    expected_sc_bytes = pack.rows * groups_per_row

    if len(pack.qweight) != expected_qw_bytes:
        raise ValueError(
            f"qweight byte length mismatch: expected {expected_qw_bytes}, got {len(pack.qweight)}"
        )
    if len(pack.ue8m0_scales) != expected_sc_bytes:
        raise ValueError(
            f"ue8m0_scales byte length mismatch: expected {expected_sc_bytes}, "
            f"got {len(pack.ue8m0_scales)}"
        )

    nibbles_out = [[0] * pack.cols for _ in range(pack.rows)]
    scales_out = [[0] * groups_per_row for _ in range(pack.rows)]

    for r in range(pack.rows):
        nrow = nibbles_out[r]
        srow = scales_out[r]
        sc_base = r * groups_per_row
        for g in range(groups_per_row):
            srow[g] = pack.ue8m0_scales[sc_base + g]

        row_byte_base = r * words_per_row * 4
        for w_idx in range(words_per_row):
            (word,) = struct.unpack_from("<I", pack.qweight, row_byte_base + w_idx * 4)
            c_base = w_idx * 8
            for j in range(8):
                nrow[c_base + j] = (word >> (4 * j)) & 0xF

    return nibbles_out, scales_out


def dequantize_mxfp4_to_bf16_bits(pack: Mxfp4MatrixPack) -> list[list[int]]:
    """Decode an ``Mxfp4MatrixPack`` to exact ``uint16`` BF16 bits (zero FP multiply)."""
    nibbles, scales = unpack_mxfp4_matrix(pack)
    if pack.rows == 0 or pack.cols == 0:
        return [[] for _ in range(pack.rows)]

    out = [[0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        nrow = nibbles[r]
        srow = scales[r]
        orow = out[r]
        for c in range(pack.cols):
            orow[c] = e2m1_ue8m0_to_bf16_bits(nrow[c], srow[c >> 5])
    return out


def dequantize_mxfp4_to_floats(pack: Mxfp4MatrixPack) -> list[list[float]]:
    """Decode an ``Mxfp4MatrixPack`` via exact BF16 bits into Python ``float``s."""
    bf16_bits = dequantize_mxfp4_to_bf16_bits(pack)
    return [[bf16_bits_to_float(bits) for bits in row] for row in bf16_bits]


def slice_mxfp4_n(pack: Mxfp4MatrixPack, row_start: int, row_end: int) -> Mxfp4MatrixPack:
    """Slice rows ``[row_start, row_end)`` without nibble unpacking (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    if new_rows == 0 or pack.cols == 0:
        return Mxfp4MatrixPack(rows=new_rows, cols=pack.cols, qweight=b"", ue8m0_scales=b"")

    qw_row_bytes = (pack.cols // 8) * 4
    sc_row_bytes = pack.cols // MXFP4_GROUP_SIZE
    return Mxfp4MatrixPack(
        rows=new_rows,
        cols=pack.cols,
        qweight=pack.qweight[row_start * qw_row_bytes : row_end * qw_row_bytes],
        ue8m0_scales=pack.ue8m0_scales[row_start * sc_row_bytes : row_end * sc_row_bytes],
    )


def slice_mxfp4_k(pack: Mxfp4MatrixPack, col_start: int, col_end: int) -> Mxfp4MatrixPack:
    """Slice ``group_32``-aligned columns ``[col_start, col_end)`` without nibble unpacking."""
    if not (0 <= col_start <= col_end <= pack.cols):
        raise ValueError(
            f"invalid col slice [{col_start}, {col_end}) for pack with {pack.cols} cols"
        )
    if col_start % MXFP4_GROUP_SIZE != 0 or col_end % MXFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"col slice [{col_start}, {col_end}) must be divisible by {MXFP4_GROUP_SIZE}"
        )
    new_cols = col_end - col_start
    if pack.rows == 0 or new_cols == 0:
        return Mxfp4MatrixPack(rows=pack.rows, cols=new_cols, qweight=b"", ue8m0_scales=b"")

    old_qw_stride = (pack.cols // 8) * 4
    new_qw_stride = (new_cols // 8) * 4
    qw_c0 = (col_start // 8) * 4
    qw_c1 = (col_end // 8) * 4

    old_sc_stride = pack.cols // MXFP4_GROUP_SIZE
    new_sc_stride = new_cols // MXFP4_GROUP_SIZE
    sc_c0 = col_start // MXFP4_GROUP_SIZE
    sc_c1 = col_end // MXFP4_GROUP_SIZE

    new_qw = bytearray(pack.rows * new_qw_stride)
    new_sc = bytearray(pack.rows * new_sc_stride)
    for r in range(pack.rows):
        new_qw[r * new_qw_stride : (r + 1) * new_qw_stride] = pack.qweight[
            r * old_qw_stride + qw_c0 : r * old_qw_stride + qw_c1
        ]
        new_sc[r * new_sc_stride : (r + 1) * new_sc_stride] = pack.ue8m0_scales[
            r * old_sc_stride + sc_c0 : r * old_sc_stride + sc_c1
        ]

    return Mxfp4MatrixPack(
        rows=pack.rows,
        cols=new_cols,
        qweight=bytes(new_qw),
        ue8m0_scales=bytes(new_sc),
    )
