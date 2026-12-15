"""Bit-exact pure-Python reference bit-packing for lossless bitmap_bf16 (TCA-TBE 1D K-block layout).

This module is the zero-dependency ground-truth oracle matching the SM86 GPU layout
byte-for-byte:
- ``sign_mant``: ``uint8 [N, kb, k_group]`` (bit 7 = sign, bits 6..0 = 7-bit BF16 mantissa)
- ``exp_bitmap``: little-endian ``uint32 [N, kb, k_group // 16]`` (16 x 2-bit exponent codes/word)
- ``exp_dict``: ``uint8 [N, 3]`` (per-row Top-3 BF16 exponents) or ``uint8 [3]`` (per-matrix Top-3)
- ``escape_exps``: ``uint8 [E]`` raw 8-bit exponents for elements with 2-bit code == 3
- ``block_escape_offsets``: ``uint32 [N * kb + 1]`` monotonic per-block sentinel offsets

Reconstruction of every 16-bit BF16 word ``u16`` uses pure integer bit-manipulation (zero float ops)
and is strictly 0-ULP / 0-bit lossless across normal, subnormal, +-0.0, +-Inf, and NaN payloads:
``u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)``.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core.schema import VALID_K_GROUPS

# 2-bit exponent code domain:
#   0, 1, 2 -> lookup exp_dict[0], exp_dict[1], exp_dict[2]
#   3       -> escaped exponent stored verbatim in escape_exps stream
BITMAP_ESCAPE_CODE = 3


def split_bf16_u16(u16: int) -> tuple[int, int]:
    """Split a raw 16-bit BF16 bit pattern into ``(sign_mant_u8, exp_u8)``."""
    if not (0 <= u16 <= 0xFFFF):
        raise ValueError(f"BF16 raw uint16 out of range [0, 0xFFFF]: {u16:#x}")
    sign_mant = ((u16 >> 8) & 0x80) | (u16 & 0x7F)
    exp = (u16 >> 7) & 0xFF
    return sign_mant, exp


def reconstruct_bf16_u16(sign_mant: int, exp: int) -> int:
    """Reconstruct a raw 16-bit BF16 bit pattern from ``(sign_mant_u8, exp_u8)``."""
    return ((sign_mant & 0x80) << 8) | ((exp & 0xFF) << 7) | (sign_mant & 0x7F)


def float_to_bf16_u16(value: float) -> int:
    """Convert a Python float to IEEE-754 BF16 ``uint16`` (round-to-nearest-even)."""
    (u32,) = struct.unpack("<I", struct.pack("<f", float(value)))
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + bias) >> 16) & 0xFFFF


def bf16_u16_to_float(u16: int) -> float:
    """Convert a raw 16-bit BF16 ``uint16`` bit pattern to an exact Python float."""
    if not (0 <= u16 <= 0xFFFF):
        raise ValueError(f"BF16 raw uint16 out of range [0, 0xFFFF]: {u16:#x}")
    (val,) = struct.unpack("<f", struct.pack("<I", u16 << 16))
    return float(val)


def top3_exponents_from_counts(counts: Sequence[int]) -> tuple[int, int, int]:
    """Select the Top-3 distinct 8-bit exponents sorted by ``(-count[e], e)``."""
    if len(counts) != 256:
        raise ValueError(f"counts must have length 256, got {len(counts)}")
    ordered = sorted(range(256), key=lambda e: (-int(counts[e]), e))
    return ordered[0], ordered[1], ordered[2]


@dataclass(frozen=True)
class BitmapBf16BlockPack:
    """Bit-exact 1D K-block lossless packed representation of a 2D BF16 weight matrix."""

    rows: int
    cols: int
    k_group: int
    per_row_dict: bool
    sign_mant: bytes
    exp_bitmap: bytes
    exp_dict: bytes
    escape_exps: bytes
    block_escape_offsets: tuple[int, ...]

    @property
    def num_k_blocks(self) -> int:
        if self.rows == 0 or self.cols == 0:
            return 0
        return (self.cols + self.k_group - 1) // self.k_group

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
        return len(self.escape_exps)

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
        )

    def effective_bpw(self) -> float:
        """Compute physical bits-per-weight including all planes, dictionary, and block offsets."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        """Compute lossless compression ratio relative to 16-bit dense BF16."""
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0


def pack_bitmap_bf16_matrix(
    u16_matrix: Sequence[Sequence[int]],
    *,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapBf16BlockPack:
    """Pack a 2D raw BF16 ``uint16`` matrix into 0-bit lossless ``BitmapBf16BlockPack``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    rows = len(u16_matrix)
    cols = len(u16_matrix[0]) if rows else 0
    if any(len(row) != cols for row in u16_matrix):
        raise ValueError("u16_matrix must be rectangular")

    if rows == 0 or cols == 0:
        empty_dict = bytes([0, 1, 2]) * rows if per_row_dict else bytes([0, 1, 2])
        return BitmapBf16BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            per_row_dict=per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=empty_dict,
            escape_exps=b"",
            block_escape_offsets=(0,),
        )

    num_k_blocks = (cols + k_group - 1) // k_group
    bm_words_per_block = k_group // 16
    bm_bytes_per_block = bm_words_per_block * 4

    # Validate values and compute Top-3 dictionaries.
    if not per_row_dict:
        global_counts = [0] * 256
        for r in range(rows):
            row = u16_matrix[r]
            for c in range(cols):
                v = int(row[c])
                if not (0 <= v <= 0xFFFF):
                    raise ValueError(
                        f"BF16 raw uint16 out of range [0, 0xFFFF] at ({r}, {c}): {v:#x}"
                    )
                global_counts[(v >> 7) & 0xFF] += 1
        gd0, gd1, gd2 = top3_exponents_from_counts(global_counts)
        dict_bytes = bytearray((gd0, gd1, gd2))
        row_dicts: list[tuple[int, int, int]] = [(gd0, gd1, gd2)] * rows
    else:
        dict_bytes = bytearray(rows * 3)
        row_dicts = []
        for r in range(rows):
            row = u16_matrix[r]
            rcounts = [0] * 256
            for c in range(cols):
                v = int(row[c])
                if not (0 <= v <= 0xFFFF):
                    raise ValueError(
                        f"BF16 raw uint16 out of range [0, 0xFFFF] at ({r}, {c}): {v:#x}"
                    )
                rcounts[(v >> 7) & 0xFF] += 1
            d0, d1, d2 = top3_exponents_from_counts(rcounts)
            dict_bytes[r * 3] = d0
            dict_bytes[r * 3 + 1] = d1
            dict_bytes[r * 3 + 2] = d2
            row_dicts.append((d0, d1, d2))

    packed_sm = bytearray(rows * num_k_blocks * k_group)
    packed_bm = bytearray(rows * num_k_blocks * bm_bytes_per_block)
    escapes = bytearray()
    block_offsets: list[int] = [0]

    for r in range(rows):
        row = u16_matrix[r]
        d0, d1, d2 = row_dicts[r]
        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            c_base = kb * k_group
            sm_base = blk_idx * k_group
            bm_base = blk_idx * bm_bytes_per_block

            for w_idx in range(bm_words_per_block):
                word = 0
                for j in range(16):
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    if c < cols:
                        u16 = int(row[c])
                        packed_sm[sm_base + k_in_blk] = ((u16 >> 8) & 0x80) | (u16 & 0x7F)
                        exp = (u16 >> 7) & 0xFF
                        if exp == d0:
                            code = 0
                        elif exp == d1:
                            code = 1
                        elif exp == d2:
                            code = 2
                        else:
                            code = BITMAP_ESCAPE_CODE
                            escapes.append(exp)
                    else:
                        code = 0
                    word |= code << (2 * j)
                struct.pack_into("<I", packed_bm, bm_base + w_idx * 4, word)
            block_offsets.append(len(escapes))

    return BitmapBf16BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        per_row_dict=per_row_dict,
        sign_mant=bytes(packed_sm),
        exp_bitmap=bytes(packed_bm),
        exp_dict=bytes(dict_bytes),
        escape_exps=bytes(escapes),
        block_escape_offsets=tuple(block_offsets),
    )


def unpack_bitmap_bf16_matrix(pack: BitmapBf16BlockPack) -> list[list[int]]:
    """Unpack a ``BitmapBf16BlockPack`` back to the exact 2D BF16 ``uint16`` matrix."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    expected_dict_len = pack.rows * 3 if pack.per_row_dict else 3
    if len(pack.exp_dict) != expected_dict_len:
        raise ValueError(
            f"exp_dict byte length mismatch: expected {expected_dict_len}, got {len(pack.exp_dict)}"
        )

    if pack.rows == 0 or pack.cols == 0:
        if pack.sign_mant != b"" or pack.exp_bitmap != b"" or pack.escape_exps != b"":
            raise ValueError("empty BitmapBf16BlockPack must have empty plane/escape buffers")
        if pack.block_escape_offsets != (0,):
            raise ValueError(
                f"empty BitmapBf16BlockPack must have block_escape_offsets=(0,), "
                f"got {pack.block_escape_offsets}"
            )
        return [[] for _ in range(pack.rows)]

    num_k_blocks = (pack.cols + pack.k_group - 1) // pack.k_group
    bm_words_per_block = pack.k_group // 16
    bm_bytes_per_block = bm_words_per_block * 4
    num_blocks = pack.rows * num_k_blocks

    expected_sm_bytes = num_blocks * pack.k_group
    expected_bm_bytes = num_blocks * bm_bytes_per_block
    expected_offsets_len = num_blocks + 1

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
    if pack.block_escape_offsets[0] != 0 or pack.block_escape_offsets[-1] != len(pack.escape_exps):
        raise ValueError(
            f"block_escape_offsets boundary mismatch: start={pack.block_escape_offsets[0]}, "
            f"end={pack.block_escape_offsets[-1]}, escape_len={len(pack.escape_exps)}"
        )

    out = [[0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        row_out = out[r]
        d_off = r * 3 if pack.per_row_dict else 0
        d0 = pack.exp_dict[d_off]
        d1 = pack.exp_dict[d_off + 1]
        d2 = pack.exp_dict[d_off + 2]
        lut = (d0, d1, d2)

        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            esc_cursor = pack.block_escape_offsets[blk_idx]
            esc_end = pack.block_escape_offsets[blk_idx + 1]
            sm_base = blk_idx * pack.k_group
            bm_base = blk_idx * bm_bytes_per_block
            c_base = kb * pack.k_group

            for w_idx in range(bm_words_per_block):
                (word,) = struct.unpack_from("<I", pack.exp_bitmap, bm_base + w_idx * 4)
                for j in range(16):
                    code = (word >> (2 * j)) & 0x3
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    sm = pack.sign_mant[sm_base + k_in_blk]
                    if c < pack.cols:
                        if code == BITMAP_ESCAPE_CODE:
                            if esc_cursor >= esc_end:
                                raise ValueError(f"corrupt escape_exps stream in block {blk_idx}")
                            exp = pack.escape_exps[esc_cursor]
                            esc_cursor += 1
                        else:
                            exp = lut[code]
                        row_out[c] = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
                    elif code != 0 or sm != 0:
                        raise ValueError(
                            f"non-zero K-tail padding (code={code}, sm={sm:#x}) "
                            f"in block {blk_idx} at col {c}"
                        )

            if esc_cursor != esc_end:
                raise ValueError(
                    f"block {blk_idx} escape_exps mismatch: read {esc_cursor}, expected {esc_end}"
                )

    return out


def slice_bitmap_bf16_blocks_n(
    pack: BitmapBf16BlockPack,
    row_start: int,
    row_end: int,
) -> BitmapBf16BlockPack:
    """Slice rows ``[row_start, row_end)`` without decoding (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    dict_slice = pack.exp_dict[row_start * 3 : row_end * 3] if pack.per_row_dict else pack.exp_dict

    if new_rows == 0 or pack.cols == 0:
        return BitmapBf16BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=dict_slice,
            escape_exps=b"",
            block_escape_offsets=(0,),
        )

    num_kb = pack.num_k_blocks
    bm_bytes_per_block = (pack.k_group // 16) * 4
    b0 = row_start * num_kb
    b1 = row_end * num_kb

    sm_slice = pack.sign_mant[b0 * pack.k_group : b1 * pack.k_group]
    bm_slice = pack.exp_bitmap[b0 * bm_bytes_per_block : b1 * bm_bytes_per_block]
    esc_start = pack.block_escape_offsets[b0]
    esc_end = pack.block_escape_offsets[b1]
    esc_slice = pack.escape_exps[esc_start:esc_end]
    rebased_offsets = tuple(off - esc_start for off in pack.block_escape_offsets[b0 : b1 + 1])

    return BitmapBf16BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        per_row_dict=pack.per_row_dict,
        sign_mant=sm_slice,
        exp_bitmap=bm_slice,
        exp_dict=dict_slice,
        escape_exps=esc_slice,
        block_escape_offsets=rebased_offsets,
    )


def slice_bitmap_bf16_blocks_k(
    pack: BitmapBf16BlockPack,
    col_start: int,
    col_end: int,
) -> BitmapBf16BlockPack:
    """Slice ``k_group``-aligned columns ``[col_start, col_end)`` without decoding."""
    if not (0 <= col_start <= col_end <= pack.cols):
        raise ValueError(
            f"invalid col slice [{col_start}, {col_end}) for pack with {pack.cols} cols"
        )
    if col_start % pack.k_group != 0:
        raise ValueError(f"col_start ({col_start}) must be divisible by k_group={pack.k_group}")
    if col_end != pack.cols and col_end % pack.k_group != 0:
        raise ValueError(
            f"col_end ({col_end}) must equal cols ({pack.cols}) or be divisible by "
            f"k_group={pack.k_group}"
        )

    new_cols = col_end - col_start
    if pack.rows == 0 or new_cols == 0:
        return BitmapBf16BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=pack.exp_dict,
            escape_exps=b"",
            block_escape_offsets=(0,),
        )

    num_kb = pack.num_k_blocks
    bm_bytes_per_block = (pack.k_group // 16) * 4
    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    slice_kb = kb1 - kb0

    new_sm = bytearray(pack.rows * slice_kb * pack.k_group)
    new_bm = bytearray(pack.rows * slice_kb * bm_bytes_per_block)
    new_escapes = bytearray()
    new_offsets: list[int] = [0]

    for r in range(pack.rows):
        b_start = r * num_kb + kb0
        b_end = r * num_kb + kb1
        new_sm[r * slice_kb * pack.k_group : (r + 1) * slice_kb * pack.k_group] = pack.sign_mant[
            b_start * pack.k_group : b_end * pack.k_group
        ]
        new_bm[r * slice_kb * bm_bytes_per_block : (r + 1) * slice_kb * bm_bytes_per_block] = (
            pack.exp_bitmap[b_start * bm_bytes_per_block : b_end * bm_bytes_per_block]
        )

        row_esc_start = pack.block_escape_offsets[b_start]
        row_esc_end = pack.block_escape_offsets[b_end]
        base_cursor = len(new_escapes)
        new_escapes.extend(pack.escape_exps[row_esc_start:row_esc_end])
        for b in range(b_start + 1, b_end + 1):
            new_offsets.append(base_cursor + (pack.block_escape_offsets[b] - row_esc_start))

    return BitmapBf16BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        per_row_dict=pack.per_row_dict,
        sign_mant=bytes(new_sm),
        exp_bitmap=bytes(new_bm),
        exp_dict=pack.exp_dict,
        escape_exps=bytes(new_escapes),
        block_escape_offsets=tuple(new_offsets),
    )
