"""Format v2 ``bitmap_bf16_v2`` and ``bitmap_fp8_v2`` pure-Python reference codecs."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core._format_v2_common import (
    BITMAP_V2_L2_DICT_SIZE,
    BITMAP_V2_L2_ESCAPE_CODE,
    BITMAP_V2_PER_MATRIX_DICT_MAX_COLS,
    BITMAP_V2_TOTAL_DICT_SIZE,
    HierarchicalOffsets,
    _count_bitmap_escapes,
    _validate_varstream_buffer,
    pack_fixed_bits_le,
    pad_varstream_bytes,
    unpack_fixed_bits_le,
)
from bitloom_core.bitmap import BITMAP_ESCAPE_CODE
from bitloom_core.bitmap_fp8 import BITMAP_FP8_GROUP_SIZE, top3_fp8_exponents_from_counts
from bitloom_core.schema import VALID_K_GROUPS

# ---------------------------------------------------------------------------
# 2. bitmap_bf16_v2 (G1-C GO + G1-E GO)
# ---------------------------------------------------------------------------


def top10_exponents_from_counts(counts: Sequence[int]) -> tuple[int, ...]:
    """Select Top-10 distinct 8-bit exponents sorted deterministically by ``(-count[e], e)``.

    ``result[0..2]`` are L1 Top-3 exponents; ``result[3..9]`` are L2 Top-7 exponents.
    """
    if len(counts) != 256:
        raise ValueError(f"counts must have length 256, got {len(counts)}")
    ordered = sorted(range(256), key=lambda e: (-int(counts[e]), e))
    return tuple(ordered[:BITMAP_V2_TOTAL_DICT_SIZE])


@dataclass(frozen=True)
class BitmapBf16V2BlockPack:
    """Bit-exact 0-ULP Format v2 representation of a 2D BF16 matrix.

    Physical layout:
    - ``sign_mant``: ``uint8 [N, kb, k_group]`` (identical to v1).
    - ``exp_bitmap``: LE ``uint32 [N, kb, k_group // 16]`` (2-bit L1 codes: ``0..2 -> dict[0..2]``,
      ``3 -> L2``).
    - ``exp_dict``: ``uint8 [N, 10]`` if ``per_row_dict`` else ``uint8 [10]`` (Top-3 + Top-7).
    - ``l2_exp_indices``: per-block byte-aligned packed 3-bit stream (``0..6 -> dict[3..9]``,
      ``7 -> L3 Raw8``).
    - ``l2_offsets``: ``HierarchicalOffsets`` (256 blocks/page ``uint32`` + ``uint16``) storing
      cumulative byte offsets into ``l2_exp_indices``.
    - ``l3_escape_exps``: ``uint8 [E2]`` raw 8-bit exponents for L2 escapes (``code == 7``).
    - ``l3_offsets``: ``HierarchicalOffsets`` storing cumulative byte/element offsets into
      ``l3_escape_exps``.
    """

    rows: int
    cols: int
    k_group: int
    per_row_dict: bool
    sign_mant: bytes
    exp_bitmap: bytes
    exp_dict: bytes
    l2_exp_indices: bytes
    l2_offsets: HierarchicalOffsets
    l3_escape_exps: bytes
    l3_offsets: HierarchicalOffsets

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
    def num_l3_escapes(self) -> int:
        return len(self.l3_escape_exps)

    @property
    def total_bytes(self) -> int:
        return (
            len(self.sign_mant)
            + len(self.exp_bitmap)
            + len(self.exp_dict)
            + len(self.l2_exp_indices)
            + self.l2_offsets.total_bytes
            + len(self.l3_escape_exps)
            + self.l3_offsets.total_bytes
        )

    def effective_bpw(self) -> float:
        """Compute physical bpw including all planes, dicts, and hierarchical offsets."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0


def pack_bitmap_bf16_v2_matrix(
    u16_matrix: Sequence[Sequence[int]],
    *,
    k_group: int = 256,
    per_row_dict: bool | None = None,
) -> BitmapBf16V2BlockPack:
    """Pack a 2D raw BF16 ``uint16`` matrix into 0-ULP lossless ``BitmapBf16V2BlockPack``.

    When ``per_row_dict is None``, automatically selects ``per_row_dict = (cols > 256)`` so narrow
    matrices (``K <= 256``) use ``per_matrix_dict`` (10 bytes total) to avoid per-row dict overhead.
    """
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    rows = len(u16_matrix)
    cols = len(u16_matrix[0]) if rows else 0
    if any(len(row) != cols for row in u16_matrix):
        raise ValueError("u16_matrix must be rectangular")

    use_per_row = (
        (cols > BITMAP_V2_PER_MATRIX_DICT_MAX_COLS) if per_row_dict is None else bool(per_row_dict)
    )

    if rows == 0 or cols == 0:
        default_dict = bytes(range(BITMAP_V2_TOTAL_DICT_SIZE))
        empty_dict = default_dict * rows if use_per_row else default_dict
        return BitmapBf16V2BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            per_row_dict=use_per_row,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=empty_dict,
            l2_exp_indices=b"",
            l2_offsets=HierarchicalOffsets.empty(),
            l3_escape_exps=b"",
            l3_offsets=HierarchicalOffsets.empty(),
        )

    num_k_blocks = (cols + k_group - 1) // k_group
    bm_words_per_block = k_group // 16
    bm_bytes_per_block = bm_words_per_block * 4

    # Validate uint16 inputs and build Top-10 exponent dictionaries.
    if not use_per_row:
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
        gdict = top10_exponents_from_counts(global_counts)
        dict_bytes = bytearray(gdict)
        row_dicts: list[tuple[int, ...]] = [gdict] * rows
    else:
        dict_bytes = bytearray(rows * BITMAP_V2_TOTAL_DICT_SIZE)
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
            rdict = top10_exponents_from_counts(rcounts)
            base = r * BITMAP_V2_TOTAL_DICT_SIZE
            dict_bytes[base : base + BITMAP_V2_TOTAL_DICT_SIZE] = bytes(rdict)
            row_dicts.append(rdict)

    packed_sm = bytearray(rows * num_k_blocks * k_group)
    packed_bm = bytearray(rows * num_k_blocks * bm_bytes_per_block)
    l2_stream = bytearray()
    l2_blk_byte_counts: list[int] = []
    l3_stream = bytearray()
    l3_blk_counts: list[int] = []

    for r in range(rows):
        row = u16_matrix[r]
        rdict = row_dicts[r]
        l1_map = {rdict[0]: 0, rdict[1]: 1, rdict[2]: 2}
        l2_map = {rdict[3 + i]: i for i in range(BITMAP_V2_L2_DICT_SIZE)}

        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            c_base = kb * k_group
            sm_base = blk_idx * k_group
            bm_base = blk_idx * bm_bytes_per_block
            blk_l2_codes: list[int] = []
            blk_l3_count = 0

            for w_idx in range(bm_words_per_block):
                word = 0
                for j in range(16):
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    if c < cols:
                        u16 = int(row[c])
                        packed_sm[sm_base + k_in_blk] = ((u16 >> 8) & 0x80) | (u16 & 0x7F)
                        exp = (u16 >> 7) & 0xFF
                        l1_code = l1_map.get(exp)
                        if l1_code is not None:
                            code = l1_code
                        else:
                            code = BITMAP_ESCAPE_CODE
                            l2_code = l2_map.get(exp)
                            if l2_code is not None:
                                blk_l2_codes.append(l2_code)
                            else:
                                blk_l2_codes.append(BITMAP_V2_L2_ESCAPE_CODE)
                                l3_stream.append(exp)
                                blk_l3_count += 1
                    else:
                        code = 0
                    word |= code << (2 * j)
                struct.pack_into("<I", packed_bm, bm_base + w_idx * 4, word)

            blk_l2_bytes = pack_fixed_bits_le(blk_l2_codes, 3)
            l2_stream.extend(blk_l2_bytes)
            l2_blk_byte_counts.append(len(blk_l2_bytes))
            l3_blk_counts.append(blk_l3_count)

    return BitmapBf16V2BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        per_row_dict=use_per_row,
        sign_mant=bytes(packed_sm),
        exp_bitmap=bytes(packed_bm),
        exp_dict=bytes(dict_bytes),
        l2_exp_indices=pad_varstream_bytes(l2_stream),
        l2_offsets=HierarchicalOffsets.from_block_counts(l2_blk_byte_counts),
        l3_escape_exps=bytes(l3_stream),
        l3_offsets=HierarchicalOffsets.from_block_counts(l3_blk_counts),
    )


def unpack_bitmap_bf16_v2_matrix(pack: BitmapBf16V2BlockPack) -> list[list[int]]:
    """Unpack a ``BitmapBf16V2BlockPack`` back to exact 2D BF16 ``uint16`` bits (0-ULP)."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    expected_dict_len = (
        pack.rows * BITMAP_V2_TOTAL_DICT_SIZE if pack.per_row_dict else BITMAP_V2_TOTAL_DICT_SIZE
    )
    if len(pack.exp_dict) != expected_dict_len:
        raise ValueError(
            f"exp_dict byte length mismatch: expected {expected_dict_len}, got {len(pack.exp_dict)}"
        )

    if pack.rows == 0 or pack.cols == 0:
        if (
            pack.sign_mant != b""
            or pack.exp_bitmap != b""
            or pack.l2_exp_indices != b""
            or pack.l3_escape_exps != b""
        ):
            raise ValueError("empty BitmapBf16V2BlockPack must have empty plane/escape buffers")
        if pack.l2_offsets.num_blocks != 0 or pack.l3_offsets.num_blocks != 0:
            raise ValueError("empty BitmapBf16V2BlockPack must have empty hierarchical offsets")
        return [[] for _ in range(pack.rows)]

    num_k_blocks = (pack.cols + pack.k_group - 1) // pack.k_group
    bm_words_per_block = pack.k_group // 16
    bm_bytes_per_block = bm_words_per_block * 4
    num_blocks = pack.rows * num_k_blocks

    expected_sm_bytes = num_blocks * pack.k_group
    expected_bm_bytes = num_blocks * bm_bytes_per_block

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
    if pack.l2_offsets.num_blocks != num_blocks:
        raise ValueError(
            f"l2_offsets num_blocks mismatch: expected {num_blocks}, "
            f"got {pack.l2_offsets.num_blocks}"
        )
    if pack.l3_offsets.num_blocks != num_blocks:
        raise ValueError(
            f"l3_offsets num_blocks mismatch: expected {num_blocks}, "
            f"got {pack.l3_offsets.num_blocks}"
        )
    _validate_varstream_buffer(
        pack.l2_exp_indices, pack.l2_offsets.total_count, name="l2_exp_indices"
    )
    if pack.l3_offsets.total_count != len(pack.l3_escape_exps):
        raise ValueError(
            f"l3_offsets total_count ({pack.l3_offsets.total_count}) != "
            f"len(l3_escape_exps) ({len(pack.l3_escape_exps)})"
        )

    out = [[0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        row_out = out[r]
        d_off = r * BITMAP_V2_TOTAL_DICT_SIZE if pack.per_row_dict else 0
        l1_lut = (pack.exp_dict[d_off], pack.exp_dict[d_off + 1], pack.exp_dict[d_off + 2])
        l2_lut = tuple(pack.exp_dict[d_off + 3 + i] for i in range(BITMAP_V2_L2_DICT_SIZE))

        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            l2_b0, l2_b1 = pack.l2_offsets.block_range(blk_idx)
            l3_c0, l3_c1 = pack.l3_offsets.block_range(blk_idx)
            sm_base = blk_idx * pack.k_group
            bm_base = blk_idx * bm_bytes_per_block
            c_base = kb * pack.k_group

            # First pass over block bitmap to collect L1 codes & validate K-tail padding.
            l1_codes: list[int] = []
            l1_esc_count = 0
            for w_idx in range(bm_words_per_block):
                (word,) = struct.unpack_from("<I", pack.exp_bitmap, bm_base + w_idx * 4)
                for j in range(16):
                    code = (word >> (2 * j)) & 0x3
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    if c < pack.cols:
                        l1_codes.append(code)
                        if code == BITMAP_ESCAPE_CODE:
                            l1_esc_count += 1
                    elif code != 0 or pack.sign_mant[sm_base + k_in_blk] != 0:
                        raise ValueError(f"non-zero K-tail padding in block {blk_idx} at col {c}")

            blk_l2_codes = unpack_fixed_bits_le(pack.l2_exp_indices[l2_b0:l2_b1], l1_esc_count, 3)
            l2_cursor = 0
            l3_cursor = l3_c0
            for k_in_blk, code in enumerate(l1_codes):
                sm = pack.sign_mant[sm_base + k_in_blk]
                if code == BITMAP_ESCAPE_CODE:
                    l2_code = blk_l2_codes[l2_cursor]
                    l2_cursor += 1
                    if l2_code == BITMAP_V2_L2_ESCAPE_CODE:
                        if l3_cursor >= l3_c1:
                            raise ValueError(f"corrupt l3_escape_exps stream in block {blk_idx}")
                        exp = pack.l3_escape_exps[l3_cursor]
                        l3_cursor += 1
                    else:
                        exp = l2_lut[l2_code]
                else:
                    exp = l1_lut[code]
                row_out[c_base + k_in_blk] = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)

            if l3_cursor != l3_c1:
                raise ValueError(
                    f"block {blk_idx} l3_escape_exps mismatch: read {l3_cursor}, expected {l3_c1}"
                )

    return out


def slice_bitmap_bf16_v2_blocks_n(
    pack: BitmapBf16V2BlockPack,
    row_start: int,
    row_end: int,
) -> BitmapBf16V2BlockPack:
    """Slice rows ``[row_start, row_end)`` without decoding (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    dict_slice = (
        pack.exp_dict[row_start * BITMAP_V2_TOTAL_DICT_SIZE : row_end * BITMAP_V2_TOTAL_DICT_SIZE]
        if pack.per_row_dict
        else pack.exp_dict
    )
    if new_rows == 0 or pack.cols == 0:
        return BitmapBf16V2BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=dict_slice,
            l2_exp_indices=b"",
            l2_offsets=HierarchicalOffsets.empty(),
            l3_escape_exps=b"",
            l3_offsets=HierarchicalOffsets.empty(),
        )

    num_kb = pack.num_k_blocks
    bm_bytes_per_block = (pack.k_group // 16) * 4
    b0 = row_start * num_kb
    b1 = row_end * num_kb

    _validate_varstream_buffer(
        pack.l2_exp_indices, pack.l2_offsets.total_count, name="l2_exp_indices"
    )
    new_l2_off, l2_s, l2_e = pack.l2_offsets.slice_contiguous(b0, b1)
    new_l3_off, l3_s, l3_e = pack.l3_offsets.slice_contiguous(b0, b1)

    return BitmapBf16V2BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        per_row_dict=pack.per_row_dict,
        sign_mant=pack.sign_mant[b0 * pack.k_group : b1 * pack.k_group],
        exp_bitmap=pack.exp_bitmap[b0 * bm_bytes_per_block : b1 * bm_bytes_per_block],
        exp_dict=dict_slice,
        l2_exp_indices=pad_varstream_bytes(pack.l2_exp_indices[l2_s:l2_e]),
        l2_offsets=new_l2_off,
        l3_escape_exps=pack.l3_escape_exps[l3_s:l3_e],
        l3_offsets=new_l3_off,
    )


def slice_bitmap_bf16_v2_blocks_k(
    pack: BitmapBf16V2BlockPack,
    col_start: int,
    col_end: int,
) -> BitmapBf16V2BlockPack:
    """Slice ``k_group``-aligned columns ``[col_start, col_end)`` without decoding (Row-TP)."""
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
        return BitmapBf16V2BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=pack.exp_dict,
            l2_exp_indices=b"",
            l2_offsets=HierarchicalOffsets.empty(),
            l3_escape_exps=b"",
            l3_offsets=HierarchicalOffsets.empty(),
        )

    num_kb = pack.num_k_blocks
    bm_bytes_per_block = (pack.k_group // 16) * 4
    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    slice_kb = kb1 - kb0

    _validate_varstream_buffer(
        pack.l2_exp_indices, pack.l2_offsets.total_count, name="l2_exp_indices"
    )
    new_l2_off, l2_row_ranges = pack.l2_offsets.slice_strided_k(pack.rows, num_kb, kb0, kb1)
    new_l3_off, l3_row_ranges = pack.l3_offsets.slice_strided_k(pack.rows, num_kb, kb0, kb1)

    new_sm = bytearray(pack.rows * slice_kb * pack.k_group)
    new_bm = bytearray(pack.rows * slice_kb * bm_bytes_per_block)
    new_l2 = bytearray()
    new_l3 = bytearray()

    for r in range(pack.rows):
        b_start = r * num_kb + kb0
        b_end = r * num_kb + kb1
        new_sm[r * slice_kb * pack.k_group : (r + 1) * slice_kb * pack.k_group] = pack.sign_mant[
            b_start * pack.k_group : b_end * pack.k_group
        ]
        new_bm[r * slice_kb * bm_bytes_per_block : (r + 1) * slice_kb * bm_bytes_per_block] = (
            pack.exp_bitmap[b_start * bm_bytes_per_block : b_end * bm_bytes_per_block]
        )
        l2_s, l2_e = l2_row_ranges[r]
        new_l2.extend(pack.l2_exp_indices[l2_s:l2_e])
        l3_s, l3_e = l3_row_ranges[r]
        new_l3.extend(pack.l3_escape_exps[l3_s:l3_e])

    return BitmapBf16V2BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        per_row_dict=pack.per_row_dict,
        sign_mant=bytes(new_sm),
        exp_bitmap=bytes(new_bm),
        exp_dict=pack.exp_dict,
        l2_exp_indices=pad_varstream_bytes(new_l2),
        l2_offsets=new_l2_off,
        l3_escape_exps=bytes(new_l3),
        l3_offsets=new_l3_off,
    )


# ---------------------------------------------------------------------------
# 2b. bitmap_fp8_v2 (G1-E GO: per-block byte-aligned 4-bit escapes + HierarchicalOffsets)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BitmapFp8V2BlockPack:
    """Bit-exact 0-ULP Format v2 representation of a group-scaled FP8 E4M3 weight matrix.

    Physical layout:
    - ``sign_mant``: ``uint8 [N, kb, k_group // 2]`` (2 x 4-bit ``(sign1 << 3) | mant3``/byte,
      identical to v1).
    - ``exp_bitmap``: LE ``uint32 [N, kb, k_group // 16]`` (2-bit L1 codes: ``0..2 -> dict[0..2]``,
      ``3 -> escape``; identical to v1).
    - ``exp_dict``: ``uint8 [N, 3]`` if ``per_row_dict`` else ``uint8 [3]`` (Top-3 4-bit FP8 exps).
    - ``escape_exps``: per-block byte-aligned 4-bit LSB-first stream zero-padded to
      ``((total_count + 3) // 4 + 1) * 4`` bytes (4B alignment + 4B zero guard word).
    - ``block_offsets``: ``HierarchicalOffsets`` (256 blocks/page ``uint32`` + ``uint16``) storing
      cumulative **byte** offsets into ``escape_exps`` (max ``128 B/blk -> 255*128 = 32,640``).
    - ``group_scales``: LE ``uint16 [N, ceil(K / group_size)]`` raw BF16 per-group scales.
    """

    rows: int
    cols: int
    k_group: int
    group_size: int
    per_row_dict: bool
    sign_mant: bytes
    exp_bitmap: bytes
    exp_dict: bytes
    escape_exps: bytes
    block_offsets: HierarchicalOffsets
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
        return _count_bitmap_escapes(self.exp_bitmap)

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
            + self.block_offsets.total_bytes
            + len(self.group_scales)
        )

    def effective_bpw(self) -> float:
        """Compute physical bpw including all planes, dict, hierarchical offsets, and scales."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0


def pack_bitmap_fp8_v2_blocks(
    fp8_u8_matrix: Sequence[Sequence[int]],
    group_scales_bf16_u16: Sequence[Sequence[int]] | None = None,
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapFp8V2BlockPack:
    """Pack a 2D raw ``float8_e4m3fn`` ``uint8`` matrix + BF16 scales into Format v2 (0-ULP)."""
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
        return BitmapFp8V2BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            group_size=group_size,
            per_row_dict=per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=empty_dict,
            escape_exps=b"",
            block_offsets=HierarchicalOffsets.empty(),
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
    esc_stream = bytearray()
    blk_byte_counts: list[int] = []

    for r in range(rows):
        row = fp8_u8_matrix[r]
        d0, d1, d2 = row_dicts[r]
        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            c_base = kb * k_group
            sm_base = blk_idx * sm_bytes_per_block
            bm_base = blk_idx * bm_bytes_per_block
            blk_esc_exps: list[int] = []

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
                            blk_esc_exps.append(exp4)
                    else:
                        code = 0
                    word |= code << (2 * j)
                struct.pack_into("<I", packed_bm, bm_base + w_idx * 4, word)

            blk_esc_bytes = pack_fixed_bits_le(blk_esc_exps, 4)
            esc_stream.extend(blk_esc_bytes)
            blk_byte_counts.append(len(blk_esc_bytes))

    return BitmapFp8V2BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        group_size=group_size,
        per_row_dict=per_row_dict,
        sign_mant=bytes(packed_sm),
        exp_bitmap=bytes(packed_bm),
        exp_dict=bytes(dict_bytes),
        escape_exps=pad_varstream_bytes(esc_stream),
        block_offsets=HierarchicalOffsets.from_block_counts(blk_byte_counts),
        group_scales=bytes(gs_bytes),
    )


def unpack_bitmap_fp8_v2_blocks(
    pack: BitmapFp8V2BlockPack,
) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack ``BitmapFp8V2BlockPack`` to exact ``(fp8_u8 [N, K], group_scales_u16 [N, G])``."""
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
            raise ValueError("empty BitmapFp8V2BlockPack must have empty plane/escape/scale bytes")
        if pack.block_offsets.num_blocks != 0:
            raise ValueError("empty BitmapFp8V2BlockPack must have empty block_offsets")
        return ([[] for _ in range(pack.rows)], [[] for _ in range(pack.rows)])

    num_k_blocks = pack.num_k_blocks
    num_scale_groups = pack.num_scale_groups
    sm_bytes_per_block = pack.sign_mant_bytes_per_block
    bm_words_per_block = pack.bitmap_words_per_block
    bm_bytes_per_block = bm_words_per_block * 4
    num_blocks = pack.num_blocks

    expected_sm_bytes = num_blocks * sm_bytes_per_block
    expected_bm_bytes = num_blocks * bm_bytes_per_block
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
    if len(pack.group_scales) != expected_gs_bytes:
        raise ValueError(
            f"group_scales byte length mismatch: expected {expected_gs_bytes}, "
            f"got {len(pack.group_scales)}"
        )
    if pack.block_offsets.num_blocks != num_blocks:
        raise ValueError(
            f"block_offsets num_blocks mismatch: expected {num_blocks}, "
            f"got {pack.block_offsets.num_blocks}"
        )
    _validate_varstream_buffer(pack.escape_exps, pack.block_offsets.total_count, name="escape_exps")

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
        lut = (pack.exp_dict[d_off], pack.exp_dict[d_off + 1], pack.exp_dict[d_off + 2])

        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            sm_base = blk_idx * sm_bytes_per_block
            bm_base = blk_idx * bm_bytes_per_block
            c_base = kb * pack.k_group

            blk_codes: list[int] = []
            blk_sm4: list[int] = []
            esc_count = 0
            for w_idx in range(bm_words_per_block):
                (word,) = struct.unpack_from("<I", pack.exp_bitmap, bm_base + w_idx * 4)
                for j in range(16):
                    code = (word >> (2 * j)) & 0x3
                    k_in_blk = w_idx * 16 + j
                    c = c_base + k_in_blk
                    sm_byte = pack.sign_mant[sm_base + (k_in_blk >> 1)]
                    sm4 = (sm_byte & 0xF) if ((k_in_blk & 1) == 0) else ((sm_byte >> 4) & 0xF)
                    if c < pack.cols:
                        blk_codes.append(code)
                        blk_sm4.append(sm4)
                        if code == BITMAP_ESCAPE_CODE:
                            esc_count += 1
                    elif code != 0 or sm4 != 0:
                        raise ValueError(
                            f"non-zero K-tail padding (code={code}, sm4={sm4:#x}) "
                            f"in block {blk_idx} at col {c}"
                        )

            b0, b1 = pack.block_offsets.block_range(blk_idx)
            blk_esc_exps = unpack_fixed_bits_le(pack.escape_exps[b0:b1], esc_count, 4)
            esc_cursor = 0
            for k_in_blk, (code, sm4) in enumerate(zip(blk_codes, blk_sm4, strict=True)):
                if code == BITMAP_ESCAPE_CODE:
                    exp4 = blk_esc_exps[esc_cursor]
                    esc_cursor += 1
                else:
                    exp4 = lut[code]
                row_out[c_base + k_in_blk] = ((sm4 & 0x8) << 4) | (exp4 << 3) | (sm4 & 0x7)

    return fp8_out, scales_out


def slice_bitmap_fp8_v2_blocks_n(
    pack: BitmapFp8V2BlockPack,
    row_start: int,
    row_end: int,
) -> BitmapFp8V2BlockPack:
    """Slice rows ``[row_start, row_end)`` with zero nibble unpacking (Column-Parallel TP)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    dict_slice = pack.exp_dict[row_start * 3 : row_end * 3] if pack.per_row_dict else pack.exp_dict

    if new_rows == 0 or pack.cols == 0:
        return BitmapFp8V2BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            group_size=pack.group_size,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=dict_slice,
            escape_exps=b"",
            block_offsets=HierarchicalOffsets.empty(),
            group_scales=b"",
        )

    _validate_varstream_buffer(pack.escape_exps, pack.block_offsets.total_count, name="escape_exps")
    num_kb = pack.num_k_blocks
    num_sg = pack.num_scale_groups
    sm_bpb = pack.sign_mant_bytes_per_block
    bm_bpb = pack.bitmap_words_per_block * 4
    gs_row_bytes = num_sg * 2

    b0 = row_start * num_kb
    b1 = row_end * num_kb
    new_offsets, esc_s, esc_e = pack.block_offsets.slice_contiguous(b0, b1)

    return BitmapFp8V2BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        group_size=pack.group_size,
        per_row_dict=pack.per_row_dict,
        sign_mant=pack.sign_mant[b0 * sm_bpb : b1 * sm_bpb],
        exp_bitmap=pack.exp_bitmap[b0 * bm_bpb : b1 * bm_bpb],
        exp_dict=dict_slice,
        escape_exps=pad_varstream_bytes(pack.escape_exps[esc_s:esc_e]),
        block_offsets=new_offsets,
        group_scales=pack.group_scales[row_start * gs_row_bytes : row_end * gs_row_bytes],
    )


def slice_bitmap_fp8_v2_blocks_k(
    pack: BitmapFp8V2BlockPack,
    col_start: int,
    col_end: int,
) -> BitmapFp8V2BlockPack:
    """Slice ``lcm(k_group, group_size)``-aligned columns ``[col_start, col_end)`` zero-unpack."""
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
        return BitmapFp8V2BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            group_size=pack.group_size,
            per_row_dict=pack.per_row_dict,
            sign_mant=b"",
            exp_bitmap=b"",
            exp_dict=pack.exp_dict,
            escape_exps=b"",
            block_offsets=HierarchicalOffsets.empty(),
            group_scales=b"",
        )

    _validate_varstream_buffer(pack.escape_exps, pack.block_offsets.total_count, name="escape_exps")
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

    new_offsets, row_ranges = pack.block_offsets.slice_strided_k(pack.rows, num_kb, kb0, kb1)
    new_sm = bytearray(pack.rows * slice_kb * sm_bpb)
    new_bm = bytearray(pack.rows * slice_kb * bm_bpb)
    new_gs = bytearray(pack.rows * slice_sg * 2)
    new_esc = bytearray()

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
        esc_s, esc_e = row_ranges[r]
        new_esc.extend(pack.escape_exps[esc_s:esc_e])

    return BitmapFp8V2BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        group_size=pack.group_size,
        per_row_dict=pack.per_row_dict,
        sign_mant=bytes(new_sm),
        exp_bitmap=bytes(new_bm),
        exp_dict=pack.exp_dict,
        escape_exps=pad_varstream_bytes(new_esc),
        block_offsets=new_offsets,
        group_scales=bytes(new_gs),
    )
