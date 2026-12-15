"""Bit-exact pure-Python reference bit-packing for escape_int6/7 (1D GPU cache-line block layout).

This module is the zero-dependency ground-truth oracle matching the SM86 GPU layout
(``uint32 [N, kb, k_group // 8]`` + ``int8 [E]`` + ``uint32 [N * kb + 1]``) byte-for-byte.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core.schema import VALID_K_GROUPS

# 4-bit two's complement range is [-8, +7].
# Normal values [-7, +7] live directly in the 4-bit main plane.
# Value -8 (unsigned nibble 0x8) is reserved as the escape sentinel.
ESCAPE_SENTINEL_SIGNED = -8
ESCAPE_SENTINEL_NIBBLE = 0x8
VALID_ESCAPE_VALUE_BITS: tuple[int, ...] = (6, 8)

# 64-entry FP8-E4M3 exact-aligned symmetric quasi-logarithmic LUT for
# (logical_bits=7, escape_value_bits=6), covering [-120, -8] U [8, 120].
# Every entry (plus inner [-7..7]) is simultaneously an exact int8_t integer
# and a 0-ULP exact FP8-E4M3 float value:
#   pos[0..7]   = [8..15]    (step 1, 8 codes)
#   pos[8..15]  = [16..30]   (step 2, 8 codes)
#   pos[16..23] = [32..60]   (step 4, 8 codes)
#   pos[24..31] = [64..120]  (step 8, 8 codes)
#   neg[0..31]  = [-120..-8] (strict mirror ascending)
ESCAPE_INT7_POS_LUT32: tuple[int, ...] = (
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
)
ESCAPE_INT7_LUT6: tuple[int, ...] = (
    tuple(-v for v in reversed(ESCAPE_INT7_POS_LUT32)) + ESCAPE_INT7_POS_LUT32
)


def _build_int7_mag_to_pos_lut_idx() -> tuple[int, ...]:
    table: list[int] = []
    idx = 0
    for mag in range(121):
        while (
            idx + 1 < len(ESCAPE_INT7_POS_LUT32)
            and 2 * mag >= ESCAPE_INT7_POS_LUT32[idx] + ESCAPE_INT7_POS_LUT32[idx + 1]
        ):
            idx += 1
        table.append(idx)
    return tuple(table)


# Maps integer magnitude mag in [0..120] to nearest index [0..31] in ESCAPE_INT7_POS_LUT32
# (ties round away from zero, matching continuous searchsorted(..., side="right")).
ESCAPE_INT7_MAG_TO_POS_IDX: tuple[int, ...] = _build_int7_mag_to_pos_lut_idx()


def expected_esc6_bytes(num_escapes: int) -> int:
    """Return 4-byte-aligned packed byte length for ``num_escapes`` 6-bit codes (0 if empty)."""
    if num_escapes < 0:
        raise ValueError(f"num_escapes must be non-negative, got {num_escapes}")
    return ((num_escapes * 6 + 31) // 32) * 4


def encode_escape_int7_lut6_index(signed_val: int) -> int:
    """Map an escaped ``logical_bits=7`` integer in ``[-120..-8] U [8..120]`` to ``0..63``."""
    if signed_val >= 8 and signed_val <= 120:
        return 32 + ESCAPE_INT7_MAG_TO_POS_IDX[signed_val]
    if signed_val <= -8 and signed_val >= -120:
        return 31 - ESCAPE_INT7_MAG_TO_POS_IDX[-signed_val]
    raise ValueError(
        f"escape_int7 (escape_value_bits=6) value must be in [-120..-8] U [8..120]: {signed_val}"
    )


def pack_escape_codes_6bit(codes: Sequence[int]) -> bytes:
    """Pack ``E`` 6-bit unsigned codes ``[0..63]`` (4 codes -> 3B LE + zero-pad to 4B alignment)."""
    num_esc = len(codes)
    if num_esc == 0:
        return b""
    padded_len = expected_esc6_bytes(num_esc)
    out = bytearray(padded_len)
    for g in range(0, num_esc, 4):
        c0 = codes[g] & 0x3F
        c1 = (codes[g + 1] & 0x3F) if (g + 1 < num_esc) else 0
        c2 = (codes[g + 2] & 0x3F) if (g + 2 < num_esc) else 0
        c3 = (codes[g + 3] & 0x3F) if (g + 3 < num_esc) else 0
        v24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
        byte_base = (g >> 2) * 3
        out[byte_base] = v24 & 0xFF
        if byte_base + 1 < padded_len:
            out[byte_base + 1] = (v24 >> 8) & 0xFF
        if byte_base + 2 < padded_len:
            out[byte_base + 2] = (v24 >> 16) & 0xFF
    return bytes(out)


def unpack_escape_codes_6bit(data: bytes, num_escapes: int) -> list[int]:
    """Unpack ``num_escapes`` 6-bit unsigned codes ``[0..63]`` from 4B-aligned packed bytes."""
    expected_len = expected_esc6_bytes(num_escapes)
    if len(data) != expected_len:
        raise ValueError(
            f"6-bit escape_values byte length mismatch for num_escapes={num_escapes}: "
            f"expected {expected_len}, got {len(data)}"
        )
    if num_escapes == 0:
        return []
    codes: list[int] = []
    padded_len = len(data)
    for g in range(0, num_escapes, 4):
        byte_base = (g >> 2) * 3
        b0 = data[byte_base]
        b1 = data[byte_base + 1] if (byte_base + 1 < padded_len) else 0
        b2 = data[byte_base + 2] if (byte_base + 2 < padded_len) else 0
        v24 = b0 | (b1 << 8) | (b2 << 16)
        rem = min(4, num_escapes - g)
        for k in range(rem):
            codes.append((v24 >> (6 * k)) & 0x3F)
    return codes


def _encode_nibble(signed_val: int) -> int:
    if not (-8 <= signed_val <= 7):
        raise ValueError(f"nibble value out of range [-8, 7]: {signed_val}")
    return signed_val & 0xF


def _decode_nibble(nibble: int) -> int:
    nibble &= 0xF
    return nibble - 16 if nibble >= 8 else nibble


@dataclass(frozen=True)
class EscapeInt6BlockPack:
    """Bit-exact 1D cache-line block packed representation of a 2D integer weight matrix.

    Matches GPU HBM tensors byte-for-byte:
    - ``main_plane``: little-endian ``uint32 [rows, num_k_blocks, k_group // 8]`` raw bytes,
      zero-padded along K to ``num_k_blocks * k_group``.
    - ``escape_values``:
      - ``escape_value_bits == 8`` (default): ``int8 [num_escapes]`` raw two's-complement bytes
        in ``(row, k_block, k_in_block)`` order.
      - ``escape_value_bits == 6``: ``uint8 [((num_escapes * 6 + 31) // 32) * 4]`` compact
        4x6-bit -> 3B stream (zero-padded to 4B alignment).
    - ``block_escape_offsets``: ``tuple[int, ...]`` of length ``rows * num_k_blocks + 1``
      storing cumulative escape element counts (``block_escape_offsets[-1] == num_escapes``).
    """

    rows: int
    cols: int
    k_group: int
    logical_bits: int
    main_plane: bytes
    escape_values: bytes
    block_escape_offsets: tuple[int, ...]
    escape_value_bits: int = 8

    @property
    def num_k_blocks(self) -> int:
        if self.rows == 0 or self.cols == 0:
            return 0
        return (self.cols + self.k_group - 1) // self.k_group

    @property
    def words_per_block(self) -> int:
        return self.k_group // 8

    @property
    def num_blocks(self) -> int:
        return self.rows * self.num_k_blocks

    @property
    def num_elements(self) -> int:
        return self.rows * self.cols

    @property
    def num_escapes(self) -> int:
        if self.escape_value_bits == 8:
            return len(self.escape_values)
        return self.block_escape_offsets[-1] if self.block_escape_offsets else 0

    @property
    def escape_rate(self) -> float:
        return self.num_escapes / self.num_elements if self.num_elements else 0.0

    def effective_bpw(
        self,
        *,
        escape_value_bits: int | None = None,
        scale_bits_per_row: int = 32,
    ) -> float:
        """Compute physical bits-per-weight including main plane, escapes, offsets, and scale."""
        if self.num_elements == 0:
            return 0.0
        eff_bits = self.escape_value_bits if escape_value_bits is None else escape_value_bits
        main_bits = len(self.main_plane) * 8
        escape_bits = self.num_escapes * eff_bits
        # Store block_escape_offsets as uint32 (N * kb + 1 entries)
        offset_bits = len(self.block_escape_offsets) * 32
        scale_bits = self.rows * scale_bits_per_row
        return (main_bits + escape_bits + offset_bits + scale_bits) / self.num_elements


def pack_escape_int6_matrix(
    matrix: Sequence[Sequence[int]],
    *,
    k_group: int = 256,
    logical_bits: int = 6,
    escape_value_bits: int = 8,
) -> EscapeInt6BlockPack:
    """Pack a 2D signed integer matrix into 1D K-block cache-line main plane + escape stream."""
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    if escape_value_bits == 8:
        q_max = (1 << (logical_bits - 1)) - 1
        q_min = -q_max
    elif logical_bits == 6:
        q_min, q_max = -32, 31
    else:
        q_min, q_max = -120, 120

    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if any(len(row) != cols for row in matrix):
        raise ValueError("matrix must be rectangular")

    if rows == 0 or cols == 0:
        return EscapeInt6BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            logical_bits=logical_bits,
            main_plane=b"",
            escape_values=b"",
            block_escape_offsets=(0,),
            escape_value_bits=escape_value_bits,
        )

    num_k_blocks = (cols + k_group - 1) // k_group
    words_per_block = k_group // 8
    bytes_per_block = words_per_block * 4

    packed_main = bytearray(rows * num_k_blocks * bytes_per_block)
    escapes_8 = bytearray()
    esc_codes_6: list[int] = []
    block_offsets: list[int] = [0]

    for r in range(rows):
        row = matrix[r]
        for kb in range(num_k_blocks):
            c_base = kb * k_group
            blk_byte_base = (r * num_k_blocks + kb) * bytes_per_block
            for w_idx in range(words_per_block):
                word = 0
                for j in range(8):
                    c = c_base + w_idx * 8 + j
                    if c < cols:
                        v = int(row[c])
                        if not (q_min <= v <= q_max):
                            raise ValueError(
                                f"value {v} at ({r}, {c}) exceeds logical INT{logical_bits} "
                                f"(escape_value_bits={escape_value_bits}) range [{q_min}, {q_max}]"
                            )
                        if -7 <= v <= 7:
                            nib = _encode_nibble(v)
                        else:
                            nib = ESCAPE_SENTINEL_NIBBLE
                            if escape_value_bits == 8:
                                escapes_8.append(v & 0xFF)
                            elif logical_bits == 6:
                                esc_codes_6.append(v & 0x3F)
                            else:
                                esc_codes_6.append(encode_escape_int7_lut6_index(v))
                    else:
                        nib = 0
                    word |= nib << (4 * j)
                struct.pack_into("<I", packed_main, blk_byte_base + w_idx * 4, word)
            block_offsets.append(len(escapes_8) if escape_value_bits == 8 else len(esc_codes_6))

    esc_bytes = bytes(escapes_8) if escape_value_bits == 8 else pack_escape_codes_6bit(esc_codes_6)

    return EscapeInt6BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        logical_bits=logical_bits,
        main_plane=bytes(packed_main),
        escape_values=esc_bytes,
        block_escape_offsets=tuple(block_offsets),
        escape_value_bits=escape_value_bits,
    )


def unpack_escape_int6_matrix(pack: EscapeInt6BlockPack) -> list[list[int]]:
    """Unpack an ``EscapeInt6BlockPack`` back to the exact 2D signed integer matrix."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")
    if pack.logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {pack.logical_bits}")
    if pack.escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {pack.escape_value_bits}")

    if pack.rows == 0 or pack.cols == 0:
        if pack.main_plane != b"" or pack.escape_values != b"":
            raise ValueError("empty EscapeInt6BlockPack must have empty main_plane/escape_values")
        if pack.block_escape_offsets != (0,):
            raise ValueError(
                f"empty EscapeInt6BlockPack must have block_escape_offsets=(0,), "
                f"got {pack.block_escape_offsets}"
            )
        return [[] for _ in range(pack.rows)]

    num_k_blocks = (pack.cols + pack.k_group - 1) // pack.k_group
    words_per_block = pack.k_group // 8
    bytes_per_block = words_per_block * 4
    expected_main_bytes = pack.rows * num_k_blocks * bytes_per_block
    expected_offsets_len = pack.rows * num_k_blocks + 1

    if len(pack.main_plane) != expected_main_bytes:
        raise ValueError(
            f"main_plane byte length mismatch: expected {expected_main_bytes}, "
            f"got {len(pack.main_plane)}"
        )
    if len(pack.block_escape_offsets) != expected_offsets_len:
        raise ValueError(
            f"block_escape_offsets length mismatch: expected {expected_offsets_len}, "
            f"got {len(pack.block_escape_offsets)}"
        )
    total_esc = pack.block_escape_offsets[-1]
    if pack.block_escape_offsets[0] != 0 or total_esc < 0:
        raise ValueError(
            f"block_escape_offsets boundary mismatch: start={pack.block_escape_offsets[0]}, "
            f"end={total_esc}"
        )

    codes_6: list[int] | None = None
    if pack.escape_value_bits == 8:
        if total_esc != len(pack.escape_values):
            raise ValueError(
                f"block_escape_offsets boundary mismatch: start={pack.block_escape_offsets[0]}, "
                f"end={total_esc}, escape_len={len(pack.escape_values)}"
            )
    else:
        codes_6 = unpack_escape_codes_6bit(pack.escape_values, total_esc)

    out = [[0] * pack.cols for _ in range(pack.rows)]
    for r in range(pack.rows):
        row_out = out[r]
        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            esc_cursor = pack.block_escape_offsets[blk_idx]
            esc_end = pack.block_escape_offsets[blk_idx + 1]
            blk_byte_base = blk_idx * bytes_per_block
            c_base = kb * pack.k_group

            for w_idx in range(words_per_block):
                (word,) = struct.unpack_from("<I", pack.main_plane, blk_byte_base + w_idx * 4)
                for j in range(8):
                    nib = (word >> (4 * j)) & 0xF
                    c = c_base + w_idx * 8 + j
                    if c < pack.cols:
                        if nib == ESCAPE_SENTINEL_NIBBLE:
                            if esc_cursor >= esc_end:
                                raise ValueError(f"corrupt escape stream in block {blk_idx}")
                            if codes_6 is None:
                                raw = pack.escape_values[esc_cursor]
                                row_out[c] = raw - 256 if raw >= 128 else raw
                            else:
                                code = codes_6[esc_cursor]
                                if pack.logical_bits == 6:
                                    row_out[c] = code - 64 if code >= 32 else code
                                else:
                                    row_out[c] = ESCAPE_INT7_LUT6[code]
                            esc_cursor += 1
                        else:
                            row_out[c] = _decode_nibble(nib)
                    elif nib != 0:
                        raise ValueError(
                            f"non-zero K-tail padding nibble {nib:#x} in block {blk_idx} at col {c}"
                        )

            if esc_cursor != esc_end:
                raise ValueError(
                    f"block {blk_idx} escape stream mismatch: read {esc_cursor}, expected {esc_end}"
                )

    return out


def slice_escape_int6_blocks_n(
    pack: EscapeInt6BlockPack,
    row_start: int,
    row_end: int,
) -> EscapeInt6BlockPack:
    """Slice rows ``[row_start, row_end)`` without nibble unpacking (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    if new_rows == 0 or pack.cols == 0:
        return EscapeInt6BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            logical_bits=pack.logical_bits,
            main_plane=b"",
            escape_values=b"",
            block_escape_offsets=(0,),
            escape_value_bits=pack.escape_value_bits,
        )

    num_kb = pack.num_k_blocks
    bytes_per_block = (pack.k_group // 8) * 4
    b0 = row_start * num_kb
    b1 = row_end * num_kb

    main_slice = pack.main_plane[b0 * bytes_per_block : b1 * bytes_per_block]
    esc_start = pack.block_escape_offsets[b0]
    esc_end = pack.block_escape_offsets[b1]
    if pack.escape_value_bits == 8:
        esc_slice = pack.escape_values[esc_start:esc_end]
    else:
        full_codes = unpack_escape_codes_6bit(pack.escape_values, pack.block_escape_offsets[-1])
        esc_slice = pack_escape_codes_6bit(full_codes[esc_start:esc_end])
    rebased_offsets = tuple(off - esc_start for off in pack.block_escape_offsets[b0 : b1 + 1])

    return EscapeInt6BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        logical_bits=pack.logical_bits,
        main_plane=main_slice,
        escape_values=esc_slice,
        block_escape_offsets=rebased_offsets,
        escape_value_bits=pack.escape_value_bits,
    )


def slice_escape_int6_blocks_k(
    pack: EscapeInt6BlockPack,
    col_start: int,
    col_end: int,
) -> EscapeInt6BlockPack:
    """Slice ``k_group``-aligned columns ``[col_start, col_end)`` without nibble unpacking."""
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
        return EscapeInt6BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            logical_bits=pack.logical_bits,
            main_plane=b"",
            escape_values=b"",
            block_escape_offsets=(0,),
            escape_value_bits=pack.escape_value_bits,
        )

    num_kb = pack.num_k_blocks
    bytes_per_block = (pack.k_group // 8) * 4
    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    slice_kb = kb1 - kb0

    new_main = bytearray(pack.rows * slice_kb * bytes_per_block)
    new_escapes_8 = bytearray()
    new_codes_6: list[int] = []
    full_codes_6 = (
        unpack_escape_codes_6bit(pack.escape_values, pack.block_escape_offsets[-1])
        if pack.escape_value_bits == 6
        else None
    )
    new_offsets: list[int] = [0]

    for r in range(pack.rows):
        b_start = r * num_kb + kb0
        b_end = r * num_kb + kb1
        dst_byte_start = r * slice_kb * bytes_per_block
        dst_byte_end = (r + 1) * slice_kb * bytes_per_block
        new_main[dst_byte_start:dst_byte_end] = pack.main_plane[
            b_start * bytes_per_block : b_end * bytes_per_block
        ]

        row_esc_start = pack.block_escape_offsets[b_start]
        row_esc_end = pack.block_escape_offsets[b_end]
        if full_codes_6 is None:
            base_cursor = len(new_escapes_8)
            new_escapes_8.extend(pack.escape_values[row_esc_start:row_esc_end])
        else:
            base_cursor = len(new_codes_6)
            new_codes_6.extend(full_codes_6[row_esc_start:row_esc_end])
        for b in range(b_start + 1, b_end + 1):
            new_offsets.append(base_cursor + (pack.block_escape_offsets[b] - row_esc_start))

    esc_bytes = (
        bytes(new_escapes_8) if full_codes_6 is None else pack_escape_codes_6bit(new_codes_6)
    )

    return EscapeInt6BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        logical_bits=pack.logical_bits,
        main_plane=bytes(new_main),
        escape_values=esc_bytes,
        block_escape_offsets=tuple(new_offsets),
        escape_value_bits=pack.escape_value_bits,
    )
