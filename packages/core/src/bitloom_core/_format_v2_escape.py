"""Format v2 ``escape_int7_v2`` pure-Python reference codec and validation."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core._format_v2_common import (
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_PAGE_BLOCKS,
    TAIL_MODE_4BIT,
    TAIL_MODE_5BIT,
    TAIL_MODE_6BIT,
    TAIL_MODE_TO_BITS,
    HierarchicalOffsets,
    _validate_varstream_buffer,
    pack_fixed_bits_le,
    pad_varstream_bytes,
    unpack_fixed_bits_le,
)
from bitloom_core.bitpack import (
    ESCAPE_INT7_MAG_TO_POS_IDX,
    ESCAPE_SENTINEL_NIBBLE,
)
from bitloom_core.schema import VALID_K_GROUPS

# ---------------------------------------------------------------------------
# 3. escape_int7_v2 (G1-D GO + G1-E GO + W064 LUT-free isomorphism)
# ---------------------------------------------------------------------------


def encode_escape_int7_v2_tail_code(signed_val: int) -> tuple[int, int]:
    """Encode an escaped ``int7`` value in ``[-120..-8] U [8..120]`` into ``(code, min_mode)``.

    Format v2 uses LSB-sign magnitude layout ``code = (j << 1) | neg`` where ``neg in {0, 1}`` and
    ``j in [0..31]`` indexes the FP8-E4M3-exact quasi-logarithmic grid ``[8..120]``:
    - ``min_mode = 0`` (4-bit): ``j in [0..7]``  -> magnitudes ``8..15``   (``code in [0..15]``)
    - ``min_mode = 1`` (5-bit): ``j in [0..15]`` -> magnitudes ``8..30``   (``code in [0..31]``)
    - ``min_mode = 2`` (6-bit): ``j in [0..31]`` -> magnitudes ``8..120``  (``code in [0..63]``)
    """
    if 8 <= signed_val <= 120:
        neg = 0
        j = ESCAPE_INT7_MAG_TO_POS_IDX[signed_val]
    elif -120 <= signed_val <= -8:
        neg = 1
        j = ESCAPE_INT7_MAG_TO_POS_IDX[-signed_val]
    else:
        raise ValueError(
            f"escape_int7_v2 tail value must be in [-120..-8] U [8..120], got {signed_val}"
        )
    code = (j << 1) | neg
    if j < 8:
        min_mode = TAIL_MODE_4BIT
    elif j < 16:
        min_mode = TAIL_MODE_5BIT
    else:
        min_mode = TAIL_MODE_6BIT
    return code, min_mode


def decode_escape_int7_v2_tail_to_bf16_u16(code: int) -> int:
    """LUT-free, width-agnostic arithmetic decode of a v2 4/5/6-bit tail code to exact BF16 u16."""
    if not (0 <= code <= 63):
        raise ValueError(f"v2 tail code out of range [0, 63]: {code}")
    neg = code & 1
    j = code >> 1
    return (neg << 15) | (0x4100 + (j << 4))


def decode_escape_int7_v2_tail_to_fp8_u8(code: int) -> int:
    """LUT-free, width-agnostic arithmetic decode of a v2 4/5/6-bit tail code to exact FP8 E4M3."""
    if not (0 <= code <= 63):
        raise ValueError(f"v2 tail code out of range [0, 63]: {code}")
    neg = code & 1
    j = code >> 1
    return (neg << 7) | (0x50 + j)


def decode_escape_int7_v2_tail_to_int(code: int) -> int:
    """LUT-free pure-integer decode of a v2 4/5/6-bit tail code to signed int in [-120, 120]."""
    if not (0 <= code <= 63):
        raise ValueError(f"v2 tail code out of range [0, 63]: {code}")
    neg = code & 1
    j = code >> 1
    group = j >> 3
    mag = (8 + (j & 7)) << group
    return -mag if neg else mag


def v1_esc6_code_to_v2_tail_code(u: int) -> int:
    """Bijectively map v1 6-bit ``esc6`` code ``u in [0..63]`` to v2 LSB-sign ``(j << 1) | neg``."""
    if not (0 <= u <= 63):
        raise ValueError(f"v1 esc6 code out of range [0, 63]: {u}")
    neg = (u >> 5) ^ 1
    j = (u & 31) ^ ((-neg) & 31)
    return (j << 1) | neg


def v2_tail_code_to_v1_esc6_code(code: int) -> int:
    """Bijectively map a v2 tail code ``code in [0..63]`` back to v1 6-bit ``esc6`` index."""
    if not (0 <= code <= 63):
        raise ValueError(f"v2 tail code out of range [0, 63]: {code}")
    neg = code & 1
    j = code >> 1
    return (31 - j) if neg else (32 + j)


def decode_v1_esc6_to_bf16_u16(u: int) -> int:
    """W064 LUT-free arithmetic BF16 decode directly from v1 6-bit ``esc6`` code ``u``."""
    return decode_escape_int7_v2_tail_to_bf16_u16(v1_esc6_code_to_v2_tail_code(u))


def decode_v1_esc6_to_fp8_u8(u: int) -> int:
    """W064 LUT-free arithmetic FP8-E4M3 decode directly from v1 6-bit ``esc6`` index ``u``."""
    return decode_escape_int7_v2_tail_to_fp8_u8(v1_esc6_code_to_v2_tail_code(u))


def _count_main_plane_escapes(main_plane: bytes) -> int:
    """Count exact 0x8 escape sentinel nibbles in a packed LE uint32 main_plane via SWAR."""
    total = 0
    for (w,) in struct.iter_unpack("<I", main_plane):
        mask = w & ~(w << 1) & ~(w << 2) & ~(w << 3) & 0x88888888
        total += mask.bit_count()
    return total


def _validate_escape_v2_offsets(offsets: HierarchicalOffsets, expected_blocks: int) -> None:
    """Validate that ``escape_int7_v2`` offsets use fused 64-block/page + 14-bit local layout."""
    if offsets.page_blocks != ESCAPE_V2_PAGE_BLOCKS:
        raise ValueError(
            f"escape_int7_v2 requires page_blocks={ESCAPE_V2_PAGE_BLOCKS}, "
            f"got {offsets.page_blocks}"
        )
    if offsets.local_offset_mask != ESCAPE_V2_LOCAL_MASK:
        raise ValueError(
            f"escape_int7_v2 requires local_offset_mask={ESCAPE_V2_LOCAL_MASK:#x}, "
            f"got {offsets.local_offset_mask:#x}"
        )
    if offsets.num_blocks != expected_blocks:
        raise ValueError(
            f"block_offsets num_blocks mismatch: expected {expected_blocks}, "
            f"got {offsets.num_blocks}"
        )


@dataclass(frozen=True)
class EscapeInt7V2BlockPack:
    """Bit-exact Format v2 representation of a 2D ``escape_int7`` weight matrix.

    Physical layout:
    - ``main_plane``: LE ``uint32 [N, kb, k_group // 8]`` (identical to v1; ``[-7..+7]`` + ``0x8``).
    - ``escape_values``: per-block byte-aligned adaptive 4/5/6-bit tail stream with LSB-sign
      ``code = (j << 1) | neg``, zero-padded to ``pad4(L) = ((L + 3) // 4 + 1) * 4`` bytes (P0-A).
      Block ``b`` occupies ``escape_values[off(b) : off(b + 1)]``.
    - ``block_offsets``: fused ``HierarchicalOffsets`` (``page_blocks = 64``,
      ``local_offset_mask = 0x3FFF``) storing ``uint32`` page bases + ``uint16`` entries
      ``(mode << 14) | local_byte_offset`` (``mode in {0:4b, 1:5b, 2:6b}`` for ``b < B``;
      ``mode = 0`` forced on tail sentinel ``b == B``; max local offset ``63 * 192 = 12,096 <
      16,384``). Eliminates any separate ``block_tail_modes`` tensor.
    """

    rows: int
    cols: int
    k_group: int
    main_plane: bytes
    escape_values: bytes
    block_offsets: HierarchicalOffsets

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
        return _count_main_plane_escapes(self.main_plane)

    @property
    def escape_rate(self) -> float:
        return self.num_escapes / self.num_elements if self.num_elements else 0.0

    def mode_histogram(self) -> tuple[int, int, int]:
        """Return ``(count_4bit, count_5bit, count_6bit)`` from embedded offset mode bits."""
        _validate_escape_v2_offsets(self.block_offsets, self.num_blocks)
        modes = self.block_offsets.block_modes()
        c4 = sum(1 for m in modes if m == TAIL_MODE_4BIT)
        c5 = sum(1 for m in modes if m == TAIL_MODE_5BIT)
        c6 = sum(1 for m in modes if m == TAIL_MODE_6BIT)
        return c4, c5, c6

    def total_bytes(self, *, scale_bytes_per_row: int = 4) -> int:
        return (
            len(self.main_plane)
            + len(self.escape_values)
            + self.block_offsets.total_bytes
            + self.rows * scale_bytes_per_row
        )

    def effective_bpw(self, *, scale_bits_per_row: int = 32) -> float:
        """Compute physical bpw including main, adaptive tails, fused offsets+modes, and scale."""
        if self.num_elements == 0:
            return 0.0
        payload_bits = (
            len(self.main_plane) + len(self.escape_values) + self.block_offsets.total_bytes
        ) * 8
        scale_bits = self.rows * scale_bits_per_row
        return (payload_bits + scale_bits) / self.num_elements


def pack_escape_int7_v2_matrix(
    matrix: Sequence[Sequence[int]],
    *,
    k_group: int = 256,
) -> EscapeInt7V2BlockPack:
    """Pack a 2D signed integer matrix (``[-120, 120]``) into ``EscapeInt7V2BlockPack``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if any(len(row) != cols for row in matrix):
        raise ValueError("matrix must be rectangular")

    if rows == 0 or cols == 0:
        return EscapeInt7V2BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            main_plane=b"",
            escape_values=b"",
            block_offsets=HierarchicalOffsets.empty(
                page_blocks=ESCAPE_V2_PAGE_BLOCKS,
                local_offset_mask=ESCAPE_V2_LOCAL_MASK,
            ),
        )

    num_k_blocks = (cols + k_group - 1) // k_group
    words_per_block = k_group // 8
    bytes_per_block = words_per_block * 4

    packed_main = bytearray(rows * num_k_blocks * bytes_per_block)
    esc_stream = bytearray()
    blk_modes: list[int] = []
    blk_byte_counts: list[int] = []

    for r in range(rows):
        row = matrix[r]
        for kb in range(num_k_blocks):
            c_base = kb * k_group
            blk_byte_base = (r * num_k_blocks + kb) * bytes_per_block
            blk_codes: list[int] = []
            blk_mode = TAIL_MODE_4BIT

            for w_idx in range(words_per_block):
                word = 0
                for j in range(8):
                    c = c_base + w_idx * 8 + j
                    if c < cols:
                        v = int(row[c])
                        if not (-120 <= v <= 120):
                            raise ValueError(
                                f"value {v} at ({r}, {c}) exceeds escape_int7_v2 range [-120, 120]"
                            )
                        if -7 <= v <= 7:
                            nib = v & 0xF
                        else:
                            nib = ESCAPE_SENTINEL_NIBBLE
                            code, req_mode = encode_escape_int7_v2_tail_code(v)
                            blk_codes.append(code)
                            if req_mode > blk_mode:
                                blk_mode = req_mode
                    else:
                        nib = 0
                    word |= nib << (4 * j)
                struct.pack_into("<I", packed_main, blk_byte_base + w_idx * 4, word)

            bit_width = TAIL_MODE_TO_BITS[blk_mode]
            blk_bytes = pack_fixed_bits_le(blk_codes, bit_width)
            esc_stream.extend(blk_bytes)
            blk_modes.append(blk_mode)
            blk_byte_counts.append(len(blk_bytes))

    return EscapeInt7V2BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        main_plane=bytes(packed_main),
        escape_values=pad_varstream_bytes(esc_stream),
        block_offsets=HierarchicalOffsets.from_block_counts(
            blk_byte_counts,
            page_blocks=ESCAPE_V2_PAGE_BLOCKS,
            block_modes=blk_modes,
        ),
    )


def unpack_escape_int7_v2_matrix(pack: EscapeInt7V2BlockPack) -> list[list[int]]:
    """Unpack an ``EscapeInt7V2BlockPack`` back to exact 2D signed integers via LUT-free decode."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    if pack.rows == 0 or pack.cols == 0:
        if pack.main_plane != b"" or pack.escape_values != b"":
            raise ValueError("empty EscapeInt7V2BlockPack must have empty plane/escape bytes")
        _validate_escape_v2_offsets(pack.block_offsets, 0)
        return [[] for _ in range(pack.rows)]

    num_k_blocks = (pack.cols + pack.k_group - 1) // pack.k_group
    words_per_block = pack.k_group // 8
    bytes_per_block = words_per_block * 4
    num_blocks = pack.rows * num_k_blocks
    expected_main_bytes = num_blocks * bytes_per_block

    if len(pack.main_plane) != expected_main_bytes:
        raise ValueError(
            f"main_plane byte length mismatch: expected {expected_main_bytes}, "
            f"got {len(pack.main_plane)}"
        )
    _validate_escape_v2_offsets(pack.block_offsets, num_blocks)
    _validate_varstream_buffer(
        pack.escape_values, pack.block_offsets.total_count, name="escape_values"
    )

    out = [[0] * pack.cols for _ in range(pack.rows)]

    for r in range(pack.rows):
        row_out = out[r]
        for kb in range(num_k_blocks):
            blk_idx = r * num_k_blocks + kb
            blk_byte_base = blk_idx * bytes_per_block
            c_base = kb * pack.k_group

            esc_positions: list[int] = []
            for w_idx in range(words_per_block):
                (word,) = struct.unpack_from("<I", pack.main_plane, blk_byte_base + w_idx * 4)
                for j in range(8):
                    nib = (word >> (4 * j)) & 0xF
                    c = c_base + w_idx * 8 + j
                    if c < pack.cols:
                        if nib == ESCAPE_SENTINEL_NIBBLE:
                            esc_positions.append(c)
                        else:
                            row_out[c] = nib - 16 if nib >= 8 else nib
                    elif nib != 0:
                        raise ValueError(
                            f"non-zero K-tail padding nibble {nib:#x} in block {blk_idx} at col {c}"
                        )

            bit_width = TAIL_MODE_TO_BITS[pack.block_offsets.mode_at(blk_idx)]
            b0, b1 = pack.block_offsets.block_range(blk_idx)
            tail_codes = unpack_fixed_bits_le(
                pack.escape_values[b0:b1], len(esc_positions), bit_width
            )
            for c, code in zip(esc_positions, tail_codes, strict=True):
                row_out[c] = decode_escape_int7_v2_tail_to_int(code)

    return out


def slice_escape_int7_v2_blocks_n(
    pack: EscapeInt7V2BlockPack,
    row_start: int,
    row_end: int,
) -> EscapeInt7V2BlockPack:
    """Slice rows ``[row_start, row_end)`` with zero main/escape codeword unpacking (Col-TP)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    if new_rows == 0 or pack.cols == 0:
        return EscapeInt7V2BlockPack(
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            main_plane=b"",
            escape_values=b"",
            block_offsets=HierarchicalOffsets.empty(
                page_blocks=ESCAPE_V2_PAGE_BLOCKS,
                local_offset_mask=ESCAPE_V2_LOCAL_MASK,
            ),
        )

    num_kb = pack.num_k_blocks
    bytes_per_block = (pack.k_group // 8) * 4
    b0 = row_start * num_kb
    b1 = row_end * num_kb

    _validate_escape_v2_offsets(pack.block_offsets, pack.num_blocks)
    _validate_varstream_buffer(
        pack.escape_values, pack.block_offsets.total_count, name="escape_values"
    )
    new_offsets, esc_s, esc_e = pack.block_offsets.slice_contiguous(b0, b1)

    return EscapeInt7V2BlockPack(
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        main_plane=pack.main_plane[b0 * bytes_per_block : b1 * bytes_per_block],
        escape_values=pad_varstream_bytes(pack.escape_values[esc_s:esc_e]),
        block_offsets=new_offsets,
    )


def slice_escape_int7_v2_blocks_k(
    pack: EscapeInt7V2BlockPack,
    col_start: int,
    col_end: int,
) -> EscapeInt7V2BlockPack:
    """Slice ``k_group``-aligned columns ``[col_start, col_end)`` with zero codeword unpack."""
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
        return EscapeInt7V2BlockPack(
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            main_plane=b"",
            escape_values=b"",
            block_offsets=HierarchicalOffsets.empty(
                page_blocks=ESCAPE_V2_PAGE_BLOCKS,
                local_offset_mask=ESCAPE_V2_LOCAL_MASK,
            ),
        )

    num_kb = pack.num_k_blocks
    bytes_per_block = (pack.k_group // 8) * 4
    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    slice_kb = kb1 - kb0

    _validate_escape_v2_offsets(pack.block_offsets, pack.num_blocks)
    _validate_varstream_buffer(
        pack.escape_values, pack.block_offsets.total_count, name="escape_values"
    )
    new_offsets, row_ranges = pack.block_offsets.slice_strided_k(pack.rows, num_kb, kb0, kb1)

    new_main = bytearray(pack.rows * slice_kb * bytes_per_block)
    new_esc = bytearray()

    for r in range(pack.rows):
        b_start = r * num_kb + kb0
        b_end = r * num_kb + kb1
        new_main[r * slice_kb * bytes_per_block : (r + 1) * slice_kb * bytes_per_block] = (
            pack.main_plane[b_start * bytes_per_block : b_end * bytes_per_block]
        )
        esc_s, esc_e = row_ranges[r]
        new_esc.extend(pack.escape_values[esc_s:esc_e])

    return EscapeInt7V2BlockPack(
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        main_plane=bytes(new_main),
        escape_values=pad_varstream_bytes(new_esc),
        block_offsets=new_offsets,
    )
