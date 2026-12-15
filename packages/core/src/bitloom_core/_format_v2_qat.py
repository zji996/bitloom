"""Format v2 ``qat_mxfp4_v2`` UE8M0 scale-dictionary pure-Python reference codec."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core._format_v2_common import (
    UE8M0_V2_DICT_SIZE,
    UE8M0_V2_ESCAPE_CODE,
    pack_fixed_bits_le,
    packed_bits_byte_len,
    unpack_fixed_bits_le,
)
from bitloom_core.mxfp4 import (
    MXFP4_GROUP_SIZE,
    e2m1_ue8m0_to_bf16_bits,
    pack_mxfp4_matrix,
)

# ---------------------------------------------------------------------------
# 4. qat_mxfp4_v2 (G1-F scale-only GO: fixed E2M1 + UE8M0 Top-7 3-bit dict)
# ---------------------------------------------------------------------------


def top7_ue8m0_from_counts(counts: Sequence[int]) -> tuple[int, ...]:
    """Select Top-7 distinct 8-bit UE8M0 scale values sorted by ``(-count[s], s)``."""
    if len(counts) != 256:
        raise ValueError(f"counts must have length 256, got {len(counts)}")
    ordered = sorted(range(256), key=lambda s: (-int(counts[s]), s))
    return tuple(ordered[:UE8M0_V2_DICT_SIZE])


@dataclass(frozen=True)
class QatMxfp4V2MatrixPack:
    """Bit-exact Format v2 representation of an ``[N, K]`` OCP MXFP4 matrix.

    - ``qweight``: untouched fixed-length 4-bit E2M1 LE ``uint32 [N, K // 8]`` (100% identical to
      v1 ``Mxfp4MatrixPack.qweight``; strictly preserves all 16 E2M1 symbols including ``-0.0``).
    - ``ue8m0_scale_dict``: ``uint8 [7]`` matrix-level Top-7 distinct UE8M0 bytes.
    - ``ue8m0_scale_indices``: ``uint8 [N, ceil((K // 32) * 3 / 8)]`` row-major packed 3-bit codes
      (``0..6 -> ue8m0_scale_dict[code]``, ``7 -> Raw8`` in ``ue8m0_scale_escapes``).
    - ``ue8m0_scale_escapes``: ``uint8 [E_s]`` raw 8-bit UE8M0 escapes (0 bytes when Top-7 covers
      100%, as measured on real Qwen4 weights).
    - ``ue8m0_scale_escape_offsets``: per-row ``uint32 [N + 1]`` cumulative escape counts when
      ``E_s > 0``, or empty ``()`` (0 bytes) when ``E_s == 0``.
    """

    rows: int
    cols: int
    qweight: bytes
    ue8m0_scale_dict: bytes
    ue8m0_scale_indices: bytes
    ue8m0_scale_escapes: bytes
    ue8m0_scale_escape_offsets: tuple[int, ...]

    @property
    def words_per_row(self) -> int:
        return self.cols // 8

    @property
    def groups_per_row(self) -> int:
        return self.cols // MXFP4_GROUP_SIZE

    @property
    def scale_index_bytes_per_row(self) -> int:
        return packed_bits_byte_len(self.groups_per_row, 3)

    @property
    def num_elements(self) -> int:
        return self.rows * self.cols

    @property
    def num_scale_groups(self) -> int:
        return self.rows * self.groups_per_row

    @property
    def num_scale_escapes(self) -> int:
        return len(self.ue8m0_scale_escapes)

    @property
    def top7_scale_coverage(self) -> float:
        if self.num_scale_groups == 0:
            return 0.0
        return 1.0 - (self.num_scale_escapes / self.num_scale_groups)

    @property
    def total_bytes(self) -> int:
        return (
            len(self.qweight)
            + len(self.ue8m0_scale_dict)
            + len(self.ue8m0_scale_indices)
            + len(self.ue8m0_scale_escapes)
            + len(self.ue8m0_scale_escape_offsets) * 4
        )

    def effective_bpw(self) -> float:
        """Compute physical bpw (~4.0938 bpw at 0 scale escapes vs 4.2500 bpw in v1)."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements


def pack_qat_mxfp4_v2_matrix(
    nibbles: Sequence[Sequence[int]],
    ue8m0_scales: Sequence[Sequence[int]],
    *,
    canonicalize_neg_zero: bool = False,
) -> QatMxfp4V2MatrixPack:
    """Pack ``[N, K]`` E2M1 nibbles + ``[N, K // 32]`` UE8M0 scales into v2 pack."""
    v1_pack = pack_mxfp4_matrix(
        nibbles,
        ue8m0_scales,
        canonicalize_neg_zero=canonicalize_neg_zero,
    )
    rows = v1_pack.rows
    cols = v1_pack.cols
    if rows == 0 or cols == 0:
        return QatMxfp4V2MatrixPack(
            rows=rows,
            cols=cols,
            qweight=b"",
            ue8m0_scale_dict=bytes(range(UE8M0_V2_DICT_SIZE)),
            ue8m0_scale_indices=b"",
            ue8m0_scale_escapes=b"",
            ue8m0_scale_escape_offsets=(),
        )

    groups_per_row = cols // MXFP4_GROUP_SIZE
    counts = [0] * 256
    for sc in v1_pack.ue8m0_scales:
        counts[sc] += 1
    scale_dict = top7_ue8m0_from_counts(counts)
    dict_map = {val: idx for idx, val in enumerate(scale_dict)}

    indices_buf = bytearray()
    escapes_buf = bytearray()
    row_offsets: list[int] = [0]

    for r in range(rows):
        sc_base = r * groups_per_row
        row_codes: list[int] = []
        for g in range(groups_per_row):
            sc = v1_pack.ue8m0_scales[sc_base + g]
            idx = dict_map.get(sc)
            if idx is not None:
                row_codes.append(idx)
            else:
                row_codes.append(UE8M0_V2_ESCAPE_CODE)
                escapes_buf.append(sc)
        indices_buf.extend(pack_fixed_bits_le(row_codes, 3))
        row_offsets.append(len(escapes_buf))

    return QatMxfp4V2MatrixPack(
        rows=rows,
        cols=cols,
        qweight=v1_pack.qweight,
        ue8m0_scale_dict=bytes(scale_dict),
        ue8m0_scale_indices=bytes(indices_buf),
        ue8m0_scale_escapes=bytes(escapes_buf),
        ue8m0_scale_escape_offsets=tuple(row_offsets) if escapes_buf else (),
    )


def _validate_qat_mxfp4_v2_escape_offsets(pack: QatMxfp4V2MatrixPack) -> bool:
    """Validate ``ue8m0_scale_escape_offsets`` shape, bounds, and per-row monotonicity."""
    num_esc = len(pack.ue8m0_scale_escapes)
    if num_esc == 0:
        if pack.ue8m0_scale_escape_offsets != ():
            raise ValueError(
                "ue8m0_scale_escape_offsets must be empty () when ue8m0_scale_escapes is empty"
            )
        return False
    offsets = pack.ue8m0_scale_escape_offsets
    if len(offsets) != pack.rows + 1:
        raise ValueError(
            f"ue8m0_scale_escape_offsets length mismatch: expected {pack.rows + 1}, "
            f"got {len(offsets)}"
        )
    if offsets[0] != 0 or offsets[-1] != num_esc:
        raise ValueError(
            f"ue8m0_scale_escape_offsets boundary mismatch: "
            f"start={offsets[0]}, end={offsets[-1]}, len(escapes)={num_esc}"
        )
    for r in range(pack.rows):
        e0 = offsets[r]
        e1 = offsets[r + 1]
        if not (0 <= e0 <= e1 <= num_esc):
            raise ValueError(
                f"ue8m0_scale_escape_offsets invalid/non-monotonic at row {r}: "
                f"e0={e0}, e1={e1}, len(escapes)={num_esc}"
            )
    return True


def unpack_qat_mxfp4_v2_matrix(
    pack: QatMxfp4V2MatrixPack,
) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack ``QatMxfp4V2MatrixPack`` back into exact ``(nibbles, ue8m0_scales)`` (0-ULP)."""
    if pack.cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires cols % {MXFP4_GROUP_SIZE} == 0, got {pack.cols}")
    if len(pack.ue8m0_scale_dict) != UE8M0_V2_DICT_SIZE:
        raise ValueError(
            f"ue8m0_scale_dict length mismatch: expected {UE8M0_V2_DICT_SIZE}, "
            f"got {len(pack.ue8m0_scale_dict)}"
        )

    if pack.rows == 0 or pack.cols == 0:
        if (
            pack.qweight != b""
            or pack.ue8m0_scale_indices != b""
            or pack.ue8m0_scale_escapes != b""
            or pack.ue8m0_scale_escape_offsets != ()
        ):
            raise ValueError("empty QatMxfp4V2MatrixPack must have empty payload/escape buffers")
        return ([[] for _ in range(pack.rows)], [[] for _ in range(pack.rows)])

    words_per_row = pack.cols // 8
    groups_per_row = pack.cols // MXFP4_GROUP_SIZE
    row_idx_bytes = packed_bits_byte_len(groups_per_row, 3)

    expected_qw_bytes = pack.rows * words_per_row * 4
    expected_idx_bytes = pack.rows * row_idx_bytes
    if len(pack.qweight) != expected_qw_bytes:
        raise ValueError(
            f"qweight byte length mismatch: expected {expected_qw_bytes}, got {len(pack.qweight)}"
        )
    if len(pack.ue8m0_scale_indices) != expected_idx_bytes:
        raise ValueError(
            f"ue8m0_scale_indices byte length mismatch: expected {expected_idx_bytes}, "
            f"got {len(pack.ue8m0_scale_indices)}"
        )

    has_escapes = _validate_qat_mxfp4_v2_escape_offsets(pack)

    nibbles_out = [[0] * pack.cols for _ in range(pack.rows)]
    scales_out = [[0] * groups_per_row for _ in range(pack.rows)]

    for r in range(pack.rows):
        nrow = nibbles_out[r]
        srow = scales_out[r]

        # Decode untouched fixed-length 4-bit E2M1 qweight words.
        row_byte_base = r * words_per_row * 4
        for w_idx in range(words_per_row):
            (word,) = struct.unpack_from("<I", pack.qweight, row_byte_base + w_idx * 4)
            c_base = w_idx * 8
            for j in range(8):
                nrow[c_base + j] = (word >> (4 * j)) & 0xF

        # Decode 3-bit UE8M0 scale indices + optional Raw8 escapes.
        idx_start = r * row_idx_bytes
        row_codes = unpack_fixed_bits_le(
            pack.ue8m0_scale_indices[idx_start : idx_start + row_idx_bytes],
            groups_per_row,
            3,
        )
        esc_cursor = pack.ue8m0_scale_escape_offsets[r] if has_escapes else 0
        esc_end = pack.ue8m0_scale_escape_offsets[r + 1] if has_escapes else 0

        for g, code in enumerate(row_codes):
            if code == UE8M0_V2_ESCAPE_CODE:
                if esc_cursor >= esc_end:
                    raise ValueError(f"corrupt ue8m0_scale_escapes stream in row {r}")
                srow[g] = pack.ue8m0_scale_escapes[esc_cursor]
                esc_cursor += 1
            else:
                srow[g] = pack.ue8m0_scale_dict[code]

        if esc_cursor != esc_end:
            raise ValueError(
                f"row {r} ue8m0_scale_escapes mismatch: read {esc_cursor}, expected {esc_end}"
            )

    return nibbles_out, scales_out


def dequantize_qat_mxfp4_v2_to_bf16_bits(pack: QatMxfp4V2MatrixPack) -> list[list[int]]:
    """Decode ``QatMxfp4V2MatrixPack`` to exact ``uint16`` BF16 bits (0-ULP vs v1)."""
    nibbles, scales = unpack_qat_mxfp4_v2_matrix(pack)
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


def slice_qat_mxfp4_v2_n(
    pack: QatMxfp4V2MatrixPack,
    row_start: int,
    row_end: int,
) -> QatMxfp4V2MatrixPack:
    """Slice rows ``[row_start, row_end)`` without decoding (Column-Parallel TP helper)."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(
            f"invalid row slice [{row_start}, {row_end}) for pack with {pack.rows} rows"
        )
    new_rows = row_end - row_start
    if new_rows == 0 or pack.cols == 0:
        return QatMxfp4V2MatrixPack(
            rows=new_rows,
            cols=pack.cols,
            qweight=b"",
            ue8m0_scale_dict=pack.ue8m0_scale_dict,
            ue8m0_scale_indices=b"",
            ue8m0_scale_escapes=b"",
            ue8m0_scale_escape_offsets=(),
        )

    has_escapes = _validate_qat_mxfp4_v2_escape_offsets(pack)
    qw_row_bytes = (pack.cols // 8) * 4
    idx_row_bytes = pack.scale_index_bytes_per_row
    new_qw = pack.qweight[row_start * qw_row_bytes : row_end * qw_row_bytes]
    new_idx = pack.ue8m0_scale_indices[row_start * idx_row_bytes : row_end * idx_row_bytes]

    if not has_escapes:
        new_esc = b""
        new_off: tuple[int, ...] = ()
    else:
        e0 = pack.ue8m0_scale_escape_offsets[row_start]
        e1 = pack.ue8m0_scale_escape_offsets[row_end]
        new_esc = pack.ue8m0_scale_escapes[e0:e1]
        new_off = (
            tuple(off - e0 for off in pack.ue8m0_scale_escape_offsets[row_start : row_end + 1])
            if new_esc
            else ()
        )

    return QatMxfp4V2MatrixPack(
        rows=new_rows,
        cols=pack.cols,
        qweight=new_qw,
        ue8m0_scale_dict=pack.ue8m0_scale_dict,
        ue8m0_scale_indices=new_idx,
        ue8m0_scale_escapes=new_esc,
        ue8m0_scale_escape_offsets=new_off,
    )


def slice_qat_mxfp4_v2_k(
    pack: QatMxfp4V2MatrixPack,
    col_start: int,
    col_end: int,
) -> QatMxfp4V2MatrixPack:
    """Slice ``group_32``-aligned columns ``[col_start, col_end)`` (Row-Parallel TP helper)."""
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
        return QatMxfp4V2MatrixPack(
            rows=pack.rows,
            cols=new_cols,
            qweight=b"",
            ue8m0_scale_dict=pack.ue8m0_scale_dict,
            ue8m0_scale_indices=b"",
            ue8m0_scale_escapes=b"",
            ue8m0_scale_escape_offsets=(),
        )

    old_qw_stride = (pack.cols // 8) * 4
    new_qw_stride = (new_cols // 8) * 4
    qw_c0 = (col_start // 8) * 4
    qw_c1 = (col_end // 8) * 4

    old_groups = pack.cols // MXFP4_GROUP_SIZE
    old_idx_stride = packed_bits_byte_len(old_groups, 3)
    g0 = col_start // MXFP4_GROUP_SIZE
    g1 = col_end // MXFP4_GROUP_SIZE
    new_groups = g1 - g0
    byte_aligned_k = (g0 % 8 == 0) and (new_groups % 8 == 0)
    idx_b0 = (g0 // 8) * 3
    idx_b1 = (g1 // 8) * 3
    has_escapes = _validate_qat_mxfp4_v2_escape_offsets(pack)

    new_qw = bytearray(pack.rows * new_qw_stride)
    new_idx = bytearray()
    new_esc = bytearray()
    new_off_list: list[int] = [0]

    for r in range(pack.rows):
        new_qw[r * new_qw_stride : (r + 1) * new_qw_stride] = pack.qweight[
            r * old_qw_stride + qw_c0 : r * old_qw_stride + qw_c1
        ]
        row_idx_bytes = pack.ue8m0_scale_indices[r * old_idx_stride : (r + 1) * old_idx_stride]
        if byte_aligned_k and not has_escapes:
            # Fast zero-unpack path (covers 100% of aligned LLM TP K-slices with 0 scale escapes).
            new_idx.extend(row_idx_bytes[idx_b0:idx_b1])
        else:
            row_codes = unpack_fixed_bits_le(row_idx_bytes, old_groups, 3)
            sub_codes = row_codes[g0:g1]
            if byte_aligned_k:
                new_idx.extend(row_idx_bytes[idx_b0:idx_b1])
            else:
                new_idx.extend(pack_fixed_bits_le(sub_codes, 3))
            if has_escapes:
                esc_before = sum(1 for c in row_codes[:g0] if c == UE8M0_V2_ESCAPE_CODE)
                esc_in_slice = sum(1 for c in sub_codes if c == UE8M0_V2_ESCAPE_CODE)
                row_esc_base = pack.ue8m0_scale_escape_offsets[r] + esc_before
                row_esc_end = pack.ue8m0_scale_escape_offsets[r + 1]
                if row_esc_base + esc_in_slice > row_esc_end:
                    raise ValueError(f"corrupt ue8m0_scale_escapes stream in row {r}")
                new_esc.extend(pack.ue8m0_scale_escapes[row_esc_base : row_esc_base + esc_in_slice])
        new_off_list.append(len(new_esc))

    return QatMxfp4V2MatrixPack(
        rows=pack.rows,
        cols=new_cols,
        qweight=bytes(new_qw),
        ue8m0_scale_dict=pack.ue8m0_scale_dict,
        ue8m0_scale_indices=bytes(new_idx),
        ue8m0_scale_escapes=bytes(new_esc),
        ue8m0_scale_escape_offsets=tuple(new_off_list) if new_esc else (),
    )
