"""Internal vectorized NumPy Format v2 ("0.2") bit-stream and hierarchical offset helpers."""

from __future__ import annotations

import numpy as np
from bitloom_core.format_v2 import (
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_MODE_SHIFT,
    HIERARCHICAL_LOCAL_MAX,
    HIERARCHICAL_PAGE_BLOCKS,
    TAIL_MODE_4BIT,
    TAIL_MODE_6BIT,
    UINT32_MAX,
    HierarchicalOffsets,
    packed_bits_byte_len,
    padded_varstream_byte_len,
)


def build_hierarchical_offsets_numpy(
    blk_counts: np.ndarray,
    *,
    page_blocks: int = HIERARCHICAL_PAGE_BLOCKS,
    blk_modes: np.ndarray | None = None,
) -> tuple[HierarchicalOffsets, np.ndarray, np.ndarray]:
    """Build ``(HierarchicalOffsets, page_bases_u32, local_u16)`` in vectorized NumPy.

    Matches ``bitloom_core.format_v2.HierarchicalOffsets.from_block_counts`` bit-for-bit,
    including P0-B ``< 2^32`` hard cap and sentinel ``mode == 0`` enforcement.
    """
    counts = np.asarray(blk_counts, dtype=np.int64).ravel()
    num_blocks = int(counts.size)
    if num_blocks > 0 and int(counts.min()) < 0:
        raise ValueError("block counts must be non-negative")

    if blk_modes is not None:
        modes = np.asarray(blk_modes, dtype=np.int64).ravel()
        if modes.size != num_blocks:
            raise ValueError(f"blk_modes length ({modes.size}) != blk_counts length ({num_blocks})")
        if num_blocks > 0:
            m_min = int(modes.min())
            m_max = int(modes.max())
            if m_min < TAIL_MODE_4BIT or m_max > TAIL_MODE_6BIT:
                raise ValueError(
                    f"invalid block tail mode range [{m_min}, {m_max}]; expected 0, 1, or 2"
                )
        local_mask = ESCAPE_V2_LOCAL_MASK
    else:
        modes = None
        local_mask = HIERARCHICAL_LOCAL_MAX

    cum = np.empty(num_blocks + 1, dtype=np.int64)
    cum[0] = 0
    if num_blocks > 0:
        np.cumsum(counts, out=cum[1:])

    total = int(cum[-1])
    if total > UINT32_MAX:
        raise ValueError(
            f"cumulative offset {total} exceeds uint32 hard limit < 2^32 bytes "
            f"(4 GiB); shard tensor along N or E"
        )

    page_starts = np.arange(0, num_blocks + 1, page_blocks, dtype=np.int64)
    page_bases_u32 = np.ascontiguousarray(cum[page_starts], dtype=np.uint32)

    entry_pages = np.arange(num_blocks + 1, dtype=np.int64) // page_blocks
    locals_i64 = cum - cum[entry_pages * page_blocks]
    if locals_i64.size > 0 and int(locals_i64.max()) > local_mask:
        raise ValueError(
            f"local offset {int(locals_i64.max())} exceeds local max {local_mask} ({local_mask:#x})"
        )

    local_u16 = np.ascontiguousarray(locals_i64, dtype=np.uint16)
    if modes is not None and num_blocks > 0:
        local_u16[:num_blocks] |= modes.astype(np.uint16) << np.uint16(ESCAPE_V2_MODE_SHIFT)
        # Tail sentinel local_u16[num_blocks] keeps high 2 bits == 0.

    offsets_obj = HierarchicalOffsets(
        num_blocks=num_blocks,
        page_bases=tuple(int(x) for x in page_bases_u32.tolist()),
        local_offsets=tuple(int(x) for x in local_u16.tolist()),
        page_blocks=page_blocks,
        local_offset_mask=local_mask,
    )
    return offsets_obj, page_bases_u32, local_u16


def offsets_to_flat_numpy(offsets: HierarchicalOffsets) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode ``HierarchicalOffsets`` into ``(flat_offsets_i64 [B+1], modes_u8 [B] | None)``."""
    num_blocks = offsets.num_blocks
    pb = np.asarray(offsets.page_bases, dtype=np.int64)
    loc_raw = np.asarray(offsets.local_offsets, dtype=np.uint16)
    mask = np.uint16(offsets.local_offset_mask)
    entry_pages = np.arange(num_blocks + 1, dtype=np.int64) // offsets.page_blocks
    flat = pb[entry_pages] + (loc_raw & mask).astype(np.int64)
    if offsets.has_embedded_modes:
        modes = (loc_raw[:num_blocks] >> np.uint16(ESCAPE_V2_MODE_SHIFT)).astype(np.uint8)
        return flat, modes
    return flat, None


def pack_varwidth_blocks_le_numpy(
    codes_flat: np.ndarray,
    blk_counts: np.ndarray,
    blk_widths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-block variable-width (3/4/5/6-bit) LSB-first codes + ``pad4`` zero guard.

    Returns ``(padded_bytes_u8, blk_byte_lens_i64)``.
    Byte-for-byte identical to concatenating ``pack_fixed_bits_le(blk_codes, w_b)`` and
    padding with ``pad_varstream_bytes`` (including P0-B ``< 2^32`` check).
    """
    codes_u8 = np.ascontiguousarray(codes_flat, dtype=np.uint8).ravel()
    counts = np.asarray(blk_counts, dtype=np.int64).ravel()
    widths = np.asarray(blk_widths, dtype=np.int64).ravel()
    num_blocks = int(counts.size)
    if widths.size != num_blocks:
        raise ValueError(f"blk_widths length ({widths.size}) != blk_counts length ({num_blocks})")

    blk_byte_lens = (counts * widths + 7) // 8
    logical_len = int(np.sum(blk_byte_lens))
    padded_len = padded_varstream_byte_len(logical_len)

    total_codes = int(codes_u8.size)
    if total_codes == 0:
        return np.zeros((padded_len,), dtype=np.uint8), blk_byte_lens

    blk_byte_starts = np.empty(num_blocks, dtype=np.int64)
    blk_byte_starts[0] = 0
    if num_blocks > 1:
        np.cumsum(blk_byte_lens[:-1], out=blk_byte_starts[1:])

    blk_code_starts = np.empty(num_blocks, dtype=np.int64)
    blk_code_starts[0] = 0
    if num_blocks > 1:
        np.cumsum(counts[:-1], out=blk_code_starts[1:])

    blk_id = np.repeat(np.arange(num_blocks, dtype=np.int64), counts)
    pos_in_blk = np.arange(total_codes, dtype=np.int64) - blk_code_starts[blk_id]
    w_el = widths[blk_id]

    bit_pos = (blk_byte_starts[blk_id] << 3) + pos_in_blk * w_el
    byte_idx = bit_pos >> 3
    bit_shift = (bit_pos & 7).astype(np.uint16)

    val_u16 = codes_u8.astype(np.uint16) << bit_shift
    lo = (val_u16 & np.uint16(0xFF)).astype(np.float64)
    hi = (val_u16 >> np.uint16(8)).astype(np.uint8)

    # All bit slices are strictly disjoint, so integer sum == bitwise OR (exact in float64 <= 255).
    acc = np.bincount(byte_idx, weights=lo, minlength=padded_len)
    hi_mask = hi != 0
    if bool(np.any(hi_mask)):
        acc += np.bincount(
            byte_idx[hi_mask] + 1,
            weights=hi[hi_mask].astype(np.float64),
            minlength=padded_len,
        )
    return np.ascontiguousarray(acc.astype(np.uint8)), blk_byte_lens


def unpack_varwidth_blocks_le_numpy(
    buf: bytes | np.ndarray,
    blk_counts: np.ndarray,
    blk_widths: np.ndarray,
    blk_byte_starts: np.ndarray,
    blk_byte_lens: np.ndarray,
    logical_len: int,
    *,
    name: str = "varstream",
) -> np.ndarray:
    """Unpack per-block variable-width (3/4/5/6-bit) LSB-first codes with strict validation."""
    raw_u8 = (
        np.frombuffer(buf, dtype=np.uint8)
        if isinstance(buf, (bytes, bytearray, memoryview))
        else np.ascontiguousarray(buf, dtype=np.uint8).ravel()
    )
    expected_padded = padded_varstream_byte_len(logical_len)
    if int(raw_u8.size) != expected_padded:
        raise ValueError(
            f"{name} physical byte length ({raw_u8.size}) != "
            f"padded_varstream_byte_len(total_count={logical_len}) ({expected_padded})"
        )
    if bool(np.any(raw_u8[logical_len:] != 0)):
        raise ValueError(
            f"non-zero trailing guard bytes in {name} past logical length {logical_len}"
        )

    counts = np.asarray(blk_counts, dtype=np.int64).ravel()
    widths = np.asarray(blk_widths, dtype=np.int64).ravel()
    starts = np.asarray(blk_byte_starts, dtype=np.int64).ravel()
    lens = np.asarray(blk_byte_lens, dtype=np.int64).ravel()
    num_blocks = int(counts.size)

    expected_lens = (counts * widths + 7) // 8
    if not np.array_equal(lens, expected_lens):
        raise ValueError(f"{name} block byte lengths do not match block element counts and widths")

    # Validate zero trailing padding bits on each block's final byte.
    rem_bits = (counts * widths) & 7
    has_rem = rem_bits > 0
    if bool(np.any(has_rem)):
        last_bytes = raw_u8[starts[has_rem] + lens[has_rem] - 1]
        if bool(np.any((last_bytes >> rem_bits[has_rem].astype(np.uint8)) != 0)):
            raise ValueError(f"non-zero trailing padding bits detected in {name}")

    total_codes = int(np.sum(counts))
    if total_codes == 0:
        return np.empty((0,), dtype=np.uint8)

    blk_code_starts = np.empty(num_blocks, dtype=np.int64)
    blk_code_starts[0] = 0
    if num_blocks > 1:
        np.cumsum(counts[:-1], out=blk_code_starts[1:])

    blk_id = np.repeat(np.arange(num_blocks, dtype=np.int64), counts)
    pos_in_blk = np.arange(total_codes, dtype=np.int64) - blk_code_starts[blk_id]
    w_el = widths[blk_id]

    bit_pos = (starts[blk_id] << 3) + pos_in_blk * w_el
    byte_idx = bit_pos >> 3
    bit_shift = (bit_pos & 7).astype(np.uint16)
    masks = (np.uint16(1) << w_el.astype(np.uint16)) - np.uint16(1)

    # P0-A guard word guarantees byte_idx + 1 < padded_len for every valid byte_idx < logical_len.
    pair = raw_u8[byte_idx].astype(np.uint16) | (
        raw_u8[byte_idx + 1].astype(np.uint16) << np.uint16(8)
    )
    return ((pair >> bit_shift) & masks).astype(np.uint8)


def pack_fixed_3bit_rows_le_numpy(codes_2d: np.ndarray) -> np.ndarray:
    """Vectorized row-major 3-bit LSB-first packer for ``[rows, groups] -> uint8 [rows, B_row]``."""
    arr = np.asarray(codes_2d, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D codes array, got shape {arr.shape}")
    rows, groups = int(arr.shape[0]), int(arr.shape[1])
    row_bytes = packed_bits_byte_len(groups, 3)
    if rows == 0 or groups == 0:
        return np.empty((rows, row_bytes), dtype=np.uint8)
    if int(arr.max()) > 7:
        raise ValueError(f"3-bit code out of range [0, 7]: max={int(arr.max())}")

    num_g8 = (groups + 7) // 8
    g_pad = num_g8 * 8
    if g_pad > groups:
        padded = np.zeros((rows, g_pad), dtype=np.uint32)
        padded[:, :groups] = arr.astype(np.uint32)
    else:
        padded = arr.astype(np.uint32, copy=False)

    blk = padded.reshape(rows, num_g8, 8)
    v24 = (
        blk[:, :, 0]
        | (blk[:, :, 1] << np.uint32(3))
        | (blk[:, :, 2] << np.uint32(6))
        | (blk[:, :, 3] << np.uint32(9))
        | (blk[:, :, 4] << np.uint32(12))
        | (blk[:, :, 5] << np.uint32(15))
        | (blk[:, :, 6] << np.uint32(18))
        | (blk[:, :, 7] << np.uint32(21))
    )
    out3 = np.empty((rows, num_g8, 3), dtype=np.uint8)
    out3[:, :, 0] = (v24 & np.uint32(0xFF)).astype(np.uint8)
    out3[:, :, 1] = ((v24 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    out3[:, :, 2] = ((v24 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    return np.ascontiguousarray(out3.reshape(rows, num_g8 * 3)[:, :row_bytes])


def unpack_fixed_3bit_rows_le_numpy(packed_2d: np.ndarray, groups: int) -> np.ndarray:
    """Vectorized row-major 3-bit LSB-first unpacker with strict zero-pad check."""
    arr = np.ascontiguousarray(packed_2d, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D packed array, got shape {arr.shape}")
    rows, row_bytes = int(arr.shape[0]), int(arr.shape[1])
    expected_bytes = packed_bits_byte_len(groups, 3)
    if row_bytes != expected_bytes:
        raise ValueError(
            f"3-bit packed row byte length mismatch for groups={groups}: "
            f"expected {expected_bytes}, got {row_bytes}"
        )
    if rows == 0 or groups == 0:
        return np.empty((rows, groups), dtype=np.uint8)

    rem_bits = (groups * 3) & 7
    if rem_bits > 0:
        if bool(np.any((arr[:, -1] >> np.uint8(rem_bits)) != 0)):
            raise ValueError("non-zero trailing padding bits in 3-bit packed row stream")

    num_g8 = (groups + 7) // 8
    padded_bytes = num_g8 * 3
    if padded_bytes > row_bytes:
        padded = np.zeros((rows, padded_bytes), dtype=np.uint32)
        padded[:, :row_bytes] = arr.astype(np.uint32)
    else:
        padded = arr.astype(np.uint32, copy=False)

    b3 = padded.reshape(rows, num_g8, 3)
    v24 = b3[:, :, 0] | (b3[:, :, 1] << np.uint32(8)) | (b3[:, :, 2] << np.uint32(16))
    out = np.empty((rows, num_g8, 8), dtype=np.uint8)
    for k in range(8):
        out[:, :, k] = ((v24 >> np.uint32(3 * k)) & np.uint32(0x7)).astype(np.uint8)
    return np.ascontiguousarray(out.reshape(rows, num_g8 * 8)[:, :groups])


__all__ = [
    "build_hierarchical_offsets_numpy",
    "offsets_to_flat_numpy",
    "pack_fixed_3bit_rows_le_numpy",
    "pack_varwidth_blocks_le_numpy",
    "unpack_fixed_3bit_rows_le_numpy",
    "unpack_varwidth_blocks_le_numpy",
]
