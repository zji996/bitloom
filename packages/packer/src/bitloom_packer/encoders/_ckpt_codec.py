"""Vectorized NumPy escape_int6/7 v1 & v2 codecs and dequantization helpers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from bitloom_core.bitpack import (
    ESCAPE_INT7_LUT6,
    ESCAPE_INT7_MAG_TO_POS_IDX,
    ESCAPE_SENTINEL_NIBBLE,
    VALID_ESCAPE_VALUE_BITS,
    EscapeInt6BlockPack,
    expected_esc6_bytes,
)
from bitloom_core.format_v2 import (
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_PAGE_BLOCKS,
    HIERARCHICAL_PAGE_BLOCKS,
    TAIL_MODE_4BIT,
    TAIL_MODE_5BIT,
    TAIL_MODE_6BIT,
    BitmapBf16V2BlockPack,
    EscapeInt7V2BlockPack,
    HierarchicalOffsets,
    QatMxfp4V2MatrixPack,
    decode_escape_int7_v2_tail_to_int,
)
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_GROUP_SCALES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_L2_EXP_INDICES,
    TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_L3_ESCAPE_EXPS,
    TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    VALID_K_GROUPS,
)

from bitloom_packer.encoders._format_v2_np import (
    build_hierarchical_offsets_numpy,
    offsets_to_flat_numpy,
    pack_varwidth_blocks_le_numpy,
    unpack_varwidth_blocks_le_numpy,
)

_INT7_MAG_TO_POS_IDX_NP = np.array(ESCAPE_INT7_MAG_TO_POS_IDX, dtype=np.uint8)
_INT7_LUT6_NP = np.array(ESCAPE_INT7_LUT6, dtype=np.int32)
_V2_TAIL_DECODE_INT_NP = np.array(
    [decode_escape_int7_v2_tail_to_int(c) for c in range(64)], dtype=np.int32
)


def _pack_codes_6bit_numpy(codes_u8: np.ndarray) -> bytes:
    num_esc = int(codes_u8.size)
    if num_esc == 0:
        return b""
    padded_len = expected_esc6_bytes(num_esc)
    num_groups = (num_esc + 3) // 4
    if num_groups * 4 > num_esc:
        padded_codes = np.zeros(num_groups * 4, dtype=np.uint8)
        padded_codes[:num_esc] = codes_u8 & np.uint8(0x3F)
    else:
        padded_codes = (codes_u8 & np.uint8(0x3F)).astype(np.uint8, copy=False)
    g = padded_codes.reshape(num_groups, 4)
    rgb = np.empty((num_groups, 3), dtype=np.uint8)
    rgb[:, 0] = g[:, 0] | (g[:, 1] << np.uint8(6))
    rgb[:, 1] = (g[:, 1] >> np.uint8(2)) | (g[:, 2] << np.uint8(4))
    rgb[:, 2] = (g[:, 2] >> np.uint8(4)) | (g[:, 3] << np.uint8(2))
    raw_len = (num_esc * 3 + 3) // 4
    out = np.zeros(padded_len, dtype=np.uint8)
    out[:raw_len] = rgb.ravel()[:raw_len]
    return out.tobytes()


def _unpack_codes_6bit_numpy(buf: bytes, num_esc: int) -> np.ndarray:
    expected_len = expected_esc6_bytes(num_esc)
    if len(buf) != expected_len:
        raise ValueError(
            f"escape stream length mismatch for escape_value_bits=6: main_plane marks {num_esc} "
            f"escapes (expected {expected_len} bytes), escape_values has {len(buf)} bytes"
        )
    if num_esc == 0:
        return np.empty(0, dtype=np.uint8)
    raw_u8 = np.frombuffer(buf, dtype=np.uint8)
    num_groups = (num_esc + 3) // 4
    needed = num_groups * 3
    if needed > raw_u8.size:
        tmp = np.zeros(needed, dtype=np.uint8)
        tmp[: raw_u8.size] = raw_u8
        rgb = tmp.reshape(num_groups, 3)
    else:
        rgb = raw_u8[:needed].reshape(num_groups, 3)
    codes = np.empty((num_groups, 4), dtype=np.uint8)
    codes[:, 0] = rgb[:, 0] & np.uint8(0x3F)
    codes[:, 1] = ((rgb[:, 0] >> np.uint8(6)) | (rgb[:, 1] << np.uint8(2))) & np.uint8(0x3F)
    codes[:, 2] = ((rgb[:, 1] >> np.uint8(4)) | (rgb[:, 2] << np.uint8(4))) & np.uint8(0x3F)
    codes[:, 3] = (rgb[:, 2] >> np.uint8(2)) & np.uint8(0x3F)
    return codes.ravel()[:num_esc]


def pack_escape_int6_numpy(
    q_int32: np.ndarray,
    k_group: int = 256,
    logical_bits: int = 7,
    escape_value_bits: int = 8,
) -> EscapeInt6BlockPack:
    """Vectorized NumPy 1D K-block bit-packer byte-exact with ``bitloom_core.bitpack``.

    Packs a 2D signed integer matrix ``[N, K]`` into:
    - ``main_plane``: little-endian ``uint32 [N, num_k_blocks, k_group // 8]`` bytes (zero-padded
      along K to ``num_k_blocks * k_group``), 8 nibbles per ``uint32`` word (low nibble = lowest K),
      with ``0x8`` (-8) marking escaped weights.
    - ``escape_values``: ``int8 [E]`` (for ``escape_value_bits=8``) or 4x6-bit->3B 4B-aligned
      ``uint8`` stream (for ``escape_value_bits=6``) in ``(row, kb, k)`` order.
    - ``block_escape_offsets``: cumulative per-block escape element start offsets with trailing
      total-escapes sentinel (length ``N * num_k_blocks + 1``).
    """
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    arr = np.asarray(q_int32)
    if arr.ndim != 2:
        raise ValueError(f"pack_escape_int6_numpy expects a 2D matrix, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"pack_escape_int6_numpy expects an integer array, got dtype {arr.dtype}")

    q = arr.astype(np.int32, copy=False)
    rows, cols = int(q.shape[0]), int(q.shape[1])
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

    if escape_value_bits == 8:
        q_max = (1 << (logical_bits - 1)) - 1
        q_min = -q_max
    elif logical_bits == 6:
        q_min, q_max = -32, 31
    else:
        q_min, q_max = -120, 120
    q_lo = int(q.min())
    q_hi = int(q.max())
    if q_lo < q_min or q_hi > q_max:
        bad = q_lo if q_lo < q_min else q_hi
        raise ValueError(f"value {bad} exceeds logical INT{logical_bits} range [{q_min}, {q_max}]")

    # Values are validated within [-120, 120], so narrowing to int8 cuts memory traffic 4x.
    q8 = np.ascontiguousarray(q, dtype=np.int8)

    num_k_blocks = (cols + k_group - 1) // k_group
    cols_p = num_k_blocks * k_group
    num_blocks = rows * num_k_blocks

    if cols_p > cols:
        q_pad = np.zeros((rows, cols_p), dtype=np.int8)
        q_pad[:, :cols] = q8
    else:
        q_pad = q8

    q_blocks = q_pad.reshape(num_blocks, k_group)
    # Single unsigned range check: for v in [-120, 120], (v + 7) mod 256 > 14 iff |v| >= 8.
    is_esc = (q_blocks + np.int8(7)).view(np.uint8) > np.uint8(14)
    nibbles = np.where(
        is_esc,
        np.uint8(ESCAPE_SENTINEL_NIBBLE),
        q_blocks.view(np.uint8) & np.uint8(0xF),
    )

    # Packing 2 nibbles per byte (low nibble = even K, high nibble = odd K) produces the exact
    # little-endian `<u4` byte stream of 8 nibbles per uint32 word.
    lo = nibbles[:, 0::2]
    hi = nibbles[:, 1::2]
    packed_main = np.ascontiguousarray(lo | (hi << np.uint8(4))).tobytes()

    esc_q8 = np.compress(is_esc.ravel(), q_blocks.ravel())
    if escape_value_bits == 8:
        escape_bytes = esc_q8.tobytes()
    else:
        if logical_bits == 6:
            codes_u8 = esc_q8.view(np.uint8) & np.uint8(0x3F)
        else:
            esc_i32 = esc_q8.astype(np.int32)
            pos_idx = _INT7_MAG_TO_POS_IDX_NP[np.abs(esc_i32)]
            codes_u8 = np.where(
                esc_i32 >= 0,
                np.uint8(32) + pos_idx,
                np.uint8(31) - pos_idx,
            ).astype(np.uint8)
        escape_bytes = _pack_codes_6bit_numpy(codes_u8)

    esc_counts = np.count_nonzero(is_esc, axis=1)
    offsets = np.empty(num_blocks + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(esc_counts, out=offsets[1:])

    return EscapeInt6BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        logical_bits=logical_bits,
        main_plane=packed_main,
        escape_values=escape_bytes,
        block_escape_offsets=tuple(int(x) for x in offsets.tolist()),
        escape_value_bits=escape_value_bits,
    )


def unpack_escape_int6_numpy(pack: EscapeInt6BlockPack) -> np.ndarray:
    """Vectorized NumPy unpacker matching ``bitloom_core.bitpack.unpack_escape_int6_matrix``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")
    if pack.logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {pack.logical_bits}")
    if pack.escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {pack.escape_value_bits}")

    rows, cols = pack.rows, pack.cols
    if rows == 0 or cols == 0:
        if pack.main_plane != b"" or pack.escape_values != b"" or pack.block_escape_offsets != (0,):
            raise ValueError("corrupt empty EscapeInt6BlockPack")
        return np.empty((rows, cols), dtype=np.int32)

    num_k_blocks = (cols + pack.k_group - 1) // pack.k_group
    num_blocks = rows * num_k_blocks
    bytes_per_block = pack.k_group // 2
    expected_main_bytes = num_blocks * bytes_per_block

    if len(pack.main_plane) != expected_main_bytes:
        raise ValueError(
            f"main_plane byte length mismatch: expected {expected_main_bytes}, "
            f"got {len(pack.main_plane)}"
        )
    if len(pack.block_escape_offsets) != num_blocks + 1:
        raise ValueError(
            f"block_escape_offsets length mismatch: expected {num_blocks + 1}, "
            f"got {len(pack.block_escape_offsets)}"
        )

    raw_main = np.frombuffer(pack.main_plane, dtype=np.uint8)
    nibbles = np.empty(raw_main.size * 2, dtype=np.uint8)
    nibbles[0::2] = raw_main & np.uint8(0xF)
    nibbles[1::2] = (raw_main >> np.uint8(4)) & np.uint8(0xF)
    nibbles_blocks = nibbles.reshape(num_blocks, pack.k_group)

    is_esc_blocks = nibbles_blocks == np.uint8(ESCAPE_SENTINEL_NIBBLE)
    total_esc = int(np.count_nonzero(is_esc_blocks))
    if pack.escape_value_bits == 8:
        esc_vals = np.frombuffer(pack.escape_values, dtype=np.int8).astype(np.int32)
        if total_esc != int(esc_vals.size):
            raise ValueError(
                f"escape stream length mismatch: main_plane marks {total_esc} escapes, "
                f"escape_values has {esc_vals.size}"
            )
    else:
        codes_u8 = _unpack_codes_6bit_numpy(pack.escape_values, total_esc)
        if pack.logical_bits == 6:
            c_i32 = codes_u8.astype(np.int32)
            esc_vals = (c_i32 ^ 0x20) - 0x20
        else:
            esc_vals = _INT7_LUT6_NP[codes_u8.astype(np.intp)]

    expected_offsets = np.empty(num_blocks + 1, dtype=np.int64)
    expected_offsets[0] = 0
    np.cumsum(np.count_nonzero(is_esc_blocks, axis=1), out=expected_offsets[1:])
    if tuple(int(x) for x in expected_offsets.tolist()) != tuple(pack.block_escape_offsets):
        raise ValueError("block_escape_offsets do not match per-block escape counts in main_plane")

    vals_flat = nibbles.astype(np.int32)
    vals_flat = np.where(vals_flat >= 8, vals_flat - 16, vals_flat)
    vals_flat[is_esc_blocks.ravel()] = esc_vals

    vals_padded = vals_flat.reshape(rows, num_k_blocks * pack.k_group)
    if num_k_blocks * pack.k_group > cols and bool(np.any(vals_padded[:, cols:] != 0)):
        raise ValueError("non-zero K-tail padding detected in main_plane")
    return vals_padded[:, :cols].copy()


def pack_escape_int7_v2_numpy(
    q_int32: np.ndarray,
    k_group: int = 256,
) -> EscapeInt7V2BlockPack:
    """Vectorized NumPy Format v2 ``escape_int7_v2`` packer byte-exact with ``format_v2``.

    Packs a 2D signed integer matrix ``[N, K]`` (values in ``[-120, 120]``) into:
    - ``main_plane``: LE ``uint32 [N, kb, k_group // 8]`` (identical to v1; ``0x8`` sentinel).
    - ``escape_values``: per-block byte-aligned adaptive 4/5/6-bit tail stream with LSB-sign
      ``code = (j << 1) | neg``, zero-padded to ``pad4(L) = ((L + 3) // 4 + 1) * 4`` bytes (P0-A)
      with P0-B ``L < 2^32`` enforcement.
    - ``block_offsets``: fused 64-block/page ``HierarchicalOffsets`` storing ``uint32`` page bases
      + ``uint16`` ``(mode << 14) | local_byte_offset`` (sentinel ``mode == 0``; zero separate
      ``block_tail_modes`` tensor).
    """
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    arr = np.asarray(q_int32)
    if arr.ndim != 2:
        raise ValueError(f"pack_escape_int7_v2_numpy expects a 2D matrix, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"pack_escape_int7_v2_numpy expects an integer array, got dtype {arr.dtype}"
        )

    q = arr.astype(np.int32, copy=False)
    rows, cols = int(q.shape[0]), int(q.shape[1])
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

    q_lo = int(q.min())
    q_hi = int(q.max())
    if q_lo < -120 or q_hi > 120:
        bad = q_lo if q_lo < -120 else q_hi
        raise ValueError(f"value {bad} exceeds escape_int7_v2 range [-120, 120]")

    q8 = np.ascontiguousarray(q, dtype=np.int8)
    num_k_blocks = (cols + k_group - 1) // k_group
    cols_p = num_k_blocks * k_group
    num_blocks = rows * num_k_blocks

    if cols_p > cols:
        q_pad = np.zeros((rows, cols_p), dtype=np.int8)
        q_pad[:, :cols] = q8
    else:
        q_pad = q8

    q_blocks = q_pad.reshape(num_blocks, k_group)
    is_esc = (q_blocks + np.int8(7)).view(np.uint8) > np.uint8(14)
    nibbles = np.where(
        is_esc,
        np.uint8(ESCAPE_SENTINEL_NIBBLE),
        q_blocks.view(np.uint8) & np.uint8(0xF),
    )
    lo = nibbles[:, 0::2]
    hi = nibbles[:, 1::2]
    packed_main = np.ascontiguousarray(lo | (hi << np.uint8(4))).tobytes()

    blk_esc_counts = np.count_nonzero(is_esc, axis=1).astype(np.int64)
    esc_q8 = np.compress(is_esc.ravel(), q_blocks.ravel())
    if esc_q8.size > 0:
        esc_i32 = esc_q8.astype(np.int32)
        esc_abs = np.abs(esc_i32)
        pos_idx = _INT7_MAG_TO_POS_IDX_NP[esc_abs]
        neg = (esc_i32 < 0).astype(np.uint8)
        codes_flat = ((pos_idx << np.uint8(1)) | neg).astype(np.uint8)

        # Compute per-block minimum required mode from max escaped magnitude in each block.
        abs_blk = np.where(is_esc, np.abs(q_blocks.astype(np.int16)), np.int16(0))
        max_abs_blk = np.max(abs_blk, axis=1)
        blk_modes = np.where(
            max_abs_blk <= 15,
            TAIL_MODE_4BIT,
            np.where(max_abs_blk <= 30, TAIL_MODE_5BIT, TAIL_MODE_6BIT),
        ).astype(np.int64)
    else:
        codes_flat = np.empty((0,), dtype=np.uint8)
        blk_modes = np.zeros((num_blocks,), dtype=np.int64)

    blk_widths = blk_modes + 4
    esc_padded_u8, blk_byte_lens = pack_varwidth_blocks_le_numpy(
        codes_flat, blk_esc_counts, blk_widths
    )
    block_offsets, _, _ = build_hierarchical_offsets_numpy(
        blk_byte_lens,
        page_blocks=ESCAPE_V2_PAGE_BLOCKS,
        blk_modes=blk_modes,
    )

    return EscapeInt7V2BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        main_plane=packed_main,
        escape_values=esc_padded_u8.tobytes(),
        block_offsets=block_offsets,
    )


def unpack_escape_int7_v2_numpy(pack: EscapeInt7V2BlockPack) -> np.ndarray:
    """Vectorized NumPy Format v2 unpacker matching ``format_v2.unpack_escape_int7_v2_matrix``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    rows, cols = pack.rows, pack.cols
    if rows == 0 or cols == 0:
        if pack.main_plane != b"" or pack.escape_values != b"":
            raise ValueError("empty EscapeInt7V2BlockPack must have empty plane/escape bytes")
        if (
            pack.block_offsets.page_blocks != ESCAPE_V2_PAGE_BLOCKS
            or pack.block_offsets.local_offset_mask != ESCAPE_V2_LOCAL_MASK
            or pack.block_offsets.num_blocks != 0
        ):
            raise ValueError("corrupt empty EscapeInt7V2BlockPack offsets")
        return np.empty((rows, cols), dtype=np.int32)

    num_k_blocks = (cols + pack.k_group - 1) // pack.k_group
    num_blocks = rows * num_k_blocks
    bytes_per_block = pack.k_group // 2
    expected_main_bytes = num_blocks * bytes_per_block

    if len(pack.main_plane) != expected_main_bytes:
        raise ValueError(
            f"main_plane byte length mismatch: expected {expected_main_bytes}, "
            f"got {len(pack.main_plane)}"
        )
    if (
        pack.block_offsets.page_blocks != ESCAPE_V2_PAGE_BLOCKS
        or pack.block_offsets.local_offset_mask != ESCAPE_V2_LOCAL_MASK
        or pack.block_offsets.num_blocks != num_blocks
    ):
        raise ValueError("escape_int7_v2 block_offsets layout or num_blocks mismatch")

    raw_main = np.frombuffer(pack.main_plane, dtype=np.uint8)
    nibbles = np.empty(raw_main.size * 2, dtype=np.uint8)
    nibbles[0::2] = raw_main & np.uint8(0xF)
    nibbles[1::2] = (raw_main >> np.uint8(4)) & np.uint8(0xF)
    nibbles_blocks = nibbles.reshape(num_blocks, pack.k_group)

    is_esc_blocks = nibbles_blocks == np.uint8(ESCAPE_SENTINEL_NIBBLE)
    blk_esc_counts = np.count_nonzero(is_esc_blocks, axis=1).astype(np.int64)

    flat_off, blk_modes = offsets_to_flat_numpy(pack.block_offsets)
    assert blk_modes is not None
    blk_widths = blk_modes.astype(np.int64) + 4
    tail_codes = unpack_varwidth_blocks_le_numpy(
        pack.escape_values,
        blk_esc_counts,
        blk_widths,
        flat_off[:-1],
        flat_off[1:] - flat_off[:-1],
        pack.block_offsets.total_count,
        name="escape_values",
    )
    esc_vals = _V2_TAIL_DECODE_INT_NP[tail_codes.astype(np.intp)]

    vals_flat = nibbles.astype(np.int32)
    vals_flat = np.where(vals_flat >= 8, vals_flat - 16, vals_flat)
    vals_flat[is_esc_blocks.ravel()] = esc_vals

    vals_padded = vals_flat.reshape(rows, num_k_blocks * pack.k_group)
    if num_k_blocks * pack.k_group > cols and bool(np.any(vals_padded[:, cols:] != 0)):
        raise ValueError("non-zero K-tail padding detected in main_plane")
    return vals_padded[:, :cols].copy()


def dequantize_packed_tensors(
    prefix: str,
    tensors: Mapping[str, np.ndarray],
    *,
    rows: int,
    cols: int,
    k_group: int = 256,
    logical_bits: int = 7,
    absorbed_col_scale: np.ndarray | None = None,
    escape_value_bits: int | None = None,
    group_size: int = 128,
) -> np.ndarray:
    """Reconstruct a float32 weight matrix directly from exported checkpoint arrays."""
    p = f"{prefix}." if prefix else ""
    if f"{p}{TENSOR_SUFFIX_L2_EXP_INDICES}" in tensors:
        from bitloom_packer.encoders.bitmap_bf16 import unpack_bitmap_bf16_v2_numpy  # noqa: PLC0415

        sm_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_SIGN_MANT}"], dtype=np.uint8)
        bm_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_BITMAP}"], dtype="<u4")
        ed_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_DICT}"], dtype=np.uint8)
        l2_idx = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_L2_EXP_INDICES}"], dtype=np.uint8)
        l2_pb = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES}"], dtype=np.uint32)
        l2_loc = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16}"], dtype=np.uint16)
        l3_ee = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_L3_ESCAPE_EXPS}"], dtype=np.uint8)
        l3_pb = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES}"], dtype=np.uint32)
        l3_loc = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16}"], dtype=np.uint16)
        pack_bf16_v2 = BitmapBf16V2BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            per_row_dict=(ed_arr.ndim == 2),
            sign_mant=sm_arr.tobytes(),
            exp_bitmap=bm_arr.tobytes(),
            exp_dict=ed_arr.tobytes(),
            l2_exp_indices=l2_idx.tobytes(),
            l2_offsets=HierarchicalOffsets(
                num_blocks=int(l2_loc.size) - 1,
                page_bases=tuple(int(x) for x in l2_pb.tolist()),
                local_offsets=tuple(int(x) for x in l2_loc.tolist()),
                page_blocks=HIERARCHICAL_PAGE_BLOCKS,
            ),
            l3_escape_exps=l3_ee.tobytes(),
            l3_offsets=HierarchicalOffsets(
                num_blocks=int(l3_loc.size) - 1,
                page_bases=tuple(int(x) for x in l3_pb.tolist()),
                local_offsets=tuple(int(x) for x in l3_loc.tolist()),
                page_blocks=HIERARCHICAL_PAGE_BLOCKS,
            ),
        )
        u16 = unpack_bitmap_bf16_v2_numpy(pack_bf16_v2)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(rows, cols)

    if f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_INDICES}" in tensors:
        from bitloom_packer.encoders.qat_mxfp4 import (  # noqa: PLC0415
            bf16_bits_to_fp32_numpy,
            dequantize_qat_mxfp4_v2_bf16_bits,
        )

        qw_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_QWEIGHT}"], dtype="<u4")
        sd_arr = np.ascontiguousarray(
            tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_DICT}"], dtype=np.uint8
        )
        si_arr = np.ascontiguousarray(
            tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_INDICES}"], dtype=np.uint8
        )
        se_arr = np.ascontiguousarray(
            tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES}"], dtype=np.uint8
        )
        so_arr = np.asarray(
            tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS}"], dtype=np.uint32
        )
        pack_mx_v2 = QatMxfp4V2MatrixPack(
            rows=rows,
            cols=cols,
            qweight=qw_arr.tobytes(),
            ue8m0_scale_dict=sd_arr.tobytes(),
            ue8m0_scale_indices=si_arr.tobytes(),
            ue8m0_scale_escapes=se_arr.tobytes(),
            ue8m0_scale_escape_offsets=tuple(int(x) for x in so_arr.tolist()),
        )
        return bf16_bits_to_fp32_numpy(dequantize_qat_mxfp4_v2_bf16_bits(pack_mx_v2))

    if f"{p}{TENSOR_SUFFIX_GROUP_SCALES}" in tensors:
        from bitloom_core.bitmap_fp8 import BitmapFp8BlockPack  # noqa: PLC0415

        from bitloom_packer.encoders.bitmap_fp8 import unpack_bitmap_fp8_numpy  # noqa: PLC0415

        sm_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_SIGN_MANT}"], dtype=np.uint8)
        bm_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_BITMAP}"], dtype="<u4")
        ed_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_DICT}"], dtype=np.uint8)
        ee_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}"], dtype=np.uint8)
        bo_arr = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}"], dtype=np.uint32)
        gs_raw = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_GROUP_SCALES}"])
        if gs_raw.dtype == np.uint16:
            gs_u16 = np.ascontiguousarray(gs_raw, dtype="<u2")
        elif gs_raw.dtype == np.int16:
            gs_u16 = np.ascontiguousarray(gs_raw).view("<u2")
        else:
            from bitloom_packer.safetensors_io import float32_to_bf16_u16  # noqa: PLC0415

            gs_u16 = float32_to_bf16_u16(gs_raw)
        pack_fp8 = BitmapFp8BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            group_size=group_size,
            per_row_dict=(ed_arr.ndim == 2),
            sign_mant=sm_arr.tobytes(),
            exp_bitmap=bm_arr.tobytes(),
            exp_dict=ed_arr.tobytes(),
            escape_exps=ee_arr.tobytes(),
            block_escape_offsets=tuple(int(x) for x in bo_arr.tolist()),
            group_scales=gs_u16.tobytes(),
        )
        return unpack_bitmap_fp8_numpy(pack_fp8, dequantize=True)

    main_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_MAIN_PLANE}"], dtype="<u4")
    row_scale = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_ROW_SCALE}"], dtype=np.float32)

    if (
        f"{p}{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in tensors
        and f"{p}{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in tensors
    ):
        esc_arr = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_ESCAPE_VALUES}"], dtype=np.uint8)
        pb_arr = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"], dtype=np.uint32)
        loc_arr = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"], dtype=np.uint16)
        pack_v2 = EscapeInt7V2BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            main_plane=main_arr.tobytes(),
            escape_values=esc_arr.tobytes(),
            block_offsets=HierarchicalOffsets(
                num_blocks=int(loc_arr.size) - 1,
                page_bases=tuple(int(x) for x in pb_arr.tolist()),
                local_offsets=tuple(int(x) for x in loc_arr.tolist()),
                page_blocks=ESCAPE_V2_PAGE_BLOCKS,
                local_offset_mask=ESCAPE_V2_LOCAL_MASK,
            ),
        )
        q = unpack_escape_int7_v2_numpy(pack_v2).astype(np.float32)
    else:
        raw_esc = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_ESCAPE_VALUES}"])
        eff_ev_bits = (
            int(escape_value_bits)
            if escape_value_bits is not None
            else (6 if raw_esc.dtype == np.uint8 else 8)
        )
        esc_dtype = np.uint8 if eff_ev_bits == 6 else np.int8
        esc_arr = np.ascontiguousarray(raw_esc, dtype=esc_dtype)
        offsets_arr = np.asarray(tensors[f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}"], dtype=np.uint32)

        pack = EscapeInt6BlockPack(
            rows=rows,
            cols=cols,
            k_group=k_group,
            logical_bits=logical_bits,
            main_plane=main_arr.tobytes(),
            escape_values=esc_arr.tobytes(),
            block_escape_offsets=tuple(int(x) for x in offsets_arr.tolist()),
            escape_value_bits=eff_ev_bits,
        )
        q = unpack_escape_int6_numpy(pack).astype(np.float32)
    deq = q * row_scale[:, None]

    input_scale_key = f"{p}{TENSOR_SUFFIX_INPUT_SCALE}"
    if input_scale_key in tensors:
        input_scale = np.asarray(tensors[input_scale_key], dtype=np.float32)
        deq = deq * input_scale[None, :]
    elif absorbed_col_scale is not None:
        deq = deq * np.asarray(absorbed_col_scale, dtype=np.float32)[None, :]
    return deq
