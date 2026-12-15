"""Vectorized NumPy lossless bitmap_bf16 (TCA-TBE Top-3 + 2-bit bitmap) encoder & decoder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bitloom_core.bitmap import BITMAP_ESCAPE_CODE, BitmapBf16BlockPack
from bitloom_core.format_v2 import (
    BITMAP_V2_L2_DICT_SIZE,
    BITMAP_V2_L2_ESCAPE_CODE,
    BITMAP_V2_PER_MATRIX_DICT_MAX_COLS,
    BITMAP_V2_TOTAL_DICT_SIZE,
    HIERARCHICAL_PAGE_BLOCKS,
    BitmapBf16V2BlockPack,
    HierarchicalOffsets,
)
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_L2_EXP_INDICES,
    TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_L3_ESCAPE_EXPS,
    TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
)

from bitloom_packer.encoders._format_v2_np import (
    build_hierarchical_offsets_numpy,
    offsets_to_flat_numpy,
    pack_varwidth_blocks_le_numpy,
    unpack_varwidth_blocks_le_numpy,
)
from bitloom_packer.safetensors_io import float32_to_bf16_u16

_ROW_CHUNK = 16384


@dataclass(frozen=True)
class BitmapBf16Encoded:
    """Lossless bitmap_bf16 encoded matrix with packed bitstreams and compression telemetry."""

    pack: BitmapBf16BlockPack | BitmapBf16V2BlockPack
    top3_coverage: float
    escape_rate: float
    effective_bpw: float
    compression_ratio: float
    per_row_dict: bool
    format_version: str = FORMAT_VERSION

    def to_tensors(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Materialize GPU/safetensors-ready zero-copy NumPy arrays."""
        p = f"{prefix}." if prefix else ""
        rows = self.pack.rows
        num_kb = self.pack.num_k_blocks
        k_group = self.pack.k_group
        bm_words = self.pack.bitmap_words_per_block

        if rows == 0 or self.pack.cols == 0:
            sm_arr = np.empty((rows, 0, k_group), dtype=np.uint8)
            bm_arr = np.empty((rows, 0, bm_words), dtype=np.uint32)
        else:
            sm_arr = (
                np.frombuffer(self.pack.sign_mant, dtype=np.uint8)
                .copy()
                .reshape(rows, num_kb, k_group)
            )
            bm_arr = (
                np.frombuffer(self.pack.exp_bitmap, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, bm_words)
            )

        dict_raw = np.frombuffer(self.pack.exp_dict, dtype=np.uint8).copy()
        if isinstance(self.pack, BitmapBf16V2BlockPack):
            dict_arr = (
                dict_raw.reshape(rows, BITMAP_V2_TOTAL_DICT_SIZE)
                if self.per_row_dict
                else dict_raw.reshape(BITMAP_V2_TOTAL_DICT_SIZE)
            )
            return {
                f"{p}{TENSOR_SUFFIX_SIGN_MANT}": sm_arr,
                f"{p}{TENSOR_SUFFIX_EXP_BITMAP}": bm_arr,
                f"{p}{TENSOR_SUFFIX_EXP_DICT}": dict_arr,
                f"{p}{TENSOR_SUFFIX_L2_EXP_INDICES}": np.frombuffer(
                    self.pack.l2_exp_indices, dtype=np.uint8
                ).copy(),
                f"{p}{TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES}": np.asarray(
                    self.pack.l2_offsets.page_bases, dtype=np.uint32
                ),
                f"{p}{TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16}": np.asarray(
                    self.pack.l2_offsets.local_offsets, dtype=np.uint16
                ),
                f"{p}{TENSOR_SUFFIX_L3_ESCAPE_EXPS}": np.frombuffer(
                    self.pack.l3_escape_exps, dtype=np.uint8
                ).copy(),
                f"{p}{TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES}": np.asarray(
                    self.pack.l3_offsets.page_bases, dtype=np.uint32
                ),
                f"{p}{TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16}": np.asarray(
                    self.pack.l3_offsets.local_offsets, dtype=np.uint16
                ),
            }

        dict_arr = dict_raw.reshape(rows, 3) if self.per_row_dict else dict_raw.reshape(3)
        esc_arr = np.frombuffer(self.pack.escape_exps, dtype=np.uint8).copy()
        bo_arr = np.asarray(self.pack.block_escape_offsets, dtype=np.uint32)

        return {
            f"{p}{TENSOR_SUFFIX_SIGN_MANT}": sm_arr,
            f"{p}{TENSOR_SUFFIX_EXP_BITMAP}": bm_arr,
            f"{p}{TENSOR_SUFFIX_EXP_DICT}": dict_arr,
            f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}": esc_arr,
            f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}": bo_arr,
        }


def _to_bf16_u16_2d(weight: np.ndarray) -> np.ndarray:
    arr = np.asarray(weight)
    if arr.ndim != 2:
        raise ValueError(f"bitmap_bf16 encoder expects a 2D matrix, got shape {arr.shape}")
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype="<u2").view(np.uint16)
    if arr.dtype == np.int16:
        return np.ascontiguousarray(arr).view(np.uint16)
    if np.issubdtype(arr.dtype, np.floating):
        return float32_to_bf16_u16(arr).view(np.uint16)
    raise TypeError(
        f"bitmap_bf16 encoder expects uint16/int16 (raw BF16 bits) or floating array, "
        f"got dtype {arr.dtype}"
    )


def _select_top3_from_counts_2d(counts: np.ndarray) -> np.ndarray:
    """Deterministic Top-3 selection per row matching ``(-count[e], e)`` tie-breaking."""
    rn = counts.shape[0]
    tie_bias = 255 - np.arange(256, dtype=np.int64)
    scores = (counts.astype(np.int64) << np.int64(8)) + tie_bias[None, :]
    row_ar = np.arange(rn)
    d0 = np.argmax(scores, axis=1)
    scores[row_ar, d0] = -1
    d1 = np.argmax(scores, axis=1)
    scores[row_ar, d1] = -1
    d2 = np.argmax(scores, axis=1)
    return np.stack((d0, d1, d2), axis=1).astype(np.uint8)


def pack_bitmap_bf16_numpy(
    weight_or_u16: np.ndarray,
    *,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapBf16BlockPack:
    """Vectorized NumPy 1D K-block lossless packer byte-exact with ``bitloom_core.bitmap``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    u16 = _to_bf16_u16_2d(weight_or_u16)
    rows, cols = int(u16.shape[0]), int(u16.shape[1])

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
    cols_p = num_k_blocks * k_group
    num_blocks = rows * num_k_blocks
    bm_bytes_per_block = (k_group // 16) * 4

    global_dict: np.ndarray | None = None
    if not per_row_dict:
        g_counts = np.zeros(256, dtype=np.int64)
        for r0 in range(0, rows, _ROW_CHUNK):
            sub_u16 = u16[r0 : min(r0 + _ROW_CHUNK, rows)]
            sub_exps = ((sub_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
            g_counts += np.bincount(sub_exps.ravel(), minlength=256)
        global_dict = _select_top3_from_counts_2d(g_counts[None, :])[0]
        dict_out = global_dict.tobytes()
    else:
        dict_buf = np.empty((rows, 3), dtype=np.uint8)

    sm_out = np.empty((num_blocks, k_group), dtype=np.uint8)
    bm_out = np.empty((num_blocks, bm_bytes_per_block), dtype=np.uint8)
    esc_chunks: list[bytes] = []
    block_esc_counts = np.empty(num_blocks, dtype=np.int64)

    for r0 in range(0, rows, _ROW_CHUNK):
        r1 = min(r0 + _ROW_CHUNK, rows)
        rn = r1 - r0
        sub_u16 = u16[r0:r1]
        sub_exps = ((sub_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        sub_sm = (
            ((sub_u16 >> np.uint16(8)) & np.uint16(0x80)) | (sub_u16 & np.uint16(0x7F))
        ).astype(np.uint8)

        if per_row_dict:
            row_idx = np.repeat(np.arange(rn, dtype=np.int64), cols)
            flat_bins = row_idx * 256 + sub_exps.ravel().astype(np.int64)
            rcounts = np.bincount(flat_bins, minlength=rn * 256).reshape(rn, 256)
            sub_dict = _select_top3_from_counts_2d(rcounts)
            dict_buf[r0:r1] = sub_dict
            d0 = sub_dict[:, 0:1]
            d1 = sub_dict[:, 1:2]
            d2 = sub_dict[:, 2:3]
        else:
            assert global_dict is not None
            d0 = global_dict[0]
            d1 = global_dict[1]
            d2 = global_dict[2]

        codes = np.full((rn, cols), BITMAP_ESCAPE_CODE, dtype=np.uint8)
        codes = np.where(sub_exps == d2, np.uint8(2), codes)
        codes = np.where(sub_exps == d1, np.uint8(1), codes)
        codes = np.where(sub_exps == d0, np.uint8(0), codes)

        if cols_p > cols:
            sm_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            sm_pad[:, :cols] = sub_sm
            codes_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            codes_pad[:, :cols] = codes
            exps_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            exps_pad[:, :cols] = sub_exps
        else:
            sm_pad = sub_sm
            codes_pad = codes
            exps_pad = sub_exps

        b0 = r0 * num_k_blocks
        b1 = r1 * num_k_blocks
        sm_out[b0:b1] = sm_pad.reshape(rn * num_k_blocks, k_group)

        codes_blk = codes_pad.reshape(rn * num_k_blocks, k_group)
        packed_bytes = (
            codes_blk[:, 0::4]
            | (codes_blk[:, 1::4] << np.uint8(2))
            | (codes_blk[:, 2::4] << np.uint8(4))
            | (codes_blk[:, 3::4] << np.uint8(6))
        )
        bm_out[b0:b1] = packed_bytes

        is_esc_blk = codes_blk == np.uint8(BITMAP_ESCAPE_CODE)
        block_esc_counts[b0:b1] = np.count_nonzero(is_esc_blk, axis=1)
        esc_chunks.append(np.compress(is_esc_blk.ravel(), exps_pad.ravel()).tobytes())

    if per_row_dict:
        dict_out = dict_buf.tobytes()

    offsets = np.empty(num_blocks + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(block_esc_counts, out=offsets[1:])

    return BitmapBf16BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        per_row_dict=per_row_dict,
        sign_mant=sm_out.tobytes(),
        exp_bitmap=bm_out.tobytes(),
        exp_dict=dict_out,
        escape_exps=b"".join(esc_chunks),
        block_escape_offsets=tuple(int(x) for x in offsets.tolist()),
    )


def unpack_bitmap_bf16_numpy(pack: BitmapBf16BlockPack) -> np.ndarray:
    """Vectorized NumPy unpacker returning exact raw BF16 ``uint16 [rows, cols]``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    rows, cols = pack.rows, pack.cols
    expected_dict_len = rows * 3 if pack.per_row_dict else 3
    if len(pack.exp_dict) != expected_dict_len:
        raise ValueError(
            f"exp_dict byte length mismatch: expected {expected_dict_len}, got {len(pack.exp_dict)}"
        )

    if rows == 0 or cols == 0:
        if (
            pack.sign_mant != b""
            or pack.exp_bitmap != b""
            or pack.escape_exps != b""
            or pack.block_escape_offsets != (0,)
        ):
            raise ValueError("corrupt empty BitmapBf16BlockPack")
        return np.empty((rows, cols), dtype=np.uint16)

    num_k_blocks = (cols + pack.k_group - 1) // pack.k_group
    num_blocks = rows * num_k_blocks
    cols_p = num_k_blocks * pack.k_group
    bm_bytes_per_block = (pack.k_group // 16) * 4

    if len(pack.sign_mant) != num_blocks * pack.k_group:
        raise ValueError("sign_mant byte length mismatch")
    if len(pack.exp_bitmap) != num_blocks * bm_bytes_per_block:
        raise ValueError("exp_bitmap byte length mismatch")
    if len(pack.block_escape_offsets) != num_blocks + 1:
        raise ValueError("block_escape_offsets length mismatch")

    raw_bm = np.frombuffer(pack.exp_bitmap, dtype=np.uint8)
    codes = np.empty(raw_bm.size * 4, dtype=np.uint8)
    codes[0::4] = raw_bm & np.uint8(0x3)
    codes[1::4] = (raw_bm >> np.uint8(2)) & np.uint8(0x3)
    codes[2::4] = (raw_bm >> np.uint8(4)) & np.uint8(0x3)
    codes[3::4] = (raw_bm >> np.uint8(6)) & np.uint8(0x3)
    codes_blocks = codes.reshape(num_blocks, pack.k_group)

    is_esc_blocks = codes_blocks == np.uint8(BITMAP_ESCAPE_CODE)
    esc_exps = np.frombuffer(pack.escape_exps, dtype=np.uint8)
    total_esc = int(np.count_nonzero(is_esc_blocks))
    if total_esc != int(esc_exps.size):
        raise ValueError(
            f"escape_exps length mismatch: exp_bitmap marks {total_esc} escapes, "
            f"escape_exps has {esc_exps.size}"
        )

    expected_offsets = np.empty(num_blocks + 1, dtype=np.int64)
    expected_offsets[0] = 0
    np.cumsum(np.count_nonzero(is_esc_blocks, axis=1), out=expected_offsets[1:])
    if tuple(int(x) for x in expected_offsets.tolist()) != tuple(pack.block_escape_offsets):
        raise ValueError("block_escape_offsets do not match per-block escape counts in exp_bitmap")

    sm_padded = np.frombuffer(pack.sign_mant, dtype=np.uint8).reshape(rows, cols_p)
    codes_padded = codes.reshape(rows, cols_p)
    if cols_p > cols:
        if bool(np.any(sm_padded[:, cols:] != 0)) or bool(np.any(codes_padded[:, cols:] != 0)):
            raise ValueError("non-zero K-tail padding detected in sign_mant or exp_bitmap")

    dict_raw = np.frombuffer(pack.exp_dict, dtype=np.uint8)
    safe_codes = np.minimum(codes_padded, np.uint8(2))
    if pack.per_row_dict:
        dict_2d = dict_raw.reshape(rows, 3)
        exps_padded = np.take_along_axis(dict_2d, safe_codes, axis=1)
    else:
        exps_padded = dict_raw[safe_codes]

    exps_flat = exps_padded.ravel()
    exps_flat[is_esc_blocks.ravel()] = esc_exps

    sm_valid = sm_padded[:, :cols].astype(np.uint16)
    exp_valid = exps_padded[:, :cols].astype(np.uint16)
    u16 = (
        ((sm_valid & np.uint16(0x80)) << np.uint16(8))
        | (exp_valid << np.uint16(7))
        | (sm_valid & np.uint16(0x7F))
    )
    return np.ascontiguousarray(u16, dtype=np.uint16)


def _select_top_k_from_counts_2d(counts: np.ndarray, k: int) -> np.ndarray:
    """Deterministic Top-``k`` selection per row matching ``(-count[e], e)`` tie-breaking."""
    rn = counts.shape[0]
    tie_bias = 255 - np.arange(256, dtype=np.int64)
    scores = (counts.astype(np.int64) << np.int64(8)) + tie_bias[None, :]
    row_ar = np.arange(rn)
    out = np.empty((rn, k), dtype=np.uint8)
    for idx in range(k):
        best = np.argmax(scores, axis=1)
        out[:, idx] = best.astype(np.uint8)
        scores[row_ar, best] = -1
    return out


def pack_bitmap_bf16_v2_numpy(
    weight_or_u16: np.ndarray,
    *,
    k_group: int = 256,
    per_row_dict: bool | None = None,
) -> BitmapBf16V2BlockPack:
    """Vectorized NumPy Format v2 lossless packer byte-exact with ``bitloom_core.format_v2``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

    u16 = _to_bf16_u16_2d(weight_or_u16)
    rows, cols = int(u16.shape[0]), int(u16.shape[1])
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
    cols_p = num_k_blocks * k_group
    num_blocks = rows * num_k_blocks
    bm_bytes_per_block = (k_group // 16) * 4

    global_dict: np.ndarray | None = None
    if not use_per_row:
        g_counts = np.zeros(256, dtype=np.int64)
        for r0 in range(0, rows, _ROW_CHUNK):
            sub_u16 = u16[r0 : min(r0 + _ROW_CHUNK, rows)]
            sub_exps = ((sub_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
            g_counts += np.bincount(sub_exps.ravel(), minlength=256)
        global_dict = _select_top_k_from_counts_2d(g_counts[None, :], BITMAP_V2_TOTAL_DICT_SIZE)[0]
        dict_out = global_dict.tobytes()
    else:
        dict_buf = np.empty((rows, BITMAP_V2_TOTAL_DICT_SIZE), dtype=np.uint8)

    sm_out = np.empty((num_blocks, k_group), dtype=np.uint8)
    bm_out = np.empty((num_blocks, bm_bytes_per_block), dtype=np.uint8)
    l2_code_chunks: list[np.ndarray] = []
    l2_blk_elem_counts = np.empty(num_blocks, dtype=np.int64)
    l3_exp_chunks: list[bytes] = []
    l3_blk_counts = np.empty(num_blocks, dtype=np.int64)

    for r0 in range(0, rows, _ROW_CHUNK):
        r1 = min(r0 + _ROW_CHUNK, rows)
        rn = r1 - r0
        sub_u16 = u16[r0:r1]
        sub_exps = ((sub_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        sub_sm = (
            ((sub_u16 >> np.uint16(8)) & np.uint16(0x80)) | (sub_u16 & np.uint16(0x7F))
        ).astype(np.uint8)

        if use_per_row:
            row_idx = np.repeat(np.arange(rn, dtype=np.int64), cols)
            flat_bins = row_idx * 256 + sub_exps.ravel().astype(np.int64)
            rcounts = np.bincount(flat_bins, minlength=rn * 256).reshape(rn, 256)
            sub_dict = _select_top_k_from_counts_2d(rcounts, BITMAP_V2_TOTAL_DICT_SIZE)
            dict_buf[r0:r1] = sub_dict
            l1_codes = np.full((rn, cols), BITMAP_ESCAPE_CODE, dtype=np.uint8)
            l1_codes = np.where(sub_exps == sub_dict[:, 2:3], np.uint8(2), l1_codes)
            l1_codes = np.where(sub_exps == sub_dict[:, 1:2], np.uint8(1), l1_codes)
            l1_codes = np.where(sub_exps == sub_dict[:, 0:1], np.uint8(0), l1_codes)

            l2_codes = np.full((rn, cols), BITMAP_V2_L2_ESCAPE_CODE, dtype=np.uint8)
            for idx_l2 in range(BITMAP_V2_L2_DICT_SIZE - 1, -1, -1):
                l2_codes = np.where(
                    sub_exps == sub_dict[:, 3 + idx_l2 : 4 + idx_l2],
                    np.uint8(idx_l2),
                    l2_codes,
                )
        else:
            assert global_dict is not None
            l1_codes = np.full((rn, cols), BITMAP_ESCAPE_CODE, dtype=np.uint8)
            l1_codes = np.where(sub_exps == global_dict[2], np.uint8(2), l1_codes)
            l1_codes = np.where(sub_exps == global_dict[1], np.uint8(1), l1_codes)
            l1_codes = np.where(sub_exps == global_dict[0], np.uint8(0), l1_codes)

            l2_codes = np.full((rn, cols), BITMAP_V2_L2_ESCAPE_CODE, dtype=np.uint8)
            for idx_l2 in range(BITMAP_V2_L2_DICT_SIZE - 1, -1, -1):
                l2_codes = np.where(
                    sub_exps == global_dict[3 + idx_l2],
                    np.uint8(idx_l2),
                    l2_codes,
                )

        if cols_p > cols:
            sm_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            sm_pad[:, :cols] = sub_sm
            l1_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            l1_pad[:, :cols] = l1_codes
            l2_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            l2_pad[:, :cols] = l2_codes
            exps_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            exps_pad[:, :cols] = sub_exps
        else:
            sm_pad = sub_sm
            l1_pad = l1_codes
            l2_pad = l2_codes
            exps_pad = sub_exps

        b0 = r0 * num_k_blocks
        b1 = r1 * num_k_blocks
        n_blk_c = b1 - b0
        sm_out[b0:b1] = sm_pad.reshape(n_blk_c, k_group)

        l1_blk = l1_pad.reshape(n_blk_c, k_group)
        bm_out[b0:b1] = (
            l1_blk[:, 0::4]
            | (l1_blk[:, 1::4] << np.uint8(2))
            | (l1_blk[:, 2::4] << np.uint8(4))
            | (l1_blk[:, 3::4] << np.uint8(6))
        )

        is_l1_esc = l1_blk == np.uint8(BITMAP_ESCAPE_CODE)
        l2_blk_elem_counts[b0:b1] = np.count_nonzero(is_l1_esc, axis=1)
        l2_blk = l2_pad.reshape(n_blk_c, k_group)
        l2_code_chunks.append(np.compress(is_l1_esc.ravel(), l2_blk.ravel()))

        is_l3 = is_l1_esc & (l2_blk == np.uint8(BITMAP_V2_L2_ESCAPE_CODE))
        l3_blk_counts[b0:b1] = np.count_nonzero(is_l3, axis=1)
        l3_exp_chunks.append(np.compress(is_l3.ravel(), exps_pad.ravel()).tobytes())

    if use_per_row:
        dict_out = dict_buf.tobytes()

    l2_codes_flat = (
        np.concatenate(l2_code_chunks, axis=0) if l2_code_chunks else np.empty((0,), dtype=np.uint8)
    )
    l2_padded_u8, l2_blk_byte_lens = pack_varwidth_blocks_le_numpy(
        l2_codes_flat,
        l2_blk_elem_counts,
        np.full(num_blocks, 3, dtype=np.int64),
    )
    l2_offsets, _, _ = build_hierarchical_offsets_numpy(
        l2_blk_byte_lens, page_blocks=HIERARCHICAL_PAGE_BLOCKS
    )
    l3_offsets, _, _ = build_hierarchical_offsets_numpy(
        l3_blk_counts, page_blocks=HIERARCHICAL_PAGE_BLOCKS
    )

    return BitmapBf16V2BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        per_row_dict=use_per_row,
        sign_mant=sm_out.tobytes(),
        exp_bitmap=bm_out.tobytes(),
        exp_dict=dict_out,
        l2_exp_indices=l2_padded_u8.tobytes(),
        l2_offsets=l2_offsets,
        l3_escape_exps=b"".join(l3_exp_chunks),
        l3_offsets=l3_offsets,
    )


def unpack_bitmap_bf16_v2_numpy(pack: BitmapBf16V2BlockPack) -> np.ndarray:
    """Vectorized NumPy Format v2 unpacker returning exact raw BF16 ``uint16 [rows, cols]``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")

    rows, cols = pack.rows, pack.cols
    expected_dict_len = (
        rows * BITMAP_V2_TOTAL_DICT_SIZE if pack.per_row_dict else BITMAP_V2_TOTAL_DICT_SIZE
    )
    if len(pack.exp_dict) != expected_dict_len:
        raise ValueError(
            f"exp_dict byte length mismatch: expected {expected_dict_len}, got {len(pack.exp_dict)}"
        )

    if rows == 0 or cols == 0:
        if (
            pack.sign_mant != b""
            or pack.exp_bitmap != b""
            or pack.l2_exp_indices != b""
            or pack.l3_escape_exps != b""
        ):
            raise ValueError("corrupt empty BitmapBf16V2BlockPack")
        if pack.l2_offsets.num_blocks != 0 or pack.l3_offsets.num_blocks != 0:
            raise ValueError("corrupt empty BitmapBf16V2BlockPack offsets")
        return np.empty((rows, cols), dtype=np.uint16)

    num_k_blocks = (cols + pack.k_group - 1) // pack.k_group
    num_blocks = rows * num_k_blocks
    cols_p = num_k_blocks * pack.k_group
    bm_bytes_per_block = (pack.k_group // 16) * 4

    if len(pack.sign_mant) != num_blocks * pack.k_group:
        raise ValueError("sign_mant byte length mismatch")
    if len(pack.exp_bitmap) != num_blocks * bm_bytes_per_block:
        raise ValueError("exp_bitmap byte length mismatch")
    if pack.l2_offsets.num_blocks != num_blocks:
        raise ValueError("l2_offsets num_blocks mismatch")
    if pack.l3_offsets.num_blocks != num_blocks:
        raise ValueError("l3_offsets num_blocks mismatch")

    raw_bm = np.frombuffer(pack.exp_bitmap, dtype=np.uint8)
    l1_codes = np.empty(raw_bm.size * 4, dtype=np.uint8)
    l1_codes[0::4] = raw_bm & np.uint8(0x3)
    l1_codes[1::4] = (raw_bm >> np.uint8(2)) & np.uint8(0x3)
    l1_codes[2::4] = (raw_bm >> np.uint8(4)) & np.uint8(0x3)
    l1_codes[3::4] = (raw_bm >> np.uint8(6)) & np.uint8(0x3)
    l1_blocks = l1_codes.reshape(num_blocks, pack.k_group)

    sm_padded = np.frombuffer(pack.sign_mant, dtype=np.uint8).reshape(rows, cols_p)
    l1_padded = l1_codes.reshape(rows, cols_p)
    if cols_p > cols:
        if bool(np.any(sm_padded[:, cols:] != 0)) or bool(np.any(l1_padded[:, cols:] != 0)):
            raise ValueError("non-zero K-tail padding detected in sign_mant or exp_bitmap")

    is_l1_esc_blk = l1_blocks == np.uint8(BITMAP_ESCAPE_CODE)
    l2_blk_elem_counts = np.count_nonzero(is_l1_esc_blk, axis=1).astype(np.int64)

    l2_flat_off, _ = offsets_to_flat_numpy(pack.l2_offsets)
    l2_blk_starts = l2_flat_off[:-1]
    l2_blk_lens = l2_flat_off[1:] - l2_blk_starts
    l2_codes_flat = unpack_varwidth_blocks_le_numpy(
        pack.l2_exp_indices,
        l2_blk_elem_counts,
        np.full(num_blocks, 3, dtype=np.int64),
        l2_blk_starts,
        l2_blk_lens,
        pack.l2_offsets.total_count,
        name="l2_exp_indices",
    )

    l3_exps = np.frombuffer(pack.l3_escape_exps, dtype=np.uint8)
    if pack.l3_offsets.total_count != int(l3_exps.size):
        raise ValueError(
            f"l3_offsets total_count ({pack.l3_offsets.total_count}) != "
            f"len(l3_escape_exps) ({l3_exps.size})"
        )

    is_l3_flat = l2_codes_flat == np.uint8(BITMAP_V2_L2_ESCAPE_CODE)
    l3_flat_off, _ = offsets_to_flat_numpy(pack.l3_offsets)
    expected_l3_counts = l3_flat_off[1:] - l3_flat_off[:-1]
    if l2_codes_flat.size > 0:
        blk_id_l2 = np.repeat(np.arange(num_blocks, dtype=np.int64), l2_blk_elem_counts)
        obs_l3_counts = np.bincount(
            blk_id_l2, weights=is_l3_flat.astype(np.int64), minlength=num_blocks
        ).astype(np.int64)
    else:
        obs_l3_counts = np.zeros(num_blocks, dtype=np.int64)
    if not np.array_equal(obs_l3_counts, expected_l3_counts):
        raise ValueError("l3_offsets per-block counts do not match L2 escape codes (== 7)")

    dict_raw = np.frombuffer(pack.exp_dict, dtype=np.uint8)
    safe_l1 = np.minimum(l1_padded, np.uint8(2))
    if pack.per_row_dict:
        dict_2d = dict_raw.reshape(rows, BITMAP_V2_TOTAL_DICT_SIZE)
        exps_padded = np.take_along_axis(dict_2d[:, :3], safe_l1, axis=1)
    else:
        exps_padded = dict_raw[:3][safe_l1]

    if l2_codes_flat.size > 0:
        esc_pos = np.flatnonzero(is_l1_esc_blk.ravel())
        safe_l2 = np.minimum(l2_codes_flat, np.uint8(BITMAP_V2_L2_DICT_SIZE - 1))
        if pack.per_row_dict:
            esc_rows = esc_pos // cols_p
            l2_resolved = dict_2d[esc_rows, 3 + safe_l2.astype(np.intp)]
        else:
            l2_resolved = dict_raw[3 + safe_l2.astype(np.intp)]
        l2_resolved = l2_resolved.copy()
        l2_resolved[is_l3_flat] = l3_exps
        exps_padded.ravel()[esc_pos] = l2_resolved

    sm_valid = sm_padded[:, :cols].astype(np.uint16)
    exp_valid = exps_padded[:, :cols].astype(np.uint16)
    u16 = (
        ((sm_valid & np.uint16(0x80)) << np.uint16(8))
        | (exp_valid << np.uint16(7))
        | (sm_valid & np.uint16(0x7F))
    )
    return np.ascontiguousarray(u16, dtype=np.uint16)


def encode_bitmap_bf16(
    weight: np.ndarray,
    *,
    k_group: int = 256,
    per_row_dict: bool | None = None,
    format_version: str = FORMAT_VERSION,
) -> BitmapBf16Encoded:
    """Encode a 2D BF16 (`uint16`) or float weight matrix into ``BitmapBf16Encoded``."""
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    if format_version == FORMAT_VERSION_V2:
        pack_v2 = pack_bitmap_bf16_v2_numpy(weight, k_group=k_group, per_row_dict=per_row_dict)
        if pack_v2.num_elements > 0:
            raw_bm = np.frombuffer(pack_v2.exp_bitmap, dtype=np.uint8)
            c0 = (raw_bm & np.uint8(0x3)) == np.uint8(BITMAP_ESCAPE_CODE)
            c1 = ((raw_bm >> np.uint8(2)) & np.uint8(0x3)) == np.uint8(BITMAP_ESCAPE_CODE)
            c2 = ((raw_bm >> np.uint8(4)) & np.uint8(0x3)) == np.uint8(BITMAP_ESCAPE_CODE)
            c3 = ((raw_bm >> np.uint8(6)) & np.uint8(0x3)) == np.uint8(BITMAP_ESCAPE_CODE)
            l1_esc = int(
                np.count_nonzero(c0)
                + np.count_nonzero(c1)
                + np.count_nonzero(c2)
                + np.count_nonzero(c3)
            )
            esc_rate = float(l1_esc) / float(pack_v2.num_elements)
            top3_cov = 1.0 - esc_rate
        else:
            esc_rate = 0.0
            top3_cov = 0.0
        return BitmapBf16Encoded(
            pack=pack_v2,
            top3_coverage=top3_cov,
            escape_rate=esc_rate,
            effective_bpw=pack_v2.effective_bpw(),
            compression_ratio=pack_v2.compression_ratio(),
            per_row_dict=pack_v2.per_row_dict,
            format_version=FORMAT_VERSION_V2,
        )

    eff_per_row = True if per_row_dict is None else bool(per_row_dict)
    pack = pack_bitmap_bf16_numpy(weight, k_group=k_group, per_row_dict=eff_per_row)
    return BitmapBf16Encoded(
        pack=pack,
        top3_coverage=pack.top3_coverage,
        escape_rate=pack.escape_rate,
        effective_bpw=pack.effective_bpw(),
        compression_ratio=pack.compression_ratio(),
        per_row_dict=eff_per_row,
        format_version=FORMAT_VERSION,
    )


def decode_bitmap_bf16(encoded: BitmapBf16Encoded, *, as_u16: bool = False) -> np.ndarray:
    """Decode ``BitmapBf16Encoded`` back to raw ``uint16`` BF16 bits or exact ``float32``."""
    if isinstance(encoded.pack, BitmapBf16V2BlockPack):
        u16 = unpack_bitmap_bf16_v2_numpy(encoded.pack)
    else:
        u16 = unpack_bitmap_bf16_numpy(encoded.pack)
    if as_u16:
        return u16
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(u16.shape)
