"""Vectorized CPU (NumPy) & streaming GPU (PyTorch) single-pass ``bitmap_fp8`` encoder & decoder.

Supports:
1. Pure-CPU vectorized NumPy encoding/decoding (zero top-level ``torch`` imports for CPU gates),
   0-bit identical to ``bitloom_core.bitmap_fp8`` and ``torch.float8_e4m3fn``.
2. Default GPU-vectorized streaming encoding (``device="auto"``) supporting ``group_size=128``,
   ``k_group in {128, 256}``, and non-256-aligned ``K`` (e.g. ``K % 32 == 0``, ``K=352/1056``).
3. Interoperability with BitLoom ``.safetensors`` checkpoints (6 contiguous tensors) and
   ``video-shard-studio`` style offload-friendly 128B-aligned single flat contiguous arena buffer
   supporting a single ``arena.to(device, non_blocking=True)`` zero-copy async H2D transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from bitloom_core.bitmap import BITMAP_ESCAPE_CODE
from bitloom_core.bitmap_fp8 import (
    BITMAP_FP8_GROUP_SIZE,
    FP8_E4M3_MAX,
    BitmapFp8BlockPack,
    fp8_e4m3_u8_to_bf16_u16,
)
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_GROUP_SCALES,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
)

from bitloom_packer.analyzers.entropy import compute_sqnr_db
from bitloom_packer.encoders.checkpoint import _torch_u32_to_numpy, resolve_pack_device
from bitloom_packer.safetensors_io import float32_to_bf16_u16

_ROW_CHUNK = 16384
_ARENA_ALIGN = 128

_FP8_TO_BF16_U16_LUT_NP = np.array(
    [fp8_e4m3_u8_to_bf16_u16(b) for b in range(256)],
    dtype=np.uint16,
)
_FP8_TO_F32_LUT_NP = (_FP8_TO_BF16_U16_LUT_NP.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "detach")


def bf16_u16_to_f32_numpy(u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 ``uint16`` array to exact ``float32`` NumPy array."""
    arr = np.asarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(arr.shape)


def fp8_e4m3_u8_to_bf16_u16_numpy(u8: np.ndarray) -> np.ndarray:
    """Convert raw ``float8_e4m3fn`` ``uint8`` array to exact BF16 ``uint16`` (0-bit lossless)."""
    arr = np.asarray(u8, dtype=np.uint8)
    return _FP8_TO_BF16_U16_LUT_NP[arr]


def fp8_e4m3_u8_to_float32_numpy(u8: np.ndarray) -> np.ndarray:
    """Convert raw ``float8_e4m3fn`` ``uint8`` array to exact ``float32``."""
    arr = np.asarray(u8, dtype=np.uint8)
    return _FP8_TO_F32_LUT_NP[arr]


def float32_to_fp8_e4m3_u8_numpy(arr: np.ndarray) -> np.ndarray:
    """Convert a floating-point NumPy array to saturating ``float8_e4m3fn`` ``uint8`` (RNE).

    Bit-exact with ``torch.Tensor.to(torch.float8_e4m3fn).view(torch.uint8)`` across all normal,
    subnormal, ``+-0.0``, overflow/``+-Inf`` (saturating to ``0x7E``/``0xFE``), and ``NaN`` values.
    """
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    sign = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u32 = u32 & np.uint32(0x7FFFFFFF)

    # Mask before magic float32 addition so NaN/Inf inputs never emit NumPy RuntimeWarning.
    is_sub = abs_u32 < np.uint32(0x3C800000)
    safe_sub_f32 = np.where(is_sub, abs_u32, np.uint32(0)).view("<f4")
    sub_mag = (safe_sub_f32 + np.float32(16384.0)).view("<u4") & np.uint32(0xFF)

    lsb = (abs_u32 >> np.uint32(20)) & np.uint32(1)
    safe_norm_u32 = np.where(abs_u32 <= np.uint32(0x7F800000), abs_u32, np.uint32(0))
    rounded = safe_norm_u32 + np.uint32(0x7FFFF) + lsb
    norm_mag = ((rounded - np.uint32(0x3C000000)) >> np.uint32(20)) & np.uint32(0x7F)

    mag = np.where(is_sub, sub_mag, norm_mag)
    mag = np.where(
        (abs_u32 >= np.uint32(0x43E00000)) | (rounded >= np.uint32(0x43E00000)),
        np.uint32(0x7E),
        mag,
    )
    mag = np.where(abs_u32 > np.uint32(0x7F800000), np.uint32(0x7F), mag)
    return np.ascontiguousarray((sign | mag.astype(np.uint8)).reshape(f32.shape), dtype=np.uint8)


def quantize_fp8_e4m3_group_numpy(
    weight: np.ndarray,
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float/BF16-u16 matrix to ``(fp8_u8 [N, K], group_scales_u16 [N, G])``."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    arr = np.asarray(weight)
    if arr.ndim != 2:
        raise ValueError(f"bitmap_fp8 expects a 2D matrix, got shape {arr.shape}")
    if arr.dtype == np.uint16:
        w = bf16_u16_to_f32_numpy(arr)
    elif arr.dtype == np.int16:
        w = bf16_u16_to_f32_numpy(arr.view(np.uint16))
    elif np.issubdtype(arr.dtype, np.floating):
        w = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        raise TypeError(f"Unsupported weight dtype for FP8 quantization: {arr.dtype}")

    rows, cols = int(w.shape[0]), int(w.shape[1])
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.uint8), np.empty((rows, 0), dtype=np.uint16)

    num_groups = (cols + group_size - 1) // group_size
    padded_cols = num_groups * group_size
    fp8_out = np.empty((rows, cols), dtype=np.uint8)
    scales_out = np.empty((rows, num_groups), dtype=np.uint16)

    for r0 in range(0, rows, _ROW_CHUNK):
        r1 = min(r0 + _ROW_CHUNK, rows)
        rn = r1 - r0
        sub_w = w[r0:r1]
        if padded_cols > cols:
            w_pad = np.zeros((rn, padded_cols), dtype=np.float32)
            w_pad[:, :cols] = sub_w
        else:
            w_pad = sub_w

        blocks = w_pad.reshape(rn, num_groups, group_size)
        has_nan = np.isnan(blocks).any(axis=-1)
        safe_abs = np.where(np.isnan(blocks), np.float32(0.0), np.abs(blocks))
        amax = np.max(safe_abs, axis=-1)

        scale_raw = np.where(
            (~has_nan) & (amax > np.float32(0.0)),
            amax / np.float32(FP8_E4M3_MAX),
            np.float32(1.0),
        ).astype(np.float32)
        sc_u16 = float32_to_bf16_u16(scale_raw).view(np.uint16)
        sc_u16 = np.where(
            (~has_nan) & (amax > np.float32(0.0)) & ((sc_u16 & np.uint16(0x7FFF)) == 0),
            np.uint16(0x0080),
            sc_u16,
        )
        scales_out[r0:r1] = sc_u16

        sc_eff = bf16_u16_to_f32_numpy(sc_u16)[:, :, None]
        norm = (blocks / sc_eff).reshape(rn, padded_cols)[:, :cols]
        clamped = np.where(
            np.isnan(norm),
            norm,
            np.clip(norm, np.float32(-FP8_E4M3_MAX), np.float32(FP8_E4M3_MAX)),
        )
        fp8_out[r0:r1] = float32_to_fp8_e4m3_u8_numpy(clamped)

    return fp8_out, scales_out


def _select_top3_from_counts16_2d(counts: np.ndarray) -> np.ndarray:
    """Deterministic Top-3 selection over 16 4-bit exponents matching ``(-count[e], e)``."""
    rn = counts.shape[0]
    tie_bias = 15 - np.arange(16, dtype=np.int64)
    scores = (counts.astype(np.int64) << np.int64(8)) + tie_bias[None, :]
    row_ar = np.arange(rn)
    d0 = np.argmax(scores, axis=1)
    scores[row_ar, d0] = -1
    d1 = np.argmax(scores, axis=1)
    scores[row_ar, d1] = -1
    d2 = np.argmax(scores, axis=1)
    return np.stack((d0, d1, d2), axis=1).astype(np.uint8)


def _pack_escape_nibbles_numpy(nibbles_u8: np.ndarray) -> bytes:
    num_esc = int(nibbles_u8.size)
    if num_esc == 0:
        return b""
    if (num_esc & 1) == 1:
        padded = np.zeros(num_esc + 1, dtype=np.uint8)
        padded[:num_esc] = nibbles_u8 & np.uint8(0xF)
    else:
        padded = (nibbles_u8 & np.uint8(0xF)).astype(np.uint8, copy=False)
    packed = padded[0::2] | (padded[1::2] << np.uint8(4))
    return np.ascontiguousarray(packed, dtype=np.uint8).tobytes()


def _unpack_escape_nibbles_numpy(buf: bytes, num_esc: int) -> np.ndarray:
    expected_bytes = (num_esc + 1) // 2
    if len(buf) != expected_bytes:
        raise ValueError(
            f"escape_exps byte length mismatch: expected {expected_bytes} bytes "
            f"for {num_esc} escapes, got {len(buf)}"
        )
    if num_esc == 0:
        return np.empty((0,), dtype=np.uint8)
    raw = np.frombuffer(buf, dtype=np.uint8)
    if (num_esc & 1) == 1 and int((raw[-1] >> np.uint8(4)) & np.uint8(0xF)) != 0:
        raise ValueError("non-zero high-nibble padding in trailing odd escape_exps byte")
    out = np.empty(raw.size * 2, dtype=np.uint8)
    out[0::2] = raw & np.uint8(0xF)
    out[1::2] = (raw >> np.uint8(4)) & np.uint8(0xF)
    return out[:num_esc].copy()


@dataclass(frozen=True)
class BitmapFp8Encoded:
    """Single-pass ``bitmap_fp8`` encoded matrix with packed bitstreams and telemetry."""

    pack: BitmapFp8BlockPack
    sqnr_db: float
    top3_coverage: float
    escape_rate: float
    effective_bpw: float
    compression_ratio: float
    group_size: int
    per_row_dict: bool

    def bf16_tensor_keys(self, prefix: str = "") -> frozenset[str]:
        """Return tensor keys that ``write_safetensors_file`` must store as native ``BF16``."""
        p = f"{prefix}." if prefix else ""
        return frozenset({f"{p}{TENSOR_SUFFIX_GROUP_SCALES}"})

    def to_tensors(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Materialize 6 contiguous NumPy arrays ready for safetensors export."""
        p = f"{prefix}." if prefix else ""
        rows = self.pack.rows
        num_kb = self.pack.num_k_blocks
        num_sg = self.pack.num_scale_groups
        sm_bpb = self.pack.sign_mant_bytes_per_block
        bm_words = self.pack.bitmap_words_per_block

        if rows == 0 or self.pack.cols == 0:
            sm_arr = np.empty((rows, 0, sm_bpb), dtype=np.uint8)
            bm_arr = np.empty((rows, 0, bm_words), dtype=np.uint32)
            gs_arr = np.empty((rows, 0), dtype=np.float32)
        else:
            sm_arr = (
                np.frombuffer(self.pack.sign_mant, dtype=np.uint8)
                .copy()
                .reshape(rows, num_kb, sm_bpb)
            )
            bm_arr = (
                np.frombuffer(self.pack.exp_bitmap, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, bm_words)
            )
            gs_u16 = (
                np.frombuffer(self.pack.group_scales, dtype="<u2")
                .astype(np.uint16, copy=True)
                .reshape(rows, num_sg)
            )
            gs_arr = np.ascontiguousarray(bf16_u16_to_f32_numpy(gs_u16), dtype=np.float32)

        dict_raw = np.frombuffer(self.pack.exp_dict, dtype=np.uint8).copy()
        dict_arr = dict_raw.reshape(rows, 3) if self.per_row_dict else dict_raw.reshape(3)
        esc_arr = np.frombuffer(self.pack.escape_exps, dtype=np.uint8).copy()
        bo_arr = np.ascontiguousarray(self.pack.block_escape_offsets, dtype=np.uint32)

        return {
            f"{p}{TENSOR_SUFFIX_SIGN_MANT}": sm_arr,
            f"{p}{TENSOR_SUFFIX_EXP_BITMAP}": bm_arr,
            f"{p}{TENSOR_SUFFIX_EXP_DICT}": dict_arr,
            f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}": esc_arr,
            f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}": bo_arr,
            f"{p}{TENSOR_SUFFIX_GROUP_SCALES}": gs_arr,
        }

    def to_torch_tensors(
        self,
        prefix: str = "",
        *,
        device: Any = "cpu",
        pin_memory: bool = False,
    ) -> dict[str, Any]:
        """Materialize 6 contiguous PyTorch tensors (``group_scales`` in native ``bfloat16``)."""
        from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight  # noqa: PLC0415

        gpu_w = BitmapFp8GpuWeight.from_pack(self.pack, device=device)
        if pin_memory:
            gpu_w = gpu_w.pin_memory()
        return gpu_w.to_tensors(prefix=prefix)

    def to_flat_arena(
        self,
        *,
        device: Any = "cpu",
        pin_memory: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        """Export a single 128B-aligned contiguous ``uint8`` arena tensor + view metadata.

        Designed for ``video-shard-studio`` style block/layer streaming offload: moving the entire
        ``bitmap_fp8`` layer from pinned CPU RAM to GPU requires only a SINGLE
        ``arena.to(device, non_blocking=True)`` call with zero per-plane kernel/copy overhead.
        """
        from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight  # noqa: PLC0415

        gpu_w = BitmapFp8GpuWeight.from_pack(self.pack, device=device)
        arena, meta = gpu_w.to_flat_arena()
        if pin_memory and hasattr(arena, "pin_memory") and not arena.is_cuda:
            arena = arena.pin_memory()
        return arena, meta


def pack_bitmap_fp8_numpy(
    weight_or_fp8_u8: np.ndarray,
    *,
    group_scales: np.ndarray | None = None,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapFp8BlockPack:
    """Vectorized NumPy 1D K-block ``bitmap_fp8`` packer byte-exact with ``bitloom_core``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    arr = np.asarray(weight_or_fp8_u8)
    if arr.ndim != 2:
        raise ValueError(f"bitmap_fp8 encoder expects a 2D matrix, got shape {arr.shape}")

    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    if arr.dtype == np.uint8:
        fp8_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        num_sg = (cols + group_size - 1) // group_size if (rows > 0 and cols > 0) else 0
        if group_scales is None:
            scales_u16 = np.full((rows, num_sg), np.uint16(0x3F80), dtype=np.uint16)
        else:
            gs_in = np.asarray(group_scales)
            if gs_in.shape != (rows, num_sg):
                raise ValueError(f"group_scales shape {gs_in.shape} != expected ({rows}, {num_sg})")
            if gs_in.dtype == np.uint16:
                scales_u16 = np.ascontiguousarray(gs_in, dtype="<u2").view(np.uint16)
            elif gs_in.dtype == np.int16:
                scales_u16 = np.ascontiguousarray(gs_in).view(np.uint16)
            elif np.issubdtype(gs_in.dtype, np.floating):
                scales_u16 = float32_to_bf16_u16(gs_in).view(np.uint16)
            else:
                raise TypeError(f"Unsupported group_scales dtype: {gs_in.dtype}")
    else:
        if group_scales is not None:
            raise ValueError(
                "group_scales may only be passed when weight_or_fp8_u8 is raw uint8 FP8 codes"
            )
        fp8_u8, scales_u16 = quantize_fp8_e4m3_group_numpy(arr, group_size=group_size)

    if rows == 0 or cols == 0:
        empty_dict = bytes([0, 1, 2]) * rows if per_row_dict else bytes([0, 1, 2])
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

    num_k_blocks = (cols + k_group - 1) // k_group
    cols_p = num_k_blocks * k_group
    num_blocks = rows * num_k_blocks
    sm_bytes_per_block = k_group // 2
    bm_bytes_per_block = (k_group // 16) * 4

    global_dict: np.ndarray | None = None
    if not per_row_dict:
        g_counts = np.zeros(16, dtype=np.int64)
        for r0 in range(0, rows, _ROW_CHUNK):
            sub_u8 = fp8_u8[r0 : min(r0 + _ROW_CHUNK, rows)]
            sub_exps = (sub_u8 >> np.uint8(3)) & np.uint8(0xF)
            g_counts += np.bincount(sub_exps.ravel(), minlength=16)
        global_dict = _select_top3_from_counts16_2d(g_counts[None, :])[0]
        dict_out = global_dict.tobytes()
    else:
        dict_buf = np.empty((rows, 3), dtype=np.uint8)

    sm_out = np.empty((num_blocks, sm_bytes_per_block), dtype=np.uint8)
    bm_out = np.empty((num_blocks, bm_bytes_per_block), dtype=np.uint8)
    esc_nibble_parts: list[np.ndarray] = []
    block_esc_counts = np.empty(num_blocks, dtype=np.int64)

    for r0 in range(0, rows, _ROW_CHUNK):
        r1 = min(r0 + _ROW_CHUNK, rows)
        rn = r1 - r0
        sub_u8 = fp8_u8[r0:r1]
        sub_exps = (sub_u8 >> np.uint8(3)) & np.uint8(0xF)
        sub_sm4 = ((sub_u8 >> np.uint8(4)) & np.uint8(0x8)) | (sub_u8 & np.uint8(0x7))

        if per_row_dict:
            row_idx = np.repeat(np.arange(rn, dtype=np.int64), cols)
            flat_bins = row_idx * 16 + sub_exps.ravel().astype(np.int64)
            rcounts = np.bincount(flat_bins, minlength=rn * 16).reshape(rn, 16)
            sub_dict = _select_top3_from_counts16_2d(rcounts)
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
            sm_pad[:, :cols] = sub_sm4
            codes_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            codes_pad[:, :cols] = codes
            exps_pad = np.zeros((rn, cols_p), dtype=np.uint8)
            exps_pad[:, :cols] = sub_exps
        else:
            sm_pad = sub_sm4
            codes_pad = codes
            exps_pad = sub_exps

        b0 = r0 * num_k_blocks
        b1 = r1 * num_k_blocks

        sm_blk = sm_pad.reshape(rn * num_k_blocks, k_group)
        sm_out[b0:b1] = sm_blk[:, 0::2] | (sm_blk[:, 1::2] << np.uint8(4))

        codes_blk = codes_pad.reshape(rn * num_k_blocks, k_group)
        bm_out[b0:b1] = (
            codes_blk[:, 0::4]
            | (codes_blk[:, 1::4] << np.uint8(2))
            | (codes_blk[:, 2::4] << np.uint8(4))
            | (codes_blk[:, 3::4] << np.uint8(6))
        )

        is_esc_blk = codes_blk == np.uint8(BITMAP_ESCAPE_CODE)
        block_esc_counts[b0:b1] = np.count_nonzero(is_esc_blk, axis=1)
        esc_nibble_parts.append(np.compress(is_esc_blk.ravel(), exps_pad.ravel()))

    if per_row_dict:
        dict_out = dict_buf.tobytes()

    all_esc_nibbles = (
        np.concatenate(esc_nibble_parts, axis=0)
        if len(esc_nibble_parts) > 1
        else (esc_nibble_parts[0] if esc_nibble_parts else np.empty((0,), dtype=np.uint8))
    )
    offsets = np.empty(num_blocks + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(block_esc_counts, out=offsets[1:])
    gs_le = np.ascontiguousarray(scales_u16, dtype="<u2")

    return BitmapFp8BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        group_size=group_size,
        per_row_dict=per_row_dict,
        sign_mant=sm_out.tobytes(),
        exp_bitmap=bm_out.tobytes(),
        exp_dict=dict_out,
        escape_exps=_pack_escape_nibbles_numpy(all_esc_nibbles),
        block_escape_offsets=tuple(int(x) for x in offsets.tolist()),
        group_scales=gs_le.tobytes(),
    )


def unpack_bitmap_fp8_codes_numpy(pack: BitmapFp8BlockPack) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy unpacker returning exact ``(fp8_u8 [N, K], group_scales_u16 [N, G])``."""
    if pack.k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {pack.k_group}")
    if pack.group_size <= 0:
        raise ValueError(f"group_size must be positive, got {pack.group_size}")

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
            or pack.group_scales != b""
            or pack.block_escape_offsets != (0,)
        ):
            raise ValueError("corrupt empty BitmapFp8BlockPack")
        return np.empty((rows, cols), dtype=np.uint8), np.empty((rows, 0), dtype=np.uint16)

    num_k_blocks = pack.num_k_blocks
    num_scale_groups = pack.num_scale_groups
    num_blocks = pack.num_blocks
    cols_p = num_k_blocks * pack.k_group
    sm_bytes_per_block = pack.sign_mant_bytes_per_block
    bm_bytes_per_block = pack.bitmap_words_per_block * 4

    if len(pack.sign_mant) != num_blocks * sm_bytes_per_block:
        raise ValueError("sign_mant byte length mismatch")
    if len(pack.exp_bitmap) != num_blocks * bm_bytes_per_block:
        raise ValueError("exp_bitmap byte length mismatch")
    if len(pack.block_escape_offsets) != num_blocks + 1:
        raise ValueError("block_escape_offsets length mismatch")
    if len(pack.group_scales) != rows * num_scale_groups * 2:
        raise ValueError("group_scales byte length mismatch")

    raw_bm = np.frombuffer(pack.exp_bitmap, dtype=np.uint8)
    codes = np.empty(raw_bm.size * 4, dtype=np.uint8)
    codes[0::4] = raw_bm & np.uint8(0x3)
    codes[1::4] = (raw_bm >> np.uint8(2)) & np.uint8(0x3)
    codes[2::4] = (raw_bm >> np.uint8(4)) & np.uint8(0x3)
    codes[3::4] = (raw_bm >> np.uint8(6)) & np.uint8(0x3)
    codes_blocks = codes.reshape(num_blocks, pack.k_group)

    is_esc_blocks = codes_blocks == np.uint8(BITMAP_ESCAPE_CODE)
    total_esc = int(np.count_nonzero(is_esc_blocks))
    if int(pack.block_escape_offsets[-1]) != total_esc:
        raise ValueError(
            f"block_escape_offsets[-1]={pack.block_escape_offsets[-1]} != "
            f"exp_bitmap escape count {total_esc}"
        )
    esc_exps = _unpack_escape_nibbles_numpy(pack.escape_exps, total_esc)

    expected_offsets = np.empty(num_blocks + 1, dtype=np.int64)
    expected_offsets[0] = 0
    np.cumsum(np.count_nonzero(is_esc_blocks, axis=1), out=expected_offsets[1:])
    if tuple(int(x) for x in expected_offsets.tolist()) != tuple(pack.block_escape_offsets):
        raise ValueError("block_escape_offsets do not match per-block escape counts in exp_bitmap")

    raw_sm = np.frombuffer(pack.sign_mant, dtype=np.uint8)
    sm4_flat = np.empty(raw_sm.size * 2, dtype=np.uint8)
    sm4_flat[0::2] = raw_sm & np.uint8(0xF)
    sm4_flat[1::2] = (raw_sm >> np.uint8(4)) & np.uint8(0xF)
    sm4_padded = sm4_flat.reshape(rows, cols_p)
    codes_padded = codes.reshape(rows, cols_p)
    if cols_p > cols:
        if bool(np.any(sm4_padded[:, cols:] != 0)) or bool(np.any(codes_padded[:, cols:] != 0)):
            raise ValueError("non-zero K-tail padding detected in sign_mant or exp_bitmap")

    dict_raw = np.frombuffer(pack.exp_dict, dtype=np.uint8)
    if bool(np.any(dict_raw > np.uint8(0xF))):
        raise ValueError("exp_dict entry exceeds 4-bit FP8 exponent range [0, 15]")
    safe_codes = np.minimum(codes_padded, np.uint8(2))
    if pack.per_row_dict:
        dict_2d = dict_raw.reshape(rows, 3)
        exps_padded = np.take_along_axis(dict_2d, safe_codes, axis=1)
    else:
        exps_padded = dict_raw[safe_codes]

    exps_flat = exps_padded.ravel()
    exps_flat[is_esc_blocks.ravel()] = esc_exps

    sm4_valid = sm4_padded[:, :cols]
    exp_valid = exps_padded[:, :cols]
    fp8_u8 = (
        ((sm4_valid & np.uint8(0x8)) << np.uint8(4))
        | (exp_valid << np.uint8(3))
        | (sm4_valid & np.uint8(0x7))
    )
    scales_u16 = (
        np.frombuffer(pack.group_scales, dtype="<u2")
        .astype(np.uint16, copy=True)
        .reshape(rows, num_scale_groups)
    )
    return np.ascontiguousarray(fp8_u8, dtype=np.uint8), scales_u16


def unpack_bitmap_fp8_numpy(
    pack: BitmapFp8BlockPack,
    *,
    dequantize: bool = True,
) -> np.ndarray:
    """Unpack ``BitmapFp8BlockPack`` to raw ``uint8`` FP8 bytes or dequantized ``float32``."""
    fp8_u8, scales_u16 = unpack_bitmap_fp8_codes_numpy(pack)
    if not dequantize:
        return fp8_u8
    if pack.rows == 0 or pack.cols == 0:
        return np.empty((pack.rows, pack.cols), dtype=np.float32)

    fp8_f32 = fp8_e4m3_u8_to_float32_numpy(fp8_u8)
    scales_f32 = bf16_u16_to_f32_numpy(scales_u16)
    expanded_scales = np.repeat(scales_f32, pack.group_size, axis=1)[:, : pack.cols]
    return np.ascontiguousarray(fp8_f32 * expanded_scales, dtype=np.float32)


def _encode_bitmap_fp8_gpu(
    weight: Any,
    *,
    group_scales: Any | None,
    group_size: int,
    k_group: int,
    per_row_dict: bool,
    resolved_device: str,
) -> BitmapFp8Encoded:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import (  # noqa: PLC0415
        pack_bitmap_fp8_for_gpu,
        unpack_bitmap_fp8_from_gpu,
    )
    from bitloom_kernels.quantize import compute_sqnr_db_torch  # noqa: PLC0415

    torch_dev = torch.device(resolved_device)
    with torch.no_grad():
        if _is_torch_tensor(weight):
            w_gpu = weight.detach().to(device=torch_dev)
        else:
            arr = np.asarray(weight)
            if arr.dtype == np.uint8:
                w_gpu = torch.as_tensor(
                    np.ascontiguousarray(arr), dtype=torch.uint8, device=torch_dev
                )
            elif arr.dtype in (np.uint16, np.int16):
                w_gpu = torch.as_tensor(
                    np.ascontiguousarray(arr).view(np.int16), dtype=torch.int16, device=torch_dev
                ).view(torch.bfloat16)
            else:
                w_gpu = torch.as_tensor(
                    np.ascontiguousarray(arr, dtype=np.float32),
                    dtype=torch.float32,
                    device=torch_dev,
                )

        gs_gpu = None
        if group_scales is not None:
            if _is_torch_tensor(group_scales):
                gs_gpu = group_scales.detach().to(device=torch_dev, dtype=torch.bfloat16)
            else:
                gs_arr = np.asarray(group_scales)
                if gs_arr.dtype in (np.uint16, np.int16):
                    gs_gpu = torch.as_tensor(
                        np.ascontiguousarray(gs_arr).view(np.int16),
                        dtype=torch.int16,
                        device=torch_dev,
                    ).view(torch.bfloat16)
                else:
                    gs_gpu = torch.as_tensor(
                        np.ascontiguousarray(gs_arr, dtype=np.float32),
                        dtype=torch.float32,
                        device=torch_dev,
                    ).to(torch.bfloat16)

        packed_gpu = pack_bitmap_fp8_for_gpu(
            w_gpu,
            group_scales=gs_gpu,
            group_size=group_size,
            k_group=k_group,
            per_row_dict=per_row_dict,
        )
        recon_gpu = unpack_bitmap_fp8_from_gpu(packed_gpu, dequantize=True, out_dtype=torch.float32)
        if w_gpu.dtype == torch.uint8:
            ref_f8 = w_gpu.view(torch.float8_e4m3fn).to(torch.float32)
            sc_exp = packed_gpu.group_scales.to(torch.float32).repeat_interleave(group_size, dim=1)[
                :, : packed_gpu.in_features
            ]
            ref_gpu = ref_f8 * sc_exp
        elif w_gpu.dtype == torch.float8_e4m3fn:
            sc_exp = packed_gpu.group_scales.to(torch.float32).repeat_interleave(group_size, dim=1)[
                :, : packed_gpu.in_features
            ]
            ref_gpu = w_gpu.to(torch.float32) * sc_exp
        else:
            ref_gpu = w_gpu.to(torch.float32)

        sqnr = (
            compute_sqnr_db_torch(ref_gpu, recon_gpu)
            if packed_gpu.num_elements > 0
            else float("inf")
        )

        sm_bytes = packed_gpu.sign_mant.detach().cpu().contiguous().numpy().tobytes()
        bm_u32 = _torch_u32_to_numpy(packed_gpu.exp_bitmap)
        bm_bytes = np.ascontiguousarray(bm_u32, dtype="<u4").tobytes()
        ed_bytes = packed_gpu.exp_dict.detach().cpu().contiguous().numpy().tobytes()
        ee_bytes = packed_gpu.escape_exps.detach().cpu().contiguous().numpy().tobytes()
        bo_u32 = _torch_u32_to_numpy(packed_gpu.block_escape_offsets)
        gs_u16 = (
            packed_gpu.group_scales.detach()
            .cpu()
            .contiguous()
            .view(torch.int16)
            .numpy()
            .view(np.uint16)
        )
        gs_bytes = np.ascontiguousarray(gs_u16, dtype="<u2").tobytes()
        rows, cols = packed_gpu.out_features, packed_gpu.in_features
        del w_gpu, gs_gpu, packed_gpu, recon_gpu, ref_gpu

    pack = BitmapFp8BlockPack(
        rows=rows,
        cols=cols,
        k_group=k_group,
        group_size=group_size,
        per_row_dict=per_row_dict,
        sign_mant=sm_bytes,
        exp_bitmap=bm_bytes,
        exp_dict=ed_bytes,
        escape_exps=ee_bytes,
        block_escape_offsets=tuple(int(x) for x in bo_u32.tolist()),
        group_scales=gs_bytes,
    )
    return BitmapFp8Encoded(
        pack=pack,
        sqnr_db=sqnr,
        top3_coverage=pack.top3_coverage,
        escape_rate=pack.escape_rate,
        effective_bpw=pack.effective_bpw(),
        compression_ratio=pack.compression_ratio(),
        group_size=group_size,
        per_row_dict=per_row_dict,
    )


def encode_bitmap_fp8(
    weight: Any,
    *,
    group_scales: Any | None = None,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
    device: str = "auto",
) -> BitmapFp8Encoded:
    """Encode a 2D float/BF16 or raw ``FP8 E4M3`` matrix into ``BitmapFp8Encoded``."""
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    if _is_torch_tensor(weight) and str(device).strip().lower() == "auto":
        resolved_device = str(weight.device) if weight.is_cuda else resolve_pack_device("auto")
    else:
        resolved_device = resolve_pack_device(device)

    if resolved_device != "cpu":
        return _encode_bitmap_fp8_gpu(
            weight,
            group_scales=group_scales,
            group_size=group_size,
            k_group=k_group,
            per_row_dict=per_row_dict,
            resolved_device=resolved_device,
        )

    if _is_torch_tensor(weight):
        import torch  # noqa: PLC0415

        if weight.dtype == torch.float8_e4m3fn:
            w_np = weight.detach().cpu().contiguous().view(torch.uint8).numpy()
        elif weight.dtype == torch.uint8:
            w_np = weight.detach().cpu().contiguous().numpy()
        else:
            w_np = weight.detach().to(torch.float32).cpu().contiguous().numpy()
    else:
        w_np = np.asarray(weight)

    gs_np: np.ndarray | None = None
    if group_scales is not None:
        if _is_torch_tensor(group_scales):
            import torch  # noqa: PLC0415

            gs_np = (
                group_scales.detach()
                .to(torch.bfloat16)
                .cpu()
                .contiguous()
                .view(torch.int16)
                .numpy()
                .view(np.uint16)
            )
        else:
            gs_np = np.asarray(group_scales)

    pack = pack_bitmap_fp8_numpy(
        w_np,
        group_scales=gs_np,
        group_size=group_size,
        k_group=k_group,
        per_row_dict=per_row_dict,
    )
    if pack.num_elements == 0:
        sqnr = float("inf")
    elif w_np.dtype == np.uint8:
        sqnr = float("inf")
    else:
        if w_np.dtype in (np.uint16, np.int16):
            ref_f32 = bf16_u16_to_f32_numpy(w_np.view(np.uint16))
        else:
            ref_f32 = np.asarray(w_np, dtype=np.float32)
        recon_f32 = unpack_bitmap_fp8_numpy(pack, dequantize=True)
        sqnr = compute_sqnr_db(ref_f32, recon_f32)

    return BitmapFp8Encoded(
        pack=pack,
        sqnr_db=sqnr,
        top3_coverage=pack.top3_coverage,
        escape_rate=pack.escape_rate,
        effective_bpw=pack.effective_bpw(),
        compression_ratio=pack.compression_ratio(),
        group_size=group_size,
        per_row_dict=per_row_dict,
    )


def decode_bitmap_fp8(encoded: BitmapFp8Encoded, *, as_fp8_u8: bool = False) -> np.ndarray:
    """Decode ``BitmapFp8Encoded`` back to raw ``uint8`` FP8 E4M3 codes or ``float32``."""
    return unpack_bitmap_fp8_numpy(encoded.pack, dequantize=not as_fp8_u8)
