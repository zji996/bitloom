"""Packing, unpacking, and arena codec helpers for single-pass ``bitmap_fp8`` (SM86+).

All ``torch`` imports are strictly deferred so the pure-CPU workspace gate runs without PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from bitloom_core.bitmap import BITMAP_ESCAPE_CODE
from bitloom_core.bitmap_fp8 import BITMAP_FP8_GROUP_SIZE, FP8_E4M3_MAX, BitmapFp8BlockPack
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_GROUP_SCALES,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

    from bitloom_kernels.bitmap_fp8 import BitmapFp8BlockArena, BitmapFp8GpuWeight

_GPU_ROW_CHUNK = 16384
_ARENA_ALIGN = 128

_ARENA_FIELD_ORDER: tuple[str, ...] = (
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_GROUP_SCALES,
)


def _align_up(offset: int, align: int = _ARENA_ALIGN) -> int:
    return ((offset + align - 1) // align) * align


def _quantize_to_fp8_e4m3_group_torch(
    weight: torch.Tensor,
    *,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float/BF16 PyTorch matrix to ``(fp8_u8 [N, K], group_scales_bf16 [N, G])``."""
    import torch  # noqa: PLC0415

    n_rows, k_cols = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    if n_rows == 0 or k_cols == 0:
        return (
            torch.empty((n_rows, k_cols), dtype=torch.uint8, device=device),
            torch.empty((n_rows, 0), dtype=torch.bfloat16, device=device),
        )

    num_groups = (k_cols + group_size - 1) // group_size
    pad = num_groups * group_size - k_cols
    fp8_u8_out = torch.empty((n_rows, k_cols), dtype=torch.uint8, device=device)
    scales_out = torch.empty((n_rows, num_groups), dtype=torch.bfloat16, device=device)
    min_pos_bf16 = torch.tensor(0x0080, dtype=torch.int16, device=device).view(torch.bfloat16)

    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        rn = r1 - r0
        w_sub = weight[r0:r1].to(dtype=torch.float32)
        if pad > 0:
            w_pad = torch.nn.functional.pad(w_sub, (0, pad), mode="constant", value=0.0)
        else:
            w_pad = w_sub

        blocks = w_pad.reshape(rn, num_groups, group_size)
        has_nan = torch.isnan(blocks).any(dim=-1)
        safe_abs = torch.where(torch.isnan(blocks), torch.zeros_like(blocks), blocks.abs())
        amax = safe_abs.amax(dim=-1)

        scale_raw = torch.where(
            (~has_nan) & (amax > 0.0),
            amax / FP8_E4M3_MAX,
            torch.ones_like(amax),
        )
        sc_bf16 = scale_raw.to(dtype=torch.bfloat16)
        sc_bf16 = torch.where(
            (~has_nan) & (amax > 0.0) & (sc_bf16 == 0),
            min_pos_bf16,
            sc_bf16,
        )
        scales_out[r0:r1] = sc_bf16

        sc_eff = sc_bf16.to(dtype=torch.float32).unsqueeze(-1)
        norm = (blocks / sc_eff).reshape(rn, num_groups * group_size)[:, :k_cols]
        clamped = torch.where(
            torch.isnan(norm),
            norm,
            norm.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
        )
        fp8_u8_out[r0:r1] = clamped.to(dtype=torch.float8_e4m3fn).view(torch.uint8)

    return fp8_u8_out, scales_out


def pack_bitmap_fp8_for_gpu(
    weight: torch.Tensor,
    *,
    group_scales: torch.Tensor | None = None,
    group_size: int = BITMAP_FP8_GROUP_SIZE,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> BitmapFp8GpuWeight:
    """Pack a ``[N, K]`` BF16/FP16/FP32 or raw ``float8_e4m3fn``/``uint8`` matrix for SM86 GPU.

    - When ``weight`` is ``torch.float8_e4m3fn`` or ``torch.uint8``, packs the FP8 codewords
      0-bit losslessly (using ``group_scales`` if provided, else unit ``1.0`` BF16 scales).
    - When ``weight`` is ``bfloat16``/``float16``/``float32``, performs single-pass per-group
      (``group_size=128``) BF16-scaled ``float8_e4m3fn`` quantization and packs 0-bit losslessly.
    - Matches ``bitloom_core.bitmap_fp8`` and ``bitloom_packer.encoders.bitmap_fp8`` byte-for-byte.
    """
    import torch  # noqa: PLC0415

    from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight  # noqa: PLC0415

    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {tuple(weight.shape)}")

    n_rows, k_cols = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    sm_bytes_per_block = k_group // 2
    bm_words_per_block = k_group // 16

    if weight.dtype == torch.float8_e4m3fn:
        fp8_u8 = weight.contiguous().view(torch.uint8)
        is_prequant = True
    elif weight.dtype == torch.uint8:
        fp8_u8 = weight.contiguous()
        is_prequant = True
    elif weight.is_floating_point():
        if group_scales is not None:
            raise ValueError(
                "group_scales may only be provided when weight is float8_e4m3fn or uint8"
            )
        fp8_u8, scales_bf16 = _quantize_to_fp8_e4m3_group_torch(weight, group_size=group_size)
        is_prequant = False
    else:
        raise TypeError(
            f"pack_bitmap_fp8_for_gpu expects float/bfloat16/float8_e4m3fn/uint8 tensor, "
            f"got dtype {weight.dtype}"
        )

    if n_rows == 0 or k_cols == 0:
        base_dict = torch.tensor([0, 1, 2], dtype=torch.uint8, device=device)
        empty_dict = (
            base_dict.unsqueeze(0).expand(n_rows, 3).contiguous() if per_row_dict else base_dict
        )
        return BitmapFp8GpuWeight(
            sign_mant=torch.empty(
                (n_rows, 0, sm_bytes_per_block), dtype=torch.uint8, device=device
            ),
            exp_bitmap=torch.empty(
                (n_rows, 0, bm_words_per_block), dtype=torch.uint32, device=device
            ),
            exp_dict=empty_dict,
            escape_exps=torch.empty((0,), dtype=torch.uint8, device=device),
            block_escape_offsets=torch.zeros((1,), dtype=torch.uint32, device=device),
            group_scales=torch.empty((n_rows, 0), dtype=torch.bfloat16, device=device),
            out_features=n_rows,
            in_features=k_cols,
            k_group=k_group,
            group_size=group_size,
            _num_escapes_cached=0,
        )

    num_scale_groups = (k_cols + group_size - 1) // group_size
    if is_prequant:
        if group_scales is None:
            scales_bf16 = torch.ones(
                (n_rows, num_scale_groups), dtype=torch.bfloat16, device=device
            )
        else:
            if (
                group_scales.ndim != 2
                or int(group_scales.shape[0]) != n_rows
                or int(group_scales.shape[1]) not in (num_scale_groups, 1)
            ):
                raise ValueError(
                    f"group_scales shape {tuple(group_scales.shape)} incompatible with "
                    f"({n_rows}, {num_scale_groups})"
                )
            scales_bf16 = group_scales.to(device=device, dtype=torch.bfloat16).contiguous()

    num_k_blocks = (k_cols + k_group - 1) // k_group
    k_padded = num_k_blocks * k_group
    tie_bias = 15 - torch.arange(16, dtype=torch.int64, device=device)
    shifts = torch.arange(16, dtype=torch.int64, device=device) * 2

    global_dict: torch.Tensor | None = None
    if not per_row_dict:
        g_counts = torch.zeros((16,), dtype=torch.int64, device=device)
        for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
            sub_u8 = fp8_u8[r0 : min(r0 + _GPU_ROW_CHUNK, n_rows)].to(torch.int32)
            sub_exps = ((sub_u8 >> 3) & 0xF).reshape(-1)
            g_counts += torch.bincount(sub_exps, minlength=16).to(torch.int64)
        g_scores = (g_counts << 8) + tie_bias
        top3_idx = torch.topk(g_scores, k=3, largest=True, sorted=True).indices
        global_dict = top3_idx.to(torch.uint8).contiguous()
        exp_dict_out = global_dict
    else:
        exp_dict_out = torch.empty((n_rows, 3), dtype=torch.uint8, device=device)

    sign_mant_out = torch.empty(
        (n_rows, num_k_blocks, sm_bytes_per_block), dtype=torch.uint8, device=device
    )
    exp_bitmap_out = torch.empty(
        (n_rows, num_k_blocks, bm_words_per_block), dtype=torch.uint32, device=device
    )
    esc_parts: list[torch.Tensor] = []
    block_counts_out = torch.empty((n_rows * num_k_blocks,), dtype=torch.int64, device=device)

    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        rn = r1 - r0
        sub_u8_i32 = fp8_u8[r0:r1].to(torch.int32)
        sub_exps_i64 = ((sub_u8_i32 >> 3) & 0xF).to(torch.int64)
        sub_exps_u8 = sub_exps_i64.to(torch.uint8)
        sub_sm4 = (((sub_u8_i32 >> 4) & 0x8) | (sub_u8_i32 & 0x7)).to(torch.uint8)

        if per_row_dict:
            rcounts = torch.zeros((rn, 16), dtype=torch.int64, device=device)
            ones = torch.ones((rn, k_cols), dtype=torch.int64, device=device)
            rcounts.scatter_add_(1, sub_exps_i64, ones)
            rscores = (rcounts << 8) + tie_bias.unsqueeze(0)
            sub_dict = torch.topk(rscores, k=3, dim=1, largest=True, sorted=True).indices.to(
                torch.uint8
            )
            exp_dict_out[r0:r1] = sub_dict
            d0 = sub_dict[:, 0:1]
            d1 = sub_dict[:, 1:2]
            d2 = sub_dict[:, 2:3]
        else:
            assert global_dict is not None
            d0 = global_dict[0]
            d1 = global_dict[1]
            d2 = global_dict[2]

        codes = torch.full((rn, k_cols), BITMAP_ESCAPE_CODE, dtype=torch.int64, device=device)
        codes = torch.where(sub_exps_u8 == d2, torch.full_like(codes, 2), codes)
        codes = torch.where(sub_exps_u8 == d1, torch.full_like(codes, 1), codes)
        codes = torch.where(sub_exps_u8 == d0, torch.zeros_like(codes), codes)

        if k_padded > k_cols:
            sm_pad = torch.zeros((rn, k_padded), dtype=torch.uint8, device=device)
            sm_pad[:, :k_cols] = sub_sm4
            codes_pad = torch.zeros((rn, k_padded), dtype=torch.int64, device=device)
            codes_pad[:, :k_cols] = codes
            exps_pad = torch.zeros((rn, k_padded), dtype=torch.uint8, device=device)
            exps_pad[:, :k_cols] = sub_exps_u8
        else:
            sm_pad = sub_sm4
            codes_pad = codes
            exps_pad = sub_exps_u8

        sm_3d = sm_pad.view(rn, num_k_blocks, sm_bytes_per_block, 2)
        sign_mant_out[r0:r1] = sm_3d[..., 0] | (sm_3d[..., 1] << 4)

        codes_4d = codes_pad.view(rn, num_k_blocks, bm_words_per_block, 16)
        exp_bitmap_out[r0:r1] = (codes_4d << shifts).sum(dim=-1).to(torch.uint32)

        is_esc = codes_pad == BITMAP_ESCAPE_CODE
        esc_parts.append(exps_pad[is_esc])
        b0 = r0 * num_k_blocks
        b1 = r1 * num_k_blocks
        block_counts_out[b0:b1] = is_esc.view(rn * num_k_blocks, k_group).sum(
            dim=-1, dtype=torch.int64
        )

    all_esc_nibbles = (
        torch.cat(esc_parts, dim=0).contiguous()
        if len(esc_parts) > 1
        else esc_parts[0].contiguous()
    )
    total_escapes = int(all_esc_nibbles.numel())
    if total_escapes == 0:
        escape_exps = torch.empty((0,), dtype=torch.uint8, device=device)
    else:
        if (total_escapes & 1) == 1:
            padded_esc = torch.cat(
                [all_esc_nibbles, torch.zeros((1,), dtype=torch.uint8, device=device)],
                dim=0,
            )
        else:
            padded_esc = all_esc_nibbles
        escape_exps = (padded_esc[0::2] | (padded_esc[1::2] << 4)).contiguous()

    offsets_i64 = torch.empty((n_rows * num_k_blocks + 1,), dtype=torch.int64, device=device)
    offsets_i64[0] = 0
    torch.cumsum(block_counts_out, dim=0, out=offsets_i64[1:])
    block_escape_offsets = offsets_i64.to(torch.uint32).contiguous()

    return BitmapFp8GpuWeight(
        sign_mant=sign_mant_out.contiguous(),
        exp_bitmap=exp_bitmap_out.contiguous(),
        exp_dict=exp_dict_out.contiguous(),
        escape_exps=escape_exps,
        block_escape_offsets=block_escape_offsets,
        group_scales=scales_bf16.contiguous(),
        out_features=n_rows,
        in_features=k_cols,
        k_group=k_group,
        group_size=group_size,
        _num_escapes_cached=total_escapes,
    )


def unpack_bitmap_fp8_from_gpu(
    packed: BitmapFp8GpuWeight,
    *,
    dequantize: bool = True,
    as_u8: bool = False,
    out_dtype: Any = None,
) -> torch.Tensor:
    """Reference 0-bit lossless FP8 unpacker & dequantizer for ``BitmapFp8GpuWeight``.

    - ``as_u8=True``: returns raw ``torch.uint8 [N, K]`` ``float8_e4m3fn`` codewords (0-bit exact).
    - ``dequantize=False`` (with ``as_u8=False``): returns ``torch.float8_e4m3fn [N, K]`` (0-ULP).
    - ``dequantize=True``: returns ``fp8.float() * group_scales.float()`` in ``out_dtype``
      (defaults to ``torch.float32``; pass ``out_dtype=torch.bfloat16`` for BF16).
    """
    import torch  # noqa: PLC0415

    n_rows = packed.out_features
    k_cols = packed.in_features
    device = packed.sign_mant.device
    resolved_out_dtype = torch.float32 if out_dtype is None else out_dtype

    if n_rows == 0 or k_cols == 0:
        if as_u8:
            dt = torch.uint8
        elif not dequantize:
            dt = torch.float8_e4m3fn
        else:
            dt = resolved_out_dtype
        return torch.empty((n_rows, k_cols), dtype=dt, device=device)

    num_k_blocks = int(packed.sign_mant.shape[1])
    k_group = packed.k_group
    expected_offsets_len = n_rows * num_k_blocks + 1
    if (
        packed.block_escape_offsets.ndim != 1
        or int(packed.block_escape_offsets.numel()) != expected_offsets_len
    ):
        raise ValueError(
            f"block_escape_offsets must have shape ({expected_offsets_len},), "
            f"got {tuple(packed.block_escape_offsets.shape)}"
        )

    offsets_i64 = packed.block_escape_offsets.to(torch.int64)
    total_escapes = int(offsets_i64[-1].item())
    expected_esc_bytes = (total_escapes + 1) // 2
    if int(offsets_i64[0].item()) != 0 or int(packed.escape_exps.numel()) != expected_esc_bytes:
        raise ValueError(
            f"Corrupt block_escape_offsets sentinel: start={int(offsets_i64[0].item())}, "
            f"end={total_escapes} (expected {expected_esc_bytes} bytes), "
            f"escape_exps_bytes={int(packed.escape_exps.numel())}"
        )

    shifts = torch.arange(16, device=device, dtype=torch.int64) * 2
    dict_i32 = packed.exp_dict.to(torch.int32)
    if total_escapes > 0:
        ee_i32 = packed.escape_exps.to(torch.int32)
        esc_nibbles: torch.Tensor | None = torch.stack(
            (ee_i32 & 0xF, (ee_i32 >> 4) & 0xF), dim=-1
        ).reshape(-1)[:total_escapes]
    else:
        esc_nibbles = None

    raw_u8 = torch.empty((n_rows, k_cols), dtype=torch.uint8, device=device)
    blk_offsets_2d = offsets_i64[:-1].view(n_rows, num_k_blocks)

    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        rn = r1 - r0
        words_i64 = packed.exp_bitmap[r0:r1].to(torch.int64)
        codes = ((words_i64.unsqueeze(-1) >> shifts) & 0x3).reshape(rn, num_k_blocks, k_group)
        is_esc = codes == BITMAP_ESCAPE_CODE

        safe_codes = torch.clamp(codes, max=2)
        if dict_i32.ndim == 2:
            dict_exp = torch.gather(
                dict_i32[r0:r1], 1, safe_codes.reshape(rn, num_k_blocks * k_group)
            ).view(rn, num_k_blocks, k_group)
        else:
            dict_exp = dict_i32[safe_codes]

        if esc_nibbles is not None:
            local_idx = torch.cumsum(is_esc.to(torch.int64), dim=-1) - 1
            esc_indices = blk_offsets_2d[r0:r1].unsqueeze(-1) + local_idx
            safe_idx = torch.where(is_esc, esc_indices, torch.zeros_like(esc_indices))
            esc_vals = esc_nibbles[safe_idx]
            exps_pad = torch.where(is_esc, esc_vals, dict_exp)
        else:
            if bool(is_esc.any().item()):
                raise ValueError("Corrupt BitmapFp8GpuWeight: escape code found with empty stream")
            exps_pad = dict_exp

        sm_bytes = packed.sign_mant[r0:r1].to(torch.int32)
        sm4_pad = torch.stack((sm_bytes & 0xF, (sm_bytes >> 4) & 0xF), dim=-1).reshape(
            rn, num_k_blocks * k_group
        )
        sm4_valid = sm4_pad[:, :k_cols]
        exp_valid = exps_pad.reshape(rn, num_k_blocks * k_group)[:, :k_cols]
        u8_i32 = ((sm4_valid & 0x8) << 4) | ((exp_valid & 0xF) << 3) | (sm4_valid & 0x7)
        raw_u8[r0:r1] = u8_i32.to(torch.uint8)

    if as_u8:
        return raw_u8
    fp8_t = raw_u8.view(torch.float8_e4m3fn)
    if not dequantize:
        return fp8_t

    out_t = torch.empty((n_rows, k_cols), dtype=resolved_out_dtype, device=device)
    gs_is_per_channel = int(packed.group_scales.shape[1]) == 1 and k_cols > packed.group_size
    for r0 in range(0, n_rows, _GPU_ROW_CHUNK):
        r1 = min(r0 + _GPU_ROW_CHUNK, n_rows)
        gs_f32 = packed.group_scales[r0:r1].to(torch.float32)
        fp8_sub = fp8_t[r0:r1].to(torch.float32)
        if gs_is_per_channel:
            w_f32 = fp8_sub * gs_f32
        else:
            gs_exp = gs_f32.repeat_interleave(packed.group_size, dim=1)[:, :k_cols]
            w_f32 = fp8_sub * gs_exp
        out_t[r0:r1] = (
            w_f32 if resolved_out_dtype == torch.float32 else w_f32.to(resolved_out_dtype)
        )
    return out_t


def _pack_layer_planes_layout(
    planes: Mapping[str, Any],
    *,
    align: int,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Compute relative 128B-aligned byte offsets for the 6 planes of one ``bitmap_fp8`` layer."""
    slices_meta: dict[str, dict[str, Any]] = {}
    cursor = 0
    for suffix in _ARENA_FIELD_ORDER:
        t = planes[suffix]
        nbytes = int(t.numel() * t.element_size()) if hasattr(t, "numel") else int(t.nbytes)
        off = _align_up(cursor, align)
        slices_meta[suffix] = {
            "offset": off,
            "nbytes": nbytes,
            "shape": [int(d) for d in t.shape],
        }
        cursor = off + nbytes
    return slices_meta, _align_up(cursor, align)


def pack_bitmap_fp8_block_arena(
    layers: Mapping[str, BitmapFp8GpuWeight] | Sequence[tuple[str, BitmapFp8GpuWeight]],
    *,
    align: int = _ARENA_ALIGN,
    pin_memory: bool = False,
) -> BitmapFp8BlockArena:
    """Pack multiple ``BitmapFp8GpuWeight`` layers into ONE 128B-aligned contiguous block arena."""
    import torch  # noqa: PLC0415

    from bitloom_kernels.bitmap_fp8 import BitmapFp8BlockArena  # noqa: PLC0415

    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")

    items = list(layers.items()) if isinstance(layers, Mapping) else list(layers)
    if not items:
        raise ValueError("pack_bitmap_fp8_block_arena requires at least one layer")

    first_dev = items[0][1].sign_mant.device
    layer_entries: list[dict[str, Any]] = []
    copy_ops: list[tuple[int, int, torch.Tensor]] = []
    cursor = 0
    total_params = 0
    total_packed_bytes = 0
    total_escapes = 0

    for name, weight in items:
        if weight.sign_mant.device != first_dev:
            raise ValueError(
                f"All layers in a block arena must reside on the same device: "
                f"{name!r} is on {weight.sign_mant.device}, expected {first_dev}"
            )
        layer_off = _align_up(cursor, align)
        planes = weight.to_tensors()
        slices_meta, layer_nbytes = _pack_layer_planes_layout(planes, align=align)
        for suffix in _ARENA_FIELD_ORDER:
            t = planes[suffix].contiguous()
            s_info = slices_meta[suffix]
            nbytes = int(s_info["nbytes"])
            if nbytes > 0:
                copy_ops.append(
                    (layer_off + int(s_info["offset"]), nbytes, t.reshape(-1).view(torch.uint8))
                )
        layer_meta: dict[str, Any] = {
            "out_features": weight.out_features,
            "in_features": weight.in_features,
            "k_group": weight.k_group,
            "group_size": weight.group_size,
            "num_escapes": weight.num_escapes,
            "total_arena_bytes": layer_nbytes,
            "slices": slices_meta,
        }
        layer_entries.append(
            {
                "name": str(name),
                "offset": layer_off,
                "nbytes": layer_nbytes,
                "layer_meta": layer_meta,
            }
        )
        cursor = layer_off + layer_nbytes
        total_params += weight.num_elements
        total_packed_bytes += weight.total_bytes
        total_escapes += weight.num_escapes

    total_arena_bytes = _align_up(cursor, align)
    if pin_memory and first_dev.type == "cpu":
        arena = torch.zeros((total_arena_bytes,), dtype=torch.uint8, pin_memory=True)
    else:
        arena = torch.zeros((total_arena_bytes,), dtype=torch.uint8, device=first_dev)

    for abs_off, nbytes, flat_u8 in copy_ops:
        arena[abs_off : abs_off + nbytes].copy_(flat_u8)

    meta: dict[str, Any] = {
        "format": "bitmap_fp8_block_arena_v1",
        "align": align,
        "total_arena_bytes": total_arena_bytes,
        "total_params": total_params,
        "total_packed_bytes": total_packed_bytes,
        "total_escapes": total_escapes,
        "num_layers": len(layer_entries),
        "layers": layer_entries,
    }
    return BitmapFp8BlockArena(arena=arena, meta=meta)


def pack_bitmap_fp8_block_arena_numpy(
    packs: Mapping[str, BitmapFp8BlockPack] | Sequence[tuple[str, BitmapFp8BlockPack]],
    *,
    align: int = _ARENA_ALIGN,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy (zero-torch) 128B-aligned multi-layer ``bitmap_fp8`` block arena packer.

    Produces a 1D ``np.uint8`` buffer and JSON-serializable metadata byte-identical to
    ``pack_bitmap_fp8_block_arena`` so CPU-only tests and offline packers share the exact same
    physical binary layout as GPU ``BitmapFp8BlockArena``.
    """
    import numpy as np  # noqa: PLC0415

    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"align must be a positive power of two, got {align}")

    items = list(packs.items()) if isinstance(packs, Mapping) else list(packs)
    if not items:
        raise ValueError("pack_bitmap_fp8_block_arena_numpy requires at least one layer")

    layer_entries: list[dict[str, Any]] = []
    copy_ops: list[tuple[int, int, np.ndarray]] = []
    cursor = 0
    total_params = 0
    total_packed_bytes = 0
    total_escapes = 0

    for name, pack in items:
        layer_off = _align_up(cursor, align)
        rows, cols = pack.rows, pack.cols
        num_kb = pack.num_k_blocks
        num_sg = pack.num_scale_groups
        sm_bpb = pack.sign_mant_bytes_per_block
        bm_words = pack.bitmap_words_per_block

        sm_arr = (
            np.frombuffer(pack.sign_mant, dtype=np.uint8).reshape(rows, num_kb, sm_bpb)
            if (rows > 0 and cols > 0)
            else np.empty((rows, 0, sm_bpb), dtype=np.uint8)
        )
        bm_arr = (
            np.frombuffer(pack.exp_bitmap, dtype="<u4").reshape(rows, num_kb, bm_words)
            if (rows > 0 and cols > 0)
            else np.empty((rows, 0, bm_words), dtype="<u4")
        )
        dict_shape = (rows, 3) if pack.per_row_dict else (3,)
        ed_arr = np.frombuffer(pack.exp_dict, dtype=np.uint8).reshape(dict_shape)
        ee_arr = np.frombuffer(pack.escape_exps, dtype=np.uint8)
        bo_arr = np.asarray(pack.block_escape_offsets, dtype="<u4")
        gs_arr = (
            np.frombuffer(pack.group_scales, dtype="<u2").reshape(rows, num_sg)
            if (rows > 0 and cols > 0)
            else np.empty((rows, 0), dtype="<u2")
        )

        planes_np = {
            TENSOR_SUFFIX_SIGN_MANT: sm_arr,
            TENSOR_SUFFIX_EXP_BITMAP: bm_arr,
            TENSOR_SUFFIX_EXP_DICT: ed_arr,
            TENSOR_SUFFIX_ESCAPE_EXPS: ee_arr,
            TENSOR_SUFFIX_BLOCK_OFFSETS: bo_arr,
            TENSOR_SUFFIX_GROUP_SCALES: gs_arr,
        }
        slices_meta, layer_nbytes = _pack_layer_planes_layout(planes_np, align=align)
        for suffix in _ARENA_FIELD_ORDER:
            arr = np.ascontiguousarray(planes_np[suffix])
            s_info = slices_meta[suffix]
            nbytes = int(s_info["nbytes"])
            if nbytes > 0:
                copy_ops.append(
                    (layer_off + int(s_info["offset"]), nbytes, arr.view(np.uint8).ravel())
                )

        layer_meta: dict[str, Any] = {
            "out_features": rows,
            "in_features": cols,
            "k_group": pack.k_group,
            "group_size": pack.group_size,
            "num_escapes": pack.num_escapes,
            "total_arena_bytes": layer_nbytes,
            "slices": slices_meta,
        }
        layer_entries.append(
            {
                "name": str(name),
                "offset": layer_off,
                "nbytes": layer_nbytes,
                "layer_meta": layer_meta,
            }
        )
        cursor = layer_off + layer_nbytes
        total_params += pack.num_elements
        total_packed_bytes += pack.total_bytes
        total_escapes += pack.num_escapes

    total_arena_bytes = _align_up(cursor, align)
    arena = np.zeros((total_arena_bytes,), dtype=np.uint8)
    for abs_off, nbytes, flat_u8 in copy_ops:
        arena[abs_off : abs_off + nbytes] = flat_u8

    meta: dict[str, Any] = {
        "format": "bitmap_fp8_block_arena_v1",
        "align": align,
        "total_arena_bytes": total_arena_bytes,
        "total_params": total_params,
        "total_packed_bytes": total_packed_bytes,
        "total_escapes": total_escapes,
        "num_layers": len(layer_entries),
        "layers": layer_entries,
    }
    return arena, meta


def unpack_bitmap_fp8_block_arena_numpy(
    arena: np.ndarray,
    meta: Mapping[str, Any],
) -> dict[str, BitmapFp8BlockPack]:
    """Pure-NumPy (zero-torch) unpacker reconstructing per-layer ``BitmapFp8BlockPack`` objects."""
    import numpy as np  # noqa: PLC0415

    buf = np.asarray(arena)
    if buf.ndim != 1 or buf.dtype != np.uint8:
        raise ValueError("arena must be a 1D uint8 NumPy array")
    req_bytes = int(meta["total_arena_bytes"])
    if int(buf.size) < req_bytes:
        raise ValueError(f"arena size {int(buf.size)} < required {req_bytes}")

    out: dict[str, BitmapFp8BlockPack] = {}
    for entry in meta["layers"]:
        layer_off = int(entry["offset"])
        layer_nbytes = int(entry["nbytes"])
        layer_buf = buf[layer_off : layer_off + layer_nbytes]
        lmeta = entry["layer_meta"]
        slices = lmeta["slices"]

        def _slice_bytes(suffix: str, *, _lb: np.ndarray = layer_buf, _sl: Any = slices) -> bytes:
            info = _sl[suffix]
            off = int(info["offset"])
            nbytes = int(info["nbytes"])
            return _lb[off : off + nbytes].tobytes() if nbytes > 0 else b""

        ed_shape = tuple(int(d) for d in slices[TENSOR_SUFFIX_EXP_DICT]["shape"])
        bo_info = slices[TENSOR_SUFFIX_BLOCK_OFFSETS]
        bo_off = int(bo_info["offset"])
        bo_nbytes = int(bo_info["nbytes"])
        bo_u32 = np.frombuffer(layer_buf[bo_off : bo_off + bo_nbytes].tobytes(), dtype="<u4")

        out[str(entry["name"])] = BitmapFp8BlockPack(
            rows=int(lmeta["out_features"]),
            cols=int(lmeta["in_features"]),
            k_group=int(lmeta.get("k_group", 256)),
            group_size=int(lmeta.get("group_size", BITMAP_FP8_GROUP_SIZE)),
            per_row_dict=len(ed_shape) == 2,
            sign_mant=_slice_bytes(TENSOR_SUFFIX_SIGN_MANT),
            exp_bitmap=_slice_bytes(TENSOR_SUFFIX_EXP_BITMAP),
            exp_dict=_slice_bytes(TENSOR_SUFFIX_EXP_DICT),
            escape_exps=_slice_bytes(TENSOR_SUFFIX_ESCAPE_EXPS),
            block_escape_offsets=tuple(int(v) for v in bo_u32.tolist()),
            group_scales=_slice_bytes(TENSOR_SUFFIX_GROUP_SCALES),
        )
    return out
