"""Dense / bitmap / QAT Python op wrappers and FakeTensor registrations.

All PyTorch imports are deferred to keep the pure-CPU workspace gate free of `torch`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight
from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight
from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight, EscapeInt7V2GpuWeight
from bitloom_kernels.qat_mxfp4_cuda import QatMxfp4GpuWeight, QatMxfp4V2GpuWeight

if TYPE_CHECKING:
    import torch


def _ensure_escape_int6_ready() -> None:
    import bitloom_kernels.ops as _ops  # noqa: PLC0415

    if not _ops._OPS_READY:
        _ops.ensure_escape_int6_ops_registered()


def _ensure_bitmap_bf16_ready() -> None:
    import bitloom_kernels.ops as _ops  # noqa: PLC0415

    if not _ops._BITMAP_OPS_READY:
        _ops.ensure_bitmap_bf16_ops_registered()


def _ensure_qat_mxfp4_ready() -> None:
    import bitloom_kernels.ops as _ops  # noqa: PLC0415

    if not _ops._QAT_MXFP4_OPS_READY:
        _ops.ensure_qat_mxfp4_ops_registered()


def _ensure_bitmap_fp8_ready() -> None:
    import bitloom_kernels.ops as _ops  # noqa: PLC0415

    if not _ops._BITMAP_FP8_OPS_READY:
        _ops.ensure_bitmap_fp8_ops_registered()


@overload
def escape_int6_gemm(
    x: torch.Tensor,
    weight: EscapeInt6GpuWeight,
    *,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor: ...


@overload
def escape_int6_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    escape_values: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    *,
    logical_bits: int = 7,
    escape_value_bits: int | None = None,
) -> torch.Tensor: ...


def escape_int6_gemm(
    x: torch.Tensor,
    weight: EscapeInt6GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    logical_bits: int = 7,
    escape_value_bits: int | None = None,
) -> torch.Tensor:
    """Execute fused `escape_int6/7 -> BF16` WxA16 linear projection with zero HBM writeback.

    Computes `Y = ((X * input_scale) @ W_q^T) * row_scale` directly in registers/SMEM ->
    FP32 accum -> BF16 (fusing optional `input_scale` in registers without an extra HBM pass).
    Automatically dispatches compact `escape_value_bits=6` weights to
    `bitloom::escape_int6_esc6_gemm` while keeping `escape_value_bits=8` on the frozen 6-arg
    `bitloom::escape_int6_gemm` operator.
    """
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    eff_input_scale: torch.Tensor | None = input_scale
    if isinstance(weight, EscapeInt6GpuWeight):
        main_plane = weight.main_plane
        esc_vals = weight.escape_values
        blk_offsets = weight.block_escape_offsets
        scales = weight.row_scale
        eff_ev_bits = (
            weight.escape_value_bits if escape_value_bits is None else int(escape_value_bits)
        )
        eff_logical_bits = int(weight.logical_bits)
        if eff_input_scale is None:
            eff_input_scale = weight.input_scale
    else:
        if escape_values is None or block_escape_offsets is None or row_scale is None:
            raise TypeError(
                "escape_int6_gemm expects either (x, EscapeInt6GpuWeight) or "
                "(x, main_plane, escape_values, block_escape_offsets, row_scale[, input_scale])"
            )
        main_plane = weight
        esc_vals = escape_values
        blk_offsets = block_escape_offsets
        scales = row_scale
        eff_ev_bits = (
            (6 if esc_vals.dtype == torch.uint8 else 8)
            if escape_value_bits is None
            else int(escape_value_bits)
        )
        eff_logical_bits = int(logical_bits)

    if eff_ev_bits not in (6, 8):
        raise ValueError(f"escape_value_bits must be 6 or 8, got {eff_ev_bits}")
    if eff_logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {eff_logical_bits}")

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    sc: torch.Tensor | None = None
    if eff_input_scale is not None:
        sc = (
            eff_input_scale
            if eff_input_scale.dtype == torch.bfloat16
            else eff_input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        if eff_ev_bits == 6:
            return torch.ops.bitloom.escape_int6_esc6_gemm(
                x_2d, main_plane, esc_vals, blk_offsets, scales, sc, eff_logical_bits
            )
        return torch.ops.bitloom.escape_int6_gemm(
            x_2d, main_plane, esc_vals, blk_offsets, scales, sc
        )

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    if eff_ev_bits == 6:
        y_2d = torch.ops.bitloom.escape_int6_esc6_gemm(
            x_2d, main_plane, esc_vals, blk_offsets, scales, sc, eff_logical_bits
        )
    else:
        y_2d = torch.ops.bitloom.escape_int6_gemm(
            x_2d, main_plane, esc_vals, blk_offsets, scales, sc
        )
    return y_2d.reshape(*orig_shape[:-1], main_plane.shape[0])


def escape_int6_esc6_gemm(
    x: torch.Tensor,
    weight: EscapeInt6GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    logical_bits: int = 7,
) -> torch.Tensor:
    """Explicit convenience entrypoint for compact `escape_value_bits=6` WxA16 GEMM."""
    if isinstance(weight, EscapeInt6GpuWeight):
        return escape_int6_gemm(x, weight, input_scale=input_scale)
    return escape_int6_gemm(
        x,
        weight,
        escape_values,
        block_escape_offsets,
        row_scale,
        input_scale,
        logical_bits=logical_bits,
        escape_value_bits=6,
    )


def escape_int7_v2_gemm(
    x: torch.Tensor,
    weight: EscapeInt7V2GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    offset_page_bases: torch.Tensor | None = None,
    offset_local_u16: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    variant: int = 3,
) -> torch.Tensor:
    """Execute fused WxA16 Format v2 ``escape_int7_v2`` GEMM (zero HBM writeback)."""
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    eff_input_scale: torch.Tensor | None = input_scale
    if isinstance(weight, EscapeInt7V2GpuWeight):
        main_plane = weight.main_plane
        esc_vals = weight.escape_values
        pb_t = weight.offset_page_bases
        loc_t = weight.offset_local_u16
        scales = weight.row_scale
        if eff_input_scale is None:
            eff_input_scale = weight.input_scale
    else:
        if (
            escape_values is None
            or offset_page_bases is None
            or offset_local_u16 is None
            or row_scale is None
        ):
            raise TypeError(
                "escape_int7_v2_gemm expects either (x, EscapeInt7V2GpuWeight) or "
                "(x, main_plane, escape_values, offset_page_bases, offset_local_u16, "
                "row_scale[, input_scale])"
            )
        main_plane = weight
        esc_vals = escape_values
        pb_t = offset_page_bases
        loc_t = offset_local_u16
        scales = row_scale

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    sc: torch.Tensor | None = None
    if eff_input_scale is not None:
        sc = (
            eff_input_scale
            if eff_input_scale.dtype == torch.bfloat16
            else eff_input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.escape_int7_v2_gemm(
            x_2d, main_plane, esc_vals, pb_t, loc_t, scales, sc, int(variant)
        )

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.escape_int7_v2_gemm(
        x_2d, main_plane, esc_vals, pb_t, loc_t, scales, sc, int(variant)
    )
    return y_2d.reshape(*orig_shape[:-1], main_plane.shape[0])


def _register_fake_bitmap_bf16_gemm() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::bitmap_bf16_gemm")
    def _bitmap_bf16_gemm_fake(
        x: torch.Tensor,
        sign_mant: torch.Tensor,
        exp_bitmap: torch.Tensor,
        exp_dict: torch.Tensor,
        escape_exps: torch.Tensor,
        block_escape_offsets: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(
            sign_mant.ndim == 3,
            lambda: f"sign_mant must be 3D [N, kb, k_group], got {tuple(sign_mant.shape)}",
        )
        torch._check(
            exp_bitmap.ndim == 3,
            lambda: f"exp_bitmap must be 3D [N, kb, words], got {tuple(exp_bitmap.shape)}",
        )
        torch._check(
            exp_dict.ndim in (1, 2),
            lambda: f"exp_dict must be 1D [3] or 2D [N, 3], got {tuple(exp_dict.shape)}",
        )
        torch._check(
            escape_exps.ndim == 1,
            lambda: f"escape_exps must be 1D [E], got {tuple(escape_exps.shape)}",
        )
        torch._check(
            block_escape_offsets.ndim == 1,
            lambda: (
                "block_escape_offsets must be 1D [N * kb + 1], "
                f"got {tuple(block_escape_offsets.shape)}"
            ),
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            sign_mant.dtype == torch.uint8,
            lambda: f"sign_mant must be uint8, got {sign_mant.dtype}",
        )
        torch._check(
            exp_bitmap.dtype in (torch.uint32, torch.uint16),
            lambda: f"exp_bitmap must be uint32 or uint16, got {exp_bitmap.dtype}",
        )
        torch._check(
            exp_dict.dtype == torch.uint8,
            lambda: f"exp_dict must be uint8, got {exp_dict.dtype}",
        )
        torch._check(
            escape_exps.dtype == torch.uint8,
            lambda: f"escape_exps must be uint8, got {escape_exps.dtype}",
        )
        torch._check(
            block_escape_offsets.dtype == torch.uint32,
            lambda: f"block_escape_offsets must be uint32, got {block_escape_offsets.dtype}",
        )

        n_out = sign_mant.shape[0]
        num_kb = sign_mant.shape[1]
        k_group = sign_mant.shape[2]
        expected_words = (k_group // 16) if exp_bitmap.dtype == torch.uint32 else (k_group // 8)
        torch._check(
            exp_bitmap.shape[0] == n_out
            and exp_bitmap.shape[1] == num_kb
            and exp_bitmap.shape[2] == expected_words,
            lambda: f"exp_bitmap shape mismatch: got {tuple(exp_bitmap.shape)}",
        )
        if exp_dict.ndim == 1:
            torch._check(exp_dict.shape[0] == 3, lambda: "1D exp_dict must have length 3")
        else:
            torch._check(
                exp_dict.shape[0] == n_out and exp_dict.shape[1] == 3,
                lambda: f"2D exp_dict must have shape [{n_out}, 3], got {tuple(exp_dict.shape)}",
            )
        torch._check(
            block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: (
                f"block_escape_offsets length {block_escape_offsets.shape[0]} "
                f"!= N * kb + 1 ({n_out * num_kb + 1})"
            ),
        )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::bitmap_bf16_embedding")
    def _bitmap_bf16_embedding_fake(
        input_ids: torch.Tensor,
        sign_mant: torch.Tensor,
        exp_bitmap: torch.Tensor,
        exp_dict: torch.Tensor,
        escape_exps: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        in_features: int,
    ) -> torch.Tensor:
        torch._check(
            input_ids.ndim == 1,
            lambda: f"input_ids must be 1D [M], got {tuple(input_ids.shape)}",
        )
        torch._check(
            input_ids.dtype in (torch.int64, torch.int32),
            lambda: f"input_ids must be int64 or int32, got {input_ids.dtype}",
        )
        torch._check(
            sign_mant.ndim == 3,
            lambda: f"sign_mant must be 3D [V, kb, k_group], got {tuple(sign_mant.shape)}",
        )
        return torch.empty(
            (input_ids.shape[0], int(in_features)),
            dtype=torch.bfloat16,
            device=sign_mant.device,
        )


@overload
def bitmap_bf16_gemm(
    x: torch.Tensor,
    weight: BitmapBf16GpuWeight,
) -> torch.Tensor: ...


@overload
def bitmap_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    exp_bitmap: torch.Tensor,
    exp_dict: torch.Tensor,
    escape_exps: torch.Tensor,
    block_escape_offsets: torch.Tensor,
) -> torch.Tensor: ...


def bitmap_bf16_gemm(
    x: torch.Tensor,
    weight: BitmapBf16GpuWeight | torch.Tensor,
    exp_bitmap: torch.Tensor | None = None,
    exp_dict: torch.Tensor | None = None,
    escape_exps: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused lossless `bitmap_bf16 -> BF16` WxA16 linear projection (zero HBM writeback)."""
    _ensure_bitmap_bf16_ready()

    import torch  # noqa: PLC0415

    fp8_dtypes = tuple(
        dt
        for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
        if (dt := getattr(torch, name, None)) is not None
    )
    if not x.is_floating_point() or x.dtype in fp8_dtypes:
        raise TypeError(
            f"BitLoom bitmap_bf16_gemm enforces single-path WxA16 (BF16/FP16 activations); "
            f"rejected activation dtype {x.dtype}"
        )

    if isinstance(weight, BitmapBf16GpuWeight):
        sm_t = weight.sign_mant
        bm_t = weight.exp_bitmap
        ed_t = weight.exp_dict
        ee_t = weight.escape_exps
        bo_t = weight.block_escape_offsets
    else:
        if (
            exp_bitmap is None
            or exp_dict is None
            or escape_exps is None
            or block_escape_offsets is None
        ):
            raise TypeError(
                "bitmap_bf16_gemm expects either (x, BitmapBf16GpuWeight) or "
                "(x, sign_mant, exp_bitmap, exp_dict, escape_exps, block_escape_offsets)"
            )
        sm_t = weight
        bm_t = exp_bitmap
        ed_t = exp_dict
        ee_t = escape_exps
        bo_t = block_escape_offsets

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    orig_dtype = x.dtype
    x_bf16 = x if orig_dtype == torch.bfloat16 else x.to(torch.bfloat16)

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        y = torch.ops.bitloom.bitmap_bf16_gemm(x_2d, sm_t, bm_t, ed_t, ee_t, bo_t)
    else:
        x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
        y_2d = torch.ops.bitloom.bitmap_bf16_gemm(x_2d, sm_t, bm_t, ed_t, ee_t, bo_t)
        y = y_2d.reshape(*orig_shape[:-1], sm_t.shape[0])

    return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)


def bitmap_bf16_embedding(
    input_ids: torch.Tensor,
    sign_mant: torch.Tensor,
    exp_bitmap: torch.Tensor,
    exp_dict: torch.Tensor,
    escape_exps: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    in_features: int,
) -> torch.Tensor:
    """Execute fused lossless 0-ULP `bitmap_bf16` row-gather embedding (CUDA-Graph-Safe)."""
    _ensure_bitmap_bf16_ready()

    import torch  # noqa: PLC0415

    orig_shape = input_ids.shape
    flat_ids = input_ids.reshape(-1)
    if flat_ids.dtype not in (torch.int64, torch.int32):
        flat_ids = flat_ids.to(torch.int64)
    if flat_ids.device != sign_mant.device:
        flat_ids = flat_ids.to(sign_mant.device)
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()
    y_2d = torch.ops.bitloom.bitmap_bf16_embedding(
        flat_ids,
        sign_mant,
        exp_bitmap,
        exp_dict,
        escape_exps,
        block_escape_offsets,
        int(in_features),
    )
    return y_2d.reshape(*orig_shape, int(in_features))


def _register_fake_qat_mxfp4_gemm() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::qat_mxfp4_gemm")
    def _qat_mxfp4_gemm_fake(
        x: torch.Tensor,
        qweight: torch.Tensor,
        ue8m0_scales: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(
            qweight.ndim == 2,
            lambda: f"qweight must be 2D [N, K // 8], got {tuple(qweight.shape)}",
        )
        torch._check(
            ue8m0_scales.ndim == 2,
            lambda: f"ue8m0_scales must be 2D [N, K // 32], got {tuple(ue8m0_scales.shape)}",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            qweight.dtype == torch.uint32,
            lambda: f"qweight must be uint32, got {qweight.dtype}",
        )
        torch._check(
            ue8m0_scales.dtype == torch.uint8,
            lambda: f"ue8m0_scales must be uint8, got {ue8m0_scales.dtype}",
        )
        k_in = x.shape[1]
        n_out = qweight.shape[0]
        torch._check(
            k_in % 32 == 0,
            lambda: f"qat_mxfp4 requires K % 32 == 0, got K={k_in}",
        )
        torch._check(
            qweight.shape[1] * 8 == k_in,
            lambda: f"qweight cols {qweight.shape[1]} * 8 != K ({k_in})",
        )
        torch._check(
            ue8m0_scales.shape[0] == n_out and ue8m0_scales.shape[1] * 32 == k_in,
            lambda: f"ue8m0_scales shape {tuple(ue8m0_scales.shape)} != ({n_out}, {k_in // 32})",
        )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)

    @torch.library.register_fake("bitloom::qat_mxfp4_v2_gemm")
    def _qat_mxfp4_v2_gemm_fake(
        x: torch.Tensor,
        qweight: torch.Tensor,
        ue8m0_scale_dict: torch.Tensor,
        ue8m0_scale_indices: torch.Tensor,
        ue8m0_scale_escapes: torch.Tensor,
        ue8m0_scale_escape_offsets: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(qweight.ndim == 2, lambda: "qweight must be 2D [N, K // 8]")
        torch._check(
            ue8m0_scale_dict.ndim == 1 and ue8m0_scale_dict.shape[0] == 7,
            lambda: "ue8m0_scale_dict must be 1D [7]",
        )
        torch._check(ue8m0_scale_indices.ndim == 2, lambda: "ue8m0_scale_indices must be 2D")
        torch._check(ue8m0_scale_escapes.ndim == 1, lambda: "ue8m0_scale_escapes must be 1D")
        torch._check(
            ue8m0_scale_escape_offsets.ndim == 1,
            lambda: "ue8m0_scale_escape_offsets must be 1D",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(qweight.dtype == torch.uint32, lambda: "qweight must be uint32")
        torch._check(
            ue8m0_scale_dict.dtype == torch.uint8
            and ue8m0_scale_indices.dtype == torch.uint8
            and ue8m0_scale_escapes.dtype == torch.uint8
            and ue8m0_scale_escape_offsets.dtype == torch.uint32,
            lambda: "qat_mxfp4_v2 scale tensor dtype mismatch",
        )
        torch._check(
            qweight.device == x.device
            and ue8m0_scale_dict.device == x.device
            and ue8m0_scale_indices.device == x.device
            and ue8m0_scale_escapes.device == x.device
            and ue8m0_scale_escape_offsets.device == x.device,
            lambda: "all qat_mxfp4_v2 tensors must be on the same device as x",
        )
        n_out = qweight.shape[0]
        k_in = x.shape[1]
        torch._check(k_in % 32 == 0, lambda: f"qat_mxfp4_v2 requires K % 32 == 0, got K={k_in}")
        torch._check(
            qweight.shape[1] * 8 == k_in,
            lambda: f"qweight cols {qweight.shape[1]} * 8 != K ({k_in})",
        )
        expected_idx_bytes = ((k_in // 32) * 3 + 7) // 8
        torch._check(
            ue8m0_scale_indices.shape[0] == n_out
            and ue8m0_scale_indices.shape[1] == expected_idx_bytes,
            lambda: "ue8m0_scale_indices shape mismatch",
        )
        if ue8m0_scale_escapes.numel() > 0:
            torch._check(
                ue8m0_scale_escape_offsets.shape[0] == n_out + 1,
                lambda: "ue8m0_scale_escape_offsets must have shape [N + 1] when escapes present",
            )
        else:
            torch._check(
                ue8m0_scale_escape_offsets.numel() == 0,
                lambda: "ue8m0_scale_escape_offsets must be empty when escapes are empty",
            )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)


@overload
def qat_mxfp4_gemm(
    x: torch.Tensor,
    weight: QatMxfp4GpuWeight,
) -> torch.Tensor: ...


@overload
def qat_mxfp4_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    ue8m0_scales: torch.Tensor,
) -> torch.Tensor: ...


def qat_mxfp4_gemm(
    x: torch.Tensor,
    weight: QatMxfp4GpuWeight | torch.Tensor,
    ue8m0_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused ``qat_mxfp4 (E2M1+UE8M0) -> BF16`` WxA16 projection with zero FP multiply.

    Enforces BitLoom's single-path WxA16 contract (rejects integer/INT8 activations, decodes
    directly to exact BF16 bits in registers, accumulates in FP32, outputs BF16).
    """
    _ensure_qat_mxfp4_ready()

    import torch  # noqa: PLC0415

    if isinstance(weight, QatMxfp4GpuWeight):
        qw = weight.qweight
        sc = weight.ue8m0_scales
    else:
        if ue8m0_scales is None:
            raise TypeError(
                "qat_mxfp4_gemm expects either (x, QatMxfp4GpuWeight) or (x, qweight, ue8m0_scales)"
            )
        qw = weight
        sc = ue8m0_scales

    if not x.is_floating_point():
        raise TypeError(
            f"BitLoom single-path WxA16 contract rejects non-floating activations (got {x.dtype})"
        )

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.qat_mxfp4_gemm(x_2d, qw, sc)

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.qat_mxfp4_gemm(x_2d, qw, sc)
    return y_2d.reshape(*orig_shape[:-1], qw.shape[0])


def qat_mxfp4_v2_gemm(
    x: torch.Tensor,
    weight: QatMxfp4V2GpuWeight | torch.Tensor,
    ue8m0_scale_dict: torch.Tensor | None = None,
    ue8m0_scale_indices: torch.Tensor | None = None,
    ue8m0_scale_escapes: torch.Tensor | None = None,
    ue8m0_scale_escape_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused Format v2 ``qat_mxfp4_v2`` (Top-7 UE8M0) -> BF16 WxA16 projection."""
    _ensure_qat_mxfp4_ready()

    import torch  # noqa: PLC0415

    if isinstance(weight, QatMxfp4V2GpuWeight):
        qw = weight.qweight
        sd = weight.ue8m0_scale_dict
        si = weight.ue8m0_scale_indices
        se = weight.ue8m0_scale_escapes
        so = weight.ue8m0_scale_escape_offsets
    else:
        if (
            ue8m0_scale_dict is None
            or ue8m0_scale_indices is None
            or ue8m0_scale_escapes is None
            or ue8m0_scale_escape_offsets is None
        ):
            raise TypeError(
                "qat_mxfp4_v2_gemm expects either (x, QatMxfp4V2GpuWeight) or "
                "(x, qweight, ue8m0_scale_dict, ue8m0_scale_indices, ue8m0_scale_escapes, "
                "ue8m0_scale_escape_offsets)"
            )
        qw = weight
        sd = ue8m0_scale_dict
        si = ue8m0_scale_indices
        se = ue8m0_scale_escapes
        so = ue8m0_scale_escape_offsets

    if not x.is_floating_point():
        raise TypeError(
            f"BitLoom single-path WxA16 contract rejects non-floating activations (got {x.dtype})"
        )

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.qat_mxfp4_v2_gemm(x_2d, qw, sd, si, se, so)

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.qat_mxfp4_v2_gemm(x_2d, qw, sd, si, se, so)
    return y_2d.reshape(*orig_shape[:-1], qw.shape[0])


def _register_fake_bitmap_fp8_gemm() -> None:
    import torch  # noqa: PLC0415

    @torch.library.register_fake("bitloom::bitmap_fp8_gemm")
    def _bitmap_fp8_gemm_fake(
        x: torch.Tensor,
        sign_mant: torch.Tensor,
        exp_bitmap: torch.Tensor,
        exp_dict: torch.Tensor,
        escape_exps: torch.Tensor,
        block_escape_offsets: torch.Tensor,
        group_scales: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2, lambda: f"x must be 2D [M, K], got {tuple(x.shape)}")
        torch._check(
            sign_mant.ndim == 3,
            lambda: f"sign_mant must be 3D [N, kb, k_group // 2], got {tuple(sign_mant.shape)}",
        )
        torch._check(
            exp_bitmap.ndim == 3,
            lambda: f"exp_bitmap must be 3D [N, kb, words], got {tuple(exp_bitmap.shape)}",
        )
        torch._check(
            exp_dict.ndim in (1, 2),
            lambda: f"exp_dict must be 1D [3] or 2D [N, 3], got {tuple(exp_dict.shape)}",
        )
        torch._check(
            escape_exps.ndim == 1,
            lambda: f"escape_exps must be 1D [(E + 1) // 2], got {tuple(escape_exps.shape)}",
        )
        torch._check(
            block_escape_offsets.ndim == 1,
            lambda: (
                "block_escape_offsets must be 1D [N * kb + 1], "
                f"got {tuple(block_escape_offsets.shape)}"
            ),
        )
        torch._check(
            group_scales.ndim == 2,
            lambda: f"group_scales must be 2D [N, ceil(K / 128)], got {tuple(group_scales.shape)}",
        )
        torch._check(x.dtype == torch.bfloat16, lambda: f"x must be bfloat16, got {x.dtype}")
        torch._check(
            sign_mant.dtype == torch.uint8,
            lambda: f"sign_mant must be uint8, got {sign_mant.dtype}",
        )
        torch._check(
            exp_bitmap.dtype in (torch.uint32, torch.uint16),
            lambda: f"exp_bitmap must be uint32 or uint16, got {exp_bitmap.dtype}",
        )
        torch._check(
            exp_dict.dtype == torch.uint8,
            lambda: f"exp_dict must be uint8, got {exp_dict.dtype}",
        )
        torch._check(
            escape_exps.dtype == torch.uint8,
            lambda: f"escape_exps must be uint8, got {escape_exps.dtype}",
        )
        torch._check(
            block_escape_offsets.dtype == torch.uint32,
            lambda: f"block_escape_offsets must be uint32, got {block_escape_offsets.dtype}",
        )
        torch._check(
            group_scales.dtype == torch.bfloat16,
            lambda: f"group_scales must be bfloat16, got {group_scales.dtype}",
        )

        n_out = sign_mant.shape[0]
        num_kb = sign_mant.shape[1]
        k_group = sign_mant.shape[2] * 2
        torch._check(
            k_group in (128, 256),
            lambda: f"k_group must be 128 or 256, got {k_group}",
        )
        expected_words = (k_group // 16) if exp_bitmap.dtype == torch.uint32 else (k_group // 8)
        torch._check(
            exp_bitmap.shape[0] == n_out
            and exp_bitmap.shape[1] == num_kb
            and exp_bitmap.shape[2] == expected_words,
            lambda: f"exp_bitmap shape mismatch: got {tuple(exp_bitmap.shape)}",
        )
        if exp_dict.ndim == 1:
            torch._check(exp_dict.shape[0] == 3, lambda: "1D exp_dict must have length 3")
        else:
            torch._check(
                exp_dict.shape[0] == n_out and exp_dict.shape[1] == 3,
                lambda: f"2D exp_dict must have shape [{n_out}, 3], got {tuple(exp_dict.shape)}",
            )
        torch._check(
            block_escape_offsets.shape[0] == n_out * num_kb + 1,
            lambda: (
                f"block_escape_offsets length {block_escape_offsets.shape[0]} "
                f"!= N * kb + 1 ({n_out * num_kb + 1})"
            ),
        )
        k_in = x.shape[1]
        torch._check(
            num_kb * k_group >= k_in,
            lambda: f"packed K capacity ({num_kb * k_group}) < x K ({k_in})",
        )
        expected_sg = (k_in + 127) // 128
        torch._check(
            group_scales.shape[0] == n_out
            and (
                group_scales.shape[1] == expected_sg
                or group_scales.shape[1] == 1
                or (k_in == 0 and group_scales.shape[1] == 0)
            ),
            lambda: f"group_scales shape mismatch: got {tuple(group_scales.shape)}",
        )
        return torch.empty((x.shape[0], n_out), dtype=x.dtype, device=x.device)


@overload
def bitmap_fp8_gemm(
    x: torch.Tensor,
    weight: BitmapFp8GpuWeight,
) -> torch.Tensor: ...


@overload
def bitmap_fp8_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    exp_bitmap: torch.Tensor,
    exp_dict: torch.Tensor,
    escape_exps: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    group_scales: torch.Tensor,
) -> torch.Tensor: ...


def bitmap_fp8_gemm(
    x: torch.Tensor,
    weight: BitmapFp8GpuWeight | torch.Tensor,
    exp_bitmap: torch.Tensor | None = None,
    exp_dict: torch.Tensor | None = None,
    escape_exps: torch.Tensor | None = None,
    block_escape_offsets: torch.Tensor | None = None,
    group_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused ``bitmap_fp8 (FP8 E4M3 + g=128) -> BF16`` WxA16 GEMM (zero HBM writeback)."""
    _ensure_bitmap_fp8_ready()

    import torch  # noqa: PLC0415

    fp8_dtypes = tuple(
        dt
        for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
        if (dt := getattr(torch, name, None)) is not None
    )
    if not x.is_floating_point() or x.dtype in fp8_dtypes:
        raise TypeError(
            f"BitLoom bitmap_fp8_gemm enforces single-path WxA16 (BF16/FP16 activations); "
            f"rejected activation dtype {x.dtype}"
        )

    if isinstance(weight, BitmapFp8GpuWeight):
        if weight.group_size != 128 and weight.group_scales.shape[1] != 1:
            raise ValueError(
                f"bitmap_fp8_gemm CUDA kernel requires group_size=128 (or per-channel scale), "
                f"got group_size={weight.group_size}"
            )
        sm_t = weight.sign_mant
        bm_t = weight.exp_bitmap
        ed_t = weight.exp_dict
        ee_t = weight.escape_exps
        bo_t = weight.block_escape_offsets
        gs_t = weight.group_scales
    else:
        if (
            exp_bitmap is None
            or exp_dict is None
            or escape_exps is None
            or block_escape_offsets is None
            or group_scales is None
        ):
            raise TypeError(
                "bitmap_fp8_gemm expects either (x, BitmapFp8GpuWeight) or "
                "(x, sign_mant, exp_bitmap, exp_dict, escape_exps, block_escape_offsets, "
                "group_scales)"
            )
        sm_t = weight
        bm_t = exp_bitmap
        ed_t = exp_dict
        ee_t = escape_exps
        bo_t = block_escape_offsets
        gs_t = group_scales

    if gs_t.dtype != torch.bfloat16:
        gs_t = gs_t.to(torch.bfloat16)

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )

    orig_dtype = x.dtype
    x_bf16 = x if orig_dtype == torch.bfloat16 else x.to(torch.bfloat16)

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        y = torch.ops.bitloom.bitmap_fp8_gemm(x_2d, sm_t, bm_t, ed_t, ee_t, bo_t, gs_t)
    else:
        x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
        y_2d = torch.ops.bitloom.bitmap_fp8_gemm(x_2d, sm_t, bm_t, ed_t, ee_t, bo_t, gs_t)
        y = y_2d.reshape(*orig_shape[:-1], sm_t.shape[0])

    return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)
