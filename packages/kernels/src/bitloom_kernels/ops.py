"""PyTorch `torch.library` custom operator bindings for BitLoom fused WxA16 kernels.

Registers `bitloom::escape_int6_gemm`, `bitloom::escape_int6_moe_gemm`, and
`bitloom::bf16_indexed_moe_gemm` (with `register_fake` meta implementations for
`torch.compile` and full `torch.cuda.CUDAGraph` compatibility). All PyTorch imports
are deferred to keep the pure-CPU workspace gate free of `torch`.
"""

from __future__ import annotations

from bitloom_kernels._ops_fake import (
    _register_fake_escape_int6_gemm,
    _register_fake_lut4_silver_ops,
    _register_fake_lut5_sel_ops,
    _register_fake_moe_ops,
)
from bitloom_kernels._ops_linear import (
    _register_fake_bitmap_bf16_gemm,
    _register_fake_bitmap_fp8_gemm,
    _register_fake_qat_mxfp4_gemm,
    bitmap_bf16_embedding,
    bitmap_bf16_gemm,
    bitmap_fp8_gemm,
    escape_int6_esc6_gemm,
    escape_int6_gemm,
    escape_int7_v2_gemm,
    qat_mxfp4_gemm,
    qat_mxfp4_v2_gemm,
)
from bitloom_kernels._ops_moe import (
    _MOE_ACT_NAME_TO_ID,
    bf16_indexed_moe_gemm,
    escape_int6_esc6_moe_gemm,
    escape_int6_moe_build_groups,
    escape_int6_moe_gemm,
    escape_int7_v2_moe_gemm,
    moe_gated_act,
    moe_route_prepare,
    moe_weighted_combine,
)
from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight, load_bitmap_bf16_extension
from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight, load_bitmap_fp8_extension
from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight, EscapeInt7V2GpuWeight
from bitloom_kernels.jit import load_escape_int6_extension
from bitloom_kernels.lut4_silver import (
    Lut4SilverMoEWeights,
    ensure_lut4_silver_ops_registered,
    load_lut4_silver_extension,
    lut4_silver_moe_afp8_gemm,
    lut4_silver_moe_build_groups,
    lut4_silver_moe_gemm,
    lut4_silver_moe_grouped_afp8,
    lut4_silver_moe_grouped_bf16,
)
from bitloom_kernels.lut5_sel import (
    Lut5SelMoEWeights,
    Lut5SelWeight,
    ensure_lut5_sel_ops_registered,
    load_lut5_sel_extension,
    lut5_sel_afp8_gemm,
    lut5_sel_gemm,
    lut5_sel_moe_build_groups,
    lut5_sel_moe_gemm,
)
from bitloom_kernels.qat_mxfp4_cuda import (
    QatMxfp4GpuWeight,
    QatMxfp4V2GpuWeight,
    load_qat_mxfp4_extension,
)

_OPS_READY = False
_FAKE_REGISTERED = False
_QAT_MXFP4_OPS_READY = False
_QAT_MXFP4_FAKE_REGISTERED = False
_BITMAP_OPS_READY = False
_BITMAP_FAKE_REGISTERED = False
_BITMAP_FP8_OPS_READY = False
_BITMAP_FP8_FAKE_REGISTERED = False


def ensure_escape_int6_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure BitLoom CUDA operators and their FakeTensor impls are registered."""
    global _OPS_READY, _FAKE_REGISTERED
    if _OPS_READY:
        return

    load_escape_int6_extension(arch=arch, verbose=verbose)

    if not _FAKE_REGISTERED:
        _register_fake_escape_int6_gemm()
        _register_fake_moe_ops()
        _FAKE_REGISTERED = True

    _OPS_READY = True


def ensure_bitmap_bf16_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure `bitloom::bitmap_bf16_gemm` and its FakeTensor impl are registered."""
    global _BITMAP_OPS_READY, _BITMAP_FAKE_REGISTERED
    if _BITMAP_OPS_READY:
        return

    load_bitmap_bf16_extension(arch=arch, verbose=verbose)

    if not _BITMAP_FAKE_REGISTERED:
        _register_fake_bitmap_bf16_gemm()
        _BITMAP_FAKE_REGISTERED = True

    _BITMAP_OPS_READY = True


def ensure_qat_mxfp4_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure ``bitloom::qat_mxfp4_gemm`` and its FakeTensor impl are registered."""
    global _QAT_MXFP4_OPS_READY, _QAT_MXFP4_FAKE_REGISTERED
    if _QAT_MXFP4_OPS_READY:
        return

    load_qat_mxfp4_extension(arch=arch, verbose=verbose)

    if not _QAT_MXFP4_FAKE_REGISTERED:
        _register_fake_qat_mxfp4_gemm()
        _QAT_MXFP4_FAKE_REGISTERED = True

    _QAT_MXFP4_OPS_READY = True


def ensure_bitmap_fp8_ops_registered(
    *,
    arch: str | None = None,
    verbose: bool = False,
) -> None:
    """Ensure ``bitloom::bitmap_fp8_gemm`` and its FakeTensor impl are registered."""
    global _BITMAP_FP8_OPS_READY, _BITMAP_FP8_FAKE_REGISTERED
    if _BITMAP_FP8_OPS_READY:
        return

    load_bitmap_fp8_extension(arch=arch, verbose=verbose)

    if not _BITMAP_FP8_FAKE_REGISTERED:
        _register_fake_bitmap_fp8_gemm()
        _BITMAP_FP8_FAKE_REGISTERED = True

    _BITMAP_FP8_OPS_READY = True


__all__ = [
    "BitmapBf16GpuWeight",
    "BitmapFp8GpuWeight",
    "EscapeInt6GpuWeight",
    "EscapeInt7V2GpuWeight",
    "Lut4SilverMoEWeights",
    "Lut5SelMoEWeights",
    "Lut5SelWeight",
    "QatMxfp4GpuWeight",
    "QatMxfp4V2GpuWeight",
    "_BITMAP_FAKE_REGISTERED",
    "_BITMAP_FP8_FAKE_REGISTERED",
    "_BITMAP_FP8_OPS_READY",
    "_BITMAP_OPS_READY",
    "_FAKE_REGISTERED",
    "_MOE_ACT_NAME_TO_ID",
    "_OPS_READY",
    "_QAT_MXFP4_FAKE_REGISTERED",
    "_QAT_MXFP4_OPS_READY",
    "_register_fake_bitmap_bf16_gemm",
    "_register_fake_bitmap_fp8_gemm",
    "_register_fake_escape_int6_gemm",
    "_register_fake_lut4_silver_ops",
    "_register_fake_lut5_sel_ops",
    "_register_fake_moe_ops",
    "_register_fake_qat_mxfp4_gemm",
    "bf16_indexed_moe_gemm",
    "bitmap_bf16_embedding",
    "bitmap_bf16_gemm",
    "bitmap_fp8_gemm",
    "ensure_bitmap_bf16_ops_registered",
    "ensure_bitmap_fp8_ops_registered",
    "ensure_escape_int6_ops_registered",
    "ensure_lut4_silver_ops_registered",
    "ensure_lut5_sel_ops_registered",
    "ensure_qat_mxfp4_ops_registered",
    "escape_int6_esc6_gemm",
    "escape_int6_esc6_moe_gemm",
    "escape_int6_gemm",
    "escape_int6_moe_build_groups",
    "escape_int6_moe_gemm",
    "escape_int7_v2_gemm",
    "escape_int7_v2_moe_gemm",
    "load_bitmap_bf16_extension",
    "load_bitmap_fp8_extension",
    "load_escape_int6_extension",
    "load_lut4_silver_extension",
    "load_lut5_sel_extension",
    "load_qat_mxfp4_extension",
    "lut4_silver_moe_afp8_gemm",
    "lut4_silver_moe_build_groups",
    "lut4_silver_moe_gemm",
    "lut4_silver_moe_grouped_afp8",
    "lut4_silver_moe_grouped_bf16",
    "lut5_sel_afp8_gemm",
    "lut5_sel_gemm",
    "lut5_sel_moe_build_groups",
    "lut5_sel_moe_gemm",
    "moe_gated_act",
    "moe_route_prepare",
    "moe_weighted_combine",
    "qat_mxfp4_gemm",
    "qat_mxfp4_v2_gemm",
]
