"""Minimal vLLM/PyTorch linear helper hooks for fused SM86 ``bitmap_fp8`` execution.

Kept in a dedicated helper module so ``bitloom_vllm/linear.py`` only needs thin 2-line hooks,
allowing ``escape_int7`` + ``bitmap_fp8`` + ``bitmap_bf16`` mixed-precision coexistence within
a single model while keeping top-level imports 100% free of ``torch`` and ``vllm``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from bitloom_kernels.afp8 import bitmap_fp8_afp8_prefill_gemm
from bitloom_kernels.bitmap_fp8 import (
    BitmapFp8GpuWeight,
    pack_bitmap_fp8_for_gpu,
    unpack_bitmap_fp8_from_gpu,
)
from bitloom_kernels.capability import probe_device_capability
from bitloom_kernels.ops import bitmap_fp8_gemm, ensure_bitmap_fp8_ops_registered

if TYPE_CHECKING:
    import torch

_BITMAP_FP8_LINEAR_OPS_READY = False


def ensure_linear_bitmap_fp8_ops() -> None:
    """Lazily register ``torch.ops.bitloom.bitmap_fp8_gemm`` once per process."""
    global _BITMAP_FP8_LINEAR_OPS_READY
    if not _BITMAP_FP8_LINEAR_OPS_READY:
        ensure_bitmap_fp8_ops_registered()
        _BITMAP_FP8_LINEAR_OPS_READY = True


def warm_bitmap_fp8_afp8_policy(layer: Any, device: Any) -> int:
    """Pre-compute and cache per-layer A-FP8 policy outside `torch.compile` fullgraph capture."""
    import os  # noqa: PLC0415

    from bitloom_kernels.afp8 import ensure_afp8_prefill_ops_registered  # noqa: PLC0415
    from bitloom_kernels.capability import capability_cache_epoch  # noqa: PLC0415

    norm_dev = device
    if isinstance(device, str):
        try:
            import torch  # noqa: PLC0415

            norm_dev = torch.device(device)
        except Exception:
            norm_dev = device

    cap = probe_device_capability(norm_dev)
    afp8_min_m = cap.afp8_min_m if cap.prefill_mode == "fp8" else 0
    if afp8_min_m > 0:
        try:
            ensure_afp8_prefill_ops_registered()
        except Exception:
            afp8_min_m = 0
    env_sig = (
        capability_cache_epoch(),
        norm_dev,
        os.environ.get("BITLOOM_PREFILL_MODE"),
        os.environ.get("BITLOOM_AFP8_MIN_M"),
        os.environ.get("BITLOOM_AFP8_RATIO_THRESHOLD"),
    )
    layer._bitloom_afp8_policy = (env_sig, afp8_min_m)
    return afp8_min_m


def attach_packed_bitmap_fp8_weight(
    method: Any,
    layer: Any,
    packed: BitmapFp8GpuWeight,
    *,
    set_buffer_fn: Callable[[Any, str, Any], None],
    stats_cls: type[Any],
) -> None:
    """Attach the 6 contiguous ``bitmap_fp8`` buffers and telemetry onto ``layer``."""
    sm = packed.sign_mant.contiguous()
    bm = packed.exp_bitmap.contiguous()
    ed = packed.exp_dict.contiguous()
    ee = packed.escape_exps.contiguous()
    bo = packed.block_escape_offsets.contiguous()
    gs = packed.group_scales.contiguous()

    set_buffer_fn(layer, "bitloom_sign_mant", sm)
    set_buffer_fn(layer, "bitloom_exp_bitmap", bm)
    set_buffer_fn(layer, "bitloom_exp_dict", ed)
    set_buffer_fn(layer, "bitloom_escape_exps", ee)
    set_buffer_fn(layer, "bitloom_block_escape_offsets", bo)
    set_buffer_fn(layer, "bitloom_group_scales", gs)

    if sm.is_cuda:
        ensure_linear_bitmap_fp8_ops()
        warm_bitmap_fp8_afp8_policy(layer, sm.device)

    layer.bitloom_spec = method.layer_spec
    layer.bitloom_in_features = packed.in_features
    layer.bitloom_out_features = packed.out_features
    layer.bitloom_k_group = packed.k_group
    layer.bitloom_group_size = packed.group_size
    layer.bitloom_logical_bits = 8
    layer.bitloom_execution_mode = "bitmap_fp8_fused"
    layer.bitloom_fallback_reason = None

    total_bytes = packed.total_bytes
    orig_bf16_bytes = packed.out_features * packed.in_features * 2
    layer.bitloom_pack_stats = stats_cls(
        out_features=packed.out_features,
        in_features=packed.in_features,
        logical_bits=8,
        k_group=packed.k_group,
        num_escapes=packed.num_escapes,
        escape_rate=packed.escape_rate,
        effective_bpw=packed.effective_bpw(),
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=False,
        has_input_scale=False,
    )


def online_pack_and_attach_bitmap_fp8(
    method: Any,
    layer: Any,
    raw_weight: Any,
    *,
    set_buffer_fn: Callable[[Any, str, Any], None],
    remove_raw_fn: Callable[[Any], None],
    stats_cls: type[Any],
) -> BitmapFp8GpuWeight:
    """Quantize & pack ``raw_weight`` into ``bitmap_fp8 (g=128)`` and release raw BF16 weight."""
    import torch  # noqa: PLC0415

    with torch.no_grad():
        packed = pack_bitmap_fp8_for_gpu(
            raw_weight.data,
            k_group=method.k_group,
            per_row_dict=True,
        )
    attach_packed_bitmap_fp8_weight(
        method,
        layer,
        packed,
        set_buffer_fn=set_buffer_fn,
        stats_cls=stats_cls,
    )
    remove_raw_fn(layer)
    return packed


def load_prepacked_bitmap_fp8_weights(
    method: Any,
    layer: Any,
    packed_or_tensors: BitmapFp8GpuWeight | Mapping[str, Any],
    *,
    prefix: str | None = None,
    device: Any = None,
    set_buffer_fn: Callable[[Any, str, Any], None],
    remove_raw_fn: Callable[[Any], None],
    stats_cls: type[Any],
) -> BitmapFp8GpuWeight:
    """Zero-copy load pre-packed ``bitmap_fp8`` weights onto ``layer``."""
    eff_prefix = method.prefix if prefix is None else prefix
    if isinstance(packed_or_tensors, BitmapFp8GpuWeight):
        packed = packed_or_tensors.to(device) if device is not None else packed_or_tensors
    elif isinstance(packed_or_tensors, Mapping):
        in_f_hint = getattr(layer, "bitloom_in_features", None)
        packed = BitmapFp8GpuWeight.from_tensors(
            packed_or_tensors,
            prefix=eff_prefix,
            in_features=int(in_f_hint) if in_f_hint else None,
            device=device,
        )
    else:
        raise TypeError(
            f"Expected BitmapFp8GpuWeight or tensor mapping, got {type(packed_or_tensors)!r}"
        )

    attach_packed_bitmap_fp8_weight(
        method,
        layer,
        packed,
        set_buffer_fn=set_buffer_fn,
        stats_cls=stats_cls,
    )
    remove_raw_fn(layer)
    return packed


def dequantize_bitmap_fp8_layer(
    layer: Any,
    *,
    out_dtype: Any = None,
) -> torch.Tensor:
    """Reconstruct dequantized weight matrix ``[N, K]`` from attached ``bitmap_fp8`` buffers."""
    import torch  # noqa: PLC0415

    sm = layer.bitloom_sign_mant
    kg = int(getattr(layer, "bitloom_k_group", int(sm.shape[2]) * 2))
    in_f = int(getattr(layer, "bitloom_in_features", int(sm.shape[1]) * kg))
    gsize = int(getattr(layer, "bitloom_group_size", 128))
    packed = BitmapFp8GpuWeight(
        sign_mant=sm,
        exp_bitmap=layer.bitloom_exp_bitmap,
        exp_dict=layer.bitloom_exp_dict,
        escape_exps=layer.bitloom_escape_exps,
        block_escape_offsets=layer.bitloom_block_escape_offsets,
        group_scales=layer.bitloom_group_scales,
        out_features=int(sm.shape[0]),
        in_features=in_f,
        k_group=kg,
        group_size=gsize,
    )
    target_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    return unpack_bitmap_fp8_from_gpu(packed, dequantize=True, out_dtype=target_dtype)


def apply_bitmap_fp8_layer(
    layer: Any,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute ``bitmap_fp8`` WxA16 projection via fused SM86 CUDA kernel or exact CPU fallback."""
    import torch  # noqa: PLC0415

    sign_mant = layer.bitloom_sign_mant
    exp_bitmap = layer.bitloom_exp_bitmap
    exp_dict = layer.bitloom_exp_dict
    escape_exps = layer.bitloom_escape_exps
    block_offsets = layer.bitloom_block_escape_offsets
    group_scales = layer.bitloom_group_scales
    out_features = int(sign_mant.shape[0])
    orig_shape = x.shape

    if x.ndim < 2:
        raise ValueError(
            f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
        )

    if x.is_cuda and sign_mant.is_cuda:
        if x.numel() == 0:
            return torch.empty(
                (*orig_shape[:-1], out_features),
                dtype=x.dtype,
                device=x.device,
            )
        m_tokens = int(x.numel() // orig_shape[-1])
        import os  # noqa: PLC0415

        from bitloom_kernels.capability import capability_cache_epoch  # noqa: PLC0415

        env_sig = (
            capability_cache_epoch(),
            x.device,
            os.environ.get("BITLOOM_PREFILL_MODE"),
            os.environ.get("BITLOOM_AFP8_MIN_M"),
            os.environ.get("BITLOOM_AFP8_RATIO_THRESHOLD"),
        )
        cached_policy = getattr(layer, "_bitloom_afp8_policy", None)
        if cached_policy is not None and cached_policy[0] == env_sig:
            afp8_min_m = cached_policy[1]
        else:
            cap = probe_device_capability(x.device)
            afp8_min_m = cap.afp8_min_m if cap.prefill_mode == "fp8" else 0
            layer._bitloom_afp8_policy = (env_sig, afp8_min_m)
        if afp8_min_m > 0 and m_tokens >= afp8_min_m:
            y = bitmap_fp8_afp8_prefill_gemm(
                x,
                sign_mant,
                exp_bitmap,
                exp_dict,
                escape_exps,
                block_offsets,
                group_scales,
            )
        else:
            if not _BITMAP_FP8_LINEAR_OPS_READY:
                ensure_linear_bitmap_fp8_ops()
            y = bitmap_fp8_gemm(
                x,
                sign_mant,
                exp_bitmap,
                exp_dict,
                escape_exps,
                block_offsets,
                group_scales,
            )
        if bias is not None:
            b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
            y = y + b
        return y if y.dtype == x.dtype else y.to(x.dtype)

    w_f32 = dequantize_bitmap_fp8_layer(layer, out_dtype=torch.float32)
    x_f32 = x.to(torch.float32)
    b_f32 = bias.to(device=x.device, dtype=torch.float32) if bias is not None else None
    y_f32 = torch.nn.functional.linear(x_f32, w_f32.to(device=x.device), b_f32)
    return y_f32.to(x.dtype)
