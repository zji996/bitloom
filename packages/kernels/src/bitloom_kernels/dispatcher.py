"""Single-path WxA16 backend dispatcher for BitLoom physical primitives."""

from __future__ import annotations

from dataclasses import dataclass, replace

from bitloom_core.registry import BackendCapability, resolve_backends
from bitloom_core.schema import ActivationDtype, FormatPrimitive, LayerFormatSpec

from bitloom_kernels.afp8 import is_afp8_prefill_cuda_available
from bitloom_kernels.bitmap_bf16_cuda import is_bitmap_bf16_cuda_available
from bitloom_kernels.bitmap_fp8 import is_bitmap_fp8_cuda_available
from bitloom_kernels.capability import (
    DEFAULT_AFP8_MIN_M,
    DeviceCapability,
    probe_device_capability,
)
from bitloom_kernels.jit import is_escape_int6_cuda_available
from bitloom_kernels.lut4_silver import is_lut4_silver_cuda_available
from bitloom_kernels.lut5_sel import is_lut5_sel_cuda_available
from bitloom_kernels.qat_mxfp4_cuda import is_qat_mxfp4_cuda_available


@dataclass(frozen=True)
class DispatchDecision:
    """Resolved runtime backend for a single layer."""

    backend: BackendCapability
    activation: ActivationDtype
    sm: int
    fallback_reason: str | None = None
    prefill_mode: str = "bf16"
    afp8_min_m: int = DEFAULT_AFP8_MIN_M


def _resolve_prefill_policy(
    spec: LayerFormatSpec,
    *,
    effective_activation: ActivationDtype,
    sm: int,
    capability: DeviceCapability | None,
) -> tuple[str, int]:
    """Determine A-FP8 Prefill activation policy without hardcoding GPU SKU names."""
    eligible = (
        (spec.primitive is FormatPrimitive.ESCAPE_INT6 and spec.logical_bits == 7)
        or (spec.primitive is FormatPrimitive.BITMAP_BF16_FP8 and spec.logical_bits == 8)
        or (spec.primitive is FormatPrimitive.LUT5_SEL)
        or (spec.primitive is FormatPrimitive.LUT4_SILVER)
    )

    if sm < 89 or effective_activation is not ActivationDtype.BF16 or not eligible:
        min_m = capability.afp8_min_m if capability is not None else DEFAULT_AFP8_MIN_M
        return "bf16", min_m

    if capability is not None:
        if capability.supports_fp8_tc and capability.prefill_mode == "fp8":
            return "fp8", capability.afp8_min_m
        return "bf16", capability.afp8_min_m

    if spec.primitive is FormatPrimitive.LUT5_SEL:
        afp8_avail = is_lut5_sel_cuda_available(min_sm=89)
    elif spec.primitive is FormatPrimitive.LUT4_SILVER:
        afp8_avail = is_lut4_silver_cuda_available(min_sm=89)
    else:
        afp8_avail = is_afp8_prefill_cuda_available(min_sm=89)
    if afp8_avail:
        cap = probe_device_capability()
        if cap.supports_fp8_tc and cap.prefill_mode == "fp8":
            return "fp8", cap.afp8_min_m
        return "bf16", cap.afp8_min_m

    return "bf16", DEFAULT_AFP8_MIN_M


def select_backend(
    spec: LayerFormatSpec,
    *,
    activation: ActivationDtype = ActivationDtype.BF16,
    sm: int = 86,
    allow_unimplemented: bool = False,
    capability: DeviceCapability | None = None,
) -> DispatchDecision:
    """Select the highest-priority WxA16 backend for a layer format primitive.

    Single-path WxA16 guarantee:
    - Custom BitLoom primitives always decode into BF16 (or FP16 on < SM80) and feed
      one unified FP32-accumulation MMA pipeline.
    - On SM >= 89 devices where the empirical capability micro-probe detects BF16
      throttling (``t_bf16 / t_fp8 >= 2.8``), eligible ``escape_int7`` and
      ``bitmap_fp8`` layers automatically enable ``prefill_mode="fp8"`` for
      large-batch Prefill (``M >= afp8_min_m``), while Decode remains on WxA16.
    """
    effective_activation = activation
    fallback_reason: str | None = None

    if activation is ActivationDtype.BF16 and 0 < sm < 80:
        effective_activation = ActivationDtype.FP16
        fallback_reason = f"SM{sm} lacks native BF16 Tensor Core; downgraded to FP16 fallback"

    prefill_mode, afp8_min_m = _resolve_prefill_policy(
        spec,
        effective_activation=effective_activation,
        sm=sm,
        capability=capability,
    )

    if (
        spec.primitive is FormatPrimitive.LUT4_SILVER
        and sm >= 80
        and effective_activation is ActivationDtype.BF16
        and is_lut4_silver_cuda_available(min_sm=80)
    ):
        all_candidates = resolve_backends(
            spec.primitive,
            effective_activation,
            sm=sm,
            implemented_only=False,
        )
        for cap in all_candidates:
            if cap.name == "bitloom_lut4_silver_wxa16":
                return DispatchDecision(
                    backend=replace(cap, implemented=True),
                    activation=effective_activation,
                    sm=sm,
                    fallback_reason=fallback_reason,
                    prefill_mode=prefill_mode,
                    afp8_min_m=afp8_min_m,
                )

    if (
        spec.primitive is FormatPrimitive.LUT5_SEL
        and sm >= 80
        and effective_activation is ActivationDtype.BF16
        and is_lut5_sel_cuda_available(min_sm=80)
    ):
        all_candidates = resolve_backends(
            spec.primitive,
            effective_activation,
            sm=sm,
            implemented_only=False,
        )
        for cap in all_candidates:
            if cap.name == "bitloom_lut5_sel_wxa16":
                return DispatchDecision(
                    backend=replace(cap, implemented=True),
                    activation=effective_activation,
                    sm=sm,
                    fallback_reason=fallback_reason,
                    prefill_mode=prefill_mode,
                    afp8_min_m=afp8_min_m,
                )

    if (
        spec.primitive is FormatPrimitive.ESCAPE_INT6
        and sm >= 80
        and effective_activation is ActivationDtype.BF16
        and is_escape_int6_cuda_available(min_sm=80)
    ):
        all_candidates = resolve_backends(
            spec.primitive,
            effective_activation,
            sm=sm,
            implemented_only=False,
        )
        for cap in all_candidates:
            if cap.name == "bitloom_escape_int6_wxa16":
                return DispatchDecision(
                    backend=replace(cap, implemented=True),
                    activation=effective_activation,
                    sm=sm,
                    fallback_reason=fallback_reason,
                    prefill_mode=prefill_mode,
                    afp8_min_m=afp8_min_m,
                )

    if (
        spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
        and sm >= 80
        and effective_activation is ActivationDtype.BF16
        and (
            (spec.logical_bits == 16 and is_bitmap_bf16_cuda_available(min_sm=80))
            or (spec.logical_bits == 8 and is_bitmap_fp8_cuda_available(min_sm=80))
        )
    ):
        all_candidates = resolve_backends(
            spec.primitive,
            effective_activation,
            sm=sm,
            implemented_only=False,
        )
        for cap in all_candidates:
            if cap.name == "bitloom_bitmap_fp_wxa16":
                return DispatchDecision(
                    backend=replace(cap, implemented=True),
                    activation=effective_activation,
                    sm=sm,
                    fallback_reason=fallback_reason,
                    prefill_mode=prefill_mode,
                    afp8_min_m=afp8_min_m,
                )

    if (
        spec.primitive is FormatPrimitive.QAT_MXFP4
        and sm >= 80
        and effective_activation is ActivationDtype.BF16
        and is_qat_mxfp4_cuda_available(min_sm=80)
    ):
        all_candidates = resolve_backends(
            spec.primitive,
            effective_activation,
            sm=sm,
            implemented_only=False,
        )
        for cap in all_candidates:
            if cap.name == "bitloom_qat_mxfp4_wxa16":
                return DispatchDecision(
                    backend=replace(cap, implemented=True),
                    activation=effective_activation,
                    sm=sm,
                    fallback_reason=fallback_reason,
                    prefill_mode=prefill_mode,
                    afp8_min_m=afp8_min_m,
                )

    candidates = resolve_backends(
        spec.primitive,
        effective_activation,
        sm=sm,
        implemented_only=not allow_unimplemented,
    )
    if not candidates:
        raise RuntimeError(
            f"No backend available for primitive={spec.primitive.value}, "
            f"activation={effective_activation.value}, sm={sm}"
        )

    chosen = candidates[0]
    if not chosen.fused_register_decode and fallback_reason is None:
        fallback_reason = (
            f"Gate 2 fused CUDA kernel for {spec.primitive.value} not yet built; "
            f"using {chosen.name}"
        )

    return DispatchDecision(
        backend=chosen,
        activation=effective_activation,
        sm=sm,
        fallback_reason=fallback_reason,
        prefill_mode=prefill_mode,
        afp8_min_m=afp8_min_m,
    )
