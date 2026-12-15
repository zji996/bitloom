"""Capability declaration table mapping format primitives to execution backends."""

from __future__ import annotations

from dataclasses import dataclass

from bitloom_core.schema import ActivationDtype, FormatPrimitive


@dataclass(frozen=True)
class BackendCapability:
    """Declares what a backend supports under BitLoom's WxA16-first architecture."""

    name: str
    primitives: tuple[FormatPrimitive, ...]
    activations: tuple[ActivationDtype, ...]
    min_sm: int
    fused_register_decode: bool
    external: bool = False
    implemented: bool = False
    notes: str = ""


_CAPABILITIES: tuple[BackendCapability, ...] = (
    BackendCapability(
        name="bitloom_lut4_silver_wxa16",
        primitives=(FormatPrimitive.LUT4_SILVER,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=80,
        fused_register_decode=True,
        external=False,
        implemented=False,
        notes=(
            "Format v3 SM80+ pre-swizzled 64-Profile Shared-Selector E4M3 LUT4 Silver "
            "MoE BF16 + A-FP8 fused kernel"
        ),
    ),
    BackendCapability(
        name="bitloom_lut5_sel_wxa16",
        primitives=(FormatPrimitive.LUT5_SEL,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=80,
        fused_register_decode=True,
        external=False,
        implemented=False,
        notes="Format v3 SM80+ pre-swizzled Selectable E4M3 LUT5 BF16 + A-FP8 fused kernel",
    ),
    BackendCapability(
        name="bitloom_escape_int6_wxa16",
        primitives=(FormatPrimitive.ESCAPE_INT6,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=80,
        fused_register_decode=True,
        external=False,
        implemented=False,
        notes="Gate 2 SM80+/SM86 fused cp.async + warp-ballot escape_int6 -> BF16 MMA kernel",
    ),
    BackendCapability(
        name="bitloom_qat_mxfp4_wxa16",
        primitives=(FormatPrimitive.QAT_MXFP4,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=80,
        fused_register_decode=True,
        external=False,
        implemented=False,
        notes="Gate 2 zero-loss E2M1+UE8M0 -> BF16 LUT+exp-add fused kernel",
    ),
    BackendCapability(
        name="bitloom_bitmap_fp_wxa16",
        primitives=(FormatPrimitive.BITMAP_BF16_FP8,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=80,
        fused_register_decode=True,
        external=False,
        implemented=False,
        notes="Gate 2 ZipServ/TCA-TBE style lossless bitmap BF16/FP8 fused decode kernel",
    ),
    BackendCapability(
        name="external_humming_marlin_wxa16",
        primitives=(FormatPrimitive.PLAIN_INT,),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=75,
        fused_register_decode=True,
        external=True,
        implemented=True,
        notes="External Humming / Marlin pass-through for standard fixed-width INT4/5/6",
    ),
    BackendCapability(
        name="bitloom_reference_cpu",
        primitives=(
            FormatPrimitive.ESCAPE_INT6,
            FormatPrimitive.QAT_MXFP4,
            FormatPrimitive.BITMAP_BF16_FP8,
            FormatPrimitive.PLAIN_INT,
            FormatPrimitive.LUT5_SEL,
            FormatPrimitive.LUT4_SILVER,
        ),
        activations=(ActivationDtype.BF16, ActivationDtype.FP16),
        min_sm=0,
        fused_register_decode=False,
        external=False,
        implemented=True,
        notes="Gate 1 reference unpack/dequant oracle for correctness & offline simulation",
    ),
)


def list_capabilities() -> tuple[BackendCapability, ...]:
    return _CAPABILITIES


def resolve_backends(
    primitive: FormatPrimitive,
    activation: ActivationDtype,
    *,
    sm: int = 86,
    implemented_only: bool = False,
) -> list[BackendCapability]:
    """Return compatible backends ordered from most specialized to fallback."""
    matches = [
        cap
        for cap in _CAPABILITIES
        if primitive in cap.primitives
        and activation in cap.activations
        and sm >= cap.min_sm
        and (cap.implemented or not implemented_only)
    ]
    matches.sort(key=lambda c: (not c.fused_register_decode, c.external, -c.min_sm))
    return matches
