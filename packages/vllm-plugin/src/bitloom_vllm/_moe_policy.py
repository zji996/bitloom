"""MoE A-FP8 policy resolution, capability detection, Reverse MoE partitioning, and CPU helpers."""

from __future__ import annotations

import inspect
import logging
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import bitloom_kernels.afp8 as _afp8_mod
from bitloom_core.schema import FormatPrimitive, SuperExpertPolicy
from bitloom_kernels.afp8 import afp8_escape_int7_v2_moe_gemm
from bitloom_kernels.capability import (
    capability_cache_epoch,
    probe_device_capability,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)
from bitloom_kernels.ops import moe_gated_act

from bitloom_vllm.linear import _is_compiling_or_capturing

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("bitloom_vllm.moe")


def _moe_facade(name: str, fallback: Any) -> Any:
    mod = sys.modules.get("bitloom_vllm.moe")
    return getattr(mod, name, fallback) if mod is not None else fallback


_MOE_CANONICAL_RE = re.compile(r"(?:^|\.)(layers\.\d+\..+)$")
DEFAULT_MOE_CHUNK_SIZE = 512

_MOE_AFP8_REG_WARNED_KEYS: set[tuple[int, str, str]] = set()


def _resolve_moe_afp8_policy(layer: Any, device: Any) -> int:
    """Resolve and freeze per-layer dense + routed A-FP8 policies for Format v2 MoE layers."""
    norm_dev = device
    if isinstance(device, str):
        try:
            import torch  # noqa: PLC0415

            norm_dev = torch.device(device)
        except Exception:
            norm_dev = device

    backbone_mode = getattr(layer, "bitloom_backbone_mode", None)
    shared_mode = getattr(layer, "bitloom_shared_mode", None)
    eligible = bool(
        backbone_mode in ("escape_int7_v2", "lut4_silver")
        or shared_mode in ("escape_int7_v2", "lut5_sel")
    )
    layer._bitloom_afp8_eligible = eligible

    cap = _moe_facade("probe_device_capability", probe_device_capability)(norm_dev)
    epoch = capability_cache_epoch()
    reg_error: str | None = None
    fp8_active = bool(cap.supports_fp8_tc and cap.prefill_mode == "fp8")
    if not eligible or not fp8_active:
        afp8_min_m = 0
        routed_enable = False
        routed_min_pairs = 0
        routed_min_pairs_per_expert = 0.0
    else:
        afp8_min_m = int(cap.afp8_min_m)
        routed_enable = bool(
            backbone_mode in ("escape_int7_v2", "lut4_silver") and cap.afp8_routed_enable
        )
        routed_min_pairs = int(cap.afp8_routed_min_pairs) if routed_enable else 0
        routed_min_pairs_per_expert = (
            float(cap.afp8_routed_min_pairs_per_expert) if routed_enable else 0.0
        )
        if afp8_min_m > 0 or routed_enable:
            try:
                if backbone_mode == "lut4_silver":
                    from bitloom_kernels.lut4_silver import (  # noqa: PLC0415
                        ensure_lut4_silver_ops_registered,
                    )

                    ensure_lut4_silver_ops_registered()
                    if shared_mode == "lut5_sel":
                        from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                            ensure_lut5_sel_ops_registered,
                        )

                        ensure_lut5_sel_ops_registered()
                elif shared_mode == "lut5_sel" and backbone_mode != "escape_int7_v2":
                    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                        ensure_lut5_sel_ops_registered,
                    )

                    ensure_lut5_sel_ops_registered()
                else:
                    _afp8_mod.ensure_afp8_prefill_ops_registered()
            except Exception as exc:
                reg_error = f"{type(exc).__name__}: {exc}"
                warn_key = (epoch, str(norm_dev), reg_error)
                if warn_key not in _MOE_AFP8_REG_WARNED_KEYS:
                    _MOE_AFP8_REG_WARNED_KEYS.add(warn_key)
                    logger.warning(
                        "BitLoom MoE A-FP8 prefill op registration failed on %s (%s); "
                        "falling back to WxA16 BF16 (afp8_min_m=0)",
                        norm_dev,
                        reg_error,
                    )
                afp8_min_m = 0
                routed_enable = False
                routed_min_pairs = 0
                routed_min_pairs_per_expert = 0.0

    layer._bitloom_afp8_min_m = afp8_min_m
    layer._bitloom_afp8_routed_enable = routed_enable
    layer._bitloom_afp8_routed_min_pairs = routed_min_pairs
    layer._bitloom_afp8_routed_min_pairs_per_expert = routed_min_pairs_per_expert
    layer._bitloom_afp8_routed_policy = (
        routed_enable,
        routed_min_pairs,
        routed_min_pairs_per_expert,
    )
    layer._bitloom_afp8_epoch = epoch
    layer._bitloom_afp8_device = norm_dev
    layer._bitloom_afp8_reg_error = reg_error
    layer._bitloom_afp8_prefill_mode = cap.prefill_mode
    layer._bitloom_afp8_probe_ratio = float(cap.bf16_to_fp8_ratio)
    return afp8_min_m


def _get_moe_afp8_min_m(layer: Any, device: Any, torch_mod: Any) -> int:
    """Fast cached lookup of dense MoE A-FP8 threshold (CUDA-Graph / Dynamo safe)."""
    afp8_min_m = getattr(layer, "_bitloom_afp8_min_m", None)
    if (
        afp8_min_m is None
        or getattr(layer, "_bitloom_afp8_epoch", -1) != capability_cache_epoch()
        or getattr(layer, "_bitloom_afp8_device", None) != device
    ):
        if not _is_compiling_or_capturing(torch_mod):
            afp8_min_m = _resolve_moe_afp8_policy(layer, device)
        elif afp8_min_m is None:
            afp8_min_m = 0
    return int(afp8_min_m)


def _get_moe_routed_afp8_policy(layer: Any, device: Any, torch_mod: Any) -> tuple[bool, int, float]:
    """Fast cached lookup of routed MoE A-FP8 policy (CUDA-Graph / Dynamo safe)."""
    policy = getattr(layer, "_bitloom_afp8_routed_policy", None)
    if (
        policy is None
        or getattr(layer, "_bitloom_afp8_epoch", -1) != capability_cache_epoch()
        or getattr(layer, "_bitloom_afp8_device", None) != device
    ):
        if not _is_compiling_or_capturing(torch_mod):
            _resolve_moe_afp8_policy(layer, device)
            policy = getattr(layer, "_bitloom_afp8_routed_policy", (False, 0, 0.0))
        elif policy is None:
            policy = (False, 0, 0.0)
    return policy


def _should_use_moe_routed_afp8(
    layer: Any,
    device: Any,
    torch_mod: Any,
    *,
    num_pairs: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
) -> bool:
    """Zero-sync routed MoE A-FP8 gate using Python ints/shapes and frozen policy only."""
    p = int(num_pairs)
    e_eff = max(int(num_experts), 1)
    if p < 1 or not _moe_v2_afp8_shape_ok(layer, hidden_size, inter_size):
        return False
    routed_enable, min_pairs, min_pairs_per_expert = _get_moe_routed_afp8_policy(
        layer, device, torch_mod
    )
    if not routed_enable or min_pairs < 1 or p < min_pairs:
        return False
    return (float(p) / float(e_eff)) >= float(min_pairs_per_expert)


@dataclass(frozen=True)
class _GatedActScaleCaps:
    """Cached signature capabilities for optional ``w2_input_scale`` fusion in ``moe_gated_act``."""

    scale_param: str | None = None
    slots_param: str | None = None
    slots_required: bool = False


_GATED_ACT_CAPS_CACHE: dict[Any, _GatedActScaleCaps] = {}


def _detect_gated_act_scale_caps(fn: Any) -> _GatedActScaleCaps:
    """Inspect and cache optional scale-fusion kwargs on ``moe_gated_act`` (zero hot-path cost)."""
    try:
        cached = _GATED_ACT_CAPS_CACHE.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    caps = _GatedActScaleCaps()
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        params = sig.parameters
        kw_ok = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        scale_param: str | None = None
        for cand in ("w2_input_scale", "output_scale"):
            p = params.get(cand)
            if p is not None and p.kind in kw_ok:
                scale_param = cand
                break

        slots_param: str | None = None
        slots_required = False
        if scale_param is not None:
            for cand in ("backbone_slots", "slot_ids", "expert_slots", "slots"):
                p = params.get(cand)
                if p is not None and p.kind in kw_ok:
                    slots_param = cand
                    slots_required = p.default is inspect.Parameter.empty
                    break
        caps = _GatedActScaleCaps(
            scale_param=scale_param,
            slots_param=slots_param,
            slots_required=slots_required,
        )

    try:
        _GATED_ACT_CAPS_CACHE[fn] = caps
    except TypeError:
        pass
    return caps


def _run_moe_gated_act_with_optional_scale(
    gu: torch.Tensor,
    activation: str,
    w2_input_scale: torch.Tensor | None,
    *,
    backbone_slots: torch.Tensor | None = None,
    has_super_experts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run ``moe_gated_act`` with feature-detected ``w2_input_scale`` fusion when supported.

    Returns ``(act, remaining_w2_input_scale)`` where ``remaining_w2_input_scale`` is ``None``
    when the scale was fused into ``moe_gated_act``, or the original ``w2_input_scale`` when
    falling back to passing ``input_scale`` to the downstream W2 GEMM kernel.
    """
    gated_act_fn = _moe_facade("moe_gated_act", moe_gated_act)
    if w2_input_scale is not None:
        caps = _detect_gated_act_scale_caps(gated_act_fn)
        if caps.scale_param is not None:
            scale_ndim = int(getattr(w2_input_scale, "ndim", 1))
            if scale_ndim >= 2:
                # 2D per-expert [E_b, I] scale requires slot indexing to map each pair and
                # preserve unscaled Super Expert rows where backbone_slots < 0.
                if backbone_slots is not None and caps.slots_param is not None:
                    kwargs: dict[str, Any] = {
                        caps.scale_param: w2_input_scale,
                        caps.slots_param: backbone_slots,
                    }
                    return gated_act_fn(gu, activation, **kwargs), None
            elif backbone_slots is not None and caps.slots_param is not None:
                kwargs = {
                    caps.scale_param: w2_input_scale,
                    caps.slots_param: backbone_slots,
                }
                return gated_act_fn(gu, activation, **kwargs), None
            elif not has_super_experts and not caps.slots_required:
                kwargs = {caps.scale_param: w2_input_scale}
                return gated_act_fn(gu, activation, **kwargs), None

    return gated_act_fn(gu, activation), w2_input_scale


@dataclass(frozen=True)
class _Afp8MoePrebuiltCaps:
    """Cached signature capabilities for ``prebuilt_groups`` reuse on A-FP8 MoE GEMM."""

    supports_prebuilt: bool = False
    supports_out: bool = False
    supports_skip_invalid_zero: bool = False


_AFP8_MOE_CAPS_CACHE: dict[Any, _Afp8MoePrebuiltCaps] = {}


def _detect_afp8_moe_prebuilt_caps(fn: Any) -> _Afp8MoePrebuiltCaps:
    """Inspect and cache optional ``prebuilt_groups`` reuse kwargs on A-FP8 MoE GEMM."""
    try:
        cached = _AFP8_MOE_CAPS_CACHE.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached

    caps = _Afp8MoePrebuiltCaps()
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        params = sig.parameters
        kw_ok = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        has_prebuilt = "prebuilt_groups" in params and params["prebuilt_groups"].kind in kw_ok
        has_pairs_as_tok = (
            "use_pairs_as_tokens" in params and params["use_pairs_as_tokens"].kind in kw_ok
        )
        has_out = "out" in params and params["out"].kind in kw_ok
        has_skip = "skip_invalid_zero" in params and params["skip_invalid_zero"].kind in kw_ok
        caps = _Afp8MoePrebuiltCaps(
            supports_prebuilt=bool(has_prebuilt and has_pairs_as_tok),
            supports_out=bool(has_out),
            supports_skip_invalid_zero=bool(has_skip),
        )

    try:
        _AFP8_MOE_CAPS_CACHE[fn] = caps
    except TypeError:
        pass
    return caps


# Warm pure-Python signature caches once at import time (zero torch import, zero hot-path cost).
_detect_gated_act_scale_caps(moe_gated_act)
_detect_afp8_moe_prebuilt_caps(afp8_escape_int7_v2_moe_gemm)


def _moe_v2_afp8_shape_ok(layer: Any, hidden_size: int, inter_size: int) -> bool:
    cached = getattr(layer, "_bitloom_b_v2_afp8_shape_ok", None)
    if cached is not None:
        return bool(cached)
    if getattr(layer, "bitloom_backbone_mode", None) == "lut4_silver":
        ok = bool(
            hidden_size > 0
            and inter_size > 0
            and hasattr(layer, "bitloom_w13_q_nib")
            and hasattr(layer, "bitloom_w2_q_nib")
        )
        layer._bitloom_b_v2_afp8_shape_ok = ok
        return ok
    w13_mp = layer.bitloom_w13_main_plane
    w2_mp = layer.bitloom_w2_main_plane
    w13_fast = (
        int(w13_mp.shape[3]) == 32
        and (hidden_size & 31) == 0
        and int(w13_mp.shape[2]) == ((hidden_size + 255) >> 8)
    )
    w2_fast = (
        int(w2_mp.shape[3]) == 32
        and (inter_size & 31) == 0
        and int(w2_mp.shape[2]) == ((inter_size + 255) >> 8)
    )
    ok = bool(w13_fast and w2_fast)
    layer._bitloom_b_v2_afp8_shape_ok = ok
    return ok


def _resolve_moe_chunk_size(explicit: int | None = None) -> int:
    """Resolve token chunk size for large-M MoE forward (`<= 0` disables chunking)."""
    if explicit is not None:
        return int(explicit)
    raw = os.environ.get("BITLOOM_MOE_CHUNK_SIZE")
    if raw is None or not raw.strip():
        return DEFAULT_MOE_CHUNK_SIZE
    try:
        return int(raw.strip())
    except ValueError:
        return DEFAULT_MOE_CHUNK_SIZE


@dataclass(frozen=True)
class RouteSplitResult:
    """Pure-Python routing partition output for a batch of top-k expert assignments."""

    backbone_mask: tuple[tuple[bool, ...], ...]
    masked_topk_ids: tuple[tuple[int, ...], ...]
    super_hits: dict[int, tuple[tuple[int, int], ...]]
    any_super_hit: bool
    super_token_count: int


@dataclass(frozen=True)
class ReverseMoEPartition:
    """Static expert partition separating homogeneous backbone from sparse Super Experts."""

    layer_name: str
    num_experts: int
    super_expert_ids: tuple[int, ...]
    backbone_expert_ids: tuple[int, ...]
    quantize_shared_experts: bool = True
    super_expert_primitive: FormatPrimitive = FormatPrimitive.BITMAP_BF16_FP8
    backbone_primitive: FormatPrimitive = FormatPrimitive.ESCAPE_INT6

    def __post_init__(self) -> None:
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        super_set = set(self.super_expert_ids)
        if len(super_set) != len(self.super_expert_ids):
            raise ValueError("super_expert_ids must not contain duplicates")
        for eid in self.super_expert_ids:
            if not (0 <= eid < self.num_experts):
                raise ValueError(
                    f"super expert id {eid} out of range [0, {self.num_experts}) "
                    f"for layer {self.layer_name!r}"
                )

    @classmethod
    def from_policy(
        cls,
        layer_name: str,
        num_experts: int,
        policy: SuperExpertPolicy,
        *,
        backbone_primitive: FormatPrimitive = FormatPrimitive.ESCAPE_INT6,
    ) -> ReverseMoEPartition:
        """Build a validated Reverse MoE partition from a `SuperExpertPolicy`."""
        raw_ids: list[int] = []
        if policy.enabled:
            if layer_name in policy.super_expert_indices:
                raw_ids = list(policy.super_expert_indices[layer_name])
            else:
                best_prefix = ""
                for prefix, ids in policy.super_expert_indices.items():
                    if layer_name.startswith(prefix) and len(prefix) > len(best_prefix):
                        best_prefix = prefix
                        raw_ids = list(ids)
                if not best_prefix:
                    m_tail = _MOE_CANONICAL_RE.search(layer_name)
                    if m_tail is not None:
                        tail = m_tail.group(1)
                        for prefix, ids in policy.super_expert_indices.items():
                            m_cand = _MOE_CANONICAL_RE.search(prefix)
                            if m_cand is not None and (
                                tail == m_cand.group(1) or tail.startswith(f"{m_cand.group(1)}.")
                            ):
                                raw_ids = list(ids)
                                break

        unique_super = tuple(sorted(set(int(x) for x in raw_ids)))
        if len(unique_super) > policy.max_super_experts_per_layer:
            raise ValueError(
                f"layer {layer_name!r} specifies {len(unique_super)} super experts, "
                f"exceeding max_super_experts_per_layer={policy.max_super_experts_per_layer}"
            )
        super_set = set(unique_super)
        backbone_ids = tuple(eid for eid in range(num_experts) if eid not in super_set)
        return cls(
            layer_name=layer_name,
            num_experts=num_experts,
            super_expert_ids=unique_super,
            backbone_expert_ids=backbone_ids,
            quantize_shared_experts=policy.quantize_shared_experts,
            super_expert_primitive=policy.super_expert_primitive,
            backbone_primitive=backbone_primitive,
        )

    def is_super_expert(self, expert_id: int) -> bool:
        return expert_id in self.super_expert_ids

    def split_routes(self, topk_ids: Sequence[Sequence[int]]) -> RouteSplitResult:
        """Split a batch of top-k routes into masked backbone slots and sparse super hits.

        Pure-Python implementation usable in CPU-only verification without `torch`.
        """
        super_set = set(self.super_expert_ids)
        backbone_mask: list[tuple[bool, ...]] = []
        masked_ids: list[tuple[int, ...]] = []
        hits_by_expert: dict[int, list[tuple[int, int]]] = {}
        hit_tokens: set[int] = set()

        for tok_idx, row in enumerate(topk_ids):
            row_mask: list[bool] = []
            row_masked: list[int] = []
            for slot_idx, raw_eid in enumerate(row):
                eid = int(raw_eid)
                if eid in super_set:
                    row_mask.append(False)
                    row_masked.append(-1)
                    hits_by_expert.setdefault(eid, []).append((tok_idx, slot_idx))
                    hit_tokens.add(tok_idx)
                else:
                    row_mask.append(True)
                    row_masked.append(eid)
            backbone_mask.append(tuple(row_mask))
            masked_ids.append(tuple(row_masked))

        frozen_hits = {eid: tuple(pairs) for eid, pairs in sorted(hits_by_expert.items())}
        return RouteSplitResult(
            backbone_mask=tuple(backbone_mask),
            masked_topk_ids=tuple(masked_ids),
            super_hits=frozen_hits,
            any_super_hit=bool(frozen_hits),
            super_token_count=len(hit_tokens),
        )


_VALID_MOE_ACTIVATIONS: frozenset[str] = frozenset({"silu", "gelu_tanh", "gelu"})


def _normalize_moe_activation(activation: Any) -> str:
    """Normalize MoE activation string or vLLM `MoEActivation` enum to canonical name."""
    raw = getattr(activation, "value", activation)
    if not isinstance(raw, str):
        raise ValueError(f"Unsupported MoE activation: {activation!r}")
    name = raw.strip().lower()
    if name == "gelu_pytorch_tanh":
        name = "gelu_tanh"
    if name not in _VALID_MOE_ACTIVATIONS:
        raise ValueError(
            f"Unsupported MoE activation {activation!r}; "
            f"expected one of ('silu', 'gelu_tanh', 'gelu_pytorch_tanh', 'gelu')"
        )
    return name


def _apply_gated_activation(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    if activation == "silu":
        act = F.silu(gate)
    elif activation == "gelu_tanh":
        act = F.gelu(gate, approximate="tanh")
    elif activation == "gelu":
        act = F.gelu(gate)
    else:
        raise ValueError(f"Unsupported MoE activation: {activation!r}")
    if not torch.is_grad_enabled():
        act.mul_(up)
        return act
    return act * up


def _gated_bf16_mlp(
    x_bf16: torch.Tensor,
    w13_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    activation: str = "silu",
) -> torch.Tensor:
    import torch.nn.functional as F

    gate_up = F.linear(x_bf16, w13_bf16)
    gate, up = gate_up.chunk(2, dim=-1)
    act = _apply_gated_activation(gate, up, activation)
    del gate_up, gate, up
    out = F.linear(act, w2_bf16)
    del act
    return out


_swiglu_bf16_mlp = _gated_bf16_mlp


def _cpu_dequant_linear(
    x_2d: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    block_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    *,
    in_features: int,
    k_group: int,
    logical_bits: int,
) -> torch.Tensor:
    import torch

    ev_bits = 6 if escape_values.dtype == torch.uint8 else 8
    packed = EscapeInt6GpuWeight(
        main_plane=main_plane,
        escape_values=escape_values,
        block_escape_offsets=block_offsets,
        row_scale=row_scale,
        out_features=int(row_scale.shape[0]),
        in_features=in_features,
        logical_bits=logical_bits,
        k_group=k_group,
        escape_value_bits=ev_bits,
    )
    w_f32 = unpack_escape_int6_from_gpu(packed, dequantize=True)
    x_f32 = x_2d.to(torch.float32)
    if input_scale is not None:
        x_f32 = x_f32 * input_scale.to(device=x_2d.device, dtype=torch.float32)
    return torch.nn.functional.linear(x_f32, w_f32.to(device=x_2d.device)).to(x_2d.dtype)


def _cpu_dequant_linear_v2(
    x_2d: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    offset_page_bases: torch.Tensor,
    offset_local_u16: torch.Tensor,
    row_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    *,
    in_features: int,
    k_group: int,
) -> torch.Tensor:
    import torch

    packed = EscapeInt7V2GpuWeight(
        main_plane=main_plane,
        escape_values=escape_values,
        offset_page_bases=offset_page_bases,
        offset_local_u16=offset_local_u16,
        row_scale=row_scale,
        out_features=int(row_scale.shape[0]),
        in_features=in_features,
        k_group=k_group,
    )
    w_f32 = unpack_escape_int7_v2_from_gpu(packed, dequantize=True)
    x_f32 = x_2d.to(torch.float32)
    if input_scale is not None:
        x_f32 = x_f32 * input_scale.to(device=x_2d.device, dtype=torch.float32)
    return torch.nn.functional.linear(x_f32, w_f32.to(device=x_2d.device)).to(x_2d.dtype)
