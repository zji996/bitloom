"""vLLM V1 offline Reverse MoE `nn.Parameter` registration, `weight_loader`, and TP/EP sharding.

Supports order-independent zero-unpack loading of offline Reverse MoE checkpoints
(`online_packing=False`) produced by `bitloom_packer.encoders.moe_checkpoint`:
1. Backbone routed experts (`w13_*`, `w2_*`) in contiguous `[E_b, ...]` GPU cache-line layout
   with globally monotonic `block_escape_offsets` and optional BF16 per-expert `input_scale`.
2. Fixed-slot lossless BF16 Super Experts (`super_w13`, `super_w2`).
3. Optional built-in Shared Experts (`shared_*` in `escape_int7` or `bf16`).
4. Tensor Parallelism (`TP >= 2`): zero-unpack two-segment (`gate` + `up`) N-dim slicing &
   offset rebasing on `w13` / `super_w13` / `shared_w13`, and vectorized `k_group` K-block
   slicing & rebasing on `w2` / `super_w2` / `shared_w2` (with lossless integer repack fallback
   when `intermediate_size_per_partition` is not `k_group`-aligned).
5. Expert Parallelism (`EP >= 2`): zero-unpack expert-axis subsetting & global offset rebasing,
   plus global-ID `bitloom_backbone_slot_map` / `bitloom_super_slot_map` (`-1` on non-local
   experts) for 100% CUDA-Graph-Safe execution.

All `torch` imports are deferred inside functions so the pure-CPU gate imports zero heavy deps,
and zero `vllm.*` modules are imported outside `bitloom_vllm.compat`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
    FormatPrimitive,
    SuperExpertPolicy,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    pack_escape_int6_for_gpu,
    pack_escape_int7_v2_for_gpu,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)
from bitloom_kernels.ops import ensure_escape_int6_ops_registered

from bitloom_vllm._moe_lut4_silver import (  # noqa: F401
    OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES,
    OfflineLut4SilverMoELoadState,
    cleanup_offline_lut4_silver_moe_parameters,
    finalize_offline_lut4_silver_moe_weights,
    register_offline_lut4_silver_moe_parameters,
)
from bitloom_vllm._moe_lut5 import (  # noqa: F401
    OFFLINE_LUT5_MOE_PARAM_NAMES,
    OfflineLut5MoELoadState,
    cleanup_offline_lut5_moe_parameters,
    finalize_offline_lut5_moe_weights,
    register_offline_lut5_moe_parameters,
)
from bitloom_vllm._moe_weight_loader_helpers import (  # noqa: F401
    _ALL_ESCAPE_SUFFIXES,
    _CORE_SUFFIXES,
    _CORE_V2_SUFFIXES,
    _OFFLINE_MOE_PARAM_SET,
    _V2_EXTRA_SUFFIXES,
    ALL_OFFLINE_MOE_PARAM_NAMES,
    OFFLINE_MOE_PARAM_NAMES,
    OFFLINE_MOE_V2_EXTRA_PARAM_NAMES,
    OfflineMoELoadState,
    _BackboneStageStaging,
    _coerce_optional_balance_plan,
    _concat_two_escaped_row_segments,
    _concat_two_v2_row_segments,
    _extract_layer_map_if_multilayer,
    _gather_escape_segments,
    _gather_v2_escape_segments,
    _is_contiguous_range,
    _maybe_resolve_backbone_escapes,
    _resolve_ep_expert_to_rank_override,
    _resolve_moe_parallel_topology,
    _resolve_unaligned_w2_stage,
    _select_dim0,
)
from bitloom_vllm.compat.vllm_v1 import set_weight_attrs
from bitloom_vllm.ep_balance import EPBalancePlan
from bitloom_vllm.linear import _set_layer_buffer
from bitloom_vllm.weight_loader import (
    _KSliceSpec,
    _slice_escape_k_blocks_bo_ev,
    _slice_escape_rows_bo_ev,
    _slice_v2_k_blocks_pb_loc_ev,
    _slice_v2_rows_pb_loc_ev,
    _validate_v2_offsets_and_escape_stream,
)

if TYPE_CHECKING:
    import torch

    from bitloom_vllm.moe import ReverseMoEPartition


def _ingest_moe_tensor(
    state: OfflineMoELoadState,
    param_name: str,
    loaded_weight: torch.Tensor,
    eff_device: Any,
) -> torch.Tensor | None:
    import torch  # noqa: PLC0415

    state.target_device = eff_device
    b_indices = state.local_b_ckpt_indices
    s_indices = state.local_s_ckpt_indices
    g0 = state.tp_rank * state.inter_part
    g1 = g0 + state.inter_part
    u0 = state.inter_full + g0
    u1 = state.inter_full + g1

    if param_name == "super_w13":
        sel = _select_dim0(loaded_weight, s_indices)
        if state.tp_size > 1 and sel.shape[0] > 0:
            sel = torch.cat([sel[:, g0:g1, :], sel[:, u0:u1, :]], dim=1)
        elif sel.shape[0] == 0:
            sel = torch.empty((0, 2 * state.inter_part, state.hidden_size), dtype=torch.bfloat16)
        state.super_w13 = sel.to(device=eff_device, dtype=torch.bfloat16).contiguous()
        return state.super_w13

    if param_name == "super_w2":
        sel = _select_dim0(loaded_weight, s_indices)
        if state.tp_size > 1 and sel.shape[0] > 0:
            sel = sel[:, :, g0:g1]
        elif sel.shape[0] == 0:
            sel = torch.empty((0, state.hidden_size, state.inter_part), dtype=torch.bfloat16)
        state.super_w2 = sel.to(device=eff_device, dtype=torch.bfloat16).contiguous()
        return state.super_w2

    if param_name.startswith("shared_"):
        if state.ep_rank == 0:
            state.shared_raw[param_name] = loaded_weight
        else:
            state.shared_raw["__skipped_ep__"] = True
        return None

    tag = "w13" if param_name.startswith("w13_") else "w2"
    suffix = param_name[len(tag) + 1 :]
    stage = state.w13 if tag == "w13" else state.w2
    unaligned_w2 = tag == "w2" and not state.w2_is_block_aligned
    words = state.k_group // 8

    if suffix == TENSOR_SUFFIX_MAIN_PLANE:
        if unaligned_w2:
            stage.unaligned_raw_mp = _select_dim0(loaded_weight, b_indices).to(torch.uint32)
            return None
        sel = _select_dim0(loaded_weight, b_indices)
        if sel.shape[0] == 0:
            n_local = (2 * state.inter_part) if tag == "w13" else state.hidden_size
            k_local = state.hidden_size if tag == "w13" else state.inter_part
            kb_local = (
                (k_local + state.k_group - 1) // state.k_group if (n_local and k_local) else 0
            )
            sliced = torch.empty((0, n_local, kb_local, words), dtype=torch.uint32)
        elif tag == "w13":
            sliced = (
                sel
                if state.tp_size == 1
                else torch.cat([sel[:, g0:g1, :, :], sel[:, u0:u1, :, :]], dim=1)
            )
        else:
            kb0 = g0 // state.k_group
            kb1 = (g1 + state.k_group - 1) // state.k_group
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1, :]
        stage.main_plane = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
        return stage.main_plane

    if suffix == TENSOR_SUFFIX_ROW_SCALE:
        if unaligned_w2:
            stage.unaligned_raw_rs = _select_dim0(loaded_weight, b_indices).to(torch.float32)
            return None
        sel = _select_dim0(loaded_weight, b_indices)
        if sel.shape[0] == 0:
            n_local = (2 * state.inter_part) if tag == "w13" else state.hidden_size
            sliced = torch.empty((0, n_local), dtype=torch.float32)
        elif tag == "w13" and state.tp_size > 1:
            sliced = torch.cat([sel[:, g0:g1], sel[:, u0:u1]], dim=1)
        else:
            sliced = sel
        stage.row_scale = sliced.to(device=eff_device, dtype=torch.float32).contiguous()
        return stage.row_scale

    if suffix == TENSOR_SUFFIX_BLOCK_OFFSETS:
        if stage.is_v2 is True:
            raise ValueError(
                f"MoE {state.prefix!r} {tag} cannot mix Format v1 block_escape_offsets "
                f"and v2 offset_page_bases/offset_local_u16"
            )
        stage.is_v2 = False
        stage.pending_raw_bo = loaded_weight
        _maybe_resolve_backbone_escapes(state, tag)
        return stage.block_escape_offsets

    if suffix == TENSOR_SUFFIX_OFFSET_PAGE_BASES:
        if stage.is_v2 is False:
            raise ValueError(
                f"MoE {state.prefix!r} {tag} cannot mix Format v1 block_escape_offsets "
                f"and v2 offset_page_bases"
            )
        stage.is_v2 = True
        stage.pending_raw_pb = loaded_weight
        _maybe_resolve_backbone_escapes(state, tag)
        return stage.offset_page_bases

    if suffix == TENSOR_SUFFIX_OFFSET_LOCAL_U16:
        if stage.is_v2 is False:
            raise ValueError(
                f"MoE {state.prefix!r} {tag} cannot mix Format v1 block_escape_offsets "
                f"and v2 offset_local_u16"
            )
        stage.is_v2 = True
        stage.pending_raw_loc = loaded_weight
        _maybe_resolve_backbone_escapes(state, tag)
        return stage.offset_local_u16

    if suffix == TENSOR_SUFFIX_ESCAPE_VALUES:
        stage.pending_raw_ev = loaded_weight
        _maybe_resolve_backbone_escapes(state, tag)
        return stage.escape_values

    if suffix == TENSOR_SUFFIX_INPUT_SCALE:
        sel = _select_dim0(loaded_weight, b_indices)
        if sel.shape[0] == 0:
            stage.input_scale = None
            return None
        if tag == "w2" and state.tp_size > 1:
            sel = sel[:, g0:g1]
        stage.input_scale = sel.to(device=eff_device, dtype=torch.bfloat16).contiguous()
        return stage.input_scale

    raise ValueError(f"Unsupported offline BitLoom MoE parameter {param_name!r}")


def register_offline_moe_parameters(
    layer: Any,
    *,
    prefix: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    k_group: int,
    logical_bits: int,
    super_expert_policy: SuperExpertPolicy,
    backbone_primitive: FormatPrimitive,
    extra_weight_attrs: Mapping[str, Any],
    escape_value_bits: int = 8,
    ep_expert_to_rank: Sequence[int] | Mapping[Any, Any] | None = None,
    ep_balance_plan: EPBalancePlan | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> OfflineMoELoadState:
    """Register zero-byte `nn.Parameter` placeholders + custom `weight_loader` hooks on `layer`."""
    import torch  # noqa: PLC0415

    from bitloom_vllm.moe import ReverseMoEPartition  # noqa: PLC0415

    inter_part = int(intermediate_size_per_partition)
    tp_size, tp_rank, ep_size, ep_rank, e_global, inter_full, owned_eids, rank_map = (
        _resolve_moe_parallel_topology(
            layer,
            num_experts,
            inter_part,
            extra_weight_attrs,
            prefix=prefix,
            ep_expert_to_rank=ep_expert_to_rank,
            ep_balance_plan=ep_balance_plan,
            checkpoint_dir=checkpoint_dir,
        )
    )
    global_partition = ReverseMoEPartition.from_policy(
        prefix,
        e_global,
        super_expert_policy,
        backbone_primitive=backbone_primitive,
    )
    owned_set = set(owned_eids)
    local_b_ckpt_indices = tuple(
        idx for idx, eid in enumerate(global_partition.backbone_expert_ids) if eid in owned_set
    )
    local_s_ckpt_indices = tuple(
        idx for idx, eid in enumerate(global_partition.super_expert_ids) if eid in owned_set
    )
    local_backbone_eids = tuple(
        global_partition.backbone_expert_ids[idx] for idx in local_b_ckpt_indices
    )
    local_super_eids = tuple(global_partition.super_expert_ids[idx] for idx in local_s_ckpt_indices)

    local_partition = ReverseMoEPartition(
        layer_name=prefix,
        num_experts=e_global,
        super_expert_ids=local_super_eids,
        backbone_expert_ids=local_backbone_eids,
        quantize_shared_experts=global_partition.quantize_shared_experts,
        super_expert_primitive=global_partition.super_expert_primitive,
        backbone_primitive=global_partition.backbone_primitive,
    )

    layer.bitloom_partition = local_partition
    layer.bitloom_num_experts = e_global
    layer.bitloom_hidden_size = int(hidden_size)
    layer.bitloom_intermediate_size = inter_part
    layer.bitloom_k_group = k_group
    layer.bitloom_logical_bits = logical_bits
    layer.bitloom_ep_expert_to_rank = rank_map

    probe_tensor = torch.empty((0,), dtype=torch.uint32)
    target_device = probe_tensor.device

    state = OfflineMoELoadState(
        prefix=prefix,
        global_num_experts=e_global,
        local_num_experts=len(owned_eids),
        hidden_size=int(hidden_size),
        inter_part=inter_part,
        inter_full=inter_full,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        k_group=k_group,
        logical_bits=logical_bits,
        global_partition=global_partition,
        local_partition=local_partition,
        local_b_ckpt_indices=local_b_ckpt_indices,
        local_s_ckpt_indices=local_s_ckpt_indices,
        target_device=target_device,
        ep_expert_to_rank=rank_map,
    )
    layer._bitloom_moe_offline_state = state

    _loader_only_keys = frozenset(
        {"weight_loader", "ep_expert_to_rank", "ep_balance_plan", "checkpoint_dir"}
    )
    filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k not in _loader_only_keys}

    ev_dtype = torch.uint8 if escape_value_bits == 6 else torch.int8

    def _dtype_for_param(pname: str) -> torch.dtype:
        if (
            pname.endswith(TENSOR_SUFFIX_MAIN_PLANE)
            or pname.endswith(TENSOR_SUFFIX_BLOCK_OFFSETS)
            or pname.endswith(TENSOR_SUFFIX_OFFSET_PAGE_BASES)
        ):
            return torch.uint32
        if pname.endswith(TENSOR_SUFFIX_OFFSET_LOCAL_U16):
            return torch.uint16
        if pname.endswith(TENSOR_SUFFIX_ESCAPE_VALUES):
            return ev_dtype
        if pname.endswith(TENSOR_SUFFIX_ROW_SCALE):
            return torch.float32
        return torch.bfloat16

    def _make_loader(pname: str) -> Callable[..., bool | None]:
        def _weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            *args: Any,
            return_success: bool = False,
            **kwargs: Any,
        ) -> bool | None:
            del args, kwargs
            eff_dev = param.device if param.device.type != "meta" else state.target_device
            if eff_dev.type == "meta":
                eff_dev = loaded_weight.device
            sliced = _ingest_moe_tensor(state, pname, loaded_weight, eff_dev)
            if sliced is not None:
                param.data = sliced
            return True if return_success else None

        return _weight_loader

    for pname in ALL_OFFLINE_MOE_PARAM_NAMES:
        placeholder = torch.empty((0,), dtype=_dtype_for_param(pname))
        param = torch.nn.Parameter(placeholder, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(pname)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(pname, param)
        else:
            setattr(layer, pname, param)

    # Intercept vLLM 0.34 `RoutedExperts.load_weights` on child modules so
    # `AutoWeightsLoader(model)` routes offline BitLoom tensor names directly to
    # `param.weight_loader` with zero vLLM Fork.
    orig_lw = getattr(layer, "load_weights", None)
    if callable(orig_lw):
        inst_dict = getattr(layer, "__dict__", {})
        state.had_instance_load_weights = "load_weights" in inst_dict
        state.orig_load_weights = orig_lw

        def _offline_aware_load_weights(
            weights: Iterable[tuple[str, torch.Tensor]],
        ) -> Iterable[str]:
            unmatched: list[tuple[str, torch.Tensor]] = []
            for w_name, w_tensor in weights:
                if w_name in _OFFLINE_MOE_PARAM_SET:
                    p = getattr(layer, w_name, None)
                    loader = getattr(p, "weight_loader", None) if p is not None else None
                    if callable(loader):
                        loader(p, w_tensor)
                        yield w_name
                        continue
                unmatched.append((w_name, w_tensor))
            if unmatched:
                rem = orig_lw(unmatched)
                if rem is not None:
                    yield from rem

        layer.load_weights = _offline_aware_load_weights

    return state


def cleanup_offline_moe_parameters(layer: Any) -> None:
    """Remove temporary offline `nn.Parameter` placeholders and restore `load_weights`."""
    state: OfflineMoELoadState | None = getattr(layer, "_bitloom_moe_offline_state", None)
    if state is not None and state.orig_load_weights is not None:
        if state.had_instance_load_weights:
            layer.load_weights = state.orig_load_weights
        elif "load_weights" in getattr(layer, "__dict__", {}):
            delattr(layer, "load_weights")

    params = getattr(layer, "_parameters", None)
    for pname in ALL_OFFLINE_MOE_PARAM_NAMES:
        if isinstance(params, dict) and pname in params:
            del params[pname]
        elif hasattr(layer, pname):
            try:
                delattr(layer, pname)
            except AttributeError:
                setattr(layer, pname, None)

    if hasattr(layer, "_bitloom_moe_offline_state"):
        delattr(layer, "_bitloom_moe_offline_state")


def _finalize_shared_expert_buffers(
    layer: Any,
    state: OfflineMoELoadState,
    *,
    is_v2_backbone: bool | None = None,
) -> None:
    import torch  # noqa: PLC0415

    raw = state.shared_raw
    if not raw or state.ep_rank > 0:
        layer.bitloom_shared_mode = "none"
        return

    dev = state.target_device
    has_bf16 = "shared_w13" in raw or "shared_w2" in raw
    has_esc = any(k.startswith(("shared_w13_", "shared_w2_")) for k in raw)
    if has_bf16 and has_esc:
        raise ValueError(f"MoE {state.prefix!r} received conflicting BF16 and escape_int7 shared_*")

    if has_bf16:
        if "shared_w13" not in raw or "shared_w2" not in raw:
            raise RuntimeError(
                f"MoE {state.prefix!r} requires both shared_w13 and shared_w2 for BF16 shared mode"
            )
        sw13 = raw["shared_w13"]
        sw2 = raw["shared_w2"]
        sh_inter_full = int(sw2.shape[1])
        sh_inter_part = sh_inter_full // state.tp_size
        if state.tp_size > 1:
            g0 = state.tp_rank * sh_inter_part
            g1 = g0 + sh_inter_part
            u0 = sh_inter_full + g0
            u1 = sh_inter_full + g1
            sw13 = torch.cat([sw13[g0:g1, :], sw13[u0:u1, :]], dim=0)
            sw2 = sw2[:, g0:g1]
        layer.bitloom_shared_mode = "bf16"
        _set_layer_buffer(
            layer, "bitloom_shared_w13", sw13.to(device=dev, dtype=torch.bfloat16).contiguous()
        )
        _set_layer_buffer(
            layer, "bitloom_shared_w2", sw2.to(device=dev, dtype=torch.bfloat16).contiguous()
        )
        return

    has_v2_shared = any(
        f"shared_{tag}_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in raw
        or f"shared_{tag}_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in raw
        for tag in ("w13", "w2")
    )
    has_v1_shared = any(
        f"shared_{tag}_{TENSOR_SUFFIX_BLOCK_OFFSETS}" in raw for tag in ("w13", "w2")
    )
    if has_v2_shared and has_v1_shared:
        raise ValueError(
            f"MoE {state.prefix!r} received conflicting Format v1 and v2 shared_* tensors"
        )
    if is_v2_backbone is not None and (has_v2_shared or has_v1_shared):
        if has_v2_shared != is_v2_backbone:
            raise ValueError(
                f"MoE layer {state.prefix!r} cannot mix Format "
                f"{'v2' if is_v2_backbone else 'v1'} routed backbone with Format "
                f"{'v2' if has_v2_shared else 'v1'} shared experts"
            )

    if has_v2_shared:
        for tag in ("w13", "w2"):
            missing = [s for s in _CORE_V2_SUFFIXES if f"shared_{tag}_{s}" not in raw]
            if missing:
                raise RuntimeError(
                    f"MoE {state.prefix!r} missing shared_{tag} v2 offline tensors: {missing}"
                )
        w13_mp_raw = raw[f"shared_w13_{TENSOR_SUFFIX_MAIN_PLANE}"]
        w13_ev_raw = raw[f"shared_w13_{TENSOR_SUFFIX_ESCAPE_VALUES}"]
        w13_pb_raw = raw[f"shared_w13_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"]
        w13_loc_raw = raw[f"shared_w13_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"]
        w13_rs_raw = raw[f"shared_w13_{TENSOR_SUFFIX_ROW_SCALE}"]
        w13_is_raw = raw.get(f"shared_w13_{TENSOR_SUFFIX_INPUT_SCALE}")

        sh_inter_full = int(w13_mp_raw.shape[0]) // 2
        sh_inter_part = sh_inter_full // state.tp_size
        kb_sh13 = int(w13_mp_raw.shape[1])

        if state.tp_size == 1:
            if w13_ev_raw.dtype != torch.uint8:
                raise ValueError(
                    f"MoE {state.prefix!r} shared_w13_escape_values must have dtype uint8 "
                    f"for Format v2, got {w13_ev_raw.dtype}"
                )
            _validate_v2_offsets_and_escape_stream(
                w13_pb_raw,
                w13_loc_raw,
                w13_ev_raw,
                num_k_blocks=kb_sh13,
                n_total=int(w13_mp_raw.shape[0]),
                context=f" in MoE {state.prefix!r} shared_w13",
            )
            sh13_mp = w13_mp_raw.to(device=dev, dtype=torch.uint32).contiguous()
            sh13_ev = w13_ev_raw.to(device=dev).contiguous()
            sh13_pb = w13_pb_raw.to(device=dev, dtype=torch.uint32).contiguous()
            sh13_loc = w13_loc_raw.to(device=dev, dtype=torch.uint16).contiguous()
            sh13_rs = w13_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
        else:
            g0 = state.tp_rank * sh_inter_part
            g1 = g0 + sh_inter_part
            u0 = sh_inter_full + g0
            u1 = sh_inter_full + g1
            pb_g, loc_g, ev_g = _slice_v2_rows_pb_loc_ev(
                w13_pb_raw, w13_loc_raw, w13_ev_raw, g0, sh_inter_part, kb_sh13, dev
            )
            pb_u, loc_u, ev_u = _slice_v2_rows_pb_loc_ev(
                w13_pb_raw, w13_loc_raw, w13_ev_raw, u0, sh_inter_part, kb_sh13, dev
            )
            sh13_mp, sh13_ev, sh13_pb, sh13_loc, sh13_rs = _concat_two_v2_row_segments(
                w13_mp_raw[g0:g1],
                pb_g,
                loc_g,
                ev_g,
                w13_rs_raw[g0:g1],
                w13_mp_raw[u0:u1],
                pb_u,
                loc_u,
                ev_u,
                w13_rs_raw[u0:u1],
                dev,
            )
        sh13_is = (
            w13_is_raw.to(device=dev, dtype=torch.bfloat16).contiguous()
            if w13_is_raw is not None
            else None
        )

        w2_mp_raw = raw[f"shared_w2_{TENSOR_SUFFIX_MAIN_PLANE}"]
        w2_ev_raw = raw[f"shared_w2_{TENSOR_SUFFIX_ESCAPE_VALUES}"]
        w2_pb_raw = raw[f"shared_w2_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"]
        w2_loc_raw = raw[f"shared_w2_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"]
        w2_rs_raw = raw[f"shared_w2_{TENSOR_SUFFIX_ROW_SCALE}"]
        w2_is_raw = raw.get(f"shared_w2_{TENSOR_SUFFIX_INPUT_SCALE}")

        if state.tp_size == 1:
            if w2_ev_raw.dtype != torch.uint8:
                raise ValueError(
                    f"MoE {state.prefix!r} shared_w2_escape_values must have dtype uint8 "
                    f"for Format v2, got {w2_ev_raw.dtype}"
                )
            _validate_v2_offsets_and_escape_stream(
                w2_pb_raw,
                w2_loc_raw,
                w2_ev_raw,
                num_k_blocks=int(w2_mp_raw.shape[1]),
                n_total=int(w2_mp_raw.shape[0]),
                context=f" in MoE {state.prefix!r} shared_w2",
            )
            sh2_mp = w2_mp_raw.to(device=dev, dtype=torch.uint32).contiguous()
            sh2_ev = w2_ev_raw.to(device=dev).contiguous()
            sh2_pb = w2_pb_raw.to(device=dev, dtype=torch.uint32).contiguous()
            sh2_loc = w2_loc_raw.to(device=dev, dtype=torch.uint16).contiguous()
            sh2_rs = w2_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
            sh2_is = (
                w2_is_raw.to(device=dev, dtype=torch.bfloat16).contiguous()
                if w2_is_raw is not None
                else None
            )
        else:
            k0 = state.tp_rank * sh_inter_part
            k_spec = _KSliceSpec(
                k_start=k0,
                k_count=sh_inter_part,
                k_total=sh_inter_full,
                k_group=state.k_group,
                out_features=state.hidden_size,
            )
            if k_spec.is_block_aligned:
                kb0 = k0 // state.k_group
                kb1 = (k0 + sh_inter_part + state.k_group - 1) // state.k_group
                sh2_mp = w2_mp_raw[:, kb0:kb1, :].to(device=dev, dtype=torch.uint32).contiguous()
                sh2_rs = w2_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
                sh2_pb, sh2_loc, sh2_ev = _slice_v2_k_blocks_pb_loc_ev(
                    w2_pb_raw, w2_loc_raw, w2_ev_raw, k_spec, dev
                )
            else:
                full_sh2_v2 = EscapeInt7V2GpuWeight(
                    main_plane=w2_mp_raw.to(torch.uint32).contiguous(),
                    escape_values=w2_ev_raw.to(torch.uint8).contiguous(),
                    offset_page_bases=w2_pb_raw.to(torch.uint32).contiguous(),
                    offset_local_u16=w2_loc_raw.to(torch.uint16).contiguous(),
                    row_scale=w2_rs_raw.to(torch.float32).contiguous(),
                    out_features=state.hidden_size,
                    in_features=sh_inter_full,
                    k_group=state.k_group,
                )
                q_sh2 = unpack_escape_int7_v2_from_gpu(full_sh2_v2, dequantize=False)
                repacked_sh2_v2 = pack_escape_int7_v2_for_gpu(
                    q_sh2[:, k0 : k0 + sh_inter_part].to(device=dev),
                    w2_rs_raw.to(device=dev, dtype=torch.float32),
                    k_group=state.k_group,
                )
                sh2_mp = repacked_sh2_v2.main_plane.to(device=dev).contiguous()
                sh2_ev = repacked_sh2_v2.escape_values.to(device=dev).contiguous()
                sh2_pb = repacked_sh2_v2.offset_page_bases.to(device=dev).contiguous()
                sh2_loc = repacked_sh2_v2.offset_local_u16.to(device=dev).contiguous()
                sh2_rs = repacked_sh2_v2.row_scale.to(device=dev).contiguous()
            sh2_is = (
                w2_is_raw[k0 : k0 + sh_inter_part].to(device=dev, dtype=torch.bfloat16).contiguous()
                if w2_is_raw is not None
                else None
            )

        layer.bitloom_shared_mode = "escape_int7_v2"
        for tag, mp_t, ev_t, pb_t, loc_t, rs_t, is_t in (
            ("w13", sh13_mp, sh13_ev, sh13_pb, sh13_loc, sh13_rs, sh13_is),
            ("w2", sh2_mp, sh2_ev, sh2_pb, sh2_loc, sh2_rs, sh2_is),
        ):
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_main_plane", mp_t)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_escape_values", ev_t)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_offset_page_bases", pb_t)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_offset_local_u16", loc_t)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_block_escape_offsets", None)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_row_scale", rs_t)
            _set_layer_buffer(layer, f"bitloom_shared_{tag}_input_scale", is_t)
        return

    for tag in ("w13", "w2"):
        missing = [s for s in _CORE_SUFFIXES if f"shared_{tag}_{s}" not in raw]
        if missing:
            raise RuntimeError(
                f"MoE {state.prefix!r} missing shared_{tag} offline tensors: {missing}"
            )

    w13_mp_raw = raw[f"shared_w13_{TENSOR_SUFFIX_MAIN_PLANE}"]
    w13_ev_raw = raw[f"shared_w13_{TENSOR_SUFFIX_ESCAPE_VALUES}"]
    w13_bo_raw = raw[f"shared_w13_{TENSOR_SUFFIX_BLOCK_OFFSETS}"]
    w13_rs_raw = raw[f"shared_w13_{TENSOR_SUFFIX_ROW_SCALE}"]
    w13_is_raw = raw.get(f"shared_w13_{TENSOR_SUFFIX_INPUT_SCALE}")

    sh_inter_full = int(w13_mp_raw.shape[0]) // 2
    sh_inter_part = sh_inter_full // state.tp_size
    kb_sh13 = int(w13_mp_raw.shape[1])

    if state.tp_size == 1:
        sh13_ev_dt = torch.uint8 if w13_ev_raw.dtype == torch.uint8 else torch.int8
        sh13_mp = w13_mp_raw.to(device=dev, dtype=torch.uint32).contiguous()
        sh13_ev = w13_ev_raw.to(device=dev, dtype=sh13_ev_dt).contiguous()
        sh13_bo = w13_bo_raw.to(device=dev, dtype=torch.uint32).contiguous()
        sh13_rs = w13_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
    else:
        g0 = state.tp_rank * sh_inter_part
        g1 = g0 + sh_inter_part
        u0 = sh_inter_full + g0
        u1 = sh_inter_full + g1
        bo_g, ev_g = _slice_escape_rows_bo_ev(
            w13_bo_raw, w13_ev_raw, g0, sh_inter_part, kb_sh13, dev
        )
        bo_u, ev_u = _slice_escape_rows_bo_ev(
            w13_bo_raw, w13_ev_raw, u0, sh_inter_part, kb_sh13, dev
        )
        sh13_mp, sh13_ev, sh13_bo, sh13_rs = _concat_two_escaped_row_segments(
            w13_mp_raw[g0:g1],
            bo_g,
            ev_g,
            w13_rs_raw[g0:g1],
            w13_mp_raw[u0:u1],
            bo_u,
            ev_u,
            w13_rs_raw[u0:u1],
            dev,
        )
    sh13_is = (
        w13_is_raw.to(device=dev, dtype=torch.bfloat16).contiguous()
        if w13_is_raw is not None
        else None
    )

    w2_mp_raw = raw[f"shared_w2_{TENSOR_SUFFIX_MAIN_PLANE}"]
    w2_ev_raw = raw[f"shared_w2_{TENSOR_SUFFIX_ESCAPE_VALUES}"]
    w2_bo_raw = raw[f"shared_w2_{TENSOR_SUFFIX_BLOCK_OFFSETS}"]
    w2_rs_raw = raw[f"shared_w2_{TENSOR_SUFFIX_ROW_SCALE}"]
    w2_is_raw = raw.get(f"shared_w2_{TENSOR_SUFFIX_INPUT_SCALE}")

    if state.tp_size == 1:
        sh2_ev_dt = torch.uint8 if w2_ev_raw.dtype == torch.uint8 else torch.int8
        sh2_mp = w2_mp_raw.to(device=dev, dtype=torch.uint32).contiguous()
        sh2_ev = w2_ev_raw.to(device=dev, dtype=sh2_ev_dt).contiguous()
        sh2_bo = w2_bo_raw.to(device=dev, dtype=torch.uint32).contiguous()
        sh2_rs = w2_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
        sh2_is = (
            w2_is_raw.to(device=dev, dtype=torch.bfloat16).contiguous()
            if w2_is_raw is not None
            else None
        )
    else:
        k0 = state.tp_rank * sh_inter_part
        k_spec = _KSliceSpec(
            k_start=k0,
            k_count=sh_inter_part,
            k_total=sh_inter_full,
            k_group=state.k_group,
            out_features=state.hidden_size,
        )
        if k_spec.is_block_aligned:
            kb0 = k0 // state.k_group
            kb1 = (k0 + sh_inter_part + state.k_group - 1) // state.k_group
            sh2_mp = w2_mp_raw[:, kb0:kb1, :].to(device=dev, dtype=torch.uint32).contiguous()
            sh2_rs = w2_rs_raw.to(device=dev, dtype=torch.float32).contiguous()
            sh2_bo, sh2_ev = _slice_escape_k_blocks_bo_ev(w2_bo_raw, w2_ev_raw, k_spec, dev)
        else:
            sh2_is_esc6 = w2_ev_raw.dtype == torch.uint8
            sh2_ev_bits = 6 if sh2_is_esc6 else 8
            full_sh2 = EscapeInt6GpuWeight(
                main_plane=w2_mp_raw.to(torch.uint32).contiguous(),
                escape_values=w2_ev_raw.to(torch.uint8 if sh2_is_esc6 else torch.int8).contiguous(),
                block_escape_offsets=w2_bo_raw.to(torch.uint32).contiguous(),
                row_scale=w2_rs_raw.to(torch.float32).contiguous(),
                out_features=state.hidden_size,
                in_features=sh_inter_full,
                logical_bits=7,
                k_group=state.k_group,
                escape_value_bits=sh2_ev_bits,
            )
            q_sh2 = unpack_escape_int6_from_gpu(full_sh2, dequantize=False)
            repacked_sh2 = pack_escape_int6_for_gpu(
                q_sh2[:, k0 : k0 + sh_inter_part].to(device=dev),
                w2_rs_raw.to(device=dev, dtype=torch.float32),
                logical_bits=7,
                k_group=state.k_group,
                escape_value_bits=sh2_ev_bits,
            )
            sh2_mp = repacked_sh2.main_plane
            sh2_ev = repacked_sh2.escape_values
            sh2_bo = repacked_sh2.block_escape_offsets
            sh2_rs = repacked_sh2.row_scale
        sh2_is = (
            w2_is_raw[k0 : k0 + sh_inter_part].to(device=dev, dtype=torch.bfloat16).contiguous()
            if w2_is_raw is not None
            else None
        )

    layer.bitloom_shared_mode = "escape_int7"
    for tag, mp_t, ev_t, bo_t, rs_t, is_t in (
        ("w13", sh13_mp, sh13_ev, sh13_bo, sh13_rs, sh13_is),
        ("w2", sh2_mp, sh2_ev, sh2_bo, sh2_rs, sh2_is),
    ):
        _set_layer_buffer(layer, f"bitloom_shared_{tag}_main_plane", mp_t)
        _set_layer_buffer(layer, f"bitloom_shared_{tag}_escape_values", ev_t)
        _set_layer_buffer(layer, f"bitloom_shared_{tag}_block_escape_offsets", bo_t)
        _set_layer_buffer(layer, f"bitloom_shared_{tag}_row_scale", rs_t)
        _set_layer_buffer(layer, f"bitloom_shared_{tag}_input_scale", is_t)


def finalize_offline_moe_weights(layer: Any) -> ReverseMoEPartition:
    """Attach finalized CUDA-Graph-Safe `bitloom_*` Reverse MoE buffers and release staging."""
    import torch  # noqa: PLC0415

    state: OfflineMoELoadState | None = getattr(layer, "_bitloom_moe_offline_state", None)
    if state is None:
        raise RuntimeError("MoE layer has no `_bitloom_moe_offline_state` to finalize")

    if not state.w2_is_block_aligned and state.w2.main_plane is None:
        _resolve_unaligned_w2_stage(state)

    dev = state.target_device
    e_b_global = len(state.global_partition.backbone_expert_ids)
    e_b_local = len(state.local_b_ckpt_indices)
    m_s_global = len(state.global_partition.super_expert_ids)
    m_s_local = len(state.local_s_ckpt_indices)
    words = state.k_group // 8

    v2_flags = {f for f in (state.w13.is_v2, state.w2.is_v2) if f is not None}
    if len(v2_flags) > 1:
        raise ValueError(
            f"MoE layer {state.prefix!r} cannot mix Format v1 and Format v2 between w13 and w2"
        )
    is_v2_backbone = True in v2_flags

    for tag, stage, n_local, k_local in (
        ("w13", state.w13, 2 * state.inter_part, state.hidden_size),
        ("w2", state.w2, state.hidden_size, state.inter_part),
    ):
        kb_local = (k_local + state.k_group - 1) // state.k_group if (n_local and k_local) else 0
        if e_b_global == 0:
            if stage.main_plane is None:
                stage.main_plane = torch.empty(
                    (0, n_local, kb_local, words), dtype=torch.uint32, device=dev
                )
            if is_v2_backbone:
                if stage.escape_values is None:
                    stage.escape_values = torch.zeros((4,), dtype=torch.uint8, device=dev)
                if stage.offset_page_bases is None:
                    stage.offset_page_bases = torch.zeros((1,), dtype=torch.uint32, device=dev)
                if stage.offset_local_u16 is None:
                    stage.offset_local_u16 = torch.zeros((1,), dtype=torch.uint16, device=dev)
            else:
                if stage.escape_values is None:
                    stage.escape_values = torch.empty((0,), dtype=torch.int8, device=dev)
                if stage.block_escape_offsets is None:
                    stage.block_escape_offsets = torch.empty((0,), dtype=torch.uint32, device=dev)
            if stage.row_scale is None:
                stage.row_scale = torch.empty((0, n_local), dtype=torch.float32, device=dev)
        else:
            req_stage = (
                (
                    (f"{tag}_{TENSOR_SUFFIX_MAIN_PLANE}", stage.main_plane),
                    (f"{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}", stage.escape_values),
                    (f"{tag}_{TENSOR_SUFFIX_OFFSET_PAGE_BASES}", stage.offset_page_bases),
                    (f"{tag}_{TENSOR_SUFFIX_OFFSET_LOCAL_U16}", stage.offset_local_u16),
                    (f"{tag}_{TENSOR_SUFFIX_ROW_SCALE}", stage.row_scale),
                )
                if is_v2_backbone
                else (
                    (f"{tag}_{TENSOR_SUFFIX_MAIN_PLANE}", stage.main_plane),
                    (f"{tag}_{TENSOR_SUFFIX_ESCAPE_VALUES}", stage.escape_values),
                    (f"{tag}_{TENSOR_SUFFIX_BLOCK_OFFSETS}", stage.block_escape_offsets),
                    (f"{tag}_{TENSOR_SUFFIX_ROW_SCALE}", stage.row_scale),
                )
            )
            missing = [name for name, val in req_stage if val is None]
            if missing:
                raise RuntimeError(
                    f"MoE layer {state.prefix!r} missing required offline backbone tensors: "
                    f"{missing}"
                )

        if is_v2_backbone:
            if e_b_local == 0:
                stage.escape_values = torch.zeros((4,), dtype=torch.uint8, device=dev)
                stage.offset_page_bases = torch.zeros((1,), dtype=torch.uint32, device=dev)
                stage.offset_local_u16 = torch.zeros((1,), dtype=torch.uint16, device=dev)
            _set_layer_buffer(
                layer, f"bitloom_{tag}_main_plane", stage.main_plane.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer, f"bitloom_{tag}_escape_values", stage.escape_values.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer,
                f"bitloom_{tag}_offset_page_bases",
                stage.offset_page_bases.to(dev).contiguous(),
            )
            _set_layer_buffer(
                layer,
                f"bitloom_{tag}_offset_local_u16",
                stage.offset_local_u16.to(dev).contiguous(),
            )
            _set_layer_buffer(layer, f"bitloom_{tag}_block_escape_offsets", None)
            _set_layer_buffer(
                layer, f"bitloom_{tag}_row_scale", stage.row_scale.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer,
                f"bitloom_{tag}_input_scale",
                stage.input_scale.to(dev).contiguous() if stage.input_scale is not None else None,
            )
        else:
            if e_b_local == 0 and stage.block_escape_offsets.numel() != 0:
                stage.block_escape_offsets = torch.empty((0,), dtype=torch.uint32, device=dev)
            _set_layer_buffer(
                layer, f"bitloom_{tag}_main_plane", stage.main_plane.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer, f"bitloom_{tag}_escape_values", stage.escape_values.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer,
                f"bitloom_{tag}_block_escape_offsets",
                stage.block_escape_offsets.to(dev).contiguous(),
            )
            _set_layer_buffer(layer, f"bitloom_{tag}_offset_page_bases", None)
            _set_layer_buffer(layer, f"bitloom_{tag}_offset_local_u16", None)
            _set_layer_buffer(
                layer, f"bitloom_{tag}_row_scale", stage.row_scale.to(dev).contiguous()
            )
            _set_layer_buffer(
                layer,
                f"bitloom_{tag}_input_scale",
                stage.input_scale.to(dev).contiguous() if stage.input_scale is not None else None,
            )

    if m_s_global > 0 and (state.super_w13 is None or state.super_w2 is None):
        raise RuntimeError(
            f"MoE layer {state.prefix!r} policy specifies Super Experts "
            f"{state.global_partition.super_expert_ids}, but super_w13/super_w2 were not loaded"
        )

    sw13 = (
        state.super_w13.to(device=dev, dtype=torch.bfloat16).contiguous()
        if (m_s_local > 0 and state.super_w13 is not None)
        else torch.empty(
            (0, 2 * state.inter_part, state.hidden_size), dtype=torch.bfloat16, device=dev
        )
    )
    sw2 = (
        state.super_w2.to(device=dev, dtype=torch.bfloat16).contiguous()
        if (m_s_local > 0 and state.super_w2 is not None)
        else torch.empty((0, state.hidden_size, state.inter_part), dtype=torch.bfloat16, device=dev)
    )
    _set_layer_buffer(layer, "bitloom_super_w13", sw13)
    _set_layer_buffer(layer, "bitloom_super_w2", sw2)

    _finalize_shared_expert_buffers(
        layer,
        state,
        is_v2_backbone=(is_v2_backbone if e_b_global > 0 else None),
    )

    b_map = [-1] * state.global_num_experts
    for slot_idx, eid in enumerate(state.local_partition.backbone_expert_ids):
        b_map[eid] = slot_idx
    s_map = [-1] * state.global_num_experts
    for slot_idx, eid in enumerate(state.local_partition.super_expert_ids):
        s_map[eid] = slot_idx

    _set_layer_buffer(
        layer, "bitloom_backbone_slot_map", torch.tensor(b_map, dtype=torch.int32, device=dev)
    )
    _set_layer_buffer(
        layer, "bitloom_super_slot_map", torch.tensor(s_map, dtype=torch.int32, device=dev)
    )
    _set_layer_buffer(
        layer, "bitloom_super_hit_count", torch.zeros((1,), dtype=torch.int32, device=dev)
    )

    layer.bitloom_partition = state.local_partition
    layer.bitloom_num_experts = state.global_num_experts
    layer.bitloom_hidden_size = state.hidden_size
    layer.bitloom_intermediate_size = state.inter_part
    layer.bitloom_k_group = state.k_group
    layer.bitloom_logical_bits = state.logical_bits
    layer.bitloom_backbone_mode = "escape_int7_v2" if is_v2_backbone else "escape_int6"
    layer.bitloom_ep_expert_to_rank = state.ep_expert_to_rank

    if getattr(dev, "type", "") == "cuda":
        ensure_escape_int6_ops_registered()

    local_partition = state.local_partition
    cleanup_offline_moe_parameters(layer)
    return local_partition


def feed_offline_moe_weights(
    layer: Any,
    tensors: Mapping[str, Any] | Iterable[tuple[str, Any]],
    *,
    prefix: str | None = None,
) -> list[str]:
    """Feed `(name, tensor)` pairs (with or without `{prefix}.`) into `layer`'s `weight_loader`s."""
    items = tensors.items() if isinstance(tensors, Mapping) else tensors
    state: Any = (
        getattr(layer, "_bitloom_moe_offline_state", None)
        or getattr(layer, "_bitloom_lut5_moe_offline_state", None)
        or getattr(layer, "_bitloom_lut4_silver_moe_offline_state", None)
    )
    eff_prefix = state.prefix if (prefix is None and state is not None) else (prefix or "")
    pref_dot = f"{eff_prefix}." if eff_prefix else ""
    valid_names = (
        _OFFLINE_MOE_PARAM_SET
        | frozenset(OFFLINE_LUT5_MOE_PARAM_NAMES)
        | frozenset(OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES)
    )

    loaded_names: list[str] = []
    for raw_key, tensor in items:
        if pref_dot and raw_key.startswith(pref_dot):
            pname = raw_key[len(pref_dot) :]
        elif not pref_dot and raw_key in valid_names:
            pname = raw_key
        elif raw_key in valid_names:
            pname = raw_key
        else:
            continue
        if pname not in valid_names:
            continue
        param = getattr(layer, pname, None)
        if param is None:
            raise AttributeError(f"MoE layer missing registered offline parameter {pname!r}")
        loader = getattr(param, "weight_loader", None)
        if not callable(loader):
            raise RuntimeError(f"Offline MoE parameter {pname!r} has no callable weight_loader")
        loader(param, tensor)
        loaded_names.append(pname)
    return loaded_names


__all__ = [
    "ALL_OFFLINE_MOE_PARAM_NAMES",
    "OFFLINE_MOE_PARAM_NAMES",
    "OFFLINE_MOE_V2_EXTRA_PARAM_NAMES",
    "OfflineMoELoadState",
    "cleanup_offline_moe_parameters",
    "feed_offline_moe_weights",
    "finalize_offline_moe_weights",
    "register_offline_moe_parameters",
]
