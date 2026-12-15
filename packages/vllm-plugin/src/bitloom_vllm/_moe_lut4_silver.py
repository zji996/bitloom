"""Format v3 (`lut4_silver`) Reverse MoE offline loader, TP/EP sharding, and CUDA/CPU dispatch."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.schema import (
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
    TENSOR_SUFFIX_LUT4_SEL,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT4_K_GROUPS,
    FormatPrimitive,
    SuperExpertPolicy,
)
from bitloom_kernels.lut4_silver import (
    DEFAULT_LUT4_AFP8_LUT_MODE,
    DEFAULT_LUT4_BF16_LUT_MODE,
    Lut4SilverPack,
    ensure_lut4_silver_ops_registered,
    is_lut4_silver_cuda_available,
    pack_lut4_silver_numpy,
    quantize_lut4_silver_indices_torch,
    slice_lut4_silver_k_numpy,
    unpack_lut4_silver_f32_numpy,
    unpack_lut4_silver_logical_numpy,
)
from bitloom_kernels.ops import ensure_escape_int6_ops_registered

from bitloom_vllm._linear_lut5 import (
    _ensure_lut5_ops_registered,
    _numpy_u32_to_tensor,
    _tensor_u32_to_numpy,
)
from bitloom_vllm._moe_lut5 import _finalize_lut5_shared_experts
from bitloom_vllm._moe_policy import (
    ReverseMoEPartition,
    _apply_gated_activation,
    _resolve_moe_afp8_policy,
    _should_use_moe_routed_afp8,
)
from bitloom_vllm._moe_weight_loader_helpers import (
    _resolve_moe_parallel_topology,
    _select_dim0,
)
from bitloom_vllm.compat.vllm_v1 import set_weight_attrs
from bitloom_vllm.ep_balance import EPBalancePlan

if TYPE_CHECKING:
    import torch

_LUT4_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_SEL,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
)
_LUT5_SHARED_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
)

OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES: tuple[str, ...] = (
    *(f"w13_{s}" for s in _LUT4_SUFFIXES),
    *(f"w2_{s}" for s in _LUT4_SUFFIXES),
    "super_w13",
    "super_w2",
    *(f"shared_w13_{s}" for s in _LUT5_SHARED_SUFFIXES),
    *(f"shared_w2_{s}" for s in _LUT5_SHARED_SUFFIXES),
    "shared_w13",
    "shared_w2",
)
_OFFLINE_LUT4_SILVER_MOE_PARAM_SET: frozenset[str] = frozenset(OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES)


@dataclass
class _Lut4SilverMoEStageStaging:
    q_nib: Any | None = None
    q_sel: Any | None = None
    row_scale: Any | None = None
    unaligned_raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineLut4SilverMoELoadState:
    """Staging state tracking incoming offline `lut4_silver` Reverse MoE `weight_loader` calls."""

    prefix: str
    global_num_experts: int
    local_num_experts: int
    hidden_size: int
    inter_part: int
    inter_full: int
    tp_size: int
    tp_rank: int
    ep_size: int
    ep_rank: int
    global_partition: ReverseMoEPartition
    local_partition: ReverseMoEPartition
    local_b_ckpt_indices: tuple[int, ...]
    local_s_ckpt_indices: tuple[int, ...]
    target_device: Any
    w13: _Lut4SilverMoEStageStaging = field(default_factory=_Lut4SilverMoEStageStaging)
    w2: _Lut4SilverMoEStageStaging = field(default_factory=_Lut4SilverMoEStageStaging)
    super_w13: Any | None = None
    super_w2: Any | None = None
    shared_raw: dict[str, Any] = field(default_factory=dict)
    orig_load_weights: Any | None = None
    had_instance_load_weights: bool = False
    ep_expert_to_rank: tuple[int, ...] | None = None

    @property
    def w13_tp_n16_aligned(self) -> bool:
        if self.tp_size == 1:
            return True
        g0 = self.tp_rank * self.inter_part
        return (g0 % 16 == 0) and (self.inter_part % 16 == 0) and (self.inter_full % 16 == 0)

    @property
    def w2_tp_k64_aligned(self) -> bool:
        if self.tp_size == 1:
            return True
        g0 = self.tp_rank * self.inter_part
        g1 = g0 + self.inter_part
        return (g0 % 64 == 0) and ((self.inter_part % 64 == 0) or (g1 == self.inter_full))


def _ingest_lut4_silver_moe_tensor(
    state: OfflineLut4SilverMoELoadState,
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

    sel = _select_dim0(loaded_weight, b_indices)
    if sel.shape[0] == 0:
        n_local = (2 * state.inter_part) if tag == "w13" else state.hidden_size
        k_local = state.hidden_size if tag == "w13" else state.inter_part
        num_n16 = (n_local + 15) // 16
        num_k64 = (k_local + 63) // 64
        if suffix == TENSOR_SUFFIX_LUT4_NIB:
            stage.q_nib = torch.empty(
                (0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=eff_device
            )
            return stage.q_nib
        if suffix == TENSOR_SUFFIX_LUT4_SEL:
            stage.q_sel = torch.empty(
                (0, num_n16, num_k64, 11), dtype=torch.uint32, device=eff_device
            )
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT4_ROW_SCALE:
            stage.row_scale = torch.empty((0, n_local), dtype=torch.float32, device=eff_device)
            return stage.row_scale

    if tag == "w13":
        if not state.w13_tp_n16_aligned:
            stage.unaligned_raw[suffix] = sel.detach().cpu()
            return None
        gb0, gb1 = g0 // 16, g1 // 16
        ub0, ub1 = u0 // 16, u1 // 16
        if suffix == TENSOR_SUFFIX_LUT4_NIB:
            sliced = (
                sel if state.tp_size == 1 else torch.cat([sel[:, gb0:gb1], sel[:, ub0:ub1]], dim=1)
            )
            stage.q_nib = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_nib
        if suffix == TENSOR_SUFFIX_LUT4_SEL:
            sliced = (
                sel if state.tp_size == 1 else torch.cat([sel[:, gb0:gb1], sel[:, ub0:ub1]], dim=1)
            )
            stage.q_sel = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT4_ROW_SCALE:
            sliced = sel if state.tp_size == 1 else torch.cat([sel[:, g0:g1], sel[:, u0:u1]], dim=1)
            stage.row_scale = sliced.to(device=eff_device, dtype=torch.float32).contiguous()
            return stage.row_scale
    else:
        if not state.w2_tp_k64_aligned:
            stage.unaligned_raw[suffix] = sel.detach().cpu()
            return None
        kb0 = g0 // 64
        kb1 = (g1 + 63) // 64
        if suffix == TENSOR_SUFFIX_LUT4_NIB:
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1]
            stage.q_nib = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_nib
        if suffix == TENSOR_SUFFIX_LUT4_SEL:
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1]
            stage.q_sel = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT4_ROW_SCALE:
            stage.row_scale = sel.to(device=eff_device, dtype=torch.float32).contiguous()
            return stage.row_scale

    raise ValueError(f"Unsupported offline lut4_silver MoE parameter: {param_name!r}")


def register_offline_lut4_silver_moe_parameters(
    layer: Any,
    *,
    prefix: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    k_group: int,
    super_expert_policy: SuperExpertPolicy,
    extra_weight_attrs: Mapping[str, Any],
    ep_expert_to_rank: Sequence[int] | Mapping[Any, Any] | None = None,
    ep_balance_plan: EPBalancePlan | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> OfflineLut4SilverMoELoadState:
    """Register zero-byte `lut4_silver` MoE placeholders + `weight_loader` hooks (TP/EP/balance)."""
    import torch  # noqa: PLC0415

    if k_group not in VALID_LUT4_K_GROUPS:
        raise ValueError(f"lut4_silver MoE k_group must be in {VALID_LUT4_K_GROUPS}, got {k_group}")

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
        backbone_primitive=FormatPrimitive.LUT4_SILVER,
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
        backbone_primitive=FormatPrimitive.LUT4_SILVER,
    )

    layer.bitloom_partition = local_partition
    layer.bitloom_num_experts = e_global
    layer.bitloom_hidden_size = int(hidden_size)
    layer.bitloom_intermediate_size = inter_part
    layer.bitloom_k_group = int(k_group)
    layer.bitloom_logical_bits = 4
    layer.bitloom_ep_expert_to_rank = rank_map

    probe_t = torch.empty((0,), dtype=torch.uint32)
    state = OfflineLut4SilverMoELoadState(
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
        global_partition=global_partition,
        local_partition=local_partition,
        local_b_ckpt_indices=local_b_ckpt_indices,
        local_s_ckpt_indices=local_s_ckpt_indices,
        target_device=probe_t.device,
        ep_expert_to_rank=rank_map,
    )
    layer._bitloom_lut4_silver_moe_offline_state = state

    _loader_only_keys = frozenset(
        {"weight_loader", "ep_expert_to_rank", "ep_balance_plan", "checkpoint_dir"}
    )
    filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k not in _loader_only_keys}

    def _dtype_for(pname: str) -> torch.dtype:
        if pname.startswith("shared_") and pname.endswith(TENSOR_SUFFIX_LUT5_SEL):
            return torch.uint8
        if pname.endswith(
            (
                TENSOR_SUFFIX_LUT4_NIB,
                TENSOR_SUFFIX_LUT4_SEL,
                TENSOR_SUFFIX_LUT5_MAG,
                TENSOR_SUFFIX_LUT5_SIGN,
            )
        ):
            return torch.uint32
        if pname.endswith(TENSOR_SUFFIX_LUT4_ROW_SCALE):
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
            sliced = _ingest_lut4_silver_moe_tensor(state, pname, loaded_weight, eff_dev)
            if sliced is not None:
                param.data = sliced
            return True if return_success else None

        return _weight_loader

    for pname in OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES:
        placeholder = torch.empty((0,), dtype=_dtype_for(pname))
        param = torch.nn.Parameter(placeholder, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(pname)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(pname, param)
        else:
            setattr(layer, pname, param)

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
                if w_name in _OFFLINE_LUT4_SILVER_MOE_PARAM_SET:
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


def cleanup_offline_lut4_silver_moe_parameters(layer: Any) -> None:
    """Remove temporary offline `lut4_silver` MoE placeholders and restore `load_weights`."""
    state: OfflineLut4SilverMoELoadState | None = getattr(
        layer, "_bitloom_lut4_silver_moe_offline_state", None
    )
    if state is not None and state.orig_load_weights is not None:
        if state.had_instance_load_weights:
            layer.load_weights = state.orig_load_weights
        elif "load_weights" in getattr(layer, "__dict__", {}):
            delattr(layer, "load_weights")

    params = getattr(layer, "_parameters", None)
    for pname in OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES:
        if isinstance(params, dict) and pname in params:
            del params[pname]
        elif hasattr(layer, pname):
            try:
                delattr(layer, pname)
            except AttributeError:
                setattr(layer, pname, None)

    if hasattr(layer, "_bitloom_lut4_silver_moe_offline_state"):
        delattr(layer, "_bitloom_lut4_silver_moe_offline_state")


def _resolve_unaligned_lut4_silver_moe_stage(
    state: OfflineLut4SilverMoELoadState,
    tag: str,
) -> tuple[Any, Any, Any]:
    """Resolve TP-unaligned `w13` (non-N16) or `w2` (non-K64, e.g. I=704 TP=2 -> 352) 0-ULP."""
    import torch  # noqa: PLC0415

    stage = state.w13 if tag == "w13" else state.w2
    raw = stage.unaligned_raw
    for req in _LUT4_SUFFIXES:
        if req not in raw:
            raise RuntimeError(f"MoE {state.prefix!r} {tag} missing lut4_silver tensor {req!r}")

    qn_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT4_NIB])
    qs_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT4_SEL])
    rs_np = raw[TENSOR_SUFFIX_LUT4_ROW_SCALE].detach().cpu().numpy().astype(np.float32, copy=True)
    dev = state.target_device
    num_e = int(qn_np.shape[0])
    g0 = state.tp_rank * state.inter_part
    g1 = g0 + state.inter_part

    if tag == "w2":
        full_pack = Lut4SilverPack(
            q_nib=qn_np,
            q_sel=qs_np,
            row_scale=rs_np,
            out_features=state.hidden_size,
            in_features=state.inter_full,
            num_experts=num_e,
        )
        sub = slice_lut4_silver_k_numpy(full_pack, g0, g1)
        return (
            _numpy_u32_to_tensor(sub.q_nib, dev).contiguous(),
            _numpy_u32_to_tensor(sub.q_sel, dev).contiguous(),
            torch.from_numpy(sub.row_scale.copy()).to(device=dev, dtype=torch.float32).contiguous(),
        )

    full_pack_13 = Lut4SilverPack(
        q_nib=qn_np,
        q_sel=qs_np,
        row_scale=rs_np,
        out_features=2 * state.inter_full,
        in_features=state.hidden_size,
        num_experts=num_e,
    )
    nib, sel = unpack_lut4_silver_logical_numpy(full_pack_13)
    u0, u1 = state.inter_full + g0, state.inter_full + g1
    sub13 = pack_lut4_silver_numpy(
        np.concatenate([nib[:, g0:g1, :], nib[:, u0:u1, :]], axis=1),
        np.concatenate([sel[:, g0:g1, :, :], sel[:, u0:u1, :, :]], axis=1),
        np.concatenate([rs_np[:, g0:g1], rs_np[:, u0:u1]], axis=1),
    )
    return (
        _numpy_u32_to_tensor(sub13.q_nib, dev).contiguous(),
        _numpy_u32_to_tensor(sub13.q_sel, dev).contiguous(),
        torch.from_numpy(sub13.row_scale.copy()).to(device=dev, dtype=torch.float32).contiguous(),
    )


def finalize_offline_lut4_silver_moe_weights(
    layer: Any,
    *,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
) -> ReverseMoEPartition:
    """Finalize offline `lut4_silver` Reverse MoE shards into execution buffers."""
    import torch  # noqa: PLC0415

    state: OfflineLut4SilverMoELoadState | None = getattr(
        layer, "_bitloom_lut4_silver_moe_offline_state", None
    )
    if state is None:
        raise RuntimeError(
            f"MoE layer {getattr(layer, 'bitloom_prefix', '')!r} has no lut4_silver state"
        )

    dev = state.target_device
    part = state.local_partition

    for tag in ("w13", "w2"):
        stage = state.w13 if tag == "w13" else state.w2
        if stage.unaligned_raw:
            qn, qs, rs = _resolve_unaligned_lut4_silver_moe_stage(state, tag)
        elif stage.q_nib is not None and stage.q_sel is not None and stage.row_scale is not None:
            qn, qs, rs = stage.q_nib, stage.q_sel, stage.row_scale
        elif len(part.backbone_expert_ids) == 0:
            n_loc = (2 * state.inter_part) if tag == "w13" else state.hidden_size
            k_loc = state.hidden_size if tag == "w13" else state.inter_part
            num_n16 = (n_loc + 15) // 16
            num_k64 = (k_loc + 63) // 64
            qn = torch.empty((0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev)
            qs = torch.empty((0, num_n16, num_k64, 11), dtype=torch.uint32, device=dev)
            rs = torch.empty((0, n_loc), dtype=torch.float32, device=dev)
        else:
            raise RuntimeError(f"MoE {state.prefix!r} {tag} missing required lut4_silver tensors")

        set_buffer_fn(layer, f"bitloom_{tag}_q_nib", qn.contiguous())
        set_buffer_fn(layer, f"bitloom_{tag}_q_sel", qs.contiguous())
        set_buffer_fn(layer, f"bitloom_{tag}_row_scale", rs.to(torch.float32).contiguous())

    if state.super_w13 is not None and state.super_w2 is not None:
        sw13 = state.super_w13
        sw2 = state.super_w2
    elif len(part.super_expert_ids) == 0:
        sw13 = torch.empty(
            (0, 2 * state.inter_part, state.hidden_size), dtype=torch.bfloat16, device=dev
        )
        sw2 = torch.empty(
            (0, state.hidden_size, state.inter_part), dtype=torch.bfloat16, device=dev
        )
    else:
        raise RuntimeError(f"MoE {state.prefix!r} missing super_w13/super_w2 tensors")

    set_buffer_fn(layer, "bitloom_super_w13", sw13.contiguous())
    set_buffer_fn(layer, "bitloom_super_w2", sw2.contiguous())

    b_map = [-1] * state.global_num_experts
    for slot_idx, eid in enumerate(part.backbone_expert_ids):
        b_map[eid] = slot_idx
    s_map = [-1] * state.global_num_experts
    for slot_idx, eid in enumerate(part.super_expert_ids):
        s_map[eid] = slot_idx

    set_buffer_fn(
        layer, "bitloom_backbone_slot_map", torch.tensor(b_map, dtype=torch.int32, device=dev)
    )
    set_buffer_fn(
        layer, "bitloom_super_slot_map", torch.tensor(s_map, dtype=torch.int32, device=dev)
    )
    set_buffer_fn(
        layer, "bitloom_super_hit_count", torch.zeros((1,), dtype=torch.int32, device=dev)
    )

    # Built-in shared experts remain Gold `lut5_sel` or BF16.
    _finalize_lut5_shared_experts(layer, state, set_buffer_fn)  # type: ignore[arg-type]

    layer.bitloom_backbone_mode = "lut4_silver"
    layer.bitloom_partition = part
    layer.bitloom_num_experts = state.global_num_experts
    layer.bitloom_hidden_size = state.hidden_size
    layer.bitloom_intermediate_size = state.inter_part
    layer.bitloom_k_group = 64
    layer.bitloom_logical_bits = 4
    layer.bitloom_ep_expert_to_rank = state.ep_expert_to_rank

    if dev.type == "cuda":
        ensure_escape_int6_ops_registered()
        ensure_lut4_silver_ops_registered()
        if getattr(layer, "bitloom_shared_mode", None) == "lut5_sel":
            _ensure_lut5_ops_registered()
        _resolve_moe_afp8_policy(layer, dev)
    else:
        layer._bitloom_afp8_eligible = True
        layer._bitloom_afp8_min_m = None
        layer._bitloom_afp8_routed_policy = None

    cleanup_offline_lut4_silver_moe_parameters(layer)
    return part


def online_pack_lut4_silver_moe_stage(
    weights_3d: torch.Tensor,
    expert_ids: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-quantize & pre-swizzle `[E_b, N, K]` backbone experts into `lut4_silver` buffers."""
    import torch  # noqa: PLC0415

    dev = weights_3d.device
    n_rows, k_cols = int(weights_3d.shape[1]), int(weights_3d.shape[2])
    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    num_k32 = (k_cols + 31) // 32
    if not expert_ids:
        return (
            torch.empty((0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev),
            torch.empty((0, num_n16, num_k64, 11), dtype=torch.uint32, device=dev),
            torch.empty((0, n_rows), dtype=torch.float32, device=dev),
        )

    idx_t = torch.tensor(list(expert_ids), dtype=torch.long, device=dev)
    w_sel = weights_3d.index_select(0, idx_t)
    e_b = int(w_sel.shape[0])
    nib_f, sel_f, rs_f = quantize_lut4_silver_indices_torch(
        w_sel.reshape(e_b * n_rows, k_cols), refine_l2=True
    )
    nib_3d = nib_f.view(e_b, n_rows, k_cols)
    sel_3d = sel_f.view(e_b, n_rows, num_k32, 2)
    rs_2d = rs_f.view(e_b, n_rows).to(dtype=torch.float32).contiguous()

    if dev.type == "cuda" and is_lut4_silver_cuda_available(min_sm=80):
        ensure_lut4_silver_ops_registered()
        q_nib, q_sel = torch.ops.bitloom.lut4_silver_pack(nib_3d.contiguous(), sel_3d.contiguous())
        return q_nib, q_sel, rs_2d

    pk = pack_lut4_silver_numpy(
        nib_3d.detach().cpu().numpy(),
        sel_3d.detach().cpu().numpy(),
        rs_2d.detach().cpu().numpy(),
    )
    return (
        _numpy_u32_to_tensor(pk.q_nib, dev).contiguous(),
        _numpy_u32_to_tensor(pk.q_sel, dev).contiguous(),
        rs_2d,
    )


def unpack_cpu_lut4_silver_moe_expert(
    layer: Any,
    tag: str,
    slot: int,
    *,
    in_features: int,
) -> torch.Tensor:
    """Decode one `lut4_silver` backbone expert `slot` into `[N, K]` float32 for CPU reference."""
    import torch  # noqa: PLC0415

    q_nib = getattr(layer, f"bitloom_{tag}_q_nib")[slot]
    q_sel = getattr(layer, f"bitloom_{tag}_q_sel")[slot]
    row_scale = getattr(layer, f"bitloom_{tag}_row_scale")[slot]
    pk = Lut4SilverPack(
        q_nib=_tensor_u32_to_numpy(q_nib),
        q_sel=_tensor_u32_to_numpy(q_sel),
        row_scale=row_scale.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=int(row_scale.shape[0]),
        in_features=int(in_features),
        num_experts=None,
    )
    return torch.from_numpy(unpack_lut4_silver_f32_numpy(pk, apply_row_scale=True)).to(
        device=q_nib.device, dtype=torch.float32
    )


def apply_lut4_silver_moe_routed_cuda(
    method: Any,
    layer: Any,
    x_bf16: torch.Tensor,
    backbone_slots: torch.Tensor,
    super_slots: torch.Tensor,
    num_topk: int,
    *,
    activation: str,
    eff_weights: torch.Tensor | None,
    bf16_indexed_moe_gemm: Any,
    escape_int6_moe_build_groups: Any,
    moe_gated_act: Any,
    moe_weighted_combine: Any,
) -> torch.Tensor:
    """Execute Reverse MoE (`lut4_silver` backbone + BF16 Super Experts) on CUDA (CUDAGraph safe).

    Uses 5-tensor `PrebuiltMoEGroups` shared across W13 and W2, and automatically routes between
    BF16 (`lut_mode=1`) and A-FP8 (`lut_mode=0`) via the zero-sync capability policy.
    """
    import torch  # noqa: PLC0415

    partition: ReverseMoEPartition = layer.bitloom_partition
    num_pairs = int(backbone_slots.shape[0])
    hidden_size = int(layer.bitloom_hidden_size)
    inter_size = int(layer.bitloom_intermediate_size)
    e_b = len(partition.backbone_expert_ids)
    m_s = len(partition.super_expert_ids)
    m_in = int(x_bf16.shape[0])
    e_total_est = max(int(getattr(layer, "bitloom_num_experts", 0) or 0), e_b)
    is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
    use_fused_glue = not torch.is_grad_enabled()

    use_afp8 = (
        e_b > 0
        and e_b <= 512
        and _should_use_moe_routed_afp8(
            layer,
            x_bf16.device,
            torch,
            num_pairs=num_pairs,
            num_experts=e_total_est,
            hidden_size=hidden_size,
            inter_size=inter_size,
        )
    )

    def _run_lut4_gemm(
        x_in: torch.Tensor,
        tag: str,
        top_k_val: int,
        prebuilt: Sequence[torch.Tensor] | None,
        use_pairs_as_tok: bool,
        skip_inv_zero: bool,
    ) -> torch.Tensor:
        q_nib = getattr(layer, f"bitloom_{tag}_q_nib")
        q_sel = getattr(layer, f"bitloom_{tag}_q_sel")
        row_scale = getattr(layer, f"bitloom_{tag}_row_scale")
        if prebuilt is not None:
            b_ae, b_go, b_sp, b_st, b_mc = prebuilt
            eff_st = b_sp if use_pairs_as_tok else b_st
        else:
            b_ae = b_go = b_sp = eff_st = b_mc = None

        if use_afp8:
            return torch.ops.bitloom.lut4_silver_moe_afp8_gemm(
                x_in,
                backbone_slots,
                q_nib,
                q_sel,
                row_scale,
                None,
                int(top_k_val),
                None,
                b_ae,
                b_go,
                b_sp,
                eff_st,
                b_mc,
                bool(skip_inv_zero),
                0,
                DEFAULT_LUT4_AFP8_LUT_MODE,
            )
        return torch.ops.bitloom.lut4_silver_moe_gemm(
            x_in,
            backbone_slots,
            q_nib,
            q_sel,
            row_scale,
            int(top_k_val),
            None,
            b_ae,
            b_go,
            b_sp,
            eff_st,
            b_mc,
            bool(skip_inv_zero),
            0,
            DEFAULT_LUT4_BF16_LUT_MODE,
        )

    if eff_weights is not None and use_fused_glue and not is_compiling:
        if e_b == 0 and m_s == 0:
            return torch.zeros((m_in, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)

        b_prebuilt = None
        if 0 < e_b <= 512 and num_pairs >= 1:
            b_prebuilt = torch.ops.bitloom.lut4_silver_moe_build_groups(
                backbone_slots, None, e_b, m_in, int(num_topk)
            )

        s_prebuilt = None
        hit_counter = getattr(layer, "bitloom_super_hit_count", None)
        if 0 < m_s <= 512 and (
            num_pairs >= 33
            or (
                num_pairs >= 1
                and not (m_s <= 16 and (hidden_size & 7) == 0 and (inter_size & 7) == 0)
            )
        ):
            s_prebuilt = escape_int6_moe_build_groups(
                super_slots,
                m_s,
                top_k=num_topk,
                num_tokens=m_in,
                hit_counter=hit_counter,
            )

        if e_b > 0:
            gu = _run_lut4_gemm(x_bf16, "w13", num_topk, b_prebuilt, False, True)
        else:
            gu = torch.empty(
                (num_pairs, 2 * inter_size), dtype=torch.bfloat16, device=x_bf16.device
            )

        if m_s > 0:
            bf16_indexed_moe_gemm(
                x_bf16,
                super_slots,
                layer.bitloom_super_w13,
                top_k=num_topk,
                hit_counter=None if s_prebuilt is not None else hit_counter,
                out=gu,
                skip_invalid_zero=True,
                prebuilt_groups=s_prebuilt,
            )

        act = moe_gated_act(gu, activation)
        del gu

        if e_b > 0:
            out_buf = _run_lut4_gemm(act, "w2", 1, b_prebuilt, True, True)
            method.stats["backbone_kernel_calls"] += 2
        else:
            out_buf = torch.empty(
                (num_pairs, hidden_size), dtype=torch.bfloat16, device=x_bf16.device
            )

        if m_s > 0:
            bf16_indexed_moe_gemm(
                act,
                super_slots,
                layer.bitloom_super_w2,
                top_k=1,
                out=out_buf,
                skip_invalid_zero=True,
                prebuilt_groups=s_prebuilt,
                use_pairs_as_tokens=True,
            )
            method.stats["super_kernel_calls"] += 2

        del act, b_prebuilt, s_prebuilt
        combined = moe_weighted_combine(
            out_buf,
            None,
            eff_weights,
            num_topk,
            backbone_slots=backbone_slots if e_b > 0 else None,
            super_slots=super_slots if m_s > 0 else None,
        )
        del out_buf
        return combined

    # Non-fused path (`eff_weights is None`, autograd, or torch.compile)
    b_out: torch.Tensor | None = None
    if e_b > 0:
        b_gu = _run_lut4_gemm(x_bf16, "w13", num_topk, None, False, False)
        if use_fused_glue:
            b_act = moe_gated_act(b_gu, activation)
        else:
            bg, bu = b_gu.chunk(2, dim=-1)
            b_act = _apply_gated_activation(bg, bu, activation)
            del bg, bu
        del b_gu
        b_out = _run_lut4_gemm(b_act, "w2", 1, None, False, False)
        del b_act
        method.stats["backbone_kernel_calls"] += 2

    s_out: torch.Tensor | None = None
    if m_s > 0:
        if is_compiling:
            tok_idx = torch.div(
                torch.arange(num_pairs, dtype=torch.long, device=x_bf16.device),
                int(num_topk),
                rounding_mode="floor",
            )
            x_pairs = x_bf16.index_select(0, tok_idx)
            s_out = torch.zeros(
                (num_pairs, hidden_size), dtype=torch.bfloat16, device=x_bf16.device
            )
            for s_slot in range(m_s):
                mask = (super_slots == s_slot).unsqueeze(-1)
                s_gu_i = torch.nn.functional.linear(x_pairs, layer.bitloom_super_w13[s_slot])
                sg_i, su_i = s_gu_i.chunk(2, dim=-1)
                s_act_i = _apply_gated_activation(sg_i, su_i, activation)
                s_y_i = torch.nn.functional.linear(s_act_i, layer.bitloom_super_w2[s_slot])
                s_out = torch.where(mask, s_y_i, s_out)
        else:
            s_gu = bf16_indexed_moe_gemm(
                x_bf16,
                super_slots,
                layer.bitloom_super_w13,
                top_k=num_topk,
                hit_counter=getattr(layer, "bitloom_super_hit_count", None),
            )
            if use_fused_glue:
                s_act = moe_gated_act(s_gu, activation)
            else:
                sg, su = s_gu.chunk(2, dim=-1)
                s_act = _apply_gated_activation(sg, su, activation)
                del sg, su
            del s_gu
            s_out = bf16_indexed_moe_gemm(s_act, super_slots, layer.bitloom_super_w2, top_k=1)
            del s_act
        method.stats["super_kernel_calls"] += 2

    if eff_weights is not None and use_fused_glue:
        if b_out is not None:
            combined = moe_weighted_combine(b_out, s_out, eff_weights, num_topk)
            del b_out, s_out
            return combined
        if s_out is not None:
            combined = moe_weighted_combine(s_out, None, eff_weights, num_topk)
            del s_out
            return combined
        return torch.zeros((m_in, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)

    if b_out is not None and s_out is not None:
        return b_out.add_(s_out) if use_fused_glue else (b_out + s_out)
    if b_out is not None:
        return b_out
    if s_out is not None:
        return s_out
    return torch.zeros((num_pairs, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)


__all__ = [
    "OFFLINE_LUT4_SILVER_MOE_PARAM_NAMES",
    "OfflineLut4SilverMoELoadState",
    "apply_lut4_silver_moe_routed_cuda",
    "cleanup_offline_lut4_silver_moe_parameters",
    "finalize_offline_lut4_silver_moe_weights",
    "online_pack_lut4_silver_moe_stage",
    "register_offline_lut4_silver_moe_parameters",
    "unpack_cpu_lut4_silver_moe_expert",
]
