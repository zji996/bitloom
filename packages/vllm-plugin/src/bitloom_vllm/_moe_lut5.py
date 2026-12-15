"""Format v3 (`lut5_sel`) Reverse MoE offline loader, TP/EP sharding, and CUDA/CPU dispatch."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.schema import (
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT5_K_GROUPS,
    FormatPrimitive,
    SuperExpertPolicy,
)
from bitloom_kernels.lut5_sel import (
    Lut5SelPack,
    ensure_lut5_sel_ops_registered,
    is_lut5_sel_cuda_available,
    pack_lut5_sel_numpy,
    quantize_lut5_sel_indices_torch,
    slice_lut5_sel_k_numpy,
    unpack_lut5_sel_f32_numpy,
    unpack_lut5_sel_logical_numpy,
)
from bitloom_kernels.ops import ensure_escape_int6_ops_registered

from bitloom_vllm._linear_lut5 import (
    _ensure_lut5_ops_registered,
    _infer_lut5_group_size,
    _numpy_u32_to_tensor,
    _tensor_u32_to_numpy,
)
from bitloom_vllm._moe_policy import (
    ReverseMoEPartition,
    _apply_gated_activation,
    _get_moe_afp8_min_m,
)
from bitloom_vllm._moe_weight_loader_helpers import (
    _resolve_moe_parallel_topology,
    _select_dim0,
)
from bitloom_vllm.compat.vllm_v1 import set_weight_attrs
from bitloom_vllm.ep_balance import EPBalancePlan

if TYPE_CHECKING:
    import torch

_LUT5_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
)

OFFLINE_LUT5_MOE_PARAM_NAMES: tuple[str, ...] = (
    *(f"w13_{s}" for s in _LUT5_SUFFIXES),
    *(f"w2_{s}" for s in _LUT5_SUFFIXES),
    "super_w13",
    "super_w2",
    *(f"shared_w13_{s}" for s in _LUT5_SUFFIXES),
    *(f"shared_w2_{s}" for s in _LUT5_SUFFIXES),
    "shared_w13",
    "shared_w2",
)
_OFFLINE_LUT5_MOE_PARAM_SET: frozenset[str] = frozenset(OFFLINE_LUT5_MOE_PARAM_NAMES)


def _infer_lut5_3d_group_size(q_sel: Any, default_group_size: int = 64) -> int:
    if q_sel.ndim == 5:
        return 32
    if q_sel.ndim == 4:
        return 64
    return int(default_group_size)


@dataclass
class _Lut5MoEStageStaging:
    q_mag: Any | None = None
    q_sign: Any | None = None
    q_sel: Any | None = None
    row_scale: Any | None = None
    group_size: int | None = None
    unaligned_raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineLut5MoELoadState:
    """Staging state tracking incoming offline `lut5_sel` Reverse MoE `weight_loader` calls."""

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
    group_size: int
    global_partition: ReverseMoEPartition
    local_partition: ReverseMoEPartition
    local_b_ckpt_indices: tuple[int, ...]
    local_s_ckpt_indices: tuple[int, ...]
    target_device: Any
    w13: _Lut5MoEStageStaging = field(default_factory=_Lut5MoEStageStaging)
    w2: _Lut5MoEStageStaging = field(default_factory=_Lut5MoEStageStaging)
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


def _ingest_lut5_moe_tensor(
    state: OfflineLut5MoELoadState,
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
        if suffix == TENSOR_SUFFIX_LUT5_MAG:
            stage.q_mag = torch.empty(
                (0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=eff_device
            )
            return stage.q_mag
        if suffix == TENSOR_SUFFIX_LUT5_SIGN:
            stage.q_sign = torch.empty(
                (0, num_n16, num_k64, 32), dtype=torch.uint32, device=eff_device
            )
            return stage.q_sign
        if suffix == TENSOR_SUFFIX_LUT5_SEL:
            stage.group_size = _infer_lut5_3d_group_size(loaded_weight, state.group_size)
            sel_tail = (8,) if stage.group_size == 64 else (8, 2)
            stage.q_sel = torch.empty(
                (0, num_n16, num_k64, *sel_tail), dtype=torch.uint8, device=eff_device
            )
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT5_ROW_SCALE:
            stage.row_scale = torch.empty((0, n_local), dtype=torch.float32, device=eff_device)
            return stage.row_scale

    if tag == "w13":
        if not state.w13_tp_n16_aligned:
            stage.unaligned_raw[suffix] = sel.detach().cpu()
            return None
        gb0, gb1 = g0 // 16, g1 // 16
        ub0, ub1 = u0 // 16, u1 // 16
        if suffix == TENSOR_SUFFIX_LUT5_MAG:
            sliced = (
                sel if state.tp_size == 1 else torch.cat([sel[:, gb0:gb1], sel[:, ub0:ub1]], dim=1)
            )
            stage.q_mag = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_mag
        if suffix == TENSOR_SUFFIX_LUT5_SIGN:
            sliced = (
                sel if state.tp_size == 1 else torch.cat([sel[:, gb0:gb1], sel[:, ub0:ub1]], dim=1)
            )
            stage.q_sign = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_sign
        if suffix == TENSOR_SUFFIX_LUT5_SEL:
            stage.group_size = _infer_lut5_3d_group_size(sel, state.group_size)
            sliced = (
                sel if state.tp_size == 1 else torch.cat([sel[:, gb0:gb1], sel[:, ub0:ub1]], dim=1)
            )
            stage.q_sel = sliced.to(device=eff_device, dtype=torch.uint8).contiguous()
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT5_ROW_SCALE:
            sliced = sel if state.tp_size == 1 else torch.cat([sel[:, g0:g1], sel[:, u0:u1]], dim=1)
            stage.row_scale = sliced.to(device=eff_device, dtype=torch.float32).contiguous()
            return stage.row_scale
    else:
        if not state.w2_tp_k64_aligned:
            stage.unaligned_raw[suffix] = sel.detach().cpu()
            return None
        kb0 = g0 // 64
        kb1 = (g1 + 63) // 64
        if suffix == TENSOR_SUFFIX_LUT5_MAG:
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1]
            stage.q_mag = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_mag
        if suffix == TENSOR_SUFFIX_LUT5_SIGN:
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1]
            stage.q_sign = sliced.to(device=eff_device, dtype=torch.uint32).contiguous()
            return stage.q_sign
        if suffix == TENSOR_SUFFIX_LUT5_SEL:
            stage.group_size = _infer_lut5_3d_group_size(sel, state.group_size)
            sliced = sel if state.tp_size == 1 else sel[:, :, kb0:kb1]
            stage.q_sel = sliced.to(device=eff_device, dtype=torch.uint8).contiguous()
            return stage.q_sel
        if suffix == TENSOR_SUFFIX_LUT5_ROW_SCALE:
            stage.row_scale = sel.to(device=eff_device, dtype=torch.float32).contiguous()
            return stage.row_scale

    raise ValueError(f"Unsupported offline lut5_sel MoE parameter: {param_name!r}")


def register_offline_lut5_moe_parameters(
    layer: Any,
    *,
    prefix: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    group_size: int,
    super_expert_policy: SuperExpertPolicy,
    extra_weight_attrs: Mapping[str, Any],
    ep_expert_to_rank: Sequence[int] | Mapping[Any, Any] | None = None,
    ep_balance_plan: EPBalancePlan | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> OfflineLut5MoELoadState:
    """Register zero-byte `lut5_sel` MoE placeholders + `weight_loader` hooks (TP/EP/balance)."""
    import torch  # noqa: PLC0415

    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(
            f"lut5_sel MoE group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}"
        )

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
        backbone_primitive=FormatPrimitive.LUT5_SEL,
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
        backbone_primitive=FormatPrimitive.LUT5_SEL,
    )

    layer.bitloom_partition = local_partition
    layer.bitloom_num_experts = e_global
    layer.bitloom_hidden_size = int(hidden_size)
    layer.bitloom_intermediate_size = inter_part
    layer.bitloom_k_group = int(group_size)
    layer.bitloom_logical_bits = 5
    layer.bitloom_ep_expert_to_rank = rank_map

    probe_t = torch.empty((0,), dtype=torch.uint32)
    state = OfflineLut5MoELoadState(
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
        group_size=int(group_size),
        global_partition=global_partition,
        local_partition=local_partition,
        local_b_ckpt_indices=local_b_ckpt_indices,
        local_s_ckpt_indices=local_s_ckpt_indices,
        target_device=probe_t.device,
        ep_expert_to_rank=rank_map,
    )
    layer._bitloom_lut5_moe_offline_state = state

    _loader_only_keys = frozenset(
        {"weight_loader", "ep_expert_to_rank", "ep_balance_plan", "checkpoint_dir"}
    )
    filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k not in _loader_only_keys}

    def _dtype_for(pname: str) -> torch.dtype:
        if pname.endswith((TENSOR_SUFFIX_LUT5_MAG, TENSOR_SUFFIX_LUT5_SIGN)):
            return torch.uint32
        if pname.endswith(TENSOR_SUFFIX_LUT5_SEL):
            return torch.uint8
        if pname.endswith(TENSOR_SUFFIX_LUT5_ROW_SCALE):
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
            sliced = _ingest_lut5_moe_tensor(state, pname, loaded_weight, eff_dev)
            if sliced is not None:
                param.data = sliced
            return True if return_success else None

        return _weight_loader

    for pname in OFFLINE_LUT5_MOE_PARAM_NAMES:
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
                if w_name in _OFFLINE_LUT5_MOE_PARAM_SET:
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


def cleanup_offline_lut5_moe_parameters(layer: Any) -> None:
    """Remove temporary offline `lut5_sel` MoE placeholders and restore `load_weights`."""
    state: OfflineLut5MoELoadState | None = getattr(layer, "_bitloom_lut5_moe_offline_state", None)
    if state is not None and state.orig_load_weights is not None:
        if state.had_instance_load_weights:
            layer.load_weights = state.orig_load_weights
        elif "load_weights" in getattr(layer, "__dict__", {}):
            delattr(layer, "load_weights")

    params = getattr(layer, "_parameters", None)
    for pname in OFFLINE_LUT5_MOE_PARAM_NAMES:
        if isinstance(params, dict) and pname in params:
            del params[pname]
        elif hasattr(layer, pname):
            try:
                delattr(layer, pname)
            except AttributeError:
                setattr(layer, pname, None)

    if hasattr(layer, "_bitloom_lut5_moe_offline_state"):
        delattr(layer, "_bitloom_lut5_moe_offline_state")


def _resolve_unaligned_lut5_moe_stage(
    state: OfflineLut5MoELoadState,
    tag: str,
) -> tuple[Any, Any, Any, Any, int]:
    """Resolve TP-unaligned `w13` (non-N16) or `w2` (non-K64, e.g. I=704 TP=2 -> 352) 0-ULP."""
    import torch  # noqa: PLC0415

    stage = state.w13 if tag == "w13" else state.w2
    raw = stage.unaligned_raw
    for req in _LUT5_SUFFIXES:
        if req not in raw:
            raise RuntimeError(f"MoE {state.prefix!r} {tag} missing lut5_sel tensor {req!r}")

    qm_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT5_MAG])
    qs_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT5_SIGN])
    qsel_np = raw[TENSOR_SUFFIX_LUT5_SEL].detach().cpu().numpy().astype(np.uint8, copy=True)
    rs_np = raw[TENSOR_SUFFIX_LUT5_ROW_SCALE].detach().cpu().numpy().astype(np.float32, copy=True)
    orig_g = _infer_lut5_3d_group_size(raw[TENSOR_SUFFIX_LUT5_SEL], state.group_size)
    dev = state.target_device
    num_e = int(qm_np.shape[0])
    g0 = state.tp_rank * state.inter_part
    g1 = g0 + state.inter_part

    if tag == "w2":
        full_pack = Lut5SelPack(
            q_mag=qm_np,
            q_sign=qs_np,
            q_sel=qsel_np,
            row_scale=rs_np,
            out_features=state.hidden_size,
            in_features=state.inter_full,
            group_size=orig_g,
            num_experts=num_e,
        )
        sub = slice_lut5_sel_k_numpy(full_pack, g0, g1)
        return (
            _numpy_u32_to_tensor(sub.q_mag, dev).contiguous(),
            _numpy_u32_to_tensor(sub.q_sign, dev).contiguous(),
            torch.from_numpy(sub.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
            torch.from_numpy(sub.row_scale.copy()).to(device=dev, dtype=torch.float32).contiguous(),
            int(sub.group_size),
        )

    full_pack_13 = Lut5SelPack(
        q_mag=qm_np,
        q_sign=qs_np,
        q_sel=qsel_np,
        row_scale=rs_np,
        out_features=2 * state.inter_full,
        in_features=state.hidden_size,
        group_size=orig_g,
        num_experts=num_e,
    )
    mag, sgn, sel = unpack_lut5_sel_logical_numpy(full_pack_13)
    u0, u1 = state.inter_full + g0, state.inter_full + g1
    sub13 = pack_lut5_sel_numpy(
        np.concatenate([mag[:, g0:g1, :], mag[:, u0:u1, :]], axis=1),
        np.concatenate([sgn[:, g0:g1, :], sgn[:, u0:u1, :]], axis=1),
        np.concatenate([sel[:, g0:g1, :], sel[:, u0:u1, :]], axis=1),
        np.concatenate([rs_np[:, g0:g1], rs_np[:, u0:u1]], axis=1),
        group_size=orig_g,
    )
    return (
        _numpy_u32_to_tensor(sub13.q_mag, dev).contiguous(),
        _numpy_u32_to_tensor(sub13.q_sign, dev).contiguous(),
        torch.from_numpy(sub13.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
        torch.from_numpy(sub13.row_scale.copy()).to(device=dev, dtype=torch.float32).contiguous(),
        orig_g,
    )


def _finalize_lut5_shared_experts(
    layer: Any,
    state: OfflineLut5MoELoadState,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
) -> None:
    import torch  # noqa: PLC0415

    raw = state.shared_raw
    if not raw or state.ep_rank > 0:
        layer.bitloom_shared_mode = "none"
        return

    dev = state.target_device
    has_bf16 = "shared_w13" in raw or "shared_w2" in raw
    has_lut5 = any(k.startswith(("shared_w13_", "shared_w2_")) for k in raw)
    if has_bf16 and has_lut5:
        raise ValueError(f"MoE {state.prefix!r} received conflicting BF16 and lut5_sel shared_*")

    if has_bf16:
        s13 = raw["shared_w13"]
        s2 = raw["shared_w2"]
        if state.tp_size > 1:
            s_inter = int(s2.shape[1])
            s_part = s_inter // state.tp_size
            sg0 = state.tp_rank * s_part
            sg1 = sg0 + s_part
            s13 = torch.cat([s13[sg0:sg1, :], s13[s_inter + sg0 : s_inter + sg1, :]], dim=0)
            s2 = s2[:, sg0:sg1]
        layer.bitloom_shared_mode = "bf16"
        set_buffer_fn(
            layer, "bitloom_shared_w13", s13.to(device=dev, dtype=torch.bfloat16).contiguous()
        )
        set_buffer_fn(
            layer, "bitloom_shared_w2", s2.to(device=dev, dtype=torch.bfloat16).contiguous()
        )
        return

    if has_lut5:
        layer.bitloom_shared_mode = "lut5_sel"
        for tag in ("w13", "w2"):
            qm = raw[f"shared_{tag}_{TENSOR_SUFFIX_LUT5_MAG}"]
            qs = raw[f"shared_{tag}_{TENSOR_SUFFIX_LUT5_SIGN}"]
            qsel = raw[f"shared_{tag}_{TENSOR_SUFFIX_LUT5_SEL}"]
            rs = raw[f"shared_{tag}_{TENSOR_SUFFIX_LUT5_ROW_SCALE}"]
            g = _infer_lut5_group_size(qsel, 32)
            if state.tp_size > 1:
                if tag == "w13":
                    s_inter = int(rs.shape[0]) // 2
                    s_part = s_inter // state.tp_size
                    sg0 = state.tp_rank * s_part
                    sg1 = sg0 + s_part
                    gb0, gb1 = sg0 // 16, sg1 // 16
                    ub0, ub1 = (s_inter + sg0) // 16, (s_inter + sg1) // 16
                    qm = torch.cat([qm[gb0:gb1], qm[ub0:ub1]], dim=0)
                    qs = torch.cat([qs[gb0:gb1], qs[ub0:ub1]], dim=0)
                    qsel = torch.cat([qsel[gb0:gb1], qsel[ub0:ub1]], dim=0)
                    rs = torch.cat([rs[sg0:sg1], rs[s_inter + sg0 : s_inter + sg1]], dim=0)
                else:
                    s_inter = int(qm.shape[1]) * 64
                    s_part = s_inter // state.tp_size
                    sg0 = state.tp_rank * s_part
                    sg1 = sg0 + s_part
                    full_pk = Lut5SelPack(
                        q_mag=_tensor_u32_to_numpy(qm),
                        q_sign=_tensor_u32_to_numpy(qs),
                        q_sel=qsel.detach().cpu().numpy().astype(np.uint8, copy=True),
                        row_scale=rs.detach().cpu().numpy().astype(np.float32, copy=True),
                        out_features=int(rs.shape[0]),
                        in_features=s_inter,
                        group_size=g,
                        num_experts=None,
                    )
                    sub = slice_lut5_sel_k_numpy(full_pk, sg0, sg1)
                    qm = _numpy_u32_to_tensor(sub.q_mag, dev)
                    qs = _numpy_u32_to_tensor(sub.q_sign, dev)
                    qsel = torch.from_numpy(sub.q_sel.copy()).to(device=dev, dtype=torch.uint8)
                    rs = torch.from_numpy(sub.row_scale.copy()).to(device=dev, dtype=torch.float32)
                    g = int(sub.group_size)
            set_buffer_fn(
                layer,
                f"bitloom_shared_{tag}_q_mag",
                qm.to(device=dev, dtype=torch.uint32).contiguous(),
            )
            set_buffer_fn(
                layer,
                f"bitloom_shared_{tag}_q_sign",
                qs.to(device=dev, dtype=torch.uint32).contiguous(),
            )
            set_buffer_fn(
                layer,
                f"bitloom_shared_{tag}_q_sel",
                qsel.to(device=dev, dtype=torch.uint8).contiguous(),
            )
            set_buffer_fn(
                layer,
                f"bitloom_shared_{tag}_row_scale",
                rs.to(device=dev, dtype=torch.float32).contiguous(),
            )
            setattr(layer, f"bitloom_shared_{tag}_lut5_group_size", g)
        return

    layer.bitloom_shared_mode = "none"


def finalize_offline_lut5_moe_weights(
    layer: Any,
    *,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
) -> ReverseMoEPartition:
    """Finalize offline `lut5_sel` Reverse MoE shards into execution buffers."""
    import torch  # noqa: PLC0415

    state: OfflineLut5MoELoadState | None = getattr(layer, "_bitloom_lut5_moe_offline_state", None)
    if state is None:
        raise RuntimeError(f"MoE layer {getattr(layer, 'bitloom_prefix', '')!r} has no lut5 state")

    dev = state.target_device
    part = state.local_partition

    for tag in ("w13", "w2"):
        stage = state.w13 if tag == "w13" else state.w2
        if stage.unaligned_raw:
            qm, qs, qsel, rs, g = _resolve_unaligned_lut5_moe_stage(state, tag)
        elif (
            stage.q_mag is not None
            and stage.q_sign is not None
            and stage.q_sel is not None
            and stage.row_scale is not None
        ):
            qm, qs, qsel, rs = stage.q_mag, stage.q_sign, stage.q_sel, stage.row_scale
            g = int(stage.group_size or state.group_size)
        elif len(part.backbone_expert_ids) == 0:
            n_loc = (2 * state.inter_part) if tag == "w13" else state.hidden_size
            k_loc = state.hidden_size if tag == "w13" else state.inter_part
            num_n16 = (n_loc + 15) // 16
            num_k64 = (k_loc + 63) // 64
            g = state.group_size
            sel_tail = (8,) if g == 64 else (8, 2)
            qm = torch.empty((0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev)
            qs = torch.empty((0, num_n16, num_k64, 32), dtype=torch.uint32, device=dev)
            qsel = torch.empty((0, num_n16, num_k64, *sel_tail), dtype=torch.uint8, device=dev)
            rs = torch.empty((0, n_loc), dtype=torch.float32, device=dev)
        else:
            raise RuntimeError(f"MoE {state.prefix!r} {tag} missing required lut5_sel tensors")

        set_buffer_fn(layer, f"bitloom_{tag}_q_mag", qm.contiguous())
        set_buffer_fn(layer, f"bitloom_{tag}_q_sign", qs.contiguous())
        set_buffer_fn(layer, f"bitloom_{tag}_q_sel", qsel.contiguous())
        set_buffer_fn(layer, f"bitloom_{tag}_row_scale", rs.to(torch.float32).contiguous())
        setattr(layer, f"bitloom_{tag}_lut5_group_size", int(g))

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

    _finalize_lut5_shared_experts(layer, state, set_buffer_fn)

    layer.bitloom_backbone_mode = "lut5_sel"
    layer.bitloom_partition = part
    layer.bitloom_num_experts = state.global_num_experts
    layer.bitloom_hidden_size = state.hidden_size
    layer.bitloom_intermediate_size = state.inter_part
    layer.bitloom_k_group = state.group_size
    layer.bitloom_logical_bits = 5
    layer.bitloom_ep_expert_to_rank = state.ep_expert_to_rank

    if dev.type == "cuda":
        ensure_escape_int6_ops_registered()
        _ensure_lut5_ops_registered()

    cleanup_offline_lut5_moe_parameters(layer)
    return part


def online_pack_lut5_moe_stage(
    weights_3d: torch.Tensor,
    expert_ids: tuple[int, ...],
    *,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-quantize & pre-swizzle `[E_b, N, K]` backbone experts into `lut5_sel` buffers."""
    import torch  # noqa: PLC0415

    dev = weights_3d.device
    n_rows, k_cols = int(weights_3d.shape[1]), int(weights_3d.shape[2])
    num_n16 = (n_rows + 15) // 16
    num_k64 = (k_cols + 63) // 64
    sel_tail = (8,) if group_size == 64 else (8, 2)
    if not expert_ids:
        return (
            torch.empty((0, num_n16, num_k64, 32, 4), dtype=torch.uint32, device=dev),
            torch.empty((0, num_n16, num_k64, 32), dtype=torch.uint32, device=dev),
            torch.empty((0, num_n16, num_k64, *sel_tail), dtype=torch.uint8, device=dev),
            torch.empty((0, n_rows), dtype=torch.float32, device=dev),
        )

    idx_t = torch.tensor(list(expert_ids), dtype=torch.long, device=dev)
    w_sel = weights_3d.index_select(0, idx_t)
    e_b = int(w_sel.shape[0])
    num_groups = (k_cols + group_size - 1) // group_size
    mag_f, sgn_f, sel_f, rs_f = quantize_lut5_sel_indices_torch(
        w_sel.reshape(e_b * n_rows, k_cols), group_size=group_size, refine_l2=True
    )
    mag_3d = mag_f.view(e_b, n_rows, k_cols)
    sgn_3d = sgn_f.view(e_b, n_rows, k_cols)
    sel_3d = sel_f.view(e_b, n_rows, num_groups)
    rs_2d = rs_f.view(e_b, n_rows).to(dtype=torch.float32).contiguous()

    if dev.type == "cuda" and is_lut5_sel_cuda_available(min_sm=80):
        ensure_lut5_sel_ops_registered()
        q_mag, q_sign, q_sel = torch.ops.bitloom.lut5_sel_pack(
            mag_3d.contiguous(), sgn_3d.contiguous(), sel_3d.contiguous(), int(group_size)
        )
        return q_mag, q_sign, q_sel, rs_2d

    pk = pack_lut5_sel_numpy(
        mag_3d.detach().cpu().numpy(),
        sgn_3d.detach().cpu().numpy(),
        sel_3d.detach().cpu().numpy(),
        rs_2d.detach().cpu().numpy(),
        group_size=group_size,
    )
    return (
        _numpy_u32_to_tensor(pk.q_mag, dev).contiguous(),
        _numpy_u32_to_tensor(pk.q_sign, dev).contiguous(),
        torch.from_numpy(pk.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
        rs_2d,
    )


def unpack_cpu_lut5_moe_expert(
    layer: Any,
    tag: str,
    slot: int,
    *,
    in_features: int,
) -> torch.Tensor:
    """Decode one `lut5_sel` backbone expert `slot` into `[N, K]` float32 for CPU reference."""
    import torch  # noqa: PLC0415

    q_mag = getattr(layer, f"bitloom_{tag}_q_mag")[slot]
    q_sign = getattr(layer, f"bitloom_{tag}_q_sign")[slot]
    q_sel = getattr(layer, f"bitloom_{tag}_q_sel")[slot]
    row_scale = getattr(layer, f"bitloom_{tag}_row_scale")[slot]
    g = int(getattr(layer, f"bitloom_{tag}_lut5_group_size", _infer_lut5_group_size(q_sel, 64)))
    pk = Lut5SelPack(
        q_mag=_tensor_u32_to_numpy(q_mag),
        q_sign=_tensor_u32_to_numpy(q_sign),
        q_sel=q_sel.detach().cpu().numpy().astype(np.uint8, copy=True),
        row_scale=row_scale.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=int(row_scale.shape[0]),
        in_features=int(in_features),
        group_size=g,
        num_experts=None,
    )
    return torch.from_numpy(unpack_lut5_sel_f32_numpy(pk, apply_row_scale=True)).to(
        device=q_mag.device, dtype=torch.float32
    )


def apply_lut5_moe_routed_cuda(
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
    """Execute Reverse MoE (`lut5_sel` backbone + BF16 Super Experts) on CUDA (CUDAGraph safe)."""
    import torch  # noqa: PLC0415

    partition: ReverseMoEPartition = layer.bitloom_partition
    num_pairs = int(backbone_slots.shape[0])
    hidden_size = int(layer.bitloom_hidden_size)
    inter_size = int(layer.bitloom_intermediate_size)
    e_b = len(partition.backbone_expert_ids)
    m_s = len(partition.super_expert_ids)
    m_in = int(x_bf16.shape[0])
    is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
    use_fused_glue = not torch.is_grad_enabled()

    w13_g = int(
        getattr(layer, "bitloom_w13_lut5_group_size", getattr(layer, "bitloom_k_group", 64))
    )
    w2_g = int(getattr(layer, "bitloom_w2_lut5_group_size", getattr(layer, "bitloom_k_group", 64)))

    if eff_weights is not None and use_fused_glue and not is_compiling:
        if e_b == 0 and m_s == 0:
            return torch.zeros((m_in, hidden_size), dtype=torch.bfloat16, device=x_bf16.device)

        b_prebuilt = None
        if 0 < e_b <= 512 and num_pairs >= 1:
            b_prebuilt = escape_int6_moe_build_groups(
                backbone_slots, e_b, top_k=num_topk, num_tokens=m_in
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
            b_ae, b_go, b_sp, b_st, b_mc = (
                b_prebuilt if b_prebuilt is not None else (None, None, None, None, None)
            )
            gu = torch.ops.bitloom.lut5_sel_moe_gemm(
                x_bf16,
                backbone_slots,
                layer.bitloom_w13_q_mag,
                layer.bitloom_w13_q_sign,
                layer.bitloom_w13_q_sel,
                layer.bitloom_w13_row_scale,
                w13_g,
                int(num_topk),
                None,
                b_ae,
                b_go,
                b_sp,
                b_st,
                b_mc,
                True,
                0,
                0,
            )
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
            b_ae, b_go, b_sp, _, b_mc = (
                b_prebuilt if b_prebuilt is not None else (None, None, None, None, None)
            )
            out_buf = torch.ops.bitloom.lut5_sel_moe_gemm(
                act,
                backbone_slots,
                layer.bitloom_w2_q_mag,
                layer.bitloom_w2_q_sign,
                layer.bitloom_w2_q_sel,
                layer.bitloom_w2_row_scale,
                w2_g,
                1,
                None,
                b_ae,
                b_go,
                b_sp,
                b_sp,
                b_mc,
                True,
                0,
                0,
            )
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

    # Non-fused path (`eff_weights is None` or autograd enabled)
    b_out: torch.Tensor | None = None
    if e_b > 0:
        b_gu = torch.ops.bitloom.lut5_sel_moe_gemm(
            x_bf16,
            backbone_slots,
            layer.bitloom_w13_q_mag,
            layer.bitloom_w13_q_sign,
            layer.bitloom_w13_q_sel,
            layer.bitloom_w13_row_scale,
            w13_g,
            int(num_topk),
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            0,
            0,
        )
        if use_fused_glue:
            b_act = moe_gated_act(b_gu, activation)
        else:
            bg, bu = b_gu.chunk(2, dim=-1)
            b_act = _apply_gated_activation(bg, bu, activation)
            del bg, bu
        del b_gu
        b_out = torch.ops.bitloom.lut5_sel_moe_gemm(
            b_act,
            backbone_slots,
            layer.bitloom_w2_q_mag,
            layer.bitloom_w2_q_sign,
            layer.bitloom_w2_q_sel,
            layer.bitloom_w2_row_scale,
            w2_g,
            1,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            0,
            0,
        )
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


def apply_lut5_builtin_shared(
    method: Any,
    layer: Any,
    x_2d: torch.Tensor,
    *,
    activation: str,
    moe_gated_act: Any,
) -> torch.Tensor:
    """Execute built-in `lut5_sel` shared expert MLP on CUDA or CPU."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    g13 = int(getattr(layer, "bitloom_shared_w13_lut5_group_size", 32))
    g2 = int(getattr(layer, "bitloom_shared_w2_lut5_group_size", 32))

    if x_2d.is_cuda:
        _ensure_lut5_ops_registered()
        x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
        if not x_bf16.is_contiguous():
            x_bf16 = x_bf16.contiguous()
        afp8_min_m = _get_moe_afp8_min_m(layer, x_bf16.device, torch)
        use_afp8 = afp8_min_m > 0 and int(x_bf16.shape[0]) >= afp8_min_m
        if use_afp8:
            s_gu = torch.ops.bitloom.lut5_sel_afp8_gemm(
                x_bf16,
                layer.bitloom_shared_w13_q_mag,
                layer.bitloom_shared_w13_q_sign,
                layer.bitloom_shared_w13_q_sel,
                layer.bitloom_shared_w13_row_scale,
                None,
                g13,
                0,
            )
        else:
            s_gu = torch.ops.bitloom.lut5_sel_gemm(
                x_bf16,
                layer.bitloom_shared_w13_q_mag,
                layer.bitloom_shared_w13_q_sign,
                layer.bitloom_shared_w13_q_sel,
                layer.bitloom_shared_w13_row_scale,
                g13,
                0,
            )
        if not torch.is_grad_enabled():
            s_act = moe_gated_act(s_gu, activation)
        else:
            sg, su = s_gu.chunk(2, dim=-1)
            s_act = _apply_gated_activation(sg, su, activation)
            del sg, su
        del s_gu
        if use_afp8:
            s_out = torch.ops.bitloom.lut5_sel_afp8_gemm(
                s_act,
                layer.bitloom_shared_w2_q_mag,
                layer.bitloom_shared_w2_q_sign,
                layer.bitloom_shared_w2_q_sel,
                layer.bitloom_shared_w2_row_scale,
                None,
                g2,
                0,
            )
        else:
            s_out = torch.ops.bitloom.lut5_sel_gemm(
                s_act,
                layer.bitloom_shared_w2_q_mag,
                layer.bitloom_shared_w2_q_sign,
                layer.bitloom_shared_w2_q_sel,
                layer.bitloom_shared_w2_row_scale,
                g2,
                0,
            )
        del s_act
    else:

        def _cpu_lin(tag: str, x_in: torch.Tensor, in_f: int, g: int) -> torch.Tensor:
            qm = getattr(layer, f"bitloom_shared_{tag}_q_mag")
            qs = getattr(layer, f"bitloom_shared_{tag}_q_sign")
            qsel = getattr(layer, f"bitloom_shared_{tag}_q_sel")
            rs = getattr(layer, f"bitloom_shared_{tag}_row_scale")
            pk = Lut5SelPack(
                q_mag=_tensor_u32_to_numpy(qm),
                q_sign=_tensor_u32_to_numpy(qs),
                q_sel=qsel.detach().cpu().numpy().astype(np.uint8, copy=True),
                row_scale=rs.detach().cpu().numpy().astype(np.float32, copy=True),
                out_features=int(rs.shape[0]),
                in_features=in_f,
                group_size=g,
                num_experts=None,
            )
            w_f32 = torch.from_numpy(unpack_lut5_sel_f32_numpy(pk, apply_row_scale=True)).to(
                device=x_in.device, dtype=torch.float32
            )
            return F.linear(x_in.to(torch.float32), w_f32).to(x_in.dtype)

        s_gu = _cpu_lin("w13", x_2d, int(layer.bitloom_hidden_size), g13)
        sg, su = s_gu.chunk(2, dim=-1)
        s_act = _apply_gated_activation(sg, su, activation)
        del s_gu, sg, su
        s_out = _cpu_lin("w2", s_act, int(s_act.shape[-1]), g2)
        del s_act

    method.stats["shared_expert_calls"] += 1
    return s_out


__all__ = [
    "OFFLINE_LUT5_MOE_PARAM_NAMES",
    "OfflineLut5MoELoadState",
    "apply_lut5_builtin_shared",
    "apply_lut5_moe_routed_cuda",
    "cleanup_offline_lut5_moe_parameters",
    "finalize_offline_lut5_moe_weights",
    "online_pack_lut5_moe_stage",
    "register_offline_lut5_moe_parameters",
    "unpack_cpu_lut5_moe_expert",
]
