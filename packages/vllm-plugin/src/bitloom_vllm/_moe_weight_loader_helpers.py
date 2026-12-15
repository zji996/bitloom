"""Offline Reverse MoE staging dataclasses, TP/EP topology helpers, and escape-stream slicing."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    pack_escape_int6_for_gpu,
    pack_escape_int7_v2_for_gpu,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)

from bitloom_vllm.ep_balance import (
    EP_BALANCE_PLAN_FILENAME,
    EPBalancePlan,
    _is_strict_int,
    match_layer_entry,
    owned_experts_for_rank,
    validate_expert_to_rank_map,
)
from bitloom_vllm.weight_loader import (
    _build_v2_offsets_from_counts_torch,
    _decode_escape_stream,
    _encode_escape_stream,
    _KSliceSpec,
    _pad4_varstream_torch,
    _slice_escape_k_blocks_bo_ev,
    _slice_v2_k_blocks_pb_loc_ev,
    _validate_v2_offsets_and_escape_stream,
)

if TYPE_CHECKING:
    import torch

    from bitloom_vllm.moe import ReverseMoEPartition


_CORE_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ROW_SCALE,
)
_CORE_V2_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_ROW_SCALE,
)
_ALL_ESCAPE_SUFFIXES: tuple[str, ...] = (*_CORE_SUFFIXES, TENSOR_SUFFIX_INPUT_SCALE)
_V2_EXTRA_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
)

OFFLINE_MOE_PARAM_NAMES: tuple[str, ...] = (
    *(f"w13_{s}" for s in _ALL_ESCAPE_SUFFIXES),
    *(f"w2_{s}" for s in _ALL_ESCAPE_SUFFIXES),
    "super_w13",
    "super_w2",
    *(f"shared_w13_{s}" for s in _ALL_ESCAPE_SUFFIXES),
    *(f"shared_w2_{s}" for s in _ALL_ESCAPE_SUFFIXES),
    "shared_w13",
    "shared_w2",
)
OFFLINE_MOE_V2_EXTRA_PARAM_NAMES: tuple[str, ...] = (
    *(f"w13_{s}" for s in _V2_EXTRA_SUFFIXES),
    *(f"w2_{s}" for s in _V2_EXTRA_SUFFIXES),
    *(f"shared_w13_{s}" for s in _V2_EXTRA_SUFFIXES),
    *(f"shared_w2_{s}" for s in _V2_EXTRA_SUFFIXES),
)
ALL_OFFLINE_MOE_PARAM_NAMES: tuple[str, ...] = (
    *OFFLINE_MOE_PARAM_NAMES,
    *OFFLINE_MOE_V2_EXTRA_PARAM_NAMES,
)
_OFFLINE_MOE_PARAM_SET: frozenset[str] = frozenset(ALL_OFFLINE_MOE_PARAM_NAMES)


def _is_contiguous_range(indices: tuple[int, ...]) -> bool:
    return len(indices) <= 1 or indices == tuple(range(indices[0], indices[0] + len(indices)))


def _select_dim0(tensor: torch.Tensor, indices: tuple[int, ...]) -> torch.Tensor:
    import torch  # noqa: PLC0415

    if not indices:
        return tensor[:0]
    if _is_contiguous_range(indices):
        return tensor[indices[0] : indices[0] + len(indices)]
    idx_t = torch.tensor(list(indices), dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, idx_t)


def _concat_two_escaped_row_segments(
    mp0: torch.Tensor,
    bo0: torch.Tensor,
    ev0: torch.Tensor,
    rs0: torch.Tensor,
    mp1: torch.Tensor,
    bo1: torch.Tensor,
    ev1: torch.Tensor,
    rs1: torch.Tensor,
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch  # noqa: PLC0415

    is_esc6 = ev0.dtype == torch.uint8
    ev0_1d, _ = _decode_escape_stream(bo0, ev0)
    ev1_1d, _ = _decode_escape_stream(bo1, ev1)
    mp = torch.cat([mp0, mp1], dim=0).to(device=target_device, dtype=torch.uint32).contiguous()
    rs = torch.cat([rs0, rs1], dim=0).to(device=target_device, dtype=torch.float32).contiguous()
    ev = _encode_escape_stream(torch.cat([ev0_1d, ev1_1d], dim=0), is_esc6, target_device)
    esc0 = int(ev0_1d.numel())
    bo = (
        torch.cat([bo0.to(torch.int64)[:-1], bo1.to(torch.int64) + esc0], dim=0)
        .to(device=target_device, dtype=torch.uint32)
        .contiguous()
    )
    return mp, ev, bo, rs


def _concat_two_v2_row_segments(
    mp0: torch.Tensor,
    pb0: torch.Tensor,
    loc0: torch.Tensor,
    ev0: torch.Tensor,
    rs0: torch.Tensor,
    mp1: torch.Tensor,
    pb1: torch.Tensor,
    loc1: torch.Tensor,
    ev1: torch.Tensor,
    rs1: torch.Tensor,
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch  # noqa: PLC0415

    mp = torch.cat([mp0, mp1], dim=0).to(device=target_device, dtype=torch.uint32).contiguous()
    rs = torch.cat([rs0, rs1], dim=0).to(device=target_device, dtype=torch.float32).contiguous()
    flat0, modes0, len0 = _validate_v2_offsets_and_escape_stream(
        pb0, loc0, ev0, num_k_blocks=int(mp0.shape[1]), n_total=int(mp0.shape[0])
    )
    flat1, modes1, len1 = _validate_v2_offsets_and_escape_stream(
        pb1, loc1, ev1, num_k_blocks=int(mp1.shape[1]), n_total=int(mp1.shape[0])
    )
    all_lens = torch.cat([flat0[1:] - flat0[:-1], flat1[1:] - flat1[:-1]], dim=0)
    all_modes = torch.cat([modes0, modes1], dim=0)
    pb, loc = _build_v2_offsets_from_counts_torch(all_lens, all_modes, target_device)
    ev_parts: list[torch.Tensor] = []
    if len0 > 0:
        ev_parts.append(ev0[:len0].to(device=target_device, dtype=torch.uint8))
    if len1 > 0:
        ev_parts.append(ev1[:len1].to(device=target_device, dtype=torch.uint8))
    raw_ev = (
        torch.cat(ev_parts, dim=0)
        if ev_parts
        else torch.empty((0,), dtype=torch.uint8, device=target_device)
    )
    ev = _pad4_varstream_torch(raw_ev, target_device)
    return mp, ev, pb, loc, rs


@dataclass
class _BackboneStageStaging:
    """Order-independent staging state for 3D/4D backbone `w13` or `w2`."""

    main_plane: Any | None = None
    escape_values: Any | None = None
    block_escape_offsets: Any | None = None
    offset_page_bases: Any | None = None
    offset_local_u16: Any | None = None
    row_scale: Any | None = None
    input_scale: Any | None = None
    pending_raw_bo: Any | None = None
    pending_raw_pb: Any | None = None
    pending_raw_loc: Any | None = None
    pending_raw_ev: Any | None = None
    unaligned_raw_mp: Any | None = None
    unaligned_raw_rs: Any | None = None
    is_v2: bool | None = None


@dataclass
class OfflineMoELoadState:
    """Per-layer staging state tracking incoming offline MoE `weight_loader` calls."""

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
    k_group: int
    logical_bits: int
    global_partition: ReverseMoEPartition
    local_partition: ReverseMoEPartition
    local_b_ckpt_indices: tuple[int, ...]
    local_s_ckpt_indices: tuple[int, ...]
    target_device: Any
    w13: _BackboneStageStaging = field(default_factory=_BackboneStageStaging)
    w2: _BackboneStageStaging = field(default_factory=_BackboneStageStaging)
    super_w13: Any | None = None
    super_w2: Any | None = None
    shared_raw: dict[str, Any] = field(default_factory=dict)
    orig_load_weights: Any | None = None
    had_instance_load_weights: bool = False
    ep_expert_to_rank: tuple[int, ...] | None = None

    @property
    def w2_is_block_aligned(self) -> bool:
        if self.tp_size == 1:
            return True
        k_start = self.tp_rank * self.inter_part
        k_end = k_start + self.inter_part
        return (k_start % self.k_group == 0) and (
            (self.inter_part % self.k_group == 0) or (k_end == self.inter_full)
        )


def _extract_layer_map_if_multilayer(
    raw_map: Mapping[Any, Any],
    prefix: str,
) -> tuple[bool, Any]:
    """Disambiguate `{layer_name: expert_map}` from `{expert_id: rank}` dictionaries."""
    if not raw_map:
        return False, raw_map

    def _is_collection_val(v: Any) -> bool:
        return (
            isinstance(v, (Sequence, Mapping)) and not isinstance(v, (str, bytes, bytearray))
        ) or hasattr(v, "ndim")

    if all(_is_collection_val(v) for v in raw_map.values()):
        matched = match_layer_entry(prefix, raw_map)
        return True, (matched[1] if matched is not None else None)

    def _looks_like_expert_key(k: Any) -> bool:
        return _is_strict_int(k) or (isinstance(k, str) and k.strip().lstrip("-").isdigit())

    if not all(_looks_like_expert_key(k) for k in raw_map):
        matched = match_layer_entry(prefix, raw_map)
        if matched is not None:
            return True, matched[1]

    return False, raw_map


def _coerce_optional_balance_plan(
    raw_plan: Any,
    *,
    optional_dir: bool = False,
) -> EPBalancePlan | None:
    if raw_plan is None:
        return None
    if isinstance(raw_plan, EPBalancePlan):
        raw_plan.validate()
        return raw_plan
    if isinstance(raw_plan, Mapping):
        return EPBalancePlan.from_dict(raw_plan)
    if isinstance(raw_plan, (str, os.PathLike)):
        path = Path(raw_plan)
        if path.is_dir():
            cand = path / EP_BALANCE_PLAN_FILENAME
            return EPBalancePlan.load(cand) if cand.is_file() else None
        if optional_dir and not path.exists():
            return None
        return EPBalancePlan.load(path)
    raise ValueError(f"Unsupported ep_balance_plan value type: {type(raw_plan).__name__}")


def _resolve_ep_expert_to_rank_override(
    layer: Any,
    *,
    prefix: str,
    e_global: int,
    ep_size: int,
    extra_weight_attrs: Mapping[str, Any],
    ep_expert_to_rank: Any = None,
    ep_balance_plan: Any = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> tuple[int, ...] | None:
    """Resolve and strictly validate an optional `expert_id -> rank` override for `layer`."""
    raw_map = ep_expert_to_rank
    if raw_map is None:
        raw_map = extra_weight_attrs.get("ep_expert_to_rank")
    if raw_map is None:
        raw_map = getattr(layer, "ep_expert_to_rank", None)

    if raw_map is not None:
        if isinstance(raw_map, Mapping):
            is_multi, chosen = _extract_layer_map_if_multilayer(raw_map, prefix)
            if not is_multi or chosen is not None:
                return validate_expert_to_rank_map(
                    chosen,
                    num_experts=e_global,
                    ep_size=ep_size,
                )
        else:
            return validate_expert_to_rank_map(
                raw_map,
                num_experts=e_global,
                ep_size=ep_size,
            )

    raw_plan = ep_balance_plan
    if raw_plan is None:
        raw_plan = extra_weight_attrs.get("ep_balance_plan")
    if raw_plan is None:
        raw_plan = getattr(layer, "ep_balance_plan", None)
    plan = _coerce_optional_balance_plan(raw_plan, optional_dir=False)

    if plan is None:
        raw_ckpt = checkpoint_dir
        if raw_ckpt is None:
            raw_ckpt = extra_weight_attrs.get("checkpoint_dir")
        if raw_ckpt is None:
            raw_ckpt = getattr(layer, "checkpoint_dir", None)
        if raw_ckpt is not None:
            ckpt_path = Path(raw_ckpt)
            if ckpt_path.is_file():
                plan = EPBalancePlan.load(ckpt_path)
            else:
                cand_file = ckpt_path / EP_BALANCE_PLAN_FILENAME
                if cand_file.is_file():
                    plan = EPBalancePlan.load(cand_file)

    if plan is None:
        env_plan = os.environ.get("BITLOOM_EP_BALANCE_PLAN", "").strip()
        if env_plan:
            plan = _coerce_optional_balance_plan(env_plan, optional_dir=False)

    if plan is not None and ep_size > 1 and plan.ep_size == ep_size:
        return plan.resolve_layer_map(prefix, num_experts=e_global, ep_size=ep_size)

    return None


def _resolve_moe_parallel_topology(
    layer: Any,
    num_experts: int,
    inter_part: int,
    extra_weight_attrs: Mapping[str, Any],
    *,
    prefix: str = "",
    ep_expert_to_rank: Any = None,
    ep_balance_plan: Any = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> tuple[int, int, int, int, int, int, tuple[int, ...], tuple[int, ...] | None]:
    """Resolve `(tp_size, tp_rank, ep_size, ep_rank, e_global, inter_full, owned_eids, rmap)`."""
    disable_tp = bool(getattr(layer, "disable_tp", False))
    mc = getattr(layer, "moe_config", None)
    mpc = getattr(mc, "moe_parallel_config", None) if mc is not None else None

    if disable_tp:
        tp_size, tp_rank = 1, 0
    elif hasattr(layer, "tp_size"):
        tp_size = int(layer.tp_size)
        tp_rank = 0 if tp_size == 1 else int(getattr(layer, "tp_rank", 0))
    elif mpc is not None:
        tp_size = int(getattr(mpc, "tp_size", 1))
        tp_rank = 0 if tp_size == 1 else int(getattr(mpc, "tp_rank", 0))
    elif mc is not None and hasattr(mc, "tp_size"):
        tp_size = int(mc.tp_size)
        tp_rank = 0 if tp_size == 1 else int(getattr(mc, "tp_rank", 0))
    else:
        tp_size, tp_rank = 1, 0

    if tp_size < 1 or not (0 <= tp_rank < tp_size):
        raise ValueError(f"Invalid MoE TP topology: tp_size={tp_size}, tp_rank={tp_rank}")

    if hasattr(layer, "ep_size"):
        ep_size = int(layer.ep_size)
        ep_rank = 0 if ep_size == 1 else int(getattr(layer, "ep_rank", 0))
    elif mpc is not None:
        ep_size = int(getattr(mpc, "ep_size", 1))
        ep_rank = 0 if ep_size == 1 else int(getattr(mpc, "ep_rank", 0))
    elif mc is not None and hasattr(mc, "ep_size"):
        ep_size = int(mc.ep_size)
        ep_rank = 0 if ep_size == 1 else int(getattr(mc, "ep_rank", 0))
    else:
        ep_size, ep_rank = 1, 0

    if ep_size < 1 or not (0 <= ep_rank < ep_size):
        raise ValueError(f"Invalid MoE EP topology: ep_size={ep_size}, ep_rank={ep_rank}")

    raw_global = extra_weight_attrs.get("global_num_experts")
    if raw_global is None:
        raw_global = getattr(layer, "global_num_experts", None)
    if raw_global is None and mc is not None:
        raw_global = getattr(mc, "num_experts", None)
    e_global = int(raw_global) if raw_global is not None else int(num_experts)
    if e_global <= 0:
        raise ValueError(f"global_num_experts must be positive, got {e_global}")

    inter_full = int(inter_part) * tp_size
    if mc is not None and not disable_tp and getattr(mc, "intermediate_size", None) is not None:
        cand_full = int(mc.intermediate_size)
        if cand_full == int(inter_part) * tp_size:
            inter_full = cand_full

    rank_map = _resolve_ep_expert_to_rank_override(
        layer,
        prefix=prefix,
        e_global=e_global,
        ep_size=ep_size,
        extra_weight_attrs=extra_weight_attrs,
        ep_expert_to_rank=ep_expert_to_rank,
        ep_balance_plan=ep_balance_plan,
        checkpoint_dir=checkpoint_dir,
    )

    expert_map = getattr(layer, "_expert_map", None)
    if expert_map is None:
        expert_map = getattr(layer, "expert_map", None)

    if rank_map is not None:
        owned_global_eids = owned_experts_for_rank(
            rank_map,
            num_experts=e_global,
            ep_size=ep_size,
            ep_rank=ep_rank,
        )
    elif expert_map is not None and hasattr(expert_map, "tolist"):
        em_vals = [int(v) for v in expert_map.detach().cpu().tolist()][:e_global]
        pairs = sorted((slot, eid) for eid, slot in enumerate(em_vals) if slot >= 0)
        owned_global_eids = tuple(eid for _, eid in pairs)
    elif ep_size == 1:
        owned_global_eids = tuple(range(e_global))
    else:
        base_e = e_global // ep_size
        rem_e = e_global % ep_size
        local_cnt = base_e + (1 if ep_rank < rem_e else 0)
        start_e = ep_rank * base_e + min(ep_rank, rem_e)
        owned_global_eids = tuple(range(start_e, start_e + local_cnt))

    return tp_size, tp_rank, ep_size, ep_rank, e_global, inter_full, owned_global_eids, rank_map


def _gather_escape_segments(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    segments: list[tuple[int, int]],
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice and rebase an ordered list of `[blk_start, blk_end)` block intervals."""
    import torch  # noqa: PLC0415

    is_esc6 = ev_raw.dtype == torch.uint8
    empty_dtype = torch.uint8 if is_esc6 else torch.int8
    if not segments:
        return (
            torch.empty((0,), dtype=torch.uint32, device=target_device),
            torch.empty((0,), dtype=empty_dtype, device=target_device),
        )

    ev_1d, _ = _decode_escape_stream(bo_raw, ev_raw)
    ev_len = int(ev_1d.numel())

    if len(segments) == 1:
        s0, s1 = segments[0]
        bo_sub = bo_raw[s0 : s1 + 1].to(dtype=torch.int64)
        e0 = int(bo_sub[0].item())
        e1 = int(bo_sub[-1].item())
        if e0 < 0 or e1 < e0 or e1 > ev_len:
            raise ValueError(
                f"Corrupt MoE block_escape_offsets slice [{e0}:{e1}] "
                f"for escape_values length {ev_len}"
            )
        return (
            (bo_sub - e0).to(device=target_device, dtype=torch.uint32).contiguous(),
            _encode_escape_stream(ev_1d[e0:e1], is_esc6, target_device),
        )

    bo_i64 = bo_raw.to(dtype=torch.int64)
    bo_parts: list[torch.Tensor] = []
    ev_parts: list[torch.Tensor] = []
    cursor = 0

    for s0, s1 in segments:
        seg_bo = bo_i64[s0 : s1 + 1]
        e0 = int(seg_bo[0].item())
        e1 = int(seg_bo[-1].item())
        if e0 < 0 or e1 < e0 or e1 > ev_len:
            raise ValueError(
                f"Corrupt MoE block_escape_offsets segment [{e0}:{e1}] (ev_len={ev_len})"
            )
        bo_parts.append(seg_bo[:-1] - e0 + cursor)
        if e1 > e0:
            ev_parts.append(ev_1d[e0:e1])
        cursor += e1 - e0

    sentinel = torch.tensor([cursor], dtype=torch.int64, device=bo_i64.device)
    bo_out = (
        torch.cat([*bo_parts, sentinel], dim=0)
        .to(device=target_device, dtype=torch.uint32)
        .contiguous()
    )
    ev_out = (
        _encode_escape_stream(torch.cat(ev_parts, dim=0), is_esc6, target_device)
        if cursor > 0
        else torch.empty((0,), dtype=empty_dtype, device=target_device)
    )
    return bo_out, ev_out


def _gather_v2_escape_segments(
    pb_raw: torch.Tensor,
    loc_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    segments: list[tuple[int, int]],
    target_device: Any,
    *,
    prevalidated: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice and rebase an ordered list of `[blk_start, blk_end)` v2 block intervals."""
    import torch  # noqa: PLC0415

    if not segments:
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.zeros((1,), dtype=torch.uint16, device=target_device),
            torch.zeros((4,), dtype=torch.uint8, device=target_device),
        )

    if prevalidated is not None:
        flat_bytes, modes = prevalidated
    else:
        num_blocks_total = int(loc_raw.numel()) - 1
        flat_bytes, modes, _ = _validate_v2_offsets_and_escape_stream(
            pb_raw, loc_raw, ev_raw, num_k_blocks=1, n_total=num_blocks_total
        )
    ev_dev = ev_raw if ev_raw.device == flat_bytes.device else ev_raw.to(device=flat_bytes.device)

    if len(segments) == 1:
        s0, s1 = segments[0]
        blk_lens = flat_bytes[s0 + 1 : s1 + 1] - flat_bytes[s0:s1]
        sub_modes = modes[s0:s1]
        b0 = int(flat_bytes[s0].item())
        b1 = int(flat_bytes[s1].item())
        pb_out, loc_out = _build_v2_offsets_from_counts_torch(blk_lens, sub_modes, target_device)
        ev_out = _pad4_varstream_torch(ev_dev[b0:b1], target_device)
        return pb_out, loc_out, ev_out

    len_parts: list[torch.Tensor] = []
    mode_parts: list[torch.Tensor] = []
    ev_parts: list[torch.Tensor] = []
    for s0, s1 in segments:
        len_parts.append(flat_bytes[s0 + 1 : s1 + 1] - flat_bytes[s0:s1])
        mode_parts.append(modes[s0:s1])
        b0 = int(flat_bytes[s0].item())
        b1 = int(flat_bytes[s1].item())
        if b1 > b0:
            ev_parts.append(ev_dev[b0:b1])

    all_lens = torch.cat(len_parts, dim=0)
    all_modes = torch.cat(mode_parts, dim=0)
    pb_out, loc_out = _build_v2_offsets_from_counts_torch(all_lens, all_modes, target_device)
    raw_ev = (
        torch.cat(ev_parts, dim=0)
        if ev_parts
        else torch.empty((0,), dtype=torch.uint8, device=flat_bytes.device)
    )
    ev_out = _pad4_varstream_torch(raw_ev, target_device)
    return pb_out, loc_out, ev_out


def _maybe_resolve_backbone_escapes(state: OfflineMoELoadState, tag: str) -> None:
    import torch  # noqa: PLC0415

    stage = state.w13 if tag == "w13" else state.w2
    if tag == "w2" and not state.w2_is_block_aligned:
        # Unaligned K-partition on w2 is resolved lossless in finalize_offline_moe_weights.
        return

    e_b_global = len(state.global_partition.backbone_expert_ids)
    b_indices = state.local_b_ckpt_indices
    e_b_local = len(b_indices)
    dev = state.target_device

    if stage.is_v2 is True:
        if (
            stage.pending_raw_pb is None
            or stage.pending_raw_loc is None
            or stage.pending_raw_ev is None
        ):
            return
        if e_b_local == 0 or e_b_global == 0:
            stage.offset_page_bases = torch.zeros((1,), dtype=torch.uint32, device=dev)
            stage.offset_local_u16 = torch.zeros((1,), dtype=torch.uint16, device=dev)
            stage.escape_values = torch.zeros((4,), dtype=torch.uint8, device=dev)
            stage.pending_raw_pb = None
            stage.pending_raw_loc = None
            stage.pending_raw_ev = None
            return

        pb_raw = stage.pending_raw_pb
        loc_raw = stage.pending_raw_loc
        ev_raw = stage.pending_raw_ev

        if tag == "w13":
            kb_w13 = (state.hidden_size + state.k_group - 1) // state.k_group
            n_full = 2 * state.inter_full
            expected_loc = e_b_global * n_full * kb_w13 + 1
            if int(loc_raw.numel()) != expected_loc:
                raise ValueError(
                    f"MoE {state.prefix!r} w13_offset_local_u16 length {int(loc_raw.numel())} "
                    f"!= expected {expected_loc}"
                )
            blocks_per_exp = n_full * kb_w13
            if state.tp_size == 1 and _is_contiguous_range(b_indices):
                b0 = b_indices[0]
                segments = [(b0 * blocks_per_exp, (b0 + e_b_local) * blocks_per_exp)]
            else:
                g0 = state.tp_rank * state.inter_part
                g1 = g0 + state.inter_part
                u0 = state.inter_full + g0
                u1 = state.inter_full + g1
                segments = []
                for b_idx in b_indices:
                    base = b_idx * blocks_per_exp
                    if state.tp_size == 1:
                        segments.append((base, base + blocks_per_exp))
                    else:
                        segments.append((base + g0 * kb_w13, base + g1 * kb_w13))
                        segments.append((base + u0 * kb_w13, base + u1 * kb_w13))
            pb_out, loc_out, ev_out = _gather_v2_escape_segments(
                pb_raw, loc_raw, ev_raw, segments, dev
            )
        else:
            kb_w2_total = (state.inter_full + state.k_group - 1) // state.k_group
            expected_loc = e_b_global * state.hidden_size * kb_w2_total + 1
            if int(loc_raw.numel()) != expected_loc:
                raise ValueError(
                    f"MoE {state.prefix!r} w2_offset_local_u16 length {int(loc_raw.numel())} "
                    f"!= expected {expected_loc}"
                )
            blocks_per_exp = state.hidden_size * kb_w2_total
            if _is_contiguous_range(b_indices):
                b0 = b_indices[0]
                exp_segs = [(b0 * blocks_per_exp, (b0 + e_b_local) * blocks_per_exp)]
            else:
                exp_segs = [
                    (b_idx * blocks_per_exp, (b_idx + 1) * blocks_per_exp) for b_idx in b_indices
                ]
            if state.tp_size == 1:
                pb_out, loc_out, ev_out = _gather_v2_escape_segments(
                    pb_raw, loc_raw, ev_raw, exp_segs, dev
                )
            else:
                pb_exp, loc_exp, ev_exp = _gather_v2_escape_segments(
                    pb_raw, loc_raw, ev_raw, exp_segs, pb_raw.device
                )
                k_spec = _KSliceSpec(
                    k_start=state.tp_rank * state.inter_part,
                    k_count=state.inter_part,
                    k_total=state.inter_full,
                    k_group=state.k_group,
                    out_features=e_b_local * state.hidden_size,
                )
                pb_out, loc_out, ev_out = _slice_v2_k_blocks_pb_loc_ev(
                    pb_exp, loc_exp, ev_exp, k_spec, dev
                )

        stage.offset_page_bases = pb_out
        stage.offset_local_u16 = loc_out
        stage.escape_values = ev_out
        stage.pending_raw_pb = None
        stage.pending_raw_loc = None
        stage.pending_raw_ev = None
        return

    if stage.pending_raw_bo is None or stage.pending_raw_ev is None:
        return

    if e_b_local == 0 or e_b_global == 0:
        empty_ev_dtype = torch.uint8 if stage.pending_raw_ev.dtype == torch.uint8 else torch.int8
        stage.block_escape_offsets = torch.empty((0,), dtype=torch.uint32, device=dev)
        stage.escape_values = torch.empty((0,), dtype=empty_ev_dtype, device=dev)
        stage.pending_raw_bo = None
        stage.pending_raw_ev = None
        return

    bo_raw = stage.pending_raw_bo
    ev_raw = stage.pending_raw_ev

    if tag == "w13":
        kb_w13 = (state.hidden_size + state.k_group - 1) // state.k_group
        n_full = 2 * state.inter_full
        expected_bo = e_b_global * n_full * kb_w13 + 1
        if int(bo_raw.numel()) != expected_bo:
            raise ValueError(
                f"MoE {state.prefix!r} w13_block_escape_offsets length {int(bo_raw.numel())} "
                f"!= expected {expected_bo}"
            )
        blocks_per_exp = n_full * kb_w13
        if state.tp_size == 1 and _is_contiguous_range(b_indices):
            b0 = b_indices[0]
            segments = [(b0 * blocks_per_exp, (b0 + e_b_local) * blocks_per_exp)]
        else:
            g0 = state.tp_rank * state.inter_part
            g1 = g0 + state.inter_part
            u0 = state.inter_full + g0
            u1 = state.inter_full + g1
            segments = []
            for b_idx in b_indices:
                base = b_idx * blocks_per_exp
                if state.tp_size == 1:
                    segments.append((base, base + blocks_per_exp))
                else:
                    segments.append((base + g0 * kb_w13, base + g1 * kb_w13))
                    segments.append((base + u0 * kb_w13, base + u1 * kb_w13))
        bo_out, ev_out = _gather_escape_segments(bo_raw, ev_raw, segments, dev)
    else:
        kb_w2_total = (state.inter_full + state.k_group - 1) // state.k_group
        expected_bo = e_b_global * state.hidden_size * kb_w2_total + 1
        if int(bo_raw.numel()) != expected_bo:
            raise ValueError(
                f"MoE {state.prefix!r} w2_block_escape_offsets length {int(bo_raw.numel())} "
                f"!= expected {expected_bo}"
            )
        blocks_per_exp = state.hidden_size * kb_w2_total
        if _is_contiguous_range(b_indices):
            b0 = b_indices[0]
            exp_segs = [(b0 * blocks_per_exp, (b0 + e_b_local) * blocks_per_exp)]
        else:
            exp_segs = [
                (b_idx * blocks_per_exp, (b_idx + 1) * blocks_per_exp) for b_idx in b_indices
            ]

        if state.tp_size == 1:
            bo_out, ev_out = _gather_escape_segments(bo_raw, ev_raw, exp_segs, dev)
        else:
            bo_exp, ev_exp = _gather_escape_segments(bo_raw, ev_raw, exp_segs, bo_raw.device)
            k_spec = _KSliceSpec(
                k_start=state.tp_rank * state.inter_part,
                k_count=state.inter_part,
                k_total=state.inter_full,
                k_group=state.k_group,
                out_features=e_b_local * state.hidden_size,
            )
            bo_out, ev_out = _slice_escape_k_blocks_bo_ev(bo_exp, ev_exp, k_spec, dev)

    stage.block_escape_offsets = bo_out
    stage.escape_values = ev_out
    stage.pending_raw_bo = None
    stage.pending_raw_ev = None


def _resolve_unaligned_w2_stage(state: OfflineMoELoadState) -> None:
    """Lossless integer unpack/repack fallback when `w2` TP K-shard is not `k_group`-aligned."""
    import torch  # noqa: PLC0415

    stage = state.w2
    e_b_local = len(state.local_b_ckpt_indices)
    dev = state.target_device
    words = state.k_group // 8
    kb_part = (
        (state.inter_part + state.k_group - 1) // state.k_group
        if (state.hidden_size > 0 and state.inter_part > 0)
        else 0
    )
    if e_b_local == 0 or len(state.global_partition.backbone_expert_ids) == 0:
        stage.main_plane = torch.empty(
            (0, state.hidden_size, kb_part, words), dtype=torch.uint32, device=dev
        )
        if stage.is_v2 is True:
            stage.escape_values = torch.zeros((4,), dtype=torch.uint8, device=dev)
            stage.offset_page_bases = torch.zeros((1,), dtype=torch.uint32, device=dev)
            stage.offset_local_u16 = torch.zeros((1,), dtype=torch.uint16, device=dev)
        else:
            stage.escape_values = torch.empty((0,), dtype=torch.int8, device=dev)
            stage.block_escape_offsets = torch.empty((0,), dtype=torch.uint32, device=dev)
        stage.row_scale = torch.empty((0, state.hidden_size), dtype=torch.float32, device=dev)
        stage.unaligned_raw_mp = None
        stage.unaligned_raw_rs = None
        stage.pending_raw_bo = None
        stage.pending_raw_pb = None
        stage.pending_raw_loc = None
        stage.pending_raw_ev = None
        return

    if stage.is_v2 is True:
        if (
            stage.unaligned_raw_mp is None
            or stage.unaligned_raw_rs is None
            or stage.pending_raw_pb is None
            or stage.pending_raw_loc is None
            or stage.pending_raw_ev is None
        ):
            raise RuntimeError(f"Incomplete unaligned MoE w2 v2 tensors for layer {state.prefix!r}")

        e_b_global = len(state.global_partition.backbone_expert_ids)
        kb_total = (state.inter_full + state.k_group - 1) // state.k_group
        blocks_per_exp = state.hidden_size * kb_total
        expected_loc = e_b_global * blocks_per_exp + 1
        if int(stage.pending_raw_loc.numel()) != expected_loc:
            raise ValueError(
                f"MoE {state.prefix!r} w2_offset_local_u16 length "
                f"{int(stage.pending_raw_loc.numel())} != expected {expected_loc}"
            )
        flat_bytes_all, modes_all, _ = _validate_v2_offsets_and_escape_stream(
            stage.pending_raw_pb,
            stage.pending_raw_loc,
            stage.pending_raw_ev,
            num_k_blocks=kb_total,
            n_total=e_b_global * state.hidden_size,
            context=f" in unaligned MoE {state.prefix!r} w2",
        )
        k0 = state.tp_rank * state.inter_part
        k1 = k0 + state.inter_part

        mp_list_v2: list[torch.Tensor] = []
        rs_list_v2: list[torch.Tensor] = []
        len_parts_v2: list[torch.Tensor] = []
        mode_parts_v2: list[torch.Tensor] = []
        ev_parts_v2: list[torch.Tensor] = []

        chunk_e = 8
        for c0 in range(0, e_b_local, chunk_e):
            c1 = min(c0 + chunk_e, e_b_local)
            cnt = c1 - c0
            sub_b = state.local_b_ckpt_indices[c0:c1]
            if _is_contiguous_range(sub_b):
                segs = [(sub_b[0] * blocks_per_exp, (sub_b[0] + cnt) * blocks_per_exp)]
            else:
                segs = [(b * blocks_per_exp, (b + 1) * blocks_per_exp) for b in sub_b]
            pb_c, loc_c, ev_c = _gather_v2_escape_segments(
                stage.pending_raw_pb,
                stage.pending_raw_loc,
                stage.pending_raw_ev,
                segs,
                dev,
                prevalidated=(flat_bytes_all, modes_all),
            )
            mp_chunk = (
                stage.unaligned_raw_mp[c0:c1]
                .to(device=dev)
                .reshape(cnt * state.hidden_size, kb_total, words)
                .contiguous()
            )
            rs_chunk = (
                stage.unaligned_raw_rs[c0:c1]
                .to(device=dev, dtype=torch.float32)
                .reshape(cnt * state.hidden_size)
                .contiguous()
            )
            full_v2 = EscapeInt7V2GpuWeight(
                main_plane=mp_chunk,
                escape_values=ev_c,
                offset_page_bases=pb_c,
                offset_local_u16=loc_c,
                row_scale=rs_chunk,
                out_features=cnt * state.hidden_size,
                in_features=state.inter_full,
                k_group=state.k_group,
            )
            q_full = unpack_escape_int7_v2_from_gpu(full_v2, dequantize=False)
            del full_v2, mp_chunk, ev_c, pb_c, loc_c
            q_part = q_full[:, k0:k1].contiguous()
            del q_full
            repacked_v2 = pack_escape_int7_v2_for_gpu(
                q_part,
                rs_chunk,
                k_group=state.k_group,
            )
            del q_part
            mp_list_v2.append(
                repacked_v2.main_plane.to(device=dev).reshape(
                    cnt, state.hidden_size, kb_part, words
                )
            )
            rs_list_v2.append(repacked_v2.row_scale.to(device=dev).reshape(cnt, state.hidden_size))
            flat_r, modes_r, log_len_r = _validate_v2_offsets_and_escape_stream(
                repacked_v2.offset_page_bases,
                repacked_v2.offset_local_u16,
                repacked_v2.escape_values,
                num_k_blocks=kb_part,
                n_total=cnt * state.hidden_size,
            )
            len_parts_v2.append(flat_r[1:] - flat_r[:-1])
            mode_parts_v2.append(modes_r)
            if log_len_r > 0:
                ev_parts_v2.append(repacked_v2.escape_values[:log_len_r].to(device=dev))
            del repacked_v2

        stage.main_plane = torch.cat(mp_list_v2, dim=0).contiguous()
        stage.row_scale = torch.cat(rs_list_v2, dim=0).contiguous()
        stage.offset_page_bases, stage.offset_local_u16 = _build_v2_offsets_from_counts_torch(
            torch.cat(len_parts_v2, dim=0), torch.cat(mode_parts_v2, dim=0), dev
        )
        raw_ev_v2 = (
            torch.cat(ev_parts_v2, dim=0)
            if ev_parts_v2
            else torch.empty((0,), dtype=torch.uint8, device=dev)
        )
        stage.escape_values = _pad4_varstream_torch(raw_ev_v2, dev)
        stage.unaligned_raw_mp = None
        stage.unaligned_raw_rs = None
        stage.pending_raw_pb = None
        stage.pending_raw_loc = None
        stage.pending_raw_ev = None
        return

    if (
        stage.unaligned_raw_mp is None
        or stage.unaligned_raw_rs is None
        or stage.pending_raw_bo is None
        or stage.pending_raw_ev is None
    ):
        raise RuntimeError(f"Incomplete unaligned MoE w2 tensors for layer {state.prefix!r}")

    kb_total = (state.inter_full + state.k_group - 1) // state.k_group
    blocks_per_exp = state.hidden_size * kb_total
    bo_i64 = stage.pending_raw_bo.to(torch.int64)
    is_esc6 = stage.pending_raw_ev.dtype == torch.uint8
    ev_bits = 6 if is_esc6 else 8
    ev_1d, _ = _decode_escape_stream(
        stage.pending_raw_bo.to(device=dev), stage.pending_raw_ev.to(device=dev)
    )
    k0 = state.tp_rank * state.inter_part
    k1 = k0 + state.inter_part

    mp_list: list[torch.Tensor] = []
    ev_1d_list: list[torch.Tensor] = []
    bo_parts: list[torch.Tensor] = []
    rs_list: list[torch.Tensor] = []
    cursor = 0

    chunk_e = 8
    for c0 in range(0, e_b_local, chunk_e):
        c1 = min(c0 + chunk_e, e_b_local)
        cnt = c1 - c0
        sub_b = state.local_b_ckpt_indices[c0:c1]
        if _is_contiguous_range(sub_b):
            blk0 = sub_b[0] * blocks_per_exp
            blk1 = (sub_b[0] + cnt) * blocks_per_exp
            bo_c = bo_i64[blk0 : blk1 + 1]
            e0, e1 = int(bo_c[0].item()), int(bo_c[-1].item())
            bo_chunk = (bo_c - e0).to(device=dev, dtype=torch.uint32).contiguous()
            ev_chunk = _encode_escape_stream(ev_1d[e0:e1], is_esc6, dev)
        else:
            c_bo_parts: list[torch.Tensor] = []
            c_ev_parts: list[torch.Tensor] = []
            c_cur = 0
            for b_idx in sub_b:
                blk0 = b_idx * blocks_per_exp
                bo_e = bo_i64[blk0 : blk0 + blocks_per_exp + 1]
                e0, e1 = int(bo_e[0].item()), int(bo_e[-1].item())
                c_bo_parts.append(bo_e[:-1] - e0 + c_cur)
                if e1 > e0:
                    c_ev_parts.append(ev_1d[e0:e1])
                c_cur += e1 - e0
            c_sent = torch.tensor([c_cur], dtype=torch.int64, device=bo_i64.device)
            bo_chunk = (
                torch.cat([*c_bo_parts, c_sent], dim=0)
                .to(device=dev, dtype=torch.uint32)
                .contiguous()
            )
            ev_chunk = (
                _encode_escape_stream(torch.cat(c_ev_parts, dim=0), is_esc6, dev)
                if c_cur > 0
                else torch.empty((0,), dtype=(torch.uint8 if is_esc6 else torch.int8), device=dev)
            )

        mp_chunk = (
            stage.unaligned_raw_mp[c0:c1]
            .to(device=dev)
            .reshape(cnt * state.hidden_size, kb_total, words)
            .contiguous()
        )
        rs_chunk = (
            stage.unaligned_raw_rs[c0:c1]
            .to(device=dev, dtype=torch.float32)
            .reshape(cnt * state.hidden_size)
            .contiguous()
        )
        full_chunk = EscapeInt6GpuWeight(
            main_plane=mp_chunk,
            escape_values=ev_chunk,
            block_escape_offsets=bo_chunk,
            row_scale=rs_chunk,
            out_features=cnt * state.hidden_size,
            in_features=state.inter_full,
            logical_bits=state.logical_bits,
            k_group=state.k_group,
            escape_value_bits=ev_bits,
        )
        q_full = unpack_escape_int6_from_gpu(full_chunk, dequantize=False)
        del full_chunk, mp_chunk, ev_chunk, bo_chunk
        q_part = q_full[:, k0:k1].contiguous()
        del q_full
        repacked = pack_escape_int6_for_gpu(
            q_part,
            rs_chunk,
            logical_bits=state.logical_bits,
            k_group=state.k_group,
            escape_value_bits=ev_bits,
        )
        del q_part
        mp_list.append(repacked.main_plane.reshape(cnt, state.hidden_size, kb_part, words))
        rep_1d, _ = _decode_escape_stream(repacked.block_escape_offsets, repacked.escape_values)
        if int(rep_1d.numel()) > 0:
            ev_1d_list.append(rep_1d)
        bo_parts.append(repacked.block_escape_offsets[:-1].to(torch.int64) + cursor)
        cursor += int(rep_1d.numel())
        rs_list.append(repacked.row_scale.reshape(cnt, state.hidden_size))
        del repacked

    del ev_1d
    stage.main_plane = torch.cat(mp_list, dim=0).contiguous()
    stage.escape_values = (
        _encode_escape_stream(torch.cat(ev_1d_list, dim=0), is_esc6, dev)
        if cursor > 0
        else torch.empty((0,), dtype=(torch.uint8 if is_esc6 else torch.int8), device=dev)
    )
    sentinel = torch.tensor([cursor], dtype=torch.int64, device=dev)
    stage.block_escape_offsets = (
        torch.cat([*bo_parts, sentinel], dim=0).to(torch.uint32).contiguous()
    )
    stage.row_scale = torch.cat(rs_list, dim=0).contiguous()
    stage.unaligned_raw_mp = None
    stage.unaligned_raw_rs = None
    stage.pending_raw_bo = None
    stage.pending_raw_ev = None
