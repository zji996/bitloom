"""Format v3 (`lut5_sel`) linear weight loading, TP sharding, packing, and forward dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.schema import (
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT5_K_GROUPS,
)
from bitloom_kernels.capability import capability_cache_epoch
from bitloom_kernels.lut5_sel import (
    Lut5SelPack,
    Lut5SelWeight,
    ensure_lut5_sel_ops_registered,
    is_lut5_sel_cuda_available,
    lut5_sel_dequant_bf16,
    pack_lut5_sel_numpy,
    quantize_lut5_sel_indices_torch,
    slice_lut5_sel_k_numpy,
    unpack_lut5_sel_f32_numpy,
    unpack_lut5_sel_logical_numpy,
)

from bitloom_vllm._linear_policy import (
    _is_compiling_or_capturing,
    _resolve_layer_afp8_policy,
    _track_layer,
)
from bitloom_vllm.compat.vllm_v1 import (
    is_merged_column_parallel_linear,
    is_qkv_parallel_linear,
    is_row_parallel_linear,
    set_weight_attrs,
)

if TYPE_CHECKING:
    import torch

OFFLINE_LUT5_PARAM_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
)

_LUT5_OPS_REGISTERED = False


def _ensure_lut5_ops_registered() -> None:
    global _LUT5_OPS_REGISTERED
    if not _LUT5_OPS_REGISTERED:
        ensure_lut5_sel_ops_registered()
        _LUT5_OPS_REGISTERED = True


def _infer_lut5_group_size(q_sel: Any, default_group_size: int = 32) -> int:
    """Infer `lut5_sel` group size (`32` or `64`) from `q_sel` tensor rank."""
    if q_sel.ndim == 4:
        return 32
    if q_sel.ndim == 3:
        return 64
    return int(default_group_size)


@dataclass(frozen=True)
class _Lut5RowSlice:
    n_start: int
    n_count: int
    n_total: int


@dataclass(frozen=True)
class _Lut5KSlice:
    k_start: int
    k_count: int
    k_total: int
    out_features: int


@dataclass
class _Lut5SlotStaging:
    spec: _Lut5RowSlice | _Lut5KSlice
    q_mag: Any | None = None
    q_sign: Any | None = None
    q_sel: Any | None = None
    row_scale: Any | None = None
    group_size: int | None = None
    unaligned_raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineLut5LoadState:
    """Staging state tracking incoming offline `lut5_sel` linear `weight_loader` calls."""

    mode: str
    prefix: str
    in_features: int
    out_features: int
    input_size_total: int
    output_size_total: int
    group_size: int
    expected_slots: tuple[str | int, ...]
    target_device: Any
    slots: dict[str | int, _Lut5SlotStaging] = field(default_factory=dict)


def _tensor_u32_to_numpy(t: torch.Tensor) -> np.ndarray:
    import torch  # noqa: PLC0415

    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.dtype == torch.uint32:
        return cpu_t.view(torch.int32).numpy().view(np.uint32).copy()
    return cpu_t.numpy().astype(np.uint32, copy=True)


def _numpy_u32_to_tensor(arr: np.ndarray, device: Any) -> torch.Tensor:
    import torch  # noqa: PLC0415

    u32 = np.ascontiguousarray(arr, dtype=np.uint32)
    return torch.from_numpy(u32.view(np.int32).copy()).view(torch.uint32).to(device=device)


def _resolve_lut5_slot_targets(
    layer: Any,
    state: OfflineLut5LoadState,
    shard_id: Any,
) -> list[tuple[str | int, _Lut5RowSlice | _Lut5KSlice]]:
    """Map `(layer, shard_id)` to one or more `(slot_key, slice_spec)` targets."""
    disable_tp = bool(getattr(layer, "disable_tp", False))

    if state.mode == "qkv":
        eff_tp_size = 1 if disable_tp else int(getattr(layer, "tp_size", 1))
        eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))
        head_size = int(layer.head_size)
        v_head_size = int(getattr(layer, "v_head_size", head_size))
        num_heads = int(layer.num_heads)
        num_kv_heads = int(layer.num_kv_heads)
        num_kv_replicas = int(getattr(layer, "num_kv_head_replicas", 1))
        q_part = num_heads * head_size
        k_part = num_kv_heads * head_size
        v_part = num_kv_heads * v_head_size
        kv_rank = eff_tp_rank // num_kv_replicas
        q_total = int(layer.total_num_heads) * head_size
        k_total = int(layer.total_num_kv_heads) * head_size
        v_total = int(layer.total_num_kv_heads) * v_head_size
        full_qkv = q_total + k_total + v_total

        if shard_id is None:
            if (
                eff_tp_size == 1
                and q_part == q_total
                and k_part == k_total
                and v_part == v_total
                and full_qkv == state.out_features
            ):
                if any(k in state.slots for k in ("q", "k", "v")):
                    raise ValueError(
                        f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused and split shards"
                    )
                state.expected_slots = ("__prefused__",)
                return [("__prefused__", _Lut5RowSlice(0, full_qkv, full_qkv))]
            if "__prefused__" in state.slots:
                raise ValueError(
                    f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused and split shards"
                )
            return [
                ("q", _Lut5RowSlice(eff_tp_rank * q_part, q_part, full_qkv)),
                ("k", _Lut5RowSlice(q_total + kv_rank * k_part, k_part, full_qkv)),
                ("v", _Lut5RowSlice(q_total + k_total + kv_rank * v_part, v_part, full_qkv)),
            ]

        if "__prefused__" in state.slots:
            raise ValueError(
                f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused and split shards"
            )
        norm_qkv = {0: "q", 1: "k", 2: "v", "q": "q", "k": "k", "v": "v"}.get(shard_id)
        if norm_qkv == "q":
            return [("q", _Lut5RowSlice(eff_tp_rank * q_part, q_part, q_total))]
        if norm_qkv == "k":
            return [("k", _Lut5RowSlice(kv_rank * k_part, k_part, k_total))]
        if norm_qkv == "v":
            return [("v", _Lut5RowSlice(kv_rank * v_part, v_part, v_total))]
        raise ValueError(f"Invalid QKVParallelLinear shard_id {shard_id!r} for {state.prefix!r}")

    if state.mode == "merged_col":
        output_sizes = [int(s) for s in layer.output_sizes]
        replicated = disable_tp or (state.out_features == sum(output_sizes))
        eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
        eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))

        if isinstance(shard_id, int):
            if "__prefused__" in state.slots:
                raise ValueError(
                    f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused and split"
                )
            if not (0 <= shard_id < len(output_sizes)):
                raise ValueError(f"MergedColumnParallelLinear shard_id {shard_id} out of range")
            full_s = output_sizes[shard_id]
            part_s = full_s // eff_tp_size
            return [(shard_id, _Lut5RowSlice(eff_tp_rank * part_s, part_s, full_s))]

        if shard_id is None or isinstance(shard_id, tuple):
            if shard_id is None:
                total_merged = sum(output_sizes)
                if eff_tp_size == 1 and total_merged == state.out_features:
                    if any(k in state.slots for k in range(len(output_sizes))):
                        raise ValueError(
                            f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused"
                        )
                    state.expected_slots = ("__prefused__",)
                    return [("__prefused__", _Lut5RowSlice(0, total_merged, total_merged))]
            sub_ids = (
                tuple(range(len(output_sizes)))
                if shard_id is None
                else tuple(int(i) for i in shard_id)
            )
            group_total = sum(output_sizes[idx] for idx in sub_ids)
            targets: list[tuple[str | int, _Lut5RowSlice | _Lut5KSlice]] = []
            offset = 0
            for idx in sub_ids:
                full_s = output_sizes[idx]
                part_s = full_s // eff_tp_size
                targets.append(
                    (idx, _Lut5RowSlice(offset + eff_tp_rank * part_s, part_s, group_total))
                )
                offset += full_s
            return targets

        raise ValueError(
            f"Unsupported MergedColumnParallelLinear shard_id {shard_id!r} for {state.prefix!r}"
        )

    if state.mode == "row":
        replicated = disable_tp or (state.in_features == state.input_size_total)
        eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
        eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))
        if eff_tp_size == 1:
            return [("__single__", _Lut5RowSlice(0, state.out_features, state.out_features))]
        return [
            (
                "__single__",
                _Lut5KSlice(
                    k_start=eff_tp_rank * state.in_features,
                    k_count=state.in_features,
                    k_total=state.input_size_total,
                    out_features=state.out_features,
                ),
            )
        ]

    # Mode "col": ReplicatedLinear or ColumnParallelLinear
    replicated = disable_tp or (state.out_features == state.output_size_total)
    eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
    eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))
    n_start = eff_tp_rank * state.out_features
    expected_n_total = state.out_features if eff_tp_size == 1 else state.output_size_total
    return [("__single__", _Lut5RowSlice(n_start, state.out_features, expected_n_total))]


def _is_row_slice_n16_aligned(spec: _Lut5RowSlice) -> bool:
    return (spec.n_start % 16) == 0 and (
        (spec.n_count % 16) == 0 or (spec.n_start + spec.n_count) == spec.n_total
    )


def _is_k_slice_k64_aligned(spec: _Lut5KSlice) -> bool:
    return (spec.k_start % 64) == 0 and (
        (spec.k_count % 64) == 0 or (spec.k_start + spec.k_count) == spec.k_total
    )


def _ingest_lut5_tensor_into_slot(
    slot: _Lut5SlotStaging,
    suffix: str,
    loaded_weight: torch.Tensor,
    target_device: Any,
    default_group_size: int,
) -> torch.Tensor | None:
    import torch  # noqa: PLC0415

    spec = slot.spec
    if isinstance(spec, _Lut5RowSlice):
        if not _is_row_slice_n16_aligned(spec):
            slot.unaligned_raw[suffix] = loaded_weight.detach().cpu()
            return None
        nb0 = spec.n_start // 16
        nb1 = nb0 + (spec.n_count + 15) // 16
        if suffix == TENSOR_SUFFIX_LUT5_MAG:
            slot.q_mag = (
                loaded_weight[nb0:nb1].to(device=target_device, dtype=torch.uint32).contiguous()
            )
            return slot.q_mag
        if suffix == TENSOR_SUFFIX_LUT5_SIGN:
            slot.q_sign = (
                loaded_weight[nb0:nb1].to(device=target_device, dtype=torch.uint32).contiguous()
            )
            return slot.q_sign
        if suffix == TENSOR_SUFFIX_LUT5_SEL:
            slot.group_size = _infer_lut5_group_size(loaded_weight, default_group_size)
            slot.q_sel = (
                loaded_weight[nb0:nb1].to(device=target_device, dtype=torch.uint8).contiguous()
            )
            return slot.q_sel
        if suffix == TENSOR_SUFFIX_LUT5_ROW_SCALE:
            n0, n1 = spec.n_start, spec.n_start + spec.n_count
            slot.row_scale = (
                loaded_weight[n0:n1].to(device=target_device, dtype=torch.float32).contiguous()
            )
            return slot.row_scale
    else:
        if not _is_k_slice_k64_aligned(spec):
            slot.unaligned_raw[suffix] = loaded_weight.detach().cpu()
            return None
        kb0 = spec.k_start // 64
        kb1 = kb0 + (spec.k_count + 63) // 64
        if suffix == TENSOR_SUFFIX_LUT5_MAG:
            slot.q_mag = (
                loaded_weight[:, kb0:kb1].to(device=target_device, dtype=torch.uint32).contiguous()
            )
            return slot.q_mag
        if suffix == TENSOR_SUFFIX_LUT5_SIGN:
            slot.q_sign = (
                loaded_weight[:, kb0:kb1].to(device=target_device, dtype=torch.uint32).contiguous()
            )
            return slot.q_sign
        if suffix == TENSOR_SUFFIX_LUT5_SEL:
            slot.group_size = _infer_lut5_group_size(loaded_weight, default_group_size)
            slot.q_sel = (
                loaded_weight[:, kb0:kb1].to(device=target_device, dtype=torch.uint8).contiguous()
            )
            return slot.q_sel
        if suffix == TENSOR_SUFFIX_LUT5_ROW_SCALE:
            slot.row_scale = loaded_weight.to(
                device=target_device, dtype=torch.float32
            ).contiguous()
            return slot.row_scale

    raise ValueError(f"Unsupported offline lut5_sel suffix: {suffix!r}")


def register_offline_lut5_parameters(
    layer: Any,
    *,
    prefix: str,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    group_size: int,
    extra_weight_attrs: dict[str, Any],
) -> OfflineLut5LoadState:
    """Register zero-byte `nn.Parameter` placeholders + `weight_loader` hooks for `lut5_sel`."""
    import torch  # noqa: PLC0415

    if group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(f"lut5_sel group_size must be in {VALID_LUT5_K_GROUPS}, got {group_size}")

    out_features = int(sum(output_partition_sizes))
    in_features = int(input_size_per_partition)
    if is_qkv_parallel_linear(layer):
        mode = "qkv"
        expected_slots: tuple[str | int, ...] = ("q", "k", "v")
    elif is_merged_column_parallel_linear(layer):
        mode = "merged_col"
        expected_slots = tuple(range(len(layer.output_sizes)))
    elif is_row_parallel_linear(layer):
        mode = "row"
        expected_slots = ("__single__",)
    else:
        mode = "col"
        expected_slots = ("__single__",)

    sel_shape = (0, 0, 8) if group_size == 64 else (0, 0, 8, 2)
    placeholders: dict[str, torch.Tensor] = {
        TENSOR_SUFFIX_LUT5_MAG: torch.empty((0, 0, 32, 4), dtype=torch.uint32),
        TENSOR_SUFFIX_LUT5_SIGN: torch.empty((0, 0, 32), dtype=torch.uint32),
        TENSOR_SUFFIX_LUT5_SEL: torch.empty(sel_shape, dtype=torch.uint8),
        TENSOR_SUFFIX_LUT5_ROW_SCALE: torch.empty((0,), dtype=torch.float32),
    }

    target_device = placeholders[TENSOR_SUFFIX_LUT5_MAG].device
    state = OfflineLut5LoadState(
        mode=mode,
        prefix=prefix,
        in_features=in_features,
        out_features=out_features,
        input_size_total=int(input_size),
        output_size_total=int(output_size),
        group_size=int(group_size),
        expected_slots=expected_slots,
        target_device=target_device,
    )
    layer._bitloom_lut5_offline_state = state
    filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}

    def _make_loader(suffix: str) -> Callable[..., None]:
        def _weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: Any = None,
        ) -> None:
            eff_shard_id = (
                loaded_shard_id
                if loaded_shard_id is not None
                else getattr(loaded_weight, "shard_id", None)
            )
            eff_device = param.device if param.device.type != "meta" else state.target_device
            if eff_device.type == "meta":
                eff_device = loaded_weight.device
            state.target_device = eff_device
            targets = _resolve_lut5_slot_targets(layer, state, eff_shard_id)
            last_sliced: torch.Tensor | None = None
            for slot_key, slice_spec in targets:
                slot = state.slots.get(slot_key)
                if slot is None:
                    slot = _Lut5SlotStaging(spec=slice_spec)
                    state.slots[slot_key] = slot
                elif slot.spec != slice_spec:
                    raise ValueError(
                        f"Layer {state.prefix!r} shard {slot_key!r} received conflicting specs"
                    )
                last_sliced = _ingest_lut5_tensor_into_slot(
                    slot, suffix, loaded_weight, eff_device, state.group_size
                )
            if len(state.expected_slots) == 1 and last_sliced is not None:
                param.data = last_sliced

        return _weight_loader

    for suffix, init_t in placeholders.items():
        param = torch.nn.Parameter(init_t, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(suffix)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(suffix, param)
        else:
            setattr(layer, suffix, param)

    return state


def cleanup_offline_lut5_parameters(layer: Any) -> None:
    """Remove temporary offline `lut5_sel` parameter placeholders and staging state."""
    import torch  # noqa: PLC0415

    params = getattr(layer, "_parameters", None)
    for suffix in OFFLINE_LUT5_PARAM_SUFFIXES:
        param = None
        if isinstance(params, dict) and suffix in params:
            param = params.pop(suffix)
        elif hasattr(layer, suffix):
            param = getattr(layer, suffix, None)
            try:
                delattr(layer, suffix)
            except AttributeError:
                setattr(layer, suffix, None)
        if param is not None:
            if hasattr(param, "weight_loader"):
                try:
                    delattr(param, "weight_loader")
                except AttributeError:
                    param.weight_loader = None
            if isinstance(param, torch.nn.Parameter):
                param.data = torch.empty((0,), dtype=param.dtype)
    state: OfflineLut5LoadState | None = getattr(layer, "_bitloom_lut5_offline_state", None)
    if state is not None:
        for slot in state.slots.values():
            slot.q_mag = None
            slot.q_sign = None
            slot.q_sel = None
            slot.row_scale = None
            slot.unaligned_raw.clear()
        state.slots.clear()
        delattr(layer, "_bitloom_lut5_offline_state")


def _resolve_unaligned_lut5_slot(
    slot: _Lut5SlotStaging,
    state: OfflineLut5LoadState,
) -> tuple[Any, Any, Any, Any, int]:
    """Resolve an unaligned N16 or K64 `lut5_sel` slot via logical unpack -> slice -> repack."""
    import torch  # noqa: PLC0415

    raw = slot.unaligned_raw
    for req in OFFLINE_LUT5_PARAM_SUFFIXES:
        if req not in raw:
            raise RuntimeError(f"Layer {state.prefix!r} missing lut5_sel tensor {req!r}")
    qm_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT5_MAG])
    qs_np = _tensor_u32_to_numpy(raw[TENSOR_SUFFIX_LUT5_SIGN])
    qsel_np = raw[TENSOR_SUFFIX_LUT5_SEL].detach().cpu().numpy().astype(np.uint8, copy=True)
    rs_np = raw[TENSOR_SUFFIX_LUT5_ROW_SCALE].detach().cpu().numpy().astype(np.float32, copy=True)
    orig_g = _infer_lut5_group_size(raw[TENSOR_SUFFIX_LUT5_SEL], state.group_size)
    dev = state.target_device

    if isinstance(slot.spec, _Lut5KSlice):
        spec = slot.spec
        full_pack = Lut5SelPack(
            q_mag=qm_np,
            q_sign=qs_np,
            q_sel=qsel_np,
            row_scale=rs_np,
            out_features=spec.out_features,
            in_features=spec.k_total,
            group_size=orig_g,
            num_experts=None,
        )
        if (spec.k_start % 32) == 0:
            sub = slice_lut5_sel_k_numpy(full_pack, spec.k_start, spec.k_start + spec.k_count)
            return (
                _numpy_u32_to_tensor(sub.q_mag, dev).contiguous(),
                _numpy_u32_to_tensor(sub.q_sign, dev).contiguous(),
                torch.from_numpy(sub.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
                torch.from_numpy(sub.row_scale.copy())
                .to(device=dev, dtype=torch.float32)
                .contiguous(),
                int(sub.group_size),
            )
        # Non-32-aligned fallback: unpack to float32 -> slice -> re-quantize on target device.
        w_f32 = unpack_lut5_sel_f32_numpy(full_pack, apply_row_scale=True)
        w_sub = torch.from_numpy(w_f32[:, spec.k_start : spec.k_start + spec.k_count].copy()).to(
            device=dev, dtype=torch.float32
        )
        mag_u8, sgn_u8, sel_u8, rs_t = quantize_lut5_sel_indices_torch(
            w_sub, group_size=orig_g, refine_l2=True
        )
        pk = pack_lut5_sel_numpy(
            mag_u8.cpu().numpy(),
            sgn_u8.cpu().numpy(),
            sel_u8.cpu().numpy(),
            rs_t.cpu().numpy(),
            group_size=orig_g,
        )
        return (
            _numpy_u32_to_tensor(pk.q_mag, dev).contiguous(),
            _numpy_u32_to_tensor(pk.q_sign, dev).contiguous(),
            torch.from_numpy(pk.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
            rs_t.to(device=dev, dtype=torch.float32).contiguous(),
            orig_g,
        )

    spec_r = slot.spec
    full_pack_r = Lut5SelPack(
        q_mag=qm_np,
        q_sign=qs_np,
        q_sel=qsel_np,
        row_scale=rs_np,
        out_features=spec_r.n_total,
        in_features=state.in_features,
        group_size=orig_g,
        num_experts=None,
    )
    mag, sgn, sel = unpack_lut5_sel_logical_numpy(full_pack_r)
    n0, n1 = spec_r.n_start, spec_r.n_start + spec_r.n_count
    pk = pack_lut5_sel_numpy(mag[n0:n1], sgn[n0:n1], sel[n0:n1], rs_np[n0:n1], group_size=orig_g)
    return (
        _numpy_u32_to_tensor(pk.q_mag, dev).contiguous(),
        _numpy_u32_to_tensor(pk.q_sign, dev).contiguous(),
        torch.from_numpy(pk.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous(),
        torch.from_numpy(pk.row_scale.copy()).to(device=dev, dtype=torch.float32).contiguous(),
        orig_g,
    )


def finalize_offline_lut5_weights(layer: Any) -> Lut5SelWeight:
    """Finalize staged offline `lut5_sel` shards (supporting TP col/row, QKV, and MergedCol)."""
    import torch  # noqa: PLC0415

    state: OfflineLut5LoadState | None = getattr(layer, "_bitloom_lut5_offline_state", None)
    if state is None:
        raise RuntimeError(f"Layer {getattr(layer, 'bitloom_prefix', '')!r} has no lut5_sel state")

    missing = [k for k in state.expected_slots if k not in state.slots]
    if missing:
        raise RuntimeError(f"Layer {state.prefix!r} missing offline lut5_sel shards: {missing}")

    dev = state.target_device
    ordered: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = []
    for key in state.expected_slots:
        slot = state.slots[key]
        if slot.unaligned_raw:
            qm, qs, qsel, rs, g = _resolve_unaligned_lut5_slot(slot, state)
        else:
            if (
                slot.q_mag is None
                or slot.q_sign is None
                or slot.q_sel is None
                or slot.row_scale is None
            ):
                raise RuntimeError(
                    f"Layer {state.prefix!r} shard {key!r} missing required lut5_sel tensors"
                )
            qm, qs, qsel, rs = slot.q_mag, slot.q_sign, slot.q_sel, slot.row_scale
            g = int(slot.group_size or state.group_size)
        n_rows = int(rs.shape[0])
        ordered.append((qm, qs, qsel, rs, g, n_rows))

    if len(ordered) == 1:
        qm, qs, qsel, rs, g, n_rows = ordered[0]
        return Lut5SelWeight(
            q_mag=qm.contiguous(),
            q_sign=qs.contiguous(),
            q_sel=qsel.contiguous(),
            row_scale=rs.to(torch.float32).contiguous(),
            out_features=n_rows,
            in_features=state.in_features,
            group_size=g,
        )

    group_sizes = {item[4] for item in ordered}
    if len(group_sizes) != 1:
        raise ValueError(f"Layer {state.prefix!r} fused shards have mismatched lut5 group_sizes")
    eff_g = next(iter(group_sizes))
    all_n16_aligned = all((item[5] % 16) == 0 for item in ordered[:-1])

    if all_n16_aligned:
        q_mag = torch.cat([item[0] for item in ordered], dim=0).contiguous()
        q_sign = torch.cat([item[1] for item in ordered], dim=0).contiguous()
        q_sel = torch.cat([item[2] for item in ordered], dim=0).contiguous()
        row_scale = torch.cat([item[3] for item in ordered], dim=0).to(torch.float32).contiguous()
    else:
        # Rare fallback when a non-last fused shard is not a multiple of 16 rows.
        mags, sgns, sels, rss = [], [], [], []
        for qm, qs, qsel, rs, g, n_rows in ordered:
            pk = Lut5SelPack(
                q_mag=_tensor_u32_to_numpy(qm),
                q_sign=_tensor_u32_to_numpy(qs),
                q_sel=qsel.detach().cpu().numpy().astype(np.uint8, copy=True),
                row_scale=rs.detach().cpu().numpy().astype(np.float32, copy=True),
                out_features=n_rows,
                in_features=state.in_features,
                group_size=g,
                num_experts=None,
            )
            m_i, s_i, sel_i = unpack_lut5_sel_logical_numpy(pk)
            mags.append(m_i)
            sgns.append(s_i)
            sels.append(sel_i)
            rss.append(pk.row_scale)
        merged = pack_lut5_sel_numpy(
            np.concatenate(mags, axis=0),
            np.concatenate(sgns, axis=0),
            np.concatenate(sels, axis=0),
            np.concatenate(rss, axis=0),
            group_size=eff_g,
        )
        q_mag = _numpy_u32_to_tensor(merged.q_mag, dev).contiguous()
        q_sign = _numpy_u32_to_tensor(merged.q_sign, dev).contiguous()
        q_sel = torch.from_numpy(merged.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous()
        row_scale = (
            torch.from_numpy(merged.row_scale.copy())
            .to(device=dev, dtype=torch.float32)
            .contiguous()
        )

    return Lut5SelWeight(
        q_mag=q_mag,
        q_sign=q_sign,
        q_sel=q_sel,
        row_scale=row_scale,
        out_features=int(row_scale.shape[0]),
        in_features=state.in_features,
        group_size=eff_g,
    )


def attach_packed_lut5_weight(
    method: Any,
    layer: Any,
    packed: Lut5SelWeight,
    *,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
    stats_cls: Any,
) -> None:
    """Attach pre-swizzled `Lut5SelWeight` buffers onto `layer` and warm CUDA/A-FP8 policy."""
    import torch  # noqa: PLC0415

    cleanup_offline_lut5_parameters(layer)
    qm = packed.q_mag.contiguous()
    qs = packed.q_sign.contiguous()
    qsel = packed.q_sel.contiguous()
    rs = packed.row_scale.to(dtype=torch.float32).contiguous()

    set_buffer_fn(layer, "bitloom_q_mag", qm)
    set_buffer_fn(layer, "bitloom_q_sign", qs)
    set_buffer_fn(layer, "bitloom_q_sel", qsel)
    set_buffer_fn(layer, "bitloom_row_scale", rs)

    layer.bitloom_spec = method.layer_spec
    layer.bitloom_in_features = int(packed.in_features)
    layer.bitloom_out_features = int(packed.out_features)
    layer.bitloom_k_group = int(packed.group_size)
    layer.bitloom_lut5_group_size = int(packed.group_size)
    layer.bitloom_logical_bits = 5
    layer.bitloom_execution_mode = "lut5_sel_fused"
    layer.bitloom_fallback_reason = None
    layer._bitloom_afp8_eligible = True
    layer._bitloom_afp8_reg_error = None
    _track_layer(layer)

    if qm.is_cuda:
        _ensure_lut5_ops_registered()
        _resolve_layer_afp8_policy(layer, qm.device)
    else:
        layer._bitloom_afp8_min_m = 0
        layer._bitloom_afp8_device = qm.device

    total_bytes = int(packed.nbytes)
    orig_bf16_bytes = int(packed.out_features) * int(packed.in_features) * 2
    layer.bitloom_pack_stats = stats_cls(
        out_features=int(packed.out_features),
        in_features=int(packed.in_features),
        logical_bits=5,
        k_group=int(packed.group_size),
        num_escapes=0,
        escape_rate=0.0,
        effective_bpw=float(packed.bpw),
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=False,
        has_input_scale=False,
    )


def load_prepacked_lut5_weights(
    method: Any,
    layer: Any,
    packed_or_tensors: Lut5SelWeight | Mapping[str, Any],
    *,
    prefix: str | None = None,
    device: Any = None,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
    remove_raw_fn: Callable[[Any], None],
    stats_cls: Any,
) -> Lut5SelWeight:
    """Zero-copy load pre-packed `lut5_sel` weights onto `layer`."""
    import torch  # noqa: PLC0415

    eff_prefix = method.prefix if prefix is None else prefix
    if isinstance(packed_or_tensors, Lut5SelWeight):
        if device is not None:
            dev = torch.device(device)
            packed = Lut5SelWeight(
                q_mag=packed_or_tensors.q_mag.to(dev).contiguous(),
                q_sign=packed_or_tensors.q_sign.to(dev).contiguous(),
                q_sel=packed_or_tensors.q_sel.to(dev).contiguous(),
                row_scale=packed_or_tensors.row_scale.to(dev, dtype=torch.float32).contiguous(),
                out_features=packed_or_tensors.out_features,
                in_features=packed_or_tensors.in_features,
                group_size=packed_or_tensors.group_size,
            )
        else:
            packed = packed_or_tensors
    elif isinstance(packed_or_tensors, Mapping):
        pref_dot = f"{eff_prefix}." if eff_prefix else ""

        def _lk(suf: str) -> Any:
            if pref_dot and f"{pref_dot}{suf}" in packed_or_tensors:
                return packed_or_tensors[f"{pref_dot}{suf}"]
            if suf in packed_or_tensors:
                return packed_or_tensors[suf]
            raise KeyError(f"Missing lut5_sel tensor {pref_dot}{suf!r}")

        qm_raw = _lk(TENSOR_SUFFIX_LUT5_MAG)
        qs_raw = _lk(TENSOR_SUFFIX_LUT5_SIGN)
        qsel_raw = _lk(TENSOR_SUFFIX_LUT5_SEL)
        rs_raw = _lk(TENSOR_SUFFIX_LUT5_ROW_SCALE)
        dev_t = (
            torch.device(device)
            if device is not None
            else (qm_raw.device if hasattr(qm_raw, "device") else torch.device("cpu"))
        )

        def _to_u32(val: Any) -> torch.Tensor:
            if isinstance(val, np.ndarray):
                return _numpy_u32_to_tensor(val, dev_t)
            return torch.as_tensor(val, dtype=torch.uint32, device=dev_t).contiguous()

        qm_t = _to_u32(qm_raw)
        qs_t = _to_u32(qs_raw)
        qsel_t = torch.as_tensor(qsel_raw, dtype=torch.uint8, device=dev_t).contiguous()
        rs_t = torch.as_tensor(rs_raw, dtype=torch.float32, device=dev_t).contiguous()
        in_f_hint = getattr(layer, "bitloom_in_features", None)
        in_f = int(in_f_hint) if in_f_hint else int(qm_t.shape[1]) * 64
        packed = Lut5SelWeight(
            q_mag=qm_t,
            q_sign=qs_t,
            q_sel=qsel_t,
            row_scale=rs_t,
            out_features=int(rs_t.shape[0]),
            in_features=in_f,
            group_size=_infer_lut5_group_size(qsel_t, method.k_group),
        )
    else:
        raise TypeError(
            f"Expected Lut5SelWeight or tensor mapping, got {type(packed_or_tensors)!r}"
        )

    attach_packed_lut5_weight(
        method, layer, packed, set_buffer_fn=set_buffer_fn, stats_cls=stats_cls
    )
    remove_raw_fn(layer)
    return packed


def online_pack_and_attach_lut5(
    method: Any,
    layer: Any,
    raw_weight: Any,
    *,
    set_buffer_fn: Callable[[Any, str, Any | None], None],
    remove_raw_fn: Callable[[Any], None],
    stats_cls: Any,
) -> Lut5SelWeight:
    """Online-quantize raw BF16/FP32 weight `[N, K]` into `Lut5SelWeight` and attach buffers."""
    import torch  # noqa: PLC0415

    w_data = raw_weight.data if hasattr(raw_weight, "data") else raw_weight
    dev = w_data.device
    group_size = int(method.k_group)
    with torch.no_grad():
        mag_u8, sgn_u8, sel_u8, rs_t = quantize_lut5_sel_indices_torch(
            w_data, group_size=group_size, refine_l2=True
        )
        if dev.type == "cuda" and is_lut5_sel_cuda_available(min_sm=80):
            _ensure_lut5_ops_registered()
            q_mag, q_sign, q_sel = torch.ops.bitloom.lut5_sel_pack(
                mag_u8.contiguous(), sgn_u8.contiguous(), sel_u8.contiguous(), group_size
            )
        else:
            pk = pack_lut5_sel_numpy(
                mag_u8.detach().cpu().numpy(),
                sgn_u8.detach().cpu().numpy(),
                sel_u8.detach().cpu().numpy(),
                rs_t.detach().cpu().numpy(),
                group_size=group_size,
            )
            q_mag = _numpy_u32_to_tensor(pk.q_mag, dev).contiguous()
            q_sign = _numpy_u32_to_tensor(pk.q_sign, dev).contiguous()
            q_sel = torch.from_numpy(pk.q_sel.copy()).to(device=dev, dtype=torch.uint8).contiguous()

    packed = Lut5SelWeight(
        q_mag=q_mag,
        q_sign=q_sign,
        q_sel=q_sel,
        row_scale=rs_t.to(device=dev, dtype=torch.float32).contiguous(),
        out_features=int(w_data.shape[0]),
        in_features=int(w_data.shape[1]),
        group_size=group_size,
    )
    attach_packed_lut5_weight(
        method, layer, packed, set_buffer_fn=set_buffer_fn, stats_cls=stats_cls
    )
    remove_raw_fn(layer)
    return packed


def dequantize_lut5_linear_layer(layer: Any) -> torch.Tensor:
    """Reconstruct `[N, K]` BF16 weight matrix from attached `lut5_sel` buffers."""
    import torch  # noqa: PLC0415

    q_mag = layer.bitloom_q_mag
    q_sign = layer.bitloom_q_sign
    q_sel = layer.bitloom_q_sel
    row_scale = layer.bitloom_row_scale
    out_features = int(row_scale.shape[0])
    in_features = int(getattr(layer, "bitloom_in_features", int(q_mag.shape[1]) * 64))
    group_size = int(getattr(layer, "bitloom_lut5_group_size", _infer_lut5_group_size(q_sel)))

    if q_mag.is_cuda:
        _ensure_lut5_ops_registered()
        weight = Lut5SelWeight(
            q_mag=q_mag,
            q_sign=q_sign,
            q_sel=q_sel,
            row_scale=row_scale,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
        )
        return lut5_sel_dequant_bf16(weight, apply_row_scale=True)

    pk = Lut5SelPack(
        q_mag=_tensor_u32_to_numpy(q_mag),
        q_sign=_tensor_u32_to_numpy(q_sign),
        q_sel=q_sel.detach().cpu().numpy().astype(np.uint8, copy=True),
        row_scale=row_scale.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        num_experts=None,
    )
    w_f32 = unpack_lut5_sel_f32_numpy(pk, apply_row_scale=True)
    return torch.from_numpy(w_f32).to(device=q_mag.device, dtype=torch.bfloat16)


def apply_lut5_linear_layer(
    layer: Any,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute `lut5_sel` WxA16 BF16 / A-FP8 linear projection (compile + CUDAGraph safe)."""
    import torch  # noqa: PLC0415

    q_mag = layer.bitloom_q_mag
    q_sign = layer.bitloom_q_sign
    q_sel = layer.bitloom_q_sel
    row_scale = layer.bitloom_row_scale
    out_features = int(row_scale.shape[0])
    group_size = int(getattr(layer, "bitloom_lut5_group_size", _infer_lut5_group_size(q_sel)))
    orig_shape = x.shape

    if x.ndim < 2:
        raise ValueError(
            f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
        )

    if x.is_cuda and q_mag.is_cuda:
        if x.numel() == 0:
            return torch.empty((*orig_shape[:-1], out_features), dtype=x.dtype, device=x.device)
        if not _LUT5_OPS_REGISTERED:
            _ensure_lut5_ops_registered()

        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        x_2d = (
            (x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous())
            if x_bf16.ndim == 2
            else x_bf16.reshape(-1, orig_shape[-1]).contiguous()
        )

        afp8_min_m = getattr(layer, "_bitloom_afp8_min_m", None)
        if (
            afp8_min_m is None
            or getattr(layer, "_bitloom_afp8_epoch", -1) != capability_cache_epoch()
            or getattr(layer, "_bitloom_afp8_device", None) != x_2d.device
        ):
            if not _is_compiling_or_capturing(torch):
                afp8_min_m = _resolve_layer_afp8_policy(layer, x_2d.device)
            elif afp8_min_m is None:
                afp8_min_m = 0

        if afp8_min_m > 0 and int(x_2d.shape[0]) >= afp8_min_m:
            y_2d = torch.ops.bitloom.lut5_sel_afp8_gemm(
                x_2d, q_mag, q_sign, q_sel, row_scale, None, group_size, 0
            )
        else:
            y_2d = torch.ops.bitloom.lut5_sel_gemm(
                x_2d, q_mag, q_sign, q_sel, row_scale, group_size, 0
            )

        y = y_2d if x_bf16.ndim == 2 else y_2d.reshape(*orig_shape[:-1], out_features)
        if bias is not None:
            b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
            y = y + b
        return y if y.dtype == x.dtype else y.to(x.dtype)

    # Pure-CPU / non-CUDA reference fallback
    in_features = int(getattr(layer, "bitloom_in_features", orig_shape[-1]))
    pk = Lut5SelPack(
        q_mag=_tensor_u32_to_numpy(q_mag),
        q_sign=_tensor_u32_to_numpy(q_sign),
        q_sel=q_sel.detach().cpu().numpy().astype(np.uint8, copy=True),
        row_scale=row_scale.detach().cpu().numpy().astype(np.float32, copy=True),
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        num_experts=None,
    )
    w_f32 = torch.from_numpy(unpack_lut5_sel_f32_numpy(pk, apply_row_scale=True)).to(
        device=x.device, dtype=torch.float32
    )
    x_f32 = x.to(torch.float32)
    b_f32 = bias.to(device=x.device, dtype=torch.float32) if bias is not None else None
    y_f32 = torch.nn.functional.linear(x_f32, w_f32, b_f32)
    return y_f32.to(x.dtype)


__all__ = [
    "OFFLINE_LUT5_PARAM_SUFFIXES",
    "OfflineLut5LoadState",
    "apply_lut5_linear_layer",
    "attach_packed_lut5_weight",
    "cleanup_offline_lut5_parameters",
    "dequantize_lut5_linear_layer",
    "finalize_offline_lut5_weights",
    "load_prepacked_lut5_weights",
    "online_pack_and_attach_lut5",
    "register_offline_lut5_parameters",
]
