"""vLLM V1 offline `escape_int6/7` `nn.Parameter` registration, `weight_loader`, and TP sharding.

Handles zero-unpack tensor-parallel slicing and multi-projection shard fusion across:
1. `ReplicatedLinear` / `ColumnParallelLinear` (N-dim partition slice + offset rebase).
2. `QKVParallelLinear` (`q`/`k`/`v` shards with GQA/MQA `num_kv_head_replicas`, or pre-fused).
3. `MergedColumnParallelLinear` (`int` shard IDs, `tuple[int, ...]` grouped shards such as
   Qwen3.5 GDN `in_proj_qkv -> (0, 1, 2)`, or pre-fused `None`).
4. `RowParallelLinear` (K-dim `k_group` block slice + vectorized per-row escape gather & rebase,
   with lossless integer unpack/repack fallback if a partition is not `k_group`-aligned).

All `torch` imports are deferred inside functions so the pure-CPU gate imports zero heavy deps.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from bitloom_core.bitpack import VALID_ESCAPE_VALUE_BITS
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
    _pack_codes_6bit_torch,  # noqa: F401
    _unpack_codes_6bit_torch,  # noqa: F401
    pack_escape_int6_for_gpu,
    pack_escape_int7_v2_for_gpu,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)

from bitloom_vllm._linear_bitmap_bf16 import (  # noqa: F401
    OFFLINE_BITMAP_BF16_PARAM_SUFFIXES,
    OfflineBitmapBf16LoadState,
    cleanup_offline_bitmap_bf16_parameters,
    finalize_offline_bitmap_bf16_weights,
    register_offline_bitmap_bf16_parameters,
)
from bitloom_vllm._linear_lut5 import (  # noqa: F401
    OFFLINE_LUT5_PARAM_SUFFIXES,
    OfflineLut5LoadState,
    cleanup_offline_lut5_parameters,
    finalize_offline_lut5_weights,
    register_offline_lut5_parameters,
)
from bitloom_vllm._weight_loader_qat import (  # noqa: F401
    _OfflineQatMxfp4State,
    cleanup_offline_qat_mxfp4_parameters,
    finalize_offline_qat_mxfp4_weights,
    register_offline_qat_mxfp4_parameters,
)
from bitloom_vllm._weight_loader_slice import (  # noqa: F401
    ALL_OFFLINE_PARAM_SUFFIXES,
    OFFLINE_PARAM_SUFFIXES,
    OFFLINE_QAT_MXFP4_PARAM_SUFFIXES,
    OFFLINE_V2_EXTRA_SUFFIXES,
    MultiShardEscapeWeights,
    OfflineEscapeLoadState,
    _build_v2_offsets_from_counts_torch,
    _decode_escape_stream,
    _encode_escape_stream,
    _KSliceSpec,
    _maybe_resolve_pending_escapes,
    _pad4_varstream_torch,
    _passthrough_bo_ev,
    _RowSliceSpec,
    _slice_escape_k_blocks_bo_ev,
    _slice_escape_rows_bo_ev,
    _slice_v2_k_blocks_pb_loc_ev,
    _slice_v2_rows_pb_loc_ev,
    _SlotStaging,
    _validate_and_cast_input_scale,
    _validate_block_offsets_and_escape_stream,
    _validate_escape_values_dtype,
    _validate_v2_offsets_and_escape_stream,
)
from bitloom_vllm.compat.vllm_v1 import (
    is_merged_column_parallel_linear,
    is_qkv_parallel_linear,
    is_row_parallel_linear,
    set_weight_attrs,
)

if TYPE_CHECKING:
    import torch


def _ingest_tensor_into_slot(
    slot: _SlotStaging,
    suffix: str,
    loaded_weight: torch.Tensor,
    target_device: Any,
    *,
    expected_in_features: int | None = None,
    expected_escape_value_bits: int | None = None,
    context: str = "",
) -> torch.Tensor | None:
    """Slice and stage one incoming checkpoint tensor into `slot`."""
    import torch

    spec = slot.spec
    unaligned_k = isinstance(spec, _KSliceSpec) and not spec.is_block_aligned

    if suffix == TENSOR_SUFFIX_MAIN_PLANE:
        if unaligned_k:
            slot.unaligned_raw_mp = loaded_weight.to(dtype=torch.uint32).contiguous()
            return None
        if isinstance(spec, _RowSliceSpec):
            sliced = loaded_weight[spec.n_start : spec.n_start + spec.n_count]
        else:
            kb0 = spec.k_start // spec.k_group
            kb1 = (spec.k_start + spec.k_count + spec.k_group - 1) // spec.k_group
            sliced = loaded_weight[:, kb0:kb1, :]
        slot.main_plane = sliced.to(device=target_device, dtype=torch.uint32).contiguous()
        return slot.main_plane

    if suffix == TENSOR_SUFFIX_ROW_SCALE:
        if unaligned_k:
            slot.unaligned_raw_rs = loaded_weight.to(dtype=torch.float32).contiguous()
            return None
        if isinstance(spec, _RowSliceSpec):
            sliced = loaded_weight[spec.n_start : spec.n_start + spec.n_count]
        else:
            sliced = loaded_weight
        slot.row_scale = sliced.to(device=target_device, dtype=torch.float32).contiguous()
        return slot.row_scale

    if suffix == TENSOR_SUFFIX_BLOCK_OFFSETS:
        if slot.is_v2 is True:
            raise ValueError(
                f"Cannot mix Format v1 block_escape_offsets and v2 offset_page_bases{context}"
            )
        if loaded_weight.ndim != 1:
            raise ValueError(
                f"block_escape_offsets must be 1D{context}, got shape {tuple(loaded_weight.shape)}"
            )
        slot.is_v2 = False
        if slot.pending_raw_ev is not None:
            _validate_escape_values_dtype(
                slot.pending_raw_ev, expected_escape_value_bits, context=context
            )
        slot.pending_raw_bo = loaded_weight
        _maybe_resolve_pending_escapes(
            slot,
            target_device,
            expected_escape_value_bits=expected_escape_value_bits,
        )
        return slot.block_escape_offsets

    if suffix == TENSOR_SUFFIX_OFFSET_PAGE_BASES:
        if slot.is_v2 is False:
            raise ValueError(
                f"Cannot mix Format v1 block_escape_offsets and v2 offset_page_bases{context}"
            )
        if loaded_weight.ndim != 1:
            raise ValueError(
                f"offset_page_bases must be 1D{context}, got shape {tuple(loaded_weight.shape)}"
            )
        slot.is_v2 = True
        if slot.pending_raw_ev is not None:
            _validate_escape_values_dtype(slot.pending_raw_ev, 6, context=context)
        slot.pending_raw_pb = loaded_weight
        _maybe_resolve_pending_escapes(
            slot,
            target_device,
            expected_escape_value_bits=6,
        )
        return slot.offset_page_bases

    if suffix == TENSOR_SUFFIX_OFFSET_LOCAL_U16:
        if slot.is_v2 is False:
            raise ValueError(
                f"Cannot mix Format v1 block_escape_offsets and v2 offset_local_u16{context}"
            )
        if loaded_weight.ndim != 1:
            raise ValueError(
                f"offset_local_u16 must be 1D{context}, got shape {tuple(loaded_weight.shape)}"
            )
        slot.is_v2 = True
        if slot.pending_raw_ev is not None:
            _validate_escape_values_dtype(slot.pending_raw_ev, 6, context=context)
        slot.pending_raw_loc = loaded_weight
        _maybe_resolve_pending_escapes(
            slot,
            target_device,
            expected_escape_value_bits=6,
        )
        return slot.offset_local_u16

    if suffix == TENSOR_SUFFIX_ESCAPE_VALUES:
        if slot.is_v2 is True:
            eff_exp_bits: int | None = 6
        elif slot.is_v2 is False:
            eff_exp_bits = expected_escape_value_bits
        else:
            eff_exp_bits = None
        _validate_escape_values_dtype(loaded_weight, eff_exp_bits, context=context)
        slot.pending_raw_ev = loaded_weight
        _maybe_resolve_pending_escapes(
            slot,
            target_device,
            expected_escape_value_bits=eff_exp_bits,
        )
        return slot.escape_values

    if suffix == TENSOR_SUFFIX_INPUT_SCALE:
        if loaded_weight.ndim != 1:
            raise ValueError(
                f"input_scale must be 1D{context}, got shape {tuple(loaded_weight.shape)}"
            )
        if isinstance(spec, _KSliceSpec):
            if int(loaded_weight.numel()) != spec.k_total:
                raise ValueError(
                    f"RowParallel input_scale length {int(loaded_weight.numel())} != "
                    f"k_total ({spec.k_total}){context}"
                )
            sliced = loaded_weight[spec.k_start : spec.k_start + spec.k_count]
            eff_k = spec.k_count
        else:
            sliced = loaded_weight
            eff_k = expected_in_features
        slot.input_scale = _validate_and_cast_input_scale(
            sliced,
            expected_k=eff_k,
            target_device=target_device,
            context=context,
        )
        slot.input_scale_loaded = True
        return slot.input_scale

    raise ValueError(f"Unsupported offline BitLoom parameter suffix: {suffix!r}")


def _resolve_slot_targets(
    layer: Any,
    state: OfflineEscapeLoadState,
    shard_id: Any,
) -> list[tuple[str | int, _RowSliceSpec | _KSliceSpec]]:
    """Map `(layer, shard_id)` to one or more `(slot_key, slice_spec)` targets."""
    num_kb = (
        (state.in_features + state.k_group - 1) // state.k_group
        if (state.out_features > 0 and state.in_features > 0)
        else 0
    )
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
                        f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused "
                        f"(shard_id=None) and split Q/K/V shards"
                    )
                state.expected_slots = ("__prefused__",)
                return [
                    (
                        "__prefused__",
                        _RowSliceSpec(0, full_qkv, num_kb, k_group=state.k_group, n_total=full_qkv),
                    )
                ]
            if "__prefused__" in state.slots:
                raise ValueError(
                    f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused (shard_id=None) "
                    f"and split Q/K/V shards"
                )
            return [
                (
                    "q",
                    _RowSliceSpec(
                        eff_tp_rank * q_part,
                        q_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=full_qkv,
                    ),
                ),
                (
                    "k",
                    _RowSliceSpec(
                        q_total + kv_rank * k_part,
                        k_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=full_qkv,
                    ),
                ),
                (
                    "v",
                    _RowSliceSpec(
                        q_total + k_total + kv_rank * v_part,
                        v_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=full_qkv,
                    ),
                ),
            ]

        if "__prefused__" in state.slots:
            raise ValueError(
                f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused (shard_id=None) "
                f"and split Q/K/V shards"
            )
        norm_qkv = {0: "q", 1: "k", 2: "v", "q": "q", "k": "k", "v": "v"}.get(shard_id)
        if norm_qkv == "q":
            return [
                (
                    "q",
                    _RowSliceSpec(
                        eff_tp_rank * q_part,
                        q_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=q_total,
                    ),
                )
            ]
        if norm_qkv == "k":
            return [
                (
                    "k",
                    _RowSliceSpec(
                        kv_rank * k_part,
                        k_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=k_total,
                    ),
                )
            ]
        if norm_qkv == "v":
            return [
                (
                    "v",
                    _RowSliceSpec(
                        kv_rank * v_part,
                        v_part,
                        num_kb,
                        k_group=state.k_group,
                        n_total=v_total,
                    ),
                )
            ]
        raise ValueError(f"Invalid QKVParallelLinear shard_id {shard_id!r} for {state.prefix!r}")

    if state.mode == "merged_col":
        output_sizes = [int(s) for s in layer.output_sizes]
        replicated = disable_tp or (state.out_features == sum(output_sizes))
        eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
        eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))

        if isinstance(shard_id, int):
            if "__prefused__" in state.slots:
                raise ValueError(
                    f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused "
                    f"(shard_id=None) and individual shards"
                )
            if not (0 <= shard_id < len(output_sizes)):
                raise ValueError(
                    f"MergedColumnParallelLinear shard_id {shard_id} out of range "
                    f"[0, {len(output_sizes)}) for {state.prefix!r}"
                )
            full_s = output_sizes[shard_id]
            part_s = full_s // eff_tp_size
            return [
                (
                    shard_id,
                    _RowSliceSpec(
                        eff_tp_rank * part_s,
                        part_s,
                        num_kb,
                        k_group=state.k_group,
                        n_total=full_s,
                    ),
                )
            ]

        if shard_id is None or isinstance(shard_id, tuple):
            if shard_id is None:
                total_merged = sum(output_sizes)
                if eff_tp_size == 1 and total_merged == state.out_features:
                    if any(k in state.slots for k in range(len(output_sizes))):
                        raise ValueError(
                            f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused "
                            f"(shard_id=None) and individual shards"
                        )
                    state.expected_slots = ("__prefused__",)
                    return [
                        (
                            "__prefused__",
                            _RowSliceSpec(
                                0,
                                total_merged,
                                num_kb,
                                k_group=state.k_group,
                                n_total=total_merged,
                            ),
                        )
                    ]
                if "__prefused__" in state.slots:
                    raise ValueError(
                        f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused "
                        f"(shard_id=None) and individual shards"
                    )
            elif "__prefused__" in state.slots:
                raise ValueError(
                    f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused "
                    f"(shard_id=None) and tuple shards"
                )

            sub_ids = (
                tuple(range(len(output_sizes)))
                if shard_id is None
                else tuple(int(i) for i in shard_id)
            )
            for idx in sub_ids:
                if not (0 <= idx < len(output_sizes)):
                    raise ValueError(
                        f"MergedColumnParallelLinear tuple shard index {idx} out of range "
                        f"[0, {len(output_sizes)}) for {state.prefix!r}"
                    )
            group_total = sum(output_sizes[idx] for idx in sub_ids)
            targets: list[tuple[str | int, _RowSliceSpec | _KSliceSpec]] = []
            offset = 0
            for idx in sub_ids:
                full_s = output_sizes[idx]
                part_s = full_s // eff_tp_size
                targets.append(
                    (
                        idx,
                        _RowSliceSpec(
                            offset + eff_tp_rank * part_s,
                            part_s,
                            num_kb,
                            k_group=state.k_group,
                            n_total=group_total,
                        ),
                    )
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
            return [
                (
                    "__single__",
                    _RowSliceSpec(
                        0,
                        state.out_features,
                        num_kb,
                        k_group=state.k_group,
                        n_total=state.out_features,
                    ),
                )
            ]
        k_start = eff_tp_rank * state.in_features
        return [
            (
                "__single__",
                _KSliceSpec(
                    k_start=k_start,
                    k_count=state.in_features,
                    k_total=state.input_size_total,
                    k_group=state.k_group,
                    out_features=state.out_features,
                ),
            )
        ]

    # Mode "col": ReplicatedLinear or regular ColumnParallelLinear
    replicated = disable_tp or (state.out_features == state.output_size_total)
    eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
    eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))
    n_start = eff_tp_rank * state.out_features
    expected_n_total = state.out_features if eff_tp_size == 1 else state.output_size_total
    return [
        (
            "__single__",
            _RowSliceSpec(
                n_start,
                state.out_features,
                num_kb,
                k_group=state.k_group,
                n_total=expected_n_total,
            ),
        )
    ]


def register_offline_escape_parameters(
    layer: Any,
    *,
    prefix: str,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    k_group: int,
    logical_bits: int,
    extra_weight_attrs: dict[str, Any],
    escape_value_bits: int = 8,
) -> OfflineEscapeLoadState:
    """Register `nn.Parameter` slots + custom `weight_loader` hooks for offline `escape_int6/7`."""
    import torch

    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(
            f"escape_value_bits must be one of {VALID_ESCAPE_VALUE_BITS}, got {escape_value_bits}"
        )

    out_features = int(sum(output_partition_sizes))
    in_features = int(input_size_per_partition)
    words_per_block = k_group // 8
    num_k_blocks = (in_features + k_group - 1) // k_group if (out_features and in_features) else 0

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

    # Zero-byte typed placeholders inherit the active `with target_device:` context in vLLM
    # without allocating duplicate full-partition VRAM prior to TP slicing.
    ev_dtype = torch.uint8 if escape_value_bits == 6 else torch.int8
    placeholders: dict[str, torch.Tensor] = {
        TENSOR_SUFFIX_MAIN_PLANE: torch.empty(
            (0, num_k_blocks, words_per_block), dtype=torch.uint32
        ),
        TENSOR_SUFFIX_ESCAPE_VALUES: torch.empty((0,), dtype=ev_dtype),
        TENSOR_SUFFIX_BLOCK_OFFSETS: torch.zeros((1,), dtype=torch.uint32),
        TENSOR_SUFFIX_OFFSET_PAGE_BASES: torch.zeros((1,), dtype=torch.uint32),
        TENSOR_SUFFIX_OFFSET_LOCAL_U16: torch.zeros((1,), dtype=torch.uint16),
        TENSOR_SUFFIX_ROW_SCALE: torch.empty((0,), dtype=torch.float32),
        TENSOR_SUFFIX_INPUT_SCALE: torch.empty((0,), dtype=torch.bfloat16),
    }

    target_device = placeholders[TENSOR_SUFFIX_MAIN_PLANE].device
    state = OfflineEscapeLoadState(
        mode=mode,
        prefix=prefix,
        in_features=in_features,
        out_features=out_features,
        input_size_total=int(input_size),
        output_size_total=int(output_size),
        k_group=k_group,
        logical_bits=logical_bits,
        expected_slots=expected_slots,
        target_device=target_device,
        escape_value_bits=int(escape_value_bits),
    )
    layer._bitloom_offline_state = state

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
            state.target_device = eff_device
            targets = _resolve_slot_targets(layer, state, eff_shard_id)
            last_sliced: torch.Tensor | None = None
            for slot_key, slice_spec in targets:
                slot = state.slots.get(slot_key)
                if slot is None:
                    slot = _SlotStaging(spec=slice_spec)
                    state.slots[slot_key] = slot
                elif slot.spec != slice_spec:
                    raise ValueError(
                        f"Layer {state.prefix!r} shard {slot_key!r} received conflicting slice "
                        f"specs ({slot.spec} vs {slice_spec}); cannot mix pre-fused and split "
                        f"shards"
                    )
                last_sliced = _ingest_tensor_into_slot(
                    slot,
                    suffix,
                    loaded_weight,
                    eff_device,
                    expected_in_features=state.in_features,
                    expected_escape_value_bits=state.escape_value_bits,
                    context=f" in layer {state.prefix!r} shard {slot_key!r}",
                )

            if len(state.expected_slots) == 1 and last_sliced is not None:
                param.data = last_sliced

        return _weight_loader

    for suffix, init_tensor in placeholders.items():
        param = torch.nn.Parameter(init_tensor, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(suffix)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(suffix, param)
        else:
            setattr(layer, suffix, param)

    return state


def cleanup_offline_escape_parameters(layer: Any) -> None:
    """Remove temporary offline `nn.Parameter` slots and staging state after buffer attachment."""
    import torch  # noqa: PLC0415

    params = getattr(layer, "_parameters", None)
    for suffix in ALL_OFFLINE_PARAM_SUFFIXES:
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
    state: OfflineEscapeLoadState | None = getattr(layer, "_bitloom_offline_state", None)
    if state is not None:
        for slot in state.slots.values():
            slot.main_plane = None
            slot.escape_values = None
            slot.block_escape_offsets = None
            slot.offset_page_bases = None
            slot.offset_local_u16 = None
            slot.row_scale = None
            slot.input_scale = None
        state.slots.clear()
        delattr(layer, "_bitloom_offline_state")


def finalize_offline_escape_weights(
    layer: Any,
    *,
    allow_multi_shard: bool = False,
) -> tuple[
    EscapeInt6GpuWeight | EscapeInt7V2GpuWeight | MultiShardEscapeWeights,
    torch.Tensor | None,
]:
    """Assemble staged offline shards into a contiguous v1 or v2 GPU weight + optional scale."""
    import torch

    state: OfflineEscapeLoadState | None = getattr(layer, "_bitloom_offline_state", None)
    if state is None:
        raise RuntimeError(f"Layer {getattr(layer, 'bitloom_prefix', '')!r} has no offline state")

    missing_slots = [s for s in state.expected_slots if s not in state.slots]
    if missing_slots:
        raise RuntimeError(
            f"Layer {state.prefix!r} (mode={state.mode}) missing expected weight shards: "
            f"{missing_slots} (loaded: {list(state.slots.keys())})"
        )

    slot_v2_flags: list[bool] = []
    for slot_key in state.expected_slots:
        s = state.slots[slot_key]
        is_v2_s = bool(
            s.is_v2 is True
            or s.offset_page_bases is not None
            or s.offset_local_u16 is not None
            or s.pending_raw_pb is not None
            or s.pending_raw_loc is not None
        )
        slot_v2_flags.append(is_v2_s)
    if len(set(slot_v2_flags)) > 1:
        raise ValueError(
            f"Fused layer {state.prefix!r} received mixed Format v1 and Format v2 shards"
        )
    is_v2_layer = slot_v2_flags[0] if slot_v2_flags else False

    ordered_slots: list[_SlotStaging] = []
    for slot_key in state.expected_slots:
        slot = state.slots[slot_key]
        spec = slot.spec
        if isinstance(spec, _KSliceSpec) and not spec.is_block_aligned:
            if is_v2_layer:
                if (
                    slot.unaligned_raw_mp is None
                    or slot.unaligned_raw_rs is None
                    or slot.pending_raw_pb is None
                    or slot.pending_raw_loc is None
                    or slot.pending_raw_ev is None
                ):
                    raise RuntimeError(
                        f"Incomplete unaligned v2 RowParallel tensors for layer {state.prefix!r}"
                    )
                kb_total_unaligned = (
                    (spec.k_total + state.k_group - 1) // state.k_group
                    if (spec.out_features > 0 and spec.k_total > 0)
                    else 0
                )
                _validate_v2_offsets_and_escape_stream(
                    slot.pending_raw_pb,
                    slot.pending_raw_loc,
                    slot.pending_raw_ev,
                    num_k_blocks=kb_total_unaligned,
                    n_total=spec.out_features,
                    context=f" in unaligned v2 RowParallel layer {state.prefix!r}",
                )
                dev = state.target_device
                rs_dev = slot.unaligned_raw_rs.to(device=dev, dtype=torch.float32).contiguous()
                full_v2 = EscapeInt7V2GpuWeight(
                    main_plane=slot.unaligned_raw_mp.to(device=dev).contiguous(),
                    escape_values=slot.pending_raw_ev.to(
                        device=dev, dtype=torch.uint8
                    ).contiguous(),
                    offset_page_bases=slot.pending_raw_pb.to(
                        device=dev, dtype=torch.uint32
                    ).contiguous(),
                    offset_local_u16=slot.pending_raw_loc.to(
                        device=dev, dtype=torch.uint16
                    ).contiguous(),
                    row_scale=rs_dev,
                    out_features=spec.out_features,
                    in_features=spec.k_total,
                    k_group=state.k_group,
                )
                q_full = unpack_escape_int7_v2_from_gpu(full_v2, dequantize=False)
                del full_v2
                q_part = q_full[:, spec.k_start : spec.k_start + spec.k_count].contiguous()
                del q_full
                repacked_v2 = pack_escape_int7_v2_for_gpu(
                    q_part, rs_dev, k_group=state.k_group, device=dev
                )
                slot.main_plane = repacked_v2.main_plane
                slot.escape_values = repacked_v2.escape_values
                slot.offset_page_bases = repacked_v2.offset_page_bases
                slot.offset_local_u16 = repacked_v2.offset_local_u16
                slot.row_scale = repacked_v2.row_scale
                slot.unaligned_raw_mp = None
                slot.unaligned_raw_rs = None
                slot.pending_raw_pb = None
                slot.pending_raw_loc = None
                slot.pending_raw_ev = None
            else:
                if (
                    slot.unaligned_raw_mp is None
                    or slot.unaligned_raw_rs is None
                    or slot.pending_raw_bo is None
                    or slot.pending_raw_ev is None
                ):
                    raise RuntimeError(
                        f"Incomplete unaligned RowParallel tensors for layer {state.prefix!r}"
                    )
                kb_total_unaligned = (
                    (spec.k_total + state.k_group - 1) // state.k_group
                    if (spec.out_features > 0 and spec.k_total > 0)
                    else 0
                )
                _, is_esc6_raw, _ = _validate_block_offsets_and_escape_stream(
                    slot.pending_raw_bo,
                    slot.pending_raw_ev,
                    num_k_blocks=kb_total_unaligned,
                    k_group=state.k_group,
                    n_total=spec.out_features,
                    expected_escape_value_bits=state.escape_value_bits,
                    context=f" in unaligned RowParallel layer {state.prefix!r}",
                )
                ev_bits = 6 if is_esc6_raw else 8
                dev = state.target_device
                rs_dev = slot.unaligned_raw_rs.to(device=dev, dtype=torch.float32).contiguous()
                full_packed = EscapeInt6GpuWeight(
                    main_plane=slot.unaligned_raw_mp.to(device=dev).contiguous(),
                    escape_values=slot.pending_raw_ev.to(
                        device=dev, dtype=(torch.uint8 if is_esc6_raw else torch.int8)
                    ).contiguous(),
                    block_escape_offsets=slot.pending_raw_bo.to(
                        device=dev, dtype=torch.uint32
                    ).contiguous(),
                    row_scale=rs_dev,
                    out_features=spec.out_features,
                    in_features=spec.k_total,
                    logical_bits=state.logical_bits,
                    k_group=state.k_group,
                    escape_value_bits=ev_bits,
                )
                q_full = unpack_escape_int6_from_gpu(full_packed, dequantize=False)
                del full_packed
                q_part = q_full[:, spec.k_start : spec.k_start + spec.k_count].contiguous()
                del q_full
                repacked = pack_escape_int6_for_gpu(
                    q_part,
                    rs_dev,
                    logical_bits=state.logical_bits,
                    k_group=state.k_group,
                    escape_value_bits=ev_bits,
                )
                slot.main_plane = repacked.main_plane
                slot.escape_values = repacked.escape_values
                slot.block_escape_offsets = repacked.block_escape_offsets
                slot.row_scale = repacked.row_scale
                slot.unaligned_raw_mp = None
                slot.unaligned_raw_rs = None
                slot.pending_raw_bo = None
                slot.pending_raw_ev = None

        if is_v2_layer:
            req_pairs = (
                (TENSOR_SUFFIX_MAIN_PLANE, slot.main_plane),
                (TENSOR_SUFFIX_ESCAPE_VALUES, slot.escape_values),
                (TENSOR_SUFFIX_OFFSET_PAGE_BASES, slot.offset_page_bases),
                (TENSOR_SUFFIX_OFFSET_LOCAL_U16, slot.offset_local_u16),
                (TENSOR_SUFFIX_ROW_SCALE, slot.row_scale),
            )
        else:
            req_pairs = (
                (TENSOR_SUFFIX_MAIN_PLANE, slot.main_plane),
                (TENSOR_SUFFIX_ESCAPE_VALUES, slot.escape_values),
                (TENSOR_SUFFIX_BLOCK_OFFSETS, slot.block_escape_offsets),
                (TENSOR_SUFFIX_ROW_SCALE, slot.row_scale),
            )
        missing_fields = [name for name, val in req_pairs if val is None]
        if missing_fields:
            raise RuntimeError(
                f"Layer {state.prefix!r} shard {slot_key!r} missing required BitLoom tensors: "
                f"{missing_fields}"
            )
        ordered_slots.append(slot)

    # Validate optional shared input_scale across shards (exact BF16 equality, >0, finite).
    # When `allow_multi_shard=True` and fused projections (e.g. Hyper-Connection QKV/QKVZ/BA/GateUp)
    # carry distinct per-shard SINQ scales, preserve each shard bit-exactly instead of raising.
    has_scale_flags = [
        bool(s.input_scale_loaded or s.input_scale is not None) for s in ordered_slots
    ]
    resolved_input_scale: torch.Tensor | None = None
    needs_multi_shard = False
    per_slot_scales: list[torch.Tensor | None] = [None] * len(ordered_slots)
    target_dev_final = ordered_slots[0].main_plane.device
    if any(has_scale_flags):
        if not all(has_scale_flags) or any(s.input_scale is None for s in ordered_slots):
            if not allow_multi_shard:
                num_present = sum(1 for f in has_scale_flags if f)
                raise ValueError(
                    f"Fused layer {state.prefix!r} received inconsistent input_scale presence "
                    f"across shards ({num_present}/{len(ordered_slots)} shards had input_scale)"
                )
            needs_multi_shard = True
            for idx, (slot_key, s) in enumerate(
                zip(state.expected_slots, ordered_slots, strict=True)
            ):
                if s.input_scale is not None:
                    sc_bf16 = _validate_and_cast_input_scale(
                        s.input_scale,
                        expected_k=state.in_features,
                        target_device=target_dev_final,
                        context=f" in layer {state.prefix!r} shard {slot_key!r}",
                    )
                    if not bool(torch.equal(sc_bf16, torch.ones_like(sc_bf16))):
                        per_slot_scales[idx] = sc_bf16
        else:
            validated_scales = [
                _validate_and_cast_input_scale(
                    s.input_scale,
                    expected_k=state.in_features,
                    target_device=target_dev_final,
                    context=f" in layer {state.prefix!r} shard {slot_key!r}",
                )
                for slot_key, s in zip(state.expected_slots, ordered_slots, strict=True)
            ]
            ref_bf16 = validated_scales[0]
            all_equal = all(bool(torch.equal(other, ref_bf16)) for other in validated_scales[1:])
            if not all_equal:
                if not allow_multi_shard:
                    raise ValueError(
                        f"Fused layer {state.prefix!r} shards have incompatible BF16 input_scale "
                        f"vectors; fused projections must either absorb SINQ upstream or share an "
                        f"exact BF16 input_scale"
                    )
                needs_multi_shard = True
                for idx, sc_bf16 in enumerate(validated_scales):
                    if not bool(torch.equal(sc_bf16, torch.ones_like(sc_bf16))):
                        per_slot_scales[idx] = sc_bf16
            elif not bool(torch.equal(ref_bf16, torch.ones_like(ref_bf16))):
                resolved_input_scale = ref_bf16

    if needs_multi_shard:
        shard_items: list[tuple[EscapeInt6GpuWeight | EscapeInt7V2GpuWeight, Any | None]] = []
        total_out = 0
        for slot_key, s, sc_opt in zip(
            state.expected_slots, ordered_slots, per_slot_scales, strict=True
        ):
            mp_s = s.main_plane.contiguous()
            rs_s = s.row_scale.contiguous()
            n_s = int(mp_s.shape[0])
            total_out += n_s
            if is_v2_layer:
                _validate_v2_offsets_and_escape_stream(
                    s.offset_page_bases,
                    s.offset_local_u16,
                    s.escape_values,
                    num_k_blocks=int(mp_s.shape[1]),
                    n_total=n_s,
                    context=f" in multi-shard v2 layer {state.prefix!r} shard {slot_key!r}",
                )
                packed_s: EscapeInt6GpuWeight | EscapeInt7V2GpuWeight = EscapeInt7V2GpuWeight(
                    main_plane=mp_s,
                    escape_values=s.escape_values.contiguous(),
                    offset_page_bases=s.offset_page_bases.contiguous(),
                    offset_local_u16=s.offset_local_u16.contiguous(),
                    row_scale=rs_s,
                    out_features=n_s,
                    in_features=state.in_features,
                    k_group=state.k_group,
                    input_scale=sc_opt,
                )
            else:
                _validate_escape_values_dtype(
                    s.escape_values,
                    state.escape_value_bits,
                    context=f" in multi-shard layer {state.prefix!r} shard {slot_key!r}",
                )
                packed_s = EscapeInt6GpuWeight(
                    main_plane=mp_s,
                    escape_values=s.escape_values.contiguous(),
                    block_escape_offsets=s.block_escape_offsets.contiguous(),
                    row_scale=rs_s,
                    out_features=n_s,
                    in_features=state.in_features,
                    logical_bits=state.logical_bits,
                    k_group=state.k_group,
                    escape_value_bits=state.escape_value_bits,
                    input_scale=sc_opt,
                )
            shard_items.append((packed_s, sc_opt))
        return (
            MultiShardEscapeWeights(
                shards=tuple(shard_items),
                out_features=total_out,
                in_features=state.in_features,
                k_group=state.k_group,
                is_v2=is_v2_layer,
                logical_bits=7 if is_v2_layer else state.logical_bits,
                escape_value_bits=6 if is_v2_layer else state.escape_value_bits,
            ),
            None,
        )

    if is_v2_layer:
        if len(ordered_slots) == 1:
            only = ordered_slots[0]
            mp = only.main_plane.contiguous()
            ev = only.escape_values.contiguous()
            pb = only.offset_page_bases.contiguous()
            loc = only.offset_local_u16.contiguous()
            rs = only.row_scale.contiguous()
        else:
            mp = torch.cat([s.main_plane for s in ordered_slots], dim=0).contiguous()
            rs = torch.cat([s.row_scale for s in ordered_slots], dim=0).contiguous()
            ev_byte_parts: list[torch.Tensor] = []
            blk_len_parts: list[torch.Tensor] = []
            blk_mode_parts: list[torch.Tensor] = []
            for s in ordered_slots:
                flat_s, modes_s, log_len_s = _validate_v2_offsets_and_escape_stream(
                    s.offset_page_bases,
                    s.offset_local_u16,
                    s.escape_values,
                    num_k_blocks=int(s.main_plane.shape[1]),
                    n_total=int(s.main_plane.shape[0]),
                    context=f" in fused v2 layer {state.prefix!r}",
                )
                blk_len_parts.append(flat_s[1:] - flat_s[:-1])
                blk_mode_parts.append(modes_s)
                if log_len_s > 0:
                    ev_byte_parts.append(s.escape_values[:log_len_s].to(device=mp.device))
            all_lens = torch.cat(blk_len_parts, dim=0)
            all_modes = torch.cat(blk_mode_parts, dim=0)
            pb, loc = _build_v2_offsets_from_counts_torch(all_lens, all_modes, mp.device)
            raw_ev = (
                torch.cat(ev_byte_parts, dim=0)
                if ev_byte_parts
                else torch.empty((0,), dtype=torch.uint8, device=mp.device)
            )
            ev = _pad4_varstream_torch(raw_ev, mp.device)

        packed_v2 = EscapeInt7V2GpuWeight(
            main_plane=mp,
            escape_values=ev,
            offset_page_bases=pb,
            offset_local_u16=loc,
            row_scale=rs,
            out_features=int(mp.shape[0]),
            in_features=state.in_features,
            k_group=state.k_group,
            input_scale=resolved_input_scale,
        )
        return packed_v2, resolved_input_scale

    # Strictly enforce esc6/esc8 consistency across all v1 shards and against OfflineEscapeLoadState
    if state.escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(
            f"Layer {state.prefix!r} has invalid escape_value_bits={state.escape_value_bits}"
        )
    shard_esc_flags: list[bool] = []
    for slot_key, slot in zip(state.expected_slots, ordered_slots, strict=True):
        is_esc6_slot = _validate_escape_values_dtype(
            slot.escape_values,
            state.escape_value_bits,
            context=f" in layer {state.prefix!r} shard {slot_key!r}",
        )
        shard_esc_flags.append(is_esc6_slot)
    if len(set(shard_esc_flags)) > 1:
        raise ValueError(
            f"Fused layer {state.prefix!r} received mixed esc6/esc8 escape_values dtypes across "
            f"shards: {[s.escape_values.dtype for s in ordered_slots]}"
        )

    # Assemble packed core v1 tensors across 1 or N shards
    is_esc6_out = state.escape_value_bits == 6
    if len(ordered_slots) == 1:
        only = ordered_slots[0]
        mp = only.main_plane.contiguous()
        ev = only.escape_values.contiguous()
        bo = only.block_escape_offsets.contiguous()
        rs = only.row_scale.contiguous()
    else:
        mp = torch.cat([s.main_plane for s in ordered_slots], dim=0).contiguous()
        rs = torch.cat([s.row_scale for s in ordered_slots], dim=0).contiguous()
        decoded_ev = [
            _decode_escape_stream(s.block_escape_offsets, s.escape_values)[0] for s in ordered_slots
        ]
        ev = _encode_escape_stream(torch.cat(decoded_ev, dim=0), is_esc6_out, mp.device)
        running_esc = 0
        bo_pieces: list[torch.Tensor] = []
        last_idx = len(ordered_slots) - 1
        for idx, (s, ev_1d) in enumerate(zip(ordered_slots, decoded_ev, strict=True)):
            bo_i64 = s.block_escape_offsets.to(dtype=torch.int64)
            if idx < last_idx:
                bo_pieces.append(bo_i64[:-1] + running_esc)
            else:
                bo_pieces.append(bo_i64 + running_esc)
            running_esc += int(ev_1d.numel())
        bo = torch.cat(bo_pieces, dim=0).to(dtype=torch.uint32).contiguous()

    packed = EscapeInt6GpuWeight(
        main_plane=mp,
        escape_values=ev,
        block_escape_offsets=bo,
        row_scale=rs,
        out_features=int(mp.shape[0]),
        in_features=state.in_features,
        logical_bits=state.logical_bits,
        k_group=state.k_group,
        input_scale=resolved_input_scale,
        escape_value_bits=state.escape_value_bits,
    )
    return packed, resolved_input_scale
