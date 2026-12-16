"""Offline pre-packed `bitmap_bf16` linear weight loader (single, QKV, MergedCol, TP sharding).

Supports 0-ULP lossless `bitmap_bf16` linear checkpoints (such as `--all-bitmap-bf16`
DFlash2 / MTP draft heads) across `ReplicatedLinear`, `ColumnParallelLinear`,
`RowParallelLinear`, `QKVParallelLinear`, and `MergedColumnParallelLinear`, merging
multi-shard projections (`qkv_proj`, `gate_up_proj`) into a single contiguous
`BitmapBf16GpuWeight` so inference executes one fused `bitmap_bf16_gemm` kernel launch
with zero leak of temporary staging tensors.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
)
from bitloom_kernels.bitmap_bf16_cuda import (
    BitmapBf16GpuWeight,
    pack_bitmap_bf16_for_gpu,
    unpack_bitmap_bf16_from_gpu,
)

from bitloom_vllm.compat.vllm_v1 import (
    is_merged_column_parallel_linear,
    is_qkv_parallel_linear,
    is_row_parallel_linear,
    set_weight_attrs,
)

if TYPE_CHECKING:
    import torch

OFFLINE_BITMAP_BF16_PARAM_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
)


@dataclass(frozen=True)
class _BitmapRowSlice:
    n_start: int
    n_count: int
    n_total: int


@dataclass(frozen=True)
class _BitmapKSlice:
    k_start: int
    k_count: int
    k_total: int
    out_features: int


@dataclass
class _BitmapSlotStaging:
    spec: _BitmapRowSlice | _BitmapKSlice
    tensors: dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineBitmapBf16LoadState:
    """Order-independent staging state for offline `bitmap_bf16` linear `weight_loader` calls."""

    mode: str
    prefix: str
    in_features: int
    out_features: int
    input_size_total: int
    output_size_total: int
    k_group: int
    expected_slots: tuple[str | int, ...]
    target_device: Any
    slots: dict[str | int, _BitmapSlotStaging] = field(default_factory=dict)


def _resolve_bitmap_slot_targets(
    layer: Any,
    state: OfflineBitmapBf16LoadState,
    shard_id: Any,
) -> list[tuple[str | int, _BitmapRowSlice | _BitmapKSlice]]:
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
                return [("__prefused__", _BitmapRowSlice(0, full_qkv, full_qkv))]
            if "__prefused__" in state.slots:
                raise ValueError(
                    f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused and split shards"
                )
            return [
                ("q", _BitmapRowSlice(eff_tp_rank * q_part, q_part, full_qkv)),
                ("k", _BitmapRowSlice(q_total + kv_rank * k_part, k_part, full_qkv)),
                ("v", _BitmapRowSlice(q_total + k_total + kv_rank * v_part, v_part, full_qkv)),
            ]

        if "__prefused__" in state.slots:
            raise ValueError(
                f"QKVParallelLinear {state.prefix!r} cannot mix pre-fused and split shards"
            )
        norm_qkv = {0: "q", 1: "k", 2: "v", "q": "q", "k": "k", "v": "v"}.get(shard_id)
        if norm_qkv == "q":
            return [("q", _BitmapRowSlice(eff_tp_rank * q_part, q_part, q_total))]
        if norm_qkv == "k":
            return [("k", _BitmapRowSlice(kv_rank * k_part, k_part, k_total))]
        if norm_qkv == "v":
            return [("v", _BitmapRowSlice(kv_rank * v_part, v_part, v_total))]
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
            return [(shard_id, _BitmapRowSlice(eff_tp_rank * part_s, part_s, full_s))]

        if shard_id is None or isinstance(shard_id, tuple):
            if shard_id is None:
                total_merged = sum(output_sizes)
                if eff_tp_size == 1 and total_merged == state.out_features:
                    if any(k in state.slots for k in range(len(output_sizes))):
                        raise ValueError(
                            f"MergedColumnParallelLinear {state.prefix!r} cannot mix pre-fused"
                        )
                    state.expected_slots = ("__prefused__",)
                    return [("__prefused__", _BitmapRowSlice(0, total_merged, total_merged))]
            sub_ids = (
                tuple(range(len(output_sizes)))
                if shard_id is None
                else tuple(int(i) for i in shard_id)
            )
            group_total = sum(output_sizes[idx] for idx in sub_ids)
            targets: list[tuple[str | int, _BitmapRowSlice | _BitmapKSlice]] = []
            offset = 0
            for idx in sub_ids:
                full_s = output_sizes[idx]
                part_s = full_s // eff_tp_size
                targets.append(
                    (idx, _BitmapRowSlice(offset + eff_tp_rank * part_s, part_s, group_total))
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
            return [("__single__", _BitmapRowSlice(0, state.out_features, state.out_features))]
        return [
            (
                "__single__",
                _BitmapKSlice(
                    k_start=eff_tp_rank * state.in_features,
                    k_count=state.in_features,
                    k_total=state.input_size_total,
                    out_features=state.out_features,
                ),
            )
        ]

    # ColumnParallelLinear / ReplicatedLinear
    replicated = disable_tp or (state.out_features == state.output_size_total)
    eff_tp_size = 1 if replicated else int(getattr(layer, "tp_size", 1))
    eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))
    return [
        (
            "__single__",
            _BitmapRowSlice(
                n_start=eff_tp_rank * state.out_features,
                n_count=state.out_features,
                n_total=state.output_size_total,
            ),
        )
    ]


def _normalize_exp_bitmap(
    bm_raw: torch.Tensor,
    *,
    total_rows: int,
    num_kb: int,
    k_group: int,
    device: Any,
) -> torch.Tensor:
    import torch  # noqa: PLC0415

    bm_u32_words = k_group // 16
    if bm_raw.dtype in (torch.uint32, torch.int32):
        if tuple(bm_raw.shape) != (total_rows, num_kb, bm_u32_words):
            raise ValueError(
                f"uint32 exp_bitmap shape {tuple(bm_raw.shape)} != "
                f"({total_rows}, {num_kb}, {bm_u32_words})"
            )
        return bm_raw.contiguous().view(torch.uint32).to(device=device).contiguous()
    if bm_raw.dtype in (torch.uint16, torch.int16):
        bm_u16_words = k_group // 8
        if tuple(bm_raw.shape) != (total_rows, num_kb, bm_u16_words):
            raise ValueError(
                f"uint16 exp_bitmap shape {tuple(bm_raw.shape)} != "
                f"({total_rows}, {num_kb}, {bm_u16_words})"
            )
        return bm_raw.to(device=device).contiguous().view(torch.uint32)
    raise ValueError(
        f"Unsupported offline bitmap_bf16 exp_bitmap dtype {bm_raw.dtype}; expected uint32/uint16"
    )


def _materialize_bitmap_slot(
    slot: _BitmapSlotStaging,
    state: OfflineBitmapBf16LoadState,
    target_device: Any,
) -> BitmapBf16GpuWeight:
    """Slice one staged `bitmap_bf16` slot (row or K slice) into a `BitmapBf16GpuWeight`."""
    import torch  # noqa: PLC0415

    raw = slot.tensors
    missing = [s for s in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES if s not in raw]
    if missing:
        raise RuntimeError(
            f"Layer {state.prefix!r} missing required offline bitmap_bf16 tensors: {missing}"
        )

    sm_all = raw[TENSOR_SUFFIX_SIGN_MANT]
    bm_all = raw[TENSOR_SUFFIX_EXP_BITMAP]
    ed_all = raw[TENSOR_SUFFIX_EXP_DICT]
    ee_all = raw[TENSOR_SUFFIX_ESCAPE_EXPS]
    bo_all = raw[TENSOR_SUFFIX_BLOCK_OFFSETS]

    if sm_all.ndim != 3:
        raise ValueError(f"sign_mant must be 3D [N, kb, k_group], got {tuple(sm_all.shape)}")
    if bm_all.ndim != 3:
        raise ValueError(f"exp_bitmap must be 3D [N, kb, words], got {tuple(bm_all.shape)}")
    if ed_all.ndim not in (1, 2):
        raise ValueError(f"exp_dict must be 1D [3] or 2D [N, 3], got {tuple(ed_all.shape)}")
    if ee_all.ndim != 1 or bo_all.ndim != 1:
        raise ValueError(
            f"escape_exps {tuple(ee_all.shape)} and block_escape_offsets {tuple(bo_all.shape)} "
            f"must be 1D"
        )

    total_rows = int(sm_all.shape[0])
    num_kb = int(sm_all.shape[1])
    k_group = int(sm_all.shape[2])
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    expected_bo = total_rows * num_kb + 1
    if int(bo_all.numel()) != expected_bo:
        raise ValueError(
            f"Layer {state.prefix!r} block_escape_offsets len "
            f"{int(bo_all.numel())} != {expected_bo}"
        )
    if int(bo_all[0].item()) != 0:
        raise ValueError(
            f"Layer {state.prefix!r} block_escape_offsets[0] must be 0, got {int(bo_all[0].item())}"
        )

    if isinstance(slot.spec, _BitmapRowSlice):
        spec_r = slot.spec
        n0, n_cnt = spec_r.n_start, spec_r.n_count
        if n0 < 0 or (n0 + n_cnt) > total_rows:
            raise ValueError(
                f"Layer {state.prefix!r} row slice [{n0}:{n0 + n_cnt}] exceeds {total_rows} rows"
            )
        sm_sub = sm_all[n0 : n0 + n_cnt].to(device=target_device, dtype=torch.uint8).contiguous()
        bm_sub = _normalize_exp_bitmap(
            bm_all[n0 : n0 + n_cnt],
            total_rows=n_cnt,
            num_kb=num_kb,
            k_group=k_group,
            device=target_device,
        )
        if ed_all.ndim == 2:
            ed_sub = (
                ed_all[n0 : n0 + n_cnt].to(device=target_device, dtype=torch.uint8).contiguous()
            )
        else:
            ed_sub = ed_all.to(device=target_device, dtype=torch.uint8).contiguous()

        blk0 = n0 * num_kb
        blk1 = (n0 + n_cnt) * num_kb
        bo_i64 = bo_all[blk0 : blk1 + 1].to(dtype=torch.int64)
        e0 = int(bo_i64[0].item())
        e1 = int(bo_i64[-1].item())
        if e0 < 0 or e1 < e0 or e1 > int(ee_all.numel()):
            raise ValueError(
                f"Corrupt bitmap_bf16 block_escape_offsets range [{e0}:{e1}] "
                f"for escape_exps len {int(ee_all.numel())}"
            )
        bo_sub = (bo_i64 - e0).to(device=target_device, dtype=torch.uint32).contiguous()
        ee_sub = ee_all[e0:e1].to(device=target_device, dtype=torch.uint8).contiguous()
        return BitmapBf16GpuWeight(
            sign_mant=sm_sub,
            exp_bitmap=bm_sub,
            exp_dict=ed_sub,
            escape_exps=ee_sub,
            block_escape_offsets=bo_sub,
            out_features=n_cnt,
            in_features=state.in_features,
            k_group=k_group,
        )

    # RowParallelLinear K-slice (TP > 1)
    spec_k = slot.spec
    k0, k_cnt = spec_k.k_start, spec_k.k_count
    if (k0 % k_group) == 0 and (k_cnt % k_group) == 0:
        kb0 = k0 // k_group
        kb_cnt = k_cnt // k_group
        kb1 = kb0 + kb_cnt
        if kb0 < 0 or kb1 > num_kb:
            raise ValueError(
                f"Layer {state.prefix!r} K-block slice [{kb0}:{kb1}] exceeds {num_kb} blocks"
            )
        sm_sub = sm_all[:, kb0:kb1, :].to(device=target_device, dtype=torch.uint8).contiguous()
        bm_sub = _normalize_exp_bitmap(
            bm_all[:, kb0:kb1, :],
            total_rows=total_rows,
            num_kb=kb_cnt,
            k_group=k_group,
            device=target_device,
        )
        ed_sub = ed_all.to(device=target_device, dtype=torch.uint8).contiguous()
        bo_cpu = bo_all.detach().cpu().to(dtype=torch.int64)
        bo_start_2d = bo_cpu[:-1].view(total_rows, num_kb)
        bo_end_2d = bo_cpu[1:].view(total_rows, num_kb)
        counts = (bo_end_2d[:, kb0:kb1] - bo_start_2d[:, kb0:kb1]).reshape(-1)
        bo_out = torch.zeros((total_rows * kb_cnt + 1,), dtype=torch.int64)
        bo_out[1:] = torch.cumsum(counts, dim=0)
        ee_cpu = ee_all.detach().cpu().to(dtype=torch.uint8)
        row_starts = bo_start_2d[:, kb0].tolist()
        row_ends = bo_end_2d[:, kb1 - 1].tolist()
        ee_chunks = [ee_cpu[s:e] for s, e in zip(row_starts, row_ends, strict=True) if e > s]
        ee_sub = (
            torch.cat(ee_chunks, dim=0).to(device=target_device, dtype=torch.uint8).contiguous()
            if ee_chunks
            else torch.empty((0,), dtype=torch.uint8, device=target_device)
        )
        return BitmapBf16GpuWeight(
            sign_mant=sm_sub,
            exp_bitmap=bm_sub,
            exp_dict=ed_sub,
            escape_exps=ee_sub,
            block_escape_offsets=bo_out.to(device=target_device, dtype=torch.uint32).contiguous(),
            out_features=total_rows,
            in_features=k_cnt,
            k_group=k_group,
        )

    # Unaligned K-slice fallback: 0-ULP unpack -> slice -> repack
    full_bm = BitmapBf16GpuWeight(
        sign_mant=sm_all.to(device=target_device, dtype=torch.uint8).contiguous(),
        exp_bitmap=_normalize_exp_bitmap(
            bm_all, total_rows=total_rows, num_kb=num_kb, k_group=k_group, device=target_device
        ),
        exp_dict=ed_all.to(device=target_device, dtype=torch.uint8).contiguous(),
        escape_exps=ee_all.to(device=target_device, dtype=torch.uint8).contiguous(),
        block_escape_offsets=bo_all.to(device=target_device, dtype=torch.uint32).contiguous(),
        out_features=total_rows,
        in_features=spec_k.k_total,
        k_group=k_group,
    )
    w_bf16 = unpack_bitmap_bf16_from_gpu(full_bm)
    return pack_bitmap_bf16_for_gpu(
        w_bf16[:, k0 : k0 + k_cnt].contiguous(),
        k_group=k_group,
        per_row_dict=(ed_all.ndim == 2),
    )


def register_offline_bitmap_bf16_parameters(
    layer: Any,
    *,
    prefix: str,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    k_group: int,
    extra_weight_attrs: dict[str, Any],
) -> OfflineBitmapBf16LoadState:
    """Register zero-byte `nn.Parameter` placeholders + `weight_loader` hooks for `bitmap_bf16`."""
    import torch  # noqa: PLC0415

    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"bitmap_bf16 k_group must be in {VALID_K_GROUPS}, got {k_group}")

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

    placeholders: dict[str, torch.Tensor] = {
        TENSOR_SUFFIX_SIGN_MANT: torch.empty((0, 0, k_group), dtype=torch.uint8),
        TENSOR_SUFFIX_EXP_BITMAP: torch.empty((0, 0, k_group // 16), dtype=torch.uint32),
        TENSOR_SUFFIX_EXP_DICT: torch.empty((0, 3), dtype=torch.uint8),
        TENSOR_SUFFIX_ESCAPE_EXPS: torch.empty((0,), dtype=torch.uint8),
        TENSOR_SUFFIX_BLOCK_OFFSETS: torch.empty((0,), dtype=torch.uint32),
    }

    target_device = placeholders[TENSOR_SUFFIX_SIGN_MANT].device
    state = OfflineBitmapBf16LoadState(
        mode=mode,
        prefix=prefix,
        in_features=in_features,
        out_features=out_features,
        input_size_total=int(input_size),
        output_size_total=int(output_size),
        k_group=int(k_group),
        expected_slots=expected_slots,
        target_device=target_device,
    )
    layer._bitloom_bitmap_bf16_offline_state = state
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
            targets = _resolve_bitmap_slot_targets(layer, state, eff_shard_id)
            for slot_key, slice_spec in targets:
                slot = state.slots.get(slot_key)
                if slot is None:
                    slot = _BitmapSlotStaging(spec=slice_spec)
                    state.slots[slot_key] = slot
                elif slot.spec != slice_spec:
                    raise ValueError(
                        f"Layer {state.prefix!r} shard {slot_key!r} received conflicting specs"
                    )
                # Keep staged tensors on CPU until finalize slices/merges them to target_device.
                slot.tensors[suffix] = loaded_weight.detach()

        return _weight_loader

    for suffix, init_t in placeholders.items():
        param = torch.nn.Parameter(init_t, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(suffix)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(suffix, param)
        else:
            setattr(layer, suffix, param)

    return state


def cleanup_offline_bitmap_bf16_parameters(layer: Any) -> None:
    """Remove temporary offline `bitmap_bf16` placeholders and break closure/staging references."""
    import torch  # noqa: PLC0415

    params = getattr(layer, "_parameters", None)
    for suffix in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES:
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
    state: OfflineBitmapBf16LoadState | None = getattr(
        layer, "_bitloom_bitmap_bf16_offline_state", None
    )
    if state is not None:
        for slot in state.slots.values():
            slot.tensors.clear()
        state.slots.clear()
        delattr(layer, "_bitloom_bitmap_bf16_offline_state")


def finalize_offline_bitmap_bf16_weights(layer: Any) -> BitmapBf16GpuWeight:
    """Finalize staged offline `bitmap_bf16` shards into one contiguous `BitmapBf16GpuWeight`."""
    import torch  # noqa: PLC0415

    state: OfflineBitmapBf16LoadState | None = getattr(
        layer, "_bitloom_bitmap_bf16_offline_state", None
    )
    if state is None:
        raise RuntimeError(
            f"Layer {getattr(layer, 'bitloom_prefix', '')!r} has no bitmap_bf16 offline state"
        )

    missing = [k for k in state.expected_slots if k not in state.slots]
    if missing:
        raise RuntimeError(f"Layer {state.prefix!r} missing offline bitmap_bf16 shards: {missing}")

    dev = state.target_device
    parts: list[BitmapBf16GpuWeight] = [
        _materialize_bitmap_slot(state.slots[key], state, dev) for key in state.expected_slots
    ]

    if len(parts) == 1:
        return parts[0]

    k_groups = {p.k_group for p in parts}
    in_dims = {p.in_features for p in parts}
    if len(k_groups) != 1 or len(in_dims) != 1:
        raise ValueError(
            f"Layer {state.prefix!r} fused bitmap_bf16 shards have mismatched k_group/in_features"
        )
    eff_k_group = next(iter(k_groups))
    eff_in_features = next(iter(in_dims))

    sm_cat = torch.cat([p.sign_mant for p in parts], dim=0).contiguous()
    bm_cat = torch.cat([p.exp_bitmap for p in parts], dim=0).contiguous()
    ed_parts = [
        p.exp_dict
        if p.exp_dict.ndim == 2
        else p.exp_dict.unsqueeze(0).expand(p.out_features, 3).contiguous()
        for p in parts
    ]
    ed_cat = torch.cat(ed_parts, dim=0).contiguous()
    ee_cat = torch.cat([p.escape_exps for p in parts], dim=0).contiguous()

    bo_parts: list[torch.Tensor] = []
    cursor = 0
    for p in parts:
        bo_i64 = p.block_escape_offsets.to(dtype=torch.int64)
        bo_parts.append(bo_i64[:-1] + cursor)
        cursor += int(p.escape_exps.numel())
    bo_parts.append(torch.tensor([cursor], dtype=torch.int64, device=dev))
    bo_cat = torch.cat(bo_parts, dim=0).to(device=dev, dtype=torch.uint32).contiguous()

    return BitmapBf16GpuWeight(
        sign_mant=sm_cat,
        exp_bitmap=bm_cat,
        exp_dict=ed_cat,
        escape_exps=ee_cat,
        block_escape_offsets=bo_cat,
        out_features=int(sm_cat.shape[0]),
        in_features=eff_in_features,
        k_group=eff_k_group,
    )


__all__ = [
    "OFFLINE_BITMAP_BF16_PARAM_SUFFIXES",
    "OfflineBitmapBf16LoadState",
    "cleanup_offline_bitmap_bf16_parameters",
    "finalize_offline_bitmap_bf16_weights",
    "register_offline_bitmap_bf16_parameters",
]
