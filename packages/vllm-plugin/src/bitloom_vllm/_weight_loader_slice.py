"""Offline escape stream validation, TP/K slicing helpers, and staging dataclasses."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bitloom_core.bitpack import VALID_ESCAPE_VALUE_BITS, expected_esc6_bytes
from bitloom_core.format_v2 import (
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_MODE_SHIFT,
    ESCAPE_V2_PAGE_BLOCKS,
    UINT32_MAX,
    padded_varstream_byte_len,
)
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALES,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    _pack_codes_6bit_torch,
    _unpack_codes_6bit_torch,
)

if TYPE_CHECKING:
    import torch


def _facade_attr(name: str, fallback: Any) -> Any:
    mod = sys.modules.get("bitloom_vllm.weight_loader")
    return getattr(mod, name, fallback) if mod is not None else fallback


OFFLINE_PARAM_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_INPUT_SCALE,
)
OFFLINE_V2_EXTRA_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
)
ALL_OFFLINE_PARAM_SUFFIXES: tuple[str, ...] = (
    *OFFLINE_PARAM_SUFFIXES,
    *OFFLINE_V2_EXTRA_SUFFIXES,
)
OFFLINE_QAT_MXFP4_PARAM_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_UE8M0_SCALES,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
)


@dataclass(frozen=True)
class _RowSliceSpec:
    """N-dimension slice `[n_start : n_start + n_count]` over `num_k_blocks` K-blocks."""

    n_start: int
    n_count: int
    num_k_blocks: int
    k_group: int = 256
    n_total: int | None = None


@dataclass(frozen=True)
class _KSliceSpec:
    """K-dim slice `[k_start : k_start + k_count]` out of `k_total` for `RowParallelLinear`."""

    k_start: int
    k_count: int
    k_total: int
    k_group: int
    out_features: int

    @property
    def is_block_aligned(self) -> bool:
        k_end = self.k_start + self.k_count
        return (self.k_start % self.k_group == 0) and (
            (self.k_count % self.k_group == 0) or (k_end == self.k_total)
        )


@dataclass
class _SlotStaging:
    """Order-independent staging slot for a single logical shard of an `escape_int6/7` layer."""

    spec: _RowSliceSpec | _KSliceSpec
    main_plane: Any | None = None
    escape_values: Any | None = None
    block_escape_offsets: Any | None = None
    offset_page_bases: Any | None = None
    offset_local_u16: Any | None = None
    row_scale: Any | None = None
    input_scale: Any | None = None
    input_scale_loaded: bool = False
    is_v2: bool | None = None
    pending_raw_bo: Any | None = None
    pending_raw_pb: Any | None = None
    pending_raw_loc: Any | None = None
    pending_raw_ev: Any | None = None
    unaligned_raw_mp: Any | None = None
    unaligned_raw_rs: Any | None = None


@dataclass
class OfflineEscapeLoadState:
    """Per-layer state tracking incoming `weight_loader` shards prior to post-load assembly."""

    mode: str  # "col" | "qkv" | "merged_col" | "row"
    prefix: str
    in_features: int
    out_features: int
    input_size_total: int
    output_size_total: int
    k_group: int
    logical_bits: int
    expected_slots: tuple[str | int, ...]
    target_device: Any
    escape_value_bits: int = 8
    slots: dict[str | int, _SlotStaging] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
            raise ValueError(
                f"escape_value_bits must be one of {VALID_ESCAPE_VALUE_BITS}, "
                f"got {self.escape_value_bits}"
            )


def _validate_escape_values_dtype(
    ev_raw: torch.Tensor,
    expected_escape_value_bits: int | None = None,
    *,
    context: str = "",
) -> bool:
    """Validate `escape_values` is 1D `uint8` (`esc6`) or `int8` (`esc8`) matching expected bits."""
    import torch

    if ev_raw.ndim != 1:
        raise ValueError(f"escape_values must be 1D{context}, got shape {tuple(ev_raw.shape)}")
    if ev_raw.dtype == torch.uint8:
        actual_bits = 6
    elif ev_raw.dtype == torch.int8:
        actual_bits = 8
    else:
        raise ValueError(
            f"escape_values must have dtype uint8 (esc6) or int8 (esc8){context}, "
            f"got {ev_raw.dtype}"
        )
    if expected_escape_value_bits is not None:
        if expected_escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
            raise ValueError(
                f"escape_value_bits must be one of {VALID_ESCAPE_VALUE_BITS}, "
                f"got {expected_escape_value_bits}"
            )
        if actual_bits != expected_escape_value_bits:
            exp_dtype = "uint8" if expected_escape_value_bits == 6 else "int8"
            raise ValueError(
                f"escape_values dtype {ev_raw.dtype} (esc{actual_bits}) mismatches expected "
                f"escape_value_bits={expected_escape_value_bits} ({exp_dtype}){context}"
            )
    return actual_bits == 6


def _validate_block_offsets_and_escape_stream(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    *,
    num_k_blocks: int,
    k_group: int,
    n_total: int | None = None,
    min_required_blocks: int = 0,
    expected_escape_value_bits: int | None = None,
    context: str = "",
) -> tuple[torch.Tensor, bool, int]:
    """Centralized validator for `block_escape_offsets` monotonicity/step/length and `ev_raw`."""
    import torch

    is_esc6 = _validate_escape_values_dtype(ev_raw, expected_escape_value_bits, context=context)
    if bo_raw.ndim != 1:
        raise ValueError(
            f"block_escape_offsets must be 1D{context}, got shape {tuple(bo_raw.shape)}"
        )
    if bo_raw.is_floating_point() or bo_raw.dtype == torch.bool:
        raise ValueError(
            f"block_escape_offsets must be an integer tensor{context}, got {bo_raw.dtype}"
        )
    bo_len = int(bo_raw.numel())
    if bo_len < 1:
        raise ValueError(f"block_escape_offsets must be non-empty{context}")

    if n_total is not None:
        if n_total < 0 or num_k_blocks < 0:
            raise ValueError(
                f"Invalid block geometry n_total={n_total}, num_k_blocks={num_k_blocks}{context}"
            )
        expected_len = (n_total * num_k_blocks + 1) if (n_total > 0 and num_k_blocks > 0) else 1
        if bo_len != expected_len:
            raise ValueError(
                f"block_escape_offsets length {bo_len} != N * ceil(K / k_group) + 1 "
                f"({expected_len}){context}"
            )
    elif num_k_blocks > 0:
        if bo_len < min_required_blocks + 1:
            raise ValueError(
                f"block_escape_offsets length {bo_len} too small for required blocks "
                f"{min_required_blocks + 1}{context}"
            )
        if (bo_len - 1) % num_k_blocks != 0:
            raise ValueError(
                f"block_escape_offsets length {bo_len} is not of form N * kb + 1 "
                f"for kb={num_k_blocks}{context}"
            )

    bo_i64 = bo_raw.to(dtype=torch.int64)
    first_off = int(bo_i64[0].item())
    if first_off != 0:
        raise ValueError(f"block_escape_offsets[0] must be 0{context}, got {first_off}")

    if bo_len > 1:
        diffs = bo_i64[1:] - bo_i64[:-1]
        min_step = int(diffs.min().item())
        max_step = int(diffs.max().item())
        if min_step < 0 or max_step > k_group:
            raise ValueError(
                f"Corrupt or non-monotonic block_escape_offsets step range "
                f"[{min_step}, {max_step}]{context}; expected 0 <= bo[i+1] - bo[i] <= {k_group}"
            )

    total_esc = int(bo_i64[-1].item())
    expected_ev_len = expected_esc6_bytes(total_esc) if is_esc6 else total_esc
    if int(ev_raw.numel()) != expected_ev_len:
        raise ValueError(
            f"escape_values length {int(ev_raw.numel())} != expected {expected_ev_len} "
            f"for total_escapes={total_esc} (esc{6 if is_esc6 else 8}){context}"
        )
    return bo_i64, is_esc6, total_esc


def _passthrough_bo_ev(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    *,
    is_esc6: bool,
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-unpack `TP=1` / full-range fast path reusing raw `block_offsets` and `escape_values`."""
    import torch

    eff_dev = torch.device(target_device) if target_device is not None else bo_raw.device
    ev_dtype = torch.uint8 if is_esc6 else torch.int8
    bo_out = (
        bo_raw
        if (bo_raw.device == eff_dev and bo_raw.dtype == torch.uint32 and bo_raw.is_contiguous())
        else bo_raw.to(device=eff_dev, dtype=torch.uint32).contiguous()
    )
    ev_out = (
        ev_raw
        if (ev_raw.device == eff_dev and ev_raw.dtype == ev_dtype and ev_raw.is_contiguous())
        else ev_raw.to(device=eff_dev, dtype=ev_dtype).contiguous()
    )
    return bo_out, ev_out


def _validate_and_cast_input_scale(
    raw_scale: torch.Tensor,
    *,
    expected_k: int | None,
    target_device: Any,
    context: str = "",
) -> torch.Tensor:
    """Validate `input_scale` is 1D `[K]`, finite, and strictly positive before and after BF16."""
    import torch

    if raw_scale.ndim != 1:
        raise ValueError(f"input_scale must be 1D{context}, got shape {tuple(raw_scale.shape)}")
    if not raw_scale.is_floating_point():
        raise ValueError(
            f"input_scale must be a floating-point tensor{context}, got {raw_scale.dtype}"
        )
    if expected_k is not None and int(raw_scale.numel()) != expected_k:
        raise ValueError(
            f"input_scale length {int(raw_scale.numel())} != local K ({expected_k}){context}"
        )
    if int(raw_scale.numel()) > 0:
        raw_f32 = raw_scale.to(dtype=torch.float32)
        if not bool(torch.isfinite(raw_f32).all().item()):
            raise ValueError(f"input_scale contains NaN or Inf values{context}")
        if not bool((raw_f32 > 0).all().item()):
            raise ValueError(f"input_scale must be strictly positive (> 0){context}")

    sc_bf16 = raw_scale.to(device=target_device, dtype=torch.bfloat16).contiguous()
    if int(sc_bf16.numel()) > 0:
        bf16_f32 = sc_bf16.to(dtype=torch.float32)
        if not bool(torch.isfinite(bf16_f32).all().item()):
            raise ValueError(f"input_scale overflowed to Inf/NaN in bfloat16{context}")
        if not bool((bf16_f32 > 0).all().item()):
            raise ValueError(f"input_scale underflowed to <= 0 in bfloat16{context}")
    return sc_bf16


def _decode_escape_stream(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
) -> tuple[torch.Tensor, bool]:
    """Decode `ev_raw` into a 1-element-per-escape 1D stream (`int8` or unpacked 6-bit `uint8`)."""
    import torch

    is_esc6 = _validate_escape_values_dtype(ev_raw)
    if not is_esc6:
        return ev_raw, False
    total_esc = int(bo_raw[-1].item()) if int(bo_raw.numel()) > 0 else 0
    if total_esc == 0:
        return torch.empty((0,), dtype=torch.uint8, device=ev_raw.device), True
    unpack_fn = _facade_attr("_unpack_codes_6bit_torch", _unpack_codes_6bit_torch)
    return unpack_fn(ev_raw, total_esc), True


def _encode_escape_stream(
    codes_1d: torch.Tensor,
    is_esc6: bool,
    target_device: Any,
) -> torch.Tensor:
    """Re-encode a 1D per-escape stream into `int8` (`esc8`) or packed `uint8` (`esc6`)."""
    import torch

    if not is_esc6:
        return codes_1d.to(device=target_device, dtype=torch.int8).contiguous()
    if int(codes_1d.numel()) == 0:
        return torch.empty((0,), dtype=torch.uint8, device=target_device)
    pack_fn = _facade_attr("_pack_codes_6bit_torch", _pack_codes_6bit_torch)
    return pack_fn(codes_1d.to(device=target_device, dtype=torch.int32)).contiguous()


def _slice_escape_rows_bo_ev(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    n_start: int,
    n_count: int,
    num_k_blocks: int,
    target_device: Any,
    *,
    k_group: int = 256,
    n_total: int | None = None,
    expected_escape_value_bits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice `block_escape_offsets` and `escape_values` along N (zero-unpack fast path on TP=1)."""
    import torch

    if n_start < 0 or n_count < 0:
        raise ValueError(f"Invalid row slice bounds n_start={n_start}, n_count={n_count}")
    if n_total is not None and n_start + n_count > n_total:
        raise ValueError(f"Row slice [{n_start}:{n_start + n_count}] exceeds total rows {n_total}")

    is_esc6 = _validate_escape_values_dtype(ev_raw, expected_escape_value_bits)
    empty_dtype = torch.uint8 if is_esc6 else torch.int8
    if n_count == 0 or num_k_blocks == 0:
        if int(bo_raw.numel()) > 0:
            _validate_block_offsets_and_escape_stream(
                bo_raw,
                ev_raw,
                num_k_blocks=num_k_blocks,
                k_group=k_group,
                n_total=n_total,
                expected_escape_value_bits=expected_escape_value_bits,
            )
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.empty((0,), dtype=empty_dtype, device=target_device),
        )

    blk_start = n_start * num_k_blocks
    blk_end = (n_start + n_count) * num_k_blocks
    bo_i64, is_esc6, _ = _validate_block_offsets_and_escape_stream(
        bo_raw,
        ev_raw,
        num_k_blocks=num_k_blocks,
        k_group=k_group,
        n_total=n_total,
        min_required_blocks=blk_end,
        expected_escape_value_bits=expected_escape_value_bits,
    )

    # TP=1 / full-range fast path: zero escape stream decode/re-encode overhead.
    if n_start == 0 and int(bo_raw.numel()) == blk_end + 1:
        return _passthrough_bo_ev(bo_raw, ev_raw, is_esc6=is_esc6, target_device=target_device)

    bo_sub_i64 = bo_i64[blk_start : blk_end + 1]
    ev_base = int(bo_sub_i64[0].item())
    ev_end = int(bo_sub_i64[-1].item())
    bo_rebased = (bo_sub_i64 - ev_base).to(device=target_device, dtype=torch.uint32).contiguous()
    if ev_end == ev_base:
        ev_sliced = torch.empty((0,), dtype=empty_dtype, device=target_device)
    else:
        decode_fn = _facade_attr("_decode_escape_stream", _decode_escape_stream)
        ev_1d, _ = decode_fn(bo_raw, ev_raw)
        if ev_base < 0 or ev_end < ev_base or ev_end > int(ev_1d.numel()):
            raise ValueError(
                f"Corrupt block_escape_offsets slice [{ev_base}:{ev_end}] "
                f"for escape_values of length {int(ev_1d.numel())}"
            )
        encode_fn = _facade_attr("_encode_escape_stream", _encode_escape_stream)
        ev_sliced = encode_fn(ev_1d[ev_base:ev_end], is_esc6, target_device)
    return bo_rebased, ev_sliced


def _slice_escape_k_blocks_bo_ev(
    bo_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    spec: _KSliceSpec,
    target_device: Any,
    *,
    expected_escape_value_bits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized K-block slicing and per-row rebasing for `RowParallelLinear` (0 Python loops)."""
    import torch

    if spec.k_start < 0 or spec.k_count < 0 or spec.k_start + spec.k_count > spec.k_total:
        raise ValueError(
            f"Invalid K-slice [{spec.k_start}:{spec.k_start + spec.k_count}] "
            f"out of k_total={spec.k_total}"
        )

    is_esc6 = _validate_escape_values_dtype(ev_raw, expected_escape_value_bits)
    empty_dtype = torch.uint8 if is_esc6 else torch.int8
    n_rows = spec.out_features
    kb_total = (spec.k_total + spec.k_group - 1) // spec.k_group if (n_rows and spec.k_total) else 0
    kb0 = spec.k_start // spec.k_group
    kb1 = (spec.k_start + spec.k_count + spec.k_group - 1) // spec.k_group
    kb_part = kb1 - kb0

    bo_i64, is_esc6, _ = _validate_block_offsets_and_escape_stream(
        bo_raw,
        ev_raw,
        num_k_blocks=kb_total,
        k_group=spec.k_group,
        n_total=n_rows,
        expected_escape_value_bits=expected_escape_value_bits,
        context=" in RowParallel K-slice",
    )

    if n_rows == 0 or kb_part == 0:
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.empty((0,), dtype=empty_dtype, device=target_device),
        )

    # TP=1 / full-K-range fast path: zero escape stream decode/gather/re-encode overhead.
    if (spec.k_start == 0 and spec.k_count == spec.k_total) or (
        kb0 == 0 and kb_part == kb_total and spec.is_block_aligned
    ):
        return _passthrough_bo_ev(bo_raw, ev_raw, is_esc6=is_esc6, target_device=target_device)

    dev = bo_i64.device
    rows = torch.arange(n_rows, device=dev, dtype=torch.int64).unsqueeze(1)
    local_b = torch.arange(kb_part + 1, device=dev, dtype=torch.int64).unsqueeze(0)
    # Shape [N, kb_part + 1]; last index (n_rows-1)*kb_total + kb_total == n_rows*kb_total sentinel.
    row_bo = bo_i64[rows * kb_total + kb0 + local_b]
    row_starts = row_bo[:, 0]
    row_local_bo = row_bo[:, :-1] - row_starts.unsqueeze(1)
    row_esc_counts = row_bo[:, -1] - row_starts

    row_base = torch.zeros((n_rows + 1,), dtype=torch.int64, device=dev)
    torch.cumsum(row_esc_counts, dim=0, out=row_base[1:])
    total_part_esc = int(row_base[-1].item())

    new_bo_i64 = torch.empty((n_rows * kb_part + 1,), dtype=torch.int64, device=dev)
    new_bo_i64[:-1] = (row_local_bo + row_base[:-1].unsqueeze(1)).reshape(-1)
    new_bo_i64[-1] = row_base[-1]
    bo_slice = new_bo_i64.to(device=target_device, dtype=torch.uint32).contiguous()

    if total_part_esc == 0:
        ev_slice = torch.empty((0,), dtype=empty_dtype, device=target_device)
    else:
        decode_fn = _facade_attr("_decode_escape_stream", _decode_escape_stream)
        ev_1d, _ = decode_fn(bo_raw, ev_raw)
        pos = torch.arange(total_part_esc, device=dev, dtype=torch.int64)
        src_starts = torch.repeat_interleave(row_starts, row_esc_counts)
        dst_starts = torch.repeat_interleave(row_base[:-1], row_esc_counts)
        gather_idx = src_starts + (pos - dst_starts)
        encode_fn = _facade_attr("_encode_escape_stream", _encode_escape_stream)
        ev_slice = encode_fn(ev_1d[gather_idx], is_esc6, target_device)

    return bo_slice, ev_slice


# ---------------------------------------------------------------------------
# Format v2 ("0.2"): `escape_int7_v2` byte-level zero-unpack TP slicing
# ---------------------------------------------------------------------------


def _pad4_varstream_torch(raw_u8: torch.Tensor, target_device: Any) -> torch.Tensor:
    """Pad a 1D ``uint8`` byte stream to ``pad4(L) = ((L + 3) // 4 + 1) * 4`` zero guard."""
    import torch

    logical_len = int(raw_u8.numel())
    padded_len = padded_varstream_byte_len(logical_len)
    out = torch.zeros((padded_len,), dtype=torch.uint8, device=target_device)
    if logical_len > 0:
        out[:logical_len] = raw_u8.to(device=target_device, dtype=torch.uint8)
    return out.contiguous()


def _build_v2_offsets_from_counts_torch(
    blk_byte_lens: torch.Tensor,
    blk_modes: torch.Tensor,
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 64-block/page fused ``(offset_page_bases_u32, offset_local_u16)`` in PyTorch."""
    import torch

    counts = blk_byte_lens.to(dtype=torch.int64).reshape(-1)
    modes = blk_modes.to(dtype=torch.int64).reshape(-1)
    num_blocks = int(counts.numel())
    if int(modes.numel()) != num_blocks:
        raise ValueError(
            f"blk_modes length ({int(modes.numel())}) != blk_byte_lens length ({num_blocks})"
        )
    if num_blocks == 0:
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.zeros((1,), dtype=torch.uint16, device=target_device),
        )
    if int(counts.min().item()) < 0:
        raise ValueError("escape_int7_v2 block byte lengths must be non-negative")
    if int(modes.min().item()) < 0 or int(modes.max().item()) > 2:
        raise ValueError("escape_int7_v2 block tail modes must be in {0, 1, 2}")

    dev = counts.device
    cum = torch.empty((num_blocks + 1,), dtype=torch.int64, device=dev)
    cum[0] = 0
    torch.cumsum(counts, dim=0, out=cum[1:])
    total_bytes = int(cum[-1].item())
    if total_bytes > UINT32_MAX:
        raise ValueError(
            f"escape_int7_v2 cumulative byte offset {total_bytes} exceeds 4 GiB uint32 limit"
        )

    page_starts = torch.arange(
        0, num_blocks + 1, ESCAPE_V2_PAGE_BLOCKS, dtype=torch.int64, device=dev
    )
    page_bases_i64 = cum.index_select(0, page_starts)
    entry_pages = torch.arange(num_blocks + 1, dtype=torch.int64, device=dev) // (
        ESCAPE_V2_PAGE_BLOCKS
    )
    locals_i64 = cum - page_bases_i64.index_select(0, entry_pages)
    if int(locals_i64.max().item()) > ESCAPE_V2_LOCAL_MASK:
        raise ValueError(
            f"escape_int7_v2 local offset {int(locals_i64.max().item())} exceeds 14-bit mask 0x3FFF"
        )
    encoded_i64 = locals_i64.clone()
    encoded_i64[:num_blocks] |= modes << ESCAPE_V2_MODE_SHIFT
    return (
        page_bases_i64.to(device=target_device, dtype=torch.uint32).contiguous(),
        encoded_i64.to(device=target_device, dtype=torch.uint16).contiguous(),
    )


def _validate_v2_offsets_and_escape_stream(
    pb_raw: torch.Tensor,
    loc_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    *,
    num_k_blocks: int,
    n_total: int | None = None,
    min_required_blocks: int = 0,
    context: str = "",
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate v2 ``offset_page_bases``, ``offset_local_u16``, and ``pad4`` ``escape_values``."""
    import torch

    if ev_raw.ndim != 1 or ev_raw.dtype != torch.uint8:
        raise ValueError(
            f"escape_int7_v2 escape_values must be 1D uint8{context}, "
            f"got {ev_raw.dtype} {tuple(ev_raw.shape)}"
        )
    if pb_raw.ndim != 1 or pb_raw.is_floating_point() or pb_raw.dtype == torch.bool:
        raise ValueError(
            f"offset_page_bases must be 1D integer/uint32{context}, "
            f"got {pb_raw.dtype} {tuple(pb_raw.shape)}"
        )
    if loc_raw.ndim != 1 or loc_raw.is_floating_point() or loc_raw.dtype == torch.bool:
        raise ValueError(
            f"offset_local_u16 must be 1D integer/uint16{context}, "
            f"got {loc_raw.dtype} {tuple(loc_raw.shape)}"
        )
    loc_len = int(loc_raw.numel())
    if loc_len < 1:
        raise ValueError(f"offset_local_u16 must be non-empty{context}")
    num_blocks = loc_len - 1

    if n_total is not None:
        expected_blocks = n_total * num_k_blocks if (n_total > 0 and num_k_blocks > 0) else 0
        if num_blocks != expected_blocks:
            raise ValueError(
                f"offset_local_u16 length {loc_len} != N * kb + 1 ({expected_blocks + 1}){context}"
            )
    elif num_k_blocks > 0:
        if num_blocks < min_required_blocks:
            raise ValueError(
                f"offset_local_u16 length {loc_len} too small for required blocks "
                f"{min_required_blocks + 1}{context}"
            )
        if num_blocks % num_k_blocks != 0:
            raise ValueError(
                f"offset_local_u16 length {loc_len} is not of form N * kb + 1 "
                f"for kb={num_k_blocks}{context}"
            )

    expected_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    if int(pb_raw.numel()) != expected_pages:
        raise ValueError(
            f"offset_page_bases length {int(pb_raw.numel())} != {expected_pages}{context}"
        )

    pb_i64 = pb_raw.to(dtype=torch.int64)
    loc_i64 = loc_raw.to(device=pb_i64.device, dtype=torch.int64) & 0xFFFF
    entry_pages = torch.arange(loc_len, dtype=torch.int64, device=pb_i64.device) // (
        ESCAPE_V2_PAGE_BLOCKS
    )
    flat_bytes = pb_i64.index_select(0, entry_pages) + (loc_i64 & ESCAPE_V2_LOCAL_MASK)
    if int(flat_bytes[0].item()) != 0:
        raise ValueError(f"escape_int7_v2 offsets must start at 0{context}")
    if int((loc_i64[-1] >> ESCAPE_V2_MODE_SHIFT).item()) != 0:
        raise ValueError(f"escape_int7_v2 tail sentinel must have mode 0{context}")
    modes = (loc_i64[:-1] >> ESCAPE_V2_MODE_SHIFT).to(dtype=torch.uint8)
    if num_blocks > 0:
        if int(modes.max().item()) > 2:
            raise ValueError(f"Reserved escape_int7_v2 tail mode 3 encountered{context}")
        diffs = flat_bytes[1:] - flat_bytes[:-1]
        if int(diffs.min().item()) < 0:
            raise ValueError(f"Non-monotonic escape_int7_v2 byte offsets{context}")

    logical_len = int(flat_bytes[-1].item())
    expected_ev_len = padded_varstream_byte_len(logical_len)
    if int(ev_raw.numel()) != expected_ev_len:
        raise ValueError(
            f"escape_int7_v2 escape_values length {int(ev_raw.numel())} != "
            f"pad4({logical_len})={expected_ev_len}{context}"
        )
    if bool((ev_raw[logical_len:] != 0).any().item()):
        raise ValueError(f"Non-zero trailing guard bytes in escape_int7_v2 escape_values{context}")
    return flat_bytes, modes, logical_len


def _slice_v2_rows_pb_loc_ev(
    pb_raw: torch.Tensor,
    loc_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    n_start: int,
    n_count: int,
    num_k_blocks: int,
    target_device: Any,
    *,
    n_total: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice v2 offsets and byte-aligned ``escape_values`` along N (0 bit-unpacking)."""
    import torch

    if n_start < 0 or n_count < 0:
        raise ValueError(f"Invalid row slice bounds n_start={n_start}, n_count={n_count}")
    if n_total is not None and n_start + n_count > n_total:
        raise ValueError(f"Row slice [{n_start}:{n_start + n_count}] exceeds total rows {n_total}")

    if n_count == 0 or num_k_blocks == 0:
        _validate_v2_offsets_and_escape_stream(
            pb_raw, loc_raw, ev_raw, num_k_blocks=num_k_blocks, n_total=n_total
        )
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.zeros((1,), dtype=torch.uint16, device=target_device),
            torch.zeros((4,), dtype=torch.uint8, device=target_device),
        )

    blk_start = n_start * num_k_blocks
    blk_end = (n_start + n_count) * num_k_blocks
    flat_bytes, modes, _ = _validate_v2_offsets_and_escape_stream(
        pb_raw,
        loc_raw,
        ev_raw,
        num_k_blocks=num_k_blocks,
        n_total=n_total,
        min_required_blocks=blk_end,
    )

    # TP=1 / full-range zero-copy passthrough
    if n_start == 0 and int(loc_raw.numel()) == blk_end + 1:
        eff_dev = torch.device(target_device) if target_device is not None else pb_raw.device
        pb_out = (
            pb_raw
            if (
                pb_raw.device == eff_dev and pb_raw.dtype == torch.uint32 and pb_raw.is_contiguous()
            )
            else pb_raw.to(device=eff_dev, dtype=torch.uint32).contiguous()
        )
        loc_out = (
            loc_raw
            if (
                loc_raw.device == eff_dev
                and loc_raw.dtype == torch.uint16
                and loc_raw.is_contiguous()
            )
            else loc_raw.to(device=eff_dev, dtype=torch.uint16).contiguous()
        )
        ev_out = (
            ev_raw
            if (ev_raw.device == eff_dev and ev_raw.dtype == torch.uint8 and ev_raw.is_contiguous())
            else ev_raw.to(device=eff_dev, dtype=torch.uint8).contiguous()
        )
        return pb_out, loc_out, ev_out

    sub_flat = flat_bytes[blk_start : blk_end + 1]
    b0 = int(sub_flat[0].item())
    b1 = int(sub_flat[-1].item())
    blk_lens = sub_flat[1:] - sub_flat[:-1]
    pb_out, loc_out = _build_v2_offsets_from_counts_torch(
        blk_lens, modes[blk_start:blk_end], target_device
    )
    ev_out = _pad4_varstream_torch(ev_raw[b0:b1], target_device)
    return pb_out, loc_out, ev_out


def _slice_v2_k_blocks_pb_loc_ev(
    pb_raw: torch.Tensor,
    loc_raw: torch.Tensor,
    ev_raw: torch.Tensor,
    spec: _KSliceSpec,
    target_device: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized byte-level K-block slicing & rebasing for v2 ``RowParallelLinear``."""
    import torch

    if spec.k_start < 0 or spec.k_count < 0 or spec.k_start + spec.k_count > spec.k_total:
        raise ValueError(
            f"Invalid K-slice [{spec.k_start}:{spec.k_start + spec.k_count}] "
            f"out of k_total={spec.k_total}"
        )

    n_rows = spec.out_features
    kb_total = (spec.k_total + spec.k_group - 1) // spec.k_group if (n_rows and spec.k_total) else 0
    kb0 = spec.k_start // spec.k_group
    kb1 = (spec.k_start + spec.k_count + spec.k_group - 1) // spec.k_group
    kb_part = kb1 - kb0

    flat_bytes, modes, _ = _validate_v2_offsets_and_escape_stream(
        pb_raw,
        loc_raw,
        ev_raw,
        num_k_blocks=kb_total,
        n_total=n_rows,
        context=" in v2 RowParallel K-slice",
    )

    if n_rows == 0 or kb_part == 0:
        return (
            torch.zeros((1,), dtype=torch.uint32, device=target_device),
            torch.zeros((1,), dtype=torch.uint16, device=target_device),
            torch.zeros((4,), dtype=torch.uint8, device=target_device),
        )

    if (spec.k_start == 0 and spec.k_count == spec.k_total) or (
        kb0 == 0 and kb_part == kb_total and spec.is_block_aligned
    ):
        eff_dev = torch.device(target_device) if target_device is not None else pb_raw.device
        return (
            pb_raw.to(device=eff_dev, dtype=torch.uint32).contiguous(),
            loc_raw.to(device=eff_dev, dtype=torch.uint16).contiguous(),
            ev_raw.to(device=eff_dev, dtype=torch.uint8).contiguous(),
        )

    dev = flat_bytes.device
    rows = torch.arange(n_rows, device=dev, dtype=torch.int64).unsqueeze(1)
    local_b = torch.arange(kb_part + 1, device=dev, dtype=torch.int64).unsqueeze(0)
    row_off = flat_bytes[rows * kb_total + kb0 + local_b]  # [N, kb_part + 1]
    row_starts = row_off[:, 0]
    row_byte_counts = row_off[:, -1] - row_starts
    blk_lens = (row_off[:, 1:] - row_off[:, :-1]).reshape(-1)
    mode_idx = (
        rows * kb_total + kb0 + torch.arange(kb_part, device=dev, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)
    sub_modes = modes.index_select(0, mode_idx)
    pb_out, loc_out = _build_v2_offsets_from_counts_torch(blk_lens, sub_modes, target_device)

    total_part_bytes = int(row_byte_counts.sum().item())
    if total_part_bytes == 0:
        ev_out = torch.zeros((4,), dtype=torch.uint8, device=target_device)
    else:
        row_base = torch.zeros((n_rows + 1,), dtype=torch.int64, device=dev)
        torch.cumsum(row_byte_counts, dim=0, out=row_base[1:])
        pos = torch.arange(total_part_bytes, device=dev, dtype=torch.int64)
        src_starts = torch.repeat_interleave(row_starts, row_byte_counts)
        dst_starts = torch.repeat_interleave(row_base[:-1], row_byte_counts)
        gather_idx = src_starts + (pos - dst_starts)
        ev_dev = ev_raw if ev_raw.device == dev else ev_raw.to(device=dev)
        ev_out = _pad4_varstream_torch(ev_dev.index_select(0, gather_idx), target_device)
    return pb_out, loc_out, ev_out


def _maybe_resolve_pending_escapes(
    slot: _SlotStaging,
    target_device: Any,
    *,
    expected_escape_value_bits: int | None = None,
) -> None:
    spec = slot.spec
    if isinstance(spec, _KSliceSpec) and not spec.is_block_aligned:
        # Unaligned K-partition is resolved in `finalize_offline_weights` once all tensors arrive.
        return

    if slot.is_v2 is True:
        if (
            slot.pending_raw_pb is None
            or slot.pending_raw_loc is None
            or slot.pending_raw_ev is None
        ):
            return
        if isinstance(spec, _RowSliceSpec):
            pb, loc, ev = _slice_v2_rows_pb_loc_ev(
                slot.pending_raw_pb,
                slot.pending_raw_loc,
                slot.pending_raw_ev,
                spec.n_start,
                spec.n_count,
                spec.num_k_blocks,
                target_device,
                n_total=spec.n_total,
            )
        else:
            pb, loc, ev = _slice_v2_k_blocks_pb_loc_ev(
                slot.pending_raw_pb,
                slot.pending_raw_loc,
                slot.pending_raw_ev,
                spec,
                target_device,
            )
        slot.offset_page_bases = pb
        slot.offset_local_u16 = loc
        slot.escape_values = ev
        slot.pending_raw_pb = None
        slot.pending_raw_loc = None
        slot.pending_raw_ev = None
        return

    if slot.pending_raw_bo is None or slot.pending_raw_ev is None:
        return

    if isinstance(spec, _RowSliceSpec):
        bo, ev = _slice_escape_rows_bo_ev(
            slot.pending_raw_bo,
            slot.pending_raw_ev,
            spec.n_start,
            spec.n_count,
            spec.num_k_blocks,
            target_device,
            k_group=spec.k_group,
            n_total=spec.n_total,
            expected_escape_value_bits=expected_escape_value_bits,
        )
    else:
        bo, ev = _slice_escape_k_blocks_bo_ev(
            slot.pending_raw_bo,
            slot.pending_raw_ev,
            spec,
            target_device,
            expected_escape_value_bits=expected_escape_value_bits,
        )
    slot.block_escape_offsets = bo
    slot.escape_values = ev
    slot.pending_raw_bo = None
    slot.pending_raw_ev = None


@dataclass(frozen=True)
class MultiShardEscapeWeights:
    """Preserves per-shard packed weights when fused projections carry distinct SINQ scales."""

    shards: tuple[tuple[EscapeInt6GpuWeight | EscapeInt7V2GpuWeight, Any | None], ...]
    out_features: int
    in_features: int
    k_group: int
    is_v2: bool
    logical_bits: int
    escape_value_bits: int
