"""GPU-friendly physical packing and reference unpacking for `escape_int6` / `escape_int7`.

Unified physical layout per row (along K, partitioned into blocks of `k_group=256` or `128`):
- `main_plane`: `[N, num_k_blocks, k_group // 8]` of `uint32` (32 words = 128B cache line for
  `k_group=256`). Each `uint32` packs 8 consecutive 4-bit two's-complement nibbles (low nibble =
  lowest K index). Values in `[-7, +7]` live directly (`v & 0xF`); escaped values store `0x8`.
- `escape_values`: `[num_escapes]` of `int8` storing escaped weights in
  `(row, k_block, k_in_block)` order.
- `block_escape_offsets`: `[N * num_k_blocks + 1]` of `uint32` giving each `(row, k_block)` its
  starting index in `escape_values`, with trailing sentinel `[N * num_k_blocks] == num_escapes`.
- `row_scale`: `[N]` of `float32` (`sinq_row_scale * step_size`).
- `input_scale` (optional): `[K]` of `bfloat16` when upstream SINQ absorption was blocked.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bitloom_core.bitpack import (
    ESCAPE_INT7_LUT6,
    ESCAPE_INT7_MAG_TO_POS_IDX,
    ESCAPE_SENTINEL_NIBBLE,
    VALID_ESCAPE_VALUE_BITS,
    expected_esc6_bytes,
)
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_ROW_SCALE,
    VALID_K_GROUPS,
)

if TYPE_CHECKING:
    import torch


def _lookup_tensor(tensors: Mapping[str, Any], suffix: str, prefix: str) -> Any | None:
    if prefix:
        key = f"{prefix}.{suffix}"
        if key in tensors:
            return tensors[key]
    return tensors.get(suffix)


@dataclass(frozen=True)
class EscapeInt6GpuWeight:
    """Packed GPU weight representation for fused SM86 `escape_int6/7 -> BF16` GEMM."""

    main_plane: Any  # torch.Tensor [N, num_k_blocks, k_group // 8], uint32
    escape_values: Any  # torch.Tensor [E] int8 (esc8) or [aligned_bytes] uint8 (esc6)
    block_escape_offsets: Any  # torch.Tensor [N * num_k_blocks + 1], uint32
    row_scale: Any  # torch.Tensor [N], float32
    out_features: int
    in_features: int
    logical_bits: int = 7
    k_group: int = 256
    input_scale: Any | None = None  # optional torch.Tensor [K], bfloat16
    escape_value_bits: int = 8

    @property
    def row_scales(self) -> Any:
        """Read-only transitional alias for ``row_scale``."""
        return self.row_scale

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def num_escapes(self) -> int:
        if self.escape_value_bits == 8:
            return int(self.escape_values.numel())
        if int(self.block_escape_offsets.numel()) == 0:
            return 0
        return int(self.block_escape_offsets[-1].item())

    @property
    def escape_rate(self) -> float:
        return self.num_escapes / self.num_elements if self.num_elements else 0.0

    @property
    def total_bytes(self) -> int:
        extra = (
            int(self.input_scale.numel() * self.input_scale.element_size())
            if self.input_scale is not None
            else 0
        )
        return (
            int(self.main_plane.numel() * self.main_plane.element_size())
            + int(self.escape_values.numel() * self.escape_values.element_size())
            + int(self.block_escape_offsets.numel() * self.block_escape_offsets.element_size())
            + int(self.row_scale.numel() * self.row_scale.element_size())
            + extra
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> EscapeInt6GpuWeight:
        """Move all packed weight tensors to the target device."""
        return EscapeInt6GpuWeight(
            main_plane=self.main_plane.to(device=device).contiguous(),
            escape_values=self.escape_values.to(device=device).contiguous(),
            block_escape_offsets=self.block_escape_offsets.to(device=device).contiguous(),
            row_scale=self.row_scale.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            logical_bits=self.logical_bits,
            k_group=self.k_group,
            input_scale=(
                self.input_scale.to(device=device).contiguous()
                if self.input_scale is not None
                else None
            ),
            escape_value_bits=self.escape_value_bits,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        prefix: str = "",
        in_features: int | None = None,
        logical_bits: int = 7,
        device: Any = None,
        escape_value_bits: int | None = None,
    ) -> EscapeInt6GpuWeight:
        """Zero-conversion loader from exported BitLoom checkpoint tensors."""
        import torch  # noqa: PLC0415

        main_plane = _lookup_tensor(tensors, TENSOR_SUFFIX_MAIN_PLANE, prefix)
        escape_values = _lookup_tensor(tensors, TENSOR_SUFFIX_ESCAPE_VALUES, prefix)
        block_offsets = _lookup_tensor(tensors, TENSOR_SUFFIX_BLOCK_OFFSETS, prefix)
        row_scale = _lookup_tensor(tensors, TENSOR_SUFFIX_ROW_SCALE, prefix)
        if row_scale is None:
            row_scale = _lookup_tensor(tensors, "row_scales", prefix)
        input_scale = _lookup_tensor(tensors, TENSOR_SUFFIX_INPUT_SCALE, prefix)

        if (
            main_plane is None
            or escape_values is None
            or block_offsets is None
            or row_scale is None
        ):
            raise KeyError(
                f"Missing required escape_int6 packed tensors for prefix={prefix!r}; expected "
                f"{TENSOR_SUFFIX_MAIN_PLANE}, {TENSOR_SUFFIX_ESCAPE_VALUES}, "
                f"{TENSOR_SUFFIX_BLOCK_OFFSETS}, and {TENSOR_SUFFIX_ROW_SCALE}"
            )

        if escape_value_bits is None:
            raw_ev_dtype = str(getattr(escape_values, "dtype", ""))
            eff_ev_bits = 6 if raw_ev_dtype in ("torch.uint8", "uint8") else 8
        else:
            if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
                raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
            eff_ev_bits = int(escape_value_bits)

        target_dev = (
            device
            if device is not None
            else (main_plane.device if hasattr(main_plane, "device") else "cpu")
        )
        ev_torch_dtype = torch.uint8 if eff_ev_bits == 6 else torch.int8
        mp_t = torch.as_tensor(main_plane, dtype=torch.uint32, device=target_dev).contiguous()
        ev_t = torch.as_tensor(escape_values, dtype=ev_torch_dtype, device=target_dev).contiguous()
        bo_t = torch.as_tensor(block_offsets, dtype=torch.uint32, device=target_dev).contiguous()
        rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=target_dev).contiguous()

        if mp_t.ndim != 3:
            raise ValueError(f"main_plane must be 3D [N, kb, words], got shape {tuple(mp_t.shape)}")
        if ev_t.ndim != 1:
            raise ValueError(f"escape_values must be 1D [E], got shape {tuple(ev_t.shape)}")
        if bo_t.ndim != 1:
            raise ValueError(
                f"block_escape_offsets must be 1D [N * kb + 1], got shape {tuple(bo_t.shape)}"
            )
        if rs_t.ndim != 1:
            raise ValueError(f"row_scale must be 1D [N], got shape {tuple(rs_t.shape)}")

        out_features = int(mp_t.shape[0])
        num_kb = int(mp_t.shape[1])
        k_group = int(mp_t.shape[2]) * 8
        if k_group not in VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
        if int(rs_t.shape[0]) != out_features:
            raise ValueError(f"row_scale length ({rs_t.shape[0]}) != out_features ({out_features})")
        expected_bo_len = out_features * num_kb + 1
        if int(bo_t.shape[0]) != expected_bo_len:
            raise ValueError(
                f"block_escape_offsets length ({bo_t.shape[0]}) != N * kb + 1 ({expected_bo_len})"
            )

        is_t: torch.Tensor | None = None
        if input_scale is not None:
            raw_is = torch.as_tensor(input_scale, device=target_dev)
            if raw_is.ndim != 1:
                raise ValueError(f"input_scale must be 1D [K], got shape {tuple(raw_is.shape)}")
            is_t = (
                raw_is if raw_is.dtype == torch.bfloat16 else raw_is.to(dtype=torch.bfloat16)
            ).contiguous()

        if in_features is not None:
            resolved_in = int(in_features)
        elif is_t is not None:
            resolved_in = int(is_t.shape[0])
        else:
            resolved_in = num_kb * k_group

        if out_features > 0 and resolved_in > 0:
            expected_kb = (resolved_in + k_group - 1) // k_group
            if expected_kb != num_kb:
                raise ValueError(
                    f"in_features={resolved_in} with k_group={k_group} expects {expected_kb} "
                    f"K-blocks, but main_plane has {num_kb}"
                )
        if is_t is not None and int(is_t.shape[0]) != resolved_in:
            raise ValueError(f"input_scale length ({is_t.shape[0]}) != in_features ({resolved_in})")

        return cls(
            main_plane=mp_t,
            escape_values=ev_t,
            block_escape_offsets=bo_t,
            row_scale=rs_t,
            out_features=out_features,
            in_features=resolved_in,
            logical_bits=logical_bits,
            k_group=k_group,
            input_scale=is_t,
            escape_value_bits=eff_ev_bits,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        prefix: str,
        *,
        in_features: int | None = None,
        logical_bits: int = 7,
        device: str = "cpu",
        escape_value_bits: int | None = None,
    ) -> EscapeInt6GpuWeight:
        """Zero-conversion mmap load of a single layer directly from a `.safetensors` file."""
        from safetensors import safe_open  # noqa: PLC0415

        needed_suffixes = (
            TENSOR_SUFFIX_MAIN_PLANE,
            TENSOR_SUFFIX_ESCAPE_VALUES,
            TENSOR_SUFFIX_BLOCK_OFFSETS,
            TENSOR_SUFFIX_ROW_SCALE,
        )
        loaded: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device=device) as fh:
            keys = set(fh.keys())
            for suffix in needed_suffixes:
                full_key = f"{prefix}.{suffix}" if prefix else suffix
                if full_key not in keys:
                    raise KeyError(f"Tensor {full_key!r} not found in {path}")
                loaded[full_key] = fh.get_tensor(full_key)
            opt_is = (
                f"{prefix}.{TENSOR_SUFFIX_INPUT_SCALE}" if prefix else TENSOR_SUFFIX_INPUT_SCALE
            )
            if opt_is in keys:
                loaded[opt_is] = fh.get_tensor(opt_is)

        return cls.from_tensors(
            loaded,
            prefix=prefix,
            in_features=in_features,
            logical_bits=logical_bits,
            device=device,
            escape_value_bits=escape_value_bits,
        )


def _pack_codes_6bit_torch(codes_i32: torch.Tensor) -> torch.Tensor:
    import torch  # noqa: PLC0415

    num_esc = int(codes_i32.numel())
    device = codes_i32.device
    if num_esc == 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)

    padded_len = expected_esc6_bytes(num_esc)
    num_groups = (num_esc + 3) // 4
    if num_groups * 4 > num_esc:
        padded = torch.zeros((num_groups * 4,), dtype=torch.int32, device=device)
        padded[:num_esc] = codes_i32 & 0x3F
    else:
        padded = codes_i32 & 0x3F

    g = padded.view(num_groups, 4)
    b0 = (g[:, 0] | (g[:, 1] << 6)) & 0xFF
    b1 = ((g[:, 1] >> 2) | (g[:, 2] << 4)) & 0xFF
    b2 = ((g[:, 2] >> 4) | (g[:, 3] << 2)) & 0xFF
    rgb = torch.stack((b0, b1, b2), dim=1).reshape(-1).to(torch.uint8)
    raw_len = (num_esc * 3 + 3) // 4
    out = torch.zeros((padded_len,), dtype=torch.uint8, device=device)
    out[:raw_len] = rgb[:raw_len]
    return out.contiguous()


def _unpack_codes_6bit_torch(packed_u8: torch.Tensor, num_esc: int) -> torch.Tensor:
    import torch  # noqa: PLC0415

    expected_len = expected_esc6_bytes(num_esc)
    if int(packed_u8.numel()) != expected_len:
        raise ValueError(
            f"Corrupt 6-bit escape_values byte length: num_escapes={num_esc} expects "
            f"{expected_len} bytes, got {int(packed_u8.numel())}"
        )
    device = packed_u8.device
    if num_esc == 0:
        return torch.empty((0,), dtype=torch.int64, device=device)

    num_groups = (num_esc + 3) // 4
    needed = num_groups * 3
    raw_i32 = packed_u8.to(torch.int32)
    if needed > int(raw_i32.numel()):
        tmp = torch.zeros((needed,), dtype=torch.int32, device=device)
        tmp[: raw_i32.numel()] = raw_i32
        rgb = tmp.view(num_groups, 3)
    else:
        rgb = raw_i32[:needed].view(num_groups, 3)

    c0 = rgb[:, 0] & 0x3F
    c1 = ((rgb[:, 0] >> 6) | (rgb[:, 1] << 2)) & 0x3F
    c2 = ((rgb[:, 1] >> 4) | (rgb[:, 2] << 4)) & 0x3F
    c3 = (rgb[:, 2] >> 2) & 0x3F
    return torch.stack((c0, c1, c2, c3), dim=1).reshape(-1)[:num_esc].to(torch.int64)


def pack_escape_int6_for_gpu(
    q_int: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    logical_bits: int = 7,
    k_group: int = 256,
    input_scale: torch.Tensor | None = None,
    escape_value_bits: int = 8,
) -> EscapeInt6GpuWeight:
    """Pack a quantized `[N, K]` integer weight matrix into the SM86 cache-line-aligned GPU layout.

    Supports both CPU and CUDA `torch.Tensor` inputs and matches
    `bitloom_core.bitpack.pack_escape_int6_matrix` byte-for-byte.
    """
    import torch  # noqa: PLC0415

    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if q_int.ndim != 2:
        raise ValueError(f"q_int must be 2D [N, K], got shape {tuple(q_int.shape)}")
    if q_int.is_floating_point() or q_int.dtype == torch.bool:
        raise TypeError(f"q_int must be an integer tensor, got dtype {q_int.dtype}")

    n_rows, k_cols = int(q_int.shape[0]), int(q_int.shape[1])
    if row_scale.ndim != 1 or int(row_scale.shape[0]) != n_rows:
        raise ValueError(f"row_scale must have shape ({n_rows},), got {tuple(row_scale.shape)}")

    device = q_int.device
    is_bf16: torch.Tensor | None = None
    if input_scale is not None:
        if input_scale.ndim != 1 or int(input_scale.shape[0]) != k_cols:
            raise ValueError(
                f"input_scale must have shape ({k_cols},), got {tuple(input_scale.shape)}"
            )
        is_bf16 = input_scale.to(device=device, dtype=torch.bfloat16).contiguous()

    if escape_value_bits == 8:
        q_max = (1 << (logical_bits - 1)) - 1
        q_min = -q_max
    elif logical_bits == 6:
        q_min, q_max = -32, 31
    else:
        q_min, q_max = -120, 120

    if q_int.numel() > 0:
        min_val = int(q_int.min().item())
        max_val = int(q_int.max().item())
        if min_val < q_min or max_val > q_max:
            raise ValueError(
                f"q_int values [{min_val}, {max_val}] exceed logical INT{logical_bits} "
                f"range [{q_min}, {q_max}]"
            )

    words_per_block = k_group // 8
    num_k_blocks = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    k_padded = num_k_blocks * k_group

    if n_rows == 0 or k_cols == 0:
        empty_ev_dtype = torch.uint8 if escape_value_bits == 6 else torch.int8
        return EscapeInt6GpuWeight(
            main_plane=torch.empty((n_rows, 0, words_per_block), dtype=torch.uint32, device=device),
            escape_values=torch.empty((0,), dtype=empty_ev_dtype, device=device),
            block_escape_offsets=torch.zeros((1,), dtype=torch.uint32, device=device),
            row_scale=row_scale.to(device=device, dtype=torch.float32).contiguous(),
            out_features=n_rows,
            in_features=k_cols,
            logical_bits=logical_bits,
            k_group=k_group,
            input_scale=is_bf16,
            escape_value_bits=escape_value_bits,
        )

    q_i32 = q_int.to(dtype=torch.int32).contiguous()
    if k_padded > k_cols:
        q_pad = torch.zeros((n_rows, k_padded), dtype=torch.int32, device=device)
        q_pad[:, :k_cols] = q_i32
    else:
        q_pad = q_i32

    is_esc = (q_pad < -7) | (q_pad > 7)
    nibbles = torch.where(
        is_esc,
        torch.full_like(q_pad, ESCAPE_SENTINEL_NIBBLE),
        q_pad & 0xF,
    )

    # Pack 8 nibbles per uint32 word (low nibble = lowest K index).
    # Accumulate in int64 before narrowing to uint32 to avoid signed int32 overflow.
    nibbles_4d = nibbles.view(n_rows, num_k_blocks, words_per_block, 8).to(torch.int64)
    shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
    main_plane = (nibbles_4d << shifts).sum(dim=-1).to(torch.uint32).contiguous()

    # Escape values in exact (row, k_block, k_in_block) order
    esc_q = q_pad[is_esc]
    if escape_value_bits == 8:
        escape_values = esc_q.to(torch.int8).contiguous()
    else:
        if logical_bits == 6:
            codes_i32 = esc_q & 0x3F
        else:
            mag_to_pos = torch.tensor(ESCAPE_INT7_MAG_TO_POS_IDX, dtype=torch.int32, device=device)
            pos_idx = mag_to_pos[esc_q.abs().to(torch.int64)]
            codes_i32 = torch.where(esc_q >= 0, 32 + pos_idx, 31 - pos_idx)
        escape_values = _pack_codes_6bit_torch(codes_i32)

    # 1D exclusive prefix sum with trailing total-escapes sentinel: length [N * kb + 1]
    block_counts = is_esc.view(n_rows, num_k_blocks, k_group).sum(dim=-1, dtype=torch.int64)
    flat_counts = block_counts.reshape(-1)
    offsets_i64 = torch.empty((n_rows * num_k_blocks + 1,), dtype=torch.int64, device=device)
    offsets_i64[0] = 0
    torch.cumsum(flat_counts, dim=0, out=offsets_i64[1:])
    block_escape_offsets = offsets_i64.to(torch.uint32).contiguous()

    row_scale_f32 = row_scale.to(device=device, dtype=torch.float32).contiguous()

    return EscapeInt6GpuWeight(
        main_plane=main_plane,
        escape_values=escape_values,
        block_escape_offsets=block_escape_offsets,
        row_scale=row_scale_f32,
        out_features=n_rows,
        in_features=k_cols,
        logical_bits=logical_bits,
        k_group=k_group,
        input_scale=is_bf16,
        escape_value_bits=escape_value_bits,
    )


def unpack_escape_int6_from_gpu(
    packed: EscapeInt6GpuWeight,
    *,
    dequantize: bool = False,
    apply_input_scale: bool = False,
) -> torch.Tensor:
    """Reference unpacker (and optional FP32 dequantizer) for `EscapeInt6GpuWeight`.

    Uses `block_escape_offsets` independently per `(row, k_block)` to verify layout integrity.
    Returns `[N, K]` `int8` when `dequantize=False`, or `[N, K]` `float32` when `dequantize=True`.
    """
    import torch  # noqa: PLC0415

    n_rows = packed.out_features
    k_cols = packed.in_features
    device = packed.main_plane.device

    if n_rows == 0 or k_cols == 0:
        dtype = torch.float32 if dequantize else torch.int8
        return torch.empty((n_rows, k_cols), dtype=dtype, device=device)

    num_k_blocks = int(packed.main_plane.shape[1])
    k_group = packed.k_group
    expected_offsets_len = n_rows * num_k_blocks + 1
    if (
        packed.block_escape_offsets.ndim != 1
        or int(packed.block_escape_offsets.numel()) != expected_offsets_len
    ):
        raise ValueError(
            f"block_escape_offsets must have shape ({expected_offsets_len},), "
            f"got {tuple(packed.block_escape_offsets.shape)}"
        )

    # Extract 8 nibbles per uint32 word in int64 to avoid unsigned right-shift issues.
    words_i64 = packed.main_plane.to(torch.int64)
    shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
    nibbles = ((words_i64.unsqueeze(-1) >> shifts) & 0xF).reshape(n_rows, num_k_blocks, k_group)

    # Signed 4-bit two's complement decoding: 0..7 -> 0..7, 8..15 -> -8..-1
    signed = torch.where(nibbles >= 8, nibbles - 16, nibbles)
    is_esc = nibbles == ESCAPE_SENTINEL_NIBBLE

    offsets_i64 = packed.block_escape_offsets.to(torch.int64)
    total_esc = int(offsets_i64[-1].item())
    if int(offsets_i64[0].item()) != 0 or total_esc < 0:
        raise ValueError(
            f"Corrupt block_escape_offsets sentinel: start={int(offsets_i64[0].item())}, "
            f"end={total_esc}"
        )

    if packed.escape_value_bits == 8:
        if total_esc != int(packed.escape_values.numel()):
            raise ValueError(
                f"Corrupt block_escape_offsets sentinel: start={int(offsets_i64[0].item())}, "
                f"end={total_esc}, num_escapes={int(packed.escape_values.numel())}"
            )
        decoded_esc_stream = packed.escape_values.to(torch.int64)
    elif packed.escape_value_bits == 6:
        codes_i64 = _unpack_codes_6bit_torch(packed.escape_values, total_esc)
        if packed.logical_bits == 6:
            decoded_esc_stream = (codes_i64 ^ 0x20) - 0x20
        elif packed.logical_bits == 7:
            lut_t = torch.tensor(ESCAPE_INT7_LUT6, dtype=torch.int64, device=device)
            decoded_esc_stream = lut_t[codes_i64]
        else:
            raise ValueError(f"logical_bits must be 6 or 7, got {packed.logical_bits}")
    else:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {packed.escape_value_bits}")

    # Per-block local escape index + block_escape_offsets[:-1]
    local_idx = torch.cumsum(is_esc.to(torch.int64), dim=-1) - 1
    blk_offsets = offsets_i64[:-1].view(n_rows, num_k_blocks).unsqueeze(-1)
    esc_indices = blk_offsets + local_idx

    if total_esc > 0:
        safe_idx = torch.where(is_esc, esc_indices, torch.zeros_like(esc_indices))
        esc_vals = decoded_esc_stream[safe_idx]
        unpacked_pad = torch.where(is_esc, esc_vals, signed)
    else:
        if bool(is_esc.any().item()):
            raise ValueError("Corrupt EscapeInt6GpuWeight: sentinel found with empty escape_values")
        unpacked_pad = signed

    unpacked = unpacked_pad.reshape(n_rows, num_k_blocks * k_group)[:, :k_cols]
    if dequantize:
        deq = unpacked.to(torch.float32) * packed.row_scale.to(torch.float32).unsqueeze(1)
        if apply_input_scale and packed.input_scale is not None:
            deq = deq * packed.input_scale.to(device=device, dtype=torch.float32).unsqueeze(0)
        return deq
    return unpacked.to(torch.int8).contiguous()


# ---------------------------------------------------------------------------
# Format v2 ("0.2"): `escape_int7_v2` GPU weight & fused CUDA GEMM (E1..E3)
# ---------------------------------------------------------------------------


def _validate_v2_offsets(
    pb_t: Any,
    loc_t: Any,
    ev_t: Any,
    *,
    num_blocks: int,
) -> None:
    """Validate v2 ``offset_page_bases``, ``offset_local_u16``, and ``pad4`` ``escape_values``."""
    import torch  # noqa: PLC0415
    from bitloom_core.format_v2 import (  # noqa: PLC0415
        ESCAPE_V2_LOCAL_MASK,
        ESCAPE_V2_MODE_SHIFT,
        ESCAPE_V2_PAGE_BLOCKS,
        padded_varstream_byte_len,
    )

    loc_len = int(loc_t.shape[0])
    expected_locals = num_blocks + 1
    expected_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    if loc_len != expected_locals:
        raise ValueError(f"offset_local_u16 length ({loc_len}) != N * kb + 1 ({expected_locals})")
    if int(pb_t.shape[0]) != expected_pages:
        raise ValueError(f"offset_page_bases length ({pb_t.shape[0]}) != {expected_pages}")

    pb_i64 = pb_t.to(dtype=torch.int64)
    loc_i64 = loc_t.to(device=pb_i64.device, dtype=torch.int64) & 0xFFFF
    entry_pages = torch.arange(loc_len, dtype=torch.int64, device=pb_i64.device) // (
        ESCAPE_V2_PAGE_BLOCKS
    )
    flat_bytes = pb_i64.index_select(0, entry_pages) + (loc_i64 & ESCAPE_V2_LOCAL_MASK)
    if int(flat_bytes[0].item()) != 0:
        raise ValueError("escape_int7_v2 offsets must start at 0")
    if int((loc_i64[-1] >> ESCAPE_V2_MODE_SHIFT).item()) != 0:
        raise ValueError("escape_int7_v2 tail sentinel must have mode 0")
    if num_blocks > 0:
        modes = (loc_i64[:-1] >> ESCAPE_V2_MODE_SHIFT).to(dtype=torch.uint8)
        if int(modes.max().item()) > 2:
            raise ValueError("Reserved escape_int7_v2 tail mode 3 encountered")
        diffs = flat_bytes[1:] - flat_bytes[:-1]
        if int(diffs.min().item()) < 0:
            raise ValueError("Non-monotonic escape_int7_v2 byte offsets")

    logical_len = int(flat_bytes[-1].item())
    expected_ev_len = padded_varstream_byte_len(logical_len)
    if int(ev_t.numel()) != expected_ev_len:
        raise ValueError(
            f"escape_int7_v2 escape_values length {int(ev_t.numel())} != "
            f"pad4({logical_len})={expected_ev_len}"
        )
    if bool((ev_t[logical_len:] != 0).any().item()):
        raise ValueError("Non-zero trailing guard bytes in escape_int7_v2 escape_values")


@dataclass(frozen=True)
class EscapeInt7V2GpuWeight:
    """Packed GPU weight representation for Format v2 ``escape_int7_v2`` GEMM.

    Matches ``bitloom_core.format_v2.EscapeInt7V2BlockPack`` byte-for-byte:
    - ``main_plane``: ``uint32 [N, kb, k_group // 8]``
    - ``escape_values``: ``uint8 [pad4(L)]`` per-block byte-aligned 4/5/6-bit LSB-sign stream
    - ``offset_page_bases``: ``uint32 [(B // 64) + 1]``
    - ``offset_local_u16``: ``uint16 [B + 1]`` with ``(mode << 14) | local_byte_offset``
    - ``row_scale``: ``float32 [N]``
    - ``input_scale``: optional ``bfloat16 [K]``
    """

    main_plane: Any  # torch.Tensor [N, num_k_blocks, k_group // 8], uint32
    escape_values: Any  # torch.Tensor [pad4(L)], uint8
    offset_page_bases: Any  # torch.Tensor [(B // 64) + 1], uint32
    offset_local_u16: Any  # torch.Tensor [B + 1], uint16
    row_scale: Any  # torch.Tensor [N], float32
    out_features: int
    in_features: int
    k_group: int = 256
    input_scale: Any | None = None  # optional torch.Tensor [K], bfloat16

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def total_bytes(self) -> int:
        extra = (
            int(self.input_scale.numel() * self.input_scale.element_size())
            if self.input_scale is not None
            else 0
        )
        return (
            int(self.main_plane.numel() * self.main_plane.element_size())
            + int(self.escape_values.numel() * self.escape_values.element_size())
            + int(self.offset_page_bases.numel() * self.offset_page_bases.element_size())
            + int(self.offset_local_u16.numel() * self.offset_local_u16.element_size())
            + int(self.row_scale.numel() * self.row_scale.element_size())
            + extra
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> EscapeInt7V2GpuWeight:
        """Move all packed v2 tensors to ``device``."""
        return EscapeInt7V2GpuWeight(
            main_plane=self.main_plane.to(device=device).contiguous(),
            escape_values=self.escape_values.to(device=device).contiguous(),
            offset_page_bases=self.offset_page_bases.to(device=device).contiguous(),
            offset_local_u16=self.offset_local_u16.to(device=device).contiguous(),
            row_scale=self.row_scale.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
            input_scale=(
                self.input_scale.to(device=device).contiguous()
                if self.input_scale is not None
                else None
            ),
        )

    @classmethod
    def from_pack(
        cls,
        pack: Any,
        row_scale: Any,
        *,
        input_scale: Any | None = None,
        device: Any = "cpu",
    ) -> EscapeInt7V2GpuWeight:
        """Materialize directly from a pure-Python ``EscapeInt7V2BlockPack``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        rows, cols = int(pack.rows), int(pack.cols)
        num_kb = int(pack.num_k_blocks)
        k_group = int(pack.k_group)
        wpb = int(pack.words_per_block)

        if rows == 0 or cols == 0:
            mp_t = torch.empty((rows, 0, wpb), dtype=torch.uint32, device=device)
        else:
            mp_np = (
                np.frombuffer(pack.main_plane, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, wpb)
            )
            mp_t = torch.from_numpy(mp_np).to(device=device).contiguous()

        ev_np = np.frombuffer(pack.escape_values, dtype=np.uint8).copy()
        ev_t = torch.from_numpy(ev_np).to(device=device).contiguous()
        pb_np = np.asarray(pack.block_offsets.page_bases, dtype=np.uint32)
        pb_t = torch.from_numpy(pb_np).to(device=device).contiguous()
        loc_np = np.asarray(pack.block_offsets.local_offsets, dtype=np.uint16)
        loc_t = torch.from_numpy(loc_np).to(device=device).contiguous()
        rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=device).contiguous()
        is_t = (
            torch.as_tensor(input_scale, dtype=torch.bfloat16, device=device).contiguous()
            if input_scale is not None
            else None
        )
        return cls(
            main_plane=mp_t,
            escape_values=ev_t,
            offset_page_bases=pb_t,
            offset_local_u16=loc_t,
            row_scale=rs_t,
            out_features=rows,
            in_features=cols,
            k_group=k_group,
            input_scale=is_t,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        prefix: str = "",
        in_features: int | None = None,
        device: Any = None,
    ) -> EscapeInt7V2GpuWeight:
        """Zero-conversion loader from exported BitLoom Format v2 checkpoint tensors."""
        import torch  # noqa: PLC0415

        main_plane = _lookup_tensor(tensors, TENSOR_SUFFIX_MAIN_PLANE, prefix)
        escape_values = _lookup_tensor(tensors, TENSOR_SUFFIX_ESCAPE_VALUES, prefix)
        page_bases = _lookup_tensor(tensors, TENSOR_SUFFIX_OFFSET_PAGE_BASES, prefix)
        local_u16 = _lookup_tensor(tensors, TENSOR_SUFFIX_OFFSET_LOCAL_U16, prefix)
        row_scale = _lookup_tensor(tensors, TENSOR_SUFFIX_ROW_SCALE, prefix)
        if row_scale is None:
            row_scale = _lookup_tensor(tensors, "row_scales", prefix)
        input_scale = _lookup_tensor(tensors, TENSOR_SUFFIX_INPUT_SCALE, prefix)

        if (
            main_plane is None
            or escape_values is None
            or page_bases is None
            or local_u16 is None
            or row_scale is None
        ):
            raise KeyError(
                f"Missing required escape_int7_v2 packed tensors for prefix={prefix!r}; expected "
                f"{TENSOR_SUFFIX_MAIN_PLANE}, {TENSOR_SUFFIX_ESCAPE_VALUES}, "
                f"{TENSOR_SUFFIX_OFFSET_PAGE_BASES}, {TENSOR_SUFFIX_OFFSET_LOCAL_U16}, "
                f"and {TENSOR_SUFFIX_ROW_SCALE}"
            )

        target_dev = (
            device
            if device is not None
            else (main_plane.device if hasattr(main_plane, "device") else "cpu")
        )
        mp_t = torch.as_tensor(main_plane, dtype=torch.uint32, device=target_dev).contiguous()
        ev_raw_t = torch.as_tensor(escape_values, device=target_dev)
        if ev_raw_t.dtype != torch.uint8:
            raise ValueError(
                f"escape_int7_v2 escape_values must have dtype uint8, got {ev_raw_t.dtype}"
            )
        ev_t = ev_raw_t.contiguous()
        pb_t = torch.as_tensor(page_bases, dtype=torch.uint32, device=target_dev).contiguous()
        loc_t = torch.as_tensor(local_u16, dtype=torch.uint16, device=target_dev).contiguous()
        rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=target_dev).contiguous()

        if mp_t.ndim != 3:
            raise ValueError(f"main_plane must be 3D [N, kb, words], got shape {tuple(mp_t.shape)}")
        if ev_t.ndim != 1:
            raise ValueError(f"escape_values must be 1D, got shape {tuple(ev_t.shape)}")
        if pb_t.ndim != 1:
            raise ValueError(f"offset_page_bases must be 1D, got shape {tuple(pb_t.shape)}")
        if loc_t.ndim != 1:
            raise ValueError(f"offset_local_u16 must be 1D, got shape {tuple(loc_t.shape)}")
        if rs_t.ndim != 1:
            raise ValueError(f"row_scale must be 1D [N], got shape {tuple(rs_t.shape)}")

        out_features = int(mp_t.shape[0])
        num_kb = int(mp_t.shape[1])
        k_group = int(mp_t.shape[2]) * 8
        if k_group not in VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
        if int(rs_t.shape[0]) != out_features:
            raise ValueError(f"row_scale length ({rs_t.shape[0]}) != out_features ({out_features})")

        num_blocks = out_features * num_kb
        _validate_v2_offsets(pb_t, loc_t, ev_t, num_blocks=num_blocks)

        is_t: torch.Tensor | None = None
        if input_scale is not None:
            raw_is = torch.as_tensor(input_scale, device=target_dev)
            if raw_is.ndim != 1:
                raise ValueError(f"input_scale must be 1D [K], got shape {tuple(raw_is.shape)}")
            is_t = (
                raw_is if raw_is.dtype == torch.bfloat16 else raw_is.to(dtype=torch.bfloat16)
            ).contiguous()

        if in_features is not None:
            resolved_in = int(in_features)
        elif is_t is not None:
            resolved_in = int(is_t.shape[0])
        else:
            resolved_in = num_kb * k_group

        if out_features > 0 and resolved_in > 0:
            expected_kb = (resolved_in + k_group - 1) // k_group
            if expected_kb != num_kb:
                raise ValueError(
                    f"in_features={resolved_in} with k_group={k_group} expects {expected_kb} "
                    f"K-blocks, but main_plane has {num_kb}"
                )
        if is_t is not None and int(is_t.shape[0]) != resolved_in:
            raise ValueError(f"input_scale length ({is_t.shape[0]}) != in_features ({resolved_in})")

        return cls(
            main_plane=mp_t,
            escape_values=ev_t,
            offset_page_bases=pb_t,
            offset_local_u16=loc_t,
            row_scale=rs_t,
            out_features=out_features,
            in_features=resolved_in,
            k_group=k_group,
            input_scale=is_t,
        )


def pack_escape_int7_v2_for_gpu(
    q_int: Any,
    row_scale: Any,
    *,
    k_group: int = 256,
    input_scale: Any | None = None,
    force_mode: int | None = None,
    device: Any | None = None,
) -> EscapeInt7V2GpuWeight:
    """Fast NumPy/PyTorch packer matching ``pack_escape_int7_v2_matrix`` byte-for-byte.

    ``force_mode`` (optional ``2`` for E1 fixed 6-bit ablation) overrides per-block adaptive mode
    while preserving the exact 64-block/page fused hierarchical offset layout and pad4 zero guard.
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_core.format_v2 import (  # noqa: PLC0415
        ESCAPE_V2_MODE_SHIFT,
        ESCAPE_V2_PAGE_BLOCKS,
        TAIL_MODE_TO_BITS,
        padded_varstream_byte_len,
    )

    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if force_mode is not None and force_mode not in (0, 1, 2):
        raise ValueError(f"force_mode must be None or in (0, 1, 2), got {force_mode}")

    q_t = torch.as_tensor(q_int)
    if q_t.ndim != 2:
        raise ValueError(f"q_int must be 2D [N, K], got shape {tuple(q_t.shape)}")
    target_dev = device if device is not None else q_t.device
    q_np = q_t.detach().to("cpu", dtype=torch.int32).numpy()
    rows, cols = q_np.shape
    num_kb = (cols + k_group - 1) // k_group if (rows and cols) else 0
    wpb = k_group // 8

    if rows == 0 or cols == 0:
        return EscapeInt7V2GpuWeight(
            main_plane=torch.empty((rows, 0, wpb), dtype=torch.uint32, device=target_dev),
            escape_values=torch.zeros((4,), dtype=torch.uint8, device=target_dev),
            offset_page_bases=torch.zeros((1,), dtype=torch.uint32, device=target_dev),
            offset_local_u16=torch.zeros((1,), dtype=torch.uint16, device=target_dev),
            row_scale=torch.as_tensor(
                row_scale, dtype=torch.float32, device=target_dev
            ).contiguous(),
            out_features=rows,
            in_features=cols,
            k_group=k_group,
            input_scale=(
                torch.as_tensor(input_scale, dtype=torch.bfloat16, device=target_dev).contiguous()
                if input_scale is not None
                else None
            ),
        )

    pad_cols = num_kb * k_group
    if pad_cols != cols:
        q_pad = np.zeros((rows, pad_cols), dtype=np.int32)
        q_pad[:, :cols] = q_np
    else:
        q_pad = q_np

    # Build main_plane: [-7..7] -> v & 0xF, else 0x8 sentinel
    is_esc = (q_pad < -7) | (q_pad > 7)
    nibs = np.where(is_esc, ESCAPE_SENTINEL_NIBBLE, q_pad & 0xF).astype(np.uint32)
    nibs_w = nibs.reshape(rows, num_kb, wpb, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape(1, 1, 1, 8)
    mp_np = np.bitwise_or.reduce(nibs_w << shifts, axis=-1).astype(np.uint32)

    # Map escaped magnitudes to exact FP8-E4M3 LUT7 LSB-sign codes: c = (j << 1) | neg
    mag_lut = np.asarray(ESCAPE_INT7_MAG_TO_POS_IDX, dtype=np.int32)

    q_blk = q_pad.reshape(rows * num_kb, k_group)
    esc_blk = is_esc.reshape(rows * num_kb, k_group)
    num_blocks = rows * num_kb

    # Per-block escape counts and required mode
    esc_counts = esc_blk.sum(axis=1, dtype=np.int32)
    abs_blk = np.where(esc_blk, np.abs(q_blk), 0)
    max_abs = abs_blk.max(axis=1)
    if force_mode is not None:
        blk_modes = np.full(num_blocks, int(force_mode), dtype=np.uint32)
        req_modes = np.where(max_abs <= 15, 0, np.where(max_abs <= 30, 1, 2))
        if np.any(req_modes > int(force_mode)):
            raise ValueError(f"force_mode={force_mode} too narrow for max |q|={int(max_abs.max())}")
    else:
        blk_modes = np.where(max_abs <= 15, 0, np.where(max_abs <= 30, 1, 2)).astype(np.uint32)

    bit_widths = np.array(TAIL_MODE_TO_BITS, dtype=np.int32)[blk_modes]
    blk_byte_counts = (esc_counts * bit_widths + 7) // 8
    cum_bytes = np.empty(num_blocks + 1, dtype=np.uint64)
    cum_bytes[0] = 0
    np.cumsum(blk_byte_counts, out=cum_bytes[1:])
    logical_len = int(cum_bytes[-1])
    padded_len = padded_varstream_byte_len(logical_len)

    # Hierarchical 64-block/page fused offsets
    num_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    page_starts = np.arange(num_pages, dtype=np.int64) * ESCAPE_V2_PAGE_BLOCKS
    page_bases = cum_bytes[page_starts].astype(np.uint32)
    blk_page_ids = np.arange(num_blocks + 1, dtype=np.int64) // ESCAPE_V2_PAGE_BLOCKS
    local_bytes = (cum_bytes - page_bases[blk_page_ids].astype(np.uint64)).astype(np.uint16)
    local_u16 = local_bytes.copy()
    local_u16[:-1] |= blk_modes.astype(np.uint16) << ESCAPE_V2_MODE_SHIFT

    # Vectorized per-mode bit packing into escape_values
    esc_buf = np.zeros(padded_len, dtype=np.uint8)
    all_esc_vals = q_blk[esc_blk]
    all_esc_mags = np.abs(all_esc_vals)
    pos_j = mag_lut[all_esc_mags]
    if np.any(pos_j < 0):
        raise ValueError("Escaped weight magnitude not on FP8-E4M3 LUT7 grid")
    all_codes = ((pos_j << 1) | (all_esc_vals < 0).astype(np.int32)).astype(np.uint64)

    # Pack block-by-block using vectorized shift-OR over chunks of 8 codes (or per block)
    esc_offsets = np.empty(num_blocks + 1, dtype=np.int64)
    esc_offsets[0] = 0
    np.cumsum(esc_counts, out=esc_offsets[1:])

    # Fast grouped packing by bit_width (4, 5, 6)
    for w_bits in (4, 5, 6):
        mode_id = w_bits - 4
        b_indices = np.flatnonzero((blk_modes == mode_id) & (esc_counts > 0))
        if b_indices.size == 0:
            continue
        if w_bits == 4:
            for bi in b_indices:
                c = all_codes[esc_offsets[bi] : esc_offsets[bi + 1]].astype(np.uint8)
                n = c.size
                out_s = int(cum_bytes[bi])
                if n & 1:
                    c = np.append(c, np.uint8(0))
                esc_buf[out_s : out_s + (c.size >> 1)] = c[0::2] | (c[1::2] << 4)
        else:
            # Pack 8 codes -> w_bits bytes at once using uint64 accumulator
            for bi in b_indices:
                c = all_codes[esc_offsets[bi] : esc_offsets[bi + 1]]
                n = c.size
                out_s = int(cum_bytes[bi])
                n_bytes = int(blk_byte_counts[bi])
                pad_n = ((n + 7) // 8) * 8
                if pad_n != n:
                    c_pad = np.zeros(pad_n, dtype=np.uint64)
                    c_pad[:n] = c
                else:
                    c_pad = c
                c8 = c_pad.reshape(-1, 8)
                sh8 = (np.arange(8, dtype=np.uint64) * w_bits).reshape(1, 8)
                packed_u64 = np.bitwise_or.reduce(c8 << sh8, axis=1)
                raw_bytes = packed_u64.view(np.uint8).reshape(-1, 8)[:, :w_bits].reshape(-1)
                esc_buf[out_s : out_s + n_bytes] = raw_bytes[:n_bytes]

    rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=target_dev).contiguous()
    is_t = (
        torch.as_tensor(input_scale, dtype=torch.bfloat16, device=target_dev).contiguous()
        if input_scale is not None
        else None
    )
    return EscapeInt7V2GpuWeight(
        main_plane=torch.from_numpy(mp_np).to(device=target_dev).contiguous(),
        escape_values=torch.from_numpy(esc_buf).to(device=target_dev).contiguous(),
        offset_page_bases=torch.from_numpy(page_bases).to(device=target_dev).contiguous(),
        offset_local_u16=torch.from_numpy(local_u16).to(device=target_dev).contiguous(),
        row_scale=rs_t,
        out_features=rows,
        in_features=cols,
        k_group=k_group,
        input_scale=is_t,
    )


def unpack_escape_int7_v2_from_gpu(
    packed: EscapeInt7V2GpuWeight,
    *,
    dequantize: bool = False,
    apply_input_scale: bool = False,
) -> torch.Tensor:
    """Reference unpacker (and optional FP32 dequantizer) for ``EscapeInt7V2GpuWeight``.

    Decodes the 64-block/page fused ``offset_page_bases`` + ``offset_local_u16`` and per-block
    byte-aligned 4/5/6-bit LSB-sign ``escape_values`` stream on CPU or CUDA.
    Returns ``[N, K]`` ``int8`` when ``dequantize=False``, or ``float32`` when ``dequantize=True``.
    """
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_POS_LUT32  # noqa: PLC0415
    from bitloom_core.format_v2 import (  # noqa: PLC0415
        ESCAPE_V2_LOCAL_MASK,
        ESCAPE_V2_MODE_SHIFT,
        ESCAPE_V2_PAGE_BLOCKS,
        padded_varstream_byte_len,
    )

    n_rows = packed.out_features
    k_cols = packed.in_features
    device = packed.main_plane.device
    if n_rows == 0 or k_cols == 0:
        dtype = torch.float32 if dequantize else torch.int8
        return torch.empty((n_rows, k_cols), dtype=dtype, device=device)

    num_kb = int(packed.main_plane.shape[1])
    k_group = packed.k_group
    num_blocks = n_rows * num_kb
    expected_locals = num_blocks + 1
    expected_pages = (num_blocks // ESCAPE_V2_PAGE_BLOCKS) + 1
    if int(packed.offset_local_u16.numel()) != expected_locals:
        raise ValueError(
            f"offset_local_u16 length ({int(packed.offset_local_u16.numel())}) != {expected_locals}"
        )
    if int(packed.offset_page_bases.numel()) != expected_pages:
        raise ValueError(
            f"offset_page_bases length ({int(packed.offset_page_bases.numel())}) "
            f"!= {expected_pages}"
        )

    words_i64 = packed.main_plane.to(torch.int64)
    shifts = torch.arange(8, device=device, dtype=torch.int64) * 4
    nibbles = ((words_i64.unsqueeze(-1) >> shifts) & 0xF).reshape(num_blocks, k_group)
    signed = torch.where(nibbles >= 8, nibbles - 16, nibbles)
    is_esc = nibbles == ESCAPE_SENTINEL_NIBBLE

    pb_i64 = packed.offset_page_bases.to(torch.int64)
    loc_i64 = packed.offset_local_u16.to(torch.int64)
    entry_pages = torch.arange(num_blocks + 1, device=device, dtype=torch.int64) // (
        ESCAPE_V2_PAGE_BLOCKS
    )
    flat_bytes = pb_i64[entry_pages] + (loc_i64 & ESCAPE_V2_LOCAL_MASK)
    modes = loc_i64[:-1] >> ESCAPE_V2_MODE_SHIFT
    if bool((modes > 2).any().item()):
        raise ValueError("Reserved escape_int7_v2 tail mode 3 encountered")
    if int((loc_i64[-1] >> ESCAPE_V2_MODE_SHIFT).item()) != 0:
        raise ValueError("Tail sentinel offset_local_u16[-1] must have mode 0")

    logical_len = int(flat_bytes[-1].item())
    expected_ev_len = padded_varstream_byte_len(logical_len)
    if int(packed.escape_values.numel()) != expected_ev_len:
        raise ValueError(
            f"escape_values length ({int(packed.escape_values.numel())}) != "
            f"padded_varstream_byte_len({logical_len}) ({expected_ev_len})"
        )

    blk_counts = is_esc.sum(dim=-1, dtype=torch.int64)
    blk_widths = modes + 4
    expected_blk_bytes = (blk_counts * blk_widths + 7) // 8
    actual_blk_bytes = flat_bytes[1:] - flat_bytes[:-1]
    if not bool(torch.equal(expected_blk_bytes, actual_blk_bytes)):
        raise ValueError("escape_int7_v2 block byte lengths mismatch main_plane escape counts")

    total_esc = int(blk_counts.sum().item())
    if total_esc > 0:
        blk_starts = flat_bytes[:-1]
        blk_code_starts = torch.zeros((num_blocks,), dtype=torch.int64, device=device)
        if num_blocks > 1:
            torch.cumsum(blk_counts[:-1], dim=0, out=blk_code_starts[1:])

        blk_ids = torch.repeat_interleave(
            torch.arange(num_blocks, device=device, dtype=torch.int64), blk_counts
        )
        pos_in_blk = (
            torch.arange(total_esc, device=device, dtype=torch.int64) - (blk_code_starts[blk_ids])
        )
        w_el = blk_widths[blk_ids]
        bit_pos = (blk_starts[blk_ids] << 3) + pos_in_blk * w_el
        byte_idx = bit_pos >> 3
        bit_shift = bit_pos & 7
        ev_i64 = packed.escape_values.to(torch.int64)
        pair = ev_i64[byte_idx] | (ev_i64[byte_idx + 1] << 8)
        masks = (1 << w_el) - 1
        codes = (pair >> bit_shift) & masks

        # LSB-sign code: c = (j << 1) | neg
        pos_lut = torch.tensor(ESCAPE_INT7_POS_LUT32, dtype=torch.int64, device=device)
        mags = pos_lut[codes >> 1]
        esc_vals = torch.where((codes & 1) != 0, -mags, mags)

        unpacked_blk = signed.clone()
        unpacked_blk[is_esc] = esc_vals
    else:
        unpacked_blk = signed

    unpacked = unpacked_blk.reshape(n_rows, num_kb * k_group)[:, :k_cols]
    if dequantize:
        deq = unpacked.to(torch.float32) * packed.row_scale.to(torch.float32).unsqueeze(1)
        if apply_input_scale and packed.input_scale is not None:
            deq = deq * packed.input_scale.to(device=device, dtype=torch.float32).unsqueeze(0)
        return deq
    return unpacked.to(torch.int8).contiguous()


def pack_escape_int7_v2_moe_for_gpu(
    q_3d: Any,
    row_scale_2d: Any,
    *,
    k_group: int = 256,
    input_scale_2d: Any | None = None,
    device: Any | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Pack a 3D ``[E_b, N, K]`` integer MoE tensor into Format v2 3D MoE GPU tensors.

    Returns ``(main_plane, escape_values, offset_page_bases, offset_local_u16, row_scale,
    input_scale)`` using a flat 64-block/page ``HierarchicalOffsets`` over ``E_b * N * kb``.
    """
    import torch  # noqa: PLC0415

    q_t = torch.as_tensor(q_3d)
    if q_t.ndim != 3:
        raise ValueError(f"q_3d must be 3D [E_b, N, K], got shape {tuple(q_t.shape)}")
    e_b, n_rows, k_cols = int(q_t.shape[0]), int(q_t.shape[1]), int(q_t.shape[2])
    target_dev = device if device is not None else q_t.device
    rs_t = torch.as_tensor(row_scale_2d, dtype=torch.float32, device=target_dev).contiguous()
    if tuple(rs_t.shape) != (e_b, n_rows):
        raise ValueError(f"row_scale_2d shape {tuple(rs_t.shape)} != ({e_b}, {n_rows})")
    is_t: torch.Tensor | None = None
    if input_scale_2d is not None:
        is_t = torch.as_tensor(input_scale_2d, dtype=torch.bfloat16, device=target_dev).contiguous()
        if tuple(is_t.shape) != (e_b, k_cols):
            raise ValueError(f"input_scale_2d shape {tuple(is_t.shape)} != ({e_b}, {k_cols})")

    words_per_block = k_group // 8
    num_kb = (k_cols + k_group - 1) // k_group if (n_rows > 0 and k_cols > 0) else 0
    if e_b == 0 or n_rows == 0 or k_cols == 0:
        return (
            torch.empty(
                (e_b, n_rows, num_kb, words_per_block), dtype=torch.uint32, device=target_dev
            ),
            torch.zeros((4,), dtype=torch.uint8, device=target_dev),
            torch.zeros((1,), dtype=torch.uint32, device=target_dev),
            torch.zeros((1,), dtype=torch.uint16, device=target_dev),
            rs_t,
            is_t,
        )

    packed_2d = pack_escape_int7_v2_for_gpu(
        q_t.reshape(e_b * n_rows, k_cols),
        rs_t.reshape(e_b * n_rows),
        k_group=k_group,
        device=target_dev,
    )
    mp_4d = packed_2d.main_plane.reshape(e_b, n_rows, num_kb, words_per_block).contiguous()
    return (
        mp_4d,
        packed_2d.escape_values,
        packed_2d.offset_page_bases,
        packed_2d.offset_local_u16,
        rs_t,
        is_t,
    )


def escape_int7_v2_gemm(
    x: torch.Tensor,
    weight: EscapeInt7V2GpuWeight | torch.Tensor,
    escape_values: torch.Tensor | None = None,
    offset_page_bases: torch.Tensor | None = None,
    offset_local_u16: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    variant: int = 3,
) -> torch.Tensor:
    """Execute fused WxA16 Format v2 ``escape_int7_v2`` GEMM (``variant``: 1=E1, 2=E2, 3=E3)."""
    import torch  # noqa: PLC0415

    from bitloom_kernels.ops import ensure_escape_int6_ops_registered  # noqa: PLC0415

    ensure_escape_int6_ops_registered()

    eff_input_scale: torch.Tensor | None = input_scale
    if isinstance(weight, EscapeInt7V2GpuWeight):
        main_plane = weight.main_plane
        esc_vals = weight.escape_values
        pb_t = weight.offset_page_bases
        loc_t = weight.offset_local_u16
        scales = weight.row_scale
        if eff_input_scale is None:
            eff_input_scale = weight.input_scale
    else:
        if (
            escape_values is None
            or offset_page_bases is None
            or offset_local_u16 is None
            or row_scale is None
        ):
            raise TypeError(
                "escape_int7_v2_gemm expects either (x, EscapeInt7V2GpuWeight) or "
                "(x, main_plane, escape_values, offset_page_bases, offset_local_u16, "
                "row_scale[, input_scale])"
            )
        main_plane = weight
        esc_vals = escape_values
        pb_t = offset_page_bases
        loc_t = offset_local_u16
        scales = row_scale

    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(
            f"x must have at least 2 dimensions [..., K], got shape {tuple(orig_shape)}"
        )
    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    sc: torch.Tensor | None = None
    if eff_input_scale is not None:
        sc = (
            eff_input_scale
            if eff_input_scale.dtype == torch.bfloat16
            else eff_input_scale.to(dtype=torch.bfloat16)
        )
        if not sc.is_contiguous():
            sc = sc.contiguous()

    if x_bf16.ndim == 2:
        x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        return torch.ops.bitloom.escape_int7_v2_gemm(
            x_2d, main_plane, esc_vals, pb_t, loc_t, scales, sc, int(variant)
        )

    x_2d = x_bf16.reshape(-1, orig_shape[-1]).contiguous()
    y_2d = torch.ops.bitloom.escape_int7_v2_gemm(
        x_2d, main_plane, esc_vals, pb_t, loc_t, scales, sc, int(variant)
    )
    return y_2d.reshape(*orig_shape[:-1], main_plane.shape[0])


def escape_int7_v2_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    offset_page_bases: torch.Tensor,
    offset_local_u16: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    out: torch.Tensor | None = None,
    skip_invalid_zero: bool = False,
    prebuilt_groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    use_pairs_as_tokens: bool = False,
) -> torch.Tensor:
    """Execute fused WxA16 Format v2 ``escape_int7_v2`` 3D MoE GEMM (delegates to ``ops.py``)."""
    from bitloom_kernels.ops import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm as _ops_escape_int7_v2_moe_gemm,
    )

    return _ops_escape_int7_v2_moe_gemm(
        x,
        slot_ids,
        main_plane,
        escape_values,
        offset_page_bases,
        offset_local_u16,
        row_scale,
        input_scale=input_scale,
        token_indices=token_indices,
        top_k=top_k,
        out=out,
        skip_invalid_zero=skip_invalid_zero,
        prebuilt_groups=prebuilt_groups,
        use_pairs_as_tokens=use_pairs_as_tokens,
    )
