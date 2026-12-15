"""MoE Python op wrappers for BitLoom fused WxA16 kernels.

All PyTorch imports are deferred to keep the pure-CPU workspace gate free of `torch`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _ensure_escape_int6_ready() -> None:
    import bitloom_kernels.ops as _ops  # noqa: PLC0415

    if not _ops._OPS_READY:
        _ops.ensure_escape_int6_ops_registered()


def escape_int6_moe_build_groups(
    slot_ids: torch.Tensor,
    num_experts: int,
    *,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    num_tokens: int = -1,
    hit_counter: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build device-side expert-deduplicated MoE routing groups once for w13 + w2 reuse.

    Returns `(active_experts, group_offsets, sorted_pairs, sorted_tokens, meta_counts)` as
    zero-copy slices of a single contiguous int32 workspace (100% CUDA-Graph-Safe, zero host sync).
    """
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    slots = slot_ids if slot_ids.dtype == torch.int32 else slot_ids.to(torch.int32)
    if not slots.is_contiguous():
        slots = slots.contiguous()

    tok_idx: torch.Tensor | None = None
    if token_indices is not None:
        tok_idx = (
            token_indices if token_indices.dtype == torch.int32 else token_indices.to(torch.int32)
        )
        if not tok_idx.is_contiguous():
            tok_idx = tok_idx.contiguous()

    return torch.ops.bitloom.escape_int6_moe_build_groups(
        slots, int(num_experts), tok_idx, int(top_k), int(num_tokens), hit_counter
    )


def escape_int6_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    logical_bits: int = 7,
    escape_value_bits: int | None = None,
    out: torch.Tensor | None = None,
    skip_invalid_zero: bool = False,
    prebuilt_groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    use_pairs_as_tokens: bool = False,
) -> torch.Tensor:
    """Execute homogeneous masked indexed `escape_int6/7 -> BF16` MoE GEMM (`[P, N]`).

    Slots with `slot_ids[p] < 0` exit uniformly at CTA start (writing `0` unless
    `skip_invalid_zero=True`, with zero HBM weight reads), keeping execution 100%
    CUDA-Graph-Safe without dynamic host branching.
    Automatically dispatches `escape_value_bits=6` (`uint8` packed 6-bit escape stream) to
    `bitloom::escape_int6_esc6_moe_gemm` while keeping `escape_value_bits=8` (`int8`) on the
    frozen 9-arg `bitloom::escape_int6_moe_gemm` operator. When `out`, `skip_invalid_zero`, or
    `prebuilt_groups` is provided, dispatches to the `*_out` operator for shared-buffer writes
    and single-pass routing metadata reuse.
    """
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M_in, K], got shape {tuple(x.shape)}")

    eff_ev_bits = (
        (6 if escape_values.dtype == torch.uint8 else 8)
        if escape_value_bits is None
        else int(escape_value_bits)
    )
    eff_logical_bits = int(logical_bits)
    if eff_ev_bits not in (6, 8):
        raise ValueError(f"escape_value_bits must be 6 or 8, got {eff_ev_bits}")
    if eff_logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {eff_logical_bits}")

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    slots = slot_ids if slot_ids.dtype == torch.int32 else slot_ids.to(torch.int32)
    if not slots.is_contiguous():
        slots = slots.contiguous()

    sc: torch.Tensor | None = None
    if input_scale is not None:
        sc = input_scale if input_scale.dtype == torch.bfloat16 else input_scale.to(torch.bfloat16)
        if not sc.is_contiguous():
            sc = sc.contiguous()

    tok_idx: torch.Tensor | None = None
    if token_indices is not None:
        tok_idx = (
            token_indices if token_indices.dtype == torch.int32 else token_indices.to(torch.int32)
        )
        if not tok_idx.is_contiguous():
            tok_idx = tok_idx.contiguous()

    use_out_op = out is not None or skip_invalid_zero or prebuilt_groups is not None
    if use_out_op:
        out_buf = (
            out
            if out is not None
            else torch.empty(
                (slots.shape[0], main_plane.shape[1]), dtype=x_2d.dtype, device=x_2d.device
            )
        )
        if prebuilt_groups is not None:
            ae, go, sp, st, mc = prebuilt_groups
            eff_st = sp if use_pairs_as_tokens else st
        else:
            ae = go = sp = eff_st = mc = None
        if eff_ev_bits == 6:
            return torch.ops.bitloom.escape_int6_esc6_moe_gemm_out(
                x_2d,
                slots,
                main_plane,
                escape_values,
                block_escape_offsets,
                row_scale,
                out_buf,
                sc,
                tok_idx,
                int(top_k),
                eff_logical_bits,
                bool(skip_invalid_zero),
                ae,
                go,
                sp,
                eff_st,
                mc,
            )
        return torch.ops.bitloom.escape_int6_moe_gemm_out(
            x_2d,
            slots,
            main_plane,
            escape_values,
            block_escape_offsets,
            row_scale,
            out_buf,
            sc,
            tok_idx,
            int(top_k),
            bool(skip_invalid_zero),
            ae,
            go,
            sp,
            eff_st,
            mc,
        )

    if eff_ev_bits == 6:
        return torch.ops.bitloom.escape_int6_esc6_moe_gemm(
            x_2d,
            slots,
            main_plane,
            escape_values,
            block_escape_offsets,
            row_scale,
            sc,
            tok_idx,
            int(top_k),
            eff_logical_bits,
        )

    return torch.ops.bitloom.escape_int6_moe_gemm(
        x_2d,
        slots,
        main_plane,
        escape_values,
        block_escape_offsets,
        row_scale,
        sc,
        tok_idx,
        int(top_k),
    )


def escape_int6_esc6_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    main_plane: torch.Tensor,
    escape_values: torch.Tensor,
    block_escape_offsets: torch.Tensor,
    row_scale: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    logical_bits: int = 7,
    out: torch.Tensor | None = None,
    skip_invalid_zero: bool = False,
    prebuilt_groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    use_pairs_as_tokens: bool = False,
) -> torch.Tensor:
    """Explicit convenience entrypoint for compact `escape_value_bits=6` MoE GEMM."""
    return escape_int6_moe_gemm(
        x,
        slot_ids,
        main_plane,
        escape_values,
        block_escape_offsets,
        row_scale,
        input_scale=input_scale,
        token_indices=token_indices,
        top_k=top_k,
        logical_bits=logical_bits,
        escape_value_bits=6,
        out=out,
        skip_invalid_zero=skip_invalid_zero,
        prebuilt_groups=prebuilt_groups,
        use_pairs_as_tokens=use_pairs_as_tokens,
    )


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
    """Execute homogeneous masked indexed Format v2 ``escape_int7_v2 -> BF16`` MoE GEMM."""
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M_in, K], got shape {tuple(x.shape)}")

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    slots = slot_ids if slot_ids.dtype == torch.int32 else slot_ids.to(torch.int32)
    if not slots.is_contiguous():
        slots = slots.contiguous()

    sc: torch.Tensor | None = None
    if input_scale is not None:
        sc = input_scale if input_scale.dtype == torch.bfloat16 else input_scale.to(torch.bfloat16)
        if not sc.is_contiguous():
            sc = sc.contiguous()

    tok_idx: torch.Tensor | None = None
    eff_top_k = int(top_k)
    if use_pairs_as_tokens:
        tok_idx = None
        eff_top_k = 1
    elif token_indices is not None:
        tok_idx = (
            token_indices if token_indices.dtype == torch.int32 else token_indices.to(torch.int32)
        )
        if not tok_idx.is_contiguous():
            tok_idx = tok_idx.contiguous()

    use_out_op = out is not None or skip_invalid_zero or prebuilt_groups is not None
    if use_out_op:
        out_buf = (
            out
            if out is not None
            else torch.empty(
                (slots.shape[0], main_plane.shape[1]), dtype=x_2d.dtype, device=x_2d.device
            )
        )
        if prebuilt_groups is not None:
            ae, go, sp, st, mc = prebuilt_groups
            eff_st = sp if use_pairs_as_tokens else st
        else:
            ae = go = sp = eff_st = mc = None
        return torch.ops.bitloom.escape_int7_v2_moe_gemm_out(
            x_2d,
            slots,
            main_plane,
            escape_values,
            offset_page_bases,
            offset_local_u16,
            row_scale,
            out_buf,
            sc,
            tok_idx,
            eff_top_k,
            bool(skip_invalid_zero),
            ae,
            go,
            sp,
            eff_st,
            mc,
        )

    return torch.ops.bitloom.escape_int7_v2_moe_gemm(
        x_2d,
        slots,
        main_plane,
        escape_values,
        offset_page_bases,
        offset_local_u16,
        row_scale,
        sc,
        tok_idx,
        eff_top_k,
    )


def bf16_indexed_moe_gemm(
    x: torch.Tensor,
    slot_ids: torch.Tensor,
    weight: torch.Tensor,
    *,
    token_indices: torch.Tensor | None = None,
    top_k: int = 1,
    hit_counter: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    skip_invalid_zero: bool = False,
    prebuilt_groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    use_pairs_as_tokens: bool = False,
) -> torch.Tensor:
    """Execute predicated fixed-slot BF16 Super Expert MoE GEMM (`[P, N]`).

    Slots with `slot_ids[p] < 0` exit uniformly at CTA start (writing `0` unless
    `skip_invalid_zero=True`, with zero Super Expert HBM weight reads and zero host sync).
    """
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M_in, K], got shape {tuple(x.shape)}")

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    x_2d = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
    w_bf16 = weight if weight.dtype == torch.bfloat16 else weight.to(torch.bfloat16)
    if not w_bf16.is_contiguous():
        w_bf16 = w_bf16.contiguous()

    slots = slot_ids if slot_ids.dtype == torch.int32 else slot_ids.to(torch.int32)
    if not slots.is_contiguous():
        slots = slots.contiguous()

    tok_idx: torch.Tensor | None = None
    eff_top_k = int(top_k)
    if use_pairs_as_tokens:
        tok_idx = None
        eff_top_k = 1
    elif token_indices is not None:
        tok_idx = (
            token_indices if token_indices.dtype == torch.int32 else token_indices.to(torch.int32)
        )
        if not tok_idx.is_contiguous():
            tok_idx = tok_idx.contiguous()

    use_out_op = out is not None or skip_invalid_zero or prebuilt_groups is not None
    if use_out_op:
        out_buf = (
            out
            if out is not None
            else torch.empty(
                (slots.shape[0], w_bf16.shape[1]), dtype=x_2d.dtype, device=x_2d.device
            )
        )
        if prebuilt_groups is not None:
            ae, go, sp, st, mc = prebuilt_groups
            eff_st = sp if use_pairs_as_tokens else st
        else:
            ae = go = sp = eff_st = mc = None
        return torch.ops.bitloom.bf16_indexed_moe_gemm_out(
            x_2d,
            slots,
            w_bf16,
            out_buf,
            tok_idx,
            eff_top_k,
            hit_counter,
            bool(skip_invalid_zero),
            ae,
            go,
            sp,
            eff_st,
            mc,
        )

    return torch.ops.bitloom.bf16_indexed_moe_gemm(
        x_2d,
        slots,
        w_bf16,
        tok_idx,
        eff_top_k,
        hit_counter,
    )


_MOE_ACT_NAME_TO_ID: dict[str, int] = {"silu": 0, "gelu_tanh": 1, "gelu": 2}


def moe_route_prepare(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    backbone_slot_map: torch.Tensor,
    super_slot_map: torch.Tensor,
    per_expert_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused single-kernel MoE route split + per-expert weight scaling (CUDA-Graph-Safe)."""
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    return torch.ops.bitloom.moe_route_prepare(
        topk_ids, topk_weights, backbone_slot_map, super_slot_map, per_expert_scale
    )


def moe_gated_act(
    gu: torch.Tensor,
    activation: str = "silu",
    w2_input_scale: torch.Tensor | None = None,
    backbone_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused single-kernel MoE gated activation `[P, 2*I] -> [P, I]` BF16 with optional W2 scale."""
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    act_id = _MOE_ACT_NAME_TO_ID.get(activation)
    if act_id is None:
        raise ValueError(f"Unsupported MoE activation: {activation!r}")
    return torch.ops.bitloom.moe_gated_act(gu, act_id, w2_input_scale, backbone_slots)


def moe_weighted_combine(
    b_out: torch.Tensor,
    s_out: torch.Tensor | None,
    eff_weights: torch.Tensor,
    top_k: int,
    *,
    backbone_slots: torch.Tensor | None = None,
    super_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused single-kernel MoE backbone+super add & FP32 weighted sum `[P, H] -> [M, H]` BF16."""
    _ensure_escape_int6_ready()

    import torch  # noqa: PLC0415

    return torch.ops.bitloom.moe_weighted_combine(
        b_out, s_out, eff_weights, int(top_k), backbone_slots, super_slots
    )
