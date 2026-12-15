"""Reverse MoE forward dispatch (CUDA routed, built-in shared, chunked execution, and apply)."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any

from bitloom_vllm._moe_lut4_silver import (
    apply_lut4_silver_moe_routed_cuda,
)
from bitloom_vllm._moe_lut5 import (
    apply_lut5_builtin_shared,
    apply_lut5_moe_routed_cuda,
)
from bitloom_vllm._moe_policy import (
    ReverseMoEPartition,
    _Afp8MoePrebuiltCaps,
    _apply_gated_activation,
    _cpu_dequant_linear,
    _cpu_dequant_linear_v2,
    _detect_afp8_moe_prebuilt_caps,
    _gated_bf16_mlp,
    _get_moe_afp8_min_m,
    _moe_v2_afp8_shape_ok,
    _resolve_moe_chunk_size,
    _run_moe_gated_act_with_optional_scale,
    _should_use_moe_routed_afp8,
)
from bitloom_vllm.compat.vllm_v1 import (
    apply_external_shared_experts,
    select_experts,
)
from bitloom_vllm.linear import _validate_wxa16_activation

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("bitloom_vllm.moe")


def _moe_facade(name: str) -> Any:
    return getattr(sys.modules["bitloom_vllm.moe"], name)


def _moe_apply_routed_cuda(
    self,
    layer: Any,
    x_2d: torch.Tensor,
    backbone_slots: torch.Tensor,
    super_slots: torch.Tensor,
    num_topk: int,
    *,
    activation: str = "silu",
    eff_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    import torch

    afp8_escape_int7_v2_moe_gemm = _moe_facade("afp8_escape_int7_v2_moe_gemm")
    bf16_indexed_moe_gemm = _moe_facade("bf16_indexed_moe_gemm")
    escape_int6_moe_build_groups = _moe_facade("escape_int6_moe_build_groups")
    escape_int6_moe_gemm = _moe_facade("escape_int6_moe_gemm")
    escape_int7_v2_moe_gemm = _moe_facade("escape_int7_v2_moe_gemm")
    moe_gated_act = _moe_facade("moe_gated_act")
    moe_weighted_combine = _moe_facade("moe_weighted_combine")

    partition: ReverseMoEPartition = layer.bitloom_partition
    num_pairs = int(backbone_slots.shape[0])
    hidden_size = int(layer.bitloom_hidden_size)
    e_b = len(partition.backbone_expert_ids)
    m_s = len(partition.super_expert_ids)
    eff_logical_bits = int(getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits))
    use_fused_glue = not torch.is_grad_enabled()

    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    if not x_bf16.is_contiguous():
        x_bf16 = x_bf16.contiguous()

    if getattr(layer, "bitloom_backbone_mode", None) == "lut4_silver":
        return apply_lut4_silver_moe_routed_cuda(
            self,
            layer,
            x_bf16,
            backbone_slots,
            super_slots,
            num_topk,
            activation=activation,
            eff_weights=eff_weights,
            bf16_indexed_moe_gemm=bf16_indexed_moe_gemm,
            escape_int6_moe_build_groups=escape_int6_moe_build_groups,
            moe_gated_act=moe_gated_act,
            moe_weighted_combine=moe_weighted_combine,
        )

    if getattr(layer, "bitloom_backbone_mode", None) == "lut5_sel":
        return apply_lut5_moe_routed_cuda(
            self,
            layer,
            x_bf16,
            backbone_slots,
            super_slots,
            num_topk,
            activation=activation,
            eff_weights=eff_weights,
            bf16_indexed_moe_gemm=bf16_indexed_moe_gemm,
            escape_int6_moe_build_groups=escape_int6_moe_build_groups,
            moe_gated_act=moe_gated_act,
            moe_weighted_combine=moe_weighted_combine,
        )

    if eff_weights is not None and use_fused_glue:
        if e_b == 0 and m_s == 0:
            return torch.zeros(
                (int(x_2d.shape[0]), hidden_size),
                dtype=torch.bfloat16,
                device=x_2d.device,
            )

        inter_size = int(layer.bitloom_intermediate_size)
        m_in = int(x_bf16.shape[0])
        backbone_mode = getattr(layer, "bitloom_backbone_mode", "escape_int6")

        e_total_est = max(int(getattr(layer, "bitloom_num_experts", 0) or 0), e_b)
        use_afp8_v2 = (
            backbone_mode == "escape_int7_v2"
            and e_b > 0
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
        afp8_prebuilt_caps = (
            _detect_afp8_moe_prebuilt_caps(afp8_escape_int7_v2_moe_gemm)
            if use_afp8_v2
            else _Afp8MoePrebuiltCaps()
        )
        afp8_use_out_buf = bool(
            use_afp8_v2
            and afp8_prebuilt_caps.supports_prebuilt
            and afp8_prebuilt_caps.supports_out
            and afp8_prebuilt_caps.supports_skip_invalid_zero
        )

        gu: torch.Tensor
        if not use_afp8_v2 or afp8_use_out_buf:
            gu = torch.empty(
                (num_pairs, 2 * inter_size), dtype=torch.bfloat16, device=x_bf16.device
            )

        b_prebuilt = None
        if e_b > 0 and e_b <= 512 and num_pairs >= 1:
            if use_afp8_v2:
                if afp8_prebuilt_caps.supports_prebuilt:
                    b_prebuilt = escape_int6_moe_build_groups(
                        backbone_slots,
                        e_b,
                        top_k=num_topk,
                        num_tokens=m_in,
                    )
            elif backbone_mode == "escape_int7_v2":
                min_p_for_grouped = getattr(layer, "_bitloom_b_grouped_min_p", None)
                if min_p_for_grouped is None:
                    shape_ok = _moe_v2_afp8_shape_ok(layer, hidden_size, inter_size)
                    min_p_for_grouped = 33 if shape_ok else (1 << 30)
                    layer._bitloom_b_grouped_min_p = min_p_for_grouped
                if num_pairs >= min_p_for_grouped:
                    b_prebuilt = escape_int6_moe_build_groups(
                        backbone_slots,
                        e_b,
                        top_k=num_topk,
                        num_tokens=m_in,
                    )
            elif backbone_mode == "escape_int6":
                min_p_for_grouped = getattr(layer, "_bitloom_b_grouped_min_p", None)
                if min_p_for_grouped is None:
                    w13_mp = layer.bitloom_w13_main_plane
                    w2_mp = layer.bitloom_w2_main_plane
                    is_esc6 = layer.bitloom_w13_escape_values.dtype == torch.uint8
                    w13_fast = (
                        int(w13_mp.shape[3]) == 32
                        and (hidden_size & 31) == 0
                        and int(w13_mp.shape[2]) == ((hidden_size + 255) >> 8)
                    )
                    w2_fast = (
                        int(w2_mp.shape[3]) == 32
                        and (inter_size & 31) == 0
                        and int(w2_mp.shape[2]) == ((inter_size + 255) >> 8)
                    )
                    if w13_fast and w2_fast:
                        if not is_esc6:
                            min_p_for_grouped = 1
                        elif eff_logical_bits == 7:
                            min_p_for_grouped = 33
                        else:
                            min_p_for_grouped = 1 << 30
                    else:
                        min_p_for_grouped = 1 << 30
                    layer._bitloom_b_grouped_min_p = min_p_for_grouped
                if num_pairs >= min_p_for_grouped:
                    b_prebuilt = escape_int6_moe_build_groups(
                        backbone_slots,
                        e_b,
                        top_k=num_topk,
                        num_tokens=m_in,
                    )
            elif num_pairs >= 33 or not (
                e_b <= 16 and (hidden_size & 7) == 0 and (inter_size & 7) == 0
            ):
                b_prebuilt = escape_int6_moe_build_groups(
                    backbone_slots,
                    e_b,
                    top_k=num_topk,
                    num_tokens=m_in,
                )

        s_prebuilt = None
        hit_counter = getattr(layer, "bitloom_super_hit_count", None)
        if (
            m_s > 0
            and m_s <= 512
            and (
                num_pairs >= 33
                or (
                    num_pairs >= 1
                    and not (m_s <= 16 and (hidden_size & 7) == 0 and (inter_size & 7) == 0)
                )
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
            if backbone_mode == "escape_int7_v2":
                if use_afp8_v2:
                    if afp8_use_out_buf:
                        afp8_escape_int7_v2_moe_gemm(
                            x_bf16,
                            backbone_slots,
                            layer.bitloom_w13_main_plane,
                            layer.bitloom_w13_escape_values,
                            layer.bitloom_w13_offset_page_bases,
                            layer.bitloom_w13_offset_local_u16,
                            layer.bitloom_w13_row_scale,
                            input_scale=layer.bitloom_w13_input_scale,
                            top_k=num_topk,
                            out=gu,
                            skip_invalid_zero=True,
                            prebuilt_groups=b_prebuilt,
                        )
                    elif afp8_prebuilt_caps.supports_prebuilt:
                        gu = afp8_escape_int7_v2_moe_gemm(
                            x_bf16,
                            backbone_slots,
                            layer.bitloom_w13_main_plane,
                            layer.bitloom_w13_escape_values,
                            layer.bitloom_w13_offset_page_bases,
                            layer.bitloom_w13_offset_local_u16,
                            layer.bitloom_w13_row_scale,
                            input_scale=layer.bitloom_w13_input_scale,
                            top_k=num_topk,
                            prebuilt_groups=b_prebuilt,
                        )
                    else:
                        gu = afp8_escape_int7_v2_moe_gemm(
                            x_bf16,
                            backbone_slots,
                            layer.bitloom_w13_main_plane,
                            layer.bitloom_w13_escape_values,
                            layer.bitloom_w13_offset_page_bases,
                            layer.bitloom_w13_offset_local_u16,
                            layer.bitloom_w13_row_scale,
                            input_scale=layer.bitloom_w13_input_scale,
                            top_k=num_topk,
                        )
                else:
                    escape_int7_v2_moe_gemm(
                        x_bf16,
                        backbone_slots,
                        layer.bitloom_w13_main_plane,
                        layer.bitloom_w13_escape_values,
                        layer.bitloom_w13_offset_page_bases,
                        layer.bitloom_w13_offset_local_u16,
                        layer.bitloom_w13_row_scale,
                        input_scale=layer.bitloom_w13_input_scale,
                        top_k=num_topk,
                        out=gu,
                        skip_invalid_zero=True,
                        prebuilt_groups=b_prebuilt,
                    )
            elif backbone_mode == "escape_int6":
                escape_int6_moe_gemm(
                    x_bf16,
                    backbone_slots,
                    layer.bitloom_w13_main_plane,
                    layer.bitloom_w13_escape_values,
                    layer.bitloom_w13_block_escape_offsets,
                    layer.bitloom_w13_row_scale,
                    input_scale=layer.bitloom_w13_input_scale,
                    top_k=num_topk,
                    logical_bits=eff_logical_bits,
                    out=gu,
                    skip_invalid_zero=True,
                    prebuilt_groups=b_prebuilt,
                )
            else:
                bf16_indexed_moe_gemm(
                    x_bf16,
                    backbone_slots,
                    layer.bitloom_backbone_bf16_w13,
                    top_k=num_topk,
                    out=gu,
                    skip_invalid_zero=True,
                    prebuilt_groups=b_prebuilt,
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

        w2_scale_raw = (
            getattr(layer, "bitloom_w2_input_scale", None)
            if e_b > 0 and backbone_mode in ("escape_int7_v2", "escape_int6")
            else None
        )
        act, w2_input_scale = _run_moe_gated_act_with_optional_scale(
            gu,
            activation,
            w2_scale_raw,
            backbone_slots=backbone_slots,
            has_super_experts=m_s > 0,
        )
        del gu

        out_buf: torch.Tensor
        if not use_afp8_v2 or afp8_use_out_buf:
            out_buf = torch.empty(
                (num_pairs, hidden_size), dtype=torch.bfloat16, device=x_bf16.device
            )
        if e_b > 0:
            if backbone_mode == "escape_int7_v2":
                if use_afp8_v2:
                    if afp8_use_out_buf:
                        afp8_escape_int7_v2_moe_gemm(
                            act,
                            backbone_slots,
                            layer.bitloom_w2_main_plane,
                            layer.bitloom_w2_escape_values,
                            layer.bitloom_w2_offset_page_bases,
                            layer.bitloom_w2_offset_local_u16,
                            layer.bitloom_w2_row_scale,
                            input_scale=w2_input_scale,
                            top_k=1,
                            out=out_buf,
                            skip_invalid_zero=True,
                            prebuilt_groups=b_prebuilt,
                            use_pairs_as_tokens=True,
                        )
                    elif afp8_prebuilt_caps.supports_prebuilt:
                        out_buf = afp8_escape_int7_v2_moe_gemm(
                            act,
                            backbone_slots,
                            layer.bitloom_w2_main_plane,
                            layer.bitloom_w2_escape_values,
                            layer.bitloom_w2_offset_page_bases,
                            layer.bitloom_w2_offset_local_u16,
                            layer.bitloom_w2_row_scale,
                            input_scale=w2_input_scale,
                            top_k=1,
                            prebuilt_groups=b_prebuilt,
                            use_pairs_as_tokens=True,
                        )
                    else:
                        out_buf = afp8_escape_int7_v2_moe_gemm(
                            act,
                            backbone_slots,
                            layer.bitloom_w2_main_plane,
                            layer.bitloom_w2_escape_values,
                            layer.bitloom_w2_offset_page_bases,
                            layer.bitloom_w2_offset_local_u16,
                            layer.bitloom_w2_row_scale,
                            input_scale=w2_input_scale,
                            top_k=1,
                        )
                else:
                    escape_int7_v2_moe_gemm(
                        act,
                        backbone_slots,
                        layer.bitloom_w2_main_plane,
                        layer.bitloom_w2_escape_values,
                        layer.bitloom_w2_offset_page_bases,
                        layer.bitloom_w2_offset_local_u16,
                        layer.bitloom_w2_row_scale,
                        input_scale=w2_input_scale,
                        top_k=1,
                        out=out_buf,
                        skip_invalid_zero=True,
                        prebuilt_groups=b_prebuilt,
                        use_pairs_as_tokens=True,
                    )
            elif backbone_mode == "escape_int6":
                escape_int6_moe_gemm(
                    act,
                    backbone_slots,
                    layer.bitloom_w2_main_plane,
                    layer.bitloom_w2_escape_values,
                    layer.bitloom_w2_block_escape_offsets,
                    layer.bitloom_w2_row_scale,
                    input_scale=w2_input_scale,
                    top_k=1,
                    logical_bits=eff_logical_bits,
                    out=out_buf,
                    skip_invalid_zero=True,
                    prebuilt_groups=b_prebuilt,
                    use_pairs_as_tokens=True,
                )
            else:
                bf16_indexed_moe_gemm(
                    act,
                    backbone_slots,
                    layer.bitloom_backbone_bf16_w2,
                    top_k=1,
                    out=out_buf,
                    skip_invalid_zero=True,
                    prebuilt_groups=b_prebuilt,
                    use_pairs_as_tokens=True,
                )
            self.stats["backbone_kernel_calls"] += 2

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
            self.stats["super_kernel_calls"] += 2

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

    b_out: torch.Tensor | None = None
    if e_b > 0:
        non_fused_mode = getattr(layer, "bitloom_backbone_mode", "escape_int6")
        if non_fused_mode == "escape_int7_v2":
            inter_size_nf = int(layer.bitloom_intermediate_size)
            e_total_est_nf = max(int(getattr(layer, "bitloom_num_experts", 0) or 0), e_b)
            use_afp8_nf = e_b <= 512 and _should_use_moe_routed_afp8(
                layer,
                x_bf16.device,
                torch,
                num_pairs=num_pairs,
                num_experts=e_total_est_nf,
                hidden_size=hidden_size,
                inter_size=inter_size_nf,
            )
            afp8_nf_caps = (
                _detect_afp8_moe_prebuilt_caps(afp8_escape_int7_v2_moe_gemm)
                if use_afp8_nf
                else _Afp8MoePrebuiltCaps()
            )
            b_prebuilt_nf = (
                escape_int6_moe_build_groups(
                    backbone_slots,
                    e_b,
                    top_k=num_topk,
                    num_tokens=int(x_bf16.shape[0]),
                )
                if use_afp8_nf and afp8_nf_caps.supports_prebuilt
                else None
            )
            if use_afp8_nf:
                if b_prebuilt_nf is not None:
                    b_gu = afp8_escape_int7_v2_moe_gemm(
                        x_bf16,
                        backbone_slots,
                        layer.bitloom_w13_main_plane,
                        layer.bitloom_w13_escape_values,
                        layer.bitloom_w13_offset_page_bases,
                        layer.bitloom_w13_offset_local_u16,
                        layer.bitloom_w13_row_scale,
                        input_scale=layer.bitloom_w13_input_scale,
                        top_k=num_topk,
                        prebuilt_groups=b_prebuilt_nf,
                    )
                else:
                    b_gu = afp8_escape_int7_v2_moe_gemm(
                        x_bf16,
                        backbone_slots,
                        layer.bitloom_w13_main_plane,
                        layer.bitloom_w13_escape_values,
                        layer.bitloom_w13_offset_page_bases,
                        layer.bitloom_w13_offset_local_u16,
                        layer.bitloom_w13_row_scale,
                        input_scale=layer.bitloom_w13_input_scale,
                        top_k=num_topk,
                    )
            else:
                b_gu = escape_int7_v2_moe_gemm(
                    x_bf16,
                    backbone_slots,
                    layer.bitloom_w13_main_plane,
                    layer.bitloom_w13_escape_values,
                    layer.bitloom_w13_offset_page_bases,
                    layer.bitloom_w13_offset_local_u16,
                    layer.bitloom_w13_row_scale,
                    input_scale=layer.bitloom_w13_input_scale,
                    top_k=num_topk,
                )
            if use_fused_glue:
                b_act, w2_scale_nf = _run_moe_gated_act_with_optional_scale(
                    b_gu,
                    activation,
                    layer.bitloom_w2_input_scale,
                    backbone_slots=backbone_slots,
                    has_super_experts=False,
                )
                del b_gu
            else:
                bg, bu = b_gu.chunk(2, dim=-1)
                b_act = _apply_gated_activation(bg, bu, activation)
                w2_scale_nf = layer.bitloom_w2_input_scale
                del b_gu, bg, bu
            if use_afp8_nf:
                if b_prebuilt_nf is not None:
                    b_out = afp8_escape_int7_v2_moe_gemm(
                        b_act,
                        backbone_slots,
                        layer.bitloom_w2_main_plane,
                        layer.bitloom_w2_escape_values,
                        layer.bitloom_w2_offset_page_bases,
                        layer.bitloom_w2_offset_local_u16,
                        layer.bitloom_w2_row_scale,
                        input_scale=w2_scale_nf,
                        top_k=1,
                        prebuilt_groups=b_prebuilt_nf,
                        use_pairs_as_tokens=True,
                    )
                else:
                    b_out = afp8_escape_int7_v2_moe_gemm(
                        b_act,
                        backbone_slots,
                        layer.bitloom_w2_main_plane,
                        layer.bitloom_w2_escape_values,
                        layer.bitloom_w2_offset_page_bases,
                        layer.bitloom_w2_offset_local_u16,
                        layer.bitloom_w2_row_scale,
                        input_scale=w2_scale_nf,
                        top_k=1,
                    )
            else:
                b_out = escape_int7_v2_moe_gemm(
                    b_act,
                    backbone_slots,
                    layer.bitloom_w2_main_plane,
                    layer.bitloom_w2_escape_values,
                    layer.bitloom_w2_offset_page_bases,
                    layer.bitloom_w2_offset_local_u16,
                    layer.bitloom_w2_row_scale,
                    input_scale=w2_scale_nf,
                    top_k=1,
                )
            del b_act, b_prebuilt_nf
        elif non_fused_mode == "escape_int6":
            b_gu = escape_int6_moe_gemm(
                x_bf16,
                backbone_slots,
                layer.bitloom_w13_main_plane,
                layer.bitloom_w13_escape_values,
                layer.bitloom_w13_block_escape_offsets,
                layer.bitloom_w13_row_scale,
                input_scale=layer.bitloom_w13_input_scale,
                top_k=num_topk,
                logical_bits=eff_logical_bits,
            )
            if use_fused_glue:
                b_act, w2_scale_nf = _run_moe_gated_act_with_optional_scale(
                    b_gu,
                    activation,
                    layer.bitloom_w2_input_scale,
                    backbone_slots=backbone_slots,
                    has_super_experts=False,
                )
                del b_gu
            else:
                bg, bu = b_gu.chunk(2, dim=-1)
                b_act = _apply_gated_activation(bg, bu, activation)
                w2_scale_nf = layer.bitloom_w2_input_scale
                del b_gu, bg, bu
            b_out = escape_int6_moe_gemm(
                b_act,
                backbone_slots,
                layer.bitloom_w2_main_plane,
                layer.bitloom_w2_escape_values,
                layer.bitloom_w2_block_escape_offsets,
                layer.bitloom_w2_row_scale,
                input_scale=w2_scale_nf,
                top_k=1,
                logical_bits=eff_logical_bits,
            )
            del b_act
        else:
            b_gu = bf16_indexed_moe_gemm(
                x_bf16,
                backbone_slots,
                layer.bitloom_backbone_bf16_w13,
                top_k=num_topk,
            )
            if use_fused_glue:
                b_act = moe_gated_act(b_gu, activation)
                del b_gu
            else:
                bg, bu = b_gu.chunk(2, dim=-1)
                b_act = _apply_gated_activation(bg, bu, activation)
                del b_gu, bg, bu
            b_out = bf16_indexed_moe_gemm(
                b_act,
                backbone_slots,
                layer.bitloom_backbone_bf16_w2,
                top_k=1,
            )
            del b_act
        self.stats["backbone_kernel_calls"] += 2

    s_out: torch.Tensor | None = None
    if m_s > 0:
        s_gu = bf16_indexed_moe_gemm(
            x_bf16,
            super_slots,
            layer.bitloom_super_w13,
            top_k=num_topk,
            hit_counter=getattr(layer, "bitloom_super_hit_count", None),
        )
        if use_fused_glue:
            s_act = moe_gated_act(s_gu, activation)
            del s_gu
        else:
            sg, su = s_gu.chunk(2, dim=-1)
            s_act = _apply_gated_activation(sg, su, activation)
            del s_gu, sg, su
        s_out = bf16_indexed_moe_gemm(
            s_act,
            super_slots,
            layer.bitloom_super_w2,
            top_k=1,
        )
        del s_act
        self.stats["super_kernel_calls"] += 2

    if eff_weights is not None and use_fused_glue:
        if b_out is not None:
            combined = moe_weighted_combine(b_out, s_out, eff_weights, num_topk)
            del b_out, s_out
            return combined
        if s_out is not None:
            combined = moe_weighted_combine(s_out, None, eff_weights, num_topk)
            del s_out
            return combined
        return torch.zeros(
            (int(x_2d.shape[0]), hidden_size), dtype=torch.bfloat16, device=x_2d.device
        )

    if b_out is not None and s_out is not None:
        if use_fused_glue:
            b_out.add_(s_out)
            del s_out
            return b_out
        return b_out + s_out
    if b_out is not None:
        return b_out
    if s_out is not None:
        return s_out
    return torch.zeros((num_pairs, hidden_size), dtype=torch.bfloat16, device=x_2d.device)


def _moe_apply_builtin_shared(
    self,
    layer: Any,
    x_2d: torch.Tensor,
    *,
    activation: str = "silu",
) -> torch.Tensor | None:
    import torch

    afp8_escape_int7_v2_gemm = _moe_facade("afp8_escape_int7_v2_gemm")
    escape_int6_gemm = _moe_facade("escape_int6_gemm")
    escape_int7_v2_gemm = _moe_facade("escape_int7_v2_gemm")

    shared_mode = getattr(layer, "bitloom_shared_mode", "none")
    if shared_mode == "lut5_sel":
        return apply_lut5_builtin_shared(
            self,
            layer,
            x_2d,
            activation=activation,
            moe_gated_act=_moe_facade("moe_gated_act"),
        )
    if shared_mode == "escape_int7_v2":
        if x_2d.is_cuda:
            shared_afp8_min_m = _get_moe_afp8_min_m(layer, x_2d.device, torch)
            use_shared_afp8 = shared_afp8_min_m > 0 and int(x_2d.shape[0]) >= shared_afp8_min_m
            if use_shared_afp8:
                s_gu = afp8_escape_int7_v2_gemm(
                    x_2d,
                    layer.bitloom_shared_w13_main_plane,
                    layer.bitloom_shared_w13_escape_values,
                    layer.bitloom_shared_w13_offset_page_bases,
                    layer.bitloom_shared_w13_offset_local_u16,
                    layer.bitloom_shared_w13_row_scale,
                    layer.bitloom_shared_w13_input_scale,
                )
            else:
                s_gu = escape_int7_v2_gemm(
                    x_2d,
                    layer.bitloom_shared_w13_main_plane,
                    layer.bitloom_shared_w13_escape_values,
                    layer.bitloom_shared_w13_offset_page_bases,
                    layer.bitloom_shared_w13_offset_local_u16,
                    layer.bitloom_shared_w13_row_scale,
                    layer.bitloom_shared_w13_input_scale,
                )
            if not torch.is_grad_enabled():
                s_act, shared_w2_scale = _run_moe_gated_act_with_optional_scale(
                    s_gu,
                    activation,
                    layer.bitloom_shared_w2_input_scale,
                    backbone_slots=None,
                    has_super_experts=False,
                )
                del s_gu
            else:
                sg, su = s_gu.chunk(2, dim=-1)
                s_act = _apply_gated_activation(sg, su, activation)
                shared_w2_scale = layer.bitloom_shared_w2_input_scale
                del s_gu, sg, su
            if use_shared_afp8:
                s_out = afp8_escape_int7_v2_gemm(
                    s_act,
                    layer.bitloom_shared_w2_main_plane,
                    layer.bitloom_shared_w2_escape_values,
                    layer.bitloom_shared_w2_offset_page_bases,
                    layer.bitloom_shared_w2_offset_local_u16,
                    layer.bitloom_shared_w2_row_scale,
                    shared_w2_scale,
                )
            else:
                s_out = escape_int7_v2_gemm(
                    s_act,
                    layer.bitloom_shared_w2_main_plane,
                    layer.bitloom_shared_w2_escape_values,
                    layer.bitloom_shared_w2_offset_page_bases,
                    layer.bitloom_shared_w2_offset_local_u16,
                    layer.bitloom_shared_w2_row_scale,
                    shared_w2_scale,
                )
            del s_act
        else:
            k_grp = int(getattr(layer, "bitloom_k_group", self.k_group))
            s_gu = _cpu_dequant_linear_v2(
                x_2d,
                layer.bitloom_shared_w13_main_plane,
                layer.bitloom_shared_w13_escape_values,
                layer.bitloom_shared_w13_offset_page_bases,
                layer.bitloom_shared_w13_offset_local_u16,
                layer.bitloom_shared_w13_row_scale,
                layer.bitloom_shared_w13_input_scale,
                in_features=int(layer.bitloom_hidden_size),
                k_group=k_grp,
            )
            sg, su = s_gu.chunk(2, dim=-1)
            s_act = _apply_gated_activation(sg, su, activation)
            del s_gu, sg, su
            s_out = _cpu_dequant_linear_v2(
                s_act,
                layer.bitloom_shared_w2_main_plane,
                layer.bitloom_shared_w2_escape_values,
                layer.bitloom_shared_w2_offset_page_bases,
                layer.bitloom_shared_w2_offset_local_u16,
                layer.bitloom_shared_w2_row_scale,
                layer.bitloom_shared_w2_input_scale,
                in_features=int(s_act.shape[-1]),
                k_group=k_grp,
            )
            del s_act
        self.stats["shared_expert_calls"] += 1
        return s_out

    if shared_mode == "escape_int7":
        if x_2d.is_cuda:
            s_gu = escape_int6_gemm(
                x_2d,
                layer.bitloom_shared_w13_main_plane,
                layer.bitloom_shared_w13_escape_values,
                layer.bitloom_shared_w13_block_escape_offsets,
                layer.bitloom_shared_w13_row_scale,
                layer.bitloom_shared_w13_input_scale,
            )
            if not torch.is_grad_enabled():
                s_act, shared_w2_scale = _run_moe_gated_act_with_optional_scale(
                    s_gu,
                    activation,
                    layer.bitloom_shared_w2_input_scale,
                    backbone_slots=None,
                    has_super_experts=False,
                )
                del s_gu
            else:
                sg, su = s_gu.chunk(2, dim=-1)
                s_act = _apply_gated_activation(sg, su, activation)
                shared_w2_scale = layer.bitloom_shared_w2_input_scale
                del s_gu, sg, su
            s_out = escape_int6_gemm(
                s_act,
                layer.bitloom_shared_w2_main_plane,
                layer.bitloom_shared_w2_escape_values,
                layer.bitloom_shared_w2_block_escape_offsets,
                layer.bitloom_shared_w2_row_scale,
                shared_w2_scale,
            )
            del s_act
        else:
            k_grp = int(getattr(layer, "bitloom_k_group", self.k_group))
            s_gu = _cpu_dequant_linear(
                x_2d,
                layer.bitloom_shared_w13_main_plane,
                layer.bitloom_shared_w13_escape_values,
                layer.bitloom_shared_w13_block_escape_offsets,
                layer.bitloom_shared_w13_row_scale,
                layer.bitloom_shared_w13_input_scale,
                in_features=int(layer.bitloom_hidden_size),
                k_group=k_grp,
                logical_bits=7,
            )
            sg, su = s_gu.chunk(2, dim=-1)
            s_act = _apply_gated_activation(sg, su, activation)
            del s_gu, sg, su
            s_out = _cpu_dequant_linear(
                s_act,
                layer.bitloom_shared_w2_main_plane,
                layer.bitloom_shared_w2_escape_values,
                layer.bitloom_shared_w2_block_escape_offsets,
                layer.bitloom_shared_w2_row_scale,
                layer.bitloom_shared_w2_input_scale,
                in_features=int(s_act.shape[-1]),
                k_group=k_grp,
                logical_bits=7,
            )
            del s_act
        self.stats["shared_expert_calls"] += 1
        return s_out

    if shared_mode == "bf16":
        x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
        s_out = _gated_bf16_mlp(
            x_bf16,
            layer.bitloom_shared_w13,
            layer.bitloom_shared_w2,
            activation=activation,
        )
        self.stats["shared_expert_calls"] += 1
        return s_out

    return None


def _moe_apply_routed_chunk(
    self,
    layer: Any,
    x_chunk: torch.Tensor,
    topk_weights_chunk: torch.Tensor,
    topk_ids_chunk: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
    eff_activation: str,
    pes_f32: torch.Tensor | None,
) -> torch.Tensor:
    import torch

    moe_route_prepare = _moe_facade("moe_route_prepare")

    chunk_tokens = int(x_chunk.shape[0])
    num_topk = int(topk_ids_chunk.shape[1])

    is_compiling = bool(getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)())
    if (
        x_chunk.is_cuda
        and topk_ids_chunk.is_cuda
        and topk_weights_chunk.is_cuda
        and not torch.is_grad_enabled()
        and not is_compiling
    ):
        backbone_slots, super_slots, eff_weights = moe_route_prepare(
            topk_ids_chunk,
            topk_weights_chunk,
            layer.bitloom_backbone_slot_map,
            layer.bitloom_super_slot_map,
            pes_f32,
        )
        chunk_out = self._apply_routed_cuda(
            layer,
            x_chunk,
            backbone_slots,
            super_slots,
            num_topk,
            activation=eff_activation,
            eff_weights=eff_weights,
        )
        del backbone_slots, super_slots, eff_weights
        return chunk_out if chunk_out.dtype == x_chunk.dtype else chunk_out.to(x_chunk.dtype)

    flat_ids = topk_ids_chunk.reshape(-1).to(torch.long)
    clamped_ids = flat_ids.clamp(0, num_experts - 1)
    invalid_mask = (flat_ids < 0) | (flat_ids >= num_experts)
    del flat_ids

    backbone_slots = layer.bitloom_backbone_slot_map.index_select(0, clamped_ids)
    backbone_slots.masked_fill_(invalid_mask, -1)

    super_slots = layer.bitloom_super_slot_map.index_select(0, clamped_ids)
    super_slots.masked_fill_(invalid_mask, -1)
    del invalid_mask

    if x_chunk.is_cuda:
        pair_out = self._apply_routed_cuda(
            layer,
            x_chunk,
            backbone_slots,
            super_slots,
            num_topk,
            activation=eff_activation,
        )
    else:
        pair_out = self._apply_routed_cpu(
            layer,
            x_chunk,
            backbone_slots,
            super_slots,
            num_topk,
            activation=eff_activation,
        )
    del backbone_slots, super_slots

    eff_weights = topk_weights_chunk.to(torch.float32)
    if pes_f32 is not None:
        eff_weights = eff_weights * pes_f32.index_select(0, clamped_ids).view(
            chunk_tokens, num_topk
        )
    del clamped_ids

    pair_f32 = pair_out.view(chunk_tokens, num_topk, hidden_size).to(torch.float32)
    del pair_out
    if not torch.is_grad_enabled():
        pair_f32.mul_(eff_weights.unsqueeze(-1))
        chunk_out = pair_f32.sum(dim=1).to(x_chunk.dtype)
    else:
        chunk_out = (pair_f32 * eff_weights.unsqueeze(-1)).sum(dim=1).to(x_chunk.dtype)
    del pair_f32, eff_weights
    return chunk_out


def _moe_apply(
    self,
    layer: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | int | None = None,
    shared_experts: Any = None,
    shared_experts_input: torch.Tensor | None = None,
    *,
    router_logits: torch.Tensor | None = None,
    top_k: int | None = None,
    renormalize: bool = True,
    router: Any = None,
    scoring_func: str = "softmax",
    use_grouped_topk: bool = False,
    num_expert_group: int = 0,
    topk_group: int = 0,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    activation: str | Any | None = None,
    per_expert_scale: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Execute CUDA-Graph-Safe Reverse MoE forward aligned with vLLM 0.34 FusedMoEMethodBase."""
    import torch

    del kwargs
    _validate_wxa16_activation(x)
    eff_activation = self._resolve_activation(layer, activation)

    # Support legacy positional `(layer, x, router_logits, top_k[, renormalize])` calls
    if isinstance(topk_ids, int) and not isinstance(topk_ids, bool):
        router_logits = topk_weights
        top_k = topk_ids
        if isinstance(shared_experts, bool):
            renormalize = shared_experts
            shared_experts = None
        topk_weights = None
        topk_ids = None

    orig_shape = x.shape
    hidden_size = int(orig_shape[-1])
    x_2d = x.reshape(-1, hidden_size)
    num_tokens = int(x_2d.shape[0])

    if topk_weights is None or topk_ids is None:
        if router_logits is None:
            raise ValueError(
                "Either (topk_weights, topk_ids) or (router_logits, top_k/router) must be provided"
            )
        topk_weights, topk_ids = select_experts(
            x_2d,
            router_logits,
            top_k=top_k,
            renormalize=renormalize,
            router=router,
            scoring_func=scoring_func,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            input_ids=input_ids,
        )
    else:
        topk_weights = topk_weights.reshape(num_tokens, -1)
        topk_ids = topk_ids.reshape(num_tokens, -1)

    self.stats["forward_calls"] += 1

    if num_tokens == 0:
        return torch.empty(orig_shape, dtype=x.dtype, device=x.device)

    num_experts = int(layer.bitloom_num_experts)

    eff_pes = per_expert_scale
    if eff_pes is None:
        eff_pes = getattr(layer, "per_expert_scale", None)
    if eff_pes is None:
        eff_pes = getattr(layer, "bitloom_per_expert_scale", None)
    pes_f32: torch.Tensor | None = None
    if eff_pes is not None:
        if eff_pes.ndim != 1 or int(eff_pes.shape[0]) != num_experts:
            raise ValueError(
                f"per_expert_scale must be 1D [{num_experts}], got shape {tuple(eff_pes.shape)}"
            )
        pes_f32 = (
            eff_pes
            if (eff_pes.dtype == torch.float32 and eff_pes.device == topk_ids.device)
            else eff_pes.to(device=topk_ids.device, dtype=torch.float32)
        )

    chunk_size = (
        self._resolved_moe_chunk_size
        if self.moe_chunk_size is None
        else _resolve_moe_chunk_size(self.moe_chunk_size)
    )
    if chunk_size <= 0 or num_tokens <= chunk_size:
        output = self._apply_routed_chunk(
            layer,
            x_2d,
            topk_weights,
            topk_ids,
            num_experts=num_experts,
            hidden_size=hidden_size,
            eff_activation=eff_activation,
            pes_f32=pes_f32,
        )
    else:
        output = torch.empty((num_tokens, hidden_size), dtype=x_2d.dtype, device=x_2d.device)
        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            chunk_out = self._apply_routed_chunk(
                layer,
                x_2d[start:end],
                topk_weights[start:end],
                topk_ids[start:end],
                num_experts=num_experts,
                hidden_size=hidden_size,
                eff_activation=eff_activation,
                pes_f32=pes_f32,
            )
            output[start:end].copy_(chunk_out)
            del chunk_out

    builtin_shared = self._apply_builtin_shared(layer, x_2d, activation=eff_activation)
    if builtin_shared is not None:
        if not torch.is_grad_enabled():
            output.add_(builtin_shared.to(output.dtype))
        else:
            output = output + builtin_shared.to(output.dtype)
        del builtin_shared

    if shared_experts is not None:
        se_in = shared_experts_input if shared_experts_input is not None else x
        ext_shared = apply_external_shared_experts(shared_experts, se_in)
        if ext_shared is not None:
            if not torch.is_grad_enabled():
                output.add_(ext_shared.reshape(num_tokens, hidden_size).to(output.dtype))
            else:
                output = output + ext_shared.reshape(num_tokens, hidden_size).to(output.dtype)
            del ext_shared
            self.stats["shared_expert_calls"] += 1

    return output.reshape(orig_shape)
