"""Weight attachment, packing stats, and dequantization helpers for BitLoomLinearMethod."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALES,
    FormatPrimitive,
)
from bitloom_kernels.bitmap_bf16_cuda import (
    BitmapBf16GpuWeight,
    pack_bitmap_bf16_for_gpu,
    unpack_bitmap_bf16_from_gpu,
)
from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight
from bitloom_kernels.capability import capability_cache_epoch
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)
from bitloom_kernels.lut5_sel import Lut5SelWeight
from bitloom_kernels.qat_mxfp4_cuda import (
    QatMxfp4GpuWeight,
    QatMxfp4V2GpuWeight,
    dequantize_qat_mxfp4_to_bf16,
)
from bitloom_kernels.quantize import online_pack_escape_int6

from bitloom_vllm._linear_bitmap_bf16 import (
    cleanup_offline_bitmap_bf16_parameters,
    finalize_offline_bitmap_bf16_weights,
)
from bitloom_vllm._linear_lut5 import (
    attach_packed_lut5_weight,
    dequantize_lut5_linear_layer,
    finalize_offline_lut5_weights,
    load_prepacked_lut5_weights,
    online_pack_and_attach_lut5,
)
from bitloom_vllm._linear_policy import (
    _resolve_layer_afp8_policy,
    _track_layer,
    _warm_layer_afp8_policy,
)
from bitloom_vllm.bitmap_fp8_linear import (
    dequantize_bitmap_fp8_layer,
    ensure_linear_bitmap_fp8_ops,
    online_pack_and_attach_bitmap_fp8,
)
from bitloom_vllm.weight_loader import (
    MultiShardEscapeWeights,
    cleanup_offline_escape_parameters,
    cleanup_offline_qat_mxfp4_parameters,
    finalize_offline_escape_weights,
    finalize_offline_qat_mxfp4_weights,
)

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("bitloom_vllm.linear")


def _linear_facade(name: str) -> Any:
    return getattr(sys.modules["bitloom_vllm.linear"], name)


@dataclass(frozen=True)
class OnlinePackStats:
    """Telemetry recorded when a linear layer is packed into `escape_int6/7`."""

    out_features: int
    in_features: int
    logical_bits: int
    k_group: int
    num_escapes: int
    escape_rate: float
    effective_bpw: float
    packed_bytes: int
    original_bf16_bytes: int
    sinq_used: bool
    has_input_scale: bool


def _validate_wxa16_activation(x: torch.Tensor) -> None:
    """Enforce BitLoom's single-path WxA16 activation contract (no INT8/FP8 activations)."""
    if not x.is_floating_point() or x.dtype in _linear_facade("_get_fp8_dtypes")():
        raise TypeError(
            f"BitLoom enforces single-path WxA16 (BF16/FP16 activations); "
            f"got unsupported activation dtype {x.dtype}"
        )


def _set_layer_buffer(layer: Any, name: str, tensor: Any | None) -> None:
    """Attach a tensor as a proper `nn.Module` buffer when available, else plain attribute."""
    if hasattr(layer, "register_buffer"):
        if name in getattr(layer, "_parameters", {}):
            del layer._parameters[name]
        if name in getattr(layer, "_buffers", {}):
            layer._buffers[name] = tensor
        else:
            layer.register_buffer(name, tensor)
    else:
        setattr(layer, name, tensor)


def _remove_raw_weight(layer: Any) -> None:
    """Release raw dense `layer.weight` after online packing to reclaim BF16 VRAM."""
    params = getattr(layer, "_parameters", None)
    if isinstance(params, dict) and "weight" in params:
        del params["weight"]
    elif hasattr(layer, "weight"):
        try:
            delattr(layer, "weight")
        except AttributeError:
            layer.weight = None


def _linear_load_prepacked_weights(
    self,
    layer: Any,
    packed_or_tensors: (
        EscapeInt6GpuWeight
        | EscapeInt7V2GpuWeight
        | QatMxfp4GpuWeight
        | QatMxfp4V2GpuWeight
        | BitmapFp8GpuWeight
        | BitmapBf16GpuWeight
        | Mapping[str, Any]
    ),
    *,
    input_scale: Any | None = None,
    prefix: str | None = None,
    device: Any = None,
) -> Any:
    """Zero-copy load pre-packed BitLoom weights in the unified 1D GPU block layout."""
    if isinstance(packed_or_tensors, Lut5SelWeight) or (
        self.layer_spec.primitive is FormatPrimitive.LUT5_SEL
    ):
        return load_prepacked_lut5_weights(
            self,
            layer,
            packed_or_tensors,
            prefix=prefix,
            device=device,
            set_buffer_fn=_set_layer_buffer,
            remove_raw_fn=_remove_raw_weight,
            stats_cls=OnlinePackStats,
        )

    if isinstance(packed_or_tensors, BitmapFp8GpuWeight) or (
        self.layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
        and self.layer_spec.logical_bits == 8
    ):
        return self.load_prepacked_bitmap_fp8_weights(
            layer, packed_or_tensors, prefix=prefix, device=device
        )
    if isinstance(packed_or_tensors, BitmapBf16GpuWeight) or (
        self.layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
        and self.layer_spec.logical_bits == 16
    ):
        return self.load_prepacked_bitmap_weights(
            layer, packed_or_tensors, prefix=prefix, device=device
        )

    import torch

    eff_prefix = self.prefix if prefix is None else prefix

    if isinstance(packed_or_tensors, (QatMxfp4GpuWeight, QatMxfp4V2GpuWeight)):
        packed_q = packed_or_tensors.to(device) if device is not None else packed_or_tensors
        self._attach_packed_qat_mxfp4_weight(layer, packed_q)
        _remove_raw_weight(layer)
        return packed_q

    if self.layer_spec.primitive is FormatPrimitive.QAT_MXFP4 and isinstance(
        packed_or_tensors, Mapping
    ):
        pref_dot = f"{eff_prefix}." if eff_prefix else ""

        def _lk(suf: str) -> Any | None:
            if pref_dot and f"{pref_dot}{suf}" in packed_or_tensors:
                return packed_or_tensors[f"{pref_dot}{suf}"]
            return packed_or_tensors.get(suf)

        has_qat_v2 = any(
            _lk(s) is not None
            for s in (
                TENSOR_SUFFIX_UE8M0_SCALE_DICT,
                TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
                TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
                TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
            )
        )
        has_qat_v1 = _lk(TENSOR_SUFFIX_UE8M0_SCALES) is not None
        if has_qat_v2 and has_qat_v1:
            raise ValueError(
                f"Cannot mix qat_mxfp4 Format v1 and Format v2 scale keys for layer {eff_prefix!r}"
            )
        if has_qat_v2:
            qw = _lk(TENSOR_SUFFIX_QWEIGHT)
            sd = _lk(TENSOR_SUFFIX_UE8M0_SCALE_DICT)
            si = _lk(TENSOR_SUFFIX_UE8M0_SCALE_INDICES)
            se = _lk(TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES)
            so = _lk(TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS)
            dev_t = (
                device if device is not None else (qw.device if hasattr(qw, "device") else "cpu")
            )
            qw_t = torch.as_tensor(qw, dtype=torch.uint32, device=dev_t).contiguous()
            packed_qv2 = QatMxfp4V2GpuWeight(
                qweight=qw_t,
                ue8m0_scale_dict=torch.as_tensor(sd, dtype=torch.uint8, device=dev_t).contiguous(),
                ue8m0_scale_indices=torch.as_tensor(
                    si, dtype=torch.uint8, device=dev_t
                ).contiguous(),
                ue8m0_scale_escapes=torch.as_tensor(
                    se, dtype=torch.uint8, device=dev_t
                ).contiguous(),
                ue8m0_scale_escape_offsets=torch.as_tensor(
                    so, dtype=torch.uint32, device=dev_t
                ).contiguous(),
                out_features=int(qw_t.shape[0]),
                in_features=int(qw_t.shape[1]) * 8,
            )
            self._attach_packed_qat_mxfp4_weight(layer, packed_qv2)
            _remove_raw_weight(layer)
            return packed_qv2
        packed_qv1 = QatMxfp4GpuWeight.from_tensors(
            packed_or_tensors, prefix=eff_prefix, device=device
        )
        self._attach_packed_qat_mxfp4_weight(layer, packed_qv1)
        _remove_raw_weight(layer)
        return packed_qv1

    resolved_input_scale = input_scale

    if isinstance(packed_or_tensors, EscapeInt7V2GpuWeight):
        packed_v2 = packed_or_tensors.to(device) if device is not None else packed_or_tensors
        if resolved_input_scale is None:
            resolved_input_scale = packed_v2.input_scale
        scale_t_v2: torch.Tensor | None = None
        if resolved_input_scale is not None:
            sc = torch.as_tensor(
                resolved_input_scale,
                dtype=torch.float32,
                device=packed_v2.main_plane.device,
            )
            if not bool(torch.allclose(sc, torch.ones_like(sc), atol=1e-6)):
                scale_t_v2 = sc.to(dtype=torch.bfloat16).contiguous()
        self._attach_packed_v2_weight(
            layer,
            packed_v2,
            scale_t_v2,
            sinq_used=(scale_t_v2 is not None or self.layer_spec.sinq_absorbed),
        )
        _remove_raw_weight(layer)
        return packed_v2

    if isinstance(packed_or_tensors, EscapeInt6GpuWeight):
        packed = packed_or_tensors.to(device) if device is not None else packed_or_tensors
        if resolved_input_scale is None:
            resolved_input_scale = packed.input_scale
    elif isinstance(packed_or_tensors, Mapping):
        in_f_hint = getattr(layer, "bitloom_in_features", None)
        pref_dot = f"{eff_prefix}." if eff_prefix else ""
        has_v2_keys = any(
            f"{pref_dot}{s}" in packed_or_tensors or s in packed_or_tensors
            for s in (TENSOR_SUFFIX_OFFSET_PAGE_BASES, TENSOR_SUFFIX_OFFSET_LOCAL_U16)
        )
        has_v1_keys = (
            f"{pref_dot}{TENSOR_SUFFIX_BLOCK_OFFSETS}" in packed_or_tensors
            or TENSOR_SUFFIX_BLOCK_OFFSETS in packed_or_tensors
        )
        if has_v2_keys and has_v1_keys:
            raise ValueError(
                f"Cannot mix Format v1 ({TENSOR_SUFFIX_BLOCK_OFFSETS}) and Format v2 "
                f"({TENSOR_SUFFIX_OFFSET_PAGE_BASES}/{TENSOR_SUFFIX_OFFSET_LOCAL_U16}) keys "
                f"for layer {eff_prefix!r}"
            )
        if has_v2_keys:
            packed_v2 = EscapeInt7V2GpuWeight.from_tensors(
                packed_or_tensors,
                prefix=eff_prefix,
                in_features=int(in_f_hint) if in_f_hint else None,
                device=device,
            )
            if resolved_input_scale is None:
                resolved_input_scale = packed_v2.input_scale
            scale_t_v2 = None
            if resolved_input_scale is not None:
                sc = torch.as_tensor(
                    resolved_input_scale,
                    dtype=torch.float32,
                    device=packed_v2.main_plane.device,
                )
                if not bool(torch.allclose(sc, torch.ones_like(sc), atol=1e-6)):
                    scale_t_v2 = sc.to(dtype=torch.bfloat16).contiguous()
            self._attach_packed_v2_weight(
                layer,
                packed_v2,
                scale_t_v2,
                sinq_used=(scale_t_v2 is not None or self.layer_spec.sinq_absorbed),
            )
            _remove_raw_weight(layer)
            return packed_v2
        packed = EscapeInt6GpuWeight.from_tensors(
            packed_or_tensors,
            prefix=eff_prefix,
            in_features=int(in_f_hint) if in_f_hint else None,
            logical_bits=self.layer_spec.logical_bits,
            device=device,
        )
        if resolved_input_scale is None:
            resolved_input_scale = packed.input_scale
    else:
        raise TypeError(
            f"Expected EscapeInt6GpuWeight, EscapeInt7V2GpuWeight, or tensor mapping, "
            f"got {type(packed_or_tensors)!r}"
        )

    scale_tensor: torch.Tensor | None = None
    if resolved_input_scale is not None:
        sc = torch.as_tensor(
            resolved_input_scale,
            dtype=torch.float32,
            device=packed.main_plane.device,
        )
        if not bool(torch.allclose(sc, torch.ones_like(sc), atol=1e-6)):
            scale_tensor = sc.to(dtype=torch.bfloat16).contiguous()

    self._attach_packed_weight(
        layer,
        packed,
        scale_tensor,
        sinq_used=(scale_tensor is not None or self.layer_spec.sinq_absorbed),
    )
    _remove_raw_weight(layer)
    return packed


def _linear_attach_packed_weight(
    self,
    layer: Any,
    packed: EscapeInt6GpuWeight,
    input_scale: torch.Tensor | None,
    *,
    sinq_used: bool,
) -> None:
    mp = packed.main_plane.contiguous()
    ev = packed.escape_values.contiguous()
    bo = packed.block_escape_offsets.contiguous()
    rs = packed.row_scale.contiguous()

    cleanup_offline_escape_parameters(layer)
    _set_layer_buffer(layer, "bitloom_main_plane", mp)
    _set_layer_buffer(layer, "bitloom_escape_values", ev)
    _set_layer_buffer(layer, "bitloom_block_escape_offsets", bo)
    _set_layer_buffer(layer, "bitloom_offset_page_bases", None)
    _set_layer_buffer(layer, "bitloom_offset_local_u16", None)
    _set_layer_buffer(layer, "bitloom_row_scale", rs)
    _set_layer_buffer(layer, "bitloom_input_scale", input_scale)

    layer.bitloom_spec = self.layer_spec
    layer.bitloom_in_features = packed.in_features
    layer.bitloom_out_features = packed.out_features
    layer.bitloom_k_group = packed.k_group
    layer.bitloom_logical_bits = packed.logical_bits
    layer.bitloom_execution_mode = "escape_int6_fused"
    layer.bitloom_fallback_reason = None
    layer._bitloom_is_v2 = False

    is_esc6 = int(packed.escape_value_bits) == 6
    eff_bits = int(packed.logical_bits)
    layer._bitloom_is_esc6 = is_esc6
    layer._bitloom_logical_bits = eff_bits
    layer._bitloom_afp8_eligible = bool(is_esc6 and eff_bits == 7)
    layer._bitloom_afp8_reg_error = None
    _track_layer(layer)

    if mp.is_cuda:
        _linear_facade("_ensure_cuda_ops_registered")()
        if is_esc6 and eff_bits == 7:
            _resolve_layer_afp8_policy(layer, mp.device)
        else:
            layer._bitloom_afp8_min_m = 0
            layer._bitloom_afp8_epoch = capability_cache_epoch()
            layer._bitloom_afp8_device = mp.device
    else:
        layer._bitloom_afp8_min_m = 0 if not (is_esc6 and eff_bits == 7) else None
        layer._bitloom_afp8_device = mp.device

    core_bytes = (
        int(mp.numel() * mp.element_size())
        + int(ev.numel() * ev.element_size())
        + int(bo.numel() * bo.element_size())
        + int(rs.numel() * rs.element_size())
    )
    extra_scale_bytes = (
        int(input_scale.numel() * input_scale.element_size()) if input_scale is not None else 0
    )
    total_bytes = core_bytes + extra_scale_bytes
    orig_bf16_bytes = packed.out_features * packed.in_features * 2
    eff_bpw = (total_bytes * 8.0 / packed.num_elements) if packed.num_elements else 0.0
    layer.bitloom_pack_stats = OnlinePackStats(
        out_features=packed.out_features,
        in_features=packed.in_features,
        logical_bits=packed.logical_bits,
        k_group=packed.k_group,
        num_escapes=packed.num_escapes,
        escape_rate=packed.escape_rate,
        effective_bpw=eff_bpw,
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=sinq_used,
        has_input_scale=input_scale is not None,
    )


def _linear_attach_packed_v2_weight(
    self,
    layer: Any,
    packed: EscapeInt7V2GpuWeight,
    input_scale: torch.Tensor | None,
    *,
    sinq_used: bool,
) -> None:
    mp = packed.main_plane.contiguous()
    ev = packed.escape_values.contiguous()
    pb = packed.offset_page_bases.contiguous()
    loc = packed.offset_local_u16.contiguous()
    rs = packed.row_scale.contiguous()

    cleanup_offline_escape_parameters(layer)
    _set_layer_buffer(layer, "bitloom_main_plane", mp)
    _set_layer_buffer(layer, "bitloom_escape_values", ev)
    _set_layer_buffer(layer, "bitloom_offset_page_bases", pb)
    _set_layer_buffer(layer, "bitloom_offset_local_u16", loc)
    _set_layer_buffer(layer, "bitloom_block_escape_offsets", None)
    _set_layer_buffer(layer, "bitloom_row_scale", rs)
    _set_layer_buffer(layer, "bitloom_input_scale", input_scale)

    layer.bitloom_spec = self.layer_spec
    layer.bitloom_in_features = packed.in_features
    layer.bitloom_out_features = packed.out_features
    layer.bitloom_k_group = packed.k_group
    layer.bitloom_logical_bits = 7
    layer.bitloom_execution_mode = "escape_int7_v2_fused"
    layer.bitloom_fallback_reason = None
    layer._bitloom_is_v2 = True
    layer._bitloom_is_esc6 = True
    layer._bitloom_logical_bits = 7
    layer._bitloom_afp8_eligible = True
    layer._bitloom_afp8_reg_error = None
    _track_layer(layer)

    if mp.is_cuda:
        _linear_facade("_ensure_cuda_ops_registered")()
        _resolve_layer_afp8_policy(layer, mp.device)
    else:
        layer._bitloom_afp8_min_m = None
        layer._bitloom_afp8_device = mp.device

    core_bytes = packed.total_bytes
    extra_scale_bytes = (
        int(input_scale.numel() * input_scale.element_size()) if input_scale is not None else 0
    )
    total_bytes = core_bytes + extra_scale_bytes
    orig_bf16_bytes = packed.out_features * packed.in_features * 2
    eff_bpw = (total_bytes * 8.0 / packed.num_elements) if packed.num_elements else 0.0
    layer.bitloom_pack_stats = OnlinePackStats(
        out_features=packed.out_features,
        in_features=packed.in_features,
        logical_bits=7,
        k_group=packed.k_group,
        num_escapes=0,
        escape_rate=0.0,
        effective_bpw=eff_bpw,
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=sinq_used,
        has_input_scale=input_scale is not None,
    )


def _linear_attach_packed_qat_mxfp4_weight(
    self,
    layer: Any,
    packed: QatMxfp4GpuWeight | QatMxfp4V2GpuWeight,
) -> None:
    cleanup_offline_qat_mxfp4_parameters(layer)
    qw = packed.qweight.contiguous()
    _set_layer_buffer(layer, "bitloom_qweight", qw)
    if isinstance(packed, QatMxfp4V2GpuWeight):
        _set_layer_buffer(layer, "bitloom_ue8m0_scales", None)
        _set_layer_buffer(layer, "bitloom_ue8m0_scale_dict", packed.ue8m0_scale_dict.contiguous())
        _set_layer_buffer(
            layer, "bitloom_ue8m0_scale_indices", packed.ue8m0_scale_indices.contiguous()
        )
        _set_layer_buffer(
            layer, "bitloom_ue8m0_scale_escapes", packed.ue8m0_scale_escapes.contiguous()
        )
        _set_layer_buffer(
            layer,
            "bitloom_ue8m0_scale_escape_offsets",
            packed.ue8m0_scale_escape_offsets.contiguous(),
        )
        layer.bitloom_execution_mode = "qat_mxfp4_v2_fused"
    else:
        _set_layer_buffer(layer, "bitloom_ue8m0_scales", packed.ue8m0_scales.contiguous())
        _set_layer_buffer(layer, "bitloom_ue8m0_scale_dict", None)
        _set_layer_buffer(layer, "bitloom_ue8m0_scale_indices", None)
        _set_layer_buffer(layer, "bitloom_ue8m0_scale_escapes", None)
        _set_layer_buffer(layer, "bitloom_ue8m0_scale_escape_offsets", None)
        layer.bitloom_execution_mode = "qat_mxfp4_fused"

    if qw.is_cuda:
        _linear_facade("_ensure_qat_mxfp4_ops_registered")()

    layer.bitloom_spec = self.layer_spec
    layer.bitloom_in_features = packed.in_features
    layer.bitloom_out_features = packed.out_features
    layer.bitloom_logical_bits = 4
    layer.bitloom_fallback_reason = None
    total_bytes = packed.total_bytes
    orig_bf16_bytes = packed.out_features * packed.in_features * 2
    layer.bitloom_pack_stats = OnlinePackStats(
        out_features=packed.out_features,
        in_features=packed.in_features,
        logical_bits=4,
        k_group=32,
        num_escapes=(packed.num_scale_escapes if isinstance(packed, QatMxfp4V2GpuWeight) else 0),
        escape_rate=0.0,
        effective_bpw=packed.effective_bpw(),
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=False,
        has_input_scale=False,
    )


def _linear_attach_multi_shard_weights(
    self,
    layer: Any,
    multi: MultiShardEscapeWeights,
) -> None:
    cleanup_offline_escape_parameters(layer)
    _set_layer_buffer(layer, "bitloom_main_plane", None)
    _set_layer_buffer(layer, "bitloom_escape_values", None)
    _set_layer_buffer(layer, "bitloom_offset_page_bases", None)
    _set_layer_buffer(layer, "bitloom_offset_local_u16", None)
    _set_layer_buffer(layer, "bitloom_block_escape_offsets", None)
    _set_layer_buffer(layer, "bitloom_row_scale", None)
    _set_layer_buffer(layer, "bitloom_input_scale", None)

    total_bytes = 0
    first_dev = None
    for idx, (packed_s, sc_opt) in enumerate(multi.shards):
        mp = packed_s.main_plane.contiguous()
        ev = packed_s.escape_values.contiguous()
        rs = packed_s.row_scale.contiguous()
        if first_dev is None:
            first_dev = mp.device
        _set_layer_buffer(layer, f"bitloom_shard_{idx}_main_plane", mp)
        _set_layer_buffer(layer, f"bitloom_shard_{idx}_escape_values", ev)
        _set_layer_buffer(layer, f"bitloom_shard_{idx}_row_scale", rs)
        _set_layer_buffer(layer, f"bitloom_shard_{idx}_input_scale", sc_opt)
        if isinstance(packed_s, EscapeInt7V2GpuWeight):
            _set_layer_buffer(
                layer,
                f"bitloom_shard_{idx}_offset_page_bases",
                packed_s.offset_page_bases.contiguous(),
            )
            _set_layer_buffer(
                layer,
                f"bitloom_shard_{idx}_offset_local_u16",
                packed_s.offset_local_u16.contiguous(),
            )
            _set_layer_buffer(layer, f"bitloom_shard_{idx}_block_escape_offsets", None)
        else:
            _set_layer_buffer(
                layer,
                f"bitloom_shard_{idx}_block_escape_offsets",
                packed_s.block_escape_offsets.contiguous(),
            )
            _set_layer_buffer(layer, f"bitloom_shard_{idx}_offset_page_bases", None)
            _set_layer_buffer(layer, f"bitloom_shard_{idx}_offset_local_u16", None)
        total_bytes += packed_s.total_bytes
        if sc_opt is not None:
            total_bytes += int(sc_opt.numel() * sc_opt.element_size())

    layer.bitloom_spec = self.layer_spec
    layer.bitloom_in_features = multi.in_features
    layer.bitloom_out_features = multi.out_features
    layer.bitloom_k_group = multi.k_group
    layer.bitloom_logical_bits = multi.logical_bits
    layer.bitloom_execution_mode = (
        "escape_int7_v2_multi_shard" if multi.is_v2 else "escape_int6_multi_shard"
    )
    layer.bitloom_fallback_reason = None
    layer._bitloom_multi_shard_count = len(multi.shards)
    layer._bitloom_multi_shard_is_v2 = multi.is_v2
    layer._bitloom_is_v2 = multi.is_v2
    layer._bitloom_is_esc6 = multi.escape_value_bits == 6
    layer._bitloom_logical_bits = multi.logical_bits
    layer._bitloom_afp8_eligible = bool(
        multi.is_v2 or (multi.escape_value_bits == 6 and multi.logical_bits == 7)
    )
    layer._bitloom_afp8_reg_error = None
    _track_layer(layer)

    if first_dev is not None and first_dev.type == "cuda":
        _linear_facade("_ensure_cuda_ops_registered")()
        _resolve_layer_afp8_policy(layer, first_dev)
    else:
        layer._bitloom_afp8_min_m = None
        layer._bitloom_afp8_device = first_dev

    num_elements = multi.out_features * multi.in_features
    orig_bf16_bytes = num_elements * 2
    eff_bpw = (total_bytes * 8.0 / num_elements) if num_elements else 0.0
    layer.bitloom_pack_stats = OnlinePackStats(
        out_features=multi.out_features,
        in_features=multi.in_features,
        logical_bits=multi.logical_bits,
        k_group=multi.k_group,
        num_escapes=0,
        escape_rate=0.0,
        effective_bpw=eff_bpw,
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=True,
        has_input_scale=True,
    )


def _linear_process_weights_after_loading(self, layer: Any) -> None:
    """Finalize packed weights or run online SINQ + `escape_int6/7` packing."""
    import torch

    primitive = self.layer_spec.primitive
    lut5_offline_state = getattr(layer, "_bitloom_lut5_offline_state", None)
    if lut5_offline_state is not None and (
        lut5_offline_state.slots or getattr(layer, "bitloom_q_mag", None) is None
    ):
        packed_l5 = finalize_offline_lut5_weights(layer)
        attach_packed_lut5_weight(
            self,
            layer,
            packed_l5,
            set_buffer_fn=_set_layer_buffer,
            stats_cls=OnlinePackStats,
        )
        return

    qat_offline_state = getattr(layer, "_bitloom_qat_offline_state", None)
    if qat_offline_state is not None and (
        qat_offline_state.tensors or getattr(layer, "bitloom_qweight", None) is None
    ):
        packed_q = finalize_offline_qat_mxfp4_weights(layer)
        self._attach_packed_qat_mxfp4_weight(layer, packed_q)
        return

    bm_offline_state = getattr(layer, "_bitloom_bitmap_bf16_offline_state", None)
    if bm_offline_state is not None and (
        bm_offline_state.slots or getattr(layer, "bitloom_sign_mant", None) is None
    ):
        packed_bm = finalize_offline_bitmap_bf16_weights(layer)
        cleanup_offline_bitmap_bf16_parameters(layer)
        self._attach_packed_bitmap_weight(layer, packed_bm)
        return

    offline_state = getattr(layer, "_bitloom_offline_state", None)
    if offline_state is not None and (
        offline_state.slots or getattr(layer, "bitloom_main_plane", None) is None
    ):
        packed, input_scale = finalize_offline_escape_weights(layer, allow_multi_shard=True)
        if isinstance(packed, MultiShardEscapeWeights):
            self._attach_multi_shard_weights(layer, packed)
        elif isinstance(packed, EscapeInt7V2GpuWeight):
            self._attach_packed_v2_weight(
                layer,
                packed,
                input_scale,
                sinq_used=(input_scale is not None or self.layer_spec.sinq_absorbed),
            )
        else:
            self._attach_packed_weight(
                layer,
                packed,
                input_scale,
                sinq_used=(input_scale is not None or self.layer_spec.sinq_absorbed),
            )
        return

    # Case 1a: Pre-packed Format v3 `lut5_sel` GPU tensors already attached
    if getattr(layer, "bitloom_q_mag", None) is not None and (
        not hasattr(layer, "weight") or getattr(layer, "weight", None) is None
    ):
        layer.bitloom_q_mag = layer.bitloom_q_mag.contiguous()
        layer.bitloom_q_sign = layer.bitloom_q_sign.contiguous()
        layer.bitloom_q_sel = layer.bitloom_q_sel.contiguous()
        layer.bitloom_row_scale = layer.bitloom_row_scale.to(torch.float32).contiguous()
        layer._bitloom_afp8_eligible = True
        _track_layer(layer)
        if layer.bitloom_q_mag.is_cuda:
            from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                ensure_lut5_sel_ops_registered,
            )

            ensure_lut5_sel_ops_registered()
            _resolve_layer_afp8_policy(layer, layer.bitloom_q_mag.device)
        layer.bitloom_execution_mode = "lut5_sel_fused"
        return

    # Case 1a: Pre-packed Format v2 `escape_int7_v2` GPU tensors already attached
    if getattr(layer, "bitloom_main_plane", None) is not None and (
        getattr(layer, "bitloom_offset_page_bases", None) is not None
    ):
        layer.bitloom_main_plane = layer.bitloom_main_plane.contiguous()
        layer.bitloom_escape_values = layer.bitloom_escape_values.contiguous()
        layer.bitloom_offset_page_bases = layer.bitloom_offset_page_bases.contiguous()
        layer.bitloom_offset_local_u16 = layer.bitloom_offset_local_u16.contiguous()
        rs = getattr(layer, "bitloom_row_scale", None)
        if rs is None:
            rs = layer.bitloom_row_scales
        _set_layer_buffer(layer, "bitloom_row_scale", rs.to(torch.float32).contiguous())
        if getattr(layer, "bitloom_input_scale", None) is not None:
            layer.bitloom_input_scale = layer.bitloom_input_scale.to(torch.bfloat16).contiguous()
        layer._bitloom_is_v2 = True
        layer._bitloom_is_esc6 = True
        layer._bitloom_logical_bits = 7
        layer._bitloom_afp8_eligible = True
        _track_layer(layer)
        if layer.bitloom_main_plane.is_cuda:
            _linear_facade("_ensure_cuda_ops_registered")()
            _resolve_layer_afp8_policy(layer, layer.bitloom_main_plane.device)
        else:
            layer._bitloom_afp8_min_m = None
            layer._bitloom_afp8_device = layer.bitloom_main_plane.device
        layer.bitloom_execution_mode = "escape_int7_v2_fused"
        return

    # Case 1b: Pre-packed `qat_mxfp4` (v1 or v2) already attached
    if getattr(layer, "bitloom_qweight", None) is not None and (
        not hasattr(layer, "weight") or getattr(layer, "weight", None) is None
    ):
        if layer.bitloom_qweight.is_cuda:
            _linear_facade("_ensure_qat_mxfp4_ops_registered")()
        layer.bitloom_execution_mode = (
            "qat_mxfp4_v2_fused"
            if getattr(layer, "bitloom_ue8m0_scale_indices", None) is not None
            else "qat_mxfp4_fused"
        )
        return

    # Case 1c: Pre-packed Format v1 GPU tensors already attached
    if getattr(layer, "bitloom_main_plane", None) is not None and (
        getattr(layer, "bitloom_execution_mode", None) == "escape_int6_fused"
        or not hasattr(layer, "weight")
        or getattr(layer, "weight", None) is None
    ):
        layer.bitloom_main_plane = layer.bitloom_main_plane.contiguous()
        layer.bitloom_escape_values = layer.bitloom_escape_values.contiguous()
        layer.bitloom_block_escape_offsets = layer.bitloom_block_escape_offsets.contiguous()
        rs = getattr(layer, "bitloom_row_scale", None)
        if rs is None:
            rs = layer.bitloom_row_scales
        _set_layer_buffer(layer, "bitloom_row_scale", rs.to(torch.float32).contiguous())
        if getattr(layer, "bitloom_input_scale", None) is not None:
            layer.bitloom_input_scale = layer.bitloom_input_scale.to(torch.bfloat16).contiguous()
        eff_bits_loaded = int(getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits))
        is_esc6_loaded = bool(layer.bitloom_escape_values.dtype == torch.uint8)
        layer._bitloom_is_esc6 = is_esc6_loaded
        layer._bitloom_logical_bits = eff_bits_loaded
        layer._bitloom_afp8_eligible = bool(is_esc6_loaded and eff_bits_loaded == 7)
        _track_layer(layer)
        if layer.bitloom_main_plane.is_cuda:
            _linear_facade("_ensure_cuda_ops_registered")()
            if is_esc6_loaded and eff_bits_loaded == 7:
                _resolve_layer_afp8_policy(layer, layer.bitloom_main_plane.device)
            else:
                layer._bitloom_afp8_min_m = 0
                layer._bitloom_afp8_epoch = capability_cache_epoch()
                layer._bitloom_afp8_device = layer.bitloom_main_plane.device
        elif not (is_esc6_loaded and eff_bits_loaded == 7):
            layer._bitloom_afp8_min_m = 0
            layer._bitloom_afp8_device = layer.bitloom_main_plane.device
        layer.bitloom_execution_mode = "escape_int6_fused"
        return

    if getattr(layer, "bitloom_sign_mant", None) is not None and (
        not hasattr(layer, "weight") or getattr(layer, "weight", None) is None
    ):
        if getattr(layer, "bitloom_group_scales", None) is not None:
            if layer.bitloom_sign_mant.is_cuda:
                ensure_linear_bitmap_fp8_ops()
                _warm_layer_afp8_policy(layer, layer.bitloom_sign_mant.device)
            layer.bitloom_execution_mode = "bitmap_fp8_fused"
        else:
            if layer.bitloom_sign_mant.is_cuda:
                _linear_facade("_ensure_bitmap_ops_registered")()
            layer.bitloom_execution_mode = "bitmap_bf16_fused"
        return

    raw_weight = getattr(layer, "weight", None)
    if raw_weight is None:
        raise RuntimeError(
            f"Layer {self.prefix!r} has neither packed BitLoom buffers nor a raw weight tensor"
        )

    # Case 2a: Online packing for LUT5_SEL
    if primitive is FormatPrimitive.LUT5_SEL:
        online_pack_and_attach_lut5(
            self,
            layer,
            raw_weight,
            set_buffer_fn=_set_layer_buffer,
            remove_raw_fn=_remove_raw_weight,
            stats_cls=OnlinePackStats,
        )
        return

    # Case 2: Online packing for ESCAPE_INT6
    if primitive is FormatPrimitive.ESCAPE_INT6:
        packed, input_scale = online_pack_escape_int6(
            raw_weight.data,
            logical_bits=self.layer_spec.logical_bits,
            escape_target=self.escape_target,
            use_sinq=self.use_sinq,
            sinq_iters=self.sinq_iters,
            k_group=self.k_group,
            escape_value_bits=self.layer_spec.escape_value_bits,
        )
        self._attach_packed_weight(layer, packed, input_scale, sinq_used=self.use_sinq)
        _remove_raw_weight(layer)
        return

    # Case 3: BITMAP_BF16_FP8 (16-bit lossless `bitmap_bf16` & 8-bit `bitmap_fp8` fused kernels)
    if primitive is FormatPrimitive.BITMAP_BF16_FP8:
        if self.layer_spec.logical_bits == 16:
            with torch.no_grad():
                packed_bm = pack_bitmap_bf16_for_gpu(
                    raw_weight.data,
                    k_group=self.k_group,
                    per_row_dict=True,
                )
            self._attach_packed_bitmap_weight(layer, packed_bm)
            _remove_raw_weight(layer)
            return

        online_pack_and_attach_bitmap_fp8(
            self,
            layer,
            raw_weight,
            set_buffer_fn=_set_layer_buffer,
            remove_raw_fn=_remove_raw_weight,
            stats_cls=OnlinePackStats,
        )
        return

    # Case 4: Other primitives (QAT_MXFP4 / PLAIN_INT) BF16 fallback
    with torch.no_grad():
        bf16_weight = raw_weight.data.to(dtype=torch.bfloat16).contiguous()
        if isinstance(raw_weight, torch.nn.Parameter):
            raw_weight.data = bf16_weight
        else:
            layer.weight = bf16_weight
    layer.bitloom_execution_mode = f"{primitive.value}_bf16_fallback"
    layer.bitloom_fallback_reason = (
        f"Fused CUDA kernel for {primitive.value} not yet integrated; "
        f"executing BF16 F.linear fallback"
    )


def _linear_attach_packed_bitmap_weight(
    self,
    layer: Any,
    packed: BitmapBf16GpuWeight,
) -> None:
    cleanup_offline_bitmap_bf16_parameters(layer)
    sm = packed.sign_mant.contiguous()
    bm = packed.exp_bitmap.contiguous()
    ed = packed.exp_dict.contiguous()
    ee = packed.escape_exps.contiguous()
    bo = packed.block_escape_offsets.contiguous()

    _set_layer_buffer(layer, "bitloom_sign_mant", sm)
    _set_layer_buffer(layer, "bitloom_exp_bitmap", bm)
    _set_layer_buffer(layer, "bitloom_exp_dict", ed)
    _set_layer_buffer(layer, "bitloom_escape_exps", ee)
    _set_layer_buffer(layer, "bitloom_block_escape_offsets", bo)

    import torch

    dev = sm.device
    num_kb = int(sm.shape[1])
    layer.__dict__["_bitloom_bm_shifts16"] = (
        torch.arange(16, dtype=torch.int32, device=dev) * 2
    ).view(1, 1, 1, 16)
    layer.__dict__["_bitloom_bm_shifts8"] = (
        torch.arange(8, dtype=torch.int32, device=dev) * 2
    ).view(1, 1, 1, 8)
    layer.__dict__["_bitloom_bm_kb_offs"] = torch.arange(
        num_kb, dtype=torch.long, device=dev
    ).unsqueeze(0)

    if sm.is_cuda:
        _linear_facade("_ensure_bitmap_ops_registered")()

    layer.bitloom_spec = self.layer_spec
    layer.bitloom_in_features = packed.in_features
    layer.bitloom_out_features = packed.out_features
    layer.bitloom_k_group = packed.k_group
    layer.bitloom_logical_bits = 16
    layer.bitloom_execution_mode = "bitmap_bf16_fused"
    layer.bitloom_fallback_reason = None

    total_bytes = packed.total_bytes
    orig_bf16_bytes = packed.out_features * packed.in_features * 2
    eff_bpw = packed.effective_bpw()
    layer.bitloom_pack_stats = OnlinePackStats(
        out_features=packed.out_features,
        in_features=packed.in_features,
        logical_bits=16,
        k_group=packed.k_group,
        num_escapes=packed.num_escapes,
        escape_rate=packed.escape_rate,
        effective_bpw=eff_bpw,
        packed_bytes=total_bytes,
        original_bf16_bytes=orig_bf16_bytes,
        sinq_used=False,
        has_input_scale=False,
    )


def _linear_dequantize_weight(self, layer: Any) -> torch.Tensor:
    """Reconstruct BF16 weight matrix `[N, K]` (0-ULP lossless for `bitmap_bf16`)."""
    import torch

    if getattr(layer, "bitloom_q_mag", None) is not None:
        return dequantize_lut5_linear_layer(layer)

    sm = getattr(layer, "bitloom_sign_mant", None)
    if sm is not None:
        if getattr(layer, "bitloom_group_scales", None) is not None:
            return dequantize_bitmap_fp8_layer(layer, out_dtype=torch.bfloat16)
        in_f = int(getattr(layer, "bitloom_in_features", int(sm.shape[1]) * int(sm.shape[2])))
        kg = int(getattr(layer, "bitloom_k_group", int(sm.shape[2])))
        packed_bm = BitmapBf16GpuWeight(
            sign_mant=sm,
            exp_bitmap=layer.bitloom_exp_bitmap,
            exp_dict=layer.bitloom_exp_dict,
            escape_exps=layer.bitloom_escape_exps,
            block_escape_offsets=layer.bitloom_block_escape_offsets,
            out_features=int(sm.shape[0]),
            in_features=in_f,
            k_group=kg,
        )
        return unpack_bitmap_bf16_from_gpu(packed_bm)

    mp = getattr(layer, "bitloom_main_plane", None)
    if mp is not None:
        ev = layer.bitloom_escape_values
        rs = getattr(layer, "bitloom_row_scale", None)
        if rs is None:
            rs = layer.bitloom_row_scales
        in_f = int(getattr(layer, "bitloom_in_features", int(mp.shape[1]) * int(mp.shape[2]) * 8))
        kg = int(getattr(layer, "bitloom_k_group", int(mp.shape[2]) * 8))
        pb = getattr(layer, "bitloom_offset_page_bases", None)
        if pb is not None:
            packed_v2 = EscapeInt7V2GpuWeight(
                main_plane=mp,
                escape_values=ev,
                offset_page_bases=pb,
                offset_local_u16=layer.bitloom_offset_local_u16,
                row_scale=rs,
                out_features=int(rs.shape[0]),
                in_features=in_f,
                k_group=kg,
            )
            w_f32 = unpack_escape_int7_v2_from_gpu(packed_v2, dequantize=True)
        else:
            packed_esc = EscapeInt6GpuWeight(
                main_plane=mp,
                escape_values=ev,
                block_escape_offsets=layer.bitloom_block_escape_offsets,
                row_scale=rs,
                out_features=int(rs.shape[0]),
                in_features=in_f,
                logical_bits=int(
                    getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits)
                ),
                k_group=kg,
                escape_value_bits=(6 if ev.dtype == torch.uint8 else 8),
            )
            w_f32 = unpack_escape_int6_from_gpu(packed_esc, dequantize=True)
        isc = getattr(layer, "bitloom_input_scale", None)
        if isc is not None:
            w_f32 = w_f32 * isc.to(device=w_f32.device, dtype=torch.float32).unsqueeze(0)
        return w_f32.to(torch.bfloat16)

    qw = getattr(layer, "bitloom_qweight", None)
    if qw is not None:
        n_rows = int(qw.shape[0])
        k_cols = int(qw.shape[1]) * 8
        si = getattr(layer, "bitloom_ue8m0_scale_indices", None)
        if si is not None:
            g_tot = k_cols // 32
            n_triplets = (g_tot + 7) // 8
            need_bytes = n_triplets * 3
            si_u8 = si.to(torch.uint8).contiguous()
            if int(si_u8.shape[1]) < need_bytes:
                pad = torch.zeros(
                    (n_rows, need_bytes - int(si_u8.shape[1])),
                    dtype=torch.uint8,
                    device=si_u8.device,
                )
                si_pad = torch.cat([si_u8, pad], dim=1)
            else:
                si_pad = si_u8[:, :need_bytes]
            b3 = si_pad.reshape(n_rows, n_triplets, 3).to(torch.int32)
            v24 = b3[:, :, 0] | (b3[:, :, 1] << 8) | (b3[:, :, 2] << 16)
            sh8 = torch.arange(8, dtype=torch.int32, device=si_u8.device).view(1, 1, 8) * 3
            codes = ((v24.unsqueeze(-1) >> sh8) & 0x7).reshape(n_rows, -1)[:, :g_tot]
            sd = layer.bitloom_ue8m0_scale_dict.to(device=si_u8.device, dtype=torch.uint8)
            scales = sd[codes.clamp(max=6).to(torch.long)]
            is_esc = codes == 7
            if bool(is_esc.any()):
                scales = scales.clone()
                scales[is_esc] = layer.bitloom_ue8m0_scale_escapes.to(
                    device=si_u8.device, dtype=torch.uint8
                )
        else:
            scales = layer.bitloom_ue8m0_scales
        v1_w = QatMxfp4GpuWeight(
            qweight=qw,
            ue8m0_scales=scales,
            out_features=n_rows,
            in_features=k_cols,
        )
        return dequantize_qat_mxfp4_to_bf16(v1_w)

    weight = getattr(layer, "weight", None)
    if weight is not None:
        return weight.data
    raise RuntimeError(f"Layer {self.prefix!r} has no weight to dequantize")
