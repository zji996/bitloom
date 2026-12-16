"""BitLoom single-path WxA16 LinearMethod and `nn.Module` wrapper for vLLM & PyTorch.

Supports two weight-loading workflows without touching `bitloom_packer`:
1. Zero-copy loading of pre-packed `escape_int6/7` weights in the unified 1D GPU cache-line
   layout (`main_plane: uint32 [N, kb, 32]`, `escape_values: int8 [E]`,
   `block_escape_offsets: uint32 [N * kb + 1]`, `row_scale: float32 [N]`, optional `input_scale`).
2. Online Packing mode: quantizes raw BF16/FP16/FP32 weights on the fly via SINQ +
   `escape_int6/7` directly on PyTorch (CPU or CUDA) and releases the raw dense weight.

All `torch` imports are deferred to keep the pure-CPU workspace gate free of heavy deps.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import bitloom_kernels.afp8 as _afp8_mod  # noqa: F401
from bitloom_core.bitpack import ESCAPE_SENTINEL_NIBBLE  # noqa: F401
from bitloom_core.schema import (
    VALID_K_GROUPS,
    VALID_LUT5_K_GROUPS,
    FormatPrimitive,
    LayerFormatSpec,
)
from bitloom_kernels.afp8 import (
    afp8_escape_int7_v2_gemm,
    escape_int6_esc6_afp8_prefill_gemm,
)
from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight
from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight
from bitloom_kernels.capability import (  # noqa: F401
    capability_cache_epoch,
    clear_capability_cache,
    probe_device_capability,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)
from bitloom_kernels.ops import (
    bitmap_bf16_gemm,
    ensure_bitmap_bf16_ops_registered,
    ensure_escape_int6_ops_registered,
    ensure_qat_mxfp4_ops_registered,
)
from bitloom_kernels.qat_mxfp4_cuda import QatMxfp4GpuWeight, QatMxfp4V2GpuWeight
from bitloom_kernels.quantize import online_pack_escape_int6, sinq_normalize_torch  # noqa: F401

from bitloom_vllm._linear_bitmap_bf16 import register_offline_bitmap_bf16_parameters
from bitloom_vllm._linear_lut5 import (
    apply_lut5_linear_layer,
    register_offline_lut5_parameters,
)
from bitloom_vllm._linear_packing import (  # noqa: F401
    OnlinePackStats,
    _linear_attach_multi_shard_weights,
    _linear_attach_packed_bitmap_weight,
    _linear_attach_packed_qat_mxfp4_weight,
    _linear_attach_packed_v2_weight,
    _linear_attach_packed_weight,
    _linear_dequantize_weight,
    _linear_load_prepacked_weights,
    _linear_process_weights_after_loading,
    _remove_raw_weight,
    _set_layer_buffer,
    _validate_wxa16_activation,
)
from bitloom_vllm._linear_policy import (  # noqa: F401
    _AFP8_REG_WARNED_KEYS,
    _TRACKED_LAYERS,
    Afp8LoadSummary,
    _collect_bitloom_layers,
    _infer_layer_device,
    _inspect_layer_afp8_eligibility,
    _is_compiling_or_capturing,
    _resolve_layer_afp8_policy,
    _track_layer,
    _warm_layer_afp8_policy,
    refresh_afp8_policy,
    summarize_afp8_load_policy,
)
from bitloom_vllm.bitmap_fp8_linear import apply_bitmap_fp8_layer
from bitloom_vllm.bitmap_fp8_linear import (
    load_prepacked_bitmap_fp8_weights as _load_prepacked_bitmap_fp8,
)
from bitloom_vllm.compat.vllm_v1 import LinearMethodBase, set_weight_attrs
from bitloom_vllm.weight_loader import (
    MultiShardEscapeWeights,
    register_offline_escape_parameters,
    register_offline_qat_mxfp4_parameters,
)

if TYPE_CHECKING:
    import torch

    from bitloom_vllm.config import BitLoomQuantConfig
    from bitloom_vllm.nn_linear import BitLoomLinear

logger = logging.getLogger(__name__)

_VALID_K_GROUPS = VALID_K_GROUPS
_FP8_DTYPES: tuple[Any, ...] | None = None
_FP8_DTYPES_TORCH: Any | None = None
_ESCAPE_INT6_OPS_REGISTERED = False
_BITMAP_BF16_OPS_REGISTERED = False
_QAT_MXFP4_OPS_REGISTERED = False


def _get_fp8_dtypes() -> tuple[Any, ...]:
    global _FP8_DTYPES, _FP8_DTYPES_TORCH
    import torch

    if _FP8_DTYPES is None or _FP8_DTYPES_TORCH is not torch:
        _FP8_DTYPES = tuple(
            dt
            for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
            if (dt := getattr(torch, name, None)) is not None
        )
        _FP8_DTYPES_TORCH = torch
    return _FP8_DTYPES


def _ensure_cuda_ops_registered() -> None:
    global _ESCAPE_INT6_OPS_REGISTERED
    if not _ESCAPE_INT6_OPS_REGISTERED:
        ensure_escape_int6_ops_registered()
        _ESCAPE_INT6_OPS_REGISTERED = True


def _ensure_bitmap_ops_registered() -> None:
    global _BITMAP_BF16_OPS_REGISTERED
    if not _BITMAP_BF16_OPS_REGISTERED:
        ensure_bitmap_bf16_ops_registered()
        _BITMAP_BF16_OPS_REGISTERED = True


def _ensure_qat_mxfp4_ops_registered() -> None:
    global _QAT_MXFP4_OPS_REGISTERED
    if not _QAT_MXFP4_OPS_REGISTERED:
        ensure_qat_mxfp4_ops_registered()
        _QAT_MXFP4_OPS_REGISTERED = True


class BitLoomLinearMethod(LinearMethodBase):
    """vLLM-compatible single-path WxA16 LinearMethod for BitLoom physical primitives.

    Execution paths:
    - `ESCAPE_INT6` on CUDA (BF16): directly invokes `torch.ops.bitloom.escape_int6_gemm`
      with zero HBM dequantization writeback and full CUDA Graph compatibility.
    - `ESCAPE_INT6` on CPU: unpacks via `unpack_escape_int6_from_gpu(dequantize=True)`
      and evaluates reference FP32 linear projection for deterministic testing.
    - `BITMAP_BF16_FP8`: executes native BF16 `F.linear` fallback with explicit telemetry
      until the Gate 2 bitmap CUDA kernel is integrated.
    """

    def __init__(
        self,
        quant_config: BitLoomQuantConfig | None,
        layer_spec: LayerFormatSpec,
        *,
        prefix: str = "",
        online_packing: bool = True,
        use_sinq: bool = True,
        sinq_iters: int = 8,
        escape_target: float = 0.18,
        k_group: int = 256,
    ) -> None:
        if layer_spec.use_hadamard:
            raise ValueError(
                "BitLoom forbids Hadamard rotation on entropy-compressed formats "
                "(violates heavy-tail preservation red line)"
            )
        if layer_spec.primitive is FormatPrimitive.LUT4_SILVER:
            raise ValueError(
                "FormatPrimitive.LUT4_SILVER (lut4_silver) is only supported for MoE routed "
                "experts and cannot be used on dense linear layers; use `bitloom pack-gold` "
                "(lut5_sel) for dense layers."
            )
        if layer_spec.primitive is FormatPrimitive.LUT5_SEL:
            if k_group not in VALID_LUT5_K_GROUPS:
                raise ValueError(
                    f"lut5_sel k_group must be one of {VALID_LUT5_K_GROUPS}, got {k_group}"
                )
        elif k_group not in _VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {_VALID_K_GROUPS}, got {k_group}")

        self.quant_config = quant_config
        self.layer_spec = layer_spec
        self.prefix = prefix
        self.online_packing = online_packing
        self.use_sinq = use_sinq
        self.sinq_iters = sinq_iters
        self.escape_target = escape_target
        self.k_group = k_group

    def create_weights(
        self,
        layer: Any,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        """Allocate raw weight (online packing / BF16 fallback) or pre-packed slots."""
        import torch

        out_features = sum(output_partition_sizes)
        in_features = int(input_size_per_partition)

        layer.bitloom_spec = self.layer_spec
        layer.bitloom_prefix = self.prefix
        layer.bitloom_in_features = in_features
        layer.bitloom_out_features = out_features
        layer.bitloom_k_group = self.k_group
        layer.bitloom_logical_bits = self.layer_spec.logical_bits
        layer.bitloom_execution_mode = "uninitialized"
        layer.bitloom_fallback_reason = None
        layer.bitloom_pack_stats = None

        if not self.online_packing and self.layer_spec.primitive is FormatPrimitive.LUT5_SEL:
            register_offline_lut5_parameters(
                layer,
                prefix=self.prefix,
                input_size_per_partition=in_features,
                output_partition_sizes=list(output_partition_sizes),
                input_size=int(input_size),
                output_size=int(output_size),
                group_size=self.k_group,
                extra_weight_attrs=extra_weight_attrs,
            )
        elif not self.online_packing and self.layer_spec.primitive is FormatPrimitive.ESCAPE_INT6:
            register_offline_escape_parameters(
                layer,
                prefix=self.prefix,
                input_size_per_partition=in_features,
                output_partition_sizes=list(output_partition_sizes),
                input_size=int(input_size),
                output_size=int(output_size),
                k_group=self.k_group,
                logical_bits=self.layer_spec.logical_bits,
                extra_weight_attrs=extra_weight_attrs,
                escape_value_bits=self.layer_spec.escape_value_bits,
            )
        elif not self.online_packing and self.layer_spec.primitive is FormatPrimitive.QAT_MXFP4:
            register_offline_qat_mxfp4_parameters(
                layer,
                prefix=self.prefix,
                input_size_per_partition=in_features,
                output_partition_sizes=list(output_partition_sizes),
                input_size=int(input_size),
                output_size=int(output_size),
                extra_weight_attrs=extra_weight_attrs,
            )
        elif (
            not self.online_packing
            and self.layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
            and self.layer_spec.logical_bits == 16
        ):
            register_offline_bitmap_bf16_parameters(
                layer,
                prefix=self.prefix,
                input_size_per_partition=in_features,
                output_partition_sizes=list(output_partition_sizes),
                input_size=int(input_size),
                output_size=int(output_size),
                k_group=self.k_group,
                extra_weight_attrs=extra_weight_attrs,
            )
        else:
            weight = torch.nn.Parameter(
                torch.empty((out_features, in_features), dtype=params_dtype),
                requires_grad=False,
            )
            set_weight_attrs(
                weight,
                {
                    "input_dim": 1,
                    "output_dim": 0,
                    **extra_weight_attrs,
                },
            )
            if hasattr(layer, "register_parameter"):
                layer.register_parameter("weight", weight)
            else:
                layer.weight = weight

    def load_prepacked_weights(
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
        return _linear_load_prepacked_weights(
            self,
            layer,
            packed_or_tensors,
            input_scale=input_scale,
            prefix=prefix,
            device=device,
        )

    def _attach_packed_weight(
        self,
        layer: Any,
        packed: EscapeInt6GpuWeight,
        input_scale: torch.Tensor | None,
        *,
        sinq_used: bool,
    ) -> None:
        return _linear_attach_packed_weight(self, layer, packed, input_scale, sinq_used=sinq_used)

    def _attach_packed_v2_weight(
        self,
        layer: Any,
        packed: EscapeInt7V2GpuWeight,
        input_scale: torch.Tensor | None,
        *,
        sinq_used: bool,
    ) -> None:
        return _linear_attach_packed_v2_weight(
            self, layer, packed, input_scale, sinq_used=sinq_used
        )

    def _attach_packed_qat_mxfp4_weight(
        self, layer: Any, packed: QatMxfp4GpuWeight | QatMxfp4V2GpuWeight
    ) -> None:
        return _linear_attach_packed_qat_mxfp4_weight(self, layer, packed)

    def _attach_multi_shard_weights(self, layer: Any, multi: MultiShardEscapeWeights) -> None:
        return _linear_attach_multi_shard_weights(self, layer, multi)

    def process_weights_after_loading(self, layer: Any) -> None:
        """Online-pack raw BF16 weight on GPU/CPU or finalize pre-packed weights."""
        return _linear_process_weights_after_loading(self, layer)

    def _attach_packed_bitmap_weight(self, layer: Any, packed: BitmapBf16GpuWeight) -> None:
        return _linear_attach_packed_bitmap_weight(self, layer, packed)

    def load_prepacked_bitmap_weights(
        self,
        layer: Any,
        packed_or_tensors: BitmapBf16GpuWeight | Mapping[str, Any],
        *,
        prefix: str | None = None,
        device: Any = None,
    ) -> BitmapBf16GpuWeight:
        """Zero-copy load pre-packed lossless `bitmap_bf16` weights onto `layer`."""
        eff_prefix = self.prefix if prefix is None else prefix
        if isinstance(packed_or_tensors, BitmapBf16GpuWeight):
            packed = packed_or_tensors.to(device) if device is not None else packed_or_tensors
        elif isinstance(packed_or_tensors, Mapping):
            in_f_hint = getattr(layer, "bitloom_in_features", None)
            packed = BitmapBf16GpuWeight.from_tensors(
                packed_or_tensors,
                prefix=eff_prefix,
                in_features=int(in_f_hint) if in_f_hint else None,
                device=device,
            )
        else:
            raise TypeError(
                f"Expected BitmapBf16GpuWeight or tensor mapping, got {type(packed_or_tensors)!r}"
            )
        self._attach_packed_bitmap_weight(layer, packed)
        _remove_raw_weight(layer)
        return packed

    def load_prepacked_bitmap_fp8_weights(
        self,
        layer: Any,
        packed_or_tensors: BitmapFp8GpuWeight | Mapping[str, Any],
        *,
        prefix: str | None = None,
        device: Any = None,
    ) -> BitmapFp8GpuWeight:
        """Zero-copy load pre-packed `bitmap_fp8` weights onto `layer`."""
        return _load_prepacked_bitmap_fp8(
            self,
            layer,
            packed_or_tensors,
            prefix=prefix,
            device=device,
            set_buffer_fn=_set_layer_buffer,
            remove_raw_fn=_remove_raw_weight,
            stats_cls=OnlinePackStats,
        )

    def dequantize_weight(self, layer: Any) -> torch.Tensor:
        """Reconstruct BF16 weight matrix `[N, K]` (0-ULP lossless for `bitmap_bf16`)."""
        return _linear_dequantize_weight(self, layer)

    def apply(
        self,
        layer: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute WxA16 linear projection via fused SM86 CUDA kernel or CPU/BF16 fallback."""
        import torch

        _validate_wxa16_activation(x)

        if (
            self.layer_spec.primitive is FormatPrimitive.LUT5_SEL
            and getattr(layer, "bitloom_q_mag", None) is not None
        ):
            return apply_lut5_linear_layer(layer, x, bias)

        num_multi_shards = int(getattr(layer, "_bitloom_multi_shard_count", 0))
        if self.layer_spec.primitive is FormatPrimitive.ESCAPE_INT6 and num_multi_shards > 0:
            orig_shape = x.shape
            if x.ndim < 2:
                raise ValueError(
                    f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
                )
            out_features = int(layer.bitloom_out_features)
            first_mp = layer.bitloom_shard_0_main_plane
            is_v2_multi = bool(getattr(layer, "_bitloom_multi_shard_is_v2", False))
            if x.is_cuda and first_mp.is_cuda:
                if x.numel() == 0:
                    return torch.empty(
                        (*orig_shape[:-1], out_features),
                        dtype=x.dtype,
                        device=x.device,
                    )
                if not _ESCAPE_INT6_OPS_REGISTERED:
                    _ensure_cuda_ops_registered()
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
                use_afp8_multi = bool(afp8_min_m > 0 and int(x_2d.shape[0]) >= afp8_min_m)
                eff_bits_multi = int(getattr(layer, "_bitloom_logical_bits", 7))
                is_esc6_multi = bool(getattr(layer, "_bitloom_is_esc6", True))
                parts: list[torch.Tensor] = []
                for idx in range(num_multi_shards):
                    mp_s = getattr(layer, f"bitloom_shard_{idx}_main_plane")
                    ev_s = getattr(layer, f"bitloom_shard_{idx}_escape_values")
                    rs_s = getattr(layer, f"bitloom_shard_{idx}_row_scale")
                    sc_raw = getattr(layer, f"bitloom_shard_{idx}_input_scale", None)
                    sc_s = None
                    if sc_raw is not None:
                        sc_s = (
                            sc_raw if sc_raw.dtype == torch.bfloat16 else sc_raw.to(torch.bfloat16)
                        )
                        if not sc_s.is_contiguous():
                            sc_s = sc_s.contiguous()
                    if is_v2_multi:
                        pb_s = getattr(layer, f"bitloom_shard_{idx}_offset_page_bases")
                        loc_s = getattr(layer, f"bitloom_shard_{idx}_offset_local_u16")
                        if use_afp8_multi:
                            y_s = afp8_escape_int7_v2_gemm(
                                x_2d, mp_s, ev_s, pb_s, loc_s, rs_s, sc_s
                            )
                        else:
                            y_s = torch.ops.bitloom.escape_int7_v2_gemm(
                                x_2d, mp_s, ev_s, pb_s, loc_s, rs_s, sc_s, 3
                            )
                    else:
                        bo_s = getattr(layer, f"bitloom_shard_{idx}_block_escape_offsets")
                        if use_afp8_multi and is_esc6_multi and eff_bits_multi == 7:
                            y_s = escape_int6_esc6_afp8_prefill_gemm(
                                x_2d, mp_s, ev_s, bo_s, rs_s, sc_s, logical_bits=eff_bits_multi
                            )
                        elif is_esc6_multi:
                            y_s = torch.ops.bitloom.escape_int6_esc6_gemm(
                                x_2d, mp_s, ev_s, bo_s, rs_s, sc_s, eff_bits_multi
                            )
                        else:
                            y_s = torch.ops.bitloom.escape_int6_gemm(
                                x_2d, mp_s, ev_s, bo_s, rs_s, sc_s
                            )
                    parts.append(y_s)
                y_2d = torch.cat(parts, dim=-1)
                y = y_2d if x_bf16.ndim == 2 else y_2d.reshape(*orig_shape[:-1], out_features)
                if bias is not None:
                    b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
                    y = y + b
                return y if y.dtype == x.dtype else y.to(x.dtype)

            # CPU fallback for multi-shard layers
            in_features = int(getattr(layer, "bitloom_in_features", orig_shape[-1]))
            k_group = int(getattr(layer, "bitloom_k_group", int(first_mp.shape[2]) * 8))
            x_f32 = x.to(torch.float32)
            parts_cpu: list[torch.Tensor] = []
            for idx in range(num_multi_shards):
                mp_s = getattr(layer, f"bitloom_shard_{idx}_main_plane")
                ev_s = getattr(layer, f"bitloom_shard_{idx}_escape_values")
                rs_s = getattr(layer, f"bitloom_shard_{idx}_row_scale")
                sc_s = getattr(layer, f"bitloom_shard_{idx}_input_scale", None)
                n_s = int(rs_s.shape[0])
                if is_v2_multi:
                    packed_s = EscapeInt7V2GpuWeight(
                        main_plane=mp_s,
                        escape_values=ev_s,
                        offset_page_bases=getattr(layer, f"bitloom_shard_{idx}_offset_page_bases"),
                        offset_local_u16=getattr(layer, f"bitloom_shard_{idx}_offset_local_u16"),
                        row_scale=rs_s,
                        out_features=n_s,
                        in_features=in_features,
                        k_group=k_group,
                    )
                    w_f32 = unpack_escape_int7_v2_from_gpu(packed_s, dequantize=True)
                else:
                    packed_s = EscapeInt6GpuWeight(
                        main_plane=mp_s,
                        escape_values=ev_s,
                        block_escape_offsets=getattr(
                            layer, f"bitloom_shard_{idx}_block_escape_offsets"
                        ),
                        row_scale=rs_s,
                        out_features=n_s,
                        in_features=in_features,
                        logical_bits=int(getattr(layer, "_bitloom_logical_bits", 7)),
                        k_group=k_group,
                        escape_value_bits=6 if getattr(layer, "_bitloom_is_esc6", True) else 8,
                    )
                    w_f32 = unpack_escape_int6_from_gpu(packed_s, dequantize=True)
                x_eff = x_f32 * sc_s.to(torch.float32) if sc_s is not None else x_f32
                parts_cpu.append(torch.nn.functional.linear(x_eff, w_f32, None))
            y_cpu = torch.cat(parts_cpu, dim=-1)
            if bias is not None:
                y_cpu = y_cpu + bias.to(torch.float32)
            return y_cpu.to(x.dtype)

        main_plane = getattr(layer, "bitloom_main_plane", None)
        if self.layer_spec.primitive is FormatPrimitive.ESCAPE_INT6 and main_plane is not None:
            escape_values = layer.bitloom_escape_values
            offset_page_bases = getattr(layer, "bitloom_offset_page_bases", None)
            block_offsets = getattr(layer, "bitloom_block_escape_offsets", None)
            row_scale = getattr(layer, "bitloom_row_scale", None)
            if row_scale is None:
                row_scale = layer.bitloom_row_scales
            input_scale = getattr(layer, "bitloom_input_scale", None)
            out_features = int(row_scale.shape[0])
            orig_shape = x.shape

            if x.ndim < 2:
                raise ValueError(
                    f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
                )

            if x.is_cuda and main_plane.is_cuda:
                if x.numel() == 0:
                    return torch.empty(
                        (*orig_shape[:-1], out_features),
                        dtype=x.dtype,
                        device=x.device,
                    )

                if not _ESCAPE_INT6_OPS_REGISTERED:
                    _ensure_cuda_ops_registered()

                x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
                sc: torch.Tensor | None = None
                if input_scale is not None:
                    sc = (
                        input_scale
                        if input_scale.dtype == torch.bfloat16
                        else input_scale.to(torch.bfloat16)
                    )
                    if not sc.is_contiguous():
                        sc = sc.contiguous()

                x_2d = (
                    (x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous())
                    if x_bf16.ndim == 2
                    else x_bf16.reshape(-1, orig_shape[-1]).contiguous()
                )
                if offset_page_bases is not None:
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
                        y_2d = afp8_escape_int7_v2_gemm(
                            x_2d,
                            main_plane,
                            escape_values,
                            offset_page_bases,
                            layer.bitloom_offset_local_u16,
                            row_scale,
                            sc,
                        )
                    else:
                        y_2d = torch.ops.bitloom.escape_int7_v2_gemm(
                            x_2d,
                            main_plane,
                            escape_values,
                            offset_page_bases,
                            layer.bitloom_offset_local_u16,
                            row_scale,
                            sc,
                            3,
                        )
                else:
                    eff_bits = getattr(layer, "_bitloom_logical_bits", None)
                    if eff_bits is None:
                        eff_bits = int(
                            getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits)
                        )
                    is_esc6 = getattr(layer, "_bitloom_is_esc6", None)
                    if is_esc6 is None:
                        is_esc6 = escape_values.dtype == torch.uint8
                    use_afp8 = False
                    if is_esc6 and eff_bits == 7:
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
                        use_afp8 = afp8_min_m > 0 and int(x_2d.shape[0]) >= afp8_min_m
                    if use_afp8:
                        y_2d = escape_int6_esc6_afp8_prefill_gemm(
                            x_2d,
                            main_plane,
                            escape_values,
                            block_offsets,
                            row_scale,
                            sc,
                            logical_bits=eff_bits,
                        )
                    elif is_esc6:
                        y_2d = torch.ops.bitloom.escape_int6_esc6_gemm(
                            x_2d, main_plane, escape_values, block_offsets, row_scale, sc, eff_bits
                        )
                    else:
                        y_2d = torch.ops.bitloom.escape_int6_gemm(
                            x_2d, main_plane, escape_values, block_offsets, row_scale, sc
                        )
                y = y_2d if x_bf16.ndim == 2 else y_2d.reshape(*orig_shape[:-1], out_features)

                if bias is not None:
                    b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
                    y = y + b

                return y if y.dtype == x.dtype else y.to(x.dtype)

            # CPU / non-CUDA reference fallback (exact unpack -> FP32 F.linear)
            in_features = int(getattr(layer, "bitloom_in_features", orig_shape[-1]))
            k_group = int(getattr(layer, "bitloom_k_group", int(main_plane.shape[2]) * 8))
            if offset_page_bases is not None:
                packed_v2 = EscapeInt7V2GpuWeight(
                    main_plane=main_plane,
                    escape_values=escape_values,
                    offset_page_bases=offset_page_bases,
                    offset_local_u16=layer.bitloom_offset_local_u16,
                    row_scale=row_scale,
                    out_features=out_features,
                    in_features=in_features,
                    k_group=k_group,
                )
                w_f32 = unpack_escape_int7_v2_from_gpu(packed_v2, dequantize=True)
            else:
                packed = EscapeInt6GpuWeight(
                    main_plane=main_plane,
                    escape_values=escape_values,
                    block_escape_offsets=block_offsets,
                    row_scale=row_scale,
                    out_features=out_features,
                    in_features=in_features,
                    logical_bits=int(
                        getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits)
                    ),
                    k_group=k_group,
                    escape_value_bits=(6 if escape_values.dtype == torch.uint8 else 8),
                )
                w_f32 = unpack_escape_int6_from_gpu(packed, dequantize=True)
            x_f32 = x.to(torch.float32)
            if input_scale is not None:
                x_f32 = x_f32 * input_scale.to(device=x.device, dtype=torch.float32)
            b_f32 = bias.to(device=x.device, dtype=torch.float32) if bias is not None else None
            y_f32 = torch.nn.functional.linear(x_f32, w_f32.to(device=x.device), b_f32)
            return y_f32.to(x.dtype)

        qweight = getattr(layer, "bitloom_qweight", None)
        if self.layer_spec.primitive is FormatPrimitive.QAT_MXFP4 and qweight is not None:
            out_features = int(qweight.shape[0])
            orig_shape = x.shape
            if x.ndim < 2:
                raise ValueError(
                    f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
                )
            if x.is_cuda and qweight.is_cuda:
                if x.numel() == 0:
                    return torch.empty(
                        (*orig_shape[:-1], out_features), dtype=x.dtype, device=x.device
                    )
                if not _QAT_MXFP4_OPS_REGISTERED:
                    _ensure_qat_mxfp4_ops_registered()
                x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
                x_2d = (
                    (x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous())
                    if x_bf16.ndim == 2
                    else x_bf16.reshape(-1, orig_shape[-1]).contiguous()
                )
                if getattr(layer, "bitloom_ue8m0_scale_indices", None) is not None:
                    y_2d = torch.ops.bitloom.qat_mxfp4_v2_gemm(
                        x_2d,
                        qweight,
                        layer.bitloom_ue8m0_scale_dict,
                        layer.bitloom_ue8m0_scale_indices,
                        layer.bitloom_ue8m0_scale_escapes,
                        layer.bitloom_ue8m0_scale_escape_offsets,
                    )
                else:
                    y_2d = torch.ops.bitloom.qat_mxfp4_gemm(
                        x_2d,
                        qweight,
                        layer.bitloom_ue8m0_scales,
                    )
                y = y_2d if x_bf16.ndim == 2 else y_2d.reshape(*orig_shape[:-1], out_features)
                if bias is not None:
                    b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
                    y = y + b
                return y if y.dtype == x.dtype else y.to(x.dtype)

            w_bf16 = self.dequantize_weight(layer)
            x_f32 = x.to(torch.float32)
            b_f32 = bias.to(device=x.device, dtype=torch.float32) if bias is not None else None
            y_f32 = torch.nn.functional.linear(
                x_f32, w_bf16.to(device=x.device, dtype=torch.float32), b_f32
            )
            return y_f32.to(x.dtype)

        sign_mant = getattr(layer, "bitloom_sign_mant", None)
        if self.layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8 and sign_mant is not None:
            if getattr(layer, "bitloom_group_scales", None) is not None:
                return apply_bitmap_fp8_layer(layer, x, bias)
            exp_bitmap = layer.bitloom_exp_bitmap
            exp_dict = layer.bitloom_exp_dict
            escape_exps = layer.bitloom_escape_exps
            block_offsets = layer.bitloom_block_escape_offsets
            out_features = int(sign_mant.shape[0])
            orig_shape = x.shape

            if x.ndim < 2:
                raise ValueError(
                    f"BitLoomLinearMethod expects activation ndim >= 2, got {tuple(orig_shape)}"
                )

            if x.is_cuda and sign_mant.is_cuda:
                if x.numel() == 0:
                    return torch.empty(
                        (*orig_shape[:-1], out_features),
                        dtype=x.dtype,
                        device=x.device,
                    )
                if not _BITMAP_BF16_OPS_REGISTERED:
                    _ensure_bitmap_ops_registered()
                y = bitmap_bf16_gemm(
                    x,
                    sign_mant,
                    exp_bitmap,
                    exp_dict,
                    escape_exps,
                    block_offsets,
                )
                if bias is not None:
                    b = bias if bias.dtype == y.dtype else bias.to(y.dtype)
                    y = y + b
                return y if y.dtype == x.dtype else y.to(x.dtype)

            w_bf16 = self.dequantize_weight(layer)
            x_f32 = x.to(torch.float32)
            b_f32 = bias.to(device=x.device, dtype=torch.float32) if bias is not None else None
            y_f32 = torch.nn.functional.linear(
                x_f32, w_bf16.to(device=x.device, dtype=torch.float32), b_f32
            )
            return y_f32.to(x.dtype)

        # Native BF16 fallback (bitmap_fp8 or other non-packed primitives)
        weight = getattr(layer, "weight", None)
        if weight is None:
            raise RuntimeError(f"Layer {self.prefix!r} has no executable weight tensor")

        x_in = x if x.dtype == weight.dtype else x.to(weight.dtype)
        b_in = bias if (bias is None or bias.dtype == weight.dtype) else bias.to(weight.dtype)
        out = torch.nn.functional.linear(x_in, weight, b_in)
        return out if out.dtype == x.dtype else out.to(x.dtype)


from bitloom_vllm._linear_embedding import (  # noqa: E402, F401
    _BITMAP_PARAM_SUFFIXES,
    BitLoomEmbeddingMethod,
    _cleanup_offline_bitmap_parameters,
    _OfflineBitmapStaging,
    _resolve_offline_bitmap_vocab_slice,
    _slice_and_pad_offline_bitmap_vocab,
)


def __getattr__(name: str) -> Any:
    if name == "BitLoomLinear":
        from bitloom_vllm.nn_linear import BitLoomLinear

        return BitLoomLinear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Afp8LoadSummary",
    "BitLoomEmbeddingMethod",
    "BitLoomLinear",
    "BitLoomLinearMethod",
    "ESCAPE_SENTINEL_NIBBLE",
    "OnlinePackStats",
    "online_pack_escape_int6",
    "refresh_afp8_policy",
    "sinq_normalize_torch",
    "summarize_afp8_load_policy",
]
