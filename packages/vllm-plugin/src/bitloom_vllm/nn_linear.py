"""PyTorch ``nn.Module`` linear wrapper executing BitLoom single-path WxA16 kernels.

Imported lazily via PEP 562 ``__getattr__`` in ``bitloom_vllm`` and ``bitloom_vllm.linear``
so the pure-CPU workspace gate never imports PyTorch unless ``BitLoomLinear`` is accessed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from bitloom_core.schema import FormatPrimitive, LayerFormatSpec, ScaleGranularity
from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight
from bitloom_kernels.bitmap_fp8 import BitmapFp8GpuWeight
from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight

from bitloom_vllm.linear import BitLoomLinearMethod, OnlinePackStats

if TYPE_CHECKING:
    from bitloom_vllm.config import BitLoomQuantConfig


class BitLoomLinear(torch.nn.Module):
    """Drop-in ``nn.Linear`` replacement executing BitLoom WxA16 (``escape_int6_gemm``)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        quant_method: BitLoomLinearMethod | None = None,
        layer_spec: LayerFormatSpec | None = None,
        prefix: str = "",
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.prefix = prefix
        spec = layer_spec or LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
        self.quant_method = quant_method or BitLoomLinearMethod(
            None, spec, prefix=prefix, online_packing=True
        )
        params_dtype = dtype if dtype is not None else torch.bfloat16
        self.quant_method.create_weights(
            self,
            input_size_per_partition=self.in_features,
            output_partition_sizes=[self.out_features],
            input_size=self.in_features,
            output_size=self.out_features,
            params_dtype=params_dtype,
        )
        if bias:
            self.register_parameter(
                "bias",
                torch.nn.Parameter(
                    torch.zeros((self.out_features,), dtype=params_dtype, device=device),
                    requires_grad=False,
                ),
            )
        else:
            self.register_parameter("bias", None)

        if device is not None:
            self.to(device)

    @property
    def bitloom_row_scales(self) -> Any:
        """Read-only transitional alias for ``bitloom_row_scale``."""
        return self._buffers.get("bitloom_row_scale")

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Preserve FP32 dtype on bitloom_row_scale and BF16 dtype on bitloom_group_scales
        res = super()._apply(fn, recurse=recurse)
        row_scale = self._buffers.get("bitloom_row_scale")
        if row_scale is not None and row_scale.dtype != torch.float32:
            self._buffers["bitloom_row_scale"] = row_scale.to(torch.float32).contiguous()
        group_scales = self._buffers.get("bitloom_group_scales")
        if group_scales is not None and group_scales.dtype != torch.bfloat16:
            self._buffers["bitloom_group_scales"] = group_scales.to(torch.bfloat16).contiguous()
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x, self.bias)

    def weight_bytes_packed(self) -> int:
        stats: OnlinePackStats | None = getattr(self, "bitloom_pack_stats", None)
        if stats is not None:
            return stats.packed_bytes
        weight = getattr(self, "weight", None)
        if weight is not None:
            return int(weight.numel() * weight.element_size())
        return 0

    def weight_bytes_bf16(self) -> int:
        return self.in_features * self.out_features * 2

    def effective_bpw(self) -> float:
        elems = self.in_features * self.out_features
        return (self.weight_bytes_packed() * 8.0 / elems) if elems else 0.0

    @classmethod
    def from_linear(
        cls,
        linear: torch.nn.Linear,
        *,
        quant_config: BitLoomQuantConfig | None = None,
        layer_spec: LayerFormatSpec | None = None,
        prefix: str = "",
        use_sinq: bool = True,
        sinq_iters: int = 8,
        escape_target: float = 0.18,
        k_group: int = 256,
        device: Any = None,
    ) -> BitLoomLinear:
        spec = layer_spec or LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
        method = BitLoomLinearMethod(
            quant_config,
            spec,
            prefix=prefix,
            online_packing=True,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            escape_target=escape_target,
            k_group=k_group,
        )
        target_dev = device if device is not None else linear.weight.device
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            quant_method=method,
            layer_spec=spec,
            prefix=prefix,
            device=None,
            dtype=linear.weight.dtype,
        )
        with torch.no_grad():
            mod.weight.data = linear.weight.detach().to(device=target_dev)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.data = linear.bias.detach().to(device=target_dev, dtype=torch.bfloat16)
        method.process_weights_after_loading(mod)
        return mod

    @classmethod
    def from_prepacked(
        cls,
        packed_or_tensors: (
            EscapeInt6GpuWeight | BitmapFp8GpuWeight | BitmapBf16GpuWeight | Mapping[str, Any]
        ),
        *,
        in_features: int | None = None,
        out_features: int | None = None,
        bias: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        quant_config: BitLoomQuantConfig | None = None,
        layer_spec: LayerFormatSpec | None = None,
        prefix: str = "",
        k_group: int = 256,
        device: Any = None,
    ) -> BitLoomLinear:
        if isinstance(packed_or_tensors, EscapeInt6GpuWeight):
            in_f = packed_or_tensors.in_features
            out_f = packed_or_tensors.out_features
            eff_k_group = packed_or_tensors.k_group
            spec = layer_spec or LayerFormatSpec(
                primitive=FormatPrimitive.ESCAPE_INT6,
                logical_bits=packed_or_tensors.logical_bits,
                k_group=eff_k_group,
            )
        elif isinstance(packed_or_tensors, BitmapFp8GpuWeight):
            in_f = packed_or_tensors.in_features
            out_f = packed_or_tensors.out_features
            eff_k_group = packed_or_tensors.k_group
            spec = layer_spec or LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=8,
                scale_granularity=ScaleGranularity.GROUP_128,
                k_group=eff_k_group,
            )
        elif isinstance(packed_or_tensors, BitmapBf16GpuWeight):
            in_f = packed_or_tensors.in_features
            out_f = packed_or_tensors.out_features
            eff_k_group = packed_or_tensors.k_group
            spec = layer_spec or LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                k_group=eff_k_group,
            )
        else:
            if in_features is None or out_features is None:
                raise ValueError(
                    "in_features and out_features are required when loading from a tensor dict"
                )
            in_f = int(in_features)
            out_f = int(out_features)
            eff_k_group = k_group
            eff_bits = layer_spec.logical_bits if layer_spec is not None else 7
            spec = layer_spec or LayerFormatSpec(
                primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=eff_bits
            )

        method = BitLoomLinearMethod(
            quant_config,
            spec,
            prefix=prefix,
            online_packing=False,
            k_group=eff_k_group,
        )
        mod = cls(
            in_f,
            out_f,
            bias=bias is not None,
            quant_method=method,
            layer_spec=spec,
            prefix=prefix,
            device=None,
        )
        packed = method.load_prepacked_weights(
            mod,
            packed_or_tensors,
            input_scale=input_scale,
            prefix=prefix,
            device=device,
        )
        if bias is not None and mod.bias is not None:
            ref_buf = packed.main_plane if hasattr(packed, "main_plane") else packed.sign_mant
            with torch.no_grad():
                mod.bias.data = bias.detach().to(device=ref_buf.device, dtype=torch.bfloat16)
        method.process_weights_after_loading(mod)
        return mod

    def extra_repr(self) -> str:
        mode = getattr(self, "bitloom_execution_mode", "?")
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={mode}, "
            f"bpw={self.effective_bpw():.2f}"
        )


__all__ = ["BitLoomLinear"]
