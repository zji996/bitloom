"""Offline `qat_mxfp4` (v1 & v2) parameter registration and TP slicing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALES,
)
from bitloom_kernels.qat_mxfp4_cuda import QatMxfp4GpuWeight, QatMxfp4V2GpuWeight

from bitloom_vllm._weight_loader_slice import OFFLINE_QAT_MXFP4_PARAM_SUFFIXES
from bitloom_vllm.compat.vllm_v1 import is_row_parallel_linear, set_weight_attrs

if TYPE_CHECKING:
    import torch


@dataclass
class _OfflineQatMxfp4State:
    prefix: str
    in_features: int
    out_features: int
    input_size_total: int
    output_size_total: int
    mode: str
    target_device: Any
    tensors: dict[str, Any] = field(default_factory=dict)


def register_offline_qat_mxfp4_parameters(
    layer: Any,
    *,
    prefix: str,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    extra_weight_attrs: dict[str, Any],
) -> _OfflineQatMxfp4State:
    """Register zero-byte placeholders + `weight_loader` hooks for offline `qat_mxfp4` v1/v2."""
    import torch

    out_features = int(sum(output_partition_sizes))
    in_features = int(input_size_per_partition)
    mode = "row" if is_row_parallel_linear(layer) else "col"

    placeholders: dict[str, torch.Tensor] = {
        TENSOR_SUFFIX_QWEIGHT: torch.empty((0, 0), dtype=torch.uint32),
        TENSOR_SUFFIX_UE8M0_SCALES: torch.empty((0, 0), dtype=torch.uint8),
        TENSOR_SUFFIX_UE8M0_SCALE_DICT: torch.empty((0,), dtype=torch.uint8),
        TENSOR_SUFFIX_UE8M0_SCALE_INDICES: torch.empty((0, 0), dtype=torch.uint8),
        TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES: torch.empty((0,), dtype=torch.uint8),
        TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS: torch.empty((0,), dtype=torch.uint32),
    }
    state = _OfflineQatMxfp4State(
        prefix=prefix,
        in_features=in_features,
        out_features=out_features,
        input_size_total=int(input_size),
        output_size_total=int(output_size),
        mode=mode,
        target_device=placeholders[TENSOR_SUFFIX_QWEIGHT].device,
    )
    layer._bitloom_qat_offline_state = state
    filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}

    def _make_loader(suffix: str) -> Callable[..., None]:
        def _loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: Any = None,
        ) -> None:
            del loaded_shard_id
            eff_dev = param.device if param.device.type != "meta" else state.target_device
            state.target_device = eff_dev
            state.tensors[suffix] = loaded_weight

        return _loader

    for suffix, init_t in placeholders.items():
        param = torch.nn.Parameter(init_t, requires_grad=False)
        set_weight_attrs(param, {**filtered_extra, "weight_loader": _make_loader(suffix)})
        if hasattr(layer, "register_parameter"):
            layer.register_parameter(suffix, param)
        else:
            setattr(layer, suffix, param)
    return state


def cleanup_offline_qat_mxfp4_parameters(layer: Any) -> None:
    import torch  # noqa: PLC0415

    params = getattr(layer, "_parameters", None)
    for suffix in OFFLINE_QAT_MXFP4_PARAM_SUFFIXES:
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
    state = getattr(layer, "_bitloom_qat_offline_state", None)
    if state is not None:
        state.tensors.clear()
        delattr(layer, "_bitloom_qat_offline_state")


def finalize_offline_qat_mxfp4_weights(
    layer: Any,
) -> QatMxfp4GpuWeight | QatMxfp4V2GpuWeight:
    """Finalize offline `qat_mxfp4` (v1) or `qat_mxfp4_v2` (v2) tensors with TP slicing."""
    import torch

    state: _OfflineQatMxfp4State | None = getattr(layer, "_bitloom_qat_offline_state", None)
    if state is None:
        raise RuntimeError(f"Layer {getattr(layer, 'bitloom_prefix', '')!r} has no qat_mxfp4 state")
    raw = state.tensors
    dev = state.target_device
    if TENSOR_SUFFIX_QWEIGHT not in raw:
        raise RuntimeError(f"Layer {state.prefix!r} missing required qweight tensor")

    qw_raw = raw[TENSOR_SUFFIX_QWEIGHT]
    has_v2 = any(
        k in raw
        for k in (
            TENSOR_SUFFIX_UE8M0_SCALE_DICT,
            TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
            TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
            TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
        )
    )
    has_v1 = TENSOR_SUFFIX_UE8M0_SCALES in raw
    if has_v1 and has_v2:
        raise ValueError(f"Layer {state.prefix!r} cannot mix qat_mxfp4 v1 and v2 scale tensors")

    disable_tp = bool(getattr(layer, "disable_tp", False))
    eff_tp_size = 1 if disable_tp else int(getattr(layer, "tp_size", 1))
    eff_tp_rank = 0 if eff_tp_size == 1 else int(getattr(layer, "tp_rank", 0))

    if has_v2:
        for req in (
            TENSOR_SUFFIX_UE8M0_SCALE_DICT,
            TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
            TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
            TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
        ):
            if req not in raw:
                raise RuntimeError(f"Layer {state.prefix!r} missing qat_mxfp4_v2 tensor {req!r}")
        sd_raw = raw[TENSOR_SUFFIX_UE8M0_SCALE_DICT].to(device=dev, dtype=torch.uint8).contiguous()
        si_raw = raw[TENSOR_SUFFIX_UE8M0_SCALE_INDICES]
        se_raw = raw[TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES]
        so_raw = raw[TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS]

        if (
            state.mode == "col"
            and eff_tp_size > 1
            and int(qw_raw.shape[0]) == state.output_size_total
        ):
            n0 = eff_tp_rank * state.out_features
            n1 = n0 + state.out_features
            qw = qw_raw[n0:n1].to(device=dev, dtype=torch.uint32).contiguous()
            si = si_raw[n0:n1].to(device=dev, dtype=torch.uint8).contiguous()
            if int(se_raw.numel()) == 0 or int(so_raw.numel()) == 0:
                se = torch.empty((0,), dtype=torch.uint8, device=dev)
                so = torch.empty((0,), dtype=torch.uint32, device=dev)
            else:
                so_sub = so_raw[n0 : n1 + 1].to(dtype=torch.int64)
                e0, e1 = int(so_sub[0].item()), int(so_sub[-1].item())
                if e1 == e0:
                    se = torch.empty((0,), dtype=torch.uint8, device=dev)
                    so = torch.empty((0,), dtype=torch.uint32, device=dev)
                else:
                    se = se_raw[e0:e1].to(device=dev, dtype=torch.uint8).contiguous()
                    so = (so_sub - e0).to(device=dev, dtype=torch.uint32).contiguous()
        elif (
            state.mode == "row"
            and eff_tp_size > 1
            and int(qw_raw.shape[1]) * 8 == state.input_size_total
        ):
            from bitloom_kernels.qat_mxfp4_cuda import pack_qat_mxfp4_v2_from_v1  # noqa: PLC0415

            k0 = eff_tp_rank * state.in_features
            k1 = k0 + state.in_features
            qw = qw_raw[:, k0 // 8 : k1 // 8].to(device=dev, dtype=torch.uint32).contiguous()
            # Unpack 3-bit scales on CPU in pure PyTorch -> slice K groups -> repack v2
            n_rows = int(qw_raw.shape[0])
            g_tot = state.input_size_total // 32
            si_cpu = si_raw.detach().to("cpu", dtype=torch.uint8).contiguous()
            n_triplets = (g_tot + 7) // 8
            need_bytes = n_triplets * 3
            if int(si_cpu.shape[1]) < need_bytes:
                pad_b = torch.zeros((n_rows, need_bytes - int(si_cpu.shape[1])), dtype=torch.uint8)
                si_padded = torch.cat([si_cpu, pad_b], dim=1)
            else:
                si_padded = si_cpu[:, :need_bytes]
            b3 = si_padded.reshape(n_rows, n_triplets, 3).to(torch.int32)
            v24 = b3[:, :, 0] | (b3[:, :, 1] << 8) | (b3[:, :, 2] << 16)
            sh8 = torch.arange(8, dtype=torch.int32).view(1, 1, 8) * 3
            codes = ((v24.unsqueeze(-1) >> sh8) & 0x7).reshape(n_rows, -1)[:, :g_tot]
            sd_cpu = sd_raw.detach().to("cpu", dtype=torch.uint8)
            scales_cpu = sd_cpu[codes.clamp(max=6).to(torch.long)]
            is_esc = codes == 7
            if bool(is_esc.any()):
                scales_cpu = scales_cpu.clone()
                scales_cpu[is_esc] = se_raw.detach().to("cpu", dtype=torch.uint8)
            sub_sc = scales_cpu[:, k0 // 32 : k1 // 32].to(device=dev).contiguous()
            v1_sub = QatMxfp4GpuWeight(
                qweight=qw,
                ue8m0_scales=sub_sc,
                out_features=n_rows,
                in_features=state.in_features,
            )
            return pack_qat_mxfp4_v2_from_v1(v1_sub, device=dev)
        else:
            qw = qw_raw.to(device=dev, dtype=torch.uint32).contiguous()
            si = si_raw.to(device=dev, dtype=torch.uint8).contiguous()
            se = se_raw.to(device=dev, dtype=torch.uint8).contiguous()
            so = so_raw.to(device=dev, dtype=torch.uint32).contiguous()

        return QatMxfp4V2GpuWeight(
            qweight=qw,
            ue8m0_scale_dict=sd_raw,
            ue8m0_scale_indices=si,
            ue8m0_scale_escapes=se,
            ue8m0_scale_escape_offsets=so,
            out_features=int(qw.shape[0]),
            in_features=int(qw.shape[1]) * 8,
        )

    if not has_v1:
        raise RuntimeError(f"Layer {state.prefix!r} missing qat_mxfp4 scale tensors")
    sc_raw = raw[TENSOR_SUFFIX_UE8M0_SCALES]
    if state.mode == "col" and eff_tp_size > 1 and int(qw_raw.shape[0]) == state.output_size_total:
        n0 = eff_tp_rank * state.out_features
        n1 = n0 + state.out_features
        qw = qw_raw[n0:n1].to(device=dev, dtype=torch.uint32).contiguous()
        sc = sc_raw[n0:n1].to(device=dev, dtype=torch.uint8).contiguous()
    elif (
        state.mode == "row"
        and eff_tp_size > 1
        and int(qw_raw.shape[1]) * 8 == state.input_size_total
    ):
        k0 = eff_tp_rank * state.in_features
        k1 = k0 + state.in_features
        qw = qw_raw[:, k0 // 8 : k1 // 8].to(device=dev, dtype=torch.uint32).contiguous()
        sc = sc_raw[:, k0 // 32 : k1 // 32].to(device=dev, dtype=torch.uint8).contiguous()
    else:
        qw = qw_raw.to(device=dev, dtype=torch.uint32).contiguous()
        sc = sc_raw.to(device=dev, dtype=torch.uint8).contiguous()
    return QatMxfp4GpuWeight(
        qweight=qw,
        ue8m0_scales=sc,
        out_features=int(qw.shape[0]),
        in_features=int(qw.shape[1]) * 8,
    )
