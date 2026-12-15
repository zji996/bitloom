"""Offline 3D Reverse MoE expert bit-packer and safetensors checkpoint exporter.

Packs routed MoE expert weights (`w13 [E, 2*I, H]`, `w2 [E, H, I]`), optional built-in
shared experts (`shared_w13`, `shared_w2`), and `SuperExpertPolicy` into contiguous
zero-copy `.safetensors` buffers + `bitloom_config.json` (`online_packing=False`):
- Homogeneous backbone experts (`[E_b, ...]`) packed with a globally monotonic
  `block_escape_offsets` sentinel (`[E_b * N * kb + 1]`, or `(0,)` when `E_b == 0`)
  and per-expert BF16 SINQ `input_scale` (`[E_b, K]`).
- Super Experts (`m <= 4`) stripped into lossless BF16 `[m, 2*I, H]` / `[m, H, I]`.
- Optional built-in shared experts packed as `escape_int7` or retained in BF16.
- Defaults to layer-by-layer / expert-by-expert streaming GPU quantization (`device="auto"`,
  `< 2 GiB` peak VRAM, bit-identical to `BitLoomFusedMoEMethod` online packing) and falls
  back automatically to pure-CPU NumPy when CUDA or PyTorch is unavailable.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    SUPPORTED_FORMAT_VERSIONS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)

from bitloom_packer.encoders._moe_ckpt_gold import (
    _export_bitmap_bf16_layer as _export_bitmap_bf16_layer,
)
from bitloom_packer.encoders._moe_ckpt_gold import (
    pack_gold_checkpoint as pack_gold_checkpoint,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    PackedMoELayerExport as PackedMoELayerExport,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_backbone_3d_cpu as _pack_backbone_3d_cpu,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_backbone_3d_gpu as _pack_backbone_3d_gpu,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_backbone_3d_v2_cpu as _pack_backbone_3d_v2_cpu,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_backbone_3d_v2_gpu as _pack_backbone_3d_v2_gpu,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_shared_2d as _pack_shared_2d,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _pack_shared_2d_v2 as _pack_shared_2d_v2,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    _sinq_normalize_torch_early_stop as _sinq_normalize_torch_early_stop,
)
from bitloom_packer.encoders._moe_ckpt_pack import (
    export_packed_moe_layer as export_packed_moe_layer,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _CANONICAL_MOE_TAIL_RE as _CANONICAL_MOE_TAIL_RE,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _PER_EXPERT_RE as _PER_EXPERT_RE,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    DEFAULT_GOLD_V2_SINQ_TOL as DEFAULT_GOLD_V2_SINQ_TOL,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _control_plane_skip_hint as _control_plane_skip_hint,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _discover_moe_layers_from_entries as _discover_moe_layers_from_entries,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _extract_bf16_as_f32_numpy as _extract_bf16_as_f32_numpy,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_control_plane_tensor as _is_control_plane_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_draft_head_tensor as _is_draft_head_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_host_offload_ngram_tensor as _is_host_offload_ngram_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_mtp_tensor as _is_mtp_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_router_tensor as _is_router_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _is_torch_tensor as _is_torch_tensor,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _iter_discovered_moe_layers_from_path as _iter_discovered_moe_layers_from_path,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _per_expert_2d_moe_prefix as _per_expert_2d_moe_prefix,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _tensor_shape_2d as _tensor_shape_2d,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _tensor_shape_3d as _tensor_shape_3d,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    resolve_super_expert_ids as resolve_super_expert_ids,
)
from bitloom_packer.encoders.checkpoint import (
    _copy_hf_auxiliary_files,
    resolve_pack_device,
)
from bitloom_packer.encoders.lut4_silver_ckpt import (
    pack_silver_lut4_checkpoint as pack_silver_checkpoint,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    write_safetensors_file,
)


def pack_moe_checkpoint(
    layers_or_src: Mapping[str, Mapping[str, Any]] | str | Path,
    out_dir: str | Path,
    *,
    super_expert_policy: SuperExpertPolicy | None = None,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    device: str = "auto",
    passthrough_tensors: Mapping[str, Any] | None = None,
    passthrough_bf16_keys: set[str] | frozenset[str] = frozenset(),
    hf_config: Mapping[str, Any] | None = None,
    escape_value_bits: int | None = None,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    sinq_tol: float | None = None,
    recipe: str = "auto",
    resume: bool = False,
    verify_zero_ulp: bool = False,
) -> dict[str, Any]:
    """Export one or more Reverse MoE layers into a complete offline BitLoom checkpoint dir."""
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    eff_ev_bits = (
        (6 if format_version == FORMAT_VERSION_V2 else 8)
        if escape_value_bits is None
        else int(escape_value_bits)
    )
    if eff_ev_bits not in (6, 8):
        raise ValueError(f"escape_value_bits must be 6 or 8, got {eff_ev_bits}")
    if format_version == FORMAT_VERSION_V2 and not (logical_bits == 7 and eff_ev_bits == 6):
        raise ValueError(
            f"format_version {FORMAT_VERSION_V2!r} requires logical_bits=7 and "
            f"escape_value_bits=6, got logical_bits={logical_bits}, escape_value_bits={eff_ev_bits}"
        )
    eff_sinq_tol = (
        (DEFAULT_GOLD_V2_SINQ_TOL if format_version == FORMAT_VERSION_V2 else 0.0)
        if sinq_tol is None
        else float(sinq_tol)
    )
    resolved_device = resolve_pack_device(device)
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)
    else:
        torch_dev_for_mem = None
    policy = super_expert_policy if super_expert_policy is not None else SuperExpertPolicy()
    dst_path = Path(out_dir)

    src_path: Path | None = None
    eff_hf_cfg: Mapping[str, Any] | None = hf_config
    raw_passthrough_entries: dict[str, SafetensorEntry] = {}

    if isinstance(layers_or_src, (str, Path)):
        src_path = Path(layers_or_src)
        if not src_path.exists():
            raise FileNotFoundError(f"MoE source path not found: {src_path}")
        if eff_hf_cfg is None and src_path.is_dir() and (src_path / "config.json").is_file():
            eff_hf_cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
        layer_iter, raw_passthrough_entries = _iter_discovered_moe_layers_from_path(src_path)
    elif isinstance(layers_or_src, Mapping):
        if not layers_or_src:
            raise ValueError("layers_or_src mapping must contain at least one MoE layer")
        layer_iter = iter(layers_or_src.items())
    else:
        raise TypeError(
            f"Expected layer mapping or source path for layers_or_src, got {type(layers_or_src)!r}"
        )

    all_arrays: dict[str, np.ndarray] = {}
    all_bf16_keys: set[str] = set(passthrough_bf16_keys)
    layer_records: list[dict[str, Any]] = []
    total_orig_bytes = 0
    total_packed_bytes = 0

    for prefix, spec in layer_iter:
        if "w13" not in spec or "w2" not in spec:
            raise ValueError(f"MoE layer {prefix!r} must provide both 'w13' and 'w2'")
        exported = export_packed_moe_layer(
            prefix,
            spec["w13"],
            spec["w2"],
            shared_w13=spec.get("shared_w13"),
            shared_w2=spec.get("shared_w2"),
            super_expert_policy=policy,
            logical_bits=logical_bits,
            escape_target=escape_target,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            k_group=k_group,
            device=resolved_device,
            escape_value_bits=eff_ev_bits,
            rd_waterfill=rd_waterfill,
            format_version=format_version,
            outlier_guard_ratio=outlier_guard_ratio,
            sinq_tol=eff_sinq_tol,
        )
        all_arrays.update(exported.tensors)
        all_bf16_keys.update(exported.bf16_keys)
        total_orig_bytes += exported.original_bf16_bytes
        total_packed_bytes += exported.physical_packed_bytes
        layer_records.append(
            {
                "prefix": exported.prefix,
                "num_experts": exported.num_experts,
                "hidden_size": exported.hidden_size,
                "intermediate_size": exported.intermediate_size,
                "backbone_experts": len(exported.backbone_expert_ids),
                "super_expert_ids": list(exported.super_expert_ids),
                "shared_mode": exported.shared_mode,
                "k_group": exported.k_group,
                "logical_bits": exported.logical_bits,
                "w13_num_escapes": exported.w13_num_escapes,
                "w2_num_escapes": exported.w2_num_escapes,
                "w13_escape_rate": round(exported.w13_escape_rate, 6),
                "w2_escape_rate": round(exported.w2_escape_rate, 6),
                "original_bf16_bytes": exported.original_bf16_bytes,
                "packed_bytes": exported.physical_packed_bytes,
                "compression_ratio_vs_bf16": round(exported.compression_ratio_vs_bf16, 4),
            }
        )

    if passthrough_tensors:
        for k, raw_val in passthrough_tensors.items():
            if _is_torch_tensor(raw_val):
                import torch  # noqa: PLC0415

                if raw_val.dtype == torch.bfloat16:
                    all_arrays[k] = raw_val.detach().to(torch.float32).cpu().numpy()
                    all_bf16_keys.add(k)
                else:
                    all_arrays[k] = raw_val.detach().cpu().numpy()
            else:
                all_arrays[k] = np.asarray(raw_val)

    dst_path.mkdir(parents=True, exist_ok=True)
    weights_filename = "model.bitloom.safetensors"
    weights_path = dst_path / weights_filename
    write_safetensors_file(
        weights_path,
        all_arrays,
        bf16_keys=all_bf16_keys,
        passthrough_entries=raw_passthrough_entries,
    )

    config = BitLoomConfig(
        format_version=format_version,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=logical_bits,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
            escape_value_bits=eff_ev_bits,
        ),
        super_expert_policy=policy,
        metadata={
            "format_version": format_version,
            "gold_version": "2.0" if format_version == FORMAT_VERSION_V2 else "1.0",
            "online_packing": False,
            "use_sinq": use_sinq,
            "sinq_iters": sinq_iters,
            "sinq_tol": eff_sinq_tol,
            "target_escape_rate": float(escape_target),
            "outlier_guard_ratio": outlier_guard_ratio,
            "k_group": k_group,
            "pack_device": resolved_device,
            "weights_file": weights_filename,
            "weights_format": "safetensors",
            "packed_moe_layers": len(layer_records),
            **({"source_path": str(src_path)} if src_path is not None else {}),
        },
    )
    (dst_path / "bitloom_config.json").write_text(config.to_json() + "\n", encoding="utf-8")

    _copy_hf_auxiliary_files(
        src_path if src_path is not None else dst_path,
        dst_path,
        hf_config=eff_hf_cfg,
        bitloom_config=config,
    )

    comp_ratio = (total_orig_bytes / total_packed_bytes) if total_packed_bytes > 0 else 0.0
    manifest: dict[str, Any] = {
        "output_dir": str(dst_path),
        "format_version": format_version,
        "gold_version": "2.0" if format_version == FORMAT_VERSION_V2 else "1.0",
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_filename,
        "weights_format": "safetensors",
        "online_packing": False,
        "logical_bits": logical_bits,
        "escape_target": float(escape_target),
        "use_sinq": use_sinq,
        "k_group": k_group,
        "pack_device": resolved_device,
        "summary": {
            "packed_moe_layers": len(layer_records),
            "passthrough_tensors": len(raw_passthrough_entries)
            + (len(passthrough_tensors) if passthrough_tensors else 0),
            "original_bf16_bytes": total_orig_bytes,
            "packed_bytes": total_packed_bytes,
            "compression_ratio_vs_bf16": round(comp_ratio, 4),
        },
        "moe_layers": layer_records,
    }
    (dst_path / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "PackedMoELayerExport",
    "export_packed_moe_layer",
    "pack_gold_checkpoint",
    "pack_moe_checkpoint",
    "pack_silver_checkpoint",
    "resolve_super_expert_ids",
]
