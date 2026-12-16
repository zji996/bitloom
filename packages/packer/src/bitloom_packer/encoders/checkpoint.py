"""Vectorized NumPy 1D K-block escape_int6/7 bit-packer and HF+BitLoom checkpoint exporter."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.bitpack import (
    VALID_ESCAPE_VALUE_BITS,
)
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_INPUT_SCALE,
    VALID_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
)

from bitloom_packer.analyzers.entropy import classify_layer_name
from bitloom_packer.encoders._ckpt_codec import (
    _INT7_LUT6_NP as _INT7_LUT6_NP,
)
from bitloom_packer.encoders._ckpt_codec import (
    _INT7_MAG_TO_POS_IDX_NP as _INT7_MAG_TO_POS_IDX_NP,
)
from bitloom_packer.encoders._ckpt_codec import (
    _V2_TAIL_DECODE_INT_NP as _V2_TAIL_DECODE_INT_NP,
)
from bitloom_packer.encoders._ckpt_codec import (
    _pack_codes_6bit_numpy as _pack_codes_6bit_numpy,
)
from bitloom_packer.encoders._ckpt_codec import (
    _unpack_codes_6bit_numpy as _unpack_codes_6bit_numpy,
)
from bitloom_packer.encoders._ckpt_codec import (
    dequantize_packed_tensors as dequantize_packed_tensors,
)
from bitloom_packer.encoders._ckpt_codec import (
    pack_escape_int6_numpy as pack_escape_int6_numpy,
)
from bitloom_packer.encoders._ckpt_codec import (
    pack_escape_int7_v2_numpy as pack_escape_int7_v2_numpy,
)
from bitloom_packer.encoders._ckpt_codec import (
    unpack_escape_int6_numpy as unpack_escape_int6_numpy,
)
from bitloom_packer.encoders._ckpt_codec import (
    unpack_escape_int7_v2_numpy as unpack_escape_int7_v2_numpy,
)
from bitloom_packer.encoders._ckpt_config import (
    _ATTN_INPUT_PROJ_STEMS as _ATTN_INPUT_PROJ_STEMS,
)
from bitloom_packer.encoders._ckpt_config import (
    _ATTN_NORM_NAMES as _ATTN_NORM_NAMES,
)
from bitloom_packer.encoders._ckpt_config import (
    _ATTN_SUBBLOCKS as _ATTN_SUBBLOCKS,
)
from bitloom_packer.encoders._ckpt_config import (
    _AUX_COPY_SUFFIXES as _AUX_COPY_SUFFIXES,
)
from bitloom_packer.encoders._ckpt_config import (
    _AUX_SKIP_FILENAMES as _AUX_SKIP_FILENAMES,
)
from bitloom_packer.encoders._ckpt_config import (
    _LINEAR_ATTN_SUBBLOCKS as _LINEAR_ATTN_SUBBLOCKS,
)
from bitloom_packer.encoders._ckpt_config import (
    _MLP_INPUT_PROJ_STEMS as _MLP_INPUT_PROJ_STEMS,
)
from bitloom_packer.encoders._ckpt_config import (
    _MLP_NORM_NAMES as _MLP_NORM_NAMES,
)
from bitloom_packer.encoders._ckpt_config import (
    _MLP_SUBBLOCKS as _MLP_SUBBLOCKS,
)
from bitloom_packer.encoders._ckpt_config import (
    _ZERO_CENTERED_RMSNORM_MODEL_TYPES as _ZERO_CENTERED_RMSNORM_MODEL_TYPES,
)
from bitloom_packer.encoders._ckpt_config import (
    _copy_hf_auxiliary_files as _copy_hf_auxiliary_files,
)
from bitloom_packer.encoders._ckpt_config import (
    _detect_zero_centered_rmsnorm as _detect_zero_centered_rmsnorm,
)
from bitloom_packer.encoders._ckpt_config import (
    _discover_sinq_topology as _discover_sinq_topology,
)
from bitloom_packer.encoders._ckpt_config import (
    _discover_unabsorbed_sibling_groups as _discover_unabsorbed_sibling_groups,
)
from bitloom_packer.encoders._ckpt_config import (
    _matches_skip_pattern as _matches_skip_pattern,
)
from bitloom_packer.encoders._ckpt_config import (
    _safe_round as _safe_round,
)
from bitloom_packer.encoders._ckpt_config import (
    _strip_weight_suffix as _strip_weight_suffix,
)
from bitloom_packer.encoders._ckpt_pack import (
    PackedLayerExport as PackedLayerExport,
)
from bitloom_packer.encoders._ckpt_pack import (
    _build_v2_escape_tensors as _build_v2_escape_tensors,
)
from bitloom_packer.encoders._ckpt_pack import (
    _compute_shared_col_scales_on_device as _compute_shared_col_scales_on_device,
)
from bitloom_packer.encoders._ckpt_pack import (
    _export_packed_layer_gpu as _export_packed_layer_gpu,
)
from bitloom_packer.encoders._ckpt_pack import (
    _sinq_normalize_on_device as _sinq_normalize_on_device,
)
from bitloom_packer.encoders._ckpt_pack import (
    _torch_u32_to_numpy as _torch_u32_to_numpy,
)
from bitloom_packer.encoders._ckpt_pack import (
    export_packed_layer as export_packed_layer,
)
from bitloom_packer.encoders._ckpt_pack import (
    resolve_pack_device as resolve_pack_device,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    iter_loaded_safetensors,
    iter_safetensors_entries,
    round_f32_to_bf16,
    write_safetensors_file,
)
from bitloom_packer.transforms.sinq import (
    SinqResult,
    absorb_sinq_into_prev_linear,
    absorb_sinq_into_rmsnorm,
)


def _pack_selected_2d_entries(
    entries_by_name: Mapping[str, SafetensorEntry],
    selected_entries: Sequence[SafetensorEntry],
    *,
    logical_bits: int,
    escape_target: float,
    use_sinq: bool,
    sinq_iters: int,
    k_group: int,
    zero_centered_norm: bool,
    resolved_device: str,
    escape_value_bits: int,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    sinq_tol: float = 0.0,
) -> tuple[
    dict[str, PackedLayerExport],
    dict[str, np.ndarray],
    dict[str, str | None],
]:
    """Pack selected 2D linear entries with cross-layer SINQ RMSNorm & gated-linear absorption."""
    selected_names = {e.name for e in selected_entries}
    if use_sinq:
        down_to_up, norm_groups = _discover_sinq_topology(entries_by_name, selected_names)
        claimed_consumers = {c for _, cs in norm_groups.values() for c in cs}
        sibling_groups = _discover_unabsorbed_sibling_groups(
            entries_by_name, selected_names, claimed_consumers
        )
    else:
        down_to_up, norm_groups, sibling_groups = {}, {}, {}

    up_to_down: dict[str, str] = {
        up_name: down_name for down_name, (up_name, _) in down_to_up.items()
    }
    consumer_to_norm: dict[str, str] = {}
    for norm_name, (_, consumers) in norm_groups.items():
        for c_name in consumers:
            consumer_to_norm[c_name] = norm_name
    consumer_to_sibling: dict[str, str] = {}
    for sib_key, consumers in sibling_groups.items():
        for c_name in consumers:
            consumer_to_sibling[c_name] = sib_key

    handled_selected: set[str] = set()
    exported_by_name: dict[str, PackedLayerExport] = {}
    modified_passthrough: dict[str, np.ndarray] = {}
    absorption_target_by_layer: dict[str, str | None] = {}

    for entry in selected_entries:
        if entry.name in handled_selected:
            continue

        # Determine if this tensor belongs to a shared RMSNorm unit (directly or via down->up).
        anchor_norm = consumer_to_norm.get(entry.name)
        if anchor_norm is None and entry.name in down_to_up:
            paired_up, _ = down_to_up[entry.name]
            anchor_norm = consumer_to_norm.get(paired_up)

        if anchor_norm is not None:
            norm_bias_name, consumers = norm_groups[anchor_norm]
            unit_names: list[str] = [anchor_norm]
            if norm_bias_name is not None:
                unit_names.append(norm_bias_name)
            unit_downs: list[str] = []
            for c_name in consumers:
                unit_names.append(c_name)
                if c_name in up_to_down:
                    d_name = up_to_down[c_name]
                    unit_downs.append(d_name)
                    unit_names.append(d_name)
                    _, up_bias_name = down_to_up[d_name]
                    if up_bias_name is not None:
                        unit_names.append(up_bias_name)

            unit_entries = [entries_by_name[n] for n in dict.fromkeys(unit_names)]
            loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

            # Step 1: Downstream SwiGLU/GEGLU down_proj -> up_proj absorption first.
            for d_name in unit_downs:
                up_name, up_bias_name = down_to_up[d_name]
                w_down = loaded[d_name]
                sinq_down = _sinq_normalize_on_device(
                    w_down, num_iters=sinq_iters, resolved_device=resolved_device, tol=sinq_tol
                )
                b_up = loaded[up_bias_name] if up_bias_name is not None else None
                w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
                    loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
                )
                loaded[up_name] = w_up_mod
                if b_up_mod is not None and up_bias_name is not None:
                    modified_passthrough[up_bias_name] = b_up_mod
                exported_by_name[d_name] = export_packed_layer(
                    d_name,
                    w_down,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=True,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    sinq_result=sinq_down,
                    sinq_absorbed=True,
                    device=resolved_device,
                    escape_value_bits=escape_value_bits,
                    rd_waterfill=rd_waterfill,
                    format_version=format_version,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=target_bpw,
                    sinq_tol=sinq_tol,
                )
                absorption_target_by_layer[d_name] = up_name
                handled_selected.add(d_name)

            # Step 2: Joint SINQ column scales across sibling consumers -> absorb into RMSNorm.
            shared = _compute_shared_col_scales_on_device(
                [loaded[c_name] for c_name in consumers],
                num_iters=sinq_iters,
                resolved_device=resolved_device,
                tol=sinq_tol,
            )
            is_zc = zero_centered_norm and (norm_bias_name is None)
            modified_passthrough[anchor_norm] = absorb_sinq_into_rmsnorm(
                loaded[anchor_norm], shared.col_scales, zero_centered=is_zc
            )
            if norm_bias_name is not None:
                modified_passthrough[norm_bias_name] = (
                    loaded[norm_bias_name] * shared.col_scales
                ).astype(np.float32)

            for c_name, (norm_i, row_scales_i) in zip(consumers, shared.layers, strict=True):
                sinq_c = SinqResult(
                    normalized=norm_i,
                    row_scales=row_scales_i,
                    col_scales=shared.col_scales,
                    imbalance_before=0.0,
                    imbalance_after=0.0,
                    iterations=sinq_iters,
                )
                exported_by_name[c_name] = export_packed_layer(
                    c_name,
                    loaded[c_name],
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=True,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    sinq_result=sinq_c,
                    sinq_absorbed=True,
                    device=resolved_device,
                    escape_value_bits=escape_value_bits,
                    rd_waterfill=rd_waterfill,
                    format_version=format_version,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=target_bpw,
                    sinq_tol=sinq_tol,
                )
                absorption_target_by_layer[c_name] = anchor_norm
                handled_selected.add(c_name)
            continue

        # Case 1b: Unabsorbed sibling projections sharing one input activation (e.g. 2D
        # shared_expert(s) gate/up, unabsorbed mlp gate/up, or unabsorbed self_attn q/k/v).
        # Complete downstream absorption first, then compute one shared BF16 input_scale.
        anchor_sib = consumer_to_sibling.get(entry.name)
        if anchor_sib is None and entry.name in down_to_up:
            paired_up, _ = down_to_up[entry.name]
            anchor_sib = consumer_to_sibling.get(paired_up)

        if anchor_sib is not None:
            consumers = sibling_groups[anchor_sib]
            unit_names = []
            unit_downs = []
            for c_name in consumers:
                unit_names.append(c_name)
                if c_name in up_to_down:
                    d_name = up_to_down[c_name]
                    unit_downs.append(d_name)
                    unit_names.append(d_name)
                    _, up_bias_name = down_to_up[d_name]
                    if up_bias_name is not None:
                        unit_names.append(up_bias_name)

            unit_entries = [entries_by_name[n] for n in dict.fromkeys(unit_names)]
            loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

            for d_name in unit_downs:
                up_name, up_bias_name = down_to_up[d_name]
                w_down = loaded[d_name]
                sinq_down = _sinq_normalize_on_device(
                    w_down, num_iters=sinq_iters, resolved_device=resolved_device, tol=sinq_tol
                )
                b_up = loaded[up_bias_name] if up_bias_name is not None else None
                w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
                    loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
                )
                loaded[up_name] = w_up_mod
                if b_up_mod is not None and up_bias_name is not None:
                    modified_passthrough[up_bias_name] = b_up_mod
                exported_by_name[d_name] = export_packed_layer(
                    d_name,
                    w_down,
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=True,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    sinq_result=sinq_down,
                    sinq_absorbed=True,
                    device=resolved_device,
                    escape_value_bits=escape_value_bits,
                    rd_waterfill=rd_waterfill,
                    format_version=format_version,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=target_bpw,
                    sinq_tol=sinq_tol,
                )
                absorption_target_by_layer[d_name] = up_name
                handled_selected.add(d_name)

            shared = _compute_shared_col_scales_on_device(
                [loaded[c_name] for c_name in consumers],
                num_iters=sinq_iters,
                resolved_device=resolved_device,
                tol=sinq_tol,
            )
            for c_name, (norm_i, row_scales_i) in zip(consumers, shared.layers, strict=True):
                sinq_c = SinqResult(
                    normalized=norm_i,
                    row_scales=row_scales_i,
                    col_scales=shared.col_scales,
                    imbalance_before=0.0,
                    imbalance_after=0.0,
                    iterations=sinq_iters,
                )
                exported_by_name[c_name] = export_packed_layer(
                    c_name,
                    loaded[c_name],
                    logical_bits=logical_bits,
                    escape_target=escape_target,
                    use_sinq=True,
                    sinq_iters=sinq_iters,
                    k_group=k_group,
                    sinq_result=sinq_c,
                    sinq_absorbed=False,
                    device=resolved_device,
                    escape_value_bits=escape_value_bits,
                    rd_waterfill=rd_waterfill,
                    format_version=format_version,
                    outlier_guard_ratio=outlier_guard_ratio,
                    target_bpw=target_bpw,
                    sinq_tol=sinq_tol,
                )
                absorption_target_by_layer[c_name] = None
                handled_selected.add(c_name)
            continue

        # Case 2: Gated MLP down_proj -> up_proj without an absorbable post_attention_layernorm.
        if entry.name in down_to_up or entry.name in up_to_down:
            d_name = entry.name if entry.name in down_to_up else up_to_down[entry.name]
            up_name, up_bias_name = down_to_up[d_name]
            unit_names = [d_name, up_name]
            if up_bias_name is not None:
                unit_names.append(up_bias_name)
            unit_entries = [entries_by_name[n] for n in unit_names]
            loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

            w_down = loaded[d_name]
            sinq_down = _sinq_normalize_on_device(
                w_down, num_iters=sinq_iters, resolved_device=resolved_device, tol=sinq_tol
            )
            b_up = loaded[up_bias_name] if up_bias_name is not None else None
            w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
                loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
            )
            if b_up_mod is not None and up_bias_name is not None:
                modified_passthrough[up_bias_name] = b_up_mod

            exported_by_name[d_name] = export_packed_layer(
                d_name,
                w_down,
                logical_bits=logical_bits,
                escape_target=escape_target,
                use_sinq=True,
                sinq_iters=sinq_iters,
                k_group=k_group,
                sinq_result=sinq_down,
                sinq_absorbed=True,
                device=resolved_device,
                escape_value_bits=escape_value_bits,
                rd_waterfill=rd_waterfill,
                format_version=format_version,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpw=target_bpw,
                sinq_tol=sinq_tol,
            )
            absorption_target_by_layer[d_name] = up_name
            exported_by_name[up_name] = export_packed_layer(
                up_name,
                w_up_mod,
                logical_bits=logical_bits,
                escape_target=escape_target,
                use_sinq=use_sinq,
                sinq_iters=sinq_iters,
                k_group=k_group,
                sinq_absorbed=False,
                device=resolved_device,
                escape_value_bits=escape_value_bits,
                rd_waterfill=rd_waterfill,
                format_version=format_version,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpw=target_bpw,
                sinq_tol=sinq_tol,
            )
            absorption_target_by_layer[up_name] = None
            handled_selected.update({d_name, up_name})
            continue

        # Case 3: Standalone unabsorbable layer (e.g. o_proj, linear_attn.out_proj, mtp.fc).
        ((_, mat),) = list(iter_loaded_safetensors([entry]))
        exported_by_name[entry.name] = export_packed_layer(
            entry.name,
            mat,
            logical_bits=logical_bits,
            escape_target=escape_target,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            k_group=k_group,
            sinq_absorbed=False,
            device=resolved_device,
            escape_value_bits=escape_value_bits,
            rd_waterfill=rd_waterfill,
            format_version=format_version,
            outlier_guard_ratio=outlier_guard_ratio,
            target_bpw=target_bpw,
            sinq_tol=sinq_tol,
        )
        absorption_target_by_layer[entry.name] = None
        handled_selected.add(entry.name)

    return exported_by_name, modified_passthrough, absorption_target_by_layer


def pack_model_dir(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    logical_bits: int = 7,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    skip_embed_and_head: bool = True,
    skip_vision: bool = True,
    skip_patterns: Sequence[str] = (),
    name_filter: str = "",
    min_dim: int = 16,
    limit: int = 0,
    output_format: str = "npz",
    copy_passthrough_weights: bool = True,
    rmsnorm_zero_centered: bool | None = None,
    device: str = "auto",
    escape_value_bits: int | None = None,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pack a `.safetensors` file or multi-shard model directory into a complete BitLoom checkpoint.

    Performs true offline SINQ cross-layer absorption (`compute_shared_col_scales` into
    `input_layernorm` / `post_attention_layernorm`, plus `down_proj -> up_proj` gated-linear
    absorption), emits `.input_scale` and `sinq_absorbed=False` truthfully for unabsorbable layers
    (e.g. `o_proj`, `linear_attn.out_proj`, isolated matrices), preserves unquantized weights
    (1D RMSNorms with absorbed values, Biases, `embed_tokens`, `lm_head`, vision layers), and
    exports `config.json` (with `quantization_config`), `bitloom_config.json`, and
    `pack_manifest.json`.
    """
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
    if output_format not in ("npz", "safetensors"):
        raise ValueError(f"output_format must be 'npz' or 'safetensors', got {output_format!r}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if eff_ev_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {eff_ev_bits}")
    if format_version == FORMAT_VERSION_V2 and not (logical_bits == 7 and eff_ev_bits == 6):
        raise ValueError(
            f"format_version {FORMAT_VERSION_V2!r} requires logical_bits=7 and "
            f"escape_value_bits=6, got logical_bits={logical_bits}, "
            f"escape_value_bits={eff_ev_bits}"
        )
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    resolved_device = resolve_pack_device(device)

    src_path = Path(model_dir)
    dst_path = Path(out_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"model path not found: {src_path}")

    hf_config: dict[str, Any] | None = None
    if src_path.is_dir() and (src_path / "config.json").is_file():
        hf_config = json.loads((src_path / "config.json").read_text(encoding="utf-8"))

    zero_centered_norm = (
        _detect_zero_centered_rmsnorm(hf_config)
        if rmsnorm_zero_centered is None
        else bool(rmsnorm_zero_centered)
    )

    all_entries = list(iter_safetensors_entries(src_path))
    entries_by_name: dict[str, SafetensorEntry] = {e.name: e for e in all_entries}

    selected_entries: list[SafetensorEntry] = []
    skipped_records: list[dict[str, Any]] = []
    skipped_small_2d_prefixes: list[str] = []
    layer_overrides: dict[str, LayerFormatSpec] = {}
    skipped_non_2d = 0

    for entry in all_entries:
        if len(entry.shape) != 2 or min(entry.shape) < min_dim:
            skipped_non_2d += 1
            if len(entry.shape) == 2 and entry.name.endswith(".weight"):
                skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
            continue
        if name_filter and name_filter not in entry.name:
            continue

        layer_type = classify_layer_name(entry.name)
        if skip_vision and layer_type == "vision":
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "vision"}
            )
            continue
        if skip_embed_and_head and layer_type == "embed_or_head":
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "embed_or_head"}
            )
            layer_overrides[_strip_weight_suffix(entry.name)] = LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                scale_granularity=ScaleGranularity.PER_CHANNEL,
                k_group=k_group,
                sinq_absorbed=False,
                use_hadamard=False,
            )
            continue
        if skip_patterns and _matches_skip_pattern(entry.name, skip_patterns):
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "skip_pattern"}
            )
            continue

        selected_entries.append(entry)
        if limit > 0 and len(selected_entries) >= limit:
            break

    selected_names = {e.name for e in selected_entries}
    if progress_callback is not None:
        progress_callback(f"Packing {len(selected_entries)} 2D linear layers on {resolved_device}")
    exported_by_name, modified_passthrough, absorption_target_by_layer = _pack_selected_2d_entries(
        entries_by_name,
        selected_entries,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        k_group=k_group,
        zero_centered_norm=zero_centered_norm,
        resolved_device=resolved_device,
        escape_value_bits=eff_ev_bits,
        rd_waterfill=rd_waterfill,
        format_version=format_version,
        outlier_guard_ratio=outlier_guard_ratio,
    )
    if progress_callback is not None:
        progress_callback(f"Finished packing {len(exported_by_name)} layers; writing {dst_path}")

    packed_tensors: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = set()
    layer_records: list[dict[str, Any]] = []

    total_params = 0
    total_escapes = 0
    total_orig_bytes = 0
    total_packed_bytes = 0
    absorbed_count = 0
    unabsorbed_count = 0
    weighted_bpw8_num = 0.0
    weighted_bpw6_num = 0.0
    weighted_sqnr_num = 0.0
    weighted_sqnr_den = 0.0

    for entry in selected_entries:
        exported = exported_by_name[entry.name]
        packed_tensors.update(exported.tensors)
        if exported.has_input_scale:
            bf16_keys.add(f"{exported.prefix}.{TENSOR_SUFFIX_INPUT_SCALE}")

        if exported.sinq_absorbed:
            absorbed_count += 1
        else:
            unabsorbed_count += 1

        num_params = exported.rows * exported.cols
        orig_bytes = num_params * 2  # BF16 reference size
        packed_bytes = exported.physical_packed_bytes
        comp_ratio = (orig_bytes / packed_bytes) if packed_bytes > 0 else 0.0

        total_params += num_params
        total_escapes += exported.num_escapes
        total_orig_bytes += orig_bytes
        total_packed_bytes += packed_bytes
        weighted_bpw8_num += float(num_params) * exported.effective_bpw_esc8
        weighted_bpw6_num += float(num_params) * exported.effective_bpw_esc6
        if math.isfinite(exported.sqnr_db):
            weighted_sqnr_num += float(num_params) * exported.sqnr_db
            weighted_sqnr_den += float(num_params)

        layer_records.append(
            {
                "tensor": exported.tensor_name,
                "prefix": exported.prefix,
                "layer_type": exported.layer_type,
                "shape": [exported.rows, exported.cols],
                "k_group": exported.k_group,
                "num_params": num_params,
                "num_escapes": exported.num_escapes,
                "escape_rate": round(exported.actual_escape_rate, 6),
                "effective_bpw_esc8": round(exported.effective_bpw_esc8, 4),
                "effective_bpw_esc6": round(exported.effective_bpw_esc6, 4),
                "sqnr_db": _safe_round(exported.sqnr_db, 3),
                "sinq_used": exported.sinq_used,
                "sinq_absorbed": exported.sinq_absorbed,
                "absorbed_into": absorption_target_by_layer.get(entry.name),
                "has_input_scale": exported.has_input_scale,
                "original_bf16_bytes": orig_bytes,
                "packed_bytes": packed_bytes,
                "compression_ratio_vs_bf16": round(comp_ratio, 4),
            }
        )

    # Collect unquantized passthrough tensors (1D RMSNorms with absorbed scales, biases,
    # embed_tokens, lm_head, vision weights).
    is_full_export = (limit == 0) and (not name_filter)
    raw_passthrough_entries: dict[str, SafetensorEntry] = {}
    passthrough_arrays: dict[str, np.ndarray] = {}
    if copy_passthrough_weights:
        for entry in all_entries:
            if entry.name in selected_names:
                continue
            if entry.name in modified_passthrough:
                arr_f32 = modified_passthrough[entry.name]
                if entry.dtype == "BF16":
                    passthrough_arrays[entry.name] = round_f32_to_bf16(arr_f32)
                    bf16_keys.add(entry.name)
                elif entry.dtype == "F16":
                    passthrough_arrays[entry.name] = arr_f32.astype(np.float16)
                else:
                    passthrough_arrays[entry.name] = arr_f32.astype(np.float32)
            elif is_full_export or (
                (len(entry.shape) != 2 or min(entry.shape) < min_dim)
                and (not name_filter or name_filter in entry.name)
            ):
                raw_passthrough_entries[entry.name] = entry

    passthrough_count = len(passthrough_arrays) + len(raw_passthrough_entries)

    # Truthful per-layer sinq_absorbed contract in BitLoomConfig:
    # default_sinq_absorbed is True only when at least one layer actually absorbed SINQ scales.
    default_sinq_absorbed = bool(use_sinq and absorbed_count > 0)
    for entry in selected_entries:
        exported = exported_by_name[entry.name]
        if exported.sinq_absorbed != default_sinq_absorbed:
            layer_overrides[exported.prefix] = LayerFormatSpec(
                primitive=FormatPrimitive.ESCAPE_INT6,
                logical_bits=logical_bits,
                scale_granularity=ScaleGranularity.PER_CHANNEL,
                k_group=k_group,
                sinq_absorbed=exported.sinq_absorbed,
                use_hadamard=False,
                escape_value_bits=eff_ev_bits,
            )

    dst_path.mkdir(parents=True, exist_ok=True)
    weights_filename = "weights.npz" if output_format == "npz" else "model.bitloom.safetensors"
    weights_path = dst_path / weights_filename

    if output_format == "npz":
        npz_payload: dict[str, np.ndarray] = {}
        if raw_passthrough_entries:
            for e, mat in iter_loaded_safetensors(list(raw_passthrough_entries.values())):
                npz_payload[e.name] = mat.astype(np.float16) if e.dtype == "F16" else mat
        npz_payload.update(passthrough_arrays)
        npz_payload.update(packed_tensors)
        np.savez(weights_path, **npz_payload)
    else:
        st_arrays: dict[str, np.ndarray] = {}
        st_arrays.update(passthrough_arrays)
        st_arrays.update(packed_tensors)
        write_safetensors_file(
            weights_path,
            st_arrays,
            bf16_keys=bf16_keys,
            passthrough_entries=raw_passthrough_entries,
        )

    raw_skip_hints: list[str] = []
    if skip_vision:
        raw_skip_hints.extend(
            ["visual", "vision_tower", "embed_vision", "audio_tower", "embed_audio"]
        )
    if skip_embed_and_head:
        raw_skip_hints.extend(["embed_tokens", "lm_head"])
    if skip_patterns:
        raw_skip_hints.extend(str(p) for p in skip_patterns)
    raw_skip_hints.extend(skipped_small_2d_prefixes)
    skip_layer_hints = list(dict.fromkeys(raw_skip_hints))

    config = BitLoomConfig(
        format_version=format_version,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=logical_bits,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=default_sinq_absorbed,
            use_hadamard=False,
            escape_value_bits=eff_ev_bits,
        ),
        layer_overrides=layer_overrides,
        metadata={
            "source_path": str(src_path),
            "online_packing": False,
            "target_escape_rate": float(escape_target),
            "k_group": k_group,
            "rmsnorm_zero_centered": zero_centered_norm,
            "weights_file": weights_filename,
            "weights_format": output_format,
            "packed_layers": len(layer_records),
            "absorbed_layers": absorbed_count,
            "unabsorbed_layers": unabsorbed_count,
            "passthrough_tensors": passthrough_count,
            **({"skip_layers": skip_layer_hints} if skip_layer_hints else {}),
        },
    )
    config_path = dst_path / "bitloom_config.json"
    config_path.write_text(config.to_json() + "\n", encoding="utf-8")

    _copy_hf_auxiliary_files(
        src_path,
        dst_path,
        hf_config=hf_config,
        bitloom_config=config,
    )

    summary: dict[str, Any] = {
        "packed_layers": len(layer_records),
        "absorbed_layers": absorbed_count,
        "unabsorbed_layers": unabsorbed_count,
        "skipped_layers": len(skipped_records),
        "skipped_non_2d_tensors": skipped_non_2d,
        "passthrough_tensors": passthrough_count,
        "absorbed_norm_or_bias_tensors": len(modified_passthrough),
        "total_params": total_params,
        "total_escapes": total_escapes,
        "original_bf16_bytes": total_orig_bytes,
        "packed_bytes": total_packed_bytes,
        "compression_ratio_vs_bf16": (
            round(total_orig_bytes / total_packed_bytes, 4) if total_packed_bytes > 0 else 0.0
        ),
        "weighted_escape_rate": (
            round(total_escapes / total_params, 6) if total_params > 0 else 0.0
        ),
        "weighted_bpw_esc8": (
            round(weighted_bpw8_num / total_params, 4) if total_params > 0 else 0.0
        ),
        "weighted_bpw_esc6": (
            round(weighted_bpw6_num / total_params, 4) if total_params > 0 else 0.0
        ),
        "weighted_sqnr_db": (
            _safe_round(weighted_sqnr_num / weighted_sqnr_den, 3)
            if weighted_sqnr_den > 0.0
            else None
        ),
    }

    manifest: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_filename,
        "weights_format": output_format,
        "online_packing": False,
        "format_version": format_version,
        "logical_bits": logical_bits,
        "escape_value_bits": eff_ev_bits,
        "escape_target": float(escape_target),
        "use_sinq": use_sinq,
        "rmsnorm_zero_centered": zero_centered_norm,
        "k_group": k_group,
        "pack_device": resolved_device,
        "summary": summary,
        "layers": layer_records,
        "skipped": skipped_records,
    }
    manifest_path = dst_path / "pack_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest
