"""Format v3 (`format_version="0.3"`) Fixed-Width MoE Silver (`lut4_silver`) checkpoint packer.

Implements BitLoom Silver as a dedicated MoE-routed-expert fixed-width tier (`4.34375 bpw`
payload + selector, `556 B / N16xK64` tile, `NO_SINQ`, zero `K=704` pad, zero `input_scale`):
- Routed MoE backbone experts: `lut4_silver` (`64-Profile Shared-Selector E4M3 LUT4`,
  `q_nib` 512 B + `q_sel` 44 B = `11 x uint32` + FP32 `row_scale`).
- Super Experts (`m <= 4` per MoE layer): calibration-free sensitivity probe, lossless BF16.
- 2D Dense linear layers & Shared MLP projections: preserved at `lut5_sel` Gold (`g=32`,
  `NO_SINQ`) so shared attention/MLP accuracy is never degraded.
- Throat layers (`embed_tokens`, `lm_head`, `mtp.*`/`assistant.*`/`dflash*` draft heads):
  0-ULP lossless `bitmap_bf16` (`k_group=256`).
- Pure-dense model guard (fail-closed): rejects checkpoints with zero routed MoE experts and
  directs callers to `bitloom pack-gold`.
"""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from bitloom_core.schema import (
    FORMAT_VERSION_V3,
    LUT4_CODEBOOK_SHA256,
    LUT5_CODEBOOK_SHA256,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT5_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)

from bitloom_packer.analyzers.entropy import classify_layer_name
from bitloom_packer.analyzers.moe_probe import select_super_experts_by_sensitivity
from bitloom_packer.encoders._lut4_silver_codec import (
    export_packed_lut4_silver_moe_layer as export_packed_lut4_silver_moe_layer,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    pack_lut4_silver_arrays_numpy as pack_lut4_silver_arrays_numpy,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    parse_lut4_codebook_u8 as parse_lut4_codebook_u8,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    quantize_and_pack_lut4_silver_2d as quantize_and_pack_lut4_silver_2d,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    quantize_and_pack_lut4_silver_3d as quantize_and_pack_lut4_silver_3d,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    quantize_lut4_silver_numpy as quantize_lut4_silver_numpy,
)
from bitloom_packer.encoders._lut4_silver_codec import (
    unpack_lut4_silver_arrays_numpy as unpack_lut4_silver_arrays_numpy,
)
from bitloom_packer.encoders._moe_ckpt_routing import (
    _control_plane_skip_hint,
    _discover_moe_layers_from_entries,
    _is_control_plane_tensor,
    _is_draft_head_tensor,
    _is_host_offload_ngram_tensor,
    _is_router_tensor,
    _per_expert_2d_moe_prefix,
)
from bitloom_packer.encoders.checkpoint import (
    _copy_hf_auxiliary_files,
    _matches_skip_pattern,
    _safe_round,
    _strip_weight_suffix,
    resolve_pack_device,
)
from bitloom_packer.encoders.lut5_sel_ckpt import quantize_and_pack_lut5_2d
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    iter_loaded_safetensors,
    iter_safetensors_entries,
)


def pack_silver_lut4_checkpoint(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    dense_group_size: int = 32,
    max_super_experts: int = 4,
    super_expert_policy: SuperExpertPolicy | None = None,
    pack_embed_bitmap: bool = True,
    embed_bitmap_bf16: bool = True,
    draft_quant_mode: str = "bitmap_bf16",
    skip_vision: bool = True,
    skip_patterns: Sequence[str] = ("router",),
    min_dim: int = 16,
    max_shard_size_gb: float = 5.0,
    device: str = "auto",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Stream-pack an MoE checkpoint into Format v3 BitLoom Silver (`lut4_silver` + Gold Dense).

    Enforces the Pure-Dense Model Guard (fail-closed): checkpoints with zero routed MoE experts
    raise `ValueError` directing callers to `bitloom pack-gold`.
    """
    from bitloom_packer.encoders._moe_ckpt_gold import _export_bitmap_bf16_layer  # noqa: PLC0415

    if dense_group_size not in VALID_LUT5_K_GROUPS:
        raise ValueError(
            f"dense_group_size must be one of {VALID_LUT5_K_GROUPS}, got {dense_group_size}"
        )
    if max_super_experts < 0 or max_super_experts > 4:
        raise ValueError(f"max_super_experts must be in [0, 4], got {max_super_experts}")
    if max_shard_size_gb < 0.0:
        raise ValueError(f"max_shard_size_gb must be >= 0.0, got {max_shard_size_gb}")

    draft_quant_mode_norm = str(draft_quant_mode).strip().lower()
    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))
    resolved_device = resolve_pack_device(device)

    src_path = Path(model_dir)
    dst_path = Path(out_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"model path not found: {src_path}")

    hf_config: dict[str, Any] | None = None
    if src_path.is_dir() and (src_path / "config.json").is_file():
        hf_config = json.loads((src_path / "config.json").read_text(encoding="utf-8"))

    all_entries = list(iter_safetensors_entries(src_path))
    by_name: dict[str, SafetensorEntry] = {e.name: e for e in all_entries}

    moe_stream, moe_consumed = _discover_moe_layers_from_entries(
        by_name,
        allow_empty=True,
        skip_mtp=(draft_quant_mode_norm != "inherit"),
    )
    if not moe_consumed:
        raise ValueError(
            f"No routed MoE expert layers detected in {src_path}. "
            "BitLoom Silver (`lut4_silver`) is a fixed-width MoE-routed-expert tier and refuses "
            "to force-compress pure-dense models to 4-bit; use `bitloom pack-gold` (BitLoom Gold "
            "`lut5_sel`) instead."
        )

    torch_dev_for_mem = None
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)

    dst_path.mkdir(parents=True, exist_ok=True)
    shard_writer = ShardedSafetensorsWriter(
        dst_path,
        max_shard_bytes=max_shard_bytes,
        single_file_name="model.bitloom.safetensors",
    )

    try:
        moe_layer_records: list[dict[str, Any]] = []
        probed_super_indices: dict[str, list[int]] = {}
        moe_orig_bytes = 0
        moe_packed_bytes = 0
        moe_backbone_params = 0
        moe_backbone_bytes = 0
        moe_super_params = 0
        moe_w13_sqnr_num = 0.0
        moe_w13_sqnr_den = 0.0
        moe_w2_sqnr_num = 0.0
        moe_w2_sqnr_den = 0.0
        moe_w2_min_sqnr: float | None = None

        for prefix, spec in moe_stream:
            w13_arr = spec["w13"]
            w2_arr = spec["w2"]
            num_e = int(w2_arr.shape[0])

            if super_expert_policy is not None:
                eff_layer_policy = super_expert_policy
                ranked = select_super_experts_by_sensitivity(
                    [w2_arr[i] for i in range(num_e)],
                    max_super_experts=min(max_super_experts, num_e) if max_super_experts > 0 else 0,
                )
                probe_list = [
                    {"expert_id": int(eid), "sensitivity_score": round(float(sc), 4)}
                    for eid, sc in ranked
                ]
            elif max_super_experts > 0:
                ranked = select_super_experts_by_sensitivity(
                    [w2_arr[i] for i in range(num_e)],
                    max_super_experts=min(max_super_experts, num_e),
                )
                chosen_ids = sorted(int(eid) for eid, _ in ranked)
                probed_super_indices[prefix] = chosen_ids
                probe_list = [
                    {"expert_id": int(eid), "sensitivity_score": round(float(sc), 4)}
                    for eid, sc in ranked
                ]
                eff_layer_policy = SuperExpertPolicy(
                    enabled=bool(chosen_ids),
                    max_super_experts_per_layer=max(max_super_experts, 1),
                    super_expert_indices={prefix: chosen_ids},
                )
            else:
                eff_layer_policy = SuperExpertPolicy(enabled=False)
                probe_list = []

            moe_tensors, moe_bf16_keys, moe_rec = export_packed_lut4_silver_moe_layer(
                prefix,
                w13_arr,
                w2_arr,
                shared_w13=spec.get("shared_w13"),
                shared_w2=spec.get("shared_w2"),
                super_expert_policy=eff_layer_policy,
                dense_group_size=dense_group_size,
                resolved_device=resolved_device,
            )
            del w13_arr, w2_arr, spec

            b_w13_elems = int(moe_rec.pop("_backbone_w13_elems"))
            b_w2_elems = int(moe_rec.pop("_backbone_w2_elems"))
            b_bytes = int(moe_rec.pop("_backbone_bytes"))
            s_params = int(moe_rec.pop("_super_params"))
            moe_rec["super_expert_probe"] = probe_list

            shard_writer.add_arrays(moe_tensors, bf16_keys=moe_bf16_keys)
            del moe_tensors
            moe_orig_bytes += int(moe_rec["original_bf16_bytes"])
            moe_packed_bytes += int(moe_rec["packed_bytes"])
            moe_backbone_params += b_w13_elems + b_w2_elems
            moe_backbone_bytes += b_bytes
            moe_super_params += s_params

            w13_s = moe_rec["w13_sqnr_db"]
            w2_s = moe_rec["w2_sqnr_db"]
            if w13_s is not None and math.isfinite(w13_s) and b_w13_elems > 0:
                moe_w13_sqnr_num += float(b_w13_elems) * float(w13_s)
                moe_w13_sqnr_den += float(b_w13_elems)
            if w2_s is not None and math.isfinite(w2_s) and b_w2_elems > 0:
                moe_w2_sqnr_num += float(b_w2_elems) * float(w2_s)
                moe_w2_sqnr_den += float(b_w2_elems)
                if moe_w2_min_sqnr is None or float(w2_s) < moe_w2_min_sqnr:
                    moe_w2_min_sqnr = float(w2_s)

            if progress_callback is not None:
                progress_callback(
                    f"[MoE LUT4-Silver {len(moe_layer_records) + 1}] {prefix} "
                    f"supers={moe_rec['super_expert_ids']} "
                    f"bpw={moe_rec['backbone_effective_bpw']} w2_sqnr={w2_s}dB"
                )
            moe_layer_records.append(moe_rec)
            gc.collect()

        if super_expert_policy is not None:
            final_super_policy = super_expert_policy
        elif probed_super_indices:
            final_super_policy = SuperExpertPolicy(
                enabled=True,
                max_super_experts_per_layer=max(max_super_experts, 1),
                super_expert_indices=probed_super_indices,
            )
        else:
            final_super_policy = SuperExpertPolicy(enabled=False)

        # Classify non-MoE tensors: Dense/Shared MLP stay at `lut5_sel` Gold (`g=32`).
        selected_2d_entries: list[SafetensorEntry] = []
        embed_entries: list[SafetensorEntry] = []
        bitmap_linear_entries: list[SafetensorEntry] = []
        host_offload_ngram_entries: list[SafetensorEntry] = []
        skipped_records: list[dict[str, Any]] = []
        skipped_small_2d_prefixes: list[str] = []
        control_plane_skip_hints: list[str] = []
        layer_overrides: dict[str, LayerFormatSpec] = {}

        bitmap_spec = LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=16,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=256,
            sinq_absorbed=False,
            use_hadamard=False,
        )

        for entry in all_entries:
            if entry.name in moe_consumed:
                continue
            if _is_host_offload_ngram_tensor(entry.name):
                host_offload_ngram_entries.append(entry)
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "host_offload_ngram",
                        "reason": "host_offload_ngram",
                    }
                )
                continue
            if len(entry.shape) == 3 and _is_draft_head_tensor(entry.name):
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "mtp",
                        "reason": "mtp_3d_experts_bf16_lossless",
                    }
                )
                for suf in (
                    ".gate_up_proj",
                    ".down_proj",
                    ".gate_up_proj.weight",
                    ".down_proj.weight",
                    ".gate_and_up_proj",
                    ".gate_and_up_proj.weight",
                    ".w13_weight",
                    ".w2_weight",
                ):
                    if entry.name.endswith(suf):
                        control_plane_skip_hints.append(entry.name[: -len(suf)])
                        break
                continue
            if len(entry.shape) != 2:
                continue

            layer_type = classify_layer_name(entry.name)
            if skip_vision and layer_type == "vision":
                skipped_records.append(
                    {"tensor": entry.name, "layer_type": layer_type, "reason": "vision"}
                )
                continue
            if _is_control_plane_tensor(entry.name):
                is_router = _is_router_tensor(entry.name)
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": "router" if is_router else "control_plane",
                        "reason": "router_control_plane" if is_router else "control_plane",
                    }
                )
                hint = _control_plane_skip_hint(entry.name)
                if hint is not None:
                    control_plane_skip_hints.append(hint)
                continue
            if min(entry.shape) < min_dim:
                if entry.name.endswith(".weight"):
                    skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
                continue
            if skip_patterns and _matches_skip_pattern(entry.name, skip_patterns):
                skipped_records.append(
                    {"tensor": entry.name, "layer_type": layer_type, "reason": "skip_pattern"}
                )
                continue

            is_draft = _is_draft_head_tensor(entry.name)
            if is_draft:
                draft_exp_prefix = _per_expert_2d_moe_prefix(entry.name)
                if draft_exp_prefix is not None:
                    skipped_records.append(
                        {
                            "tensor": entry.name,
                            "layer_type": "mtp",
                            "reason": "mtp_2d_experts_bf16_lossless",
                        }
                    )
                    control_plane_skip_hints.append(draft_exp_prefix)
                    continue

            if layer_type == "embed_or_head":
                if is_draft:
                    if draft_quant_mode_norm in (
                        "none",
                        "bf16",
                        "off",
                        "unquantized",
                        "0",
                        "false",
                    ):
                        skipped_records.append(
                            {
                                "tensor": entry.name,
                                "layer_type": "mtp",
                                "reason": "mtp_bf16_lossless",
                            }
                        )
                        control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
                        continue
                    if draft_quant_mode_norm in (
                        "bitmap_bf16",
                        "bitmap",
                        "lossless",
                        "auto",
                        "1",
                        "true",
                    ):
                        layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                        if pack_embed_bitmap:
                            embed_entries.append(entry)
                        else:
                            skipped_records.append(
                                {
                                    "tensor": entry.name,
                                    "layer_type": layer_type,
                                    "reason": "embed_online_bitmap_bf16",
                                }
                            )
                        continue
                if embed_bitmap_bf16:
                    layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                    if pack_embed_bitmap:
                        embed_entries.append(entry)
                    else:
                        skipped_records.append(
                            {
                                "tensor": entry.name,
                                "layer_type": layer_type,
                                "reason": "embed_online_bitmap_bf16",
                            }
                        )
                else:
                    skipped_records.append(
                        {"tensor": entry.name, "layer_type": layer_type, "reason": "embed_or_head"}
                    )
                continue

            if is_draft:
                if draft_quant_mode_norm in (
                    "bitmap_bf16",
                    "bitmap",
                    "lossless",
                    "auto",
                    "1",
                    "true",
                ):
                    layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                    bitmap_linear_entries.append(entry)
                    continue
                if draft_quant_mode_norm in ("none", "bf16", "off", "unquantized", "0", "false"):
                    skipped_records.append(
                        {"tensor": entry.name, "layer_type": "mtp", "reason": "mtp_bf16_lossless"}
                    )
                    control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
                    continue

            if int(entry.shape[0]) % 16 != 0 or int(entry.shape[1]) % 64 != 0:
                if entry.name.endswith(".weight"):
                    skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
                skipped_records.append(
                    {
                        "tensor": entry.name,
                        "layer_type": layer_type,
                        "reason": "unaligned_lut5_shape",
                    }
                )
                continue

            selected_2d_entries.append(entry)

        # Pack 2D Dense & Shared MLP linear layers with `lut5_sel` Gold (g=32, NO-SINQ).
        dense_records: list[dict[str, Any]] = []
        dense_params = 0
        dense_orig_bytes = 0
        dense_packed_bytes = 0
        dense_sqnr_num = 0.0
        dense_sqnr_den = 0.0

        for idx_2d, entry in enumerate(selected_2d_entries):
            ((_, w_mat),) = list(iter_loaded_safetensors([entry]))
            prefix = _strip_weight_suffix(entry.name)
            p = f"{prefix}." if prefix else ""
            rows, cols = int(w_mat.shape[0]), int(w_mat.shape[1])
            qm, qs, qsel, rs, sqnr_db = quantize_and_pack_lut5_2d(
                w_mat, group_size=dense_group_size, resolved_device=resolved_device
            )
            del w_mat

            layer_tensors = {
                f"{p}{TENSOR_SUFFIX_LUT5_MAG}": qm,
                f"{p}{TENSOR_SUFFIX_LUT5_SIGN}": qs,
                f"{p}{TENSOR_SUFFIX_LUT5_SEL}": qsel,
                f"{p}{TENSOR_SUFFIX_LUT5_ROW_SCALE}": rs,
            }
            p_b = int(qm.nbytes + qs.nbytes + qsel.nbytes + rs.nbytes)
            shard_writer.add_arrays(layer_tensors)
            del layer_tensors, qm, qs, qsel, rs

            n_p = rows * cols
            o_b = n_p * 2
            dense_params += n_p
            dense_orig_bytes += o_b
            dense_packed_bytes += p_b
            if math.isfinite(sqnr_db):
                dense_sqnr_num += float(n_p) * sqnr_db
                dense_sqnr_den += float(n_p)

            eff_bpw = (p_b * 8.0 / n_p) if n_p > 0 else 0.0
            dense_records.append(
                {
                    "tensor": entry.name,
                    "prefix": prefix,
                    "primitive": FormatPrimitive.LUT5_SEL.value,
                    "layer_type": classify_layer_name(entry.name),
                    "shape": [rows, cols],
                    "k_group": dense_group_size,
                    "num_params": n_p,
                    "effective_bpw": round(eff_bpw, 4),
                    "sqnr_db": _safe_round(sqnr_db, 3),
                    "sinq_used": False,
                    "sinq_absorbed": False,
                    "has_input_scale": False,
                    "original_bf16_bytes": o_b,
                    "packed_bytes": p_b,
                    "compression_ratio_vs_bf16": round(o_b / p_b, 4) if p_b > 0 else 0.0,
                }
            )
            if progress_callback is not None and (
                (idx_2d + 1) % 32 == 0 or idx_2d + 1 == len(selected_2d_entries)
            ):
                progress_callback(
                    f"[Dense LUT5 {idx_2d + 1}/{len(selected_2d_entries)}] {prefix} "
                    f"g={dense_group_size} bpw={eff_bpw:.3f} sqnr={_safe_round(sqnr_db, 2)}dB"
                )

        # Pack 0-ULP bitmap_bf16 throat layers (embed_tokens / lm_head / draft heads).
        embed_records: list[dict[str, Any]] = []
        embed_consumed_names: set[str] = set()
        embed_orig_bytes = 0
        embed_packed_bytes = 0
        for entry in embed_entries:
            ((_, emb_mat),) = list(iter_loaded_safetensors([entry]))
            emb_tensors, emb_rec = _export_bitmap_bf16_layer(
                entry.name, emb_mat, k_group=256, resolved_device=resolved_device
            )
            del emb_mat
            shard_writer.add_arrays(emb_tensors)
            del emb_tensors
            embed_records.append(emb_rec)
            embed_consumed_names.add(entry.name)
            embed_orig_bytes += int(emb_rec["original_bf16_bytes"])
            embed_packed_bytes += int(emb_rec["packed_bytes"])

        bitmap_linear_records: list[dict[str, Any]] = []
        bitmap_linear_consumed_names: set[str] = set()
        bitmap_linear_orig_bytes = 0
        bitmap_linear_packed_bytes = 0
        for entry in bitmap_linear_entries:
            ((_, lin_mat),) = list(iter_loaded_safetensors([entry]))
            lin_tensors, lin_rec = _export_bitmap_bf16_layer(
                entry.name, lin_mat, k_group=256, resolved_device=resolved_device
            )
            del lin_mat
            shard_writer.add_arrays(lin_tensors)
            del lin_tensors
            bitmap_linear_records.append(lin_rec)
            bitmap_linear_consumed_names.add(entry.name)
            bitmap_linear_orig_bytes += int(lin_rec["original_bf16_bytes"])
            bitmap_linear_packed_bytes += int(lin_rec["packed_bytes"])

        selected_2d_names = {e.name for e in selected_2d_entries}
        host_offload_ngram_names = {e.name for e in host_offload_ngram_entries}
        consumed_all = (
            moe_consumed
            | selected_2d_names
            | embed_consumed_names
            | bitmap_linear_consumed_names
            | host_offload_ngram_names
        )

        passthrough_gpu_resident_bytes = 0
        raw_gpu_passthrough_count = 0
        for entry in all_entries:
            if entry.name in consumed_all:
                continue
            shard_writer.add_passthrough(entry.name, entry)
            passthrough_gpu_resident_bytes += int(entry.data_offsets[1] - entry.data_offsets[0])
            raw_gpu_passthrough_count += 1

        host_offload_ngram_bytes = sum(
            int(e.data_offsets[1] - e.data_offsets[0]) for e in host_offload_ngram_entries
        )
        if host_offload_ngram_entries:
            if (
                max_shard_bytes > 0
                and shard_writer.total_bytes + host_offload_ngram_bytes > max_shard_bytes
            ):
                shard_writer.flush_shard()
            for ng_entry in host_offload_ngram_entries:
                shard_writer.add_passthrough(ng_entry.name, ng_entry)

        weights_files, weights_index_file, total_checkpoint_tensor_bytes, weight_map = (
            shard_writer.finalize()
        )
    except Exception:
        shard_writer.cleanup()
        raise

    # Per-layer MoE `LUT4_SILVER` overrides (coexisting with `LUT5_SEL` Dense default).
    moe_spec = LayerFormatSpec(
        primitive=FormatPrimitive.LUT4_SILVER,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_64,
        k_group=64,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    for moe_rec in moe_layer_records:
        layer_overrides[str(moe_rec["prefix"])] = moe_spec

    raw_skip_hints: list[str] = []
    if skip_vision:
        raw_skip_hints.extend(
            ["visual", "vision_tower", "embed_vision", "audio_tower", "embed_audio"]
        )
    if not embed_bitmap_bf16:
        raw_skip_hints.extend(["embed_tokens", "lm_head"])
    raw_skip_hints.append("router")
    if host_offload_ngram_entries:
        raw_skip_hints.append("ngram_embedding")
    raw_skip_hints.extend(control_plane_skip_hints)
    if skip_patterns:
        raw_skip_hints.extend(str(p) for p in skip_patterns)
    raw_skip_hints.extend(skipped_small_2d_prefixes)
    skip_layer_hints = list(dict.fromkeys(raw_skip_hints))

    weights_filename = weights_index_file if weights_index_file is not None else weights_files[0]
    host_offload_ngram_shards = (
        sorted({weight_map[e.name] for e in host_offload_ngram_entries if e.name in weight_map})
        if host_offload_ngram_entries
        else []
    )
    gpu_resident_bytes = total_checkpoint_tensor_bytes - host_offload_ngram_bytes
    passthrough_count = raw_gpu_passthrough_count + len(host_offload_ngram_entries)

    default_spec = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        scale_granularity=(
            ScaleGranularity.GROUP_32 if dense_group_size == 32 else ScaleGranularity.GROUP_64
        ),
        k_group=dense_group_size,
        sinq_absorbed=False,
        use_hadamard=False,
    )

    recipe_name = "bitloom_silver_v3_lut4_shared11"
    lut4_bpw = (
        round((moe_backbone_bytes * 8.0) / moe_backbone_params, 4)
        if moe_backbone_params > 0
        else None
    )
    config = BitLoomConfig(
        format_version=FORMAT_VERSION_V3,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=default_spec,
        layer_overrides=layer_overrides,
        super_expert_policy=final_super_policy,
        metadata={
            "source_path": str(src_path),
            "format_version": FORMAT_VERSION_V3,
            "tier": "silver",
            "silver_version": "3.0",
            "recipe": recipe_name,
            "moe_primitive": FormatPrimitive.LUT4_SILVER.value,
            "dense_primitive": FormatPrimitive.LUT5_SEL.value,
            "lut4_codebook_sha256": LUT4_CODEBOOK_SHA256,
            "lut5_codebook_sha256": LUT5_CODEBOOK_SHA256,
            "lut5_dense_group_size": dense_group_size,
            "lut4_silver_bytes": moe_backbone_bytes,
            "lut4_silver_bpw": lut4_bpw,
            "all_bitmap_bf16": False,
            "online_packing": False,
            "use_sinq": False,
            "sinq_iters": 0,
            "k_group": dense_group_size,
            "lm_head_bitmap_bf16": bool(embed_bitmap_bf16),
            "draft_quant_mode": str(draft_quant_mode),
            "quantize_multimodal_towers": not bool(skip_vision),
            "pack_device": resolved_device,
            "weights_file": weights_filename,
            "weights_files": weights_files,
            **(
                {"weights_index_file": weights_index_file} if weights_index_file is not None else {}
            ),
            "weights_format": "safetensors",
            "packed_moe_layers": len(moe_layer_records),
            "packed_dense_layers": len(dense_records),
            "packed_bitmap_embed_layers": len(embed_records),
            "packed_bitmap_linear_layers": len(bitmap_linear_records),
            "passthrough_tensors": passthrough_count,
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_ngram_bytes": host_offload_ngram_bytes,
            "host_offload_ngram_tensors": len(host_offload_ngram_entries),
            **(
                {"host_offload_ngram_shards": host_offload_ngram_shards}
                if host_offload_ngram_shards
                else {}
            ),
            **({"skip_layers": skip_layer_hints} if skip_layer_hints else {}),
        },
    )
    (dst_path / "bitloom_config.json").write_text(config.to_json() + "\n", encoding="utf-8")

    _copy_hf_auxiliary_files(
        src_path,
        dst_path,
        hf_config=hf_config,
        bitloom_config=config,
    )

    bitmap_linear_params = sum(int(r["num_params"]) for r in bitmap_linear_records)
    embed_params = sum(int(r["num_params"]) for r in embed_records)
    total_orig_bytes = (
        moe_orig_bytes + dense_orig_bytes + embed_orig_bytes + bitmap_linear_orig_bytes
    )
    total_packed_bytes = (
        moe_packed_bytes + dense_packed_bytes + embed_packed_bytes + bitmap_linear_packed_bytes
    )
    total_quant_params = (
        moe_backbone_params + moe_super_params + dense_params + embed_params + bitmap_linear_params
    )
    lossy_params = moe_backbone_params + dense_params
    lossy_bytes = moe_backbone_bytes + dense_packed_bytes
    lossy_bpw = round((lossy_bytes * 8.0) / lossy_params, 4) if lossy_params > 0 else 0.0

    peak_gpu_mib: float | None = None
    if torch_dev_for_mem is not None:
        import torch  # noqa: PLC0415

        peak_gpu_mib = round(torch.cuda.max_memory_allocated(torch_dev_for_mem) / (1024**2), 2)

    manifest: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "format_version": FORMAT_VERSION_V3,
        "tier": "silver",
        "silver_version": "3.0",
        "recipe": recipe_name,
        "moe_primitive": FormatPrimitive.LUT4_SILVER.value,
        "dense_primitive": FormatPrimitive.LUT5_SEL.value,
        "lut4_codebook_sha256": LUT4_CODEBOOK_SHA256,
        "lut5_codebook_sha256": LUT5_CODEBOOK_SHA256,
        "lut5_dense_group_size": dense_group_size,
        "all_bitmap_bf16": False,
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_filename,
        "weights_files": weights_files,
        "weights_index_file": weights_index_file,
        "weights_format": "safetensors",
        "max_shard_size_gb": float(max_shard_size_gb),
        "host_offload_ngram_shards": host_offload_ngram_shards,
        "online_packing": False,
        "logical_bits": 4,
        "dense_logical_bits": 5,
        "use_sinq": False,
        "k_group": 64,
        "max_super_experts": max_super_experts,
        "lm_head_bitmap_bf16": bool(embed_bitmap_bf16),
        "draft_quant_mode": str(draft_quant_mode),
        "pack_device": resolved_device,
        "peak_gpu_memory_mib": peak_gpu_mib,
        "summary": {
            "packed_moe_layers": len(moe_layer_records),
            "packed_dense_layers": len(dense_records),
            "packed_bitmap_embed_layers": len(embed_records),
            "packed_bitmap_linear_layers": len(bitmap_linear_records),
            "skipped_2d_layers": len(skipped_records),
            "passthrough_tensors": passthrough_count,
            "host_offload_ngram_tensors": len(host_offload_ngram_entries),
            "moe_backbone_params": moe_backbone_params,
            "moe_super_params": moe_super_params,
            "dense_params": dense_params,
            "bitmap_linear_params": bitmap_linear_params,
            "total_packed_params": total_quant_params,
            "lut4_silver_params": moe_backbone_params,
            "lut4_silver_packed_bytes": moe_backbone_bytes,
            "lut4_silver_effective_bpw": lut4_bpw,
            "lossy_bpw": lossy_bpw,
            "moe_w13_weighted_sqnr_db": (
                _safe_round(moe_w13_sqnr_num / moe_w13_sqnr_den, 3)
                if moe_w13_sqnr_den > 0.0
                else None
            ),
            "moe_w2_weighted_sqnr_db": (
                _safe_round(moe_w2_sqnr_num / moe_w2_sqnr_den, 3) if moe_w2_sqnr_den > 0.0 else None
            ),
            "moe_w2_min_sqnr_db": _safe_round(moe_w2_min_sqnr, 3),
            "moe_effective_bpw": (
                round((moe_packed_bytes * 8.0) / (moe_orig_bytes / 2.0), 4)
                if moe_orig_bytes > 0
                else None
            ),
            "moe_backbone_effective_bpw": lut4_bpw,
            "dense_weighted_sqnr_db": (
                _safe_round(dense_sqnr_num / dense_sqnr_den, 3) if dense_sqnr_den > 0.0 else None
            ),
            "moe_original_bf16_bytes": moe_orig_bytes,
            "moe_packed_bytes": moe_packed_bytes,
            "dense_original_bf16_bytes": dense_orig_bytes,
            "dense_packed_bytes": dense_packed_bytes,
            "embed_original_bf16_bytes": embed_orig_bytes,
            "embed_packed_bytes": embed_packed_bytes,
            "bitmap_linear_original_bf16_bytes": bitmap_linear_orig_bytes,
            "bitmap_linear_packed_bytes": bitmap_linear_packed_bytes,
            "passthrough_gpu_resident_bytes": passthrough_gpu_resident_bytes,
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_ngram_bytes": host_offload_ngram_bytes,
            "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
            "original_bf16_bytes": total_orig_bytes,
            "packed_bytes": total_packed_bytes,
            "effective_packed_bpw": (
                round((total_packed_bytes * 8.0) / total_quant_params, 4)
                if total_quant_params > 0
                else 0.0
            ),
            "compression_ratio_vs_bf16": (
                round(total_orig_bytes / total_packed_bytes, 4) if total_packed_bytes > 0 else 0.0
            ),
        },
        "moe_layers": moe_layer_records,
        "dense_layers": dense_records,
        "bitmap_embed_layers": embed_records,
        "bitmap_linear_layers": bitmap_linear_records,
        "skipped": skipped_records,
    }
    (dst_path / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "export_packed_lut4_silver_moe_layer",
    "pack_lut4_silver_arrays_numpy",
    "pack_silver_lut4_checkpoint",
    "parse_lut4_codebook_u8",
    "quantize_and_pack_lut4_silver_2d",
    "quantize_and_pack_lut4_silver_3d",
    "quantize_lut4_silver_numpy",
    "unpack_lut4_silver_arrays_numpy",
]
