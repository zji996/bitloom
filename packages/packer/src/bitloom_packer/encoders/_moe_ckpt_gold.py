"""BitLoom Gold checkpoint orchestrator and bitmap_bf16 layer export helper."""

from __future__ import annotations

import gc
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.bitpack import VALID_ESCAPE_VALUE_BITS
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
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
from bitloom_packer.encoders._moe_ckpt_pack import export_packed_moe_layer
from bitloom_packer.encoders._moe_ckpt_routing import (
    DEFAULT_GOLD_V2_SINQ_TOL,
    _control_plane_skip_hint,
    _discover_moe_layers_from_entries,
    _is_control_plane_tensor,
    _is_draft_head_tensor,
    _is_host_offload_ngram_tensor,
    _is_router_tensor,
    _per_expert_2d_moe_prefix,
)
from bitloom_packer.encoders.bitmap_bf16 import encode_bitmap_bf16
from bitloom_packer.encoders.checkpoint import (
    _copy_hf_auxiliary_files,
    _detect_zero_centered_rmsnorm,
    _matches_skip_pattern,
    _pack_selected_2d_entries,
    _safe_round,
    _strip_weight_suffix,
    _torch_u32_to_numpy,
    resolve_pack_device,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_FULL_ATTN_MIN_BPW,
    DEFAULT_OUTLIER_GUARD_RATIO,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    float32_to_bf16_u16,
    iter_loaded_safetensors,
    iter_safetensors_entries,
    round_f32_to_bf16,
)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
DEFAULT_MOE_SHARED_MLP_MIN_BPW: float = 4.95
_MOE_SHARED_MLP_RE = re.compile(
    r"\.mlp\.(?:shared_expert\.)?(?:gate|up|down|gate_up)_proj\.weight$"
)
_MOE_SHARED_MLP_EXCLUDE_TOKENS: tuple[str, ...] = ("experts", "mtp", "assistant", "dflash")


def _is_protected_moe_shared_mlp_tensor(name: str, *, has_moe_layers: bool) -> bool:
    """Return True if ``name`` is an always-active MoE dense shared MLP projection."""
    if not has_moe_layers:
        return False
    lower = name.lower()
    if any(tok in lower for tok in _MOE_SHARED_MLP_EXCLUDE_TOKENS):
        return False
    return bool(_MOE_SHARED_MLP_RE.search(name))


def _extract_hf_layer_types(hf_config: Mapping[str, Any] | None) -> list[str] | None:
    """Return normalized per-layer attention type list from HF config when present."""
    if not hf_config:
        return None
    top_lt = hf_config.get("layer_types")
    if isinstance(top_lt, list) and top_lt:
        return [str(x).strip().lower() for x in top_lt]
    text_cfg = hf_config.get("text_config")
    if isinstance(text_cfg, Mapping):
        sub_lt = text_cfg.get("layer_types")
        if isinstance(sub_lt, list) and sub_lt:
            return [str(x).strip().lower() for x in sub_lt]
    return None


def _is_protected_full_attn_tensor(
    tensor_name: str,
    hf_layer_types: Sequence[str] | None,
    *,
    has_moe_layers: bool,
) -> bool:
    """Return True if ``tensor_name`` is a Full-Attention projection to protect >= 4.60 bpw."""
    if classify_layer_name(tensor_name) != "full_attention":
        return False
    if hf_layer_types is not None:
        m = _LAYER_IDX_RE.search(tensor_name)
        if m is None:
            return False
        layer_idx = int(m.group(1))
        return (
            0 <= layer_idx < len(hf_layer_types) and hf_layer_types[layer_idx] == "full_attention"
        )
    return has_moe_layers


def _export_bitmap_bf16_layer(
    tensor_name: str,
    weight_2d: np.ndarray,
    *,
    k_group: int,
    resolved_device: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pack a 2D embedding/LMHead matrix into lossless 0-ULP `bitmap_bf16` arrays."""
    prefix = _strip_weight_suffix(tensor_name)
    rows, cols = int(weight_2d.shape[0]), int(weight_2d.shape[1])

    if resolved_device != "cpu" and rows > 0 and cols > 0:
        import torch  # noqa: PLC0415
        from bitloom_kernels.bitmap_bf16_cuda import pack_bitmap_bf16_for_gpu  # noqa: PLC0415

        torch_dev = torch.device(resolved_device)
        u16_np = float32_to_bf16_u16(weight_2d)
        row_chunk = 32768
        sm_parts: list[np.ndarray] = []
        bm_parts: list[np.ndarray] = []
        ed_parts: list[np.ndarray] = []
        ee_parts: list[np.ndarray] = []
        bo_parts: list[np.ndarray] = []
        esc_cursor = 0
        with torch.no_grad():
            for r0 in range(0, rows, row_chunk):
                r1 = min(r0 + row_chunk, rows)
                w_sub_gpu = torch.from_numpy(u16_np[r0:r1].view(np.int16)).to(device=torch_dev)
                sub_pk = pack_bitmap_bf16_for_gpu(w_sub_gpu, k_group=k_group, per_row_dict=True)
                del w_sub_gpu
                sm_parts.append(sub_pk.sign_mant.detach().cpu().numpy().astype(np.uint8, copy=True))
                bm_parts.append(_torch_u32_to_numpy(sub_pk.exp_bitmap))
                ed_parts.append(sub_pk.exp_dict.detach().cpu().numpy().astype(np.uint8, copy=True))
                ee_parts.append(
                    sub_pk.escape_exps.detach().cpu().numpy().astype(np.uint8, copy=True)
                )
                bo_sub = _torch_u32_to_numpy(sub_pk.block_escape_offsets).astype(np.int64)
                bo_parts.append(bo_sub[:-1] + esc_cursor)
                esc_cursor += int(bo_sub[-1])
                del sub_pk
            torch.cuda.empty_cache()

        p = f"{prefix}." if prefix else ""
        sentinel = np.array([esc_cursor], dtype=np.int64)
        tensors = {
            f"{p}{TENSOR_SUFFIX_SIGN_MANT}": np.ascontiguousarray(
                np.concatenate(sm_parts, axis=0), dtype=np.uint8
            ),
            f"{p}{TENSOR_SUFFIX_EXP_BITMAP}": np.ascontiguousarray(
                np.concatenate(bm_parts, axis=0), dtype=np.uint32
            ),
            f"{p}{TENSOR_SUFFIX_EXP_DICT}": np.ascontiguousarray(
                np.concatenate(ed_parts, axis=0), dtype=np.uint8
            ),
            f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}": (
                np.ascontiguousarray(np.concatenate(ee_parts, axis=0), dtype=np.uint8)
                if esc_cursor > 0
                else np.empty((0,), dtype=np.uint8)
            ),
            f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}": np.ascontiguousarray(
                np.concatenate([*bo_parts, sentinel], axis=0), dtype=np.uint32
            ),
        }
        packed_bytes = sum(int(arr.nbytes) for arr in tensors.values())
        total_elems = rows * cols
        esc_rate = (esc_cursor / float(total_elems)) if total_elems > 0 else 0.0
        eff_bpw = (packed_bytes * 8.0 / float(total_elems)) if total_elems > 0 else 0.0
        record = {
            "tensor": tensor_name,
            "prefix": prefix,
            "shape": [rows, cols],
            "k_group": k_group,
            "num_params": total_elems,
            "num_escapes": esc_cursor,
            "escape_rate": round(esc_rate, 6),
            "top3_coverage": round(1.0 - esc_rate, 6),
            "effective_bpw": round(eff_bpw, 4),
            "original_bf16_bytes": total_elems * 2,
            "packed_bytes": packed_bytes,
            "compression_ratio_vs_bf16": round((16.0 / eff_bpw) if eff_bpw > 0 else 0.0, 4),
        }
        return tensors, record

    encoded = encode_bitmap_bf16(weight_2d, k_group=k_group, per_row_dict=True)
    tensors = encoded.to_tensors(prefix=prefix)
    packed_bytes = sum(int(arr.nbytes) for arr in tensors.values())
    record = {
        "tensor": tensor_name,
        "prefix": prefix,
        "shape": [rows, cols],
        "k_group": k_group,
        "num_params": rows * cols,
        "num_escapes": encoded.pack.num_escapes,
        "escape_rate": round(encoded.escape_rate, 6),
        "top3_coverage": round(encoded.top3_coverage, 6),
        "effective_bpw": round(encoded.effective_bpw, 4),
        "original_bf16_bytes": rows * cols * 2,
        "packed_bytes": packed_bytes,
        "compression_ratio_vs_bf16": round(encoded.compression_ratio, 4),
    }
    return tensors, record


def pack_gold_checkpoint(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    logical_bits: int = 7,
    escape_value_bits: int = 6,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
    max_super_experts: int = 4,
    super_expert_policy: SuperExpertPolicy | None = None,
    pack_embed_bitmap: bool = True,
    embed_bitmap_bf16: bool = True,
    all_bitmap_bf16: bool = False,
    draft_quant_mode: str = "bitmap_bf16",
    skip_vision: bool = True,
    skip_patterns: Sequence[str] = ("router",),
    min_dim: int = 16,
    max_shard_size_gb: float = 5.0,
    rmsnorm_zero_centered: bool | None = None,
    device: str = "auto",
    progress_callback: Callable[[str], None] | None = None,
    rd_waterfill: bool = True,
    format_version: str = FORMAT_VERSION,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    target_bpw: float | None = None,
    sinq_tol: float | None = None,
    recipe: str = "auto",
    resume: bool = False,
    verify_zero_ulp: bool = False,
    lut5_dense_group_size: int | None = None,
    lut5_moe_group_size: int | None = None,
    tier: str = "gold",
    ple_dtype: str = "fp8",
) -> dict[str, Any]:
    """Unified BitLoom Gold streaming checkpoint packer for hybrid Dense + Reverse MoE models.

    Implements the 4 BitLoom Gold principles in a single streaming pass (`< 2 GiB` GPU VRAM):
    - 3D / per-expert MoE layers: calibration-free Super Expert sensitivity probe (`m <= 4`
      lossless 0-ULP Super Experts per layer) + `escape_int7` (`format_version="0.1"`) or
      `escape_int7_v2` (`format_version="0.2"`, nonlinear block-byte WF `gamma=1.5` + SINQ early
      stop `tol=1e-2` + 64-block/page fused hierarchical offsets) homogeneous backbone experts.
    - 2D Dense linear layers (Attention + shared Dense MLP): `escape_int7` / `escape_int7_v2` with
      topology-aware cross-layer SINQ RMSNorm and gated-linear (`down_proj -> up_proj`) absorption
      (or 0-ULP `bitmap_bf16` across all linear layers when `all_bitmap_bf16=True`).
    - Token embeddings / tied `lm_head` and built-in `mtp.*` / `assistant.*` / `dflash*` draft
      heads: 0-ULP lossless `bitmap_bf16` v1 (`B0`, 685 GB/s hot GEMM default; 3D `mtp.*.experts`
      preserved in 0-ULP native BF16).
    - Control plane (`router`, Hunyuan/Hy-MT3 `*.mlp.gate.wg.weight`, Qwen4 `*hyper_connection*`,
      `*.indexer.*`, `*.mlp.gate.weight`, `*.shared_expert_gate.weight`, RMSNorms, Vision/Audio
      towers) and Host/Optane-offloaded PLE N-gram tables (`*ngram_embedding*`): preserved in
      native BF16/FP32.
    """
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    recipe_norm = str(recipe).strip().lower()
    if recipe_norm not in ("auto", "deepseek-v41-lossless"):
        raise ValueError(
            f"unsupported recipe {recipe!r}; expected 'auto' or 'deepseek-v41-lossless'"
        )
    if recipe_norm == "deepseek-v41-lossless" and format_version != FORMAT_VERSION_V2:
        raise ValueError(
            f"recipe {recipe_norm!r} requires format_version={FORMAT_VERSION_V2!r}, "
            f"got {format_version!r}"
        )
    tier_norm = str(tier).strip().lower()
    if tier_norm not in ("gold", "silver"):
        raise ValueError(f"unsupported tier {tier!r}; expected 'gold' or 'silver'")
    if tier_norm == "silver":
        if format_version != FORMAT_VERSION_V3:
            raise ValueError(
                f"tier='silver' (fixed-width lut4_silver MoE) requires "
                f"format_version={FORMAT_VERSION_V3!r}, got {format_version!r}"
            )
        if target_bpw is not None:
            raise ValueError(
                "tier='silver' uses fixed-width lut4_silver (4.34375 bpw) and cannot be "
                "combined with legacy Format v2 --target-bpw"
            )
        if all_bitmap_bf16:
            raise ValueError("tier='silver' cannot be combined with all_bitmap_bf16=True")
        from bitloom_packer.encoders.lut4_silver_ckpt import (  # noqa: PLC0415
            pack_silver_lut4_checkpoint,
        )

        eff_dense_g = int(lut5_dense_group_size) if lut5_dense_group_size is not None else 32
        return pack_silver_lut4_checkpoint(
            model_dir,
            out_dir,
            dense_group_size=eff_dense_g,
            max_super_experts=max_super_experts,
            super_expert_policy=super_expert_policy,
            pack_embed_bitmap=pack_embed_bitmap,
            embed_bitmap_bf16=embed_bitmap_bf16,
            draft_quant_mode=draft_quant_mode,
            skip_vision=skip_vision,
            skip_patterns=skip_patterns,
            min_dim=min_dim,
            max_shard_size_gb=max_shard_size_gb,
            device=device,
            progress_callback=progress_callback,
        )
    if format_version == FORMAT_VERSION_V3:
        from bitloom_packer.encoders.lut5_sel_ckpt import (  # noqa: PLC0415
            pack_gold_lut5_sel_checkpoint,
        )

        if k_group in VALID_LUT5_K_GROUPS:
            eff_dense_g = int(lut5_dense_group_size) if lut5_dense_group_size is not None else 32
            eff_moe_g = (
                int(lut5_moe_group_size) if lut5_moe_group_size is not None else int(k_group)
            )
        elif k_group in VALID_K_GROUPS:
            eff_dense_g = int(lut5_dense_group_size) if lut5_dense_group_size is not None else 32
            eff_moe_g = int(lut5_moe_group_size) if lut5_moe_group_size is not None else 64
        else:
            raise ValueError(
                f"k_group for format_version={FORMAT_VERSION_V3!r} must be in "
                f"{VALID_LUT5_K_GROUPS} (or default 256), got {k_group}"
            )
        return pack_gold_lut5_sel_checkpoint(
            model_dir,
            out_dir,
            dense_group_size=eff_dense_g,
            moe_group_size=eff_moe_g,
            max_super_experts=max_super_experts,
            super_expert_policy=super_expert_policy,
            pack_embed_bitmap=pack_embed_bitmap,
            embed_bitmap_bf16=embed_bitmap_bf16,
            all_bitmap_bf16=all_bitmap_bf16,
            draft_quant_mode=draft_quant_mode,
            skip_vision=skip_vision,
            skip_patterns=skip_patterns,
            min_dim=min_dim,
            max_shard_size_gb=max_shard_size_gb,
            device=device,
            progress_callback=progress_callback,
            ple_dtype=ple_dtype,
        )
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if escape_value_bits not in VALID_ESCAPE_VALUE_BITS:
        raise ValueError(f"escape_value_bits must be 6 or 8, got {escape_value_bits}")
    if (
        format_version == FORMAT_VERSION_V2
        and not all_bitmap_bf16
        and recipe_norm != "deepseek-v41-lossless"
        and not (logical_bits == 7 and escape_value_bits == 6)
    ):
        raise ValueError(
            f"format_version {FORMAT_VERSION_V2!r} requires logical_bits=7 and "
            f"escape_value_bits=6, got logical_bits={logical_bits}, "
            f"escape_value_bits={escape_value_bits}"
        )
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")
    if target_bpw is not None:
        if not math.isfinite(float(target_bpw)) or float(target_bpw) <= 0.0:
            raise ValueError(f"target_bpw must be positive and finite, got {target_bpw}")
        if format_version != FORMAT_VERSION_V2 and not all_bitmap_bf16:
            raise ValueError(
                f"target_bpw requires format_version={FORMAT_VERSION_V2!r}, got {format_version!r}"
            )
    if max_super_experts < 0 or max_super_experts > 4:
        raise ValueError(f"max_super_experts must be in [0, 4], got {max_super_experts}")
    if max_shard_size_gb < 0.0:
        raise ValueError(f"max_shard_size_gb must be >= 0.0, got {max_shard_size_gb}")

    eff_sinq_tol = (
        (DEFAULT_GOLD_V2_SINQ_TOL if format_version == FORMAT_VERSION_V2 else 0.0)
        if sinq_tol is None
        else float(sinq_tol)
    )

    draft_quant_mode_norm = str(draft_quant_mode).strip().lower()
    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))

    resolved_device = resolve_pack_device(device)
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)
    else:
        torch_dev_for_mem = None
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

    # Zero-double-quantization dispatch for hybrid MXFP4/MXFP8/BF16 DeepSeek-V4.1 checkpoints.
    from bitloom_packer.encoders.deepseek_v41_checkpoint import (  # noqa: PLC0415
        is_deepseek_v41_hybrid_checkpoint,
        pack_deepseek_v41_checkpoint,
    )

    detected_v41_hybrid = is_deepseek_v41_hybrid_checkpoint(
        src_path, hf_config=hf_config, entries=all_entries
    )
    if recipe_norm == "deepseek-v41-lossless" or (
        recipe_norm == "auto" and not all_bitmap_bf16 and detected_v41_hybrid
    ):
        if format_version != FORMAT_VERSION_V2:
            raise ValueError(
                "Detected hybrid MXFP4/MXFP8 DeepSeek-V4.1 checkpoint; refusing lossy "
                "escape_int quantization — rerun with format_version='0.2'."
            )
        return pack_deepseek_v41_checkpoint(
            src_path,
            dst_path,
            k_group=k_group,
            min_dim=min_dim,
            pack_embed_bitmap=pack_embed_bitmap,
            pack_vision_bitmap=True,
            skip_patterns=skip_patterns,
            max_shard_size_gb=max_shard_size_gb,
            device=device,
            verify_zero_ulp=verify_zero_ulp,
            resume=resume,
            progress_callback=progress_callback,
        )

    by_name: dict[str, SafetensorEntry] = {e.name: e for e in all_entries}
    if all_bitmap_bf16:
        moe_stream: Iterator[tuple[str, dict[str, np.ndarray]]] = iter(())
        moe_consumed: set[str] = set()
    else:
        moe_stream, moe_consumed = _discover_moe_layers_from_entries(
            by_name,
            allow_empty=True,
            skip_mtp=(draft_quant_mode_norm != "inherit"),
        )

    dst_path.mkdir(parents=True, exist_ok=True)
    shard_writer = ShardedSafetensorsWriter(
        dst_path,
        max_shard_bytes=max_shard_bytes,
        single_file_name="model.bitloom.safetensors",
    )

    try:
        moe_layer_records: list[dict[str, Any]] = []
        probed_super_indices: dict[str, list[int]] = {}
        super_probe_records: dict[str, list[dict[str, Any]]] = {}

        moe_orig_bytes = 0
        moe_packed_bytes = 0
        moe_backbone_params = 0
        moe_backbone_bpw_num = 0.0
        moe_super_params = 0
        moe_total_escapes = 0
        moe_w13_escapes = 0
        moe_w2_escapes = 0
        moe_w2_min_escapes: int | None = None
        moe_w13_sqnr_num = 0.0
        moe_w13_sqnr_den = 0.0
        moe_w2_sqnr_num = 0.0
        moe_w2_sqnr_den = 0.0
        moe_w2_min_sqnr: float | None = None
        moe_mode_counts = [0, 0, 0]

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
                super_probe_records[prefix] = [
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
                super_probe_records[prefix] = [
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
                super_probe_records[prefix] = []

            exported_moe = export_packed_moe_layer(
                prefix,
                w13_arr,
                w2_arr,
                shared_w13=spec.get("shared_w13"),
                shared_w2=spec.get("shared_w2"),
                super_expert_policy=eff_layer_policy,
                logical_bits=logical_bits,
                escape_target=escape_target,
                use_sinq=use_sinq,
                sinq_iters=sinq_iters,
                k_group=k_group,
                device=resolved_device,
                escape_value_bits=escape_value_bits,
                rd_waterfill=rd_waterfill,
                format_version=format_version,
                outlier_guard_ratio=outlier_guard_ratio,
                sinq_tol=eff_sinq_tol,
                target_bpw=target_bpw,
            )
            del w13_arr, w2_arr, spec
            if progress_callback is not None:
                w2_sqnr_str = (
                    f" w2_sqnr={exported_moe.w2_sqnr_db:.2f}dB"
                    if exported_moe.w2_sqnr_db is not None
                    and math.isfinite(exported_moe.w2_sqnr_db)
                    else ""
                )
                bpw_str = (
                    f" bpw={exported_moe.backbone_effective_bpw:.3f}"
                    if exported_moe.backbone_effective_bpw is not None
                    else ""
                )
                progress_callback(
                    f"[MoE {len(moe_layer_records) + 1}] {prefix} "
                    f"supers={list(exported_moe.super_expert_ids)} "
                    f"ratio={exported_moe.compression_ratio_vs_bf16:.2f}x"
                    f"{bpw_str}{w2_sqnr_str}"
                )

            shard_writer.add_arrays(exported_moe.tensors, bf16_keys=exported_moe.bf16_keys)
            moe_orig_bytes += exported_moe.original_bf16_bytes
            moe_packed_bytes += exported_moe.physical_packed_bytes

            layer_b_w13_elems = (
                len(exported_moe.backbone_expert_ids)
                * 2
                * exported_moe.intermediate_size
                * exported_moe.hidden_size
            )
            layer_b_w2_elems = (
                len(exported_moe.backbone_expert_ids)
                * exported_moe.hidden_size
                * exported_moe.intermediate_size
            )
            layer_b_elems = layer_b_w13_elems + layer_b_w2_elems
            per_exp_elems = (
                2 * exported_moe.intermediate_size * exported_moe.hidden_size
                + exported_moe.hidden_size * exported_moe.intermediate_size
            )
            moe_backbone_params += layer_b_elems
            if exported_moe.backbone_effective_bpw is not None and layer_b_elems > 0:
                moe_backbone_bpw_num += float(layer_b_elems) * exported_moe.backbone_effective_bpw
            moe_super_params += len(exported_moe.super_expert_ids) * per_exp_elems
            moe_total_escapes += exported_moe.w13_num_escapes + exported_moe.w2_num_escapes
            moe_w13_escapes += exported_moe.w13_num_escapes
            moe_w2_escapes += exported_moe.w2_num_escapes
            if moe_w2_min_escapes is None or exported_moe.w2_num_escapes < moe_w2_min_escapes:
                moe_w2_min_escapes = exported_moe.w2_num_escapes

            if (
                exported_moe.w13_sqnr_db is not None
                and math.isfinite(exported_moe.w13_sqnr_db)
                and layer_b_w13_elems > 0
            ):
                moe_w13_sqnr_num += float(layer_b_w13_elems) * exported_moe.w13_sqnr_db
                moe_w13_sqnr_den += float(layer_b_w13_elems)
            if (
                exported_moe.w2_sqnr_db is not None
                and math.isfinite(exported_moe.w2_sqnr_db)
                and layer_b_w2_elems > 0
            ):
                moe_w2_sqnr_num += float(layer_b_w2_elems) * exported_moe.w2_sqnr_db
                moe_w2_sqnr_den += float(layer_b_w2_elems)
                if moe_w2_min_sqnr is None or exported_moe.w2_sqnr_db < moe_w2_min_sqnr:
                    moe_w2_min_sqnr = exported_moe.w2_sqnr_db

            layer_m4 = exported_moe.w13_mode_counts[0] + exported_moe.w2_mode_counts[0]
            layer_m5 = exported_moe.w13_mode_counts[1] + exported_moe.w2_mode_counts[1]
            layer_m6 = exported_moe.w13_mode_counts[2] + exported_moe.w2_mode_counts[2]
            moe_mode_counts[0] += layer_m4
            moe_mode_counts[1] += layer_m5
            moe_mode_counts[2] += layer_m6
            layer_tot_blocks = layer_m4 + layer_m5 + layer_m6
            layer_mode_4b_frac = (
                (float(layer_m4) / float(layer_tot_blocks)) if layer_tot_blocks > 0 else None
            )

            moe_layer_records.append(
                {
                    "prefix": exported_moe.prefix,
                    "num_experts": exported_moe.num_experts,
                    "hidden_size": exported_moe.hidden_size,
                    "intermediate_size": exported_moe.intermediate_size,
                    "backbone_experts": len(exported_moe.backbone_expert_ids),
                    "super_expert_ids": list(exported_moe.super_expert_ids),
                    "super_expert_probe": super_probe_records.get(prefix, []),
                    "shared_mode": exported_moe.shared_mode,
                    "k_group": exported_moe.k_group,
                    "logical_bits": exported_moe.logical_bits,
                    "escape_value_bits": escape_value_bits,
                    "w13_num_escapes": exported_moe.w13_num_escapes,
                    "w2_num_escapes": exported_moe.w2_num_escapes,
                    "w13_escape_rate": round(exported_moe.w13_escape_rate, 6),
                    "w2_escape_rate": round(exported_moe.w2_escape_rate, 6),
                    "w13_sqnr_db": _safe_round(exported_moe.w13_sqnr_db, 3),
                    "w2_sqnr_db": _safe_round(exported_moe.w2_sqnr_db, 3),
                    "w13_target_bpw": _safe_round(exported_moe.w13_target_bpw, 4),
                    "w2_target_bpw": _safe_round(exported_moe.w2_target_bpw, 4),
                    "w13_effective_bpw": _safe_round(exported_moe.w13_effective_bpw, 4),
                    "w2_effective_bpw": _safe_round(exported_moe.w2_effective_bpw, 4),
                    "backbone_effective_bpw": _safe_round(exported_moe.backbone_effective_bpw, 4),
                    "effective_bpw": _safe_round(exported_moe.effective_bpw, 4),
                    "w13_mode_counts": list(exported_moe.w13_mode_counts),
                    "w2_mode_counts": list(exported_moe.w2_mode_counts),
                    "mode_4b_frac": _safe_round(layer_mode_4b_frac, 6),
                    "original_bf16_bytes": exported_moe.original_bf16_bytes,
                    "packed_bytes": exported_moe.physical_packed_bytes,
                    "compression_ratio_vs_bf16": round(exported_moe.compression_ratio_vs_bf16, 4),
                }
            )
            del exported_moe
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

        # Classify non-MoE tensors: Host-offload N-gram, Control Plane, Embed, MTP, and Dense 2D.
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
            k_group=k_group,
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
                if not all_bitmap_bf16 and is_draft:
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
                if all_bitmap_bf16 or embed_bitmap_bf16:
                    layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
                    if all_bitmap_bf16 or pack_embed_bitmap:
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

            if all_bitmap_bf16:
                bitmap_linear_entries.append(entry)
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
                        {
                            "tensor": entry.name,
                            "layer_type": "mtp",
                            "reason": "mtp_bf16_lossless",
                        }
                    )
                    control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
                    continue

            selected_2d_entries.append(entry)

        dense_target_bpw_by_name: dict[str, float | None] = {}
        protected_full_attn_count = 0
        protected_moe_shared_mlp_count = 0
        if selected_2d_entries:
            has_moe_layers = bool(moe_layer_records)
            protect_full_attn = (
                target_bpw is not None and float(target_bpw) < DEFAULT_FULL_ATTN_MIN_BPW
            )
            protect_shared_mlp = (
                target_bpw is not None
                and has_moe_layers
                and float(target_bpw) < DEFAULT_MOE_SHARED_MLP_MIN_BPW
            )
            if protect_full_attn or protect_shared_mlp:
                assert target_bpw is not None
                base_bpw = float(target_bpw)
                hf_layer_types = _extract_hf_layer_types(hf_config)
                shared_mlp_2d_entries = (
                    [
                        e
                        for e in selected_2d_entries
                        if _is_protected_moe_shared_mlp_tensor(
                            e.name, has_moe_layers=has_moe_layers
                        )
                    ]
                    if protect_shared_mlp
                    else []
                )
                shared_mlp_names = {e.name for e in shared_mlp_2d_entries}
                full_attn_2d_entries = (
                    [
                        e
                        for e in selected_2d_entries
                        if e.name not in shared_mlp_names
                        and _is_protected_full_attn_tensor(
                            e.name, hf_layer_types, has_moe_layers=has_moe_layers
                        )
                    ]
                    if protect_full_attn
                    else []
                )
                protected_names = shared_mlp_names | {e.name for e in full_attn_2d_entries}
                other_2d_entries = [e for e in selected_2d_entries if e.name not in protected_names]
                protected_moe_shared_mlp_count = len(shared_mlp_2d_entries)
                protected_full_attn_count = len(full_attn_2d_entries)
                shared_mlp_bpw = max(base_bpw, DEFAULT_MOE_SHARED_MLP_MIN_BPW)
                full_attn_bpw = max(base_bpw, DEFAULT_FULL_ATTN_MIN_BPW)

                exported_2d_by_name = {}
                modified_passthrough = {}
                absorption_target_by_layer = {}
                for group_entries, group_bpw in (
                    (other_2d_entries, base_bpw),
                    (full_attn_2d_entries, full_attn_bpw),
                    (shared_mlp_2d_entries, shared_mlp_bpw),
                ):
                    if not group_entries:
                        continue
                    grp_exp, grp_mod, grp_abs = _pack_selected_2d_entries(
                        by_name,
                        group_entries,
                        logical_bits=logical_bits,
                        escape_target=escape_target,
                        use_sinq=use_sinq,
                        sinq_iters=sinq_iters,
                        k_group=k_group,
                        zero_centered_norm=zero_centered_norm,
                        resolved_device=resolved_device,
                        escape_value_bits=escape_value_bits,
                        rd_waterfill=rd_waterfill,
                        format_version=format_version,
                        outlier_guard_ratio=outlier_guard_ratio,
                        target_bpw=group_bpw,
                        sinq_tol=eff_sinq_tol,
                    )
                    overlap = set(modified_passthrough) & set(grp_mod)
                    if overlap:
                        raise RuntimeError(
                            f"SINQ absorption overlap between protected and dense groups: "
                            f"{sorted(overlap)}"
                        )
                    exported_2d_by_name.update(grp_exp)
                    modified_passthrough.update(grp_mod)
                    absorption_target_by_layer.update(grp_abs)
                    for e in group_entries:
                        dense_target_bpw_by_name[e.name] = group_bpw
            else:
                exported_2d_by_name, modified_passthrough, absorption_target_by_layer = (
                    _pack_selected_2d_entries(
                        by_name,
                        selected_2d_entries,
                        logical_bits=logical_bits,
                        escape_target=escape_target,
                        use_sinq=use_sinq,
                        sinq_iters=sinq_iters,
                        k_group=k_group,
                        zero_centered_norm=zero_centered_norm,
                        resolved_device=resolved_device,
                        escape_value_bits=escape_value_bits,
                        rd_waterfill=rd_waterfill,
                        format_version=format_version,
                        outlier_guard_ratio=outlier_guard_ratio,
                        target_bpw=target_bpw,
                        sinq_tol=eff_sinq_tol,
                    )
                )
                if target_bpw is not None:
                    for e in selected_2d_entries:
                        dense_target_bpw_by_name[e.name] = float(target_bpw)
        else:
            exported_2d_by_name = {}
            modified_passthrough = {}
            absorption_target_by_layer = {}

        dense_records: list[dict[str, Any]] = []
        dense_absorbed_count = 0
        dense_unabsorbed_count = 0
        dense_params = 0
        dense_escapes = 0
        dense_orig_bytes = 0
        dense_packed_bytes = 0
        dense_sqnr_num = 0.0
        dense_sqnr_den = 0.0
        dense_sinq_absorbed_by_prefix: dict[str, bool] = {}

        for entry in selected_2d_entries:
            exp2d = exported_2d_by_name.pop(entry.name)
            bf16_2d = (
                {f"{exp2d.prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"} if exp2d.has_input_scale else set()
            )
            shard_writer.add_arrays(exp2d.tensors, bf16_keys=bf16_2d)
            dense_sinq_absorbed_by_prefix[exp2d.prefix] = exp2d.sinq_absorbed
            if exp2d.sinq_absorbed:
                dense_absorbed_count += 1
            else:
                dense_unabsorbed_count += 1

            n_p = exp2d.rows * exp2d.cols
            o_b = n_p * 2
            p_b = exp2d.physical_packed_bytes
            dense_params += n_p
            dense_escapes += exp2d.num_escapes
            dense_orig_bytes += o_b
            dense_packed_bytes += p_b
            if math.isfinite(exp2d.sqnr_db):
                dense_sqnr_num += float(n_p) * exp2d.sqnr_db
                dense_sqnr_den += float(n_p)

            layer_t_bpw = dense_target_bpw_by_name.get(entry.name)
            dense_records.append(
                {
                    "tensor": exp2d.tensor_name,
                    "prefix": exp2d.prefix,
                    "layer_type": exp2d.layer_type,
                    "shape": [exp2d.rows, exp2d.cols],
                    "k_group": exp2d.k_group,
                    "num_params": n_p,
                    "num_escapes": exp2d.num_escapes,
                    "escape_rate": round(exp2d.actual_escape_rate, 6),
                    **(
                        {"target_bpw": _safe_round(layer_t_bpw, 4)}
                        if layer_t_bpw is not None
                        else {}
                    ),
                    "effective_bpw_esc8": round(exp2d.effective_bpw_esc8, 4),
                    "effective_bpw_esc6": round(exp2d.effective_bpw_esc6, 4),
                    "sqnr_db": _safe_round(exp2d.sqnr_db, 3),
                    "sinq_used": exp2d.sinq_used,
                    "sinq_absorbed": exp2d.sinq_absorbed,
                    "absorbed_into": absorption_target_by_layer.get(entry.name),
                    "has_input_scale": exp2d.has_input_scale,
                    "original_bf16_bytes": o_b,
                    "packed_bytes": p_b,
                    "compression_ratio_vs_bf16": round(o_b / p_b, 4) if p_b > 0 else 0.0,
                }
            )
            del exp2d

        embed_records: list[dict[str, Any]] = []
        embed_consumed_names: set[str] = set()
        embed_orig_bytes = 0
        embed_packed_bytes = 0
        for entry in embed_entries:
            ((_, emb_mat),) = list(iter_loaded_safetensors([entry]))
            emb_tensors, emb_rec = _export_bitmap_bf16_layer(
                entry.name,
                emb_mat,
                k_group=k_group,
                resolved_device=resolved_device,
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
                entry.name,
                lin_mat,
                k_group=k_group,
                resolved_device=resolved_device,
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
            if entry.name in modified_passthrough:
                arr_f32 = modified_passthrough[entry.name]
                if entry.dtype == "BF16":
                    arr_out = round_f32_to_bf16(arr_f32)
                    shard_writer.add_arrays({entry.name: arr_out}, bf16_keys={entry.name})
                    passthrough_gpu_resident_bytes += int(arr_out.size) * 2
                elif entry.dtype == "F16":
                    arr_out = arr_f32.astype(np.float16)
                    shard_writer.add_arrays({entry.name: arr_out})
                    passthrough_gpu_resident_bytes += int(arr_out.nbytes)
                else:
                    arr_out = arr_f32.astype(np.float32)
                    shard_writer.add_arrays({entry.name: arr_out})
                    passthrough_gpu_resident_bytes += int(arr_out.nbytes)
            else:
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
                # Keep Host/Optane PLE N-gram shards cleanly separated from GPU-resident shards.
                shard_writer.flush_shard()
            for ng_entry in host_offload_ngram_entries:
                shard_writer.add_passthrough(ng_entry.name, ng_entry)

        weights_files, weights_index_file, total_checkpoint_tensor_bytes, weight_map = (
            shard_writer.finalize()
        )
    except Exception:
        shard_writer.cleanup()
        raise

    default_sinq_absorbed = bool(use_sinq and dense_absorbed_count > 0 and not all_bitmap_bf16)
    if not all_bitmap_bf16:
        for prefix, sinq_abs in dense_sinq_absorbed_by_prefix.items():
            if sinq_abs != default_sinq_absorbed:
                layer_overrides[prefix] = LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6,
                    logical_bits=logical_bits,
                    scale_granularity=ScaleGranularity.PER_CHANNEL,
                    k_group=k_group,
                    sinq_absorbed=sinq_abs,
                    use_hadamard=False,
                    escape_value_bits=escape_value_bits,
                )

        if default_sinq_absorbed:
            for moe_rec in moe_layer_records:
                layer_overrides[str(moe_rec["prefix"])] = LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6,
                    logical_bits=logical_bits,
                    scale_granularity=ScaleGranularity.PER_CHANNEL,
                    k_group=k_group,
                    sinq_absorbed=False,
                    use_hadamard=False,
                    escape_value_bits=escape_value_bits,
                )

    raw_skip_hints: list[str] = []
    if skip_vision:
        raw_skip_hints.extend(
            ["visual", "vision_tower", "embed_vision", "audio_tower", "embed_audio"]
        )
    if not (all_bitmap_bf16 or embed_bitmap_bf16):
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
    passthrough_count = (
        len(modified_passthrough) + raw_gpu_passthrough_count + len(host_offload_ngram_entries)
    )

    default_spec = (
        LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=16,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
        )
        if all_bitmap_bf16
        else LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=logical_bits,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=default_sinq_absorbed,
            use_hadamard=False,
            escape_value_bits=escape_value_bits,
        )
    )

    gold_version = "2.0" if format_version == FORMAT_VERSION_V2 else "1.0"
    recipe_name = (
        ("bitloom_gold_v2_bitmap_bf16" if all_bitmap_bf16 else "bitloom_gold_v2")
        if format_version == FORMAT_VERSION_V2
        else ("bitloom_gold_bitmap_bf16" if all_bitmap_bf16 else "bitloom_gold")
    )

    config = BitLoomConfig(
        format_version=format_version,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=default_spec,
        layer_overrides=layer_overrides,
        super_expert_policy=final_super_policy,
        metadata={
            "source_path": str(src_path),
            "format_version": format_version,
            "gold_version": gold_version,
            "recipe": recipe_name,
            "all_bitmap_bf16": bool(all_bitmap_bf16),
            "online_packing": False,
            "use_sinq": False if all_bitmap_bf16 else use_sinq,
            "sinq_iters": 0 if all_bitmap_bf16 else sinq_iters,
            "sinq_tol": 0.0 if all_bitmap_bf16 else eff_sinq_tol,
            "target_escape_rate": 0.0 if all_bitmap_bf16 else float(escape_target),
            **(
                {"target_bpw": float(target_bpw)}
                if (target_bpw is not None and not all_bitmap_bf16)
                else {}
            ),
            "outlier_guard_ratio": None if all_bitmap_bf16 else outlier_guard_ratio,
            "escape_value_bits": escape_value_bits,
            "k_group": k_group,
            "rmsnorm_zero_centered": zero_centered_norm,
            "lm_head_bitmap_bf16": bool(all_bitmap_bf16 or embed_bitmap_bf16),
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
            "absorbed_dense_layers": dense_absorbed_count,
            "unabsorbed_dense_layers": dense_unabsorbed_count,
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
    total_orig_bytes = (
        moe_orig_bytes + dense_orig_bytes + embed_orig_bytes + bitmap_linear_orig_bytes
    )
    total_packed_bytes = (
        moe_packed_bytes + dense_packed_bytes + embed_packed_bytes + bitmap_linear_packed_bytes
    )
    total_quant_params = (
        moe_backbone_params
        + moe_super_params
        + dense_params
        + sum(int(r["num_params"]) for r in embed_records)
        + bitmap_linear_params
    )
    lossy_params = moe_backbone_params + dense_params
    lossy_escapes = moe_total_escapes + dense_escapes

    peak_gpu_mib: float | None = None
    if torch_dev_for_mem is not None:
        import torch  # noqa: PLC0415

        peak_gpu_mib = round(torch.cuda.max_memory_allocated(torch_dev_for_mem) / (1024**2), 2)

    moe_total_blocks = moe_mode_counts[0] + moe_mode_counts[1] + moe_mode_counts[2]
    manifest: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "format_version": format_version,
        "gold_version": gold_version,
        "recipe": recipe_name,
        "all_bitmap_bf16": bool(all_bitmap_bf16),
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_filename,
        "weights_files": weights_files,
        "weights_index_file": weights_index_file,
        "weights_format": "safetensors",
        "max_shard_size_gb": float(max_shard_size_gb),
        "host_offload_ngram_shards": host_offload_ngram_shards,
        "online_packing": False,
        "logical_bits": 16 if all_bitmap_bf16 else logical_bits,
        "escape_value_bits": escape_value_bits,
        "escape_target": 0.0 if all_bitmap_bf16 else float(escape_target),
        **(
            {"target_bpw": float(target_bpw)}
            if (target_bpw is not None and not all_bitmap_bf16)
            else {}
        ),
        "use_sinq": False if all_bitmap_bf16 else use_sinq,
        "rmsnorm_zero_centered": zero_centered_norm,
        "k_group": k_group,
        "max_super_experts": 0 if all_bitmap_bf16 else max_super_experts,
        "lm_head_bitmap_bf16": bool(all_bitmap_bf16 or embed_bitmap_bf16),
        "draft_quant_mode": str(draft_quant_mode),
        "pack_device": resolved_device,
        "peak_gpu_memory_mib": peak_gpu_mib,
        "summary": {
            "packed_moe_layers": len(moe_layer_records),
            "packed_dense_layers": len(dense_records),
            "protected_full_attn_layers": protected_full_attn_count,
            "protected_moe_shared_mlp_count": protected_moe_shared_mlp_count,
            "packed_bitmap_embed_layers": len(embed_records),
            "packed_bitmap_linear_layers": len(bitmap_linear_records),
            "absorbed_dense_layers": dense_absorbed_count,
            "unabsorbed_dense_layers": dense_unabsorbed_count,
            "skipped_2d_layers": len(skipped_records),
            "passthrough_tensors": passthrough_count,
            "host_offload_ngram_tensors": len(host_offload_ngram_entries),
            "absorbed_norm_or_bias_tensors": len(modified_passthrough),
            "moe_backbone_params": moe_backbone_params,
            "moe_super_params": moe_super_params,
            "dense_params": dense_params,
            "bitmap_linear_params": bitmap_linear_params,
            "total_packed_params": total_quant_params,
            "lossy_escape_rate": (
                round(lossy_escapes / lossy_params, 6) if lossy_params > 0 else 0.0
            ),
            "moe_w13_num_escapes": moe_w13_escapes,
            "moe_w2_num_escapes": moe_w2_escapes,
            "moe_w2_min_num_escapes": moe_w2_min_escapes,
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
            "moe_backbone_effective_bpw": (
                round(moe_backbone_bpw_num / moe_backbone_params, 4)
                if moe_backbone_params > 0
                else None
            ),
            "moe_mode_counts": list(moe_mode_counts),
            "moe_mode_4b_frac": (
                round(moe_mode_counts[0] / moe_total_blocks, 6) if moe_total_blocks > 0 else None
            ),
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
