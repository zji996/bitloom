"""Zero-ULP streaming Gold v2 packer for hybrid DeepSeek-V4.1 (`MXFP4 + MXFP8 + BF16`) checkpoints.

Implements BitLoom's zero-double-quantization principle for native hybrid checkpoints such as
``DeepSeek-V4.1-Flash`` (48 shards, 475 GiB, ``DeepseekV41ForCausalLM``) under bounded host/GPU
memory (``< 4 GiB`` peak RAM/VRAM):

- **MXFP4 Routed Experts** (``I8``/``U8`` ``float4_e2m1fn_x2`` + ``F8_E8M0``/``U8`` ``group_32``
  scales, both 2D per-expert and 3D batched ``[E, N, K//2]``) -> ``qat_mxfp4_v2`` (0-ULP
  transcode: ``qweight`` nibbles untouched, Top-7 ``UE8M0`` dictionary compression).
- **MXFP8 Engram / MLA / Shared Experts / Indexer** (``F8_E4M3`` + 2D ``[N//32, K//32]`` or
  per-row ``[N, K//32]`` ``F8_E8M0`` / ``weight_scale_inv``) -> ``bitmap_fp8`` (0-ULP lossless
  preservation of all 256 FP8 E4M3 codes + bit-exact native scale tensor), with Engram tables
  isolated into dedicated ``host_offload_engram`` shards (and row-chunked streaming for huge
  tables) so ``engram_tier.py`` can mount RAM->Optane tiers directly.
- **BF16 Throat / Draft / Vision Linear Layers** (``embed.weight`` / ``embed_tokens.weight``,
  ``head.weight`` / ``lm_head.weight``, ``mtp.*`` / ``dspark*``, ``vision.*`` / ``aligner.*``)
  -> ``bitmap_bf16`` v2 (0-ULP bit-exact on raw ``uint16`` BF16 bits).
- **Control Plane** (``hc_*``, ``attn_sink``, Router/Gate, Norms, Biases, Compressor, small
  Indexer tensors, FP32/non-2D tensors) -> zero-copy passthrough.

Zero tensors are ever routed to lossy ``escape_int7_v2``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.mxfp4 import MXFP4_GROUP_SIZE
from bitloom_core.schema import (
    FORMAT_VERSION_V2,
    VALID_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)

from bitloom_packer.encoders._deepseek_v41_layout import (
    _LAYER_ID_RE as _LAYER_ID_RE,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _MXFP4_SCALE_DTYPES as _MXFP4_SCALE_DTYPES,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _MXFP4_WEIGHT_DTYPES as _MXFP4_WEIGHT_DTYPES,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _MXFP8_SCALE_DTYPES as _MXFP8_SCALE_DTYPES,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _RESUME_DIR_NAME as _RESUME_DIR_NAME,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _RESUME_SCHEMA_VERSION as _RESUME_SCHEMA_VERSION,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _RESUME_STATE_FILENAME as _RESUME_STATE_FILENAME,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _SCALE_SUFFIXES_FOR_BARE as _SCALE_SUFFIXES_FOR_BARE,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _SCALE_SUFFIXES_FOR_DOT_WEIGHT as _SCALE_SUFFIXES_FOR_DOT_WEIGHT,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    DEEPSEEK_V41_LOSSLESS_RECIPE as DEEPSEEK_V41_LOSSLESS_RECIPE,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    DEFAULT_ENGRAM_CHUNK_ROWS as DEFAULT_ENGRAM_CHUNK_ROWS,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    DeepSeekV41Plan as DeepSeekV41Plan,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    DeepSeekV41WorkUnit as DeepSeekV41WorkUnit,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _atomic_write_json as _atomic_write_json,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _can_row_chunk_scale as _can_row_chunk_scale,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _compute_resume_fingerprint as _compute_resume_fingerprint,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _encode_bf16_block as _encode_bf16_block,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _encode_mxfp4_2d_unit as _encode_mxfp4_2d_unit,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _encode_mxfp8_block as _encode_mxfp8_block,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _entry_nbytes as _entry_nbytes,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _extract_engram_layer_ids as _extract_engram_layer_ids,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _find_paired_scale as _find_paired_scale,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _infer_mxfp8_role as _infer_mxfp8_role,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _is_engram_table_tensor as _is_engram_table_tensor,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _is_v41_control_plane as _is_v41_control_plane,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _is_v41_throat_or_draft_or_vision as _is_v41_throat_or_draft_or_vision,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _is_valid_mxfp4_pair as _is_valid_mxfp4_pair,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _is_valid_mxfp8_scale as _is_valid_mxfp8_scale,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _load_mxfp4_slice_arrays as _load_mxfp4_slice_arrays,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _native_scale_key_for_fp8 as _native_scale_key_for_fp8,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _safe_bpw as _safe_bpw,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _safe_ratio as _safe_ratio,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    _strip_weight_suffix as _strip_weight_suffix,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    classify_deepseek_v41_entries as classify_deepseek_v41_entries,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    is_deepseek_v41_hybrid_checkpoint as is_deepseek_v41_hybrid_checkpoint,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    unpack_deepseek_v41_bf16_v2 as unpack_deepseek_v41_bf16_v2,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    unpack_deepseek_v41_mxfp4_v2 as unpack_deepseek_v41_mxfp4_v2,
)
from bitloom_packer.encoders._deepseek_v41_layout import (
    unpack_deepseek_v41_mxfp8 as unpack_deepseek_v41_mxfp8,
)
from bitloom_packer.encoders.checkpoint import _copy_hf_auxiliary_files, resolve_pack_device
from bitloom_packer.safetensors_io import (
    ShardedSafetensorsWriter,
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    load_safetensor_raw_slice,
)


def pack_deepseek_v41_checkpoint(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    k_group: int = 256,
    min_dim: int = 16,
    pack_embed_bitmap: bool = True,
    pack_vision_bitmap: bool = True,
    skip_patterns: Sequence[str] = (),
    max_shard_size_gb: float = 5.0,
    engram_chunk_rows: int = DEFAULT_ENGRAM_CHUNK_ROWS,
    device: str = "auto",
    verify_zero_ulp: bool = False,
    resume: bool = False,
    progress_callback: Callable[[str], None] | None = None,
    unit_hook: Callable[[DeepSeekV41WorkUnit], None] | None = None,
) -> dict[str, Any]:
    """Stream-pack a hybrid ``DeepSeek-V4.1`` checkpoint into 0-ULP BitLoom Gold v2.

    Guarantees:
    - 0 tensors routed to lossy ``escape_int7_v2`` (100% 0-ULP transcoding/compression).
    - Bounded host/GPU memory via sequential shard streaming, expert-by-expert 3D MXFP4 slicing,
      and row-chunked Engram streaming.
    - Isolated ``host_offload_engram`` shards disjoint from GPU-resident shards.
    - Atomic staging + rollback on error (``resume=False``) or durable resumable checkpoints
      under ``<out_dir>/.bitloom_resume/`` (``resume=True``).
    """
    if k_group not in VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
    if min_dim <= 0:
        raise ValueError(f"min_dim must be > 0, got {min_dim}")
    if max_shard_size_gb < 0.0:
        raise ValueError(f"max_shard_size_gb must be >= 0.0, got {max_shard_size_gb}")
    if engram_chunk_rows <= 0:
        raise ValueError(f"engram_chunk_rows must be > 0, got {engram_chunk_rows}")

    src_path = Path(model_dir)
    dst_path = Path(out_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"model path not found: {src_path}")

    hf_config: dict[str, Any] | None = None
    if src_path.is_dir() and (src_path / "config.json").is_file():
        hf_config = json.loads((src_path / "config.json").read_text(encoding="utf-8"))

    all_entries = list(iter_safetensors_entries(src_path))
    plan = classify_deepseek_v41_entries(
        all_entries,
        hf_config=hf_config,
        min_dim=min_dim,
        pack_embed_bitmap=pack_embed_bitmap,
        pack_vision_bitmap=pack_vision_bitmap,
        skip_patterns=skip_patterns,
    )

    resolved_device = resolve_pack_device(device)
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        torch.cuda.init()
        torch_dev_for_mem = torch.device(resolved_device)
        torch.cuda.reset_peak_memory_stats(torch_dev_for_mem)
    else:
        torch_dev_for_mem = None

    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))
    dst_path.mkdir(parents=True, exist_ok=True)

    resume_dir = dst_path / _RESUME_DIR_NAME
    resume_state_path = resume_dir / _RESUME_STATE_FILENAME
    fingerprint = _compute_resume_fingerprint(
        src_path,
        all_entries,
        k_group=k_group,
        min_dim=min_dim,
        pack_embed_bitmap=pack_embed_bitmap,
        pack_vision_bitmap=pack_vision_bitmap,
        skip_patterns=skip_patterns,
        engram_chunk_rows=engram_chunk_rows,
        max_shard_bytes=max_shard_bytes,
    )

    # Mutable packing state (restored seamlessly when resume=True matches fingerprint).
    completed_unit_ids: set[str] = set()
    qat_mxfp4_layers: list[dict[str, Any]] = []
    bitmap_fp8_layers: list[dict[str, Any]] = []
    bitmap_bf16_layers: list[dict[str, Any]] = []
    host_offload_engram_layers: list[dict[str, Any]] = []
    passthrough_entries_records: list[dict[str, Any]] = []
    engram_tensor_names: set[str] = set()
    layer_overrides_dict: dict[str, dict[str, Any]] = {}
    counters: dict[str, int] = {
        "qat_mxfp4_experts": 0,
        "qat_mxfp4_params": 0,
        "qat_mxfp4_original_bytes": 0,
        "qat_mxfp4_packed_bytes": 0,
        "bitmap_fp8_gpu_params": 0,
        "bitmap_fp8_gpu_original_bytes": 0,
        "bitmap_fp8_gpu_packed_bytes": 0,
        "bitmap_fp8_engram_params": 0,
        "bitmap_fp8_engram_original_bytes": 0,
        "bitmap_fp8_engram_packed_bytes": 0,
        "bitmap_bf16_params": 0,
        "bitmap_bf16_original_bytes": 0,
        "bitmap_bf16_packed_bytes": 0,
        "bitmap_bf16_engram_params": 0,
        "bitmap_bf16_engram_original_bytes": 0,
        "bitmap_bf16_engram_packed_bytes": 0,
        "passthrough_gpu_resident_bytes": 0,
        "passthrough_engram_bytes": 0,
    }
    resumed_units_count = 0

    if resume:
        shard_writer = ShardedSafetensorsWriter(
            dst_path,
            max_shard_bytes=max_shard_bytes,
            single_file_name="model.bitloom.safetensors",
            staging_dir=resume_dir,
            preserve_staging_on_error=True,
        )
        if resume_state_path.is_file():
            try:
                saved = json.loads(resume_state_path.read_text(encoding="utf-8"))
            except Exception:
                saved = None
            if (
                isinstance(saved, dict)
                and saved.get("schema_version") == _RESUME_SCHEMA_VERSION
                and saved.get("fingerprint") == fingerprint
            ):
                saved_shards = saved.get("flushed_shards", [])
                all_parts_ok = isinstance(saved_shards, list) and all(
                    isinstance(s, dict) and (resume_dir / str(s.get("part_file", ""))).is_file()
                    for s in saved_shards
                )
                if all_parts_ok:
                    for s in saved_shards:
                        shard_writer.adopt_staged_shard(
                            resume_dir / str(s["part_file"]),
                            list(s["tensor_names"]),
                            int(s["payload_bytes"]),
                        )
                    completed_unit_ids.update(str(u) for u in saved.get("completed_unit_ids", []))
                    qat_mxfp4_layers.extend(saved.get("qat_mxfp4_layers", []))
                    bitmap_fp8_layers.extend(saved.get("bitmap_fp8_layers", []))
                    bitmap_bf16_layers.extend(saved.get("bitmap_bf16_layers", []))
                    host_offload_engram_layers.extend(saved.get("host_offload_engram_layers", []))
                    passthrough_entries_records.extend(saved.get("passthrough_entries", []))
                    engram_tensor_names.update(str(n) for n in saved.get("engram_tensor_names", []))
                    layer_overrides_dict.update(saved.get("layer_overrides_dict", {}))
                    for k_cnt, v_cnt in saved.get("counters", {}).items():
                        if k_cnt in counters:
                            counters[k_cnt] = int(v_cnt)
                    resumed_units_count = len(completed_unit_ids)
                else:
                    shutil.rmtree(resume_dir, ignore_errors=True)
            else:
                shutil.rmtree(resume_dir, ignore_errors=True)
    else:
        shard_writer = ShardedSafetensorsWriter(
            dst_path,
            max_shard_bytes=max_shard_bytes,
            single_file_name="model.bitloom.safetensors",
        )

    def _save_resume_checkpoint() -> None:
        if not resume:
            return
        shard_writer.flush_shard()
        payload = {
            "schema_version": _RESUME_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "completed_unit_ids": sorted(completed_unit_ids),
            "flushed_shards": [
                {
                    "part_file": part_path.name,
                    "tensor_names": list(names),
                    "payload_bytes": int(nbytes),
                }
                for part_path, names, nbytes in shard_writer.flushed_shards
            ],
            "qat_mxfp4_layers": qat_mxfp4_layers,
            "bitmap_fp8_layers": bitmap_fp8_layers,
            "bitmap_bf16_layers": bitmap_bf16_layers,
            "host_offload_engram_layers": host_offload_engram_layers,
            "passthrough_entries": passthrough_entries_records,
            "engram_tensor_names": sorted(engram_tensor_names),
            "layer_overrides_dict": layer_overrides_dict,
            "counters": counters,
        }
        _atomic_write_json(resume_state_path, payload)

    def _process_unit(unit: DeepSeekV41WorkUnit) -> None:
        if unit_hook is not None:
            unit_hook(unit)
        if progress_callback is not None:
            progress_callback(f"[{unit.kind}] {unit.weight_entry.name}")

        w_entry = unit.weight_entry
        s_entry = unit.scale_entry

        if unit.kind == "qat_mxfp4":
            assert s_entry is not None
            orig_bytes = _entry_nbytes(w_entry) + _entry_nbytes(s_entry)
            if unit.is_3d_batched:
                num_experts = int(w_entry.shape[0])
                expert_prefixes: list[str] = []
                layer_packed_bytes = 0
                rows = int(w_entry.shape[1])
                cols = int(s_entry.shape[2]) * MXFP4_GROUP_SIZE
                for e_idx in range(num_experts):
                    w_e, s_e = _load_mxfp4_slice_arrays(w_entry, s_entry, expert_idx=e_idx)
                    exp_prefix = f"{unit.prefix}.expert_{e_idx}"
                    tensors, _, _, exp_packed, _ = _encode_mxfp4_2d_unit(
                        w_e,
                        s_e,
                        prefix=exp_prefix,
                        verify_zero_ulp=verify_zero_ulp,
                    )
                    shard_writer.add_arrays(tensors, keep_group_together=True)
                    expert_prefixes.append(exp_prefix)
                    layer_packed_bytes += exp_packed
                total_params = num_experts * rows * cols
                counters["qat_mxfp4_experts"] += num_experts
                counters["qat_mxfp4_params"] += total_params
                counters["qat_mxfp4_original_bytes"] += orig_bytes
                counters["qat_mxfp4_packed_bytes"] += layer_packed_bytes
                qat_mxfp4_layers.append(
                    {
                        "prefix": unit.prefix,
                        "source_weight": w_entry.name,
                        "source_scale": s_entry.name,
                        "source_weight_dtype": w_entry.dtype,
                        "source_scale_dtype": s_entry.dtype,
                        "is_3d_batched": True,
                        "num_experts": num_experts,
                        "expert_prefixes": expert_prefixes,
                        "shape": [num_experts, rows, cols],
                        "num_params": total_params,
                        "original_bytes": orig_bytes,
                        "packed_bytes": layer_packed_bytes,
                        "effective_bpw": _safe_bpw(layer_packed_bytes, total_params),
                        "compression_ratio": _safe_ratio(orig_bytes, layer_packed_bytes),
                    }
                )
            else:
                w_arr, s_arr = _load_mxfp4_slice_arrays(w_entry, s_entry)
                tensors, rows, cols, packed_bytes, eff_bpw = _encode_mxfp4_2d_unit(
                    w_arr,
                    s_arr,
                    prefix=unit.prefix,
                    verify_zero_ulp=verify_zero_ulp,
                )
                shard_writer.add_arrays(tensors, keep_group_together=True)
                params = rows * cols
                counters["qat_mxfp4_experts"] += 1
                counters["qat_mxfp4_params"] += params
                counters["qat_mxfp4_original_bytes"] += orig_bytes
                counters["qat_mxfp4_packed_bytes"] += packed_bytes
                qat_mxfp4_layers.append(
                    {
                        "prefix": unit.prefix,
                        "source_weight": w_entry.name,
                        "source_scale": s_entry.name,
                        "source_weight_dtype": w_entry.dtype,
                        "source_scale_dtype": s_entry.dtype,
                        "is_3d_batched": False,
                        "shape": [rows, cols],
                        "num_params": params,
                        "original_bytes": orig_bytes,
                        "packed_bytes": packed_bytes,
                        "effective_bpw": round(eff_bpw, 4),
                        "compression_ratio": _safe_ratio(orig_bytes, packed_bytes),
                    }
                )
            return

        if unit.kind in ("bitmap_fp8_gpu", "bitmap_fp8_engram"):
            rows, cols = int(w_entry.shape[0]), int(w_entry.shape[1])
            orig_bytes = _entry_nbytes(w_entry) + (_entry_nbytes(s_entry) if s_entry else 0)
            params = rows * cols
            is_engram = unit.kind == "bitmap_fp8_engram"
            can_chunk, scale_row_block = _can_row_chunk_scale(rows, s_entry)
            should_chunk = is_engram and rows > engram_chunk_rows and can_chunk

            layer_overrides_dict[unit.prefix] = LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=8,
                scale_granularity=ScaleGranularity.GROUP_32,
                k_group=k_group,
                sinq_absorbed=False,
                use_hadamard=False,
            ).to_dict()

            if should_chunk:
                eff_chunk_rows = max(
                    scale_row_block,
                    (engram_chunk_rows // scale_row_block) * scale_row_block,
                )
                chunk_records: list[dict[str, Any]] = []
                total_packed = 0
                scale_dtype_itemsize = (
                    1
                    if (s_entry is not None and s_entry.dtype in ("F8_E8M0", "U8", "I8", "F8_E4M3"))
                    else (2 if (s_entry is not None and s_entry.dtype in ("BF16", "F16")) else 4)
                )
                scale_cols = int(s_entry.shape[1]) if s_entry is not None else 0
                for ci, r0 in enumerate(range(0, rows, eff_chunk_rows)):
                    r1 = min(r0 + eff_chunk_rows, rows)
                    rn = r1 - r0
                    raw_w = load_safetensor_raw_slice(w_entry, r0 * cols, rn * cols)
                    fp8_chunk = np.frombuffer(raw_w, dtype=np.uint8).reshape(rn, cols)
                    chunk_prefix = f"{unit.prefix}.chunk_{ci}"
                    tensors, bf16_keys, chunk_packed, top3_cov, esc_rate = _encode_mxfp8_block(
                        fp8_chunk,
                        prefix=chunk_prefix,
                        has_external_scale=(s_entry is not None),
                        k_group=k_group,
                        device=resolved_device,
                        verify_zero_ulp=verify_zero_ulp,
                    )
                    dtype_overrides: dict[str, str] = {}
                    scale_key: str | None = None
                    if s_entry is not None:
                        sr0 = r0 // scale_row_block
                        sr1 = r1 // scale_row_block
                        srn = sr1 - sr0
                        s_row_bytes = scale_cols * scale_dtype_itemsize
                        raw_s = load_safetensor_raw_slice(
                            s_entry, sr0 * s_row_bytes, srn * s_row_bytes
                        )
                        scale_key = _native_scale_key_for_fp8(chunk_prefix, s_entry.dtype)
                        if s_entry.dtype in ("F8_E8M0", "U8"):
                            sc_arr = np.frombuffer(raw_s, dtype=np.uint8).reshape(srn, scale_cols)
                            tensors[scale_key] = sc_arr.copy()
                            if s_entry.dtype == "F8_E8M0":
                                dtype_overrides[scale_key] = "F8_E8M0"
                        elif s_entry.dtype == "BF16":
                            sc_arr = np.frombuffer(raw_s, dtype="<u2").reshape(srn, scale_cols)
                            tensors[scale_key] = sc_arr.copy()
                            dtype_overrides[scale_key] = "BF16"
                        elif s_entry.dtype == "F16":
                            sc_arr = np.frombuffer(raw_s, dtype="<f2").reshape(srn, scale_cols)
                            tensors[scale_key] = sc_arr.copy()
                        else:
                            sc_arr = np.frombuffer(raw_s, dtype="<f4").reshape(srn, scale_cols)
                            tensors[scale_key] = sc_arr.copy()
                        chunk_packed += len(raw_s)

                    shard_writer.add_arrays(
                        tensors,
                        bf16_keys=bf16_keys,
                        dtype_overrides=dtype_overrides,
                        keep_group_together=True,
                    )
                    engram_tensor_names.update(tensors.keys())
                    shard_writer.flush_shard()
                    total_packed += chunk_packed
                    chunk_records.append(
                        {
                            "prefix": chunk_prefix,
                            "row_start": r0,
                            "row_end": r1,
                            "rows": rn,
                            "cols": cols,
                            "scale_key": scale_key,
                            "top3_coverage": round(top3_cov, 6),
                            "escape_rate": round(esc_rate, 6),
                            "packed_bytes": chunk_packed,
                        }
                    )

                counters["bitmap_fp8_engram_params"] += params
                counters["bitmap_fp8_engram_original_bytes"] += orig_bytes
                counters["bitmap_fp8_engram_packed_bytes"] += total_packed
                rec = {
                    "prefix": unit.prefix,
                    "role": unit.role,
                    "host_offload_engram": True,
                    "primitive": "bitmap_fp8",
                    "source_weight": w_entry.name,
                    "source_scale": s_entry.name if s_entry else None,
                    "source_scale_dtype": s_entry.dtype if s_entry else None,
                    "source_scale_shape": list(s_entry.shape) if s_entry else None,
                    "shape": [rows, cols],
                    "k_group": k_group,
                    "per_row_dict": cols >= 64,
                    "chunked": True,
                    "chunks": chunk_records,
                    "num_params": params,
                    "original_bytes": orig_bytes,
                    "packed_bytes": total_packed,
                    "effective_bpw": _safe_bpw(total_packed, params),
                    "compression_ratio": _safe_ratio(orig_bytes, total_packed),
                }
                host_offload_engram_layers.append(rec)
                bitmap_fp8_layers.append(rec)
                return

            raw_w = load_safetensor_raw_bytes(w_entry)
            fp8_u8 = np.frombuffer(raw_w, dtype=np.uint8).reshape(rows, cols)
            tensors, bf16_keys, packed_bytes, top3_cov, esc_rate = _encode_mxfp8_block(
                fp8_u8,
                prefix=unit.prefix,
                has_external_scale=(s_entry is not None),
                k_group=k_group,
                device=resolved_device,
                verify_zero_ulp=verify_zero_ulp,
            )
            shard_writer.add_arrays(tensors, bf16_keys=bf16_keys, keep_group_together=True)
            scale_key = None
            if s_entry is not None:
                scale_key = _native_scale_key_for_fp8(unit.prefix, s_entry.dtype)
                shard_writer.add_passthrough(scale_key, s_entry)
                packed_bytes += _entry_nbytes(s_entry)

            if is_engram:
                engram_tensor_names.update(tensors.keys())
                if scale_key is not None:
                    engram_tensor_names.add(scale_key)
                shard_writer.flush_shard()
                counters["bitmap_fp8_engram_params"] += params
                counters["bitmap_fp8_engram_original_bytes"] += orig_bytes
                counters["bitmap_fp8_engram_packed_bytes"] += packed_bytes
            else:
                counters["bitmap_fp8_gpu_params"] += params
                counters["bitmap_fp8_gpu_original_bytes"] += orig_bytes
                counters["bitmap_fp8_gpu_packed_bytes"] += packed_bytes

            rec = {
                "prefix": unit.prefix,
                "role": unit.role,
                "host_offload_engram": is_engram,
                "primitive": "bitmap_fp8",
                "source_weight": w_entry.name,
                "source_scale": s_entry.name if s_entry else None,
                "source_scale_dtype": s_entry.dtype if s_entry else None,
                "source_scale_shape": list(s_entry.shape) if s_entry else None,
                "output_scale_key": scale_key,
                "shape": [rows, cols],
                "k_group": k_group,
                "per_row_dict": cols >= 64,
                "chunked": False,
                "num_params": params,
                "top3_coverage": round(top3_cov, 6),
                "escape_rate": round(esc_rate, 6),
                "original_bytes": orig_bytes,
                "packed_bytes": packed_bytes,
                "effective_bpw": _safe_bpw(packed_bytes, params),
                "compression_ratio": _safe_ratio(orig_bytes, packed_bytes),
            }
            bitmap_fp8_layers.append(rec)
            if is_engram:
                host_offload_engram_layers.append(rec)
            return

        if unit.kind in ("bitmap_bf16", "bitmap_bf16_engram"):
            rows, cols = int(w_entry.shape[0]), int(w_entry.shape[1])
            orig_bytes = _entry_nbytes(w_entry)
            params = rows * cols
            is_engram = unit.kind == "bitmap_bf16_engram"
            raw_bf16 = load_safetensor_raw_bytes(w_entry)
            bf16_u16 = np.frombuffer(raw_bf16, dtype="<u2").reshape(rows, cols)
            tensors, packed_bytes, top3_cov, esc_rate, eff_bpw = _encode_bf16_block(
                bf16_u16,
                prefix=unit.prefix,
                k_group=k_group,
                verify_zero_ulp=verify_zero_ulp,
            )
            shard_writer.add_arrays(tensors, keep_group_together=True)
            layer_overrides_dict[unit.prefix] = LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                scale_granularity=ScaleGranularity.PER_CHANNEL,
                k_group=k_group,
                sinq_absorbed=False,
                use_hadamard=False,
            ).to_dict()
            if is_engram:
                engram_tensor_names.update(tensors.keys())
                shard_writer.flush_shard()
                counters["bitmap_bf16_engram_params"] += params
                counters["bitmap_bf16_engram_original_bytes"] += orig_bytes
                counters["bitmap_bf16_engram_packed_bytes"] += packed_bytes
            else:
                counters["bitmap_bf16_params"] += params
                counters["bitmap_bf16_original_bytes"] += orig_bytes
                counters["bitmap_bf16_packed_bytes"] += packed_bytes
            rec = {
                "prefix": unit.prefix,
                "role": unit.role,
                "host_offload_engram": is_engram,
                "primitive": "bitmap_bf16_v2",
                "source_weight": w_entry.name,
                "shape": [rows, cols],
                "k_group": k_group,
                "num_params": params,
                "top3_coverage": round(top3_cov, 6),
                "escape_rate": round(esc_rate, 6),
                "original_bytes": orig_bytes,
                "packed_bytes": packed_bytes,
                "effective_bpw": round(eff_bpw, 4),
                "compression_ratio": _safe_ratio(orig_bytes, packed_bytes),
            }
            bitmap_bf16_layers.append(rec)
            if is_engram:
                host_offload_engram_layers.append(rec)
            return

        # Zero-copy passthrough (GPU control plane or Engram auxiliary).
        nbytes = _entry_nbytes(w_entry)
        shard_writer.add_passthrough(w_entry.name, w_entry)
        is_engram = unit.kind == "passthrough_engram"
        if is_engram:
            engram_tensor_names.add(w_entry.name)
            counters["passthrough_engram_bytes"] += nbytes
        else:
            counters["passthrough_gpu_resident_bytes"] += nbytes
        passthrough_entries_records.append(
            {
                "name": w_entry.name,
                "role": unit.role,
                "host_offload_engram": is_engram,
                "dtype": w_entry.dtype,
                "shape": list(w_entry.shape),
                "bytes": nbytes,
            }
        )

    try:
        # Phase 1: Stream all GPU-resident units grouped by source shard.
        gpu_by_shard: list[tuple[Path, list[DeepSeekV41WorkUnit]]] = []
        for unit in plan.gpu_units:
            sp = unit.weight_entry.shard_path
            if gpu_by_shard and gpu_by_shard[-1][0] == sp:
                gpu_by_shard[-1][1].append(unit)
            else:
                gpu_by_shard.append((sp, [unit]))

        for _, shard_units in gpu_by_shard:
            shard_had_work = False
            for unit in shard_units:
                if unit.unit_id in completed_unit_ids:
                    continue
                _process_unit(unit)
                completed_unit_ids.add(unit.unit_id)
                shard_had_work = True
            if resume and shard_had_work:
                _save_resume_checkpoint()

        # Phase 2: Clean shard boundary so Engram shards are strictly disjoint from GPU shards.
        if plan.engram_units:
            shard_writer.flush_shard()

        # Phase 3: Stream all Host-Offload Engram units into isolated shards.
        for unit in plan.engram_units:
            if unit.unit_id in completed_unit_ids:
                continue
            _process_unit(unit)
            completed_unit_ids.add(unit.unit_id)
            if resume:
                _save_resume_checkpoint()

        weights_files, weights_index_file, total_checkpoint_tensor_bytes, weight_map = (
            shard_writer.finalize()
        )
    except Exception:
        shard_writer.cleanup()
        raise

    # Ensure model.safetensors.index.json is always written (even for tiny single-shard runs).
    if weights_index_file is None:
        weights_index_file = "model.safetensors.index.json"
        _atomic_write_json(
            dst_path / weights_index_file,
            {
                "metadata": {"total_size": total_checkpoint_tensor_bytes},
                "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
            },
        )

    host_offload_engram_shards = sorted(
        {weight_map[name] for name in engram_tensor_names if name in weight_map}
    )
    engram_shard_set = set(host_offload_engram_shards)
    gpu_resident_shards = [sf for sf in weights_files if sf not in engram_shard_set]

    gpu_resident_bytes = (
        counters["qat_mxfp4_packed_bytes"]
        + counters["bitmap_fp8_gpu_packed_bytes"]
        + counters["bitmap_bf16_packed_bytes"]
        + counters["passthrough_gpu_resident_bytes"]
    )
    host_offload_engram_bytes = (
        counters["bitmap_fp8_engram_packed_bytes"]
        + counters["bitmap_bf16_engram_packed_bytes"]
        + counters["passthrough_engram_bytes"]
    )
    total_original_bytes = (
        counters["qat_mxfp4_original_bytes"]
        + counters["bitmap_fp8_gpu_original_bytes"]
        + counters["bitmap_fp8_engram_original_bytes"]
        + counters["bitmap_bf16_original_bytes"]
        + counters["bitmap_bf16_engram_original_bytes"]
        + counters["passthrough_gpu_resident_bytes"]
        + counters["passthrough_engram_bytes"]
    )

    layer_overrides = {
        k: LayerFormatSpec.from_dict(v) for k, v in sorted(layer_overrides_dict.items())
    }
    if qat_mxfp4_layers:
        default_spec = LayerFormatSpec(
            primitive=FormatPrimitive.QAT_MXFP4,
            logical_bits=4,
            scale_granularity=ScaleGranularity.GROUP_32,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
        )
    elif bitmap_fp8_layers:
        default_spec = LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=8,
            scale_granularity=ScaleGranularity.GROUP_32,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
        )
    else:
        default_spec = LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=16,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
        )

    skip_hints = list(
        dict.fromkeys(
            [
                "hc_",
                "attn_sink",
                "router",
                "gate",
                "norm",
                "compressor",
                *(["engram"] if host_offload_engram_layers else []),
                *(str(p) for p in skip_patterns if str(p).strip()),
            ]
        )
    )

    config = BitLoomConfig(
        format_version=FORMAT_VERSION_V2,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=default_spec,
        layer_overrides=layer_overrides,
        super_expert_policy=SuperExpertPolicy(enabled=False, max_super_experts_per_layer=0),
        metadata={
            "source_path": str(src_path),
            "format_version": FORMAT_VERSION_V2,
            "gold_version": "2.0",
            "recipe": DEEPSEEK_V41_LOSSLESS_RECIPE,
            "lossless_transcode": True,
            "zero_double_quant": True,
            "online_packing": False,
            "k_group": k_group,
            "pack_device": resolved_device,
            "weights_file": weights_index_file,
            "weights_files": weights_files,
            "weights_index_file": weights_index_file,
            "weights_format": "safetensors",
            "engram_layer_ids": list(plan.engram_layer_ids),
            "gpu_resident_shards": gpu_resident_shards,
            "host_offload_engram_shards": host_offload_engram_shards,
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_engram_bytes": host_offload_engram_bytes,
            "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
            "packed_qat_mxfp4_layers": len(qat_mxfp4_layers),
            "packed_qat_mxfp4_experts": counters["qat_mxfp4_experts"],
            "packed_bitmap_fp8_layers": len(bitmap_fp8_layers),
            "packed_bitmap_bf16_layers": len(bitmap_bf16_layers),
            "packed_escape_int7_layers": 0,
            "passthrough_tensors": len(passthrough_entries_records),
            "skip_layers": skip_hints,
        },
    )
    _atomic_write_json(dst_path / "bitloom_config.json", config.to_dict())

    _copy_hf_auxiliary_files(
        src_path,
        dst_path,
        hf_config=hf_config,
        bitloom_config=config,
    )
    # Enrich config.json quantization_config with lossless Gold v2 + Engram offload markers.
    cfg_path = dst_path / "config.json"
    out_hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg_out = out_hf_cfg.setdefault("quantization_config", {})
    qcfg_out["gold_version"] = "2.0"
    qcfg_out["recipe"] = DEEPSEEK_V41_LOSSLESS_RECIPE
    qcfg_out["lossless_transcode"] = True
    qcfg_out["zero_double_quant"] = True
    qcfg_out["engram_layer_ids"] = list(plan.engram_layer_ids)
    qcfg_out["host_offload_engram_shards"] = host_offload_engram_shards
    _atomic_write_json(cfg_path, out_hf_cfg)

    peak_gpu_mib: float | None = None
    if torch_dev_for_mem is not None:
        import torch  # noqa: PLC0415

        peak_gpu_mib = round(torch.cuda.max_memory_allocated(torch_dev_for_mem) / (1024**2), 2)

    bitmap_fp8_gpu_count = sum(1 for r in bitmap_fp8_layers if not r["host_offload_engram"])
    bitmap_fp8_engram_count = sum(1 for r in bitmap_fp8_layers if r["host_offload_engram"])
    bitmap_bf16_gpu_count = sum(1 for r in bitmap_bf16_layers if not r["host_offload_engram"])
    bitmap_bf16_engram_count = sum(1 for r in bitmap_bf16_layers if r["host_offload_engram"])

    total_bitmap_fp8_orig = (
        counters["bitmap_fp8_gpu_original_bytes"] + counters["bitmap_fp8_engram_original_bytes"]
    )
    total_bitmap_fp8_packed = (
        counters["bitmap_fp8_gpu_packed_bytes"] + counters["bitmap_fp8_engram_packed_bytes"]
    )
    total_bitmap_fp8_params = (
        counters["bitmap_fp8_gpu_params"] + counters["bitmap_fp8_engram_params"]
    )
    total_bitmap_bf16_orig = (
        counters["bitmap_bf16_original_bytes"] + counters["bitmap_bf16_engram_original_bytes"]
    )
    total_bitmap_bf16_packed = (
        counters["bitmap_bf16_packed_bytes"] + counters["bitmap_bf16_engram_packed_bytes"]
    )
    total_bitmap_bf16_params = (
        counters["bitmap_bf16_params"] + counters["bitmap_bf16_engram_params"]
    )

    manifest: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "format_version": FORMAT_VERSION_V2,
        "gold_version": "2.0",
        "recipe": DEEPSEEK_V41_LOSSLESS_RECIPE,
        "lossless_transcode": True,
        "zero_double_quant": True,
        "config_file": "bitloom_config.json",
        "hf_config_file": "config.json",
        "weights_file": weights_index_file,
        "weights_files": weights_files,
        "weights_index_file": weights_index_file,
        "weights_format": "safetensors",
        "max_shard_size_gb": float(max_shard_size_gb),
        "k_group": k_group,
        "pack_device": resolved_device,
        "peak_gpu_memory_mib": peak_gpu_mib,
        "resumed_units": resumed_units_count,
        "engram_layer_ids": list(plan.engram_layer_ids),
        "gpu_resident_shards": gpu_resident_shards,
        "host_offload_engram_shards": host_offload_engram_shards,
        "summary": {
            "packed_qat_mxfp4_layers": len(qat_mxfp4_layers),
            "packed_qat_mxfp4_experts": counters["qat_mxfp4_experts"],
            "packed_bitmap_fp8_gpu_layers": bitmap_fp8_gpu_count,
            "packed_bitmap_fp8_engram_layers": bitmap_fp8_engram_count,
            "packed_bitmap_fp8_layers": len(bitmap_fp8_layers),
            "packed_bitmap_bf16_layers": len(bitmap_bf16_layers),
            "packed_escape_int7_layers": 0,
            "passthrough_tensors": len(passthrough_entries_records),
            "qat_mxfp4_params": counters["qat_mxfp4_params"],
            "qat_mxfp4_original_bytes": counters["qat_mxfp4_original_bytes"],
            "qat_mxfp4_packed_bytes": counters["qat_mxfp4_packed_bytes"],
            "qat_mxfp4_effective_bpw": _safe_bpw(
                counters["qat_mxfp4_packed_bytes"], counters["qat_mxfp4_params"]
            ),
            "qat_mxfp4_compression_ratio": _safe_ratio(
                counters["qat_mxfp4_original_bytes"], counters["qat_mxfp4_packed_bytes"]
            ),
            "bitmap_fp8_gpu_params": counters["bitmap_fp8_gpu_params"],
            "bitmap_fp8_gpu_original_bytes": counters["bitmap_fp8_gpu_original_bytes"],
            "bitmap_fp8_gpu_packed_bytes": counters["bitmap_fp8_gpu_packed_bytes"],
            "bitmap_fp8_gpu_effective_bpw": _safe_bpw(
                counters["bitmap_fp8_gpu_packed_bytes"], counters["bitmap_fp8_gpu_params"]
            ),
            "bitmap_fp8_gpu_compression_ratio": _safe_ratio(
                counters["bitmap_fp8_gpu_original_bytes"], counters["bitmap_fp8_gpu_packed_bytes"]
            ),
            "bitmap_fp8_engram_params": counters["bitmap_fp8_engram_params"],
            "bitmap_fp8_engram_original_bytes": counters["bitmap_fp8_engram_original_bytes"],
            "bitmap_fp8_engram_packed_bytes": counters["bitmap_fp8_engram_packed_bytes"],
            "bitmap_fp8_engram_effective_bpw": _safe_bpw(
                counters["bitmap_fp8_engram_packed_bytes"], counters["bitmap_fp8_engram_params"]
            ),
            "bitmap_fp8_engram_compression_ratio": _safe_ratio(
                counters["bitmap_fp8_engram_original_bytes"],
                counters["bitmap_fp8_engram_packed_bytes"],
            ),
            "bitmap_fp8_total_original_bytes": total_bitmap_fp8_orig,
            "bitmap_fp8_total_packed_bytes": total_bitmap_fp8_packed,
            "bitmap_fp8_total_effective_bpw": _safe_bpw(
                total_bitmap_fp8_packed, total_bitmap_fp8_params
            ),
            "bitmap_fp8_total_compression_ratio": _safe_ratio(
                total_bitmap_fp8_orig, total_bitmap_fp8_packed
            ),
            "bitmap_bf16_params": total_bitmap_bf16_params,
            "bitmap_bf16_original_bytes": total_bitmap_bf16_orig,
            "bitmap_bf16_packed_bytes": total_bitmap_bf16_packed,
            "bitmap_bf16_effective_bpw": _safe_bpw(
                total_bitmap_bf16_packed, total_bitmap_bf16_params
            ),
            "bitmap_bf16_compression_ratio": _safe_ratio(
                total_bitmap_bf16_orig, total_bitmap_bf16_packed
            ),
            "passthrough_gpu_resident_bytes": counters["passthrough_gpu_resident_bytes"],
            "passthrough_engram_bytes": counters["passthrough_engram_bytes"],
            "gpu_resident_bytes": gpu_resident_bytes,
            "host_offload_engram_bytes": host_offload_engram_bytes,
            "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
            "total_original_bytes": total_original_bytes,
            "overall_compression_ratio": _safe_ratio(
                total_original_bytes, total_checkpoint_tensor_bytes
            ),
            "primitives": {
                "qat_mxfp4_v2": {
                    "layers": len(qat_mxfp4_layers),
                    "experts": counters["qat_mxfp4_experts"],
                    "params": counters["qat_mxfp4_params"],
                    "original_bytes": counters["qat_mxfp4_original_bytes"],
                    "packed_bytes": counters["qat_mxfp4_packed_bytes"],
                    "effective_bpw": _safe_bpw(
                        counters["qat_mxfp4_packed_bytes"], counters["qat_mxfp4_params"]
                    ),
                    "compression_ratio": _safe_ratio(
                        counters["qat_mxfp4_original_bytes"], counters["qat_mxfp4_packed_bytes"]
                    ),
                },
                "bitmap_fp8_gpu": {
                    "layers": bitmap_fp8_gpu_count,
                    "params": counters["bitmap_fp8_gpu_params"],
                    "original_bytes": counters["bitmap_fp8_gpu_original_bytes"],
                    "packed_bytes": counters["bitmap_fp8_gpu_packed_bytes"],
                    "effective_bpw": _safe_bpw(
                        counters["bitmap_fp8_gpu_packed_bytes"], counters["bitmap_fp8_gpu_params"]
                    ),
                    "compression_ratio": _safe_ratio(
                        counters["bitmap_fp8_gpu_original_bytes"],
                        counters["bitmap_fp8_gpu_packed_bytes"],
                    ),
                },
                "bitmap_fp8_engram": {
                    "layers": bitmap_fp8_engram_count,
                    "params": counters["bitmap_fp8_engram_params"],
                    "original_bytes": counters["bitmap_fp8_engram_original_bytes"],
                    "packed_bytes": counters["bitmap_fp8_engram_packed_bytes"],
                    "effective_bpw": _safe_bpw(
                        counters["bitmap_fp8_engram_packed_bytes"],
                        counters["bitmap_fp8_engram_params"],
                    ),
                    "compression_ratio": _safe_ratio(
                        counters["bitmap_fp8_engram_original_bytes"],
                        counters["bitmap_fp8_engram_packed_bytes"],
                    ),
                },
                "bitmap_bf16_v2": {
                    "layers": bitmap_bf16_gpu_count + bitmap_bf16_engram_count,
                    "params": total_bitmap_bf16_params,
                    "original_bytes": total_bitmap_bf16_orig,
                    "packed_bytes": total_bitmap_bf16_packed,
                    "effective_bpw": _safe_bpw(total_bitmap_bf16_packed, total_bitmap_bf16_params),
                    "compression_ratio": _safe_ratio(
                        total_bitmap_bf16_orig, total_bitmap_bf16_packed
                    ),
                },
                "escape_int7_v2": {
                    "layers": 0,
                    "params": 0,
                    "original_bytes": 0,
                    "packed_bytes": 0,
                    "effective_bpw": 0.0,
                    "compression_ratio": 0.0,
                },
                "passthrough": {
                    "tensors": len(passthrough_entries_records),
                    "gpu_resident_bytes": counters["passthrough_gpu_resident_bytes"],
                    "host_offload_engram_bytes": counters["passthrough_engram_bytes"],
                },
            },
        },
        "qat_mxfp4_layers": qat_mxfp4_layers,
        "bitmap_fp8_layers": bitmap_fp8_layers,
        "bitmap_bf16_layers": bitmap_bf16_layers,
        "host_offload_engram_layers": host_offload_engram_layers,
        "passthrough_entries": passthrough_entries_records,
    }
    _atomic_write_json(dst_path / "pack_manifest.json", manifest)
    return manifest


__all__ = [
    "DEEPSEEK_V41_LOSSLESS_RECIPE",
    "DEFAULT_ENGRAM_CHUNK_ROWS",
    "DeepSeekV41Plan",
    "DeepSeekV41WorkUnit",
    "classify_deepseek_v41_entries",
    "is_deepseek_v41_hybrid_checkpoint",
    "pack_deepseek_v41_checkpoint",
    "unpack_deepseek_v41_bf16_v2",
    "unpack_deepseek_v41_mxfp4_v2",
    "unpack_deepseek_v41_mxfp8",
]
