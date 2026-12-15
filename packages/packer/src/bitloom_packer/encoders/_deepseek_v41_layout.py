"""DeepSeek-V4.1 hybrid checkpoint layout classification, tensor routing, and codec helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.bitmap_fp8 import BitmapFp8BlockPack
from bitloom_core.format_v2 import (
    BITMAP_V2_TOTAL_DICT_SIZE,
    BitmapBf16V2BlockPack,
    HierarchicalOffsets,
    QatMxfp4V2MatrixPack,
)
from bitloom_core.mxfp4 import MXFP4_GROUP_SIZE
from bitloom_core.schema import (
    FORMAT_VERSION_V2,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_GROUP_SCALES,
    TENSOR_SUFFIX_L2_EXP_INDICES,
    TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_L3_ESCAPE_EXPS,
    TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALES,
)

from bitloom_packer.encoders.bitmap_bf16 import (
    encode_bitmap_bf16,
    unpack_bitmap_bf16_v2_numpy,
)
from bitloom_packer.encoders.bitmap_fp8 import (
    encode_bitmap_fp8,
    unpack_bitmap_fp8_codes_numpy,
)
from bitloom_packer.encoders.qat_mxfp4 import (
    transcode_qat_mxfp4,
    unpack_qat_mxfp4_v2_numpy,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
    load_safetensor_raw_slice,
)

DEEPSEEK_V41_LOSSLESS_RECIPE = "deepseek-v41-lossless"
DEFAULT_ENGRAM_CHUNK_ROWS = 2_000_000
_RESUME_DIR_NAME = ".bitloom_resume"
_RESUME_STATE_FILENAME = "state.json"
_RESUME_SCHEMA_VERSION = 1

_LAYER_ID_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

_MXFP4_WEIGHT_DTYPES: frozenset[str] = frozenset({"I8", "U8", "U32"})
_MXFP4_SCALE_DTYPES: frozenset[str] = frozenset({"F8_E8M0", "U8"})
_MXFP8_SCALE_DTYPES: frozenset[str] = frozenset({"F8_E8M0", "U8", "F32", "BF16", "F16"})

_SCALE_SUFFIXES_FOR_DOT_WEIGHT: tuple[str, ...] = (
    ".scale",
    ".weight_scale_inv",
    ".weight_scale",
    ".ue8m0_scales",
    ".scales",
)
_SCALE_SUFFIXES_FOR_BARE: tuple[str, ...] = (
    "_scale",
    "_scale_inv",
    "_scales",
    ".scale",
    ".weight_scale_inv",
    ".weight_scale",
    ".ue8m0_scales",
)


@dataclass(frozen=True)
class DeepSeekV41WorkUnit:
    """Single streaming packing unit (weight + optional paired scale) for DeepSeek-V4.1."""

    unit_id: str
    # Supported kinds: qat_mxfp4, bitmap_fp8_{gpu,engram}, bitmap_bf16[_engram],
    # passthrough_{gpu,engram}.
    kind: str
    prefix: str
    weight_entry: SafetensorEntry
    scale_entry: SafetensorEntry | None = None
    is_engram: bool = False
    is_3d_batched: bool = False
    role: str = ""


@dataclass(frozen=True)
class DeepSeekV41Plan:
    """Deterministic streaming execution plan partitioned into GPU-resident and Host Engram."""

    gpu_units: tuple[DeepSeekV41WorkUnit, ...]
    engram_units: tuple[DeepSeekV41WorkUnit, ...]
    engram_layer_ids: tuple[int, ...]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:10]}.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _entry_nbytes(entry: SafetensorEntry) -> int:
    return int(entry.data_offsets[1] - entry.data_offsets[0])


def _strip_weight_suffix(name: str) -> str:
    return name[: -len(".weight")] if name.endswith(".weight") else name


def _find_paired_scale(
    weight_entry: SafetensorEntry,
    by_name: Mapping[str, SafetensorEntry],
    consumed: set[str],
) -> SafetensorEntry | None:
    name = weight_entry.name
    if name.endswith(".weight"):
        base = name[: -len(".weight")]
        candidates = [f"{base}{suf}" for suf in _SCALE_SUFFIXES_FOR_DOT_WEIGHT]
    else:
        candidates = [f"{name}{suf}" for suf in _SCALE_SUFFIXES_FOR_BARE]
    for cand in candidates:
        if cand != name and cand not in consumed and cand in by_name:
            return by_name[cand]
    return None


def _is_valid_mxfp4_pair(w_entry: SafetensorEntry, s_entry: SafetensorEntry) -> bool:
    if w_entry.dtype not in _MXFP4_WEIGHT_DTYPES:
        return False
    if s_entry.dtype not in _MXFP4_SCALE_DTYPES:
        return False
    if len(w_entry.shape) not in (2, 3) or len(s_entry.shape) != len(w_entry.shape):
        return False
    if w_entry.shape[:-1] != s_entry.shape[:-1]:
        return False
    groups = int(s_entry.shape[-1])
    if groups <= 0:
        return False
    cols = groups * MXFP4_GROUP_SIZE
    w_last = int(w_entry.shape[-1])
    if w_entry.dtype in ("I8", "U8"):
        return w_last in (cols // 2, cols)
    if w_entry.dtype == "U32":
        return w_last == cols // 8
    return False


def _is_valid_mxfp8_scale(w_entry: SafetensorEntry, s_entry: SafetensorEntry) -> bool:
    if s_entry.dtype not in _MXFP8_SCALE_DTYPES:
        return False
    if len(w_entry.shape) != 2 or len(s_entry.shape) != 2:
        return False
    rows, cols = int(w_entry.shape[0]), int(w_entry.shape[1])
    s_rows, s_cols = int(s_entry.shape[0]), int(s_entry.shape[1])
    if s_rows <= 0 or s_cols <= 0 or rows <= 0 or cols <= 0:
        return False
    row_ok = (rows % s_rows == 0) or s_rows in (
        rows,
        (rows + 31) // 32,
        (rows + 127) // 128,
    )
    col_ok = (cols % s_cols == 0) or s_cols in (
        cols,
        (cols + 31) // 32,
        (cols + 127) // 128,
    )
    return row_ok and col_ok


def _is_engram_table_tensor(name: str) -> bool:
    low = name.lower()
    if "ngram_embedding" in low or "engram_embed" in low or "engram_table" in low:
        return True
    if ".engram.embed." in low or low.startswith("engram.embed."):
        return True
    if ".engram.table." in low or low.startswith("engram.table."):
        return True
    if ".engram." in low or low.startswith("engram."):
        # Exclude linear projection / norm control weights inside Engram blocks.
        if any(
            tok in low
            for tok in (".wkv", ".proj", ".linear", ".gate", ".q_weight", ".k_weight", "norm")
        ):
            return False
        if low.endswith((".engram.weight", ".engram.scale", ".engram.weight_scale_inv")):
            return True
    return False


def _is_v41_throat_or_draft_or_vision(name: str) -> str | None:
    low = name.lower()
    if low in (
        "embed.weight",
        "model.embed.weight",
        "embed_tokens.weight",
        "model.embed_tokens.weight",
    ) or low.endswith((".embed_tokens.weight", ".tok_embeddings.weight")):
        return "embed"
    if low in (
        "head.weight",
        "lm_head.weight",
        "model.head.weight",
        "model.lm_head.weight",
    ) or low.endswith((".lm_head.weight",)):
        return "lm_head"
    if "dspark" in low or low.startswith(("mtp.", "model.mtp.")) or ".mtp." in low:
        return "draft_head"
    if (
        low.startswith(
            ("vision.", "model.vision.", "visual.", "model.visual.", "aligner.", "model.aligner.")
        )
        or ".vision." in low
        or ".visual." in low
        or ".aligner." in low
    ):
        return "vision"
    return None


def _is_v41_control_plane(name: str, skip_patterns: Sequence[str] = ()) -> bool:
    low = name.lower()
    # Hyper-connection, attention sink, biases, norms, multimodal special tokens.
    if (
        ".hc_" in low
        or low.startswith("hc_")
        or "hyper_connection" in low
        or "attn_sink" in low
        or low.endswith((".bias", ".bias_vl"))
        or "e_score_correction_bias" in low
        or "norm" in low
        or "layernorm" in low
        or "rmsnorm" in low
        or any(
            tok in low
            for tok in (
                "image_start",
                "image_end",
                "image_newline",
                "tie2eid",
                "tid2eid",
                ".ape",
                "confidence",
            )
        )
    ):
        return True
    # Router / MoE gate / shared_expert_gate.
    if (
        "router" in low
        or ".ffn.gate." in low
        or ".mlp.gate." in low
        or ".shared_expert_gate." in low
        or low.endswith((".gate.weight", ".gate.wg.weight"))
    ):
        return True
    # Small attention compressor & non-FP8 indexer weights (FP8 indexer.wq_b is already claimed).
    if ".compressor." in low or ".indexer." in low:
        return True
    # Engram norm/gate scalars.
    if ".engram.q_weight" in low or ".engram.k_weight" in low:
        return True
    for pat in skip_patterns:
        pat_low = str(pat).strip().lower()
        if pat_low and pat_low in low:
            return True
    return False


def is_deepseek_v41_hybrid_checkpoint(
    model_dir: str | Path,
    hf_config: Mapping[str, Any] | None = None,
    entries: Sequence[SafetensorEntry] | None = None,
) -> bool:
    """Detect whether a checkpoint is a native hybrid DeepSeek-V4.1 (MXFP4/MXFP8/BF16) model.

    Returns ``True`` when either:
    1. ``config.json`` declares ``DeepseekV41ForCausalLM`` / ``model_type == "deepseek_v41"``
       together with native FP4/FP8/UE8M0 quantization config or native FP8/UE8M0/MXFP4 tensors; or
    2. The checkpoint carries native ``F8_E8M0`` scales paired with ``I8``/``U8`` MXFP4 experts
       or ``F8_E4M3`` MXFP8 weights (or ``quantization_config.expert_dtype == "fp4"`` /
       ``scale_fmt == "ue8m0"``).
    """
    cfg = hf_config
    src_path = Path(model_dir)
    if cfg is None and src_path.is_dir() and (src_path / "config.json").is_file():
        cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))

    is_v41_arch = False
    has_hybrid_qcfg = False
    if isinstance(cfg, Mapping):
        archs = cfg.get("architectures") or ()
        if isinstance(archs, (list, tuple)):
            is_v41_arch = any("deepseekv41" in str(a).lower() for a in archs)
        if str(cfg.get("model_type", "")).lower() in ("deepseek_v41", "deepseek_v41_text"):
            is_v41_arch = True
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            scale_fmt = str(qcfg.get("scale_fmt", "")).lower()
            expert_dtype = str(qcfg.get("expert_dtype", "")).lower()
            qmethod = str(qcfg.get("quant_method", "")).lower()
            if expert_dtype == "fp4" or scale_fmt == "ue8m0":
                has_hybrid_qcfg = True
            elif is_v41_arch and qmethod in ("fp8", "mxfp4", "mxfp8"):
                has_hybrid_qcfg = True

    if is_v41_arch and has_hybrid_qcfg:
        return True

    ent_list = list(entries) if entries is not None else list(iter_safetensors_entries(src_path))
    has_e8m0 = any(e.dtype == "F8_E8M0" for e in ent_list)
    has_fp8 = any(e.dtype == "F8_E4M3" for e in ent_list)
    if has_e8m0:
        return True
    if has_hybrid_qcfg and has_fp8:
        return True

    # Also detect HF-normalized MXFP4 (U8/I8 + U8 scale) or MXFP8 on explicit DeepseekV41 arch.
    if is_v41_arch:
        if has_fp8:
            return True
        by_name = {e.name: e for e in ent_list}
        consumed: set[str] = set()
        for e in ent_list:
            if e.dtype in _MXFP4_WEIGHT_DTYPES:
                sc = _find_paired_scale(e, by_name, consumed)
                if sc is not None and _is_valid_mxfp4_pair(e, sc):
                    return True
    return False


def _extract_engram_layer_ids(
    hf_config: Mapping[str, Any] | None,
    engram_units: Sequence[DeepSeekV41WorkUnit],
) -> tuple[int, ...]:
    ids: set[int] = set()
    if isinstance(hf_config, Mapping):
        for container in (hf_config, hf_config.get("text_config")):
            if isinstance(container, Mapping):
                raw_ids = container.get("engram_layer_ids")
                if isinstance(raw_ids, (list, tuple)):
                    for val in raw_ids:
                        try:
                            ids.add(int(val))
                        except (TypeError, ValueError):
                            pass
    for unit in engram_units:
        m = _LAYER_ID_RE.search(unit.weight_entry.name)
        if m:
            ids.add(int(m.group(1)))
    return tuple(sorted(ids))


def classify_deepseek_v41_entries(
    entries: Sequence[SafetensorEntry],
    *,
    hf_config: Mapping[str, Any] | None = None,
    min_dim: int = 16,
    pack_embed_bitmap: bool = True,
    pack_vision_bitmap: bool = True,
    skip_patterns: Sequence[str] = (),
) -> DeepSeekV41Plan:
    """Classify all checkpoint entries into zero-ULP streaming units without loading payloads."""
    # Sort by (shard_path, data_offsets[0], name) so disk reads are purely sequential.
    ordered = sorted(entries, key=lambda e: (str(e.shard_path), e.data_offsets[0], e.name))
    by_name: dict[str, SafetensorEntry] = {e.name: e for e in ordered}
    consumed: set[str] = set()

    gpu_units: list[DeepSeekV41WorkUnit] = []
    engram_units: list[DeepSeekV41WorkUnit] = []

    # Pass 1: Claim all MXFP4 weight+scale pairs (never double-quantize <=4-bit).
    for entry in ordered:
        if entry.name in consumed:
            continue
        if entry.dtype not in _MXFP4_WEIGHT_DTYPES:
            continue
        scale_entry = _find_paired_scale(entry, by_name, consumed)
        if scale_entry is None or not _is_valid_mxfp4_pair(entry, scale_entry):
            continue
        consumed.add(entry.name)
        consumed.add(scale_entry.name)
        prefix = _strip_weight_suffix(entry.name)
        is_3d = len(entry.shape) == 3
        gpu_units.append(
            DeepSeekV41WorkUnit(
                unit_id=f"qat_mxfp4::{entry.name}",
                kind="qat_mxfp4",
                prefix=prefix,
                weight_entry=entry,
                scale_entry=scale_entry,
                is_engram=False,
                is_3d_batched=is_3d,
                role="routed_experts_3d" if is_3d else "routed_experts_2d",
            )
        )

    # Pass 2: Claim all MXFP8 (F8_E4M3 + optional native scale) 2D tensors.
    for entry in ordered:
        if entry.name in consumed:
            continue
        if entry.dtype != "F8_E4M3" or len(entry.shape) != 2:
            continue
        scale_entry = _find_paired_scale(entry, by_name, consumed)
        if scale_entry is not None and not _is_valid_mxfp8_scale(entry, scale_entry):
            scale_entry = None
        consumed.add(entry.name)
        if scale_entry is not None:
            consumed.add(scale_entry.name)
        prefix = _strip_weight_suffix(entry.name)
        is_engram = _is_engram_table_tensor(entry.name)
        unit = DeepSeekV41WorkUnit(
            unit_id=f"bitmap_fp8::{entry.name}",
            kind="bitmap_fp8_engram" if is_engram else "bitmap_fp8_gpu",
            prefix=prefix,
            weight_entry=entry,
            scale_entry=scale_entry,
            is_engram=is_engram,
            role="engram_table" if is_engram else _infer_mxfp8_role(entry.name),
        )
        if is_engram:
            engram_units.append(unit)
        else:
            gpu_units.append(unit)

    # Pass 3: Classify remaining entries (BF16 throat/draft/vision/linear -> bitmap_bf16 v2;
    # control plane & non-eligible -> zero-copy passthrough).
    for entry in ordered:
        if entry.name in consumed:
            continue
        consumed.add(entry.name)
        is_engram = _is_engram_table_tensor(entry.name)
        prefix = _strip_weight_suffix(entry.name)

        if is_engram:
            if entry.dtype == "BF16" and len(entry.shape) == 2 and min(entry.shape) >= min_dim:
                engram_units.append(
                    DeepSeekV41WorkUnit(
                        unit_id=f"bitmap_bf16_engram::{entry.name}",
                        kind="bitmap_bf16_engram",
                        prefix=prefix,
                        weight_entry=entry,
                        is_engram=True,
                        role="engram_table_bf16",
                    )
                )
            else:
                engram_units.append(
                    DeepSeekV41WorkUnit(
                        unit_id=f"passthrough_engram::{entry.name}",
                        kind="passthrough_engram",
                        prefix=prefix,
                        weight_entry=entry,
                        is_engram=True,
                        role="engram_passthrough",
                    )
                )
            continue

        if _is_v41_control_plane(entry.name, skip_patterns):
            gpu_units.append(
                DeepSeekV41WorkUnit(
                    unit_id=f"passthrough_gpu::{entry.name}",
                    kind="passthrough_gpu",
                    prefix=prefix,
                    weight_entry=entry,
                    role="control_plane",
                )
            )
            continue

        throat_role = _is_v41_throat_or_draft_or_vision(entry.name)
        can_bitmap_bf16 = (
            entry.dtype == "BF16"
            and len(entry.shape) == 2
            and min(entry.shape) >= min_dim
            and not (throat_role in ("embed", "lm_head") and not pack_embed_bitmap)
            and not (throat_role == "vision" and not pack_vision_bitmap)
        )
        if can_bitmap_bf16:
            gpu_units.append(
                DeepSeekV41WorkUnit(
                    unit_id=f"bitmap_bf16::{entry.name}",
                    kind="bitmap_bf16",
                    prefix=prefix,
                    weight_entry=entry,
                    role=throat_role or "bf16_linear",
                )
            )
        else:
            gpu_units.append(
                DeepSeekV41WorkUnit(
                    unit_id=f"passthrough_gpu::{entry.name}",
                    kind="passthrough_gpu",
                    prefix=prefix,
                    weight_entry=entry,
                    role=throat_role or "passthrough",
                )
            )

    # Re-sort GPU units by (shard_path, data_offsets[0], unit_id) for sequential streaming reads.
    gpu_units.sort(
        key=lambda u: (str(u.weight_entry.shard_path), u.weight_entry.data_offsets[0], u.unit_id)
    )
    engram_units.sort(
        key=lambda u: (str(u.weight_entry.shard_path), u.weight_entry.data_offsets[0], u.unit_id)
    )

    engram_layer_ids = _extract_engram_layer_ids(hf_config, engram_units)
    return DeepSeekV41Plan(
        gpu_units=tuple(gpu_units),
        engram_units=tuple(engram_units),
        engram_layer_ids=engram_layer_ids,
    )


def _infer_mxfp8_role(name: str) -> str:
    low = name.lower()
    if "shared_expert" in low:
        return "shared_experts"
    if ".indexer." in low:
        return "indexer_fp8"
    if ".engram." in low:
        return "engram_proj"
    if ".attn." in low or ".self_attn." in low:
        return "mla_attn"
    if "dspark" in low or ".mtp." in low or low.startswith("mtp."):
        return "draft_head_fp8"
    return "mxfp8_linear"


def _compute_resume_fingerprint(
    src_path: Path,
    entries: Sequence[SafetensorEntry],
    *,
    k_group: int,
    min_dim: int,
    pack_embed_bitmap: bool,
    pack_vision_bitmap: bool,
    skip_patterns: Sequence[str],
    engram_chunk_rows: int,
    max_shard_bytes: int,
) -> str:
    h = hashlib.sha256()
    header_obj = {
        "src": str(src_path.resolve()),
        "k_group": int(k_group),
        "min_dim": int(min_dim),
        "pack_embed_bitmap": bool(pack_embed_bitmap),
        "pack_vision_bitmap": bool(pack_vision_bitmap),
        "skip_patterns": [str(p) for p in skip_patterns],
        "engram_chunk_rows": int(engram_chunk_rows),
        "max_shard_bytes": int(max_shard_bytes),
        "entries": [
            [e.name, e.dtype, list(e.shape), _entry_nbytes(e)]
            for e in sorted(entries, key=lambda x: x.name)
        ],
    }
    h.update(json.dumps(header_obj, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _load_mxfp4_slice_arrays(
    w_entry: SafetensorEntry,
    s_entry: SafetensorEntry,
    *,
    expert_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read raw MXFP4 weight + UE8M0 scale bytes directly (zero float32 expansion)."""
    if expert_idx is None:
        w_raw = load_safetensor_raw_bytes(w_entry)
        s_raw = load_safetensor_raw_bytes(s_entry)
        w_shape = w_entry.shape
        s_shape = s_entry.shape
    else:
        w_shape = w_entry.shape[1:]
        s_shape = s_entry.shape[1:]
        w_itemsize = 4 if w_entry.dtype == "U32" else 1
        w_exp_bytes = math.prod(w_shape) * w_itemsize
        s_exp_bytes = math.prod(s_shape)
        w_raw = load_safetensor_raw_slice(w_entry, expert_idx * w_exp_bytes, w_exp_bytes)
        s_raw = load_safetensor_raw_slice(s_entry, expert_idx * s_exp_bytes, s_exp_bytes)

    if w_entry.dtype == "U32":
        w_arr = np.frombuffer(w_raw, dtype="<u4").astype(np.uint32, copy=False).reshape(w_shape)
    else:
        # Both I8 (DeepSeek native) and U8 carry identical raw E2M1 nibble pairs.
        w_arr = np.frombuffer(w_raw, dtype=np.uint8).reshape(w_shape)
    s_arr = np.frombuffer(s_raw, dtype=np.uint8).reshape(s_shape)
    return w_arr, s_arr


def _encode_mxfp4_2d_unit(
    w_arr: np.ndarray,
    s_arr: np.ndarray,
    *,
    prefix: str,
    verify_zero_ulp: bool = False,
) -> tuple[dict[str, np.ndarray], int, int, int, float]:
    """Transcode one 2D MXFP4 matrix into Format v2 tensors (0-ULP)."""
    encoded = transcode_qat_mxfp4(w_arr, s_arr, format_version=FORMAT_VERSION_V2)
    if verify_zero_ulp:
        assert encoded.v2_pack is not None
        dec_nibs, dec_sc = unpack_qat_mxfp4_v2_numpy(encoded.v2_pack)
        if not np.array_equal(dec_sc, s_arr):
            raise RuntimeError(f"0-ULP verification failed on UE8M0 scales for {prefix!r}")
        if w_arr.dtype == np.uint8 and w_arr.shape[1] == encoded.cols // 2:
            repacked = (dec_nibs[:, 0::2] | (dec_nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
            if not np.array_equal(repacked, w_arr):
                raise RuntimeError(f"0-ULP verification failed on E2M1 bytes for {prefix!r}")
        elif w_arr.dtype == np.uint32:
            repacked_u32 = np.ascontiguousarray(
                (dec_nibs[:, 0::2] | (dec_nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
            ).view("<u4")
            if not np.array_equal(repacked_u32, w_arr):
                raise RuntimeError(f"0-ULP verification failed on U32 qweight for {prefix!r}")

    tensors = encoded.to_tensors(prefix=prefix)
    packed_bytes = sum(int(arr.nbytes) for arr in tensors.values())
    return tensors, encoded.rows, encoded.cols, packed_bytes, float(encoded.effective_bpw)


def _native_scale_key_for_fp8(prefix: str, scale_dtype: str) -> str:
    if scale_dtype in ("F8_E8M0", "U8"):
        return f"{prefix}.{TENSOR_SUFFIX_UE8M0_SCALES}"
    return f"{prefix}.weight_scale_inv"


def _encode_mxfp8_block(
    fp8_u8: np.ndarray,
    *,
    prefix: str,
    has_external_scale: bool,
    k_group: int,
    device: str,
    verify_zero_ulp: bool = False,
) -> tuple[dict[str, np.ndarray], frozenset[str], int, float, float]:
    """Encode a 2D raw ``uint8`` FP8 E4M3 block into ``bitmap_fp8`` (0-ULP on all 256 codes)."""
    cols = int(fp8_u8.shape[1])
    per_row_dict = cols >= 64
    encoded = encode_bitmap_fp8(
        fp8_u8,
        group_scales=None,
        group_size=max(1, cols),
        k_group=k_group,
        per_row_dict=per_row_dict,
        device=device,
    )
    if verify_zero_ulp:
        dec_u8, _ = unpack_bitmap_fp8_codes_numpy(encoded.pack)
        if not np.array_equal(dec_u8, fp8_u8):
            raise RuntimeError(f"0-ULP verification failed on bitmap_fp8 codes for {prefix!r}")

    tensors = encoded.to_tensors(prefix=prefix)
    bf16_keys = encoded.bf16_tensor_keys(prefix=prefix)
    if has_external_scale:
        # Native MXFP8 scale (UE8M0 or weight_scale_inv) is stored bit-exact; drop dummy unit scale.
        gs_key = f"{prefix}.{TENSOR_SUFFIX_GROUP_SCALES}"
        tensors.pop(gs_key, None)
        bf16_keys = frozenset(k for k in bf16_keys if k != gs_key)

    packed_bytes = 0
    for k, arr in tensors.items():
        packed_bytes += int(arr.size) * 2 if k in bf16_keys else int(arr.nbytes)
    return (
        tensors,
        bf16_keys,
        packed_bytes,
        float(encoded.top3_coverage),
        float(encoded.escape_rate),
    )


def _encode_bf16_block(
    bf16_u16: np.ndarray,
    *,
    prefix: str,
    k_group: int,
    verify_zero_ulp: bool = False,
) -> tuple[dict[str, np.ndarray], int, float, float, float]:
    """Encode raw ``uint16`` BF16 matrix into ``bitmap_bf16`` Format v2 (0-ULP)."""
    encoded = encode_bitmap_bf16(
        bf16_u16,
        k_group=k_group,
        format_version=FORMAT_VERSION_V2,
    )
    if verify_zero_ulp:
        assert isinstance(encoded.pack, BitmapBf16V2BlockPack)
        dec_u16 = unpack_bitmap_bf16_v2_numpy(encoded.pack)
        if not np.array_equal(dec_u16, bf16_u16):
            raise RuntimeError(f"0-ULP verification failed on bitmap_bf16_v2 for {prefix!r}")

    tensors = encoded.to_tensors(prefix=prefix)
    packed_bytes = sum(int(arr.nbytes) for arr in tensors.values())
    return (
        tensors,
        packed_bytes,
        float(encoded.top3_coverage),
        float(encoded.escape_rate),
        float(encoded.effective_bpw),
    )


def _safe_ratio(num: int, den: int) -> float:
    return round(float(num) / float(den), 4) if den > 0 else 0.0


def _safe_bpw(packed_bytes: int, params: int) -> float:
    return round((float(packed_bytes) * 8.0) / float(params), 4) if params > 0 else 0.0


def _can_row_chunk_scale(rows: int, scale_entry: SafetensorEntry | None) -> tuple[bool, int]:
    """Return ``(can_chunk, row_block_size)`` for streaming row-chunked Engram scales."""
    if scale_entry is None:
        return True, 1
    if len(scale_entry.shape) != 2:
        return False, 1
    s_rows = int(scale_entry.shape[0])
    if s_rows == rows:
        return True, 1
    if s_rows > 0 and rows % s_rows == 0:
        return True, rows // s_rows
    return False, 1


def unpack_deepseek_v41_mxfp4_v2(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
    *,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact ``(e2m1_packed_u8 [N, K//2], ue8m0_scales_u8 [N, K//32])`` (0-ULP)."""
    p = f"{prefix}." if prefix else ""
    qw = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_QWEIGHT}"], dtype="<u4")
    sdict = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_DICT}"], dtype=np.uint8)
    sidx = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_INDICES}"], dtype=np.uint8)
    sesc = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES}"], dtype=np.uint8)
    soff = np.ascontiguousarray(
        tensors[f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS}"], dtype=np.uint32
    )
    pack = QatMxfp4V2MatrixPack(
        rows=int(rows),
        cols=int(cols),
        qweight=qw.tobytes(),
        ue8m0_scale_dict=sdict.tobytes(),
        ue8m0_scale_indices=sidx.tobytes(),
        ue8m0_scale_escapes=sesc.tobytes(),
        ue8m0_scale_escape_offsets=tuple(int(x) for x in soff.tolist()),
    )
    nibbles, scales_u8 = unpack_qat_mxfp4_v2_numpy(pack)
    packed_u8 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return np.ascontiguousarray(packed_u8), np.ascontiguousarray(scales_u8)


def unpack_deepseek_v41_mxfp8(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
    *,
    rows: int,
    cols: int,
    k_group: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reconstruct exact ``(fp8_u8 [N, K], native_scale_or_None)`` from ``bitmap_fp8`` (0-ULP)."""
    p = f"{prefix}." if prefix else ""
    sm = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_SIGN_MANT}"], dtype=np.uint8)
    bm = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_BITMAP}"], dtype="<u4")
    ed = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_DICT}"], dtype=np.uint8)
    ee = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}"], dtype=np.uint8)
    bo = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}"], dtype=np.uint32)
    per_row_dict = ed.ndim == 2

    gs_key = f"{p}{TENSOR_SUFFIX_GROUP_SCALES}"
    ue_key = f"{p}{TENSOR_SUFFIX_UE8M0_SCALES}"
    wsi_key = f"{p}weight_scale_inv"

    group_size = max(1, int(cols))
    if gs_key in tensors:
        gs_arr = np.asarray(tensors[gs_key])
        num_sg = int(gs_arr.shape[1]) if gs_arr.ndim == 2 and gs_arr.shape[1] > 0 else 1
        group_size = max(1, (int(cols) + num_sg - 1) // num_sg)
        if gs_arr.dtype == np.uint16:
            gs_bytes = np.ascontiguousarray(gs_arr, dtype="<u2").tobytes()
        else:
            gs_bytes = b"\x80\x3f" * (int(rows) * num_sg)
    else:
        gs_bytes = b"\x80\x3f" * int(rows)

    pack = BitmapFp8BlockPack(
        rows=int(rows),
        cols=int(cols),
        k_group=int(k_group),
        group_size=group_size,
        per_row_dict=per_row_dict,
        sign_mant=sm.tobytes(),
        exp_bitmap=bm.tobytes(),
        exp_dict=ed.tobytes(),
        escape_exps=ee.tobytes(),
        block_escape_offsets=tuple(int(x) for x in bo.tolist()),
        group_scales=gs_bytes,
    )
    fp8_u8, _ = unpack_bitmap_fp8_codes_numpy(pack)
    native_scale: np.ndarray | None = None
    if ue_key in tensors:
        native_scale = np.ascontiguousarray(tensors[ue_key])
    elif wsi_key in tensors:
        native_scale = np.ascontiguousarray(tensors[wsi_key])
    return np.ascontiguousarray(fp8_u8, dtype=np.uint8), native_scale


def unpack_deepseek_v41_bf16_v2(
    tensors: Mapping[str, np.ndarray],
    prefix: str,
    *,
    rows: int,
    cols: int,
    k_group: int = 256,
) -> np.ndarray:
    """Reconstruct exact raw ``uint16 [N, K]`` BF16 bits from ``bitmap_bf16`` v2 (0-ULP)."""
    p = f"{prefix}." if prefix else ""
    sm = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_SIGN_MANT}"], dtype=np.uint8)
    bm = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_BITMAP}"], dtype="<u4")
    ed = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_EXP_DICT}"], dtype=np.uint8)
    l2_idx = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_L2_EXP_INDICES}"], dtype=np.uint8)
    l2_pb = np.ascontiguousarray(
        tensors[f"{p}{TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES}"], dtype=np.uint32
    )
    l2_loc = np.ascontiguousarray(
        tensors[f"{p}{TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16}"], dtype=np.uint16
    )
    l3_exp = np.ascontiguousarray(tensors[f"{p}{TENSOR_SUFFIX_L3_ESCAPE_EXPS}"], dtype=np.uint8)
    l3_pb = np.ascontiguousarray(
        tensors[f"{p}{TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES}"], dtype=np.uint32
    )
    l3_loc = np.ascontiguousarray(
        tensors[f"{p}{TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16}"], dtype=np.uint16
    )

    per_row_dict = ed.ndim == 2 and ed.shape == (int(rows), BITMAP_V2_TOTAL_DICT_SIZE)
    num_kb = ((int(cols) + int(k_group) - 1) // int(k_group)) if (rows > 0 and cols > 0) else 0
    num_blocks = int(rows) * num_kb
    l2_offsets = HierarchicalOffsets(
        num_blocks=num_blocks,
        page_bases=tuple(int(x) for x in l2_pb.tolist()),
        local_offsets=tuple(int(x) for x in l2_loc.tolist()),
    )
    l3_offsets = HierarchicalOffsets(
        num_blocks=num_blocks,
        page_bases=tuple(int(x) for x in l3_pb.tolist()),
        local_offsets=tuple(int(x) for x in l3_loc.tolist()),
    )
    pack = BitmapBf16V2BlockPack(
        rows=int(rows),
        cols=int(cols),
        k_group=int(k_group),
        per_row_dict=per_row_dict,
        sign_mant=sm.tobytes(),
        exp_bitmap=bm.tobytes(),
        exp_dict=ed.tobytes(),
        l2_exp_indices=l2_idx.tobytes(),
        l2_offsets=l2_offsets,
        l3_escape_exps=l3_exp.tobytes(),
        l3_offsets=l3_offsets,
    )
    return unpack_bitmap_bf16_v2_numpy(pack)
