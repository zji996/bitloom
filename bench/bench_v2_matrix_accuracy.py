#!/usr/bin/env python3
"""Unified 3-model x 3-format offline accuracy evaluator for BitLoom Format v2.

Supports `{gemma4-26b, qwen4-35b, qwen35-4b} x {bf16, nvfp4, bitloom-v2}` under a single
deterministic contract:
  - Fixed multi-domain corpus (`eval/corpora/builtin_multi_domain.json`, `max_seq_len=1024`,
    zero random truncation, zero vocabulary sampling).
  - Single-layer streaming GPU forward (`< 4.5 GiB` peak VRAM) with cross-format reusable
    BF16 teacher final-hidden cache (`--teacher-cache`).
  - Strict Format v2 (`format_version == "0.2"`) guard (`--require-format-v2`) verifying
    `.offset_page_bases` / `.offset_local_u16` and rejecting legacy v1 `.block_escape_offsets`
    on lossy backbone layers, dispatching through `escape_int7_v2_gemm` and v2 3D MoE loaders.
  - Dual NVFP4 layout dequantization: `compressed-tensors` (divisor `1/gs`) vs `modelopt`
    (multiplier `weight_scale_2`), reporting both `w4a16` and `w4a4` activation tracks.
  - On-demand row-sliced Qwen4 Layer-1 PLE lookup across 128 shards (`< 320 MiB`), supporting
    both native BF16 and `F8_E4M3` dequantization.
  - Complete physical byte ledger (`disk_gb`/`gib`, `gpu_resident_gib`, `host_offload_ple_gib`,
    `effective_packed_bpw`, `backbone_lossy_bpw`, `dense_weighted_sqnr_db`) + provenance SHA-256.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
from collections import UserDict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
    TENSOR_SUFFIX_LUT4_SEL,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    decode_bf16_bytes,
    decode_fp8_e4m3_bytes,
    decode_safetensor_bytes,
    iter_safetensors_entries,
)

DEFAULT_CORPUS_JSON = "eval/corpora/builtin_multi_domain.json"
_GIB = float(1024**3)
_GB = float(10**9)

_E2M1_LUT_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "gemma4-26b": {
        "chart_model_id": "gemma-4-26b-a4b",
        "label": "Gemma 4 26B-A4B-it",
        "moe_activation": "gelu_tanh",
        "is_moe": True,
        "has_ple": False,
        "embed_scale_sqrt_hidden": True,
    },
    "qwen4-35b": {
        "chart_model_id": "qwen4-35b-a3b",
        "label": "Qwen4-35B-A3B",
        "moe_activation": "silu",
        "is_moe": True,
        "has_ple": True,
        "embed_scale_sqrt_hidden": False,
    },
    "qwen35-4b": {
        "chart_model_id": "qwen3.5-4b",
        "label": "Qwen3.5-4B",
        "moe_activation": "silu",
        "is_moe": False,
        "has_ple": False,
        "embed_scale_sqrt_hidden": False,
    },
    "sensenova-loop-9b": {
        "chart_model_id": "sensenova-loop-9b",
        "label": "SenseNova-Loop-9B",
        "moe_activation": "silu",
        "is_moe": False,
        "has_ple": False,
        "embed_scale_sqrt_hidden": False,
    },
}

_KEEP_FP32_PARAM_SUBMODULES: tuple[str, ...] = ("mhc_attn", "mhc_ffn")


def _should_keep_fp32_param(rel_key: str) -> bool:
    """Return True if a decoder-layer parameter must remain FP32 (e.g. mHC routers)."""
    return any(part in _KEEP_FP32_PARAM_SUBMODULES for part in rel_key.split("."))


FORMAT_TO_CHART_ID: dict[str, str] = {
    "bf16": "bf16",
    "nvfp4": "nvfp4",
    "bitloom-v2": "bitloom_v2",
    "bitloom-v3": "bitloom_v3",
}


class FormatVersionGuardError(ValueError):
    """Raised when a checkpoint fails strict Format v2 (`0.2`) verification."""


VALID_EVAL_MODES: tuple[str, ...] = ("auto", "raw", "chat_model_turn")
_DEFAULT_CHAT_USER_PROMPT = "Write the following technical reference passage verbatim:"
_DOMAIN_CHAT_USER_PROMPTS: dict[str, str] = {
    "python_code": "Write the following Python reference implementation verbatim:",
    "json_tool_call": "Write the following JSON tool specification verbatim:",
    "math_reasoning": "Write the following mathematical derivation verbatim:",
    "tech_zh": "请逐字写出以下技术参考段落：",
}


def resolve_eval_mode(
    eval_mode: str,
    tokenizer: Any,
    model_key: str | None = None,
) -> str:
    """Resolve `auto|raw|chat_model_turn` into a concrete scoring mode."""
    mode = str(eval_mode).strip()
    if mode not in VALID_EVAL_MODES:
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected one of {VALID_EVAL_MODES}")
    if mode in ("raw", "chat_model_turn"):
        return mode
    chat_template = getattr(tokenizer, "chat_template", None)
    has_template = isinstance(chat_template, str) and bool(chat_template.strip())
    if has_template and (
        "<|turn>" in chat_template
        or "<start_of_turn>" in chat_template
        or model_key == "gemma4-26b"
    ):
        return "chat_model_turn"
    return "raw"


def build_chat_model_turn_ids(
    tokenizer: Any,
    text: str,
    *,
    domain: str = "",
    max_length: int = 1024,
) -> tuple[list[int], int]:
    """Wrap `text` in the tokenizer's model-turn chat prompt and return `(ids, score_start_idx)`."""
    from eval.gate1_ppl_kl import encode_text_with_bos  # noqa: PLC0415

    max_len = int(max_length)
    if max_len < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")

    user_prompt = _DOMAIN_CHAT_USER_PROMPTS.get(str(domain).strip(), _DEFAULT_CHAT_USER_PROMPT)
    prefix_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    has_thought_marker = "<|channel>thought" in str(chat_template)
    if not has_thought_marker and hasattr(tokenizer, "get_vocab"):
        try:
            vocab = tokenizer.get_vocab()
            has_thought_marker = isinstance(vocab, Mapping) and (
                "<|channel>thought" in vocab or "<|channel>" in vocab
            )
        except Exception:
            has_thought_marker = False
    if prefix_text.endswith("<|turn>model\n") and has_thought_marker:
        prefix_text = f"{prefix_text}<|channel>thought\n<channel|>"

    prefix_ids = encode_text_with_bos(tokenizer, prefix_text, max_length=max_len)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int):
        while len(prefix_ids) >= 2 and prefix_ids[0] == bos_id and prefix_ids[1] == bos_id:
            prefix_ids = prefix_ids[1:]

    body_raw = tokenizer(text, add_special_tokens=False)["input_ids"]
    if body_raw and isinstance(body_raw[0], list):
        body_raw = body_raw[0]
    body_ids = [int(x) for x in body_raw]

    if body_ids and len(prefix_ids) >= max_len:
        prefix_ids = prefix_ids[: max(max_len - 1, 1)]

    score_start_idx = len(prefix_ids)
    full_ids = (prefix_ids + body_ids)[:max_len]
    return full_ids, score_start_idx


def prepare_eval_samples(
    tokenizer: Any,
    samples: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    eval_mode: str,
    model_key: str | None = None,
) -> tuple[list[list[int]], list[int], str]:
    """Tokenize samples under `eval_mode` and return `(id_lists, score_starts, mode)`."""
    from eval.gate1_ppl_kl import encode_text_with_bos  # noqa: PLC0415

    resolved_mode = resolve_eval_mode(eval_mode, tokenizer, model_key=model_key)
    id_lists: list[list[int]] = []
    score_starts: list[int] = []
    for sample in samples:
        text = str(sample["text"])
        if resolved_mode == "chat_model_turn":
            ids, start_idx = build_chat_model_turn_ids(
                tokenizer,
                text,
                domain=str(sample.get("domain", "")),
                max_length=int(max_length),
            )
        else:
            ids = encode_text_with_bos(tokenizer, text, max_length=int(max_length))
            start_idx = 1
        id_lists.append(ids)
        score_starts.append(start_idx)
    return id_lists, score_starts, resolved_mode


def validate_teacher_cache_metadata(
    cached: Mapping[str, Any],
    *,
    resolved_eval_mode: str,
    corpus_sha: str,
    score_starts: Sequence[int],
    cache_path: Path | str = "<teacher_cache>",
) -> None:
    """Fail-closed check ensuring a teacher cache matches eval_mode, corpus, and score_starts."""
    cached_eval_mode = cached.get("eval_mode")
    if cached_eval_mode != resolved_eval_mode:
        raise ValueError(
            f"Teacher cache eval_mode mismatch for {cache_path}: "
            f"cached={cached_eval_mode!r}, requested={resolved_eval_mode!r}"
        )
    cached_corpus_sha = cached.get("corpus_sha256")
    if cached_corpus_sha != corpus_sha:
        raise ValueError(
            f"Teacher cache corpus_sha256 mismatch for {cache_path}: "
            f"cached={cached_corpus_sha!r}, current={corpus_sha!r}"
        )
    cached_score_starts = cached.get("score_starts")
    expected_starts = [int(x) for x in score_starts]
    if cached_score_starts != expected_starts:
        raise ValueError(
            f"Teacher cache score_starts mismatch for {cache_path}: "
            f"cached={cached_score_starts!r}, current={expected_starts!r}"
        )


# ---------------------------------------------------------------------------
# Guard 1 & 2: Format v2 Strict Verification & SHA-256 Provenance
# ---------------------------------------------------------------------------


def validate_bitloom_v2_checkpoint(
    model_dir: Path,
    *,
    is_draft: bool = False,
) -> dict[str, Any]:
    """Strictly verify a BitLoom Format v2 (`0.2`) checkpoint before loading or serving.

    Checks:
      1. `config.json["quantization_config"]["format_version"] == "0.2"` (when present).
      2. `bitloom_config.json` has `format_version == "0.2"` (and `all_bitmap_bf16 == True`
         when `is_draft=True`).
      3. `pack_manifest.json` (when present) has `format_version == "0.2"` and
         `gold_version == "2.0"`.
      4. Safetensors headers (when backbone checkpoint) contain `.offset_page_bases` and
         `.offset_local_u16`, and contain ZERO lossy `.main_plane` prefixes with legacy v1
         `.block_escape_offsets`.
    """
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FormatVersionGuardError(f"Checkpoint directory not found: {model_dir}")

    cfg_path = model_dir / "config.json"
    bcfg_path = model_dir / "bitloom_config.json"
    manifest_path = model_dir / "pack_manifest.json"

    cfg_q_ver: str | None = None
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            cfg_q_ver = str(qcfg.get("format_version", ""))
            if cfg_q_ver != FORMAT_VERSION_V2:
                raise FormatVersionGuardError(
                    f"config.json quantization_config.format_version={cfg_q_ver!r} != '0.2' "
                    f"in {model_dir}"
                )

    if not bcfg_path.is_file():
        raise FormatVersionGuardError(f"Missing bitloom_config.json in {model_dir}")
    bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
    bcfg_ver = str(bcfg.get("format_version", ""))
    if bcfg_ver != FORMAT_VERSION_V2:
        raise FormatVersionGuardError(
            f"bitloom_config.json format_version={bcfg_ver!r} != '0.2' in {model_dir}"
        )

    bcfg_meta = bcfg.get("metadata") if isinstance(bcfg.get("metadata"), Mapping) else {}
    all_bitmap = bool(bcfg_meta.get("all_bitmap_bf16", False))

    gold_ver = str(bcfg_meta.get("gold_version", "2.0"))
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_ver = str(manifest.get("format_version", ""))
        gold_ver = str(manifest.get("gold_version", ""))
        if m_ver != FORMAT_VERSION_V2:
            raise FormatVersionGuardError(
                f"pack_manifest.json format_version={m_ver!r} != '0.2' in {model_dir}"
            )
        if gold_ver != "2.0":
            raise FormatVersionGuardError(
                f"pack_manifest.json gold_version={gold_ver!r} != '2.0' in {model_dir}"
            )
        all_bitmap = bool(manifest.get("all_bitmap_bf16", all_bitmap))

    if is_draft:
        if not all_bitmap:
            raise FormatVersionGuardError(
                f"Draft checkpoint {model_dir} must have all_bitmap_bf16=True for 0-ULP parity"
            )
        return {
            "format_version": FORMAT_VERSION_V2,
            "gold_version": gold_ver,
            "all_bitmap_bf16": True,
            "is_draft": True,
        }

    entries = list(iter_safetensors_entries(model_dir))
    names = {e.name for e in entries}
    mp_suffix = f".{TENSOR_SUFFIX_MAIN_PLANE}"
    v1_suffix = f".{TENSOR_SUFFIX_BLOCK_OFFSETS}"
    pb_suffix = f".{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"
    loc_suffix = f".{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"

    lossy_prefixes = sorted(n[: -len(mp_suffix)] for n in names if n.endswith(mp_suffix))
    if not lossy_prefixes and not all_bitmap:
        raise FormatVersionGuardError(
            f"No lossy '.{TENSOR_SUFFIX_MAIN_PLANE}' tensors found in {model_dir}"
        )

    v1_offenders: list[str] = []
    missing_v2: list[str] = []
    for pref in lossy_prefixes:
        if f"{pref}{v1_suffix}" in names:
            v1_offenders.append(pref)
        if f"{pref}{pb_suffix}" not in names or f"{pref}{loc_suffix}" not in names:
            missing_v2.append(pref)

    if v1_offenders:
        raise FormatVersionGuardError(
            f"Legacy Format v1 '.{TENSOR_SUFFIX_BLOCK_OFFSETS}' found on {len(v1_offenders)} "
            f"lossy backbone prefix(es) in {model_dir} (first: {v1_offenders[0]!r})"
        )
    if missing_v2:
        raise FormatVersionGuardError(
            f"Missing Format v2 '.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}' / "
            f"'.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}' on {len(missing_v2)} prefix(es) in {model_dir} "
            f"(first: {missing_v2[0]!r})"
        )

    return {
        "format_version": FORMAT_VERSION_V2,
        "gold_version": gold_ver,
        "config_quant_format_version": cfg_q_ver,
        "all_bitmap_bf16": all_bitmap,
        "verified_lossy_prefixes": len(lossy_prefixes),
        "is_draft": False,
    }


def validate_bitloom_v3_checkpoint(
    model_dir: Path,
    *,
    is_draft: bool = False,
) -> dict[str, Any]:
    """Strictly verify a BitLoom Format v3 (`0.3`, `lut5_sel`) checkpoint before loading."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FormatVersionGuardError(f"Checkpoint directory not found: {model_dir}")

    cfg_path = model_dir / "config.json"
    bcfg_path = model_dir / "bitloom_config.json"
    manifest_path = model_dir / "pack_manifest.json"

    cfg_q_ver: str | None = None
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            cfg_q_ver = str(qcfg.get("format_version", ""))
            if cfg_q_ver != FORMAT_VERSION_V3:
                raise FormatVersionGuardError(
                    f"config.json quantization_config.format_version={cfg_q_ver!r} != '0.3' "
                    f"in {model_dir}"
                )

    if not bcfg_path.is_file():
        raise FormatVersionGuardError(f"Missing bitloom_config.json in {model_dir}")
    bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
    bcfg_ver = str(bcfg.get("format_version", ""))
    if bcfg_ver != FORMAT_VERSION_V3:
        raise FormatVersionGuardError(
            f"bitloom_config.json format_version={bcfg_ver!r} != '0.3' in {model_dir}"
        )

    bcfg_meta = bcfg.get("metadata") if isinstance(bcfg.get("metadata"), Mapping) else {}
    all_bitmap = bool(bcfg_meta.get("all_bitmap_bf16", False))
    gold_ver = str(bcfg_meta.get("gold_version", "3.0"))
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_ver = str(manifest.get("format_version", ""))
        gold_ver = str(manifest.get("gold_version", gold_ver))
        if m_ver != FORMAT_VERSION_V3:
            raise FormatVersionGuardError(
                f"pack_manifest.json format_version={m_ver!r} != '0.3' in {model_dir}"
            )
        all_bitmap = bool(manifest.get("all_bitmap_bf16", all_bitmap))

    if is_draft:
        if not all_bitmap:
            raise FormatVersionGuardError(
                f"Draft checkpoint {model_dir} must have all_bitmap_bf16=True for 0-ULP parity"
            )
        return {
            "format_version": FORMAT_VERSION_V3,
            "gold_version": gold_ver,
            "all_bitmap_bf16": True,
            "is_draft": True,
        }

    entries = list(iter_safetensors_entries(model_dir))
    names = {e.name for e in entries}
    mag_suffix = f".{TENSOR_SUFFIX_LUT5_MAG}"
    sign_suffix = f".{TENSOR_SUFFIX_LUT5_SIGN}"
    sel_suffix = f".{TENSOR_SUFFIX_LUT5_SEL}"
    rs_suffix = f".{TENSOR_SUFFIX_LUT5_ROW_SCALE}"
    lut4_nib_suffix = f".{TENSOR_SUFFIX_LUT4_NIB}"
    lut4_sel_suffix = f".{TENSOR_SUFFIX_LUT4_SEL}"
    lut4_rs_suffix = f".{TENSOR_SUFFIX_LUT4_ROW_SCALE}"

    lut5_prefixes = sorted(n[: -len(mag_suffix)] for n in names if n.endswith(mag_suffix))
    lut4_prefixes = sorted(n[: -len(lut4_nib_suffix)] for n in names if n.endswith(lut4_nib_suffix))
    if not lut5_prefixes and not lut4_prefixes and not all_bitmap:
        raise FormatVersionGuardError(
            f"No Format v3 '.{TENSOR_SUFFIX_LUT5_MAG}' or '.{TENSOR_SUFFIX_LUT4_NIB}' tensors "
            f"found in {model_dir}"
        )

    missing_lut5: list[str] = []
    for pref in lut5_prefixes:
        if (
            f"{pref}{sign_suffix}" not in names
            or f"{pref}{sel_suffix}" not in names
            or f"{pref}{rs_suffix}" not in names
        ):
            missing_lut5.append(pref)
    if missing_lut5:
        raise FormatVersionGuardError(
            f"Incomplete Format v3 lut5_sel tensors on {len(missing_lut5)} prefix(es) in "
            f"{model_dir} (first: {missing_lut5[0]!r})"
        )

    missing_lut4: list[str] = []
    for pref in lut4_prefixes:
        if f"{pref}{lut4_sel_suffix}" not in names or f"{pref}{lut4_rs_suffix}" not in names:
            missing_lut4.append(pref)
    if missing_lut4:
        raise FormatVersionGuardError(
            f"Incomplete Format v3 lut4_silver tensors on {len(missing_lut4)} prefix(es) in "
            f"{model_dir} (first: {missing_lut4[0]!r})"
        )

    return {
        "format_version": FORMAT_VERSION_V3,
        "gold_version": gold_ver,
        "config_quant_format_version": cfg_q_ver,
        "all_bitmap_bf16": all_bitmap,
        "verified_lossy_prefixes": len(lut5_prefixes) + len(lut4_prefixes),
        "verified_lut5_sel_prefixes": len(lut5_prefixes),
        "verified_lut4_silver_prefixes": len(lut4_prefixes),
        "is_draft": False,
    }


def compute_checkpoint_provenance(model_dir: Path) -> dict[str, Any]:
    """Compute combined SHA-256 fingerprint over metadata files and verify SHA256SUMS."""
    model_dir = Path(model_dir)
    sha_file = model_dir / "SHA256SUMS"
    recorded_sums: dict[str, str] = {}
    if sha_file.is_file():
        for raw_line in sha_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                recorded_sums[parts[1].lstrip("*").strip()] = parts[0].strip().lower()

    meta_files = ("SHA256SUMS", "pack_manifest.json", "bitloom_config.json", "config.json")
    hasher = hashlib.sha256()
    included: list[str] = []
    for fname in meta_files:
        fpath = model_dir / fname
        if not fpath.is_file():
            continue
        raw_bytes = fpath.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        if fname != "SHA256SUMS" and fname in recorded_sums and recorded_sums[fname] != file_sha:
            raise ValueError(
                f"SHA256SUMS mismatch for {fname} in {model_dir}: "
                f"expected {recorded_sums[fname]}, got {file_sha}"
            )
        hasher.update(f"{fname}:{file_sha}\n".encode())
        included.append(fname)

    return {
        "artifact_sha256": hasher.hexdigest(),
        "hashed_metadata_files": included,
        "has_sha256sums": sha_file.is_file(),
    }


# ---------------------------------------------------------------------------
# Dual-Layout NVFP4 Dequantization (`compressed-tensors` vs `modelopt`)
# ---------------------------------------------------------------------------


def detect_nvfp4_layout(
    model_dir: Path,
    tensor_names: Sequence[str] | None = None,
) -> str:
    """Detect whether an NVFP4 checkpoint uses `compressed-tensors` or `modelopt`."""
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, Mapping):
            qm = str(qcfg.get("quant_method", "")).strip().lower()
            if "modelopt" in qm:
                return "modelopt"
            if "compressed" in qm or str(qcfg.get("format", "")).startswith("nvfp4"):
                return "compressed-tensors"
    if tensor_names is None:
        tensor_names = [e.name for e in iter_safetensors_entries(model_dir)]
    name_set = set(tensor_names)
    if any(n.endswith(".weight_scale_2") for n in name_set):
        return "modelopt"
    if any(n.endswith((".weight_packed", ".weight_global_scale")) for n in name_set):
        return "compressed-tensors"
    raise ValueError(
        f"Unable to detect NVFP4 layout (compressed-tensors vs modelopt) in {model_dir}"
    )


def dequantize_nvfp4_numpy(
    packed_u8: np.ndarray,
    weight_scale_f32: np.ndarray,
    global_scale: float | np.ndarray,
    *,
    layout: str,
    group_size: int = 16,
) -> np.ndarray:
    """Exact NumPy NVFP4 dequantization handling both scaling conventions.

    - `compressed-tensors` (RedHatAI Gemma 4 / Qwen3.5-4B ref):
      `global_scale` is the stored inverse scale (`weight_global_scale = 1 / gs`), so
      `W = E2M1(packed) * (weight_scale / global_scale)`.
    - `modelopt` (RadixArk Qwen4-35B):
      `global_scale` is the stored multiplier (`weight_scale_2`), so
      `W = E2M1(packed) * (weight_scale * global_scale)`.
    """
    arr = np.asarray(packed_u8, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D packed_u8 [N, K//2], got shape {arr.shape}")
    n_rows, half_k = arr.shape
    nibbles = np.empty((n_rows, half_k * 2), dtype=np.uint8)
    nibbles[:, 0::2] = arr & np.uint8(0x0F)
    nibbles[:, 1::2] = (arr >> np.uint8(4)) & np.uint8(0x0F)
    vals = _E2M1_LUT_F32[nibbles]

    ws = np.asarray(weight_scale_f32, dtype=np.float32)
    gs = float(np.asarray(global_scale, dtype=np.float32).reshape(-1)[0])
    if gs == 0.0:
        raise ValueError("NVFP4 global_scale must be non-zero")

    norm_layout = layout.strip().lower()
    if norm_layout == "compressed-tensors":
        eff_scale = ws / np.float32(gs)
    elif norm_layout == "modelopt":
        eff_scale = ws * np.float32(gs)
    else:
        raise ValueError(f"Unsupported NVFP4 layout {layout!r}")

    scale_expanded = np.repeat(eff_scale, int(group_size), axis=1)
    if scale_expanded.shape != vals.shape:
        raise ValueError(
            f"Scale shape {scale_expanded.shape} does not match unpacked weight shape {vals.shape}"
        )
    return (vals * scale_expanded).astype(np.float32)


# ---------------------------------------------------------------------------
# Qwen4 PLE On-Demand Row-Sliced Lookup (< 320 MiB vs 38.15 GiB)
# ---------------------------------------------------------------------------


def read_ple_rows_from_safetensors(
    entries_by_name: Mapping[str, SafetensorEntry],
    shard_key_template: str,
    shard_ids: Sequence[int] | np.ndarray,
    row_ids: Sequence[int] | np.ndarray,
    *,
    scale_key_template: str | None = None,
    scale2_key_template: str | None = None,
) -> np.ndarray:
    """Read ONLY hit `(shard_id, row_id)` slices directly from PLE safetensors shards.

    Supports both native `BF16` and `F8_E4M3` (dequantized using optional `weight_scale`
    and `weight_scale_2` tensors) without loading the full 38.15 GiB N-gram table into RAM.
    """
    s_arr = np.asarray(shard_ids, dtype=np.int64).reshape(-1)
    r_arr = np.asarray(row_ids, dtype=np.int64).reshape(-1)
    if s_arr.shape != r_arr.shape:
        raise ValueError(f"shard_ids shape {s_arr.shape} != row_ids shape {r_arr.shape}")
    if s_arr.size == 0:
        return np.empty((0, 0), dtype=np.float32)

    # Group lookup positions by shard so each shard file is opened at most once.
    by_shard: dict[int, list[tuple[int, int]]] = {}
    for pos, (sid, rid) in enumerate(zip(s_arr.tolist(), r_arr.tolist(), strict=True)):
        by_shard.setdefault(sid, []).append((pos, rid))

    first_key = shard_key_template.format(shard_id=int(s_arr[0]))
    first_entry = entries_by_name[first_key]
    if len(first_entry.shape) != 2:
        raise ValueError(f"Expected 2D PLE shard tensor, got {first_entry.shape}")
    cols = int(first_entry.shape[1])
    out = np.empty((s_arr.size, cols), dtype=np.float32)

    dtype_elem_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1}
    for sid, items in by_shard.items():
        tkey = shard_key_template.format(shard_id=sid)
        ent = entries_by_name[tkey]
        if ent.dtype not in dtype_elem_bytes:
            raise ValueError(f"Unsupported PLE shard dtype {ent.dtype!r} for {tkey}")
        row_bytes = cols * dtype_elem_bytes[ent.dtype]
        base_off = ent.data_start + ent.data_offsets[0]

        scale_arr: np.ndarray | None = None
        if ent.dtype == "F8_E4M3" and scale_key_template is not None:
            skey = scale_key_template.format(shard_id=sid)
            if skey in entries_by_name:
                s_ent = entries_by_name[skey]
                with s_ent.shard_path.open("rb") as sfh:
                    sfh.seek(s_ent.data_start + s_ent.data_offsets[0])
                    s_raw = sfh.read(s_ent.data_offsets[1] - s_ent.data_offsets[0])
                scale_arr = decode_safetensor_bytes(s_raw, s_ent.dtype, s_ent.shape)
        scale2_val = 1.0
        if ent.dtype == "F8_E4M3" and scale2_key_template is not None:
            s2key = scale2_key_template.format(shard_id=sid)
            if s2key in entries_by_name:
                s2_ent = entries_by_name[s2key]
                with s2_ent.shard_path.open("rb") as s2fh:
                    s2fh.seek(s2_ent.data_start + s2_ent.data_offsets[0])
                    s2_raw = s2fh.read(s2_ent.data_offsets[1] - s2_ent.data_offsets[0])
                scale2_val = float(
                    decode_safetensor_bytes(s2_raw, s2_ent.dtype, s2_ent.shape).reshape(-1)[0]
                )

        unique_rows = sorted({rid for _, rid in items})
        row_cache: dict[int, np.ndarray] = {}
        with ent.shard_path.open("rb") as fh:
            for rid in unique_rows:
                if rid < 0 or rid >= int(ent.shape[0]):
                    raise IndexError(f"PLE row {rid} out of range [0, {ent.shape[0]}) for {tkey}")
                fh.seek(base_off + rid * row_bytes)
                raw = fh.read(row_bytes)
                if ent.dtype == "BF16":
                    vec = decode_bf16_bytes(raw, (cols,))
                elif ent.dtype == "F8_E4M3":
                    vec = decode_fp8_e4m3_bytes(raw, (cols,))
                    if scale_arr is not None:
                        if scale_arr.ndim == 0 or scale_arr.size == 1:
                            vec = vec * float(scale_arr.reshape(-1)[0])
                        elif scale_arr.ndim == 1 and scale_arr.shape[0] == ent.shape[0]:
                            vec = vec * float(scale_arr[rid])
                        elif scale_arr.ndim == 2 and scale_arr.shape[0] == ent.shape[0]:
                            sc_row = scale_arr[rid]
                            if sc_row.size == 1:
                                vec = vec * float(sc_row[0])
                            else:
                                rep = cols // sc_row.size
                                vec = vec * np.repeat(sc_row, rep)
                    if scale2_val != 1.0:
                        vec = vec * np.float32(scale2_val)
                else:
                    vec = decode_safetensor_bytes(raw, ent.dtype, (cols,))
                row_cache[rid] = vec

        for pos, rid in items:
            out[pos] = row_cache[rid]
    return out


# ---------------------------------------------------------------------------
# Physical Ledger Calculation (Pure Python over Safetensors Headers)
# ---------------------------------------------------------------------------


def _is_ple_ngram_tensor(name: str) -> bool:
    return "ngram_embedding" in name.lower()


def compute_physical_ledger(
    model_dir: Path,
    *,
    bf16_dir: Path | None = None,
    fmt: str = "bitloom-v2",
) -> dict[str, Any]:
    """Compute exact disk, GPU-resident, host-offload PLE, bpw, and SQNR physical ledger."""
    model_dir = Path(model_dir)
    entries = list(iter_safetensors_entries(model_dir))
    total_tensor_bytes = 0
    ple_bytes = 0
    ple_dtype: str | None = None
    for ent in entries:
        nbytes = int(ent.data_offsets[1] - ent.data_offsets[0])
        total_tensor_bytes += nbytes
        if _is_ple_ngram_tensor(ent.name):
            ple_bytes += nbytes
            if ple_dtype is None and ent.name.endswith(".weight"):
                ple_dtype = ent.dtype

    disk_bytes = sum(p.stat().st_size for p in model_dir.glob("*.safetensors") if p.is_file())
    if disk_bytes == 0:
        disk_bytes = total_tensor_bytes
    gpu_resident_bytes = max(0, total_tensor_bytes - ple_bytes)

    bf16_gpu_bytes: int | None = None
    if bf16_dir is not None and Path(bf16_dir).is_dir():
        bf_entries = list(iter_safetensors_entries(Path(bf16_dir)))
        bf16_gpu_bytes = sum(
            int(e.data_offsets[1] - e.data_offsets[0])
            for e in bf_entries
            if not _is_ple_ngram_tensor(e.name)
        )

    effective_bpw: float | None = 16.0 if fmt == "bf16" else None
    backbone_lossy_bpw: float | None = 16.0 if fmt == "bf16" else None
    dense_sqnr_db: float | None = None
    throat_0ulp_verified = fmt == "bf16"

    manifest_path = model_dir / "pack_manifest.json"
    if fmt in ("bitloom-v2", "bitloom-v3") and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = manifest.get("summary") or {}
        if summary.get("effective_packed_bpw") is not None:
            effective_bpw = round(float(summary["effective_packed_bpw"]), 4)
        lossy_params = int(summary.get("moe_backbone_params") or 0) + int(
            summary.get("dense_params") or 0
        )
        lossy_bytes = int(summary.get("moe_packed_bytes") or 0) + int(
            summary.get("dense_packed_bytes") or 0
        )
        if lossy_params > 0 and lossy_bytes > 0:
            backbone_lossy_bpw = round((lossy_bytes * 8.0) / float(lossy_params), 4)
        if summary.get("dense_weighted_sqnr_db") is not None:
            dense_sqnr_db = round(float(summary["dense_weighted_sqnr_db"]), 3)
        if summary.get("gpu_resident_bytes"):
            gpu_resident_bytes = int(summary["gpu_resident_bytes"])
        if summary.get("host_offload_ngram_bytes"):
            ple_bytes = int(summary["host_offload_ngram_bytes"])
        throat_0ulp_verified = bool(
            manifest.get("lm_head_bitmap_bf16", False) or manifest.get("all_bitmap_bf16", False)
        )
    elif fmt == "nvfp4" and bf16_gpu_bytes and gpu_resident_bytes > 0:
        effective_bpw = round(16.0 * (gpu_resident_bytes / float(bf16_gpu_bytes)), 4)
        backbone_lossy_bpw = 4.5

    comp_ratio = (
        round(bf16_gpu_bytes / float(gpu_resident_bytes), 4)
        if (bf16_gpu_bytes and gpu_resident_bytes > 0)
        else (1.0 if fmt == "bf16" else None)
    )

    return {
        "total_disk_gb": round(disk_bytes / _GB, 4),
        "total_disk_gib": round(disk_bytes / _GIB, 4),
        "gpu_resident_gb": round(gpu_resident_bytes / _GB, 4),
        "gpu_resident_gib": round(gpu_resident_bytes / _GIB, 4),
        "host_offload_ple_gib": round(ple_bytes / _GIB, 4),
        "host_offload_dtype": ple_dtype if ple_bytes > 0 else None,
        "effective_packed_bpw": effective_bpw,
        "backbone_lossy_bpw": backbone_lossy_bpw,
        "compression_ratio_vs_bf16": comp_ratio,
        "dense_weighted_sqnr_db": dense_sqnr_db,
        "throat_0ulp_verified": throat_0ulp_verified,
    }


# ---------------------------------------------------------------------------
# Streaming GPU Layer Patchers (Format v2, Dual NVFP4, Qwen4 PLE)
# ---------------------------------------------------------------------------


class _LazyShardReader:
    """Lazy safetensors shard reader keeping at most 3 file handles open at once."""

    def __init__(self, model_dir: Path, device: str = "cpu") -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.entries: dict[str, SafetensorEntry] = {
            e.name: e for e in iter_safetensors_entries(self.model_dir)
        }
        self._handles: dict[Path, Any] = {}
        self._stack: list[Any] = []

    def has(self, key: str) -> bool:
        return key in self.entries

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.entries if k.startswith(prefix)]

    def get(self, key: str) -> Any:
        from safetensors import safe_open  # noqa: PLC0415

        shard = self.entries[key].shard_path
        fh = self._handles.get(shard)
        if fh is None:
            if len(self._handles) >= 3:
                self.close()
            ctx = safe_open(str(shard), framework="pt", device=self.device)
            fh = ctx.__enter__()
            self._handles[shard] = fh
            self._stack.append(ctx)
        return fh.get_tensor(key)

    def close(self) -> None:
        for ctx in reversed(self._stack):
            ctx.__exit__(None, None, None)
        self._handles.clear()
        self._stack.clear()


def _detect_layer_prefix(reader: _LazyShardReader) -> tuple[str, str]:
    """Return `(layers_prefix, model_prefix)` e.g. `('model.language_model.layers.', ...)`."""
    for cand in ("model.language_model.", "model."):
        if reader.keys_with_prefix(f"{cand}layers.0."):
            return f"{cand}layers.", cand
    raise RuntimeError(f"Unable to locate decoder layer 0 prefix in {reader.model_dir}")


def _patch_bitloom_v2_layer(
    layer: Any,
    reader: _LazyShardReader,
    layer_prefix: str,
    qcfg: Any,
    dev: Any,
    *,
    moe_activation: str = "gelu_tanh",
) -> None:
    """Attach Format v2 `escape_int7_v2_gemm` & v2 3D MoE loader onto a single decoder layer."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import EscapeInt7V2GpuWeight  # noqa: PLC0415
    from bitloom_kernels.lut5_sel import Lut5SelWeight  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int7_v2_gemm, lut5_sel_gemm  # noqa: PLC0415
    from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: PLC0415
    from bitloom_vllm.moe_weight_loader import (  # noqa: PLC0415
        feed_offline_moe_weights,
        finalize_offline_moe_weights,
        register_offline_moe_parameters,
    )

    v2_suffixes = (
        f".{TENSOR_SUFFIX_MAIN_PLANE}",
        ".escape_values",
        f".{TENSOR_SUFFIX_OFFSET_PAGE_BASES}",
        f".{TENSOR_SUFFIX_OFFSET_LOCAL_U16}",
        ".row_scale",
        ".input_scale",
        f".{TENSOR_SUFFIX_LUT5_MAG}",
        f".{TENSOR_SUFFIX_LUT5_SIGN}",
        f".{TENSOR_SUFFIX_LUT5_SEL}",
        f".{TENSOR_SUFFIX_LUT5_ROW_SCALE}",
        f".{TENSOR_SUFFIX_LUT4_NIB}",
        f".{TENSOR_SUFFIX_LUT4_SEL}",
        f".{TENSOR_SUFFIX_LUT4_ROW_SCALE}",
    )

    direct_sd: dict[str, Any] = {}
    for k in reader.keys_with_prefix(layer_prefix):
        rel = k[len(layer_prefix) :]
        if (
            _is_ple_ngram_tensor(k)
            or "experts." in rel
            or any(rel.endswith(s) for s in v2_suffixes)
        ):
            continue
        target_dtype = torch.float32 if _should_keep_fp32_param(rel) else torch.bfloat16
        direct_sd[rel] = reader.get(k).to(device=dev, dtype=target_dtype)
    layer.load_state_dict(direct_sd, strict=False)

    class _FusedV2Linear(torch.nn.Module):
        def __init__(self, gw: EscapeInt7V2GpuWeight) -> None:
            super().__init__()
            self.gw = gw

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return escape_int7_v2_gemm(x, self.gw)

    class _FusedV3Linear(torch.nn.Module):
        def __init__(self, gw: Lut5SelWeight) -> None:
            super().__init__()
            self.gw = gw

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return lut5_sel_gemm(x, self.gw)

    # Replace every quantized 2D nn.Linear under the decoder layer with fused kernel
    for mod_rel, child in list(layer.named_modules()):
        if not mod_rel or not isinstance(child, torch.nn.Linear):
            continue
        p_full = f"{layer_prefix}{mod_rel}"
        lut5_mag_key = f"{p_full}.{TENSOR_SUFFIX_LUT5_MAG}"
        if reader.has(lut5_mag_key):
            spec, _ = qcfg._resolve_spec_for_prefix(p_full)
            gw3 = Lut5SelWeight(
                q_mag=reader.get(lut5_mag_key).to(device=dev).contiguous(),
                q_sign=reader.get(f"{p_full}.{TENSOR_SUFFIX_LUT5_SIGN}")
                .to(device=dev)
                .contiguous(),
                q_sel=reader.get(f"{p_full}.{TENSOR_SUFFIX_LUT5_SEL}").to(device=dev).contiguous(),
                row_scale=reader.get(f"{p_full}.{TENSOR_SUFFIX_LUT5_ROW_SCALE}")
                .to(device=dev, dtype=torch.float32)
                .contiguous(),
                out_features=int(child.out_features),
                in_features=int(child.in_features),
                group_size=int(spec.k_group),
            )
            parent_path, _, attr = mod_rel.rpartition(".")
            parent = layer.get_submodule(parent_path) if parent_path else layer
            setattr(parent, attr, _FusedV3Linear(gw3))
            continue
        mp_key = f"{p_full}.{TENSOR_SUFFIX_MAIN_PLANE}"
        if not reader.has(mp_key):
            continue
        if reader.has(f"{p_full}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"):
            raise FormatVersionGuardError(
                f"Refusing legacy v1 '.{TENSOR_SUFFIX_BLOCK_OFFSETS}' on {p_full}"
            )
        pb_key = f"{p_full}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}"
        loc_key = f"{p_full}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"
        if not (reader.has(pb_key) and reader.has(loc_key)):
            raise FormatVersionGuardError(f"Missing Format v2 page offsets on {p_full}")
        isc_key = f"{p_full}.input_scale"
        spec, _ = qcfg._resolve_spec_for_prefix(p_full)
        gw = EscapeInt7V2GpuWeight(
            main_plane=reader.get(mp_key).to(device=dev).contiguous(),
            escape_values=reader.get(f"{p_full}.escape_values").to(device=dev).contiguous(),
            offset_page_bases=reader.get(pb_key).to(device=dev).contiguous(),
            offset_local_u16=reader.get(loc_key).to(device=dev).contiguous(),
            row_scale=reader.get(f"{p_full}.row_scale")
            .to(device=dev, dtype=torch.float32)
            .contiguous(),
            out_features=int(child.out_features),
            in_features=int(child.in_features),
            k_group=int(spec.k_group),
            input_scale=(
                reader.get(isc_key).to(device=dev, dtype=torch.bfloat16).contiguous()
                if reader.has(isc_key)
                else None
            ),
        )
        parent_path, _, attr = mod_rel.rpartition(".")
        parent = layer.get_submodule(parent_path) if parent_path else layer
        setattr(parent, attr, _FusedV2Linear(gw))

    # Replace 3D MoE experts container if present (Gemma 4: layer.experts, Qwen4: layer.mlp.experts)
    experts_container: tuple[Any, str, str] | None = None
    if hasattr(layer, "experts") and reader.keys_with_prefix(f"{layer_prefix}experts."):
        experts_container = (layer, "experts", f"{layer_prefix}experts")
    elif (
        hasattr(layer, "mlp")
        and hasattr(layer.mlp, "experts")
        and reader.keys_with_prefix(f"{layer_prefix}mlp.experts.")
    ):
        experts_container = (layer.mlp, "experts", f"{layer_prefix}mlp.experts")

    if experts_container is not None:
        parent_mod, attr_name, exp_pref = experts_container
        orig_exp = getattr(parent_mod, attr_name)
        moe_spec, _ = qcfg._resolve_spec_for_prefix(exp_pref)
        num_e = int(getattr(orig_exp, "num_experts", getattr(qcfg, "num_experts", 128)))
        h_dim = int(getattr(orig_exp, "hidden_dim", getattr(orig_exp, "hidden_size", 0)))
        inter_dim = int(
            getattr(orig_exp, "intermediate_dim", getattr(orig_exp, "intermediate_size", 0))
        )

        class _FusedV2MoE(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tp_size = 1
                self.tp_rank = 0

            def forward(
                self,
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                return self.moe_method.apply(
                    self,
                    hidden_states,
                    top_k_weights.to(torch.float32),
                    top_k_index.to(torch.int32),
                )

        from bitloom_core.schema import FormatPrimitive  # noqa: PLC0415
        from bitloom_vllm._moe_lut4_silver import (  # noqa: PLC0415
            finalize_offline_lut4_silver_moe_weights,
            register_offline_lut4_silver_moe_parameters,
        )
        from bitloom_vllm._moe_lut5 import (  # noqa: PLC0415
            finalize_offline_lut5_moe_weights,
            register_offline_lut5_moe_parameters,
        )
        from bitloom_vllm.moe_weight_loader import _set_layer_buffer  # noqa: PLC0415

        shell = _FusedV2MoE().to(dev)
        if moe_spec.primitive is FormatPrimitive.LUT5_SEL:
            register_offline_lut5_moe_parameters(
                shell,
                prefix=exp_pref,
                num_experts=num_e,
                hidden_size=h_dim,
                intermediate_size_per_partition=inter_dim,
                group_size=moe_spec.k_group,
                super_expert_policy=qcfg.bitloom_config.super_expert_policy,
                extra_weight_attrs={"global_num_experts": num_e},
            )
            shell.to(dev)
            moe_tensors = {
                k[len(exp_pref) + 1 :]: reader.get(k).to(dev)
                for k in reader.keys_with_prefix(f"{exp_pref}.")
            }
            feed_offline_moe_weights(shell, moe_tensors, prefix="")
            finalize_offline_lut5_moe_weights(shell, set_buffer_fn=_set_layer_buffer)
        elif moe_spec.primitive is FormatPrimitive.LUT4_SILVER:
            register_offline_lut4_silver_moe_parameters(
                shell,
                prefix=exp_pref,
                num_experts=num_e,
                hidden_size=h_dim,
                intermediate_size_per_partition=inter_dim,
                k_group=moe_spec.k_group,
                super_expert_policy=qcfg.bitloom_config.super_expert_policy,
                extra_weight_attrs={"global_num_experts": num_e},
            )
            shell.to(dev)
            moe_tensors = {
                k[len(exp_pref) + 1 :]: reader.get(k).to(dev)
                for k in reader.keys_with_prefix(f"{exp_pref}.")
            }
            feed_offline_moe_weights(shell, moe_tensors, prefix="")
            finalize_offline_lut4_silver_moe_weights(shell, set_buffer_fn=_set_layer_buffer)
        else:
            register_offline_moe_parameters(
                shell,
                prefix=exp_pref,
                num_experts=num_e,
                hidden_size=h_dim,
                intermediate_size_per_partition=inter_dim,
                k_group=moe_spec.k_group,
                logical_bits=moe_spec.logical_bits,
                super_expert_policy=qcfg.bitloom_config.super_expert_policy,
                backbone_primitive=moe_spec.primitive,
                extra_weight_attrs={"global_num_experts": num_e},
                escape_value_bits=moe_spec.escape_value_bits,
            )
            shell.to(dev)
            moe_tensors = {
                k[len(exp_pref) + 1 :]: reader.get(k).to(dev)
                for k in reader.keys_with_prefix(f"{exp_pref}.")
            }
            feed_offline_moe_weights(shell, moe_tensors, prefix="")
            finalize_offline_moe_weights(shell)
        moe_method = BitLoomFusedMoEMethod(
            qcfg,
            moe_spec,
            prefix=exp_pref,
            online_packing=False,
            k_group=moe_spec.k_group,
            activation=moe_activation,
        )
        moe_method.partition = shell.bitloom_partition
        shell.moe_method = moe_method
        setattr(parent_mod, attr_name, shell)


def _patch_nvfp4_layer(
    layer: Any,
    reader: _LazyShardReader,
    layer_prefix: str,
    dev: Any,
    *,
    layout: str,
    quantize_activations: bool,
) -> None:
    """Patch one decoder layer with NVFP4 dequant (`compressed-tensors` or `modelopt`)."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # noqa: PLC0415
        break_fp4_bytes,
        ref_nvfp4_quant,
    )

    nv_suffixes = (
        ".weight_packed",
        ".weight_scale",
        ".weight_global_scale",
        ".input_global_scale",
        ".weight_scale_2",
        ".input_scale",
    )
    direct_sd: dict[str, Any] = {}
    for k in reader.keys_with_prefix(layer_prefix):
        rel = k[len(layer_prefix) :]
        if (
            _is_ple_ngram_tensor(k)
            or "experts." in rel
            or any(rel.endswith(s) for s in nv_suffixes)
        ):
            continue
        if layout == "modelopt" and reader.has(f"{k}_scale_2"):
            continue
        target_dtype = torch.float32 if _should_keep_fp32_param(rel) else torch.bfloat16
        direct_sd[rel] = reader.get(k).to(device=dev, dtype=target_dtype)
    layer.load_state_dict(direct_sd, strict=False)

    def _qdq_act(x_2d: torch.Tensor, scale_t: torch.Tensor) -> torch.Tensor:
        if layout == "compressed-tensors":
            gs_inv = scale_t
            x_fp4, x_bs = ref_nvfp4_quant(x_2d, gs_inv, 16)
            x_fp4 = x_fp4.reshape(x_2d.shape[0], x_2d.shape[1] // 16, 16)
            return (x_fp4 * (x_bs.unsqueeze(-1) / gs_inv)).reshape_as(x_2d).to(x_2d.dtype)
        # modelopt stores multiplier `input_scale`; ref_nvfp4_quant expects divisor 1/scale
        gs_inv = 1.0 / torch.clamp(scale_t, min=1e-12)
        x_fp4, x_bs = ref_nvfp4_quant(x_2d, gs_inv, 16)
        x_fp4 = x_fp4.reshape(x_2d.shape[0], x_2d.shape[1] // 16, 16)
        return (x_fp4 * (x_bs.unsqueeze(-1) * scale_t)).reshape_as(x_2d).to(x_2d.dtype)

    def _deq_proj(p_base: str) -> tuple[torch.Tensor, torch.Tensor]:
        if layout == "compressed-tensors":
            wp = reader.get(f"{p_base}.weight_packed").to(device=dev)
            ws = reader.get(f"{p_base}.weight_scale").to(device=dev)
            wgs_inv = reader.get(f"{p_base}.weight_global_scale").to(
                device=dev, dtype=torch.float32
            )
            igs_inv = reader.get(f"{p_base}.input_global_scale").to(device=dev, dtype=torch.float32)
            m_rows, packed_k = wp.shape
            k_cols = packed_k * 2
            w_f32 = break_fp4_bytes(wp, torch.float32).reshape(m_rows, k_cols // 16, 16)
            sf_f32 = ws.view(torch.float8_e4m3fn).to(torch.float32) / wgs_inv
            w_bf16 = (w_f32 * sf_f32.unsqueeze(-1)).reshape(m_rows, k_cols).to(torch.bfloat16)
            return w_bf16, igs_inv
        wp = reader.get(f"{p_base}.weight").to(device=dev)
        ws = reader.get(f"{p_base}.weight_scale").to(device=dev)
        ws2 = reader.get(f"{p_base}.weight_scale_2").to(device=dev, dtype=torch.float32)
        in_sc = (
            reader.get(f"{p_base}.input_scale").to(device=dev, dtype=torch.float32)
            if reader.has(f"{p_base}.input_scale")
            else torch.ones((1,), device=dev, dtype=torch.float32)
        )
        m_rows, packed_k = wp.shape
        k_cols = packed_k * 2
        w_f32 = break_fp4_bytes(wp, torch.float32).reshape(m_rows, k_cols // 16, 16)
        sf_f32 = ws.view(torch.float8_e4m3fn).to(torch.float32) * ws2
        w_bf16 = (w_f32 * sf_f32.unsqueeze(-1)).reshape(m_rows, k_cols).to(torch.bfloat16)
        return w_bf16, in_sc

    class _Nvfp4Linear(torch.nn.Module):
        def __init__(self, w_bf16: torch.Tensor, act_sc: torch.Tensor, w4a4: bool) -> None:
            super().__init__()
            self.w = w_bf16
            self.act_sc = act_sc
            self.w4a4 = w4a4

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.w4a4:
                return F.linear(x, self.w)
            orig_shape = x.shape
            x_q = _qdq_act(x.reshape(-1, orig_shape[-1]).contiguous(), self.act_sc)
            return F.linear(x_q, self.w).reshape(*orig_shape[:-1], self.w.shape[0])

    # Patch 2D linear modules
    for mod_rel, child in list(layer.named_modules()):
        if not mod_rel or not isinstance(child, torch.nn.Linear):
            continue
        p_full = f"{layer_prefix}{mod_rel}"
        is_q = (
            reader.has(f"{p_full}.weight_packed")
            if layout == "compressed-tensors"
            else reader.has(f"{p_full}.weight_scale_2")
        )
        if not is_q:
            continue
        w_deq, act_sc = _deq_proj(p_full)
        parent_path, _, attr = mod_rel.rpartition(".")
        parent = layer.get_submodule(parent_path) if parent_path else layer
        setattr(parent, attr, _Nvfp4Linear(w_deq, act_sc, quantize_activations))

    # Patch routed MoE experts if present
    experts_parent: tuple[Any, str, str] | None = None
    if hasattr(layer, "experts") and reader.keys_with_prefix(f"{layer_prefix}experts."):
        experts_parent = (layer, "experts", f"{layer_prefix}experts")
    elif (
        hasattr(layer, "mlp")
        and hasattr(layer.mlp, "experts")
        and reader.keys_with_prefix(f"{layer_prefix}mlp.experts.")
    ):
        experts_parent = (layer.mlp, "experts", f"{layer_prefix}mlp.experts")

    if experts_parent is not None:
        parent_mod, attr_name, exp_pref = experts_parent
        orig_exp = getattr(parent_mod, attr_name)
        num_e = int(getattr(orig_exp, "num_experts", 128))
        # Release meta->to_empty() placeholder expert tensors before stacking dequantized weights.
        for _attr in ("gate_up_proj", "down_proj"):
            if hasattr(orig_exp, _attr):
                setattr(orig_exp, _attr, None)
        gu_list: list[torch.Tensor] = []
        dn_list: list[torch.Tensor] = []
        gu_sc_list: list[torch.Tensor] = []
        dn_sc_list: list[torch.Tensor] = []
        for eid in range(num_e):
            ep = f"{exp_pref}.{eid}"
            wg, sc_g = _deq_proj(f"{ep}.gate_proj")
            wu, sc_u = _deq_proj(f"{ep}.up_proj")
            wd, sc_d = _deq_proj(f"{ep}.down_proj")
            gu_list.append(torch.cat([wg, wu], dim=0))
            del wg, wu
            dn_list.append(wd)
            del wd
            gu_sc_list.append(
                torch.minimum(sc_g, sc_u)
                if layout == "compressed-tensors"
                else torch.maximum(sc_g, sc_u)
            )
            dn_sc_list.append(sc_d)

        w13_all = torch.stack(gu_list, dim=0).contiguous()
        del gu_list
        w2_all = torch.stack(dn_list, dim=0).contiguous()
        del dn_list
        if not quantize_activations:
            orig_exp.gate_up_proj = torch.nn.Parameter(w13_all, requires_grad=False)
            orig_exp.down_proj = torch.nn.Parameter(w2_all, requires_grad=False)
        else:
            act_fn = getattr(orig_exp, "act_fn", F.silu)

            class _Nvfp4W4A4MoE(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.num_experts = num_e
                    self.w13 = w13_all
                    self.w2 = w2_all
                    self.gu_sc = gu_sc_list
                    self.dn_sc = dn_sc_list

                def forward(
                    self,
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    out = torch.zeros_like(hidden_states)
                    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
                    hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                    for h_row in hits:
                        e_idx = int(h_row[0].item())
                        if e_idx >= self.num_experts:
                            continue
                        tk_pos, tok_idx = torch.where(mask[e_idx])
                        cur_q = _qdq_act(hidden_states[tok_idx].contiguous(), self.gu_sc[e_idx])
                        g, u = F.linear(cur_q, self.w13[e_idx]).chunk(2, dim=-1)
                        mid_q = _qdq_act((act_fn(g) * u).contiguous(), self.dn_sc[e_idx])
                        y = F.linear(mid_q, self.w2[e_idx]) * top_k_weights[tok_idx, tk_pos, None]
                        out.index_add_(0, tok_idx, y.to(out.dtype))
                    return out

            setattr(parent_mod, attr_name, _Nvfp4W4A4MoE())


def _attach_qwen4_ple_streaming_lookup(
    layer: Any,
    reader: _LazyShardReader,
    layer_prefix: str,
    dev: Any,
) -> None:
    """Replace Layer-1 PLE 128-shard N-gram embedding with on-demand row-sliced lookup."""
    import torch  # noqa: PLC0415

    ple_mod = getattr(layer, "ple", None)
    if ple_mod is None:
        return
    ple_emb = getattr(ple_mod, "ple_embedding", None)
    ngram_mod = getattr(ple_emb, "ngram_embedding", None)
    if ngram_mod is None:
        return
    shard_tmpl = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_{{shard_id}}.weight"
    if not reader.has(shard_tmpl.format(shard_id=0)):
        return
    scale_tmpl = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_{{shard_id}}.weight_scale"
    scale2_tmpl = (
        f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_{{shard_id}}.weight_scale_2"
    )
    num_shards = 128

    class _StreamingPleNgram(torch.nn.Module):
        def forward(self, flat_ids: torch.Tensor) -> torch.Tensor:
            orig_shape = flat_ids.shape
            ids_np = flat_ids.detach().cpu().numpy().reshape(-1).astype(np.int64)
            s_ids = ids_np % num_shards
            r_ids = ids_np // num_shards
            rows_f32 = read_ple_rows_from_safetensors(
                reader.entries,
                shard_tmpl,
                s_ids,
                r_ids,
                scale_key_template=scale_tmpl,
                scale2_key_template=scale2_tmpl,
            )
            return (
                torch.from_numpy(rows_f32)
                .to(device=dev, dtype=torch.bfloat16)
                .reshape(*orig_shape, -1)
            )

    ple_emb.ngram_embedding = _StreamingPleNgram()


# ---------------------------------------------------------------------------
# Streaming Forward + Full-Vocab Exact Scoring
# ---------------------------------------------------------------------------


def _run_streaming_forward(
    model_slug: str,
    fmt: str,
    *,
    model_dir: Path,
    bf16_dir: Path,
    token_seqs: list[Any],
    device_str: str,
    nvfp4_layout: str | None = None,
    quantize_activations: bool = False,
) -> tuple[list[Any], float]:
    """Stream all decoder layers on 1 GPU (`< 4.5 GiB` peak VRAM) and return final hidden states."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight  # noqa: PLC0415
    from bitloom_vllm.config import BitLoomQuantConfig  # noqa: PLC0415
    from bitloom_vllm.linear import BitLoomEmbeddingMethod  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel  # noqa: PLC0415
    from transformers.masking_utils import (  # noqa: PLC0415
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    t0 = time.perf_counter()
    dev = torch.device(device_str)
    spec = MODEL_SPECS[model_slug]
    hf_cfg = AutoConfig.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    tcfg._attn_implementation = "sdpa"

    reader = _LazyShardReader(model_dir, device="cpu")
    qcfg = (
        BitLoomQuantConfig.from_config_file(model_dir / "bitloom_config.json")
        if fmt in ("bitloom-v2", "bitloom-v3")
        else None
    )
    layers_prefix, model_prefix = _detect_layer_prefix(reader)

    try:
        with torch.no_grad():
            is_sensenova_loop = getattr(hf_cfg, "model_type", None) == "sensenova_loop" or hasattr(
                hf_cfg, "loop_settings"
            )
            with torch.device("meta"):
                if is_sensenova_loop:
                    _meta_full = AutoModel.from_config(hf_cfg, trust_remote_code=True)
                    meta_text = _meta_full.language_model
                    del _meta_full
                else:
                    meta_text = AutoModel.from_config(tcfg, trust_remote_code=True)

            # 1. Embed input_ids
            emb_pref = f"{model_prefix}embed_tokens"
            embed_scale = float(tcfg.hidden_size) ** 0.5 if spec["embed_scale_sqrt_hidden"] else 1.0
            hidden_list: list[torch.Tensor] = []
            if (
                fmt in ("bitloom-v2", "bitloom-v3")
                and qcfg is not None
                and reader.has(f"{emb_pref}.sign_mant")
            ):
                bm_tensors = {
                    s: reader.get(f"{emb_pref}.{s}").to(dev)
                    for s in (
                        "sign_mant",
                        "exp_bitmap",
                        "exp_dict",
                        "escape_exps",
                        "block_escape_offsets",
                    )
                }
                bm_gw = BitmapBf16GpuWeight.from_tensors(
                    bm_tensors, prefix="", in_features=int(tcfg.hidden_size), device=dev
                )

                class _EmbShell(torch.nn.Module):
                    pass

                shell = _EmbShell()
                shell.bitloom_sign_mant = bm_gw.sign_mant
                shell.bitloom_exp_bitmap = bm_gw.exp_bitmap
                shell.bitloom_exp_dict = bm_gw.exp_dict
                shell.bitloom_escape_exps = bm_gw.escape_exps
                shell.bitloom_block_escape_offsets = bm_gw.block_escape_offsets
                shell.bitloom_in_features = int(tcfg.hidden_size)
                shell.params_dtype = torch.bfloat16
                emb_spec, _ = qcfg._resolve_spec_for_prefix(emb_pref)
                emb_method = BitLoomEmbeddingMethod(
                    qcfg, emb_spec, prefix=emb_pref, online_packing=False
                )
                sc_t = torch.tensor(embed_scale, dtype=torch.bfloat16, device=dev)
                for ids in token_seqs:
                    hidden_list.append(emb_method.embedding(shell, ids.to(dev)) * sc_t)
                del bm_tensors, bm_gw, shell, emb_method, sc_t
            else:
                emb_w = reader.get(f"{emb_pref}.weight").to(device=dev, dtype=torch.bfloat16)
                sc_t = torch.tensor(embed_scale, dtype=torch.bfloat16, device=dev)
                for ids in token_seqs:
                    hidden_list.append(torch.nn.functional.embedding(ids.to(dev), emb_w) * sc_t)
                del emb_w, sc_t
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 2. Precompute RoPE & masks per sequence (fresh instantiation so inv_freq buffers
            # are properly initialized instead of garbage from meta.to_empty()).
            rotary_cls = type(meta_text.rotary_emb)
            try:
                rotary = rotary_cls(config=tcfg, device=dev)
            except TypeError:
                try:
                    rotary = rotary_cls(config=tcfg).to(dev)
                except TypeError:
                    rotary = rotary_cls(tcfg).to(dev)
            layer_types = list(
                getattr(tcfg, "layer_types", ["full_attention"] * tcfg.num_hidden_layers)
            )
            unique_ltypes = set(layer_types)

            seq_meta: list[tuple[torch.Tensor, dict[str, Any], dict[str, Any]]] = []
            for h in hidden_list:
                pos_ids = torch.arange(h.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
                mask_kw = {
                    "config": tcfg,
                    "inputs_embeds": h,
                    "attention_mask": None,
                    "past_key_values": None,
                    "position_ids": pos_ids,
                }
                masks: dict[str, Any] = {"full_attention": create_causal_mask(**mask_kw)}
                if "sliding_attention" in unique_ltypes:
                    masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kw)
                if "linear_attention" in unique_ltypes:
                    masks["linear_attention"] = None
                rope_pos_ids = (
                    pos_ids.unsqueeze(0).expand(3, -1, -1) if is_sensenova_loop else pos_ids
                )
                pos_embs: dict[str, Any] = {}
                for lt in unique_ltypes:
                    try:
                        pos_embs[lt] = rotary(h, rope_pos_ids, lt)
                    except TypeError:
                        pos_embs[lt] = rotary(h, rope_pos_ids)
                seq_meta.append((pos_ids, masks, pos_embs))

            # 3. Stream decoder layers one at a time (supporting multi-visit Loop plans)
            num_layers = int(tcfg.num_hidden_layers)
            exec_plan = tuple(int(i) for i in getattr(meta_text, "_loop_plan", range(num_layers)))
            last_visit_step: dict[int, int] = {}
            for step_idx, phys_idx in enumerate(exec_plan):
                last_visit_step[phys_idx] = step_idx

            for step_idx, layer_idx in enumerate(exec_plan):
                layer = meta_text.layers[layer_idx]
                meta_clone = copy.deepcopy(layer) if step_idx < last_visit_step[layer_idx] else None
                layer.to_empty(device=dev)
                layer.to(dtype=torch.bfloat16)
                layer.eval()
                lpref = f"{layers_prefix}{layer_idx}."

                if fmt == "bf16":
                    sd = {}
                    for k in reader.keys_with_prefix(lpref):
                        if _is_ple_ngram_tensor(k):
                            continue
                        rel = k[len(lpref) :]
                        t_dtype = torch.float32 if _should_keep_fp32_param(rel) else torch.bfloat16
                        sd[rel] = reader.get(k).to(device=dev, dtype=t_dtype)
                    layer.load_state_dict(sd, strict=False)
                elif fmt in ("bitloom-v2", "bitloom-v3"):
                    _patch_bitloom_v2_layer(
                        layer,
                        reader,
                        lpref,
                        qcfg,
                        dev,
                        moe_activation=str(spec["moe_activation"]),
                    )
                else:
                    assert nvfp4_layout is not None
                    _patch_nvfp4_layer(
                        layer,
                        reader,
                        lpref,
                        dev,
                        layout=nvfp4_layout,
                        quantize_activations=quantize_activations,
                    )

                if spec["has_ple"] and layer_idx == 1:
                    _attach_qwen4_ple_streaming_lookup(layer, reader, lpref, dev)

                ltype = layer_types[layer_idx]
                for s_idx, h in enumerate(hidden_list):
                    pos_ids, masks, pos_embs = seq_meta[s_idx]
                    attn_mask = masks[ltype] if ltype in masks else masks["full_attention"]
                    if model_slug == "gemma4-26b":
                        out = layer(
                            h,
                            None,
                            shared_kv_states=UserDict(),
                            position_embeddings=pos_embs[ltype],
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            past_key_values=None,
                        )
                    else:
                        out = layer(
                            h,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            position_embeddings=pos_embs[ltype],
                            past_key_values=None,
                        )
                    hidden_list[s_idx] = out[0] if isinstance(out, tuple) else out

                meta_text.layers[layer_idx] = (
                    meta_clone if meta_clone is not None else torch.nn.Identity()
                )
                del layer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 4. Final RMSNorm
            norm = meta_text.norm
            norm.to_empty(device=dev)
            norm.to(dtype=torch.bfloat16)
            norm_w = reader.get(f"{model_prefix}norm.weight").to(device=dev, dtype=torch.bfloat16)
            norm.load_state_dict({"weight": norm_w}, strict=False)
            out_cpu = [norm(h).squeeze(0).detach().cpu() for h in hidden_list]
            return out_cpu, round(time.perf_counter() - t0, 2)
    finally:
        reader.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _score_hiddens_exact(
    fmt: str,
    student_hiddens: list[Any],
    teacher_hiddens: list[Any],
    samples: list[dict[str, Any]],
    token_seqs: list[Any],
    *,
    bf16_dir: Path,
    model_dir: Path,
    device_str: str,
    cached_w_teacher: Any = None,
    score_starts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute exact full-vocab PPL, KL(P_bf16 || Q), KL P95, and Top-1 match in 64-tok chunks."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight  # noqa: PLC0415
    from bitloom_kernels.ops import bitmap_bf16_gemm  # noqa: PLC0415
    from transformers import AutoConfig  # noqa: PLC0415

    dev = torch.device(device_str)
    hf_cfg = AutoConfig.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    softcap = getattr(tcfg, "final_logit_softcapping", None)

    bf_reader = _LazyShardReader(bf16_dir, device="cpu") if cached_w_teacher is None else None
    st_reader = (
        _LazyShardReader(model_dir, device="cpu") if fmt in ("bitloom-v2", "bitloom-v3") else None
    )
    try:
        with torch.no_grad():
            if cached_w_teacher is not None:
                w_teacher = cached_w_teacher.to(device=dev, dtype=torch.bfloat16)
            else:
                assert bf_reader is not None
                _, m_pref = _detect_layer_prefix(bf_reader)
                head_key = (
                    "lm_head.weight"
                    if bf_reader.has("lm_head.weight")
                    else f"{m_pref}embed_tokens.weight"
                )
                w_teacher = bf_reader.get(head_key).to(device=dev, dtype=torch.bfloat16)

            bm_gw = None
            if fmt in ("bitloom-v2", "bitloom-v3") and st_reader is not None:
                _, st_pref = _detect_layer_prefix(st_reader)
                for cand in ("lm_head", f"{st_pref}embed_tokens"):
                    if st_reader.has(f"{cand}.sign_mant"):
                        bm_tensors = {
                            s: st_reader.get(f"{cand}.{s}").to(dev)
                            for s in (
                                "sign_mant",
                                "exp_bitmap",
                                "exp_dict",
                                "escape_exps",
                                "block_escape_offsets",
                            )
                        }
                        bm_gw = BitmapBf16GpuWeight.from_tensors(
                            bm_tensors, prefix="", in_features=int(tcfg.hidden_size), device=dev
                        )
                        break

            def _logits_f64(h_chunk: torch.Tensor, use_bm: bool) -> torch.Tensor:
                raw = (
                    bitmap_bf16_gemm(h_chunk, bm_gw)
                    if (use_bm and bm_gw is not None)
                    else torch.nn.functional.linear(h_chunk, w_teacher)
                )
                if softcap is not None and float(softcap) > 0.0:
                    sc = float(softcap)
                    raw = torch.tanh(raw.to(torch.float32) / sc) * sc
                return raw.to(torch.float64)

            total_toks = 0
            nll_sum = 0.0
            top1_hits = 0
            all_kls: list[np.ndarray] = []
            by_domain: dict[str, dict[str, Any]] = {}

            if score_starts is None:
                eff_score_starts = [1] * len(samples)
            else:
                eff_score_starts = [int(x) for x in score_starts]
                if len(eff_score_starts) != len(samples):
                    raise ValueError(
                        f"score_starts length ({len(eff_score_starts)}) != samples ({len(samples)})"
                    )

            for s_meta, ids, t_h, s_h, score_start in zip(
                samples, token_seqs, teacher_hiddens, student_hiddens, eff_score_starts, strict=True
            ):
                dom = str(s_meta["domain"])
                d_acc = by_domain.setdefault(
                    dom, {"tokens": 0, "nll_sum": 0.0, "top1_hits": 0, "kls": []}
                )
                pred_offset = max(int(score_start) - 1, 0)
                targets = ids.squeeze(0)[1:][pred_offset:].to(device=dev, dtype=torch.long)
                n_pred = int(targets.numel())
                if n_pred <= 0:
                    continue
                t_in = t_h[:-1][pred_offset:].to(device=dev, dtype=torch.bfloat16)
                s_in = s_h[:-1][pred_offset:].to(device=dev, dtype=torch.bfloat16)

                for c0 in range(0, n_pred, 64):
                    c1 = min(c0 + 64, n_pred)
                    tl = _logits_f64(t_in[c0:c1], False)
                    sl = (
                        tl
                        if fmt == "bf16"
                        else _logits_f64(s_in[c0:c1], fmt in ("bitloom-v2", "bitloom-v3"))
                    )
                    t_logp = torch.log_softmax(tl, dim=-1)
                    s_logp = t_logp if fmt == "bf16" else torch.log_softmax(sl, dim=-1)
                    tgt_c = targets[c0:c1]
                    ar = torch.arange(c1 - c0, device=dev)
                    c_nll = float((-s_logp[ar, tgt_c]).sum().item())
                    if fmt == "bf16":
                        kl_np = np.zeros((c1 - c0,), dtype=np.float64)
                        c_hits = c1 - c0
                    else:
                        t_prob = torch.exp(t_logp)
                        kl_np = (
                            torch.clamp((t_prob * (t_logp - s_logp)).sum(dim=-1), min=0.0)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        c_hits = int((tl.argmax(dim=-1) == sl.argmax(dim=-1)).sum().item())

                    total_toks += c1 - c0
                    nll_sum += c_nll
                    top1_hits += c_hits
                    all_kls.append(kl_np)
                    d_acc["tokens"] += c1 - c0
                    d_acc["nll_sum"] += c_nll
                    d_acc["top1_hits"] += c_hits
                    d_acc["kls"].append(kl_np)

            flat_kl = np.concatenate(all_kls) if all_kls else np.zeros((0,), dtype=np.float64)
            dom_out: dict[str, Any] = {}
            for dom, d_acc in sorted(by_domain.items()):
                dk = np.concatenate(d_acc["kls"]) if d_acc["kls"] else np.zeros((0,))
                dtoks = max(int(d_acc["tokens"]), 1)
                dom_out[dom] = {
                    "tokens": int(d_acc["tokens"]),
                    "ppl": round(math.exp(d_acc["nll_sum"] / dtoks), 4),
                    "kl_mean": round(float(np.mean(dk)) if dk.size else 0.0, 6),
                    "kl_p95": round(float(np.quantile(dk, 0.95)) if dk.size else 0.0, 6),
                    "top1_match_pct": round(100.0 * d_acc["top1_hits"] / dtoks, 2),
                }

            denom = max(total_toks, 1)
            return {
                "eval_tokens": total_toks,
                "ppl": round(math.exp(nll_sum / denom), 4),
                "kl_mean": round(float(np.mean(flat_kl)) if flat_kl.size else 0.0, 6),
                "kl_p95": round(float(np.quantile(flat_kl, 0.95)) if flat_kl.size else 0.0, 6),
                "top1_match_pct": round(100.0 * top1_hits / denom, 2),
                "tech_zh_ppl": dom_out.get("tech_zh", {}).get("ppl"),
                "python_code_ppl": dom_out.get("python_code", {}).get("ppl"),
                "domains": dom_out,
            }
    finally:
        if bf_reader is not None:
            bf_reader.close()
        if st_reader is not None:
            st_reader.close()


def run_accuracy_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full offline accuracy & physical ledger evaluation and emit JSON."""
    model_dir = Path(args.model_dir).resolve()
    bf16_dir = Path(args.bf16_dir).resolve() if args.bf16_dir else model_dir
    corpus_path = Path(args.corpus).resolve()
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    v2_info: dict[str, Any] | None = None
    if args.format == "bitloom-v2":
        v2_info = validate_bitloom_v2_checkpoint(model_dir, is_draft=False)
    elif args.format == "bitloom-v3":
        v2_info = validate_bitloom_v3_checkpoint(model_dir, is_draft=False)

    provenance = compute_checkpoint_provenance(model_dir)
    ledger = compute_physical_ledger(model_dir, bf16_dir=bf16_dir, fmt=args.format)

    nvfp4_layout: str | None = None
    if args.format == "nvfp4":
        nvfp4_layout = (
            detect_nvfp4_layout(model_dir) if args.nvfp4_layout == "auto" else args.nvfp4_layout
        )

    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    corpus_raw = corpus_path.read_text(encoding="utf-8")
    corpus_sha = hashlib.sha256(corpus_raw.encode("utf-8")).hexdigest()
    samples = json.loads(corpus_raw)
    tokenizer = AutoTokenizer.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=True
    )
    eval_mode_arg = str(getattr(args, "eval_mode", "auto"))
    id_lists, score_starts, resolved_eval_mode = prepare_eval_samples(
        tokenizer,
        samples,
        max_length=int(args.max_seq_len),
        eval_mode=eval_mode_arg,
        model_key=args.model,
    )
    token_seqs = [torch.tensor([ids], dtype=torch.long) for ids in id_lists]

    cache_path = Path(args.teacher_cache).resolve() if args.teacher_cache else None
    if cache_path is not None and cache_path.is_file() and args.format != "bf16":
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        validate_teacher_cache_metadata(
            cached,
            resolved_eval_mode=resolved_eval_mode,
            corpus_sha=corpus_sha,
            score_starts=score_starts,
            cache_path=cache_path,
        )
        teacher_h = cached["teacher_h"]
        w_teacher_cpu = cached["w_teacher"]
        base_ppl = float(cached["bf16_ppl"])
    else:
        teacher_h, bf16_s = _run_streaming_forward(
            args.model,
            "bf16",
            model_dir=bf16_dir,
            bf16_dir=bf16_dir,
            token_seqs=token_seqs,
            device_str=args.device,
        )
        bf_rd = _LazyShardReader(bf16_dir, device="cpu")
        try:
            _, m_pref = _detect_layer_prefix(bf_rd)
            h_key = (
                "lm_head.weight" if bf_rd.has("lm_head.weight") else f"{m_pref}embed_tokens.weight"
            )
            w_teacher_cpu = bf_rd.get(h_key).to(dtype=torch.bfloat16)
        finally:
            bf_rd.close()
        bf16_scores = _score_hiddens_exact(
            "bf16",
            teacher_h,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=bf16_dir,
            device_str=args.device,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        base_ppl = float(bf16_scores["ppl"])
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "teacher_h": teacher_h,
                    "w_teacher": w_teacher_cpu,
                    "bf16_ppl": base_ppl,
                    "bf16_scores": bf16_scores,
                    "forward_seconds": bf16_s,
                    "corpus_sha256": corpus_sha,
                    "eval_mode": resolved_eval_mode,
                    "score_starts": list(score_starts),
                },
                cache_path,
            )

    w4a4_variant: dict[str, Any] = {
        "applicable": False,
        "ppl": None,
        "delta_ppl_vs_bf16": None,
        "kl_mean": None,
        "kl_p95": None,
        "top1_match_pct": None,
    }

    if args.format == "bf16":
        scores = _score_hiddens_exact(
            "bf16",
            teacher_h,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=bf16_dir,
            device_str=args.device,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        scores["delta_ppl_vs_bf16"] = 0.0
        scores["activation_precision"] = "bf16"
        fwd_s = 0.0
    elif args.format in ("bitloom-v2", "bitloom-v3"):
        st_h, fwd_s = _run_streaming_forward(
            args.model,
            args.format,
            model_dir=model_dir,
            bf16_dir=bf16_dir,
            token_seqs=token_seqs,
            device_str=args.device,
        )
        scores = _score_hiddens_exact(
            args.format,
            st_h,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=model_dir,
            device_str=args.device,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        scores["delta_ppl_vs_bf16"] = round(float(scores["ppl"]) - base_ppl, 4)
        scores["activation_precision"] = "bf16"
    else:
        # Dual-track NVFP4 evaluation: W4A16 (SM86 Marlin) + W4A4 (SM120 FP4 TC)
        st_w4a16, fwd_w4a16 = _run_streaming_forward(
            args.model,
            "nvfp4",
            model_dir=model_dir,
            bf16_dir=bf16_dir,
            token_seqs=token_seqs,
            device_str=args.device,
            nvfp4_layout=nvfp4_layout,
            quantize_activations=False,
        )
        scores = _score_hiddens_exact(
            "nvfp4",
            st_w4a16,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=model_dir,
            device_str=args.device,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        scores["delta_ppl_vs_bf16"] = round(float(scores["ppl"]) - base_ppl, 4)
        scores["activation_precision"] = "w4a16"
        del st_w4a16
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        st_w4a4, fwd_w4a4 = _run_streaming_forward(
            args.model,
            "nvfp4",
            model_dir=model_dir,
            bf16_dir=bf16_dir,
            token_seqs=token_seqs,
            device_str=args.device,
            nvfp4_layout=nvfp4_layout,
            quantize_activations=True,
        )
        s4 = _score_hiddens_exact(
            "nvfp4",
            st_w4a4,
            teacher_h,
            samples,
            token_seqs,
            bf16_dir=bf16_dir,
            model_dir=model_dir,
            device_str=args.device,
            cached_w_teacher=w_teacher_cpu,
            score_starts=score_starts,
        )
        w4a4_variant = {
            "applicable": True,
            "ppl": s4["ppl"],
            "delta_ppl_vs_bf16": round(float(s4["ppl"]) - base_ppl, 4),
            "kl_mean": s4["kl_mean"],
            "kl_p95": s4["kl_p95"],
            "top1_match_pct": s4["top1_match_pct"],
            "tech_zh_ppl": s4["tech_zh_ppl"],
            "python_code_ppl": s4["python_code_ppl"],
        }
        fwd_s = round(fwd_w4a16 + fwd_w4a4, 2)

    scores["w4a4_variant"] = w4a4_variant
    payload = {
        "schema_version": "bitloom.v2.offline_accuracy.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": args.model,
        "model_id": MODEL_SPECS[args.model]["chart_model_id"],
        "format": args.format,
        "format_id": FORMAT_TO_CHART_ID[args.format],
        "format_version": v2_info["format_version"] if v2_info else None,
        "gold_version": v2_info["gold_version"] if v2_info else None,
        "nvfp4_layout": nvfp4_layout,
        "eval_mode": resolved_eval_mode,
        "scored_token_starts_min_max": (
            [min(score_starts), max(score_starts)] if score_starts else [0, 0]
        ),
        "corpus_id": "builtin_multi_domain_v1",
        "corpus_samples": len(samples),
        "corpus_sha256": corpus_sha,
        "max_seq_len": int(args.max_seq_len),
        "forward_seconds": fwd_s,
        "provenance": provenance,
        "weights": ledger,
        "offline_accuracy": scores,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[v2-accuracy] {args.model}/{args.format}: PPL={scores['ppl']} "
        f"(dPPL={scores['delta_ppl_vs_bf16']:+.4f}), KL={scores['kl_mean']}, "
        f"Top1={scores['top1_match_pct']}%, GPU={ledger['gpu_resident_gib']} GiB",
        flush=True,
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified 3-model x 3-format Format v2 offline accuracy evaluator."
    )
    parser.add_argument("--model", choices=tuple(MODEL_SPECS.keys()), required=True)
    parser.add_argument(
        "--format", choices=("bf16", "nvfp4", "bitloom-v2", "bitloom-v3"), required=True
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--bf16-dir", type=Path, default=None)
    parser.add_argument("--teacher-cache", type=Path, default=None)
    parser.add_argument("--corpus", type=Path, default=Path(DEFAULT_CORPUS_JSON))
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-format-v2", action="store_true")
    parser.add_argument(
        "--nvfp4-layout",
        choices=("auto", "compressed-tensors", "modelopt"),
        default="auto",
    )
    parser.add_argument(
        "--eval-mode",
        choices=VALID_EVAL_MODES,
        default="auto",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_accuracy_eval(args)
    except FormatVersionGuardError as exc:
        print(f"[v2-accuracy] FORMAT V2 GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
