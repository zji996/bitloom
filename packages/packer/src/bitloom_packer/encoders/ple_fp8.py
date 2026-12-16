"""Diamond FP8 Host PLE N-gram embedding quantizer and incremental checkpoint upgrader.

Targets vLLM 0.35.0+'s native ``Qwen4ExpPLEFp8EmbeddingMethod`` contract:
- All ``*.ple_embedding.ngram_embedding.shard_*.weight`` tensors stored as ``F8_E4M3``
  (``float8_e4m3fn``), cutting Host PLE RAM/disk footprint in half (e.g. ``38.15 -> 19.07 GiB``)
  so pinned UVA/DMA host allocation succeeds on 64 GiB hosts and unlocks native ``FULL`` CUDA
  Graphs.
- One global scalar scale tensor per PLE table prefix:
  ``<prefix>.weight_scale`` stored as ``F32`` with shape ``[1]``, where
  ``weight_scale = float32(max_abs / 448.0)`` (or ``1.0`` when ``max_abs == 0.0``),
  matching ``dequantize``: ``embeddings.to(output_dtype) * weight_scale.to(output_dtype)``.
- ``config.json`` sets ``text_config["ple_embedding_dtype"] = "float8_e4m3fn"``
  (or top-level ``ple_embedding_dtype`` for non-VLM configs).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bitloom_packer.encoders._ckpt_config import _AUX_COPY_SUFFIXES, _AUX_SKIP_FILENAMES
from bitloom_packer.encoders.bitmap_fp8 import (
    float32_to_fp8_e4m3_u8_numpy,
    fp8_e4m3_u8_to_float32_numpy,
)
from bitloom_packer.encoders.checkpoint import resolve_pack_device
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    discover_safetensors_shards,
    iter_loaded_safetensors,
    iter_safetensors_entries,
    load_safetensor_raw_bytes,
)

FP8_E4M3_MAX: float = 448.0
PLE_DTYPE_FP8: str = "fp8"
PLE_DTYPE_BF16: str = "bf16"
VALID_PLE_DTYPES: tuple[str, ...] = (PLE_DTYPE_FP8, PLE_DTYPE_BF16)
PLE_EMBEDDING_DTYPE_CONFIG_VALUE: str = "float8_e4m3fn"
PLE_WEIGHT_SCALE_SUFFIX: str = "weight_scale"

_PLE_SHARD_RE = re.compile(r"^(.*ngram_embedding)\.shard_(\d+)\.weight$")


def normalize_ple_dtype(ple_dtype: str) -> str:
    """Validate and normalize ``--ple-dtype`` to ``'fp8'`` or ``'bf16'``."""
    norm = str(ple_dtype).strip().lower()
    if norm in ("fp8", "float8", "float8_e4m3fn", "f8_e4m3"):
        return PLE_DTYPE_FP8
    if norm in ("bf16", "bfloat16"):
        return PLE_DTYPE_BF16
    raise ValueError(f"unsupported ple_dtype {ple_dtype!r}; expected one of {VALID_PLE_DTYPES!r}")


def is_ple_ngram_shard_tensor(name: str) -> bool:
    """Return True if *name* is a PLE N-gram shard weight tensor."""
    return _PLE_SHARD_RE.match(name) is not None


def split_ple_ngram_shard_name(name: str) -> tuple[str, int] | None:
    """Return ``(table_prefix, shard_index)`` for a PLE N-gram shard weight tensor."""
    m = _PLE_SHARD_RE.match(name)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def ple_weight_scale_name(table_prefix: str) -> str:
    """Return the vLLM-expected global scale tensor name for a PLE N-gram table prefix."""
    return f"{table_prefix}.{PLE_WEIGHT_SCALE_SUFFIX}"


def apply_ple_fp8_hf_config(hf_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a deep copy of *hf_config* with ``ple_embedding_dtype='float8_e4m3fn'``."""
    cfg = copy.deepcopy(dict(hf_config)) if hf_config is not None else {}
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        text_cfg["ple_embedding_dtype"] = PLE_EMBEDDING_DTYPE_CONFIG_VALUE
    else:
        cfg["ple_embedding_dtype"] = PLE_EMBEDDING_DTYPE_CONFIG_VALUE
    return cfg


def dequantize_ple_fp8_numpy(q_u8: np.ndarray, weight_scale: float | np.ndarray) -> np.ndarray:
    """Dequantize ``F8_E4M3`` uint8 codes with scalar ``weight_scale`` to float32.

    Matches vLLM ``Qwen4ExpPLEFp8EmbeddingMethod.dequantize``:
    ``embeddings.to(output_dtype) * weight_scale.to(output_dtype)``.
    """
    scale_f32 = np.float32(np.asarray(weight_scale, dtype=np.float32).reshape(-1)[0])
    return fp8_e4m3_u8_to_float32_numpy(q_u8) * scale_f32


def quantize_ple_shard_fp8_numpy(
    arr: np.ndarray,
    weight_scale: float,
) -> tuple[np.ndarray, float, float, float]:
    """Quantize a single PLE shard to ``F8_E4M3`` ``uint8`` and compute exact power metrics.

    Returns ``(q_u8, signal_power, noise_power, max_abs_err)``.
    """
    x = np.ascontiguousarray(arr, dtype=np.float32)
    scale_f32 = np.float32(weight_scale)
    if float(scale_f32) == 0.0:
        q_u8 = np.zeros(x.shape, dtype=np.uint8)
        recon = np.zeros_like(x)
    else:
        scaled = np.clip(x / scale_f32, np.float32(-FP8_E4M3_MAX), np.float32(FP8_E4M3_MAX))
        q_u8 = float32_to_fp8_e4m3_u8_numpy(scaled)
        recon = fp8_e4m3_u8_to_float32_numpy(q_u8) * scale_f32
    diff = x - recon
    sig_pow = float(np.sum(x.astype(np.float64) ** 2))
    noise_pow = float(np.sum(diff.astype(np.float64) ** 2))
    max_err = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
    return q_u8, sig_pow, noise_pow, max_err


def _compute_sqnr_db(sig_pow: float, noise_pow: float) -> float:
    if sig_pow <= 0.0:
        return float("inf") if noise_pow <= 0.0 else 0.0
    if noise_pow <= 0.0:
        return float("inf")
    return float(10.0 * math.log10(sig_pow / noise_pow))


def _entry_max_abs(entry: SafetensorEntry, *, resolved_device: str) -> float:
    """Stream-load a single safetensors entry and return its exact ``max(abs(x))``."""
    if resolved_device != "cpu":
        import torch  # noqa: PLC0415

        raw = load_safetensor_raw_bytes(entry)
        if entry.dtype == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(
                device=resolved_device, dtype=torch.float32
            )
            val = float(t.abs().max().item()) if t.numel() > 0 else 0.0
            del t
            return val
        if entry.dtype == "F16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float16).to(
                device=resolved_device, dtype=torch.float32
            )
            val = float(t.abs().max().item()) if t.numel() > 0 else 0.0
            del t
            return val
        if entry.dtype == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).to(device=resolved_device)
            val = float(t.abs().max().item()) if t.numel() > 0 else 0.0
            del t
            return val

    ((_, arr),) = list(iter_loaded_safetensors([entry]))
    if arr.size == 0:
        return 0.0
    return float(np.max(np.abs(arr)))


def _quantize_entry_fp8(
    entry: SafetensorEntry,
    weight_scale: float,
    *,
    resolved_device: str,
) -> tuple[np.ndarray, float, float, float]:
    """Load one PLE shard entry and quantize it to ``F8_E4M3`` uint8."""
    if resolved_device != "cpu" and entry.dtype in ("BF16", "F16", "F32"):
        import torch  # noqa: PLC0415

        raw = load_safetensor_raw_bytes(entry)
        dtype_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
        }
        t = (
            torch.frombuffer(bytearray(raw), dtype=dtype_map[entry.dtype])
            .reshape(entry.shape)
            .to(device=resolved_device, dtype=torch.float32)
        )
        scale_f32 = float(np.float32(weight_scale))
        if scale_f32 == 0.0:
            q_u8_t = torch.zeros(entry.shape, dtype=torch.uint8, device=resolved_device)
            recon = torch.zeros_like(t)
        else:
            scaled = torch.clamp(t / scale_f32, -FP8_E4M3_MAX, FP8_E4M3_MAX)
            q_f8 = scaled.to(torch.float8_e4m3fn)
            q_u8_t = q_f8.view(torch.uint8)
            recon = q_f8.to(torch.float32) * scale_f32
            del scaled, q_f8
        diff = t - recon
        sig_pow = float(torch.sum(t.double() * t.double()).item())
        noise_pow = float(torch.sum(diff.double() * diff.double()).item())
        max_err = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        q_u8 = q_u8_t.cpu().numpy()
        del t, recon, diff, q_u8_t
        return q_u8, sig_pow, noise_pow, max_err

    ((_, arr),) = list(iter_loaded_safetensors([entry]))
    return quantize_ple_shard_fp8_numpy(arr, weight_scale)


def pack_ple_shards_fp8_streaming(
    ple_entries: Sequence[SafetensorEntry],
    shard_writer: ShardedSafetensorsWriter,
    *,
    device: str = "cpu",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Two-pass streaming Diamond FP8 quantization for PLE N-gram shard tensors.

    Pass 1 scans all shards per PLE table prefix to find the exact global ``max_abs`` and
    computes ``weight_scale = float32(max_abs / 448.0)`` (or ``1.0`` when ``max_abs == 0``).
    Pass 2 quantizes each shard to ``F8_E4M3`` (``float8_e4m3fn``), streams it into
    *shard_writer*, and emits ``<prefix>.weight_scale`` (``F32 [1]``).
    """
    resolved_device = resolve_pack_device(device)
    groups: dict[str, list[tuple[int, SafetensorEntry]]] = {}
    passthrough_others: list[SafetensorEntry] = []

    for entry in ple_entries:
        parsed = split_ple_ngram_shard_name(entry.name)
        if parsed is None:
            passthrough_others.append(entry)
            continue
        prefix, shard_idx = parsed
        groups.setdefault(prefix, []).append((shard_idx, entry))

    if not groups:
        raise ValueError("No PLE N-gram shard tensors (*.ngram_embedding.shard_*.weight) provided")

    total_orig_bytes = 0
    total_packed_bytes = 0
    total_sig_pow = 0.0
    total_noise_pow = 0.0
    global_max_abs_err = 0.0
    min_shard_sqnr_db: float | None = None
    max_shard_sqnr_db: float | None = None
    scale_tensors: dict[str, float] = {}
    written_tensor_names: list[str] = []
    group_reports: list[dict[str, Any]] = []

    for prefix in sorted(groups):
        ordered = [entry for _, entry in sorted(groups[prefix], key=lambda item: item[0])]
        n_shards = len(ordered)

        # Pass 1: global max_abs across all shards in this PLE table.
        max_abs = 0.0
        for idx, entry in enumerate(ordered, start=1):
            shard_max = _entry_max_abs(entry, resolved_device=resolved_device)
            if shard_max > max_abs:
                max_abs = shard_max
            if progress_callback is not None and (idx == 1 or idx == n_shards or idx % 32 == 0):
                progress_callback(
                    f"[PLE FP8 Pass 1/2] {prefix} shard {idx}/{n_shards} max_abs={max_abs:.6g}"
                )

        if max_abs > 0.0:
            weight_scale = float(np.float32(max_abs / FP8_E4M3_MAX))
        else:
            weight_scale = 1.0

        # Pass 2: quantize each shard to F8_E4M3 and stream into shard_writer.
        grp_orig_bytes = 0
        grp_packed_bytes = 0
        grp_sig_pow = 0.0
        grp_noise_pow = 0.0
        grp_max_err = 0.0
        grp_min_sqnr: float | None = None

        for idx, entry in enumerate(ordered, start=1):
            q_u8, sig_pow, noise_pow, max_err = _quantize_entry_fp8(
                entry, weight_scale, resolved_device=resolved_device
            )
            shard_sqnr = _compute_sqnr_db(sig_pow, noise_pow)
            shard_writer.add_arrays(
                {entry.name: q_u8},
                dtype_overrides={entry.name: "F8_E4M3"},
                keep_group_together=False,
            )
            written_tensor_names.append(entry.name)

            orig_b = int(entry.data_offsets[1] - entry.data_offsets[0])
            packed_b = int(q_u8.nbytes)
            del q_u8

            grp_orig_bytes += orig_b
            grp_packed_bytes += packed_b
            grp_sig_pow += sig_pow
            grp_noise_pow += noise_pow
            if max_err > grp_max_err:
                grp_max_err = max_err
            if math.isfinite(shard_sqnr):
                if grp_min_sqnr is None or shard_sqnr < grp_min_sqnr:
                    grp_min_sqnr = shard_sqnr
                if min_shard_sqnr_db is None or shard_sqnr < min_shard_sqnr_db:
                    min_shard_sqnr_db = shard_sqnr
                if max_shard_sqnr_db is None or shard_sqnr > max_shard_sqnr_db:
                    max_shard_sqnr_db = shard_sqnr

            if progress_callback is not None and (idx == 1 or idx == n_shards or idx % 32 == 0):
                progress_callback(
                    f"[PLE FP8 Pass 2/2] {prefix} shard {idx}/{n_shards} "
                    f"sqnr={shard_sqnr:.2f}dB scale={weight_scale:.6g}"
                )

        scale_name = ple_weight_scale_name(prefix)
        scale_arr = np.array([weight_scale], dtype=np.float32)
        shard_writer.add_arrays({scale_name: scale_arr})
        written_tensor_names.append(scale_name)
        grp_packed_bytes += int(scale_arr.nbytes)
        scale_tensors[scale_name] = weight_scale

        total_orig_bytes += grp_orig_bytes
        total_packed_bytes += grp_packed_bytes
        total_sig_pow += grp_sig_pow
        total_noise_pow += grp_noise_pow
        if grp_max_err > global_max_abs_err:
            global_max_abs_err = grp_max_err

        grp_sqnr = _compute_sqnr_db(grp_sig_pow, grp_noise_pow)
        group_reports.append(
            {
                "prefix": prefix,
                "num_shards": n_shards,
                "max_abs": round(max_abs, 8),
                "weight_scale_tensor": scale_name,
                "weight_scale": weight_scale,
                "orig_bytes": grp_orig_bytes,
                "packed_bytes": grp_packed_bytes,
                "weighted_sqnr_db": round(grp_sqnr, 4) if math.isfinite(grp_sqnr) else None,
                "min_shard_sqnr_db": (round(grp_min_sqnr, 4) if grp_min_sqnr is not None else None),
                "max_abs_err": round(grp_max_err, 8),
            }
        )

    for other in passthrough_others:
        shard_writer.add_passthrough(other.name, other)
        written_tensor_names.append(other.name)
        b = int(other.data_offsets[1] - other.data_offsets[0])
        total_orig_bytes += b
        total_packed_bytes += b

    weighted_sqnr_db = _compute_sqnr_db(total_sig_pow, total_noise_pow)
    return {
        "ple_dtype": PLE_EMBEDDING_DTYPE_CONFIG_VALUE,
        "num_shards": sum(len(v) for v in groups.values()),
        "num_scale_tensors": len(scale_tensors),
        "scale_tensors": scale_tensors,
        "orig_bytes": total_orig_bytes,
        "packed_bytes": total_packed_bytes,
        "compression_ratio": (
            round(total_orig_bytes / total_packed_bytes, 4) if total_packed_bytes > 0 else 1.0
        ),
        "weighted_sqnr_db": (
            round(weighted_sqnr_db, 4) if math.isfinite(weighted_sqnr_db) else None
        ),
        "min_shard_sqnr_db": (
            round(min_shard_sqnr_db, 4) if min_shard_sqnr_db is not None else None
        ),
        "max_shard_sqnr_db": (
            round(max_shard_sqnr_db, 4) if max_shard_sqnr_db is not None else None
        ),
        "max_abs_err": round(global_max_abs_err, 8),
        "groups": group_reports,
        "tensor_names": written_tensor_names,
    }


def write_host_offload_ngram_entries(
    entries: Sequence[SafetensorEntry],
    shard_writer: ShardedSafetensorsWriter,
    *,
    ple_dtype: str,
    max_shard_bytes: int,
    device: str,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[int, list[str], dict[str, Any] | None]:
    """Write host-offloaded PLE N-gram entries as Diamond FP8 or passthrough BF16."""
    ple_dtype_norm = normalize_ple_dtype(ple_dtype)
    if (
        entries
        and ple_dtype_norm == PLE_DTYPE_FP8
        and any(is_ple_ngram_shard_tensor(e.name) for e in entries)
    ):
        if max_shard_bytes > 0:
            shard_writer.flush_shard()
        report = pack_ple_shards_fp8_streaming(
            entries,
            shard_writer,
            device=device,
            progress_callback=progress_callback,
        )
        return int(report["packed_bytes"]), list(report["tensor_names"]), report

    total_bytes = sum(int(e.data_offsets[1] - e.data_offsets[0]) for e in entries)
    names: list[str] = []
    if entries:
        if max_shard_bytes > 0 and shard_writer.total_bytes + total_bytes > max_shard_bytes:
            shard_writer.flush_shard()
        for entry in entries:
            shard_writer.add_passthrough(entry.name, entry)
            names.append(entry.name)
    return total_bytes, names, None


def ple_fp8_config_metadata(report: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return optional ``bitloom_config.metadata`` fields for a Diamond FP8 PLE report."""
    if report is None:
        return {}
    return {
        "host_offload_ple_dtype": report["ple_dtype"],
        "host_offload_ple_fp8": {k: v for k, v in report.items() if k != "tensor_names"},
    }


def ple_fp8_manifest_summary(report: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return optional ``pack_manifest.summary`` fields for a Diamond FP8 PLE report."""
    if report is None:
        return {}
    return {
        "ple_embedding_dtype": report["ple_dtype"],
        "ple_fp8_weighted_sqnr_db": report["weighted_sqnr_db"],
        "ple_fp8_min_shard_sqnr_db": report["min_shard_sqnr_db"],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def upgrade_checkpoint_ple_to_fp8(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    max_shard_size_gb: float = 5.0,
    device: str = "auto",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Incrementally upgrade an existing packed checkpoint's Host PLE shards to Diamond FP8.

    Pure GPU-resident safetensors shards are copied byte-for-byte untouched (preserving 100%
    identical SHA-256 hashes for incremental ModelScope/HF uploads), while all
    ``*.ngram_embedding.shard_*.weight`` tensors are quantized to ``F8_E4M3`` +
    ``<prefix>.weight_scale`` (``F32 [1]``) and ``config.json`` is updated with
    ``ple_embedding_dtype = "float8_e4m3fn"``.
    """
    src_path = Path(src_dir).expanduser().resolve()
    dst_path = Path(out_dir).expanduser().resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"source checkpoint directory not found: {src_path}")
    if src_path == dst_path:
        raise ValueError(f"out_dir ({dst_path}) must not equal src_dir ({src_path})")
    if not (math.isfinite(max_shard_size_gb) and max_shard_size_gb >= 0.0):
        raise ValueError(f"max_shard_size_gb must be >= 0.0, got {max_shard_size_gb}")

    all_entries = list(iter_safetensors_entries(src_path))
    ple_entries = [e for e in all_entries if is_ple_ngram_shard_tensor(e.name)]
    if not ple_entries:
        raise ValueError(f"No PLE N-gram shard tensors found in {src_path}")

    # Partition source shards into pure-GPU shards (byte-exact copy) vs shards containing PLE.
    discovered_shards = discover_safetensors_shards(src_path)
    entries_by_shard: dict[Path, list[SafetensorEntry]] = {}
    for entry in all_entries:
        entries_by_shard.setdefault(entry.shard_path.resolve(), []).append(entry)

    pure_gpu_shards: list[tuple[Path, list[SafetensorEntry]]] = []
    mixed_non_ple_entries: list[SafetensorEntry] = []
    for shard_path, _ in discovered_shards:
        resolved = shard_path.resolve()
        shard_entries = entries_by_shard.get(resolved, [])
        has_ple = any(is_ple_ngram_shard_tensor(e.name) for e in shard_entries)
        if not has_ple:
            pure_gpu_shards.append((resolved, shard_entries))
        else:
            for e in shard_entries:
                if not is_ple_ngram_shard_tensor(e.name) and not e.name.endswith(
                    f".{PLE_WEIGHT_SCALE_SUFFIX}"
                ):
                    mixed_non_ple_entries.append(e)

    dst_path.mkdir(parents=True, exist_ok=True)
    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))

    # Write mixed non-PLE entries (if any) and FP8 PLE shards into temporary staging shards.
    ple_staging_dir = dst_path / ".bitloom_ple_upgrade_tmp"
    if ple_staging_dir.exists():
        shutil.rmtree(ple_staging_dir)
    ple_staging_dir.mkdir(parents=True, exist_ok=True)

    shard_writer = ShardedSafetensorsWriter(
        ple_staging_dir,
        max_shard_bytes=max_shard_bytes,
        single_file_name="ple.safetensors",
    )
    try:
        for e in mixed_non_ple_entries:
            shard_writer.add_passthrough(e.name, e)
        if mixed_non_ple_entries and max_shard_bytes > 0:
            shard_writer.flush_shard()

        ple_report = pack_ple_shards_fp8_streaming(
            ple_entries,
            shard_writer,
            device=device,
            progress_callback=progress_callback,
        )
        new_files, _new_idx, new_tensor_bytes, new_weight_map = shard_writer.finalize()
    except Exception:
        shard_writer.cleanup()
        shutil.rmtree(ple_staging_dir, ignore_errors=True)
        raise

    # Assemble final numbered shards: pure GPU shards first (byte-exact), then new PLE shards.
    total_shards = len(pure_gpu_shards) + len(new_files)
    final_weights_files: list[str] = []
    final_weight_map: dict[str, str] = {}
    gpu_resident_bytes = 0
    reused_gpu_shards: list[dict[str, Any]] = []

    shard_num = 0
    for src_shard_path, shard_entries in pure_gpu_shards:
        shard_num += 1
        final_name = f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
        dst_shard = dst_path / final_name
        if progress_callback is not None:
            progress_callback(
                f"[GPU Shard Reuse {shard_num}/{len(pure_gpu_shards)}] "
                f"{src_shard_path.name} -> {final_name}"
            )
        shutil.copy2(src_shard_path, dst_shard)
        final_weights_files.append(final_name)
        for e in shard_entries:
            final_weight_map[e.name] = final_name
            gpu_resident_bytes += int(e.data_offsets[1] - e.data_offsets[0])
        reused_gpu_shards.append(
            {
                "source_file": src_shard_path.name,
                "target_file": final_name,
                "bytes": int(dst_shard.stat().st_size),
                "sha256": _sha256_file(dst_shard),
            }
        )

    new_file_rename: dict[str, str] = {}
    for rel_name in new_files:
        shard_num += 1
        final_name = f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
        src_new = ple_staging_dir / rel_name
        dst_new = dst_path / final_name
        shutil.move(str(src_new), str(dst_new))
        final_weights_files.append(final_name)
        new_file_rename[rel_name] = final_name

    shutil.rmtree(ple_staging_dir, ignore_errors=True)

    for tname, old_rel in new_weight_map.items():
        final_weight_map[tname] = new_file_rename[old_rel]

    total_checkpoint_tensor_bytes = gpu_resident_bytes + int(new_tensor_bytes)
    host_offload_ngram_bytes = int(ple_report["packed_bytes"])
    host_offload_ngram_shards = sorted(
        {final_weight_map[t] for t in ple_report["tensor_names"] if t in final_weight_map}
    )

    index_payload = {
        "metadata": {"total_size": total_checkpoint_tensor_bytes},
        "weight_map": dict(sorted(final_weight_map.items())),
    }
    (dst_path / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Copy all auxiliary files (tokenizer, custom python, license, tokenizer-compat/, etc.).
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".npz"}
    skip_aux = set(_AUX_SKIP_FILENAMES) | {"SHA256SUMS"}
    for item in sorted(src_path.iterdir()):
        if item.name.startswith(".") or item.name in skip_aux:
            continue
        if item.is_file():
            if item.suffix in weight_suffixes:
                continue
            if item.suffix in _AUX_COPY_SUFFIXES or item.name in {"LICENSE", "NOTICE"}:
                shutil.copy2(item, dst_path / item.name)
        elif item.is_dir():
            for sub in sorted(item.rglob("*")):
                if (
                    sub.is_file()
                    and not sub.name.startswith(".")
                    and sub.suffix not in weight_suffixes
                    and (sub.suffix in _AUX_COPY_SUFFIXES or sub.name in {"LICENSE", "NOTICE"})
                ):
                    rel = sub.relative_to(src_path)
                    target = dst_path / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sub, target)

    # Update config.json with ple_embedding_dtype = "float8_e4m3fn".
    src_cfg_path = src_path / "config.json"
    src_hf_cfg = (
        json.loads(src_cfg_path.read_text(encoding="utf-8")) if src_cfg_path.is_file() else {}
    )
    out_hf_cfg = apply_ple_fp8_hf_config(src_hf_cfg)
    (dst_path / "config.json").write_text(json.dumps(out_hf_cfg, indent=2) + "\n", encoding="utf-8")

    # Update bitloom_config.json metadata if present.
    src_bl_path = src_path / "bitloom_config.json"
    if src_bl_path.is_file():
        bl_cfg = json.loads(src_bl_path.read_text(encoding="utf-8"))
        meta = bl_cfg.setdefault("metadata", {})
        meta["weights_file"] = "model.safetensors.index.json"
        meta["weights_files"] = final_weights_files
        meta["weights_index_file"] = "model.safetensors.index.json"
        meta["gpu_resident_bytes"] = gpu_resident_bytes
        meta["host_offload_ngram_bytes"] = host_offload_ngram_bytes
        meta["host_offload_ngram_tensors"] = len(ple_report["tensor_names"])
        meta["host_offload_ngram_shards"] = host_offload_ngram_shards
        meta["host_offload_ple_dtype"] = PLE_EMBEDDING_DTYPE_CONFIG_VALUE
        meta["host_offload_ple_fp8"] = {k: v for k, v in ple_report.items() if k != "tensor_names"}
        (dst_path / "bitloom_config.json").write_text(
            json.dumps(bl_cfg, indent=2) + "\n", encoding="utf-8"
        )

    # Update pack_manifest.json if present (or create a compact manifest).
    src_manifest_path = src_path / "pack_manifest.json"
    if src_manifest_path.is_file():
        manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}
    manifest["output_dir"] = str(dst_path)
    manifest["weights_file"] = "model.safetensors.index.json"
    manifest["weights_files"] = final_weights_files
    manifest["weights_index_file"] = "model.safetensors.index.json"
    manifest["host_offload_ngram_shards"] = host_offload_ngram_shards
    manifest["ple_fp8"] = {k: v for k, v in ple_report.items() if k != "tensor_names"}
    summary = manifest.setdefault("summary", {})
    summary["gpu_resident_bytes"] = gpu_resident_bytes
    summary["host_offload_ngram_bytes"] = host_offload_ngram_bytes
    summary["host_offload_ngram_tensors"] = len(ple_report["tensor_names"])
    summary["total_checkpoint_tensor_bytes"] = total_checkpoint_tensor_bytes
    summary["ple_embedding_dtype"] = PLE_EMBEDDING_DTYPE_CONFIG_VALUE
    summary["ple_fp8_weighted_sqnr_db"] = ple_report["weighted_sqnr_db"]
    summary["ple_fp8_min_shard_sqnr_db"] = ple_report["min_shard_sqnr_db"]
    (dst_path / "pack_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "source_dir": str(src_path),
        "output_dir": str(dst_path),
        "weights_files": final_weights_files,
        "reused_gpu_shards": reused_gpu_shards,
        "host_offload_ngram_shards": host_offload_ngram_shards,
        "gpu_resident_bytes": gpu_resident_bytes,
        "host_offload_ngram_bytes": host_offload_ngram_bytes,
        "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
        "ple_fp8": {k: v for k, v in ple_report.items() if k != "tensor_names"},
    }


__all__ = [
    "FP8_E4M3_MAX",
    "PLE_DTYPE_BF16",
    "PLE_DTYPE_FP8",
    "PLE_EMBEDDING_DTYPE_CONFIG_VALUE",
    "PLE_WEIGHT_SCALE_SUFFIX",
    "VALID_PLE_DTYPES",
    "apply_ple_fp8_hf_config",
    "dequantize_ple_fp8_numpy",
    "is_ple_ngram_shard_tensor",
    "normalize_ple_dtype",
    "pack_ple_shards_fp8_streaming",
    "ple_weight_scale_name",
    "quantize_ple_shard_fp8_numpy",
    "split_ple_ngram_shard_name",
    "upgrade_checkpoint_ple_to_fp8",
    "write_host_offload_ngram_entries",
]
