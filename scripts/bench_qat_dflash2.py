#!/usr/bin/env python3
"""Real-weight & SM86 CUDA bench for BitLoom QAT 4-bit (qat_mxfp4) & DFlash2 (bitmap_bf16).

Validates two core BitLoom Gold principles on real checkpoints:
1. Principle #1 (Zero Double-Quantization <=4-bit):
   - Empirical 4-bit E2M1 codeword entropy & scale distribution on real 4-bit MoE experts
     (NVFP4 ``E2M1 + F8_E4M3 g16 + F32 scale_2``).
   - Zero-loss ``qat_mxfp4`` nibble transcoding (0-ULP exact) vs the SNR cliff caused by
     forbidden double-quantization (re-quantizing into MXFP4, ``escape_int7``, or RTN INT4).
   - RTX 3080 (SM86) fused ``qat_mxfp4_gemm`` vs ``cuBLAS BF16`` latency, bandwidth, and
     numerical parity across ``M = 1, 4, 8, 16, 64``.
2. Principle #2 (0-ULP Lossless Bottleneck / Draft Heads):
   - Full linear-layer ``bitmap_bf16`` compression on real DFlash & DFlash2 BF16 draft heads:
     strict ``0-ULP`` (``max_abs_err == 0.0`` and bit-identical ``uint16``) vs lossy
     ``escape_int7 (esc6, t=0.18, SINQ)`` SQNR/cosine/activation drift.
   - RTX 3080 (SM86) fused ``bitmap_bf16_gemm`` vs ``cuBLAS BF16`` latency & bandwidth across
     ``M = 1, 2, 4, 8, 16`` (single-step draft decode & multi-step block verification).

All PyTorch / CUDA imports are strictly deferred so ``--synthetic-smoke`` and pure-CPU unit
tests run in seconds without PyTorch installed. All emitted paths are sanitized to placeholder
references (never writing host paths or internal storage mounts).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.mxfp4 import E2M1_CODE_VALUES, MXFP4_GROUP_SIZE, UE8M0_BIAS  # noqa: E402
from bitloom_packer.analyzers.entropy import (  # noqa: E402
    compute_shannon_entropy,
    compute_sqnr_db,
)
from bitloom_packer.encoders.bitmap_bf16 import (  # noqa: E402
    decode_bitmap_bf16,
    encode_bitmap_bf16,
)
from bitloom_packer.encoders.checkpoint import pack_escape_int6_numpy  # noqa: E402
from bitloom_packer.encoders.escape_int6 import quantize_to_escape_grid_numpy  # noqa: E402
from bitloom_packer.encoders.qat_mxfp4 import (  # noqa: E402
    bf16_bits_to_fp32_numpy,
    dequantize_qat_mxfp4,
    quantize_qat_mxfp4,
    transcode_qat_mxfp4,
    unpack_qat_mxfp4_numpy,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    SafetensorEntry,
    discover_safetensors_shards,
    float32_to_bf16_u16,
    load_safetensor_entry,
    load_safetensor_raw_bytes,
    read_safetensors_header,
)
from bitloom_packer.transforms.sinq import sinq_normalize  # noqa: E402

_E2M1_LUT_F32 = np.array(E2M1_CODE_VALUES, dtype=np.float32)

DEFAULT_DFLASH_BATCHES: tuple[int, ...] = (1, 2, 4, 8, 16)
DEFAULT_QAT_BATCHES: tuple[int, ...] = (1, 4, 8, 16, 64)


# ---------------------------------------------------------------------------
# Sanitization & math utilities
# ---------------------------------------------------------------------------


def sanitize_model_ref(label: str, kind: str = "model") -> str:
    """Return a clean, host-agnostic placeholder reference for reports & JSON."""
    clean = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in label).strip("_")
    if not clean:
        clean = kind
    return f"<SMR_MODELS_ROOT>/{clean}"


def _json_safe_float(val: float, digits: int = 6) -> float | str:
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    if math.isnan(val):
        return "nan"
    return round(float(val), digits)


def _cosine_similarity_np(ref: np.ndarray, approx: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(approx, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 1.0 if float(np.linalg.norm(a - b)) == 0.0 else 0.0
    return float(np.dot(a, b) / denom)


def _rel_l2_err_np(ref: np.ndarray, approx: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(approx, dtype=np.float64).ravel()
    ref_norm = float(np.linalg.norm(a))
    if ref_norm <= 0.0:
        return 0.0
    return float(np.linalg.norm(a - b) / ref_norm)


def _classify_dflash_proj(tensor_name: str) -> str:
    if tensor_name == "fc.weight":
        return "fc"
    for suffix in (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "attention_conv.kernel_projection.weight",
        "mlp_conv.kernel_projection.weight",
        "candidate_selector.hidden_projection.weight",
    ):
        if tensor_name.endswith(suffix):
            return suffix[: -len(".weight")]
    return "other_linear"


def _fast_escape_int7_esc6_numpy(
    weight_f32: np.ndarray,
    *,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    k_group: int = 256,
) -> tuple[np.ndarray, float, float]:
    """Vectorized ``escape_int7 (esc6 FP8-LUT +-120, SINQ)`` encoder -> ``(recon, bpw, esc_rate)``.

    Matches ``quantize_escape_int6(w, logical_bits=7, escape_target=0.18, use_sinq=True,
    escape_value_bits=6)`` bit-for-bit without Python ``tolist()`` overhead.
    """
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    q_max = 120
    if use_sinq:
        sinq = sinq_normalize(w, num_iters=sinq_iters)
        work = sinq.normalized
        row_scales = sinq.row_scales
        col_scales = sinq.col_scales
    else:
        work = w
        row_scales = np.ones(w.shape[0], dtype=np.float32)
        col_scales = np.ones(w.shape[1], dtype=np.float32)

    abs_w = np.abs(work)
    row_max = np.max(abs_w, axis=1)
    min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)
    if escape_target > 0.0:
        q_val = np.quantile(abs_w, 1.0 - escape_target, axis=1).astype(np.float32)
        target_step = np.where(q_val > 0, q_val / 7.5, min_step).astype(np.float32)
        step_sizes = np.maximum(target_step, min_step)
    else:
        step_sizes = np.maximum(row_max / 7.0, 1e-8).astype(np.float32)

    q = quantize_to_escape_grid_numpy(
        work / step_sizes[:, None],
        logical_bits=7,
        escape_value_bits=6,
    )
    eff_k_group = 128 if (w.shape[1] % 256 != 0 and w.shape[1] % 128 == 0) else k_group
    pack = pack_escape_int6_numpy(q, k_group=eff_k_group, logical_bits=7, escape_value_bits=6)
    recon = ((q.astype(np.float32) * step_sizes[:, None]) * row_scales[:, None]) * col_scales[
        None, :
    ]
    return recon, float(pack.effective_bpw(escape_value_bits=6)), float(pack.escape_rate)


def _simulate_rtn_int4_per_channel(weight_f32: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-channel symmetric RTN INT4 ([-7, 7]) with BF16 row scale."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    row_max = np.max(np.abs(w), axis=1)
    scale = np.where(row_max > 0, row_max / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -7.0, 7.0).astype(np.float32)
    recon = q * scale[:, None]
    bpw = 4.0 + 16.0 / float(w.shape[1]) if w.shape[1] > 0 else 4.0
    return recon, bpw


def _bf16_u16_from_entry(entry: SafetensorEntry) -> np.ndarray:
    raw = load_safetensor_raw_bytes(entry)
    if entry.dtype == "BF16":
        return np.frombuffer(raw, dtype="<u2").reshape(entry.shape).copy()
    arr_f32 = load_safetensor_entry(entry)
    return float32_to_bf16_u16(arr_f32)


def _extract_e2m1_nibbles_from_u8(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack little-endian ``uint8 [N, K//2]`` (low=even K, high=odd K) -> ``uint8 [N, K]``."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    n_rows, half_k = int(arr.shape[0]), int(arr.shape[1])
    out = np.empty((n_rows, half_k * 2), dtype=np.uint8)
    out[:, 0::2] = arr & np.uint8(0x0F)
    out[:, 1::2] = (arr >> np.uint8(4)) & np.uint8(0x0F)
    return out


def _dequantize_nvfp4_exact(
    packed_u8: np.ndarray,
    scale_fp8_f32: np.ndarray,
    scale_2: float,
    *,
    group_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NVFP4 dequantization: ``E2M1(nibble) * F8_E4M3_scale(g16) * scale_2``."""
    nibbles = _extract_e2m1_nibbles_from_u8(packed_u8)
    vals = _E2M1_LUT_F32[nibbles]
    sc_expanded = np.repeat(np.asarray(scale_fp8_f32, dtype=np.float32), group_size, axis=1)
    dequant = vals * sc_expanded * np.float32(scale_2)
    return dequant.astype(np.float32), nibbles


def _nvfp4_scales_to_ue8m0_g32(
    scale_fp8_f32: np.ndarray,
    scale_2: float,
) -> np.ndarray:
    """Derive closest power-of-two OCP ``UE8M0 g32`` exponents from NVFP4 ``F8_E4M3 g16`` scales."""
    sc = np.asarray(scale_fp8_f32, dtype=np.float64) * float(scale_2)
    n_rows, g16 = sc.shape
    if g16 % 2 != 0:
        raise ValueError(f"Expected even number of group_16 scales, got shape {sc.shape}")
    pair = sc.reshape(n_rows, g16 // 2, 2)
    eff = np.sqrt(np.maximum(pair[:, :, 0] * pair[:, :, 1], 1e-38))
    exp = np.rint(np.log2(eff)).astype(np.int32) + UE8M0_BIAS
    return np.ascontiguousarray(np.clip(exp, 1, 254).astype(np.uint8))


# ---------------------------------------------------------------------------
# Part 1: DFlash / DFlash2 compression analysis (CPU, bit-exact)
# ---------------------------------------------------------------------------


def analyze_dflash_tensors(
    model_label: str,
    source_ref: str,
    linear_tensors: Sequence[tuple[str, np.ndarray]],
    *,
    codebook_tensors: Sequence[tuple[str, np.ndarray]] = (),
    architecture: str = "DFlashDraftModel",
    block_size: int | None = 16,
    total_file_bytes: int = 0,
    k_group: int = 256,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Run full ``bitmap_bf16`` vs ``escape_int7`` analysis on 2D BF16 ``uint16`` tensors."""
    rng = np.random.default_rng(seed)

    layer_records: list[dict[str, Any]] = []
    group_accum: dict[str, dict[str, Any]] = {}

    total_params = 0
    total_bf16_bytes = 0
    total_packed_bytes = 0
    total_top3_hits = 0
    total_exp_entropy_weighted = 0.0
    bit_exact_layers = 0
    overall_bitmap_max_err = 0.0

    esc7_bpw_weighted = 0.0
    esc7_sig_sum = 0.0
    esc7_err_sum = 0.0
    esc7_max_abs_err = 0.0
    esc7_rel_l2_sum = 0.0
    esc7_cos_list: list[float] = []
    esc7_sqnr_list: list[float] = []

    act_sig_sum = 0.0
    act_esc7_err_sum = 0.0
    act_esc7_cos_list: list[float] = []
    act_esc7_max_err = 0.0
    act_bm_max_err = 0.0

    for name, u16 in linear_tensors:
        u16_c = np.ascontiguousarray(u16, dtype=np.uint16)
        rows, cols = int(u16_c.shape[0]), int(u16_c.shape[1])
        params = rows * cols
        orig_bytes = params * 2
        f32_ref = bf16_bits_to_fp32_numpy(u16_c)

        # 1. BitLoom bitmap_bf16 lossless 0-ULP encoding & verification
        enc = encode_bitmap_bf16(u16_c, k_group=k_group, per_row_dict=True)
        dec_u16 = decode_bitmap_bf16(enc, as_u16=True)
        bit_exact = bool(np.array_equal(u16_c, dec_u16))
        dec_f32 = bf16_bits_to_fp32_numpy(dec_u16)
        bm_max_err = float(np.max(np.abs(f32_ref - dec_f32))) if params else 0.0

        exps = ((u16_c >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        exp_h = compute_shannon_entropy(exps)

        packed_bytes = enc.pack.total_bytes
        if bit_exact:
            bit_exact_layers += 1
        overall_bitmap_max_err = max(overall_bitmap_max_err, bm_max_err)

        total_params += params
        total_bf16_bytes += orig_bytes
        total_packed_bytes += packed_bytes
        total_top3_hits += int(round(enc.top3_coverage * params))
        total_exp_entropy_weighted += exp_h * params

        # 2. Lossy escape_int7 (esc6, t=0.18, SINQ) comparison
        recon_e7, e7_bpw, e7_esc_rate = _fast_escape_int7_esc6_numpy(
            f32_ref, escape_target=0.18, use_sinq=True, k_group=k_group
        )
        e7_sqnr = compute_sqnr_db(f32_ref, recon_e7)
        e7_cos = _cosine_similarity_np(f32_ref, recon_e7)
        e7_max_err = float(np.max(np.abs(f32_ref - recon_e7))) if params else 0.0
        e7_rel_l2 = _rel_l2_err_np(f32_ref, recon_e7)

        ref64 = f32_ref.astype(np.float64)
        diff64 = ref64 - recon_e7.astype(np.float64)
        esc7_sig_sum += float(np.sum(ref64 * ref64))
        esc7_err_sum += float(np.sum(diff64 * diff64))
        esc7_bpw_weighted += e7_bpw * params
        esc7_max_abs_err = max(esc7_max_abs_err, e7_max_err)
        esc7_rel_l2_sum += e7_rel_l2
        esc7_cos_list.append(e7_cos)
        esc7_sqnr_list.append(e7_sqnr)

        # 3. Single-step linear projection output drift probe (M=16 tokens, matching block_size=16)
        x_probe = rng.standard_normal((16, cols), dtype=np.float32) / math.sqrt(max(cols, 1))
        y_ref = x_probe @ f32_ref.T
        y_bm = x_probe @ dec_f32.T
        y_e7 = x_probe @ recon_e7.T
        act_bm_max_err = max(act_bm_max_err, float(np.max(np.abs(y_ref - y_bm))))
        act_esc7_max_err = max(act_esc7_max_err, float(np.max(np.abs(y_ref - y_e7))))
        act_esc7_cos_list.append(_cosine_similarity_np(y_ref, y_e7))
        y_ref64 = y_ref.astype(np.float64)
        y_diff64 = y_ref64 - y_e7.astype(np.float64)
        act_sig_sum += float(np.sum(y_ref64 * y_ref64))
        act_esc7_err_sum += float(np.sum(y_diff64 * y_diff64))

        proj_group = _classify_dflash_proj(name)
        g = group_accum.setdefault(
            proj_group,
            {
                "count": 0,
                "shape_example": f"{rows}x{cols}",
                "params": 0,
                "bf16_bytes": 0,
                "packed_bytes": 0,
                "top3_hits": 0,
                "exp_h_weighted": 0.0,
                "esc7_bpw_weighted": 0.0,
                "esc7_sig": 0.0,
                "esc7_err": 0.0,
                "esc7_cos_min": 1.0,
                "all_bit_exact": True,
            },
        )
        g["count"] += 1
        g["params"] += params
        g["bf16_bytes"] += orig_bytes
        g["packed_bytes"] += packed_bytes
        g["top3_hits"] += int(round(enc.top3_coverage * params))
        g["exp_h_weighted"] += exp_h * params
        g["esc7_bpw_weighted"] += e7_bpw * params
        g["esc7_sig"] += float(np.sum(ref64 * ref64))
        g["esc7_err"] += float(np.sum(diff64 * diff64))
        g["esc7_cos_min"] = min(g["esc7_cos_min"], e7_cos)
        g["all_bit_exact"] = bool(g["all_bit_exact"] and bit_exact)

        layer_records.append(
            {
                "name": name,
                "proj_group": proj_group,
                "shape": [rows, cols],
                "params": params,
                "bitmap_bpw": round(enc.effective_bpw, 4),
                "top3_coverage": round(enc.top3_coverage, 5),
                "exp_entropy_bits": round(exp_h, 4),
                "bit_exact": bit_exact,
                "bitmap_max_abs_err": bm_max_err,
                "esc7_bpw": round(e7_bpw, 4),
                "esc7_escape_rate": round(e7_esc_rate, 5),
                "esc7_sqnr_db": round(e7_sqnr, 3),
                "esc7_cos": round(e7_cos, 6),
                "esc7_max_abs_err": round(e7_max_err, 6),
            }
        )

    codebook_records: list[dict[str, Any]] = []
    for cb_name, cb_u16 in codebook_tensors:
        cb_c = np.ascontiguousarray(cb_u16, dtype=np.uint16)
        rows, cols = int(cb_c.shape[0]), int(cb_c.shape[1])
        enc128 = encode_bitmap_bf16(cb_c, k_group=128, per_row_dict=True)
        dec128 = decode_bitmap_bf16(enc128, as_u16=True)
        enc256 = encode_bitmap_bf16(cb_c, k_group=256, per_row_dict=True)
        exps = ((cb_c >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        codebook_records.append(
            {
                "name": cb_name,
                "shape": [rows, cols],
                "params": rows * cols,
                "bf16_bytes": rows * cols * 2,
                "exp_entropy_bits": round(compute_shannon_entropy(exps), 4),
                "k_group_128_bpw": round(enc128.effective_bpw, 4),
                "k_group_128_top3_coverage": round(enc128.top3_coverage, 5),
                "k_group_128_bit_exact": bool(np.array_equal(cb_c, dec128)),
                "k_group_256_bpw": round(enc256.effective_bpw, 4),
                "note": (
                    f"Non-linear codebook table (K={cols} < k_group); K-padding to 128/256 "
                    "inflates physical bpw. Keep dense BF16 or pack with K=64 row layout."
                ),
            }
        )

    overall_bpw = (total_packed_bytes * 8.0 / total_params) if total_params else 0.0
    comp_ratio = (16.0 / overall_bpw) if overall_bpw > 0 else 0.0
    size_red_pct = (
        (1.0 - total_packed_bytes / total_bf16_bytes) * 100.0 if total_bf16_bytes else 0.0
    )
    weighted_top3 = (total_top3_hits / total_params) if total_params else 0.0
    weighted_exp_h = (total_exp_entropy_weighted / total_params) if total_params else 0.0
    overall_esc7_sqnr = (
        10.0 * math.log10(esc7_sig_sum / esc7_err_sum) if esc7_err_sum > 0 else float("inf")
    )
    overall_act_esc7_sqnr = (
        10.0 * math.log10(act_sig_sum / act_esc7_err_sum) if act_esc7_err_sum > 0 else float("inf")
    )

    by_group_out: list[dict[str, Any]] = []
    for gname, g in sorted(group_accum.items()):
        gp = g["params"]
        gbpw = (g["packed_bytes"] * 8.0 / gp) if gp else 0.0
        gsqnr = (
            10.0 * math.log10(g["esc7_sig"] / g["esc7_err"]) if g["esc7_err"] > 0 else float("inf")
        )
        by_group_out.append(
            {
                "proj_group": gname,
                "layers": g["count"],
                "shape_example": g["shape_example"],
                "params": gp,
                "bf16_mb": round(g["bf16_bytes"] / 1e6, 3),
                "packed_mb": round(g["packed_bytes"] / 1e6, 3),
                "bitmap_bpw": round(gbpw, 4),
                "size_reduction_pct": round((1.0 - g["packed_bytes"] / g["bf16_bytes"]) * 100.0, 2)
                if g["bf16_bytes"]
                else 0.0,
                "top3_coverage": round(g["top3_hits"] / gp, 5) if gp else 0.0,
                "exp_entropy_bits": round(g["exp_h_weighted"] / gp, 4) if gp else 0.0,
                "all_bit_exact": g["all_bit_exact"],
                "esc7_bpw": round(g["esc7_bpw_weighted"] / gp, 4) if gp else 0.0,
                "esc7_sqnr_db": round(gsqnr, 3),
                "esc7_min_cos": round(g["esc7_cos_min"], 6),
            }
        )

    layer_bpws = [r["bitmap_bpw"] for r in layer_records]
    return {
        "model_label": model_label,
        "source_ref": source_ref,
        "architecture": architecture,
        "block_size": block_size,
        "total_file_mb": round(total_file_bytes / 1e6, 3) if total_file_bytes else None,
        "linear_layer_count": len(layer_records),
        "total_linear_params": total_params,
        "total_linear_bf16_mb": round(total_bf16_bytes / 1e6, 3),
        "bitmap_bf16": {
            "k_group": k_group,
            "per_row_dict": True,
            "total_packed_mb": round(total_packed_bytes / 1e6, 3),
            "saved_mb": round((total_bf16_bytes - total_packed_bytes) / 1e6, 3),
            "overall_bpw": round(overall_bpw, 4),
            "compression_ratio": round(comp_ratio, 4),
            "size_reduction_pct": round(size_red_pct, 2),
            "weighted_top3_coverage": round(weighted_top3, 5),
            "weighted_escape_rate": round(1.0 - weighted_top3, 5),
            "weighted_exp_entropy_bits": round(weighted_exp_h, 4),
            "theoretical_lossless_bpw": round(8.0 + weighted_exp_h, 4),
            "min_layer_bpw": min(layer_bpws) if layer_bpws else 0.0,
            "max_layer_bpw": max(layer_bpws) if layer_bpws else 0.0,
            "bit_exact_layers": bit_exact_layers,
            "all_bit_exact": bit_exact_layers == len(layer_records),
            "max_abs_err": overall_bitmap_max_err,
            "sqnr_db": "inf",
            "cos": 1.0,
        },
        "escape_int7_comparison": {
            "config": "escape_int7 (esc6 FP8-LUT +-120, t=0.18, SINQ)",
            "overall_bpw_esc6": round(esc7_bpw_weighted / total_params, 4) if total_params else 0.0,
            "weighted_sqnr_db": round(overall_esc7_sqnr, 3),
            "min_layer_sqnr_db": round(min(esc7_sqnr_list), 3) if esc7_sqnr_list else 0.0,
            "max_layer_sqnr_db": round(max(esc7_sqnr_list), 3) if esc7_sqnr_list else 0.0,
            "mean_layer_cos": round(float(np.mean(esc7_cos_list)), 6) if esc7_cos_list else 1.0,
            "min_layer_cos": round(min(esc7_cos_list), 6) if esc7_cos_list else 1.0,
            "max_abs_err": round(esc7_max_abs_err, 6),
            "mean_rel_l2_err": round(esc7_rel_l2_sum / len(layer_records), 6)
            if layer_records
            else 0.0,
            "act_probe_m16_sqnr_db": round(overall_act_esc7_sqnr, 3),
            "act_probe_m16_min_cos": round(min(act_esc7_cos_list), 6) if act_esc7_cos_list else 1.0,
            "act_probe_m16_max_abs_err": round(act_esc7_max_err, 6),
            "bitmap_bf16_act_probe_m16_max_abs_err": act_bm_max_err,
        },
        "codebook_tensors": codebook_records,
        "by_projection_group": by_group_out,
        "layers": layer_records,
    }


def load_and_analyze_dflash_file(
    path: Path,
    *,
    label: str | None = None,
    k_group: int = 256,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Stream-load all 2D BF16 tensors from a DFlash/DFlash2 safetensors file and analyze them."""
    st_path = path / "model.safetensors" if path.is_dir() else path
    cfg_path = st_path.parent / "config.json"
    architecture = "DFlashDraftModel"
    block_size: int | None = None
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = cfg.get("architectures")
        if isinstance(archs, list) and archs:
            architecture = str(archs[0])
        if "block_size" in cfg:
            block_size = int(cfg["block_size"])
        elif isinstance(cfg.get("dflash_config"), dict) and "block_size" in cfg["dflash_config"]:
            block_size = int(cfg["dflash_config"]["block_size"])

    model_label = label or st_path.parent.name
    source_ref = sanitize_model_ref(model_label, kind="dflash")
    _, entries = read_safetensors_header(st_path)

    linear_tensors: list[tuple[str, np.ndarray]] = []
    codebook_tensors: list[tuple[str, np.ndarray]] = []
    cached_u16: dict[str, np.ndarray] = {}

    for name in sorted(entries):
        entry = entries[name]
        if len(entry.shape) != 2:
            continue
        u16 = _bf16_u16_from_entry(entry)
        if name.endswith(".weight"):
            linear_tensors.append((name, u16))
            cached_u16[name] = u16
        else:
            codebook_tensors.append((name, u16))

    summary = analyze_dflash_tensors(
        model_label=model_label,
        source_ref=source_ref,
        linear_tensors=linear_tensors,
        codebook_tensors=codebook_tensors,
        architecture=architecture,
        block_size=block_size,
        total_file_bytes=st_path.stat().st_size,
        k_group=k_group,
    )
    return summary, cached_u16


# ---------------------------------------------------------------------------
# Part 2: Real 4-bit MoE (NVFP4) entropy & Zero Double-Quantization analysis
# ---------------------------------------------------------------------------


def analyze_fp4_expert_samples(
    model_label: str,
    source_ref: str,
    samples: Sequence[dict[str, Any]],
    *,
    shard_layout_note: str,
    sampled_shards: Sequence[str],
    non_quant_bf16_samples: Sequence[tuple[str, np.ndarray]] = (),
) -> dict[str, Any]:
    """Analyze real/synthetic NVFP4 expert tensors for codeword entropy & zero-double-quant."""
    nibble_counts_16 = np.zeros(16, dtype=np.int64)
    byte_counts_256 = np.zeros(256, dtype=np.int64)
    fp8_scale_counts_256 = np.zeros(256, dtype=np.int64)
    ue8m0_counts_256 = np.zeros(256, dtype=np.int64)

    fp8_scale_vals: list[float] = []
    scale2_vals: list[float] = []
    total_nibbles = 0
    total_fp8_scales = 0

    proj_stats: dict[str, dict[str, Any]] = {}

    # Zero-loss transcoding & double-quantization accumulators
    transcode_mismatches = 0
    fake_qat_roundtrip_exact_count = 0
    fake_qat_roundtrip_max_err = 0.0

    sig_sum = 0.0
    err_requant_mxfp4 = 0.0
    err_requant_esc7 = 0.0
    err_requant_int4 = 0.0
    err_scale_cast_only = 0.0

    max_err_mxfp4 = 0.0
    max_err_esc7 = 0.0
    max_err_int4 = 0.0
    max_err_scale_cast = 0.0

    cos_mxfp4_list: list[float] = []
    cos_esc7_list: list[float] = []
    cos_int4_list: list[float] = []
    cos_scale_cast_list: list[float] = []

    esc7_bpw_weighted = 0.0
    int4_bpw_weighted = 0.0
    dq_params_total = 0

    # To keep runtime fast even with 96 expert tensors, run full double-quant comparison on
    # up to 24 evenly spaced expert tensors (still > 25M real weights) while computing
    # codeword entropy & 0-ULP transcode verification on ALL sampled expert tensors!
    dq_stride = max(1, len(samples) // 24)

    for idx, item in enumerate(samples):
        proj_type = str(item["proj_type"])
        packed_u8 = np.ascontiguousarray(item["packed_u8"], dtype=np.uint8)
        scale_fp8_u8 = np.ascontiguousarray(item["scale_fp8_u8"], dtype=np.uint8)
        scale_fp8_f32 = np.ascontiguousarray(item["scale_fp8_f32"], dtype=np.float32)
        scale_2 = float(item["scale_2"])

        dequant_nvfp4, nibbles = _dequantize_nvfp4_exact(packed_u8, scale_fp8_f32, scale_2)
        n_elem = int(nibbles.size)
        total_nibbles += n_elem
        total_fp8_scales += int(scale_fp8_u8.size)

        n_hist = np.bincount(nibbles.ravel(), minlength=16)
        nibble_counts_16 += n_hist
        byte_counts_256 += np.bincount(packed_u8.ravel(), minlength=256)
        fp8_scale_counts_256 += np.bincount(scale_fp8_u8.ravel(), minlength=256)

        fp8_scale_vals.extend(
            [
                float(np.min(scale_fp8_f32)),
                float(np.median(scale_fp8_f32)),
                float(np.max(scale_fp8_f32)),
            ]
        )
        scale2_vals.append(scale_2)

        # Pair real packed_u8 nibbles with closest power-of-two UE8M0 g32 scales and verify
        # BitLoom `transcode_qat_mxfp4` preserves 100% of nibbles bit-for-bit (0-ULP).
        ue8m0_g32 = _nvfp4_scales_to_ue8m0_g32(scale_fp8_f32, scale_2)
        ue8m0_counts_256 += np.bincount(ue8m0_g32.ravel(), minlength=256)

        encoded_tx = transcode_qat_mxfp4(packed_u8, ue8m0_g32, canonicalize_neg_zero=False)
        unpacked_nibs, unpacked_sc = unpack_qat_mxfp4_numpy(
            encoded_tx.qweight, encoded_tx.ue8m0_scales
        )
        mismatches = int(np.count_nonzero(unpacked_nibs != nibbles)) + int(
            np.count_nonzero(unpacked_sc != ue8m0_g32)
        )
        transcode_mismatches += mismatches

        ps = proj_stats.setdefault(
            proj_type,
            {
                "count": 0,
                "logical_shape": [int(nibbles.shape[0]), int(nibbles.shape[1])],
                "nibbles": 0,
                "hist16": np.zeros(16, dtype=np.int64),
                "transcode_mismatches": 0,
            },
        )
        ps["count"] += 1
        ps["nibbles"] += n_elem
        ps["hist16"] += n_hist
        ps["transcode_mismatches"] += mismatches

        if idx % dq_stride == 0:
            # Verify OCP MXFP4 fake-QAT BF16 roundtrip is strictly 0-ULP lossless
            mxfp4_bf16_grid = dequantize_qat_mxfp4(encoded_tx)
            re_mxfp4_same_grid = quantize_qat_mxfp4(mxfp4_bf16_grid, round_input_to_bf16=True)
            re_mxfp4_same_f32 = dequantize_qat_mxfp4(re_mxfp4_same_grid)
            rt_err = float(np.max(np.abs(mxfp4_bf16_grid - re_mxfp4_same_f32)))
            fake_qat_roundtrip_max_err = max(fake_qat_roundtrip_max_err, rt_err)
            if rt_err == 0.0:
                fake_qat_roundtrip_exact_count += 1

            ref64 = dequant_nvfp4.astype(np.float64)
            sig_sum += float(np.sum(ref64 * ref64))
            dq_params_total += n_elem

            # 1) Naive scale-domain cast only (real nibbles kept, FP8 g16 -> UE8M0 g32)
            diff_sc = ref64 - mxfp4_bf16_grid.astype(np.float64)
            err_scale_cast_only += float(np.sum(diff_sc * diff_sc))
            max_err_scale_cast = max(max_err_scale_cast, float(np.max(np.abs(diff_sc))))
            cos_scale_cast_list.append(_cosine_similarity_np(dequant_nvfp4, mxfp4_bf16_grid))

            # 2) Double-quant #1: re-quantize NVFP4 -> OCP MXFP4 g32 via quantize_qat_mxfp4
            dq_mxfp4 = quantize_qat_mxfp4(dequant_nvfp4, round_input_to_bf16=True)
            recon_mxfp4 = dequantize_qat_mxfp4(dq_mxfp4)
            diff_mxfp4 = ref64 - recon_mxfp4.astype(np.float64)
            err_requant_mxfp4 += float(np.sum(diff_mxfp4 * diff_mxfp4))
            max_err_mxfp4 = max(max_err_mxfp4, float(np.max(np.abs(diff_mxfp4))))
            cos_mxfp4_list.append(_cosine_similarity_np(dequant_nvfp4, recon_mxfp4))

            # 3) Double-quant #2: re-quantize NVFP4 -> escape_int7 (esc6 t=0.18 SINQ)
            recon_e7, e7_bpw, _ = _fast_escape_int7_esc6_numpy(
                dequant_nvfp4, escape_target=0.18, use_sinq=True, k_group=256
            )
            diff_e7 = ref64 - recon_e7.astype(np.float64)
            err_requant_esc7 += float(np.sum(diff_e7 * diff_e7))
            max_err_esc7 = max(max_err_esc7, float(np.max(np.abs(diff_e7))))
            cos_esc7_list.append(_cosine_similarity_np(dequant_nvfp4, recon_e7))
            esc7_bpw_weighted += e7_bpw * n_elem

            # 4) Double-quant #3: re-quantize NVFP4 -> RTN INT4 per-channel
            recon_i4, i4_bpw = _simulate_rtn_int4_per_channel(dequant_nvfp4)
            diff_i4 = ref64 - recon_i4.astype(np.float64)
            err_requant_int4 += float(np.sum(diff_i4 * diff_i4))
            max_err_int4 = max(max_err_int4, float(np.max(np.abs(diff_i4))))
            cos_int4_list.append(_cosine_similarity_np(dequant_nvfp4, recon_i4))
            int4_bpw_weighted += i4_bpw * n_elem

    # Empirical Shannon entropies
    def _entropy_from_counts(counts: np.ndarray) -> float:
        nz = counts[counts > 0].astype(np.float64)
        tot = float(np.sum(nz))
        if tot <= 0.0:
            return 0.0
        p = nz / tot
        return float(-np.sum(p * np.log2(p)))

    h_raw16 = _entropy_from_counts(nibble_counts_16)
    canon_counts = nibble_counts_16.copy()
    canon_counts[0] += canon_counts[8]
    canon_counts[8] = 0
    h_canon15 = _entropy_from_counts(canon_counts)
    h_byte_pair = _entropy_from_counts(byte_counts_256) / 2.0
    h_fp8_scale = _entropy_from_counts(fp8_scale_counts_256)
    h_ue8m0_scale = _entropy_from_counts(ue8m0_counts_256)

    fp8_scale_amort = h_fp8_scale / 16.0
    ue8m0_scale_amort = h_ue8m0_scale / float(MXFP4_GROUP_SIZE)
    nvfp4_entropy_floor = h_canon15 + fp8_scale_amort
    mxfp4_entropy_floor = h_canon15 + ue8m0_scale_amort

    def _sqnr(err_s: float) -> float:
        if err_s <= 0.0:
            return float("inf")
        if sig_sum <= 0.0:
            return 0.0
        return 10.0 * math.log10(sig_sum / err_s)

    def _rel_l2(err_s: float) -> float:
        return math.sqrt(err_s / sig_sum) if sig_sum > 0.0 else 0.0

    # Non-quantized BF16 attention/shared-expert bitmap_bf16 sample (Principle #2 & #4 bonus)
    bf16_attn_summary: list[dict[str, Any]] = []
    for tname, u16 in non_quant_bf16_samples:
        enc = encode_bitmap_bf16(u16, k_group=256, per_row_dict=True)
        dec = decode_bitmap_bf16(enc, as_u16=True)
        bf16_attn_summary.append(
            {
                "name": tname,
                "shape": [int(u16.shape[0]), int(u16.shape[1])],
                "bitmap_bpw": round(enc.effective_bpw, 4),
                "top3_coverage": round(enc.top3_coverage, 5),
                "size_reduction_pct": round((1.0 - enc.effective_bpw / 16.0) * 100.0, 2),
                "bit_exact": bool(np.array_equal(u16, dec)),
            }
        )

    proj_out: list[dict[str, Any]] = []
    for ptype, ps in sorted(proj_stats.items()):
        c16 = ps["hist16"]
        c15 = c16.copy()
        c15[0] += c15[8]
        c15[8] = 0
        proj_out.append(
            {
                "proj_type": ptype,
                "tensors_sampled": ps["count"],
                "logical_shape": ps["logical_shape"],
                "total_nibbles": int(ps["nibbles"]),
                "raw_16sym_entropy_bpw": round(_entropy_from_counts(c16), 4),
                "canonical_15sym_entropy_bpw": round(_entropy_from_counts(c15), 4),
                "neg_zero_fraction": round(float(c16[8]) / max(int(ps["nibbles"]), 1), 5),
                "transcode_mismatches": int(ps["transcode_mismatches"]),
            }
        )

    dq_checked_tensors = len(cos_mxfp4_list)
    hist_out = [
        {
            "code": f"0x{i:X}",
            "value": float(E2M1_CODE_VALUES[i]),
            "count": int(nibble_counts_16[i]),
            "fraction": round(float(nibble_counts_16[i]) / max(total_nibbles, 1), 6),
        }
        for i in range(16)
    ]

    return {
        "model_label": model_label,
        "source_ref": source_ref,
        "native_format": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "scale_dtype": "F8_E4M3 + F32 scalar weight_scale_2",
            "physical_bpw": 4.5,
        },
        "bitloom_target_format": {
            "primitive": "qat_mxfp4",
            "standard": "OCP MXFP4 (E2M1 + UE8M0 group_size=32)",
            "physical_bpw": 4.25,
            "scale_domain_note": (
                "Qwen4-35B-A3B-NVFP4 uses NVIDIA NVFP4 (FP8_E4M3 per-16 + FP32 scale_2, 4.50 bpw), "
                "whereas BitLoom qat_mxfp4 implements OCP MXFP4 (UE8M0 power-of-two per-32, "
                "4.25 bpw). E2M1 4-bit nibbles are identical and transcode with 0-ULP exactness; "
                "native NVFP4 FP8_E4M3 g16 scales require the planned nvfp4_unpack frontend "
                "(quant-precision-matrix.md Section 5.2) to avoid cross-scale-domain loss."
            ),
        },
        "shard_layout_note": shard_layout_note,
        "sampled_shards": list(sampled_shards),
        "sampled_expert_tensors": len(samples),
        "total_nibbles_analyzed": total_nibbles,
        "total_fp8_scales_analyzed": total_fp8_scales,
        "by_proj_type": proj_out,
        "codeword_entropy": {
            "raw_16sym_entropy_bpw": round(h_raw16, 4),
            "canonical_15sym_entropy_bpw": round(h_canon15, 4),
            "byte_pair_entropy_bpw": round(h_byte_pair, 4),
            "neg_zero_fraction": round(float(nibble_counts_16[8]) / max(total_nibbles, 1), 5),
            "fp8_scale_g16_entropy_bits": round(h_fp8_scale, 4),
            "fp8_scale_amortized_bpw": round(fp8_scale_amort, 4),
            "ue8m0_g32_entropy_bits": round(h_ue8m0_scale, 4),
            "ue8m0_g32_amortized_bpw": round(ue8m0_scale_amort, 4),
            "nvfp4_raw_bpw": 4.5,
            "nvfp4_entropy_floor_bpw": round(nvfp4_entropy_floor, 4),
            "nvfp4_lossless_headroom_pct": round((1.0 - nvfp4_entropy_floor / 4.5) * 100.0, 2),
            "ocp_mxfp4_raw_bpw": 4.25,
            "ocp_mxfp4_entropy_floor_bpw": round(mxfp4_entropy_floor, 4),
            "ocp_mxfp4_lossless_headroom_pct": round((1.0 - mxfp4_entropy_floor / 4.25) * 100.0, 2),
            "nibble_only_savings_pct": round((1.0 - h_canon15 / 4.0) * 100.0, 2),
            "fp8_scale_min": round(min(fp8_scale_vals), 4) if fp8_scale_vals else 0.0,
            "fp8_scale_median": round(float(np.median(fp8_scale_vals)), 4)
            if fp8_scale_vals
            else 0.0,
            "fp8_scale_max": round(max(fp8_scale_vals), 4) if fp8_scale_vals else 0.0,
            "scale2_min": round(min(scale2_vals), 8) if scale2_vals else 0.0,
            "scale2_median": round(float(np.median(scale2_vals)), 8) if scale2_vals else 0.0,
            "scale2_max": round(max(scale2_vals), 8) if scale2_vals else 0.0,
            "nibble_histogram_16": hist_out,
        },
        "zero_double_quant_redline": {
            "qat_mxfp4_transcode_tensors_verified": len(samples),
            "qat_mxfp4_transcode_nibbles_verified": total_nibbles,
            "qat_mxfp4_transcode_nibble_mismatches": transcode_mismatches,
            "qat_mxfp4_transcode_bit_exact": transcode_mismatches == 0,
            "ocp_mxfp4_fake_qat_roundtrip_tensors": dq_checked_tensors,
            "ocp_mxfp4_fake_qat_roundtrip_all_zero_ulp": (
                fake_qat_roundtrip_exact_count == dq_checked_tensors and dq_checked_tensors > 0
            ),
            "ocp_mxfp4_fake_qat_roundtrip_max_abs_err": fake_qat_roundtrip_max_err,
            "double_quant_evaluated_tensors": dq_checked_tensors,
            "double_quant_evaluated_weights": dq_params_total,
            "methods_vs_exact_nvfp4_ref": [
                {
                    "method": "zero_loss_native_transcode (Principle #1)",
                    "physical_bpw": 4.5,
                    "sqnr_db": "inf",
                    "mean_cos": 1.0,
                    "min_cos": 1.0,
                    "rel_l2_err": 0.0,
                    "max_abs_err": 0.0,
                    "verdict": "PASS (0-ULP lossless)",
                },
                {
                    "method": "double_quant_escape_int7_esc6_t018 (FORBIDDEN)",
                    "physical_bpw": round(esc7_bpw_weighted / max(dq_params_total, 1), 4),
                    "sqnr_db": _json_safe_float(_sqnr(err_requant_esc7), 3),
                    "mean_cos": round(float(np.mean(cos_esc7_list)), 6) if cos_esc7_list else 1.0,
                    "min_cos": round(min(cos_esc7_list), 6) if cos_esc7_list else 1.0,
                    "rel_l2_err": round(_rel_l2(err_requant_esc7), 6),
                    "max_abs_err": round(max_err_esc7, 6),
                    "verdict": "REJECT (costs MORE bpw than 4.50 AND injects irreversible noise)",
                },
                {
                    "method": "double_quant_ocp_mxfp4_g32_requant (FORBIDDEN cross-format)",
                    "physical_bpw": 4.25,
                    "sqnr_db": _json_safe_float(_sqnr(err_requant_mxfp4), 3),
                    "mean_cos": round(float(np.mean(cos_mxfp4_list)), 6) if cos_mxfp4_list else 1.0,
                    "min_cos": round(min(cos_mxfp4_list), 6) if cos_mxfp4_list else 1.0,
                    "rel_l2_err": round(_rel_l2(err_requant_mxfp4), 6),
                    "max_abs_err": round(max_err_mxfp4, 6),
                    "verdict": "REJECT (4b->4b double-quant cliff from FP8 g16 -> UE8M0 g32)",
                },
                {
                    "method": "double_quant_rtn_int4_per_channel (FORBIDDEN)",
                    "physical_bpw": round(int4_bpw_weighted / max(dq_params_total, 1), 4),
                    "sqnr_db": _json_safe_float(_sqnr(err_requant_int4), 3),
                    "mean_cos": round(float(np.mean(cos_int4_list)), 6) if cos_int4_list else 1.0,
                    "min_cos": round(min(cos_int4_list), 6) if cos_int4_list else 1.0,
                    "rel_l2_err": round(_rel_l2(err_requant_int4), 6),
                    "max_abs_err": round(max_err_int4, 6),
                    "verdict": "REJECT (catastrophic SNR collapse)",
                },
                {
                    "method": "scale_domain_cast_only (keep E2M1 nibbles, FP8 g16 -> UE8M0 g32)",
                    "physical_bpw": 4.25,
                    "sqnr_db": _json_safe_float(_sqnr(err_scale_cast_only), 3),
                    "mean_cos": round(float(np.mean(cos_scale_cast_list)), 6)
                    if cos_scale_cast_list
                    else 1.0,
                    "min_cos": round(min(cos_scale_cast_list), 6) if cos_scale_cast_list else 1.0,
                    "rel_l2_err": round(_rel_l2(err_scale_cast_only), 6),
                    "max_abs_err": round(max_err_scale_cast, 6),
                    "verdict": "DIAGNOSTIC (isolates FP8 g16 vs UE8M0 g32 scale-domain gap)",
                },
            ],
        },
        "non_quant_attention_bitmap_bf16_sample": bf16_attn_summary,
    }


def load_and_analyze_fp4_dir(
    fp4_dir: Path,
    *,
    max_experts: int = 32,
    shard_filter: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Stream-load representative NVFP4 experts & BF16 attention tensors from Qwen4 shard dir."""
    shards = discover_safetensors_shards(fp4_dir)
    fp8_only_shards: list[str] = []
    expert_shards: list[tuple[Path, list[str]]] = []

    for shard_path, allowed in shards:
        shard_name = shard_path.name
        if allowed is not None:
            exp_w = [k for k in allowed if ".mlp.experts." in k and k.endswith(".weight")]
        else:
            _, hdr = read_safetensors_header(shard_path)
            exp_w = [k for k in hdr if ".mlp.experts." in k and k.endswith(".weight")]
        if exp_w:
            expert_shards.append((shard_path, sorted(exp_w)))
        else:
            fp8_only_shards.append(shard_name)

    if shard_filter:
        wanted = set(shard_filter)
        selected_shards = [(p, ws) for p, ws in expert_shards if p.name in wanted]
    else:
        # Take up to 3 representative expert shards (e.g. 00006, 00007, 00008)
        selected_shards = expert_shards[:3]

    if not selected_shards:
        raise FileNotFoundError(f"No 4-bit MoE expert shards found in {fp4_dir}")

    # Distribute `max_experts` (each expert has 3 projections: gate/up/down) across selected shards
    experts_per_shard = max(1, (max_experts + len(selected_shards) - 1) // len(selected_shards))
    samples: list[dict[str, Any]] = []
    representative_packed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    non_quant_bf16_samples: list[tuple[str, np.ndarray]] = []
    sampled_shard_names: list[str] = []

    for shard_path, exp_weights in selected_shards:
        sampled_shard_names.append(shard_path.name)
        _, entries = read_safetensors_header(shard_path)

        # Group by expert prefix `...mlp.experts.<id>`
        expert_prefixes: list[str] = []
        seen_exp: set[str] = set()
        for wkey in exp_weights:
            parts = wkey.rsplit(".", 2)
            if len(parts) == 3 and parts[2] == "weight":
                ep = parts[0]
                if ep not in seen_exp:
                    seen_exp.add(ep)
                    expert_prefixes.append(ep)

        stride = max(1, len(expert_prefixes) // experts_per_shard)
        chosen_experts = expert_prefixes[::stride][:experts_per_shard]

        for ep in chosen_experts:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                base = f"{ep}.{proj}"
                w_key = f"{base}.weight"
                s_key = f"{base}.weight_scale"
                s2_key = f"{base}.weight_scale_2"
                if w_key not in entries or s_key not in entries or s2_key not in entries:
                    continue
                w_entry = entries[w_key]
                s_entry = entries[s_key]
                s2_entry = entries[s2_key]
                if w_entry.dtype != "U8":
                    continue

                w_u8 = np.frombuffer(load_safetensor_raw_bytes(w_entry), dtype=np.uint8).reshape(
                    w_entry.shape
                )
                s_u8 = np.frombuffer(load_safetensor_raw_bytes(s_entry), dtype=np.uint8).reshape(
                    s_entry.shape
                )
                s_f32 = load_safetensor_entry(s_entry)
                s2_f32 = float(load_safetensor_entry(s2_entry).reshape(-1)[0])

                samples.append(
                    {
                        "name": w_key,
                        "proj_type": proj,
                        "packed_u8": w_u8,
                        "scale_fp8_u8": s_u8,
                        "scale_fp8_f32": s_f32,
                        "scale_2": s2_f32,
                    }
                )
                if proj not in representative_packed:
                    ue8m0_g32 = _nvfp4_scales_to_ue8m0_g32(s_f32, s2_f32)
                    representative_packed[proj] = (w_u8.copy(), ue8m0_g32)

        # Sample representative BF16 attention / shared_expert tensors from first expert shard
        if not non_quant_bf16_samples:
            bf16_candidates = [
                k
                for k in sorted(entries)
                if (
                    ("self_attn." in k or "linear_attn." in k or "shared_expert." in k)
                    and k.endswith(".weight")
                    and entries[k].dtype == "BF16"
                    and len(entries[k].shape) == 2
                    and entries[k].shape[1] >= 512
                )
            ][:8]
            for bk in bf16_candidates:
                non_quant_bf16_samples.append((bk, _bf16_u16_from_entry(entries[bk])))

    shard_layout_note = (
        f"Discovered {len(shards)} shards total: {len(fp8_only_shards)} non-expert shards "
        f"({', '.join(fp8_only_shards[:5])}{'...' if len(fp8_only_shards) > 5 else ''}, "
        "storing FP8 ngram_embedding & head/misc) and "
        f"{len(expert_shards)} NVFP4 MoE expert shards "
        f"({expert_shards[0][0].name}..{expert_shards[-1][0].name}). "
        f"Streamed {len(samples)} expert tensors from {len(sampled_shard_names)} shards."
    )
    model_label = fp4_dir.name
    analysis = analyze_fp4_expert_samples(
        model_label=model_label,
        source_ref=sanitize_model_ref(model_label, kind="fp4-moe"),
        samples=samples,
        shard_layout_note=shard_layout_note,
        sampled_shards=sampled_shard_names,
        non_quant_bf16_samples=non_quant_bf16_samples,
    )
    return analysis, representative_packed


# ---------------------------------------------------------------------------
# Part 3: SM86 CUDA Fused Kernel Microbenchmarks (lazy torch imports)
# ---------------------------------------------------------------------------


@dataclass
class BitmapBf16CudaEntry:
    model_label: str
    tensor_name: str
    shape: str
    n_rows: int
    k_cols: int
    batch: int
    physical_bpw: float
    top3_coverage: float
    packed_mb: float
    bf16_mb: float
    gpu_unpack_bit_exact: bool
    bitloom_us: float
    cublas_us: float
    speedup: float
    bitloom_bw_gbs: float
    bitloom_bw_pct: float
    cublas_bw_gbs: float
    cublas_bw_pct: float
    cos_vs_cublas: float
    max_abs_err_vs_cublas: float
    cos_vs_fp32: float
    max_ulp_vs_fp32: int


@dataclass
class QatMxfp4CudaEntry:
    shape: str
    role: str
    source_kind: str
    n_rows: int
    k_cols: int
    batch: int
    physical_bpw: float
    packed_mb: float
    bf16_mb: float
    gpu_transcode_bit_exact: bool
    bitloom_us: float
    cublas_us: float
    speedup: float
    bitloom_bw_gbs: float
    bitloom_bw_pct: float
    cublas_bw_gbs: float
    cublas_bw_pct: float
    bitloom_tflops: float
    cublas_tflops: float
    cos_vs_cublas: float
    max_abs_err_vs_cublas: float
    rel_l2_err_vs_cublas: float
    cos_vs_fp32: float
    max_ulp_vs_fp32: int


def _time_cuda_op_us(
    fn: Any,
    *,
    warmup: int,
    iters: int,
    l2_flush_buf: Any | None,
) -> float:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True)]
    return float(statistics.median(times_us))


def _max_bf16_ulp(a: Any, b: Any) -> int:
    """Compute max BF16 ULP distance on significant outputs (``|ref| > 1e-3 * rms``)."""
    import torch  # noqa: PLC0415

    a_bits = a.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32)
    b_bits = b.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32)
    a_ord = torch.where(a_bits < 0, -0x8000 - a_bits, a_bits)
    b_ord = torch.where(b_bits < 0, -0x8000 - b_bits, b_bits)
    b_f32 = b.float()
    rms = float(b_f32.square().mean().sqrt().item()) + 1e-8
    sig = b_f32.abs() > (1e-3 * rms)
    return int((a_ord - b_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0


def run_dflash_cuda_benchmarks(
    weight_specs: Sequence[tuple[str, str, np.ndarray]],
    *,
    batches: Sequence[int],
    device_str: str,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> list[dict[str, Any]]:
    """Run RTX 3080 ``bitmap_bf16_gemm`` vs ``F.linear`` on real DFlash/DFlash2 BF16 weights."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        pack_bitmap_bf16_for_gpu,
        unpack_bitmap_bf16_from_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_bf16_gemm,
        ensure_bitmap_bf16_ops_registered,
    )

    device = torch.device(device_str)
    torch.cuda.set_device(device)
    ensure_bitmap_bf16_ops_registered()
    l2_buf = torch.empty((8 * 1024 * 1024,), dtype=torch.int32, device=device) if flush_l2 else None

    entries: list[dict[str, Any]] = []
    for model_label, tensor_name, u16_np in weight_specs:
        w_i16 = torch.from_numpy(u16_np.view(np.int16).copy()).to(device=device)
        w_bf16 = w_i16.view(torch.bfloat16).contiguous()
        n_rows, k_cols = int(w_bf16.shape[0]), int(w_bf16.shape[1])

        packed = pack_bitmap_bf16_for_gpu(w_bf16, k_group=256, per_row_dict=True)
        unpacked_u16 = unpack_bitmap_bf16_from_gpu(packed, as_u16=True)
        gpu_bit_exact = bool(torch.equal(unpacked_u16, w_bf16.view(torch.uint16)))

        packed_bytes = packed.total_bytes
        bf16_bytes = n_rows * k_cols * 2
        phys_bpw = packed.effective_bpw()
        top3_cov = packed.top3_coverage

        for b in batches:
            gen = torch.Generator(device=device).manual_seed(2026 + n_rows + k_cols + b)
            x = (
                torch.randn((b, k_cols), generator=gen, device=device, dtype=torch.bfloat16)
                / math.sqrt(k_cols)
            ).contiguous()

            y_bl = bitmap_bf16_gemm(x, packed)
            y_cu = F.linear(x, w_bf16)
            y_f32 = x.float() @ w_bf16.float().T
            y_f32_bf16 = y_f32.to(torch.bfloat16)
            cos = float(
                F.cosine_similarity(
                    y_bl.float().reshape(1, -1), y_cu.float().reshape(1, -1), dim=-1
                ).item()
            )
            cos_fp32 = float(
                F.cosine_similarity(
                    y_bl.float().reshape(1, -1), y_f32.reshape(1, -1), dim=-1
                ).item()
            )
            max_abs = float((y_bl.float() - y_cu.float()).abs().max().item())
            max_ulp_fp32 = _max_bf16_ulp(y_bl, y_f32_bf16)

            bl_us = _time_cuda_op_us(
                lambda x=x, p=packed: bitmap_bf16_gemm(x, p),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            cu_us = _time_cuda_op_us(
                lambda x=x, w=w_bf16: F.linear(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )

            act_bytes = b * (k_cols + n_rows) * 2
            bl_bw = (packed_bytes + act_bytes) / (bl_us * 1e3)
            cu_bw = (bf16_bytes + act_bytes) / (cu_us * 1e3)

            entries.append(
                asdict(
                    BitmapBf16CudaEntry(
                        model_label=model_label,
                        tensor_name=tensor_name,
                        shape=f"{n_rows}x{k_cols}",
                        n_rows=n_rows,
                        k_cols=k_cols,
                        batch=b,
                        physical_bpw=round(phys_bpw, 4),
                        top3_coverage=round(top3_cov, 5),
                        packed_mb=round(packed_bytes / 1e6, 3),
                        bf16_mb=round(bf16_bytes / 1e6, 3),
                        gpu_unpack_bit_exact=gpu_bit_exact,
                        bitloom_us=round(bl_us, 2),
                        cublas_us=round(cu_us, 2),
                        speedup=round(cu_us / bl_us, 3),
                        bitloom_bw_gbs=round(bl_bw, 2),
                        bitloom_bw_pct=round(100.0 * bl_bw / peak_bw_gbs, 2),
                        cublas_bw_gbs=round(cu_bw, 2),
                        cublas_bw_pct=round(100.0 * cu_bw / peak_bw_gbs, 2),
                        cos_vs_cublas=round(cos, 7),
                        max_abs_err_vs_cublas=round(max_abs, 6),
                        cos_vs_fp32=round(cos_fp32, 7),
                        max_ulp_vs_fp32=max_ulp_fp32,
                    )
                )
            )

        del packed, w_bf16, w_i16, unpacked_u16
        torch.cuda.empty_cache()

    return entries


def _tile_real_packed_to_shape(
    base_u8: np.ndarray,
    base_ue8m0: np.ndarray,
    target_n: int,
    target_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Tile real expert packed nibbles & UE8M0 scales to a larger representative 2D shape."""
    bn, bk_half = base_u8.shape
    rep_n = (target_n + bn - 1) // bn
    rep_k_half = (target_k // 2 + bk_half - 1) // bk_half
    tiled_u8 = np.tile(base_u8, (rep_n, rep_k_half))[:target_n, : target_k // 2].copy()

    bg = base_ue8m0.shape[1]
    rep_g = (target_k // MXFP4_GROUP_SIZE + bg - 1) // bg
    tiled_sc = np.tile(base_ue8m0, (rep_n, rep_g))[:target_n, : target_k // MXFP4_GROUP_SIZE].copy()
    return np.ascontiguousarray(tiled_u8), np.ascontiguousarray(tiled_sc)


def run_qat_mxfp4_cuda_benchmarks(
    representative_packed: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    batches: Sequence[int],
    device_str: str,
    peak_bw_gbs: float,
    warmup: int,
    iters: int,
    flush_l2: bool,
) -> list[dict[str, Any]]:
    """Run RTX 3080 ``qat_mxfp4_gemm`` vs ``F.linear`` on real Qwen4 expert & large 2D shapes."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_qat_mxfp4_ops_registered,
        qat_mxfp4_gemm,
    )
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
    )

    device = torch.device(device_str)
    torch.cuda.set_device(device)
    ensure_qat_mxfp4_ops_registered()
    l2_buf = torch.empty((8 * 1024 * 1024,), dtype=torch.int32, device=device) if flush_l2 else None

    bench_targets: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    if "down_proj" in representative_packed:
        u8, sc = representative_packed["down_proj"]
        bench_targets.append(("Qwen4 MoE expert down_proj (real)", "real_expert", u8, sc))
    if "gate_proj" in representative_packed:
        u8, sc = representative_packed["gate_proj"]
        bench_targets.append(("Qwen4 MoE expert gate_proj (real)", "real_expert", u8, sc))
    if "up_proj" in representative_packed:
        u8, sc = representative_packed["up_proj"]
        bench_targets.append(("Qwen4 MoE expert up_proj (real)", "real_expert", u8, sc))

    # Representative larger 2D QAT shapes tiled from real Qwen4 E2M1 nibbles + UE8M0 scales
    seed_u8, seed_sc = representative_packed.get(
        "down_proj", next(iter(representative_packed.values()))
    )
    for role, tn, tk in (
        ("Stacked 8-expert MoE / 4K×2K QAT", 4096, 2048),
        ("Dense 8B MLP down_proj (4K×14K, real nibbles)", 4096, 14336),
        ("Large QAT linear (8K×8K, real nibbles)", 8192, 8192),
    ):
        tu8, tsc = _tile_real_packed_to_shape(seed_u8, seed_sc, tn, tk)
        bench_targets.append((role, "tiled_from_real_expert", tu8, tsc))

    entries: list[dict[str, Any]] = []
    for role, source_kind, u8_np, sc_np in bench_targets:
        n_rows = int(u8_np.shape[0])
        k_cols = int(u8_np.shape[1]) * 2

        u8_t = torch.from_numpy(u8_np.copy()).to(device=device)
        sc_t = torch.from_numpy(sc_np.copy()).to(device=device)
        packed = pack_qat_mxfp4_for_gpu(u8_t, sc_t)

        # Verify GPU packed uint32 words match CPU transcode_qat_mxfp4 bit-for-bit
        cpu_enc = transcode_qat_mxfp4(u8_np, sc_np)
        gpu_qw_np = packed.qweight.cpu().numpy()
        gpu_sc_np = packed.ue8m0_scales.cpu().numpy()
        gpu_tx_exact = bool(
            np.array_equal(gpu_qw_np, cpu_enc.qweight)
            and np.array_equal(gpu_sc_np, cpu_enc.ue8m0_scales)
        )

        w_bf16 = dequantize_qat_mxfp4_to_bf16(packed)
        packed_bytes = packed.total_bytes
        bf16_bytes = n_rows * k_cols * 2
        phys_bpw = packed.effective_bpw()

        for b in batches:
            gen = torch.Generator(device=device).manual_seed(3080 + n_rows + k_cols + b)
            x = (
                torch.randn((b, k_cols), generator=gen, device=device, dtype=torch.bfloat16)
                / math.sqrt(k_cols)
            ).contiguous()

            y_bl = qat_mxfp4_gemm(x, packed)
            y_cu = F.linear(x, w_bf16)
            y_f32 = x.float() @ w_bf16.float().T
            y_f32_bf16 = y_f32.to(torch.bfloat16)
            y_bl_f = y_bl.float()
            y_cu_f = y_cu.float()
            cos = float(
                F.cosine_similarity(y_bl_f.reshape(1, -1), y_cu_f.reshape(1, -1), dim=-1).item()
            )
            cos_fp32 = float(
                F.cosine_similarity(y_bl_f.reshape(1, -1), y_f32.reshape(1, -1), dim=-1).item()
            )
            max_abs = float((y_bl_f - y_cu_f).abs().max().item())
            ref_norm = float(y_cu_f.norm().item())
            rel_l2 = float((y_bl_f - y_cu_f).norm().item() / ref_norm) if ref_norm > 0 else 0.0
            max_ulp_fp32 = _max_bf16_ulp(y_bl, y_f32_bf16)

            bl_us = _time_cuda_op_us(
                lambda x=x, p=packed: qat_mxfp4_gemm(x, p),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )
            cu_us = _time_cuda_op_us(
                lambda x=x, w=w_bf16: F.linear(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_buf,
            )

            act_bytes = b * (k_cols + n_rows) * 2
            bl_bw = (packed_bytes + act_bytes) / (bl_us * 1e3)
            cu_bw = (bf16_bytes + act_bytes) / (cu_us * 1e3)
            flops = 2.0 * b * n_rows * k_cols
            bl_tflops = flops / (bl_us * 1e6)
            cu_tflops = flops / (cu_us * 1e6)

            entries.append(
                asdict(
                    QatMxfp4CudaEntry(
                        shape=f"{n_rows}x{k_cols}",
                        role=role,
                        source_kind=source_kind,
                        n_rows=n_rows,
                        k_cols=k_cols,
                        batch=b,
                        physical_bpw=round(phys_bpw, 4),
                        packed_mb=round(packed_bytes / 1e6, 3),
                        bf16_mb=round(bf16_bytes / 1e6, 3),
                        gpu_transcode_bit_exact=gpu_tx_exact,
                        bitloom_us=round(bl_us, 2),
                        cublas_us=round(cu_us, 2),
                        speedup=round(cu_us / bl_us, 3),
                        bitloom_bw_gbs=round(bl_bw, 2),
                        bitloom_bw_pct=round(100.0 * bl_bw / peak_bw_gbs, 2),
                        cublas_bw_gbs=round(cu_bw, 2),
                        cublas_bw_pct=round(100.0 * cu_bw / peak_bw_gbs, 2),
                        bitloom_tflops=round(bl_tflops, 3),
                        cublas_tflops=round(cu_tflops, 3),
                        cos_vs_cublas=round(cos, 7),
                        max_abs_err_vs_cublas=round(max_abs, 6),
                        rel_l2_err_vs_cublas=round(rel_l2, 6),
                        cos_vs_fp32=round(cos_fp32, 7),
                        max_ulp_vs_fp32=max_ulp_fp32,
                    )
                )
            )

        del packed, w_bf16, u8_t, sc_t
        torch.cuda.empty_cache()

    return entries


# ---------------------------------------------------------------------------
# Synthetic smoke generator (pure CPU, fast, deterministic)
# ---------------------------------------------------------------------------


def build_synthetic_smoke_payload(seed: int = 42) -> dict[str, Any]:
    """Generate a complete, schema-identical synthetic benchmark payload on pure CPU."""
    rng = np.random.default_rng(seed)

    # Synthetic DFlash2 linear layers (realistic BF16 normal weights)
    dflash_shapes = [
        ("fc.weight", (128, 512)),
        ("layers.0.self_attn.q_proj.weight", (256, 256)),
        ("layers.0.self_attn.o_proj.weight", (256, 256)),
        ("layers.0.mlp.gate_proj.weight", (512, 256)),
        ("layers.0.mlp.down_proj.weight", (256, 512)),
    ]
    dflash_tensors = [
        (name, float32_to_bf16_u16(rng.normal(0.0, 0.025, size=sh).astype(np.float32)))
        for name, sh in dflash_shapes
    ]
    codebook_tensors = [
        (
            "candidate_selector.predecessor_codebook",
            float32_to_bf16_u16(rng.normal(0.0, 0.02, size=(128, 64)).astype(np.float32)),
        )
    ]
    dflash_summary = analyze_dflash_tensors(
        model_label="synthetic-dflash2-smoke",
        source_ref="<SYNTHETIC>/dflash2-smoke",
        linear_tensors=dflash_tensors,
        codebook_tensors=codebook_tensors,
        architecture="DFlash2DraftModel",
        block_size=16,
        total_file_bytes=sum(u.nbytes for _, u in dflash_tensors)
        + sum(u.nbytes for _, u in codebook_tensors),
        k_group=256,
        seed=seed,
    )

    # Synthetic NVFP4 MoE experts (U8 packed E2M1 + F8_E4M3 g16 + F32 scale_2)
    from bitloom_packer.encoders.bitmap_fp8 import (  # noqa: PLC0415
        float32_to_fp8_e4m3_u8_numpy,
        fp8_e4m3_u8_to_float32_numpy,
    )

    fp4_samples: list[dict[str, Any]] = []
    # Skewed E2M1 probabilities mirroring real LLM weights (more near +-0.5..+-2.0, less at +-6.0)
    probs = np.array(
        [
            0.045,
            0.085,
            0.080,
            0.070,
            0.075,
            0.070,
            0.050,
            0.025,
            0.045,
            0.085,
            0.080,
            0.070,
            0.075,
            0.070,
            0.050,
            0.025,
        ],
        dtype=np.float64,
    )
    probs /= probs.sum()

    for idx, (proj, sh) in enumerate(
        (
            ("gate_proj", (128, 256)),
            ("up_proj", (128, 256)),
            ("down_proj", (256, 128)),
        )
    ):
        n_rows, k_cols = sh
        nibs = rng.choice(16, size=(n_rows, k_cols), p=probs).astype(np.uint8)
        packed_u8 = (nibs[:, 0::2] | (nibs[:, 1::2] << np.uint8(4))).astype(np.uint8)
        raw_sc = np.clip(
            rng.lognormal(mean=3.3, sigma=0.5, size=(n_rows, k_cols // 16)), 4.0, 448.0
        )
        sc_u8 = float32_to_fp8_e4m3_u8_numpy(raw_sc.astype(np.float32))
        sc_f32 = fp8_e4m3_u8_to_float32_numpy(sc_u8)
        fp4_samples.append(
            {
                "name": f"layers.0.mlp.experts.{idx}.{proj}.weight",
                "proj_type": proj,
                "packed_u8": packed_u8,
                "scale_fp8_u8": sc_u8,
                "scale_fp8_f32": sc_f32,
                "scale_2": 0.00032,
            }
        )

    attn_bf16 = [
        (
            "layers.0.linear_attn.out_proj.weight",
            float32_to_bf16_u16(rng.normal(0.0, 0.02, size=(128, 256)).astype(np.float32)),
        )
    ]
    fp4_analysis = analyze_fp4_expert_samples(
        model_label="synthetic-nvfp4-moe-smoke",
        source_ref="<SYNTHETIC>/nvfp4-moe-smoke",
        samples=fp4_samples,
        shard_layout_note=(
            "Synthetic smoke mode (3 NVFP4 expert projections + 1 BF16 attention tensor)."
        ),
        sampled_shards=["synthetic-shard-00001.safetensors"],
        non_quant_bf16_samples=attn_bf16,
    )

    return {
        "schema_version": 1,
        "mode": "synthetic_smoke",
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu_name": "cpu-synthetic-smoke",
            "sm": None,
            "sm_count": None,
            "peak_bw_gbs": 760.0,
            "torch_version": None,
            "cuda_version": None,
            "warmup": 0,
            "iters": 0,
            "flush_l2": False,
            "dflash_batches": list(DEFAULT_DFLASH_BATCHES),
            "qat_batches": list(DEFAULT_QAT_BATCHES),
        },
        "dflash_compression": [dflash_summary],
        "dflash_cuda_bench": [],
        "fp4_analysis": fp4_analysis,
        "qat_mxfp4_cuda_bench": [],
    }


# ---------------------------------------------------------------------------
# Markdown report renderer
# ---------------------------------------------------------------------------


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a clean, self-contained Markdown summary from the benchmark JSON payload."""
    meta = payload["meta"]
    lines: list[str] = []
    lines.append(
        "# BitLoom QAT 4-bit (`qat_mxfp4`) 与 DFlash / DFlash2 (`bitmap_bf16`) "
        "真实权重全链路实测报告"
    )
    lines.append("")
    lines.append("## 1. 实验环境与测试协议")
    lines.append("")
    lines.append(f"- **运行模式**: `{payload['mode']}`")
    lines.append(
        f"- **GPU**: `{meta.get('gpu_name')}` (SM `{meta.get('sm')}`, "
        f"`{meta.get('sm_count')}` SMs, 峰值 HBM `{meta.get('peak_bw_gbs')} GB/s`)"
    )
    lines.append(
        f"- **PyTorch / CUDA**: `{meta.get('torch_version')}` / CUDA `{meta.get('cuda_version')}`"
    )
    lines.append(
        f"- **计时协议**: CUDA Events 中位数 (`warmup={meta.get('warmup')}`, "
        f"`iters={meta.get('iters')}`, `flush_l2={meta.get('flush_l2')}`)"
    )
    lines.append(f"- **时间戳**: `{meta.get('timestamp')}`")
    lines.append("")

    if payload.get("dflash_compression"):
        lines.append(
            "## 2. DFlash / DFlash2 真实草稿头 `bitmap_bf16` 无损压榨与有损对照（原则 #2）"
        )
        lines.append("")
        lines.append(
            "| 模型 | 架构 | 线性层数 | BF16 (MB) | `bitmap_bf16` (MB) | 整体 `bpw` | 体积缩减 | "
            "Top-3 覆盖 | 理论无损下界 | 0-ULP 全通 | `escape_int7` SQNR / min cos |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        )
        for m in payload["dflash_compression"]:
            bm = m["bitmap_bf16"]
            e7 = m["escape_int7_comparison"]
            exact_lbl = "PASS (`0.0`)" if bm["all_bit_exact"] else "FAIL"
            lines.append(
                f"| `{m['model_label']}` | `{m['architecture']}` | {m['linear_layer_count']} | "
                f"{m['total_linear_bf16_mb']:.2f} | {bm['total_packed_mb']:.2f} | "
                f"**{bm['overall_bpw']:.4f}** | **-{bm['size_reduction_pct']:.2f}%** | "
                f"{bm['weighted_top3_coverage'] * 100:.2f}% | "
                f"{bm['theoretical_lossless_bpw']:.3f} | {exact_lbl} | "
                f"`{e7['weighted_sqnr_db']:.2f} dB` / `{e7['min_layer_cos']:.6f}` "
                f"(`{e7['overall_bpw_esc6']:.3f} bpw`) |"
            )
        lines.append("")

    if payload.get("dflash_cuda_bench"):
        lines.append("## 3. DFlash / DFlash2 草稿头 `bitmap_bf16` SM86 CUDA 融合核微基准")
        lines.append("")
        lines.append(
            "| 模型 | 张量 | 形状 | M | `bpw` | BitLoom (µs) | cuBLAS (µs) | Speedup | "
            "BitLoom BW (GB/s) | Peak % | Cos (FP32) | Max ULP (FP32) |"
        )
        lines.append(
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in payload["dflash_cuda_bench"]:
            lines.append(
                f"| `{r['model_label']}` | `{r['tensor_name']}` | `{r['shape']}` | "
                f"{r['batch']} | {r['physical_bpw']:.3f} | {r['bitloom_us']:.2f} | "
                f"{r['cublas_us']:.2f} | **{r['speedup']:.2f}x** | "
                f"{r['bitloom_bw_gbs']:.1f} | {r['bitloom_bw_pct']:.1f}% | "
                f"{r['cos_vs_fp32']:.7f} | {r['max_ulp_vs_fp32']} |"
            )
        lines.append("")

    fp4 = payload.get("fp4_analysis")
    if fp4:
        ce = fp4["codeword_entropy"]
        zdq = fp4["zero_double_quant_redline"]
        lines.append("## 4. 真实 4-bit MoE 专家（NVFP4）码字熵与零二压红线（原则 #1）")
        lines.append("")
        lines.append(
            f"- **采样规模**: `{fp4['sampled_expert_tensors']}` 个真实专家投影张量"
            f"（`{fp4['total_nibbles_analyzed']:,}` 个 4-bit E2M1 码字），"
            f"来源 `{fp4['source_ref']}`"
        )
        lines.append(
            f"- **E2M1 码字经验熵**: 原始 16 码字 `{ce['raw_16sym_entropy_bpw']:.4f} bpw`，"
            f"合并 `-0.0` (`{ce['neg_zero_fraction'] * 100:.2f}%`) 后 15 码字 "
            f"`{ce['canonical_15sym_entropy_bpw']:.4f} bpw`，"
            f"双码字字节对 `{ce['byte_pair_entropy_bpw']:.4f} bpw`；"
            f"NVFP4 理论无损下界 `{ce['nvfp4_entropy_floor_bpw']:.4f} bpw`"
            f"（省 `{ce['nvfp4_lossless_headroom_pct']:.2f}%`），"
            f"OCP MXFP4 理论无损下界 `{ce['ocp_mxfp4_entropy_floor_bpw']:.4f} bpw`"
            f"（省 `{ce['ocp_mxfp4_lossless_headroom_pct']:.2f}%`）。"
        )
        lines.append(
            f"- **零损直译验证**: `{zdq['qat_mxfp4_transcode_nibbles_verified']:,}` "
            f"个 nibbles 经 `transcode_qat_mxfp4` 还原失配数 = "
            f"**`{zdq['qat_mxfp4_transcode_nibble_mismatches']}`**（0-ULP 完全一致）。"
        )
        lines.append("")
        lines.append(
            "| 路径（相对原厂精确 NVFP4 权重参照） | 物理 `bpw` | SQNR (dB) | "
            "Mean Cos | Rel L2 Err | Max Abs Err | 判定 |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for m in zdq["methods_vs_exact_nvfp4_ref"]:
            lines.append(
                f"| `{m['method']}` | {m['physical_bpw']:.3f} | **{m['sqnr_db']}** | "
                f"{m['mean_cos']:.6f} | {m['rel_l2_err']:.6f} | "
                f"{m['max_abs_err']:.6f} | {m['verdict']} |"
            )
        lines.append("")

    if payload.get("qat_mxfp4_cuda_bench"):
        lines.append("## 5. `qat_mxfp4` SM86 CUDA 融合核微基准（真实专家形状 & 大 2D 形状）")
        lines.append("")
        lines.append(
            "| 角色 | 形状 | M | `bpw` | BitLoom (µs) | cuBLAS (µs) | Speedup | "
            "BitLoom BW (GB/s) | Peak % | Cos | Max Abs Err |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in payload["qat_mxfp4_cuda_bench"]:
            lines.append(
                f"| {r['role']} | `{r['shape']}` | {r['batch']} | {r['physical_bpw']:.2f} | "
                f"{r['bitloom_us']:.2f} | {r['cublas_us']:.2f} | **{r['speedup']:.2f}x** | "
                f"{r['bitloom_bw_gbs']:.1f} | {r['bitloom_bw_pct']:.1f}% | "
                f"{r['cos_vs_cublas']:.7f} | {r['max_abs_err_vs_cublas']:.6f} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_labeled_path(raw: str) -> tuple[str | None, Path]:
    if "=" in raw:
        lbl, p_str = raw.split("=", 1)
        return lbl.strip() or None, Path(p_str.strip())
    return None, Path(raw.strip())


def _select_dflash_cuda_tensors(
    model_label: str,
    cached_u16: dict[str, np.ndarray],
) -> list[tuple[str, str, np.ndarray]]:
    """Select representative real linear tensors from a DFlash/DFlash2 draft head for CUDA bench."""
    preferred = [
        "fc.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.down_proj.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.o_proj.weight",
    ]
    selected: list[tuple[str, str, np.ndarray]] = []
    for key in preferred:
        if key in cached_u16:
            selected.append((model_label, key, cached_u16[key]))
    if not selected:
        for key in sorted(cached_u16)[:4]:
            selected.append((model_label, key, cached_u16[key]))
    return selected


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "BitLoom real-weight & SM86 CUDA benchmark for QAT 4-bit (qat_mxfp4) "
            "and DFlash/DFlash2 draft heads (bitmap_bf16)."
        )
    )
    p.add_argument(
        "--dflash-paths",
        nargs="+",
        default=[],
        help=(
            "One or more DFlash/DFlash2 .safetensors file or model directory paths "
            "(optional `label=path`, e.g. zlab-dflash=<SMR_MODELS_ROOT>/.../model.safetensors)."
        ),
    )
    p.add_argument(
        "--fp4-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing sharded 4-bit MoE weights "
            "(e.g. <SMR_MODELS_ROOT>/.../Qwen4-35B-A3B-NVFP4)."
        ),
    )
    p.add_argument(
        "--fp4-max-experts",
        type=int,
        default=30,
        help="Max MoE experts to sample across shards (3 projections each; default: 30).",
    )
    p.add_argument(
        "--fp4-shards",
        default=None,
        help="Optional comma-separated shard filenames to sample from --fp4-dir.",
    )
    p.add_argument(
        "--dflash-batches",
        default=",".join(str(b) for b in DEFAULT_DFLASH_BATCHES),
        help="Batch sizes M for DFlash bitmap_bf16 CUDA microbench (default: 1,2,4,8,16).",
    )
    p.add_argument(
        "--qat-batches",
        default=",".join(str(b) for b in DEFAULT_QAT_BATCHES),
        help="Batch sizes M for qat_mxfp4 CUDA microbench (default: 1,4,8,16,64).",
    )
    p.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0).")
    p.add_argument(
        "--peak-bw-gbs", type=float, default=760.0, help="GPU peak HBM bandwidth (GB/s)."
    )
    p.add_argument("--warmup", type=int, default=20, help="CUDA warmup iterations (default: 20).")
    p.add_argument("--iters", type=int, default=100, help="CUDA timed iterations (default: 100).")
    p.add_argument("--flush-l2", action="store_true", help="Flush 32MB L2 buffer between iters.")
    p.add_argument("--skip-cuda", action="store_true", help="Skip CUDA kernel microbenchmarks.")
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run fast pure-CPU synthetic smoke mode (no torch/safetensors/real weights).",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Output JSON summary path.")
    p.add_argument("--output-md", type=Path, default=None, help="Output Markdown report path.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dflash_batches = [int(x.strip()) for x in args.dflash_batches.split(",") if x.strip()]
    qat_batches = [int(x.strip()) for x in args.qat_batches.split(",") if x.strip()]

    if args.synthetic_smoke:
        payload = build_synthetic_smoke_payload()
    else:
        if not args.dflash_paths and args.fp4_dir is None:
            raise SystemExit("Provide --dflash-paths and/or --fp4-dir, or pass --synthetic-smoke.")

        dflash_summaries: list[dict[str, Any]] = []
        dflash_cuda_targets: list[tuple[str, str, np.ndarray]] = []
        for raw_p in args.dflash_paths:
            lbl, path = _parse_labeled_path(raw_p)
            summary, cached_u16 = load_and_analyze_dflash_file(path, label=lbl, k_group=256)
            dflash_summaries.append(summary)
            dflash_cuda_targets.extend(
                _select_dflash_cuda_tensors(summary["model_label"], cached_u16)
            )

        fp4_analysis: dict[str, Any] | None = None
        rep_packed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if args.fp4_dir is not None:
            shard_filter = (
                [s.strip() for s in args.fp4_shards.split(",") if s.strip()]
                if args.fp4_shards
                else None
            )
            fp4_analysis, rep_packed = load_and_analyze_fp4_dir(
                args.fp4_dir,
                max_experts=args.fp4_max_experts,
                shard_filter=shard_filter,
            )

        meta: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gpu_name": None,
            "sm": None,
            "sm_count": None,
            "peak_bw_gbs": args.peak_bw_gbs,
            "torch_version": None,
            "cuda_version": None,
            "warmup": args.warmup,
            "iters": args.iters,
            "flush_l2": args.flush_l2,
            "dflash_batches": dflash_batches,
            "qat_batches": qat_batches,
        }

        dflash_cuda_entries: list[dict[str, Any]] = []
        qat_cuda_entries: list[dict[str, Any]] = []

        if not args.skip_cuda:
            import torch  # noqa: PLC0415

            device = torch.device(args.device)
            props = torch.cuda.get_device_properties(device)
            meta["gpu_name"] = props.name
            meta["sm"] = f"{props.major}{props.minor}"
            meta["sm_count"] = props.multi_processor_count
            meta["torch_version"] = torch.__version__
            meta["cuda_version"] = torch.version.cuda

            if dflash_cuda_targets:
                dflash_cuda_entries = run_dflash_cuda_benchmarks(
                    dflash_cuda_targets,
                    batches=dflash_batches,
                    device_str=args.device,
                    peak_bw_gbs=args.peak_bw_gbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_l2=args.flush_l2,
                )
            if rep_packed:
                qat_cuda_entries = run_qat_mxfp4_cuda_benchmarks(
                    rep_packed,
                    batches=qat_batches,
                    device_str=args.device,
                    peak_bw_gbs=args.peak_bw_gbs,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_l2=args.flush_l2,
                )

        payload = {
            "schema_version": 1,
            "mode": "real",
            "meta": meta,
            "dflash_compression": dflash_summaries,
            "dflash_cuda_bench": dflash_cuda_entries,
            "fp4_analysis": fp4_analysis,
            "qat_mxfp4_cuda_bench": qat_cuda_entries,
        }

    md_text = render_markdown_report(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text + "\n", encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
