"""W099: BitLoom Silver (4.15-4.60 bpw) zero-format-change RD ablation, cross-layer
water-filling, throat-layer ROI, and Qwen3.5-4B Format v2 CPU checkpoint packing.

Strictly CPU + NumPy only (never touches CUDA / GPU 0 / GPU 1).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.schema import (
    FORMAT_VERSION_V2,
    TENSOR_SUFFIX_INPUT_SCALE,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_packer.analyzers.entropy import compute_sqnr_db
from bitloom_packer.encoders.bitmap_bf16 import encode_bitmap_bf16
from bitloom_packer.encoders.bitmap_fp8 import encode_bitmap_fp8
from bitloom_packer.encoders.checkpoint import (
    PackedLayerExport,
    _build_v2_escape_tensors,
    _copy_hf_auxiliary_files,
    _discover_sinq_topology,
    _discover_unabsorbed_sibling_groups,
    _strip_weight_suffix,
    classify_layer_name,
    dequantize_packed_tensors,
    pack_escape_int7_v2_numpy,
    round_f32_to_bf16,
)
from bitloom_packer.encoders.moe_checkpoint import (
    DEFAULT_GOLD_V2_SINQ_TOL,
    _export_bitmap_bf16_layer,
    _is_control_plane_tensor,
    _is_draft_head_tensor,
    _is_host_offload_ngram_tensor,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
    _v2_target_escape_bytes_from_bpw,
    compute_escape_v2_physical_stats_numpy,
    prepare_escape_v2_nonlinear_curves_numpy,
    solve_escape_v2_nonlinear_from_curves_numpy,
)
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    ShardedSafetensorsWriter,
    decode_bf16_bytes,
    iter_loaded_safetensors,
    iter_safetensors_entries,
    load_safetensor_entry,
    load_safetensor_raw_bytes,
    load_safetensor_raw_slice,
)
from bitloom_packer.transforms.sinq import (
    SinqResult,
    absorb_sinq_into_prev_linear,
    absorb_sinq_into_rmsnorm,
    compute_shared_col_scales,
    sinq_normalize,
)

# Hard guard: never probe or initialize CUDA on this machine.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TARGET_BPWS: tuple[float, ...] = (4.15, 4.25, 4.35, 4.40, 4.45, 4.50, 4.60, 4.95)
DEFAULT_GAMMAS: tuple[float, ...] = (1.0, 1.5, 2.0)
DEFAULT_WATERFILL_TARGETS: tuple[float, ...] = (4.25, 4.35, 4.40, 4.50)

DEFAULT_QWEN_DIR = Path(os.environ.get("BITLOOM_SILVER_QWEN_DIR", "models/Qwen3.5-4B"))
DEFAULT_GEMMA_DIR = Path(os.environ.get("BITLOOM_SILVER_GEMMA_DIR", "models/gemma-4-26B-A4B-it"))
DEFAULT_OUTPUT_DIR = REPO_ROOT / ".local" / "reports" / "silver-bronze"

NOMINAL_BITMAP_BF16_BPW: float = 12.1
NOMINAL_BITMAP_FP8_BPW: float = 7.2
BYTES_PER_GIB: float = float(1024**3)


def _worker_init_single_thread() -> None:
    """Keep each CPU worker single-threaded and strictly CPU-only."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def _safe_round(val: float, digits: int = 4) -> float | None:
    if not math.isfinite(val):
        return None
    return round(float(val), digits)


def classify_qwen_text_layer(name: str) -> tuple[str, str]:
    """Classify a Qwen3.5-4B text linear weight into (layer_type, projection)."""
    base = _strip_weight_suffix(name)
    proj = base.rsplit(".", 1)[-1]
    if ".self_attn." in base:
        return "full_attention", proj
    if ".linear_attn." in base:
        return "linear_attention", proj
    if ".mlp." in base:
        return "mlp", proj
    return "other", proj


def classify_gemma_layer(name: str, layer_types: Sequence[str]) -> tuple[str, str]:
    """Classify a Gemma 4 26B tensor into (layer_type, projection)."""
    base = _strip_weight_suffix(name)
    proj = base.rsplit(".", 1)[-1]
    layer_idx: int | None = None
    parts = base.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break
    if ".experts." in base:
        return "moe_expert", proj
    if ".mlp." in base:
        return "dense_mlp", proj
    if ".self_attn." in base:
        if layer_idx is not None and 0 <= layer_idx < len(layer_types):
            lt = str(layer_types[layer_idx])
            if lt == "full_attention":
                return "full_attention", proj
            return "sliding_attention", proj
        return "attention", proj
    return "other", proj


def select_qwen_text_linear_entries(model_dir: Path, *, min_dim: int = 16) -> list[SafetensorEntry]:
    """Select all 2D text backbone linear weights matching pack_gold_checkpoint."""
    selected: list[SafetensorEntry] = []
    for entry in iter_safetensors_entries(model_dir):
        if len(entry.shape) != 2:
            continue
        if _is_host_offload_ngram_tensor(entry.name):
            continue
        lt_cls = classify_layer_name(entry.name)
        if lt_cls in ("vision", "embed_or_head"):
            continue
        if _is_draft_head_tensor(entry.name):
            continue
        if _is_control_plane_tensor(entry.name):
            continue
        if "router" in entry.name.lower():
            continue
        if min(int(entry.shape[0]), int(entry.shape[1])) < min_dim:
            continue
        selected.append(entry)
    return selected


def stride_sample_rows(weight: np.ndarray, sample_rows: int | None) -> tuple[np.ndarray, int]:
    """Deterministically stride-sample rows while preserving full K columns."""
    n_rows = int(weight.shape[0])
    if sample_rows is None or sample_rows <= 0 or n_rows <= sample_rows:
        return weight, n_rows
    idx = np.linspace(0, n_rows - 1, int(sample_rows), dtype=np.int64)
    return np.ascontiguousarray(weight[idx], dtype=np.float32), int(idx.size)


def evaluate_matrix_silver_grid(
    weight: np.ndarray,
    *,
    name: str,
    layer_type: str,
    projection: str,
    full_shape: tuple[int, int] | None = None,
    target_bpws: Sequence[float] = DEFAULT_TARGET_BPWS,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    sample_rows: int | None = 64,
    k_group: int = 256,
    sinq_iters: int = 8,
    sinq_tol: float = DEFAULT_GOLD_V2_SINQ_TOL,
    compute_sinq_on_full: bool = True,
) -> dict[str, Any]:
    """Evaluate a 2D weight across (gamma x target_bpw) using Format v2 nonlinear WF.

    Returns per-configuration SQNR, MSE, physical bpw, escape rate, tail mode histogram,
    max abs error, and exact Step-6 / total L2 closed-form row-scale refit SQNR gains.
    """
    w_full = np.asarray(weight, dtype=np.float32)
    n_full, k_full = (
        full_shape if full_shape is not None else (int(w_full.shape[0]), int(w_full.shape[1]))
    )
    numel_full = int(n_full * k_full)

    if compute_sinq_on_full:
        sinq = sinq_normalize(w_full, num_iters=sinq_iters, tol=sinq_tol)
        col_scales = sinq.col_scales.astype(np.float32, copy=False)
        w_sub, sampled_n = stride_sample_rows(w_full, sample_rows)
    else:
        w_sub, sampled_n = stride_sample_rows(w_full, sample_rows)
        sinq = sinq_normalize(w_sub, num_iters=sinq_iters, tol=sinq_tol)
        col_scales = sinq.col_scales.astype(np.float32, copy=False)

    w_sub64 = w_sub.astype(np.float64)
    sig_power_mean = float(np.mean(w_sub64 * w_sub64))
    # Estimate full matrix Frobenius norm squared from sample rows.
    sig_sum_full = sig_power_mean * float(numel_full)

    points: list[dict[str, Any]] = []
    for gamma in gammas:
        curves = prepare_escape_v2_nonlinear_curves_numpy(
            w_sub,
            col_scales,
            k_group=k_group,
            escape_target=0.18,
            outlier_guard_ratio=float(gamma),
            compute_cc_baseline=False,
        )
        for t_bpw in target_bpws:
            q_out, s_opt, diag = solve_escape_v2_nonlinear_from_curves_numpy(
                curves,
                escape_target=0.18,
                target_bpw=float(t_bpw),
                return_diagnostics=True,
            )
            sc_init = diag["sc_init"]
            raw_cand = diag["raw_cand_scale"]

            q_cs64 = q_out.astype(np.float64) * col_scales.astype(np.float64)[None, :]
            recon_opt = q_cs64 * s_opt.astype(np.float64)[:, None]
            recon_pre = q_cs64 * sc_init.astype(np.float64)[:, None]
            recon_raw = q_cs64 * raw_cand.astype(np.float64)[:, None]

            err_opt = w_sub64 - recon_opt
            mse_opt = float(np.mean(err_opt * err_opt))
            mse_pre = float(np.mean((w_sub64 - recon_pre) ** 2))
            mse_raw = float(np.mean((w_sub64 - recon_raw) ** 2))
            max_abs_err = float(np.max(np.abs(err_opt))) if err_opt.size > 0 else 0.0

            sqnr_opt = _sqnr_from_powers(sig_power_mean, mse_opt)
            sqnr_pre = _sqnr_from_powers(sig_power_mean, mse_pre)
            sqnr_raw = _sqnr_from_powers(sig_power_mean, mse_raw)

            stats = compute_escape_v2_physical_stats_numpy(q_out, k_group=k_group)
            c4, c5, c6 = stats["mode_counts"]
            n_blk = max(int(stats["num_blocks"]), 1)

            points.append(
                {
                    "gamma": float(gamma),
                    "target_bpw": float(t_bpw),
                    "physical_bpw": float(stats["physical_bpw"]),
                    "escape_rate": float(stats["escape_rate"]),
                    "mode_4b_frac": float(c4) / float(n_blk),
                    "mode_5b_frac": float(c5) / float(n_blk),
                    "mode_6b_frac": float(c6) / float(n_blk),
                    "sqnr_db": sqnr_opt,
                    "sqnr_pre_step6_db": sqnr_pre,
                    "sqnr_raw_cand_db": sqnr_raw,
                    "l2_refit_step6_gain_db": sqnr_opt - sqnr_pre,
                    "l2_refit_total_gain_db": sqnr_opt - sqnr_raw,
                    "mse": mse_opt,
                    "mse_pre_step6": mse_pre,
                    "mse_raw_cand": mse_raw,
                    "err_sum_full": mse_opt * float(numel_full),
                    "rel_mse": (mse_opt / sig_power_mean) if sig_power_mean > 0.0 else 0.0,
                    "max_abs_err": max_abs_err,
                }
            )

    return {
        "name": name,
        "layer_type": layer_type,
        "projection": projection,
        "shape": [n_full, k_full],
        "sampled_rows": sampled_n,
        "numel": numel_full,
        "sig_power_mean": sig_power_mean,
        "sig_sum_full": sig_sum_full,
        "points": points,
    }


def _sqnr_from_powers(sig_power: float, err_power: float) -> float:
    if err_power <= 0.0:
        return 120.0 if sig_power > 0.0 else 0.0
    if sig_power <= 0.0:
        return 0.0
    return float(10.0 * math.log10(sig_power / err_power))


def _exp1_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    (
        entry,
        layer_type,
        projection,
        target_bpws,
        gammas,
        sample_rows,
        k_group,
        sinq_iters,
        sinq_tol,
    ) = task
    w = load_safetensor_entry(entry)
    res = evaluate_matrix_silver_grid(
        w,
        name=entry.name,
        layer_type=layer_type,
        projection=projection,
        full_shape=(int(entry.shape[0]), int(entry.shape[1])),
        target_bpws=target_bpws,
        gammas=gammas,
        sample_rows=sample_rows,
        k_group=k_group,
        sinq_iters=sinq_iters,
        sinq_tol=sinq_tol,
    )
    del w
    return res


def aggregate_grid_results(
    matrix_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-matrix (gamma, target_bpw) results overall and by layer_type / projection."""
    by_key: dict[tuple[float, float], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(
        list
    )
    for m in matrix_results:
        for pt in m["points"]:
            by_key[(float(pt["gamma"]), float(pt["target_bpw"]))].append((m, pt))

    def _summarize(items: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        tot_numel = sum(int(m["numel"]) for m, _ in items)
        if tot_numel <= 0:
            return {}
        w_bpw = sum(int(m["numel"]) * float(pt["physical_bpw"]) for m, pt in items) / tot_numel
        w_er = sum(int(m["numel"]) * float(pt["escape_rate"]) for m, pt in items) / tot_numel
        w_sqnr = sum(int(m["numel"]) * float(pt["sqnr_db"]) for m, pt in items) / tot_numel
        w_sqnr_pre = (
            sum(int(m["numel"]) * float(pt["sqnr_pre_step6_db"]) for m, pt in items) / tot_numel
        )
        w_sqnr_raw = (
            sum(int(m["numel"]) * float(pt["sqnr_raw_cand_db"]) for m, pt in items) / tot_numel
        )
        w_gain6 = (
            sum(int(m["numel"]) * float(pt["l2_refit_step6_gain_db"]) for m, pt in items)
            / tot_numel
        )
        w_gaintot = (
            sum(int(m["numel"]) * float(pt["l2_refit_total_gain_db"]) for m, pt in items)
            / tot_numel
        )
        w_m4 = sum(int(m["numel"]) * float(pt["mode_4b_frac"]) for m, pt in items) / tot_numel
        w_m5 = sum(int(m["numel"]) * float(pt["mode_5b_frac"]) for m, pt in items) / tot_numel
        w_m6 = sum(int(m["numel"]) * float(pt["mode_6b_frac"]) for m, pt in items) / tot_numel
        tot_sig = sum(float(m["sig_sum_full"]) for m, _ in items)
        tot_err = sum(float(pt["err_sum_full"]) for _, pt in items)
        global_sqnr = _sqnr_from_powers(tot_sig, tot_err)
        max_err = max(float(pt["max_abs_err"]) for _, pt in items)
        min_layer_sqnr = min(float(pt["sqnr_db"]) for _, pt in items)
        return {
            "num_matrices": len(items),
            "numel": tot_numel,
            "physical_bpw": round(w_bpw, 4),
            "escape_rate": round(w_er, 5),
            "weighted_sqnr_db": round(w_sqnr, 3),
            "global_sqnr_db": round(global_sqnr, 3),
            "sqnr_pre_step6_db": round(w_sqnr_pre, 3),
            "sqnr_raw_cand_db": round(w_sqnr_raw, 3),
            "l2_refit_step6_gain_db": round(w_gain6, 4),
            "l2_refit_total_gain_db": round(w_gaintot, 4),
            "min_layer_sqnr_db": round(min_layer_sqnr, 3),
            "max_abs_err": round(max_err, 5),
            "mode_4b_frac": round(w_m4, 4),
            "mode_5b_frac": round(w_m5, 4),
            "mode_6b_frac": round(w_m6, 4),
            "total_mse_sum": tot_err,
            "total_sig_sum": tot_sig,
        }

    overall_rows: list[dict[str, Any]] = []
    by_layer_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_projection: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for gamma, t_bpw in sorted(by_key.keys()):
        items = by_key[(gamma, t_bpw)]
        row = {"gamma": gamma, "target_bpw": t_bpw, **_summarize(items)}
        overall_rows.append(row)

        lt_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        proj_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for m, pt in items:
            lt_groups[str(m["layer_type"])].append((m, pt))
            proj_groups[f"{m['layer_type']}.{m['projection']}"].append((m, pt))
        for lt, g_items in sorted(lt_groups.items()):
            by_layer_type[lt].append({"gamma": gamma, "target_bpw": t_bpw, **_summarize(g_items)})
        for pk, g_items in sorted(proj_groups.items()):
            by_projection[pk].append({"gamma": gamma, "target_bpw": t_bpw, **_summarize(g_items)})

    return {
        "overall": overall_rows,
        "by_layer_type": dict(by_layer_type),
        "by_projection": dict(by_projection),
    }


def run_exp1_qwen35_4b(
    qwen_dir: Path,
    *,
    target_bpws: Sequence[float] = DEFAULT_TARGET_BPWS,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    sample_rows: int = 64,
    workers: int = 8,
    k_group: int = 256,
    sinq_iters: int = 8,
    sinq_tol: float = DEFAULT_GOLD_V2_SINQ_TOL,
) -> dict[str, Any]:
    """Experiment 1: Qwen3.5-4B all 248 text linear matrices across target_bpw x gamma."""
    t0 = time.perf_counter()
    entries = select_qwen_text_linear_entries(qwen_dir)
    tasks = []
    for entry in entries:
        lt, proj = classify_qwen_text_layer(entry.name)
        tasks.append(
            (
                entry,
                lt,
                proj,
                tuple(target_bpws),
                tuple(gammas),
                sample_rows,
                k_group,
                sinq_iters,
                sinq_tol,
            )
        )

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init_single_thread) as ex:
            matrix_results = list(ex.map(_exp1_worker, tasks))
    else:
        matrix_results = [_exp1_worker(t) for t in tasks]

    elapsed = time.perf_counter() - t0
    agg = aggregate_grid_results(matrix_results)
    return {
        "model": "Qwen3.5-4B",
        "model_dir": str(qwen_dir),
        "num_matrices": len(matrix_results),
        "total_params": sum(int(m["numel"]) for m in matrix_results),
        "sample_rows": sample_rows,
        "k_group": k_group,
        "sinq_iters": sinq_iters,
        "sinq_tol": sinq_tol,
        "target_bpws": list(target_bpws),
        "gammas": list(gammas),
        "elapsed_sec": round(elapsed, 2),
        "summary": agg,
        "matrices": matrix_results,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Gemma 4 26B Representative Layers (Full Attn + SWA + Dense MLP + MoE)
# ---------------------------------------------------------------------------


def _exp2_dense_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    entry, lt, proj, target_bpws, gammas, sample_rows, k_group, sinq_iters, sinq_tol = task
    w = load_safetensor_entry(entry)
    res = evaluate_matrix_silver_grid(
        w,
        name=entry.name,
        layer_type=lt,
        projection=proj,
        full_shape=(int(entry.shape[0]), int(entry.shape[1])),
        target_bpws=target_bpws,
        gammas=gammas,
        sample_rows=sample_rows,
        k_group=k_group,
        sinq_iters=sinq_iters,
        sinq_tol=sinq_tol,
    )
    del w
    return res


def _exp2_moe_expert_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    (
        entry,
        expert_id,
        proj,
        target_bpws,
        gammas,
        sample_rows,
        k_group,
        sinq_iters,
        sinq_tol,
    ) = task
    _, n_rows, k_cols = (int(entry.shape[0]), int(entry.shape[1]), int(entry.shape[2]))
    bytes_per_expert = n_rows * k_cols * 2
    raw = load_safetensor_raw_slice(entry, expert_id * bytes_per_expert, bytes_per_expert)
    w = _bf16_bytes_to_f32(raw, (n_rows, k_cols))
    res = evaluate_matrix_silver_grid(
        w,
        name=f"{entry.name}[expert={expert_id}]",
        layer_type="moe_expert",
        projection=proj,
        full_shape=(n_rows, k_cols),
        target_bpws=target_bpws,
        gammas=gammas,
        sample_rows=sample_rows,
        k_group=k_group,
        sinq_iters=sinq_iters,
        sinq_tol=sinq_tol,
    )
    del w
    return res


def run_exp2_gemma4_26b(
    gemma_dir: Path,
    *,
    rep_layers: Sequence[int] = (0, 5, 14, 29),
    moe_expert_ids: Sequence[int] = (0, 16, 32, 48, 64, 80, 96, 112),
    target_bpws: Sequence[float] = DEFAULT_TARGET_BPWS,
    gamma: float = 1.5,
    sample_rows: int = 64,
    workers: int = 8,
    k_group: int = 256,
    sinq_iters: int = 8,
    sinq_tol: float = DEFAULT_GOLD_V2_SINQ_TOL,
) -> dict[str, Any]:
    """Experiment 2: Gemma 4 26B representative SWA / Full Attn / Dense MLP / MoE experts."""
    t0 = time.perf_counter()
    cfg = json.loads((gemma_dir / "config.json").read_text(encoding="utf-8"))
    layer_types: list[str] = list(cfg.get("text_config", {}).get("layer_types", []))
    rep_prefixes = tuple(f"model.language_model.layers.{idx}." for idx in rep_layers)

    dense_tasks: list[tuple[Any, ...]] = []
    moe_tasks: list[tuple[Any, ...]] = []
    for entry in iter_safetensors_entries(gemma_dir):
        if not entry.name.startswith(rep_prefixes):
            continue
        if "router" in entry.name.lower():
            continue
        if len(entry.shape) == 2:
            lt, proj = classify_gemma_layer(entry.name, layer_types)
            if lt in ("full_attention", "sliding_attention", "dense_mlp"):
                dense_tasks.append(
                    (
                        entry,
                        lt,
                        proj,
                        tuple(target_bpws),
                        (float(gamma),),
                        sample_rows,
                        k_group,
                        sinq_iters,
                        sinq_tol,
                    )
                )
        elif len(entry.shape) == 3 and ".experts." in entry.name:
            _, proj = classify_gemma_layer(entry.name, layer_types)
            num_exp = int(entry.shape[0])
            for eid in moe_expert_ids:
                if 0 <= eid < num_exp:
                    moe_tasks.append(
                        (
                            entry,
                            int(eid),
                            proj,
                            tuple(target_bpws),
                            (float(gamma),),
                            sample_rows,
                            k_group,
                            sinq_iters,
                            sinq_tol,
                        )
                    )

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init_single_thread) as ex:
            dense_res = list(ex.map(_exp2_dense_worker, dense_tasks))
            moe_res = list(ex.map(_exp2_moe_expert_worker, moe_tasks))
    else:
        dense_res = [_exp2_dense_worker(t) for t in dense_tasks]
        moe_res = [_exp2_moe_expert_worker(t) for t in moe_tasks]

    all_res = dense_res + moe_res
    agg = aggregate_grid_results(all_res)
    elapsed = time.perf_counter() - t0
    return {
        "model": "Gemma-4-26B-A4B-it",
        "model_dir": str(gemma_dir),
        "rep_layers": list(rep_layers),
        "rep_layer_types": {
            str(idx): (layer_types[idx] if idx < len(layer_types) else "unknown")
            for idx in rep_layers
        },
        "moe_expert_ids": list(moe_expert_ids),
        "num_dense_matrices": len(dense_res),
        "num_moe_expert_slices": len(moe_res),
        "gamma": float(gamma),
        "sample_rows": sample_rows,
        "k_group": k_group,
        "target_bpws": list(target_bpws),
        "elapsed_sec": round(elapsed, 2),
        "summary": agg,
        "matrices": all_res,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Cross-Layer Lower-Convex-Hull RD Water-Filling + Throat ROI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RDPoint:
    """Single discrete operating point on a layer's rate-distortion curve."""

    target_bpw: float
    physical_bpw: float
    rate_bits: float
    distortion: float
    sqnr_db: float
    mse_sum: float
    sig_sum: float


def lower_convex_hull_rd(points: Sequence[RDPoint]) -> list[RDPoint]:
    """Compute the lower convex hull of (rate_bits, distortion) points.

    Points are sorted by non-decreasing rate_bits; dominated points (higher or equal
    distortion at higher rate) and non-convex kinks (slope not strictly decreasing in
    magnitude) are pruned so marginal gain ``-Delta D / Delta R`` is strictly decreasing.
    """
    if not points:
        return []
    # Deduplicate identical rates by keeping lowest distortion.
    sorted_pts = sorted(points, key=lambda p: (p.rate_bits, p.distortion))
    monotone: list[RDPoint] = []
    for p in sorted_pts:
        if monotone and abs(p.rate_bits - monotone[-1].rate_bits) <= 1e-9:
            if p.distortion < monotone[-1].distortion:
                monotone[-1] = p
            continue
        if monotone and p.distortion >= monotone[-1].distortion - 1e-18:
            # Higher rate without improving distortion is dominated.
            continue
        monotone.append(p)

    hull: list[RDPoint] = []
    for p in monotone:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # Keep strictly decreasing slope magnitude:
            # (a.D - b.D) / (b.R - a.R) > (b.D - p.D) / (p.R - b.R)
            lhs = (a.distortion - b.distortion) * (p.rate_bits - b.rate_bits)
            rhs = (b.distortion - p.distortion) * (b.rate_bits - a.rate_bits)
            if lhs <= rhs + 1e-18:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def solve_cross_layer_rd_waterfill(
    matrix_results: Sequence[dict[str, Any]],
    *,
    target_backbone_bpw: float,
    gamma: float = 1.5,
    objective: str = "rel_mse",
    min_bpw_by_layer_type: Mapping[str, float] | None = None,
    weight_mult_by_layer_type: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Exact cross-layer lower-convex-hull Lagrangian water-filling over measured layers.

    Objectives:
      - ``mse``: minimize total squared error ``sum_l ||W_l - W_hat_l||_F^2``.
      - ``rel_mse``: minimize parameter-weighted relative MSE ``sum_l N_l * (MSE_l / ||W_l||^2)``,
        aligning directly with parameter-weighted SQNR across heterogeneous layer norms.
    """
    if objective not in ("mse", "rel_mse"):
        raise ValueError(f"unsupported objective {objective!r}; expected 'mse' or 'rel_mse'")

    min_floor = dict(min_bpw_by_layer_type or {})
    w_mult = dict(weight_mult_by_layer_type or {})

    total_numel = sum(int(m["numel"]) for m in matrix_results)
    bit_budget = float(target_backbone_bpw) * float(total_numel)

    hulls: list[list[RDPoint]] = []
    meta_list: list[dict[str, Any]] = []
    for m in matrix_results:
        lt = str(m["layer_type"])
        numel = int(m["numel"])
        floor_bpw = float(min_floor.get(lt, 0.0))
        mult = float(w_mult.get(lt, 1.0))

        raw_pts: list[RDPoint] = []
        for pt in m["points"]:
            if abs(float(pt["gamma"]) - float(gamma)) > 1e-6:
                continue
            if float(pt["target_bpw"]) + 1e-9 < floor_bpw:
                continue
            r_bits = float(pt["physical_bpw"]) * float(numel)
            if objective == "mse":
                dist = mult * float(pt["err_sum_full"])
            else:
                dist = mult * float(numel) * float(pt["rel_mse"])
            raw_pts.append(
                RDPoint(
                    target_bpw=float(pt["target_bpw"]),
                    physical_bpw=float(pt["physical_bpw"]),
                    rate_bits=r_bits,
                    distortion=dist,
                    sqnr_db=float(pt["sqnr_db"]),
                    mse_sum=float(pt["err_sum_full"]),
                    sig_sum=float(m["sig_sum_full"]),
                )
            )
        if not raw_pts:
            # Fallback to highest-bpw point if floor exceeded grid.
            g_pts = [p for p in m["points"] if abs(float(p["gamma"]) - float(gamma)) <= 1e-6]
            best_p = max(g_pts, key=lambda p: float(p["target_bpw"]))
            r_bits = float(best_p["physical_bpw"]) * float(numel)
            dist = (
                mult * float(best_p["err_sum_full"])
                if objective == "mse"
                else mult * float(numel) * float(best_p["rel_mse"])
            )
            raw_pts = [
                RDPoint(
                    target_bpw=float(best_p["target_bpw"]),
                    physical_bpw=float(best_p["physical_bpw"]),
                    rate_bits=r_bits,
                    distortion=dist,
                    sqnr_db=float(best_p["sqnr_db"]),
                    mse_sum=float(best_p["err_sum_full"]),
                    sig_sum=float(m["sig_sum_full"]),
                )
            ]
        hull = lower_convex_hull_rd(raw_pts)
        hulls.append(hull)
        meta_list.append(m)

    # Start every layer at its lowest-rate hull point, then greedily advance along
    # steepest marginal distortion reduction (-Delta D / Delta R) within bit_budget.
    idx = [0 for _ in hulls]
    used_bits = sum(h[0].rate_bits for h in hulls)
    heap: list[tuple[float, int, int]] = []
    for li, h in enumerate(hulls):
        if len(h) >= 2:
            dr = h[1].rate_bits - h[0].rate_bits
            dd = h[0].distortion - h[1].distortion
            if dr > 0.0 and dd > 0.0:
                heapq.heappush(heap, (-(dd / dr), li, 1))

    while heap:
        neg_slope, li, next_k = heapq.heappop(heap)
        cur_k = idx[li]
        if next_k != cur_k + 1:
            continue
        h = hulls[li]
        delta_bits = h[next_k].rate_bits - h[cur_k].rate_bits
        if used_bits + delta_bits <= bit_budget + 1e-6:
            idx[li] = next_k
            used_bits += delta_bits
            if next_k + 1 < len(h):
                dr = h[next_k + 1].rate_bits - h[next_k].rate_bits
                dd = h[next_k].distortion - h[next_k + 1].distortion
                if dr > 0.0 and dd > 0.0:
                    heapq.heappush(heap, (-(dd / dr), li, next_k + 1))

    # Aggregate final chosen operating points.
    tot_err = 0.0
    tot_sig = 0.0
    w_sqnr_num = 0.0
    by_lt_acc: dict[str, dict[str, float]] = defaultdict(
        lambda: {"numel": 0.0, "bits": 0.0, "sqnr_num": 0.0, "err": 0.0, "sig": 0.0}
    )
    chosen_bpws: dict[str, float] = {}
    for li, m in enumerate(meta_list):
        p = hulls[li][idx[li]]
        numel = float(m["numel"])
        lt = str(m["layer_type"])
        tot_err += p.mse_sum
        tot_sig += p.sig_sum
        w_sqnr_num += numel * p.sqnr_db
        chosen_bpws[str(m["name"])] = p.target_bpw
        acc = by_lt_acc[lt]
        acc["numel"] += numel
        acc["bits"] += p.rate_bits
        acc["sqnr_num"] += numel * p.sqnr_db
        acc["err"] += p.mse_sum
        acc["sig"] += p.sig_sum

    by_layer_type = {}
    for lt, acc in sorted(by_lt_acc.items()):
        n_lt = max(acc["numel"], 1.0)
        by_layer_type[lt] = {
            "numel": int(acc["numel"]),
            "physical_bpw": round(acc["bits"] / n_lt, 4),
            "weighted_sqnr_db": round(acc["sqnr_num"] / n_lt, 3),
            "global_sqnr_db": round(_sqnr_from_powers(acc["sig"], acc["err"]), 3),
        }

    achieved_bpw = used_bits / float(total_numel) if total_numel > 0 else 0.0
    weighted_sqnr = w_sqnr_num / float(total_numel) if total_numel > 0 else 0.0
    global_sqnr = _sqnr_from_powers(tot_sig, tot_err)
    return {
        "target_backbone_bpw": float(target_backbone_bpw),
        "achieved_bpw": round(achieved_bpw, 4),
        "weighted_sqnr_db": round(weighted_sqnr, 3),
        "global_sqnr_db": round(global_sqnr, 3),
        "total_mse_sum": tot_err,
        "total_sig_sum": tot_sig,
        "by_layer_type": by_layer_type,
        "layer_target_bpws": chosen_bpws,
    }


def measure_embed_throat_stats(
    model_dir: Path,
    *,
    sample_rows: int = 2048,
    k_group: int = 256,
) -> dict[str, Any]:
    """Measure exact model parameter inventory and embed_tokens bitmap_bf16 vs bitmap_fp8."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tie_word_embeddings = bool(
        cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False))
    )

    entries = list(iter_safetensors_entries(model_dir))
    embed_entries: list[SafetensorEntry] = []
    backbone_dense_params = 0
    backbone_moe_params = 0
    mtp_params = 0
    vision_params = 0
    control_params = 0
    total_params = 0

    for e in entries:
        n_el = 1
        for d in e.shape:
            n_el *= int(d)
        total_params += n_el
        lt_cls = classify_layer_name(e.name)
        if lt_cls == "embed_or_head":
            embed_entries.append(e)
        elif lt_cls == "vision":
            vision_params += n_el
        elif _is_draft_head_tensor(e.name):
            mtp_params += n_el
        elif len(e.shape) == 3 and ".experts." in e.name:
            backbone_moe_params += n_el
        elif (
            len(e.shape) == 2
            and not _is_control_plane_tensor(e.name)
            and "router" not in e.name.lower()
            and min(int(e.shape[0]), int(e.shape[1])) >= 16
        ):
            backbone_dense_params += n_el
        else:
            control_params += n_el

    embed_params = 0
    embed_shapes: list[dict[str, Any]] = []
    measured_bf16_bpw = NOMINAL_BITMAP_BF16_BPW
    measured_fp8_bpw = NOMINAL_BITMAP_FP8_BPW
    measured_fp8_sqnr_db = 31.8

    for emb in embed_entries:
        n_rows, k_cols = int(emb.shape[0]), int(emb.shape[1])
        embed_params += n_rows * k_cols
        embed_shapes.append({"name": emb.name, "shape": [n_rows, k_cols], "dtype": emb.dtype})

    if embed_entries:
        emb = embed_entries[0]
        n_rows, k_cols = int(emb.shape[0]), int(emb.shape[1])
        s_rows = min(sample_rows, n_rows)
        row_ids = np.linspace(0, n_rows - 1, s_rows, dtype=np.int64)
        row_bytes = k_cols * 2
        chunks = [load_safetensor_raw_slice(emb, int(r) * row_bytes, row_bytes) for r in row_ids]
        raw_sample = b"".join(chunks)
        u16_sample = np.frombuffer(raw_sample, dtype=np.uint16).reshape(s_rows, k_cols).copy()
        f32_sample = _bf16_bytes_to_f32(raw_sample, (s_rows, k_cols))

        enc_bf16 = encode_bitmap_bf16(u16_sample, k_group=k_group)
        enc_fp8 = encode_bitmap_fp8(f32_sample, k_group=k_group, device="cpu")
        measured_bf16_bpw = float(enc_bf16.effective_bpw)
        measured_fp8_bpw = float(enc_fp8.effective_bpw)
        measured_fp8_sqnr_db = float(enc_fp8.sqnr_db)

    return {
        "tie_word_embeddings": tie_word_embeddings,
        "embed_tensors": embed_shapes,
        "total_params": total_params,
        "embed_params": embed_params,
        "backbone_dense_params": backbone_dense_params,
        "backbone_moe_params": backbone_moe_params,
        "backbone_total_params": backbone_dense_params + backbone_moe_params,
        "mtp_params": mtp_params,
        "vision_params": vision_params,
        "control_params": control_params,
        "embed_share_total_pct": round(100.0 * embed_params / max(total_params, 1), 3),
        "embed_measured_bitmap_bf16_bpw": round(measured_bf16_bpw, 4),
        "embed_measured_bitmap_fp8_bpw": round(measured_fp8_bpw, 4),
        "embed_measured_bitmap_fp8_sqnr_db": round(measured_fp8_sqnr_db, 3),
    }


def compute_throat_roi_table(
    inventory: Mapping[str, Any],
    *,
    backbone_bpws: Sequence[float] = DEFAULT_TARGET_BPWS,
    mtp_bpw: float = NOMINAL_BITMAP_BF16_BPW,
    vision_bpw: float = 16.0,
    control_bpw: float = 16.0,
) -> list[dict[str, Any]]:
    """Compute exact whole-model GiB and effective bpw for bitmap_bf16 vs bitmap_fp8 embed."""
    bb = float(inventory["backbone_total_params"])
    emb = float(inventory["embed_params"])
    mtp = float(inventory["mtp_params"])
    vis = float(inventory["vision_params"])
    ctl = float(inventory["control_params"])
    tot = float(inventory["total_params"])
    text_tot = bb + emb + ctl

    emb_bf16_meas = float(inventory["embed_measured_bitmap_bf16_bpw"])
    emb_fp8_meas = float(inventory["embed_measured_bitmap_fp8_bpw"])

    rows: list[dict[str, Any]] = []
    for b_bpw in backbone_bpws:
        bb_bytes = bb * b_bpw / 8.0
        other_full_bytes = (mtp * mtp_bpw + vis * vision_bpw + ctl * control_bpw) / 8.0
        ctl_bytes = ctl * control_bpw / 8.0

        # Nominal (12.1 vs 7.2 bpw)
        full_nom_bf16 = bb_bytes + emb * NOMINAL_BITMAP_BF16_BPW / 8.0 + other_full_bytes
        full_nom_fp8 = bb_bytes + emb * NOMINAL_BITMAP_FP8_BPW / 8.0 + other_full_bytes
        text_nom_bf16 = bb_bytes + emb * NOMINAL_BITMAP_BF16_BPW / 8.0 + ctl_bytes
        text_nom_fp8 = bb_bytes + emb * NOMINAL_BITMAP_FP8_BPW / 8.0 + ctl_bytes

        # Measured on real embed_tokens tensor
        full_meas_bf16 = bb_bytes + emb * emb_bf16_meas / 8.0 + other_full_bytes
        full_meas_fp8 = bb_bytes + emb * emb_fp8_meas / 8.0 + other_full_bytes

        rows.append(
            {
                "backbone_bpw": float(b_bpw),
                "full_gib_bf16_nom": round(full_nom_bf16 / BYTES_PER_GIB, 4),
                "full_gib_fp8_nom": round(full_nom_fp8 / BYTES_PER_GIB, 4),
                "delta_gib_nom": round((full_nom_bf16 - full_nom_fp8) / BYTES_PER_GIB, 4),
                "whole_bpw_bf16_nom": round(full_nom_bf16 * 8.0 / max(tot, 1.0), 4),
                "whole_bpw_fp8_nom": round(full_nom_fp8 * 8.0 / max(tot, 1.0), 4),
                "delta_whole_bpw_nom": round(
                    (full_nom_bf16 - full_nom_fp8) * 8.0 / max(tot, 1.0), 4
                ),
                "text_gib_bf16_nom": round(text_nom_bf16 / BYTES_PER_GIB, 4),
                "text_gib_fp8_nom": round(text_nom_fp8 / BYTES_PER_GIB, 4),
                "text_bpw_bf16_nom": round(text_nom_bf16 * 8.0 / max(text_tot, 1.0), 4),
                "text_bpw_fp8_nom": round(text_nom_fp8 * 8.0 / max(text_tot, 1.0), 4),
                "full_gib_bf16_meas": round(full_meas_bf16 / BYTES_PER_GIB, 4),
                "full_gib_fp8_meas": round(full_meas_fp8 / BYTES_PER_GIB, 4),
                "delta_gib_meas": round((full_meas_bf16 - full_meas_fp8) / BYTES_PER_GIB, 4),
                "whole_bpw_bf16_meas": round(full_meas_bf16 * 8.0 / max(tot, 1.0), 4),
                "whole_bpw_fp8_meas": round(full_meas_fp8 * 8.0 / max(tot, 1.0), 4),
            }
        )
    return rows


def run_exp3_waterfill_and_throat(
    exp1_data: Mapping[str, Any],
    qwen_dir: Path,
    gemma_dir: Path,
    *,
    exp2_data: Mapping[str, Any] | None = None,
    waterfill_targets: Sequence[float] = DEFAULT_WATERFILL_TARGETS,
) -> dict[str, Any]:
    """Experiment 3: Cross-layer RD water-filling + embed_tokens throat ROI."""
    matrices = exp1_data["matrices"]
    # Build uniform lookup at gamma=1.5
    uniform_by_bpw: dict[float, dict[str, Any]] = {}
    for row in exp1_data["summary"]["overall"]:
        if abs(float(row["gamma"]) - 1.5) <= 1e-6:
            uniform_by_bpw[float(row["target_bpw"])] = row

    wf_rows: list[dict[str, Any]] = []
    for target in waterfill_targets:
        u_row = uniform_by_bpw[float(target)]
        wf_mse = solve_cross_layer_rd_waterfill(
            matrices, target_backbone_bpw=float(target), gamma=1.5, objective="mse"
        )
        wf_rel = solve_cross_layer_rd_waterfill(
            matrices, target_backbone_bpw=float(target), gamma=1.5, objective="rel_mse"
        )
        wf_prot_460 = solve_cross_layer_rd_waterfill(
            matrices,
            target_backbone_bpw=float(target),
            gamma=1.5,
            objective="rel_mse",
            min_bpw_by_layer_type={"full_attention": 4.60},
        )
        wf_prot_495 = solve_cross_layer_rd_waterfill(
            matrices,
            target_backbone_bpw=float(target),
            gamma=1.5,
            objective="rel_mse",
            min_bpw_by_layer_type={"full_attention": 4.95},
        )

        def _delta(res: dict[str, Any], base_row: Mapping[str, Any] = u_row) -> dict[str, Any]:
            u_mse = float(base_row["total_mse_sum"])
            r_mse = float(res["total_mse_sum"])
            mse_red_pct = (1.0 - r_mse / u_mse) * 100.0 if u_mse > 0.0 else 0.0
            return {
                "achieved_bpw": res["achieved_bpw"],
                "weighted_sqnr_db": res["weighted_sqnr_db"],
                "delta_weighted_sqnr_db": round(
                    res["weighted_sqnr_db"] - float(base_row["weighted_sqnr_db"]), 3
                ),
                "global_sqnr_db": res["global_sqnr_db"],
                "delta_global_sqnr_db": round(
                    res["global_sqnr_db"] - float(base_row["global_sqnr_db"]), 3
                ),
                "mse_reduction_pct": round(mse_red_pct, 2),
                "by_layer_type": res["by_layer_type"],
            }

        wf_rows.append(
            {
                "target_bpw": float(target),
                "uniform": {
                    "achieved_bpw": float(u_row["physical_bpw"]),
                    "weighted_sqnr_db": float(u_row["weighted_sqnr_db"]),
                    "global_sqnr_db": float(u_row["global_sqnr_db"]),
                },
                "wf_mse": _delta(wf_mse),
                "wf_rel_mse": _delta(wf_rel),
                "wf_full_attn_floor_460": _delta(wf_prot_460),
                "wf_full_attn_floor_495": _delta(wf_prot_495),
            }
        )

    # Also evaluate Gemma 4 26B throat inventory + Qwen3.5-4B throat inventory
    qwen_inv = measure_embed_throat_stats(qwen_dir)
    gemma_inv = measure_embed_throat_stats(gemma_dir)
    qwen_roi = compute_throat_roi_table(qwen_inv)
    gemma_roi = compute_throat_roi_table(gemma_inv)

    gemma_wf_rows: list[dict[str, Any]] = []
    if exp2_data is not None and exp2_data.get("matrices"):
        # Build representative 30-layer Gemma 4 26B scaled surrogate from Exp 2 averages.
        g_mats = exp2_data["matrices"]
        g_u: dict[float, dict[str, Any]] = {}
        for row in exp2_data["summary"]["overall"]:
            g_u[float(row["target_bpw"])] = row
        for target in waterfill_targets:
            if float(target) not in g_u:
                continue
            u_g = g_u[float(target)]
            g_rel = solve_cross_layer_rd_waterfill(
                g_mats,
                target_backbone_bpw=float(target),
                gamma=float(exp2_data["gamma"]),
                objective="rel_mse",
                min_bpw_by_layer_type={"full_attention": 4.60},
            )
            u_mse = float(u_g["total_mse_sum"])
            r_mse = float(g_rel["total_mse_sum"])
            gemma_wf_rows.append(
                {
                    "target_bpw": float(target),
                    "uniform_weighted_sqnr_db": float(u_g["weighted_sqnr_db"]),
                    "uniform_bpw": float(u_g["physical_bpw"]),
                    "wf_full_attn_460_bpw": g_rel["achieved_bpw"],
                    "wf_full_attn_460_weighted_sqnr_db": g_rel["weighted_sqnr_db"],
                    "delta_weighted_sqnr_db": round(
                        g_rel["weighted_sqnr_db"] - float(u_g["weighted_sqnr_db"]), 3
                    ),
                    "mse_reduction_pct": round((1.0 - r_mse / u_mse) * 100.0, 2)
                    if u_mse > 0.0
                    else 0.0,
                    "by_layer_type": g_rel["by_layer_type"],
                }
            )

    return {
        "qwen35_4b_cross_layer_waterfill": wf_rows,
        "gemma4_26b_rep_cross_layer_waterfill": gemma_wf_rows,
        "throat_roi": {
            "qwen35_4b": {"inventory": qwen_inv, "table": qwen_roi},
            "gemma4_26b": {"inventory": gemma_inv, "table": gemma_roi},
        },
    }


# ---------------------------------------------------------------------------
# Experiment 4: Bit-Exact Parallel CPU Dual-Target Silver v2 Checkpoint Packer
# ---------------------------------------------------------------------------


def _export_v2_multi_targets_from_sinq(
    name: str,
    weight: np.ndarray,
    *,
    sinq_result: SinqResult | None,
    sinq_absorbed: bool,
    use_sinq: bool,
    sinq_iters: int,
    sinq_tol: float,
    k_group: int,
    escape_target: float,
    outlier_guard_ratio: float | None,
    target_bpws: Sequence[float],
) -> dict[float, PackedLayerExport]:
    """Pack one 2D layer for multiple Format v2 target_bpws sharing Step 1-2 curves."""
    w = np.asarray(weight, dtype=np.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if use_sinq:
        sinq = (
            sinq_result
            if sinq_result is not None
            else sinq_normalize(w, num_iters=sinq_iters, tol=sinq_tol)
        )
        col_scales = sinq.col_scales
        eff_absorbed = bool(sinq_absorbed)
    else:
        col_scales = np.ones(cols, dtype=np.float32)
        eff_absorbed = False

    if use_sinq and not eff_absorbed:
        input_scale_bf16: np.ndarray | None = round_f32_to_bf16(col_scales)
        eff_col_scale = input_scale_bf16
    else:
        input_scale_bf16 = None
        eff_col_scale = col_scales.astype(np.float32, copy=False)

    num_kb = (cols + k_group - 1) // k_group
    num_blocks = rows * num_kb
    # Match allocate_escape_v2_nonlinear_numpy candidate inclusion rule bit-for-bit.
    curves_normal = prepare_escape_v2_nonlinear_curves_numpy(
        w,
        eff_col_scale,
        k_group=k_group,
        escape_target=escape_target,
        outlier_guard_ratio=outlier_guard_ratio,
        include_zero_escape_cand=(escape_target < 0.01),
        compute_cc_baseline=False,
    )

    prefix = _strip_weight_suffix(name)
    out: dict[float, PackedLayerExport] = {}
    for t_bpw in target_bpws:
        explicit_b = _v2_target_escape_bytes_from_bpw(rows, cols, k_group, float(t_bpw))
        if 0 < explicit_b < num_blocks and not (escape_target < 0.01):
            curves_use = prepare_escape_v2_nonlinear_curves_numpy(
                w,
                eff_col_scale,
                k_group=k_group,
                escape_target=escape_target,
                outlier_guard_ratio=outlier_guard_ratio,
                include_zero_escape_cand=True,
                compute_cc_baseline=False,
            )
        else:
            curves_use = curves_normal

        q, fused_row_scale = solve_escape_v2_nonlinear_from_curves_numpy(
            curves_use,
            escape_target=escape_target,
            target_bpw=float(t_bpw),
        )
        pack_v2 = pack_escape_int7_v2_numpy(q, k_group=k_group)
        tensors_v2, extra_bpw = _build_v2_escape_tensors(
            prefix, pack_v2, fused_row_scale, input_scale_bf16
        )
        recon = (q.astype(np.float32) * fused_row_scale[:, None]) * eff_col_scale[None, :]
        sqnr = compute_sqnr_db(w, recon)
        bpw_v2 = pack_v2.effective_bpw() + extra_bpw
        out[float(t_bpw)] = PackedLayerExport(
            tensor_name=name,
            prefix=prefix,
            layer_type=classify_layer_name(name),
            rows=rows,
            cols=cols,
            k_group=k_group,
            logical_bits=7,
            escape_target=float(escape_target),
            actual_escape_rate=pack_v2.escape_rate,
            num_escapes=pack_v2.num_escapes,
            effective_bpw_esc8=bpw_v2,
            effective_bpw_esc6=bpw_v2,
            sqnr_db=sqnr,
            sinq_used=use_sinq,
            sinq_absorbed=eff_absorbed,
            tensors=tensors_v2,
            pack=pack_v2,
            format_version=FORMAT_VERSION_V2,
        )
    return out


def _pack_2d_unit_worker(
    unit: dict[str, Any],
) -> tuple[dict[float, dict[str, PackedLayerExport]], dict[str, np.ndarray], dict[str, str | None]]:
    """Process one independent topological 2D unit for all target_bpws on CPU."""
    kind = str(unit["kind"])
    entries: dict[str, SafetensorEntry] = unit["entries"]
    target_bpws: tuple[float, ...] = unit["target_bpws"]
    use_sinq: bool = unit["use_sinq"]
    sinq_iters: int = unit["sinq_iters"]
    sinq_tol: float = unit["sinq_tol"]
    k_group: int = unit["k_group"]
    escape_target: float = unit["escape_target"]
    outlier_guard_ratio: float | None = unit["outlier_guard_ratio"]
    zero_centered_norm: bool = unit["zero_centered_norm"]

    exported: dict[float, dict[str, PackedLayerExport]] = {float(b): {} for b in target_bpws}
    modified_passthrough: dict[str, np.ndarray] = {}
    absorption_target: dict[str, str | None] = {}

    def _record(name: str, multi: dict[float, PackedLayerExport], target_norm: str | None) -> None:
        for b, exp in multi.items():
            exported[b][name] = exp
        absorption_target[name] = target_norm

    if kind == "norm_group":
        anchor_norm: str = unit["anchor_norm"]
        norm_bias_name: str | None = unit["norm_bias_name"]
        consumers: list[str] = unit["consumers"]
        unit_downs: list[str] = unit["unit_downs"]
        down_to_up: dict[str, tuple[str, str | None]] = unit["down_to_up"]
        unit_entries = [entries[n] for n in unit["unit_names"]]
        loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

        for d_name in unit_downs:
            up_name, up_bias_name = down_to_up[d_name]
            w_down = loaded[d_name]
            sinq_down = sinq_normalize(w_down, num_iters=sinq_iters, tol=sinq_tol)
            b_up = loaded[up_bias_name] if up_bias_name is not None else None
            w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
                loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
            )
            loaded[up_name] = w_up_mod
            if b_up_mod is not None and up_bias_name is not None:
                modified_passthrough[up_bias_name] = b_up_mod
            multi = _export_v2_multi_targets_from_sinq(
                d_name,
                w_down,
                sinq_result=sinq_down,
                sinq_absorbed=True,
                use_sinq=True,
                sinq_iters=sinq_iters,
                sinq_tol=sinq_tol,
                k_group=k_group,
                escape_target=escape_target,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpws=target_bpws,
            )
            _record(d_name, multi, up_name)

        shared = compute_shared_col_scales(
            [loaded[c_name] for c_name in consumers],
            num_iters=sinq_iters,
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
            multi = _export_v2_multi_targets_from_sinq(
                c_name,
                loaded[c_name],
                sinq_result=sinq_c,
                sinq_absorbed=True,
                use_sinq=True,
                sinq_iters=sinq_iters,
                sinq_tol=sinq_tol,
                k_group=k_group,
                escape_target=escape_target,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpws=target_bpws,
            )
            _record(c_name, multi, anchor_norm)
        return exported, modified_passthrough, absorption_target

    if kind == "sibling_group":
        consumers = unit["consumers"]
        unit_downs = unit["unit_downs"]
        down_to_up = unit["down_to_up"]
        unit_entries = [entries[n] for n in unit["unit_names"]]
        loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

        for d_name in unit_downs:
            up_name, up_bias_name = down_to_up[d_name]
            w_down = loaded[d_name]
            sinq_down = sinq_normalize(w_down, num_iters=sinq_iters, tol=sinq_tol)
            b_up = loaded[up_bias_name] if up_bias_name is not None else None
            w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
                loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
            )
            loaded[up_name] = w_up_mod
            if b_up_mod is not None and up_bias_name is not None:
                modified_passthrough[up_bias_name] = b_up_mod
            multi = _export_v2_multi_targets_from_sinq(
                d_name,
                w_down,
                sinq_result=sinq_down,
                sinq_absorbed=True,
                use_sinq=True,
                sinq_iters=sinq_iters,
                sinq_tol=sinq_tol,
                k_group=k_group,
                escape_target=escape_target,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpws=target_bpws,
            )
            _record(d_name, multi, up_name)

        shared = compute_shared_col_scales(
            [loaded[c_name] for c_name in consumers],
            num_iters=sinq_iters,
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
            multi = _export_v2_multi_targets_from_sinq(
                c_name,
                loaded[c_name],
                sinq_result=sinq_c,
                sinq_absorbed=False,
                use_sinq=True,
                sinq_iters=sinq_iters,
                sinq_tol=sinq_tol,
                k_group=k_group,
                escape_target=escape_target,
                outlier_guard_ratio=outlier_guard_ratio,
                target_bpws=target_bpws,
            )
            _record(c_name, multi, None)
        return exported, modified_passthrough, absorption_target

    if kind == "down_up_pair":
        d_name = unit["d_name"]
        up_name = unit["up_name"]
        up_bias_name = unit["up_bias_name"]
        unit_entries = [entries[n] for n in unit["unit_names"]]
        loaded = {e.name: mat for e, mat in iter_loaded_safetensors(unit_entries)}

        w_down = loaded[d_name]
        sinq_down = sinq_normalize(w_down, num_iters=sinq_iters, tol=sinq_tol)
        b_up = loaded[up_bias_name] if up_bias_name is not None else None
        w_up_mod, b_up_mod = absorb_sinq_into_prev_linear(
            loaded[up_name], b_up, sinq_down.col_scales, activation="gated_linear"
        )
        if b_up_mod is not None and up_bias_name is not None:
            modified_passthrough[up_bias_name] = b_up_mod

        multi_d = _export_v2_multi_targets_from_sinq(
            d_name,
            w_down,
            sinq_result=sinq_down,
            sinq_absorbed=True,
            use_sinq=True,
            sinq_iters=sinq_iters,
            sinq_tol=sinq_tol,
            k_group=k_group,
            escape_target=escape_target,
            outlier_guard_ratio=outlier_guard_ratio,
            target_bpws=target_bpws,
        )
        _record(d_name, multi_d, up_name)

        multi_u = _export_v2_multi_targets_from_sinq(
            up_name,
            w_up_mod,
            sinq_result=None,
            sinq_absorbed=False,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            sinq_tol=sinq_tol,
            k_group=k_group,
            escape_target=escape_target,
            outlier_guard_ratio=outlier_guard_ratio,
            target_bpws=target_bpws,
        )
        _record(up_name, multi_u, None)
        return exported, modified_passthrough, absorption_target

    # Standalone
    name = unit["name"]
    ((_, mat),) = list(iter_loaded_safetensors([entries[name]]))
    multi = _export_v2_multi_targets_from_sinq(
        name,
        mat,
        sinq_result=None,
        sinq_absorbed=False,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        sinq_tol=sinq_tol,
        k_group=k_group,
        escape_target=escape_target,
        outlier_guard_ratio=outlier_guard_ratio,
        target_bpws=target_bpws,
    )
    _record(name, multi, None)
    return exported, modified_passthrough, absorption_target


def _build_2d_units(
    entries_by_name: Mapping[str, SafetensorEntry],
    selected_entries: Sequence[SafetensorEntry],
    *,
    use_sinq: bool,
    sinq_iters: int,
    sinq_tol: float,
    k_group: int,
    escape_target: float,
    outlier_guard_ratio: float | None,
    zero_centered_norm: bool,
    target_bpws: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Partition selected 2D entries into independent SINQ topological units."""
    selected_names = {e.name for e in selected_entries}
    if use_sinq:
        down_to_up, norm_groups = _discover_sinq_topology(entries_by_name, selected_names)
        claimed_consumers = {c for _, cs in norm_groups.values() for c in cs}
        sibling_groups = _discover_unabsorbed_sibling_groups(
            entries_by_name, selected_names, claimed_consumers
        )
    else:
        down_to_up, norm_groups, sibling_groups = {}, {}, {}

    up_to_down = {up_name: down_name for down_name, (up_name, _) in down_to_up.items()}
    consumer_to_norm = {c: n for n, (_, cs) in norm_groups.items() for c in cs}
    consumer_to_sib = {c: s for s, cs in sibling_groups.items() for c in cs}

    common = {
        "target_bpws": target_bpws,
        "use_sinq": use_sinq,
        "sinq_iters": sinq_iters,
        "sinq_tol": sinq_tol,
        "k_group": k_group,
        "escape_target": escape_target,
        "outlier_guard_ratio": outlier_guard_ratio,
        "zero_centered_norm": zero_centered_norm,
    }

    handled: set[str] = set()
    units: list[dict[str, Any]] = []

    for entry in selected_entries:
        if entry.name in handled:
            continue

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
            uniq_names = list(dict.fromkeys(unit_names))
            units.append(
                {
                    **common,
                    "kind": "norm_group",
                    "anchor_norm": anchor_norm,
                    "norm_bias_name": norm_bias_name,
                    "consumers": list(consumers),
                    "unit_downs": unit_downs,
                    "down_to_up": {d: down_to_up[d] for d in unit_downs},
                    "unit_names": uniq_names,
                    "entries": {n: entries_by_name[n] for n in uniq_names},
                }
            )
            handled.update(consumers)
            handled.update(unit_downs)
            continue

        anchor_sib = consumer_to_sib.get(entry.name)
        if anchor_sib is None and entry.name in down_to_up:
            paired_up, _ = down_to_up[entry.name]
            anchor_sib = consumer_to_sib.get(paired_up)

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
            uniq_names = list(dict.fromkeys(unit_names))
            units.append(
                {
                    **common,
                    "kind": "sibling_group",
                    "consumers": list(consumers),
                    "unit_downs": unit_downs,
                    "down_to_up": {d: down_to_up[d] for d in unit_downs},
                    "unit_names": uniq_names,
                    "entries": {n: entries_by_name[n] for n in uniq_names},
                }
            )
            handled.update(consumers)
            handled.update(unit_downs)
            continue

        if entry.name in down_to_up or entry.name in up_to_down:
            d_name = entry.name if entry.name in down_to_up else up_to_down[entry.name]
            up_name, up_bias_name = down_to_up[d_name]
            unit_names = [d_name, up_name] + ([up_bias_name] if up_bias_name is not None else [])
            units.append(
                {
                    **common,
                    "kind": "down_up_pair",
                    "d_name": d_name,
                    "up_name": up_name,
                    "up_bias_name": up_bias_name,
                    "unit_names": unit_names,
                    "entries": {n: entries_by_name[n] for n in unit_names},
                }
            )
            handled.update({d_name, up_name})
            continue

        units.append(
            {
                **common,
                "kind": "standalone",
                "name": entry.name,
                "entries": {entry.name: entry},
            }
        )
        handled.add(entry.name)

    return units


def pack_silver_v2_dual_checkpoints_cpu(
    model_dir: Path,
    target_bpw_to_out_dir: Mapping[float, Path],
    *,
    workers: int = 8,
    escape_target: float = 0.18,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    sinq_tol: float = DEFAULT_GOLD_V2_SINQ_TOL,
    k_group: int = 256,
    outlier_guard_ratio: float | None = DEFAULT_OUTLIER_GUARD_RATIO,
    skip_vision: bool = True,
    skip_patterns: Sequence[str] = ("router",),
    min_dim: int = 16,
    max_shard_size_gb: float = 5.0,
) -> dict[float, dict[str, Any]]:
    """Pack multiple dense Format v2 Silver checkpoints in parallel on CPU, bit-exact with
    ``pack_gold_checkpoint(..., format_version='0.2', device='cpu', target_bpw=...)``.
    """
    src_path = Path(model_dir)
    hf_cfg_path = src_path / "config.json"
    hf_config = json.loads(hf_cfg_path.read_text(encoding="utf-8")) if hf_cfg_path.is_file() else {}
    model_type = str(hf_config.get("model_type", "")).lower()
    text_mt = str(hf_config.get("text_config", {}).get("model_type", "")).lower()
    zero_centered_norm = any(
        k in f"{model_type} {text_mt}" for k in ("qwen3_5", "qwen3.5", "gemma")
    )

    all_entries = list(iter_safetensors_entries(src_path))
    by_name = {e.name: e for e in all_entries}

    selected_2d_entries: list[SafetensorEntry] = []
    embed_entries: list[SafetensorEntry] = []
    bitmap_linear_entries: list[SafetensorEntry] = []
    skipped_records: list[dict[str, Any]] = []
    skipped_small_2d_prefixes: list[str] = []
    control_plane_skip_hints: list[str] = []
    base_layer_overrides: dict[str, LayerFormatSpec] = {}

    bitmap_spec = LayerFormatSpec(
        primitive=FormatPrimitive.BITMAP_BF16_FP8,
        logical_bits=16,
        scale_granularity=ScaleGranularity.PER_CHANNEL,
        k_group=k_group,
        sinq_absorbed=False,
        use_hadamard=False,
    )

    for entry in all_entries:
        if len(entry.shape) != 2:
            continue
        layer_type = classify_layer_name(entry.name)
        if skip_vision and layer_type == "vision":
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "vision_bf16_lossless"}
            )
            continue
        if layer_type == "embed_or_head":
            base_layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
            embed_entries.append(entry)
            continue
        if _is_control_plane_tensor(entry.name):
            skipped_records.append(
                {
                    "tensor": entry.name,
                    "layer_type": layer_type,
                    "reason": "control_plane_bf16_lossless",
                }
            )
            control_plane_skip_hints.append(_strip_weight_suffix(entry.name))
            continue
        if any(pat.lower() in entry.name.lower() for pat in skip_patterns):
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "skip_pattern"}
            )
            continue
        if min(int(entry.shape[0]), int(entry.shape[1])) < min_dim:
            skipped_records.append(
                {"tensor": entry.name, "layer_type": layer_type, "reason": "below_min_dim"}
            )
            skipped_small_2d_prefixes.append(_strip_weight_suffix(entry.name))
            continue
        if _is_draft_head_tensor(entry.name):
            base_layer_overrides[_strip_weight_suffix(entry.name)] = bitmap_spec
            bitmap_linear_entries.append(entry)
            continue
        selected_2d_entries.append(entry)

    target_bpws = tuple(float(b) for b in target_bpw_to_out_dir.keys())
    units = _build_2d_units(
        by_name,
        selected_2d_entries,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        sinq_tol=sinq_tol,
        k_group=k_group,
        escape_target=escape_target,
        outlier_guard_ratio=outlier_guard_ratio,
        zero_centered_norm=zero_centered_norm,
        target_bpws=target_bpws,
    )

    exported_by_target: dict[float, dict[str, PackedLayerExport]] = {b: {} for b in target_bpws}
    modified_passthrough: dict[str, np.ndarray] = {}
    absorption_target_by_layer: dict[str, str | None] = {}

    if workers > 1 and len(units) > 1:
        t_u0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init_single_thread) as ex:
            for u_idx, (unit_exp, unit_mod, unit_abs) in enumerate(
                ex.map(_pack_2d_unit_worker, units), start=1
            ):
                for b in target_bpws:
                    exported_by_target[b].update(unit_exp[b])
                modified_passthrough.update(unit_mod)
                absorption_target_by_layer.update(unit_abs)
                if u_idx % 10 == 0 or u_idx == len(units):
                    dt = time.perf_counter() - t_u0
                    print(
                        f"  [Exp 4] packed {u_idx}/{len(units)} 2D units ({dt:.1f}s elapsed)",
                        flush=True,
                    )
    else:
        for unit in units:
            unit_exp, unit_mod, unit_abs = _pack_2d_unit_worker(unit)
            for b in target_bpws:
                exported_by_target[b].update(unit_exp[b])
            modified_passthrough.update(unit_mod)
            absorption_target_by_layer.update(unit_abs)

    # Encode shared 0-ULP bitmap_bf16 embed + MTP layers ONCE (identical across Silver targets).
    embed_packed: list[tuple[str, dict[str, np.ndarray], dict[str, Any]]] = []
    for entry in embed_entries:
        ((_, emb_mat),) = list(iter_loaded_safetensors([entry]))
        emb_tensors, emb_rec = _export_bitmap_bf16_layer(
            entry.name, emb_mat, k_group=k_group, resolved_device="cpu"
        )
        embed_packed.append((entry.name, emb_tensors, emb_rec))
        del emb_mat

    bitmap_lin_packed: list[tuple[str, dict[str, np.ndarray], dict[str, Any]]] = []
    for entry in bitmap_linear_entries:
        ((_, lin_mat),) = list(iter_loaded_safetensors([entry]))
        lin_tensors, lin_rec = _export_bitmap_bf16_layer(
            entry.name, lin_mat, k_group=k_group, resolved_device="cpu"
        )
        bitmap_lin_packed.append((entry.name, lin_tensors, lin_rec))
        del lin_mat

    selected_2d_names = {e.name for e in selected_2d_entries}
    consumed_all = (
        selected_2d_names
        | {e.name for e in embed_entries}
        | {e.name for e in bitmap_linear_entries}
    )

    max_shard_bytes = int(round(float(max_shard_size_gb) * 1_000_000_000))
    manifests: dict[float, dict[str, Any]] = {}

    for t_bpw, out_dir in target_bpw_to_out_dir.items():
        t_bpw_f = float(t_bpw)
        dst_path = Path(out_dir)
        dst_path.mkdir(parents=True, exist_ok=True)
        layer_overrides = dict(base_layer_overrides)

        shard_writer = ShardedSafetensorsWriter(
            dst_path,
            max_shard_bytes=max_shard_bytes,
            metadata={
                "bitloom_format_version": FORMAT_VERSION_V2,
                "bitloom_gold_version": "2.0",
                "bitloom_recipe": "bitloom_gold_v2",
            },
        )
        try:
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

            exp_map = exported_by_target[t_bpw_f]
            for entry in selected_2d_entries:
                exp2d = exp_map.pop(entry.name)
                bf16_2d = (
                    {f"{exp2d.prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"}
                    if exp2d.has_input_scale
                    else set()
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

            embed_records: list[dict[str, Any]] = []
            embed_orig_bytes = 0
            embed_packed_bytes = 0
            for _, emb_tensors, emb_rec in embed_packed:
                shard_writer.add_arrays(emb_tensors)
                embed_records.append(emb_rec)
                embed_orig_bytes += int(emb_rec["original_bf16_bytes"])
                embed_packed_bytes += int(emb_rec["packed_bytes"])

            bitmap_linear_records: list[dict[str, Any]] = []
            bitmap_linear_orig_bytes = 0
            bitmap_linear_packed_bytes = 0
            for _, lin_tensors, lin_rec in bitmap_lin_packed:
                shard_writer.add_arrays(lin_tensors)
                bitmap_linear_records.append(lin_rec)
                bitmap_linear_orig_bytes += int(lin_rec["original_bf16_bytes"])
                bitmap_linear_packed_bytes += int(lin_rec["packed_bytes"])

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
                    passthrough_gpu_resident_bytes += int(
                        entry.data_offsets[1] - entry.data_offsets[0]
                    )
                    raw_gpu_passthrough_count += 1

            weights_files, weights_index_file, total_checkpoint_tensor_bytes, _ = (
                shard_writer.finalize()
            )
        except Exception:
            shard_writer.cleanup()
            raise

        default_sinq_absorbed = bool(use_sinq and dense_absorbed_count > 0)
        for prefix, sinq_abs in dense_sinq_absorbed_by_prefix.items():
            if sinq_abs != default_sinq_absorbed:
                layer_overrides[prefix] = LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6,
                    logical_bits=7,
                    scale_granularity=ScaleGranularity.PER_CHANNEL,
                    k_group=k_group,
                    sinq_absorbed=sinq_abs,
                    use_hadamard=False,
                    escape_value_bits=6,
                )

        raw_skip_hints: list[str] = []
        if skip_vision:
            raw_skip_hints.extend(
                ["visual", "vision_tower", "embed_vision", "audio_tower", "embed_audio"]
            )
        raw_skip_hints.append("router")
        raw_skip_hints.extend(control_plane_skip_hints)
        if skip_patterns:
            raw_skip_hints.extend(str(p) for p in skip_patterns)
        raw_skip_hints.extend(skipped_small_2d_prefixes)
        skip_layer_hints = list(dict.fromkeys(raw_skip_hints))

        weights_filename = (
            weights_index_file if weights_index_file is not None else weights_files[0]
        )
        passthrough_count = len(modified_passthrough) + raw_gpu_passthrough_count
        default_spec = LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=7,
            scale_granularity=ScaleGranularity.PER_CHANNEL,
            k_group=k_group,
            sinq_absorbed=default_sinq_absorbed,
            use_hadamard=False,
            escape_value_bits=6,
        )

        config = BitLoomConfig(
            format_version=FORMAT_VERSION_V2,
            activation_dtype=ActivationDtype.BF16,
            online_packing=False,
            default_layer_spec=default_spec,
            layer_overrides=layer_overrides,
            super_expert_policy=SuperExpertPolicy(enabled=False),
            metadata={
                "source_path": str(src_path),
                "format_version": FORMAT_VERSION_V2,
                "gold_version": "2.0",
                "recipe": "bitloom_gold_v2",
                "all_bitmap_bf16": False,
                "online_packing": False,
                "use_sinq": use_sinq,
                "sinq_iters": sinq_iters,
                "sinq_tol": sinq_tol,
                "target_escape_rate": float(escape_target),
                "target_bpw": t_bpw_f,
                "outlier_guard_ratio": outlier_guard_ratio,
                "escape_value_bits": 6,
                "k_group": k_group,
                "rmsnorm_zero_centered": zero_centered_norm,
                "lm_head_bitmap_bf16": True,
                "draft_quant_mode": "bitmap_bf16",
                "quantize_multimodal_towers": not bool(skip_vision),
                "pack_device": "cpu",
                "weights_file": weights_filename,
                "weights_files": weights_files,
                **(
                    {"weights_index_file": weights_index_file}
                    if weights_index_file is not None
                    else {}
                ),
                "weights_format": "safetensors",
                "packed_moe_layers": 0,
                "packed_dense_layers": len(dense_records),
                "packed_bitmap_embed_layers": len(embed_records),
                "packed_bitmap_linear_layers": len(bitmap_linear_records),
                "absorbed_dense_layers": dense_absorbed_count,
                "unabsorbed_dense_layers": dense_unabsorbed_count,
                "passthrough_tensors": passthrough_count,
                "gpu_resident_bytes": total_checkpoint_tensor_bytes,
                "host_offload_ngram_bytes": 0,
                "host_offload_ngram_tensors": 0,
                **({"skip_layers": skip_layer_hints} if skip_layer_hints else {}),
            },
        )
        (dst_path / "bitloom_config.json").write_text(config.to_json() + "\n", encoding="utf-8")
        _copy_hf_auxiliary_files(src_path, dst_path, hf_config=hf_config, bitloom_config=config)

        bitmap_linear_params = sum(int(r["num_params"]) for r in bitmap_linear_records)
        total_orig_bytes = dense_orig_bytes + embed_orig_bytes + bitmap_linear_orig_bytes
        total_packed_bytes = dense_packed_bytes + embed_packed_bytes + bitmap_linear_packed_bytes
        total_quant_params = (
            dense_params + sum(int(r["num_params"]) for r in embed_records) + bitmap_linear_params
        )

        manifest: dict[str, Any] = {
            "source": str(src_path),
            "output_dir": str(dst_path),
            "format_version": FORMAT_VERSION_V2,
            "gold_version": "2.0",
            "recipe": "bitloom_gold_v2",
            "all_bitmap_bf16": False,
            "config_file": "bitloom_config.json",
            "hf_config_file": "config.json",
            "weights_file": weights_filename,
            "weights_files": weights_files,
            "weights_index_file": weights_index_file,
            "weights_format": "safetensors",
            "max_shard_size_gb": float(max_shard_size_gb),
            "host_offload_ngram_shards": [],
            "online_packing": False,
            "logical_bits": 7,
            "escape_value_bits": 6,
            "escape_target": float(escape_target),
            "target_bpw": t_bpw_f,
            "use_sinq": use_sinq,
            "rmsnorm_zero_centered": zero_centered_norm,
            "k_group": k_group,
            "max_super_experts": 0,
            "lm_head_bitmap_bf16": True,
            "draft_quant_mode": "bitmap_bf16",
            "pack_device": "cpu",
            "peak_gpu_memory_mib": None,
            "summary": {
                "packed_moe_layers": 0,
                "packed_dense_layers": len(dense_records),
                "packed_bitmap_embed_layers": len(embed_records),
                "packed_bitmap_linear_layers": len(bitmap_linear_records),
                "absorbed_dense_layers": dense_absorbed_count,
                "unabsorbed_dense_layers": dense_unabsorbed_count,
                "skipped_2d_layers": len(skipped_records),
                "passthrough_tensors": passthrough_count,
                "host_offload_ngram_tensors": 0,
                "absorbed_norm_or_bias_tensors": len(modified_passthrough),
                "moe_backbone_params": 0,
                "moe_super_params": 0,
                "dense_params": dense_params,
                "bitmap_linear_params": bitmap_linear_params,
                "total_packed_params": total_quant_params,
                "lossy_escape_rate": round(dense_escapes / dense_params, 6)
                if dense_params > 0
                else 0.0,
                "dense_weighted_sqnr_db": (
                    _safe_round(dense_sqnr_num / dense_sqnr_den, 3)
                    if dense_sqnr_den > 0.0
                    else None
                ),
                "dense_effective_bpw": (
                    round((dense_packed_bytes * 8.0) / dense_params, 4) if dense_params > 0 else 0.0
                ),
                "moe_original_bf16_bytes": 0,
                "moe_packed_bytes": 0,
                "dense_original_bf16_bytes": dense_orig_bytes,
                "dense_packed_bytes": dense_packed_bytes,
                "embed_original_bf16_bytes": embed_orig_bytes,
                "embed_packed_bytes": embed_packed_bytes,
                "bitmap_linear_original_bf16_bytes": bitmap_linear_orig_bytes,
                "bitmap_linear_packed_bytes": bitmap_linear_packed_bytes,
                "passthrough_gpu_resident_bytes": passthrough_gpu_resident_bytes,
                "gpu_resident_bytes": total_checkpoint_tensor_bytes,
                "host_offload_ngram_bytes": 0,
                "total_checkpoint_tensor_bytes": total_checkpoint_tensor_bytes,
                "original_bf16_bytes": total_orig_bytes,
                "packed_bytes": total_packed_bytes,
                "effective_packed_bpw": (
                    round((total_packed_bytes * 8.0) / total_quant_params, 4)
                    if total_quant_params > 0
                    else 0.0
                ),
                "compression_ratio_vs_bf16": (
                    round(total_orig_bytes / total_packed_bytes, 4)
                    if total_packed_bytes > 0
                    else 0.0
                ),
            },
            "moe_layers": [],
            "dense_layers": dense_records,
            "bitmap_embed_layers": embed_records,
            "bitmap_linear_layers": bitmap_linear_records,
            "skipped": skipped_records,
        }
        (dst_path / "pack_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        manifests[t_bpw_f] = manifest

    return manifests


def verify_packed_silver_checkpoint_cpu(
    ckpt_dir: Path,
    *,
    expected_target_bpw: float,
    sample_check_prefix: str = "model.language_model.layers.3.self_attn.o_proj",
) -> dict[str, Any]:
    """Verify a packed Silver Format v2 checkpoint against bench_v2_matrix_accuracy guards."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from bench.bench_v2_matrix_accuracy import validate_bitloom_v2_checkpoint  # noqa: PLC0415

    guard_info = validate_bitloom_v2_checkpoint(ckpt_dir, is_draft=False)
    manifest = json.loads((ckpt_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    bcfg = json.loads((ckpt_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    hf_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    # Verify tokenizer auxiliary files are present (for vLLM / bench_v2_matrix_accuracy)
    tokenizer_files = [
        f
        for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
        if (ckpt_dir / f).is_file()
    ]

    # CPU dequantization roundtrip sanity check on one representative layer (zero NaN/Inf)
    entries = {e.name: e for e in iter_safetensors_entries(ckpt_dir)}
    dequant_ok = False
    dequant_shape: list[int] | None = None
    mp_key = f"{sample_check_prefix}.main_plane"
    if mp_key in entries:
        dtype_map = {
            "U8": np.uint8,
            "I8": np.int8,
            "U16": np.uint16,
            "I16": np.int16,
            "U32": np.uint32,
            "I32": np.int32,
            "U64": np.uint64,
            "I64": np.int64,
            "F16": np.float16,
            "F32": np.float32,
            "F64": np.float64,
        }
        prefix_entries = [
            e for name, e in entries.items() if name.startswith(f"{sample_check_prefix}.")
        ]
        loaded_t: dict[str, np.ndarray] = {}
        for pe in prefix_entries:
            raw = load_safetensor_raw_bytes(pe)
            if pe.dtype == "BF16":
                loaded_t[pe.name] = decode_bf16_bytes(raw, pe.shape)
            else:
                loaded_t[pe.name] = np.frombuffer(raw, dtype=dtype_map[pe.dtype]).reshape(pe.shape)
        layer_meta = next(
            (r for r in manifest["dense_layers"] if r["prefix"] == sample_check_prefix), None
        )
        if layer_meta is not None:
            recon = dequantize_packed_tensors(
                sample_check_prefix,
                loaded_t,
                rows=int(layer_meta["shape"][0]),
                cols=int(layer_meta["shape"][1]),
                logical_bits=7,
                k_group=int(layer_meta["k_group"]),
                escape_value_bits=6,
            )
            dequant_ok = bool(np.all(np.isfinite(recon)))
            dequant_shape = list(recon.shape)

    summary = manifest["summary"]
    return {
        "ckpt_dir": str(ckpt_dir),
        "expected_target_bpw": expected_target_bpw,
        "v2_guard": guard_info,
        "config_quant_format_version": hf_cfg.get("quantization_config", {}).get("format_version"),
        "bitloom_config_target_bpw": bcfg.get("metadata", {}).get("target_bpw"),
        "tokenizer_files": tokenizer_files,
        "packed_dense_layers": summary["packed_dense_layers"],
        "dense_effective_bpw": summary.get("dense_effective_bpw"),
        "dense_weighted_sqnr_db": summary.get("dense_weighted_sqnr_db"),
        "lossy_escape_rate": summary.get("lossy_escape_rate"),
        "total_checkpoint_gib": round(summary["total_checkpoint_tensor_bytes"] / BYTES_PER_GIB, 4),
        "dequant_roundtrip_ok": dequant_ok,
        "dequant_sample_shape": dequant_shape,
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------


def format_silver_ablation_markdown(report: Mapping[str, Any]) -> str:
    """Format W099 BitLoom Silver ablation report into concise, evidence-rich Markdown."""
    lines: list[str] = [
        "# W099: BitLoom Silver (4.15–4.60 bpw) 零格式改动率失真消融与实包报告",
        "",
        '- **执行环境**: 100% CPU + NumPy（`CUDA_VISIBLE_DEVICES=""`，零 GPU 触碰）',
        (
            "- **物理格式**: Format v2 (`escape_int7_v2`, `k_group=256`, "
            "4/5/6-bit 自适应变长尾流，**零格式改动**)"
        ),
        "",
    ]

    # --- Exp 1 ---
    exp1 = report.get("exp1_qwen35_4b")
    if exp1:
        lines.extend(
            [
                "## 实验 1：Qwen3.5-4B 全量 248 矩阵率失真网格与 L2 行尺度精修增益",
                "",
                (
                    f"- 矩阵数: **{exp1['num_matrices']}**"
                    f"（总参数 `{exp1['total_params'] / 1e9:.3f}B`），"
                    f"每矩阵确定性等距抽样 `{exp1['sample_rows']}` 完整 K 行"
                    f"（全矩阵 SINQ `tol={exp1['sinq_tol']}`），耗时 `{exp1['elapsed_sec']}s`。"
                ),
                "",
                "### 1.1 全量 248 矩阵总览 (`target_bpw × gamma`)",
                "",
                (
                    "| `gamma` | `target_bpw` | 实测 `bpw` | 逃逸率 | 加权 SQNR (dB) | "
                    "全局 SQNR (dB) | Step-6 L2 精修增益 (dB) | 相对未精修候选总增益 (dB) | "
                    "尾宽分布 `(4b/5b/6b)` | 最大绝对误差 |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
            ]
        )
        for r in exp1["summary"]["overall"]:
            modes = (
                f"{r['mode_4b_frac'] * 100:.1f}% / "
                f"{r['mode_5b_frac'] * 100:.1f}% / "
                f"{r['mode_6b_frac'] * 100:.1f}%"
            )
            lines.append(
                f"| {r['gamma']:.1f} | {r['target_bpw']:.2f} | {r['physical_bpw']:.4f} | "
                f"{r['escape_rate'] * 100:.2f}% | **{r['weighted_sqnr_db']:.3f}** | "
                f"{r['global_sqnr_db']:.3f} | +{r['l2_refit_step6_gain_db']:.4f} | "
                f"+{r['l2_refit_total_gain_db']:.4f} | {modes} | {r['max_abs_err']:.5f} |"
            )

        lines.extend(
            [
                "",
                "### 1.2 分层类型对比（`gamma = 1.5`）",
                "",
                (
                    "| `target_bpw` | Full Attn SQNR (dB) | Full Attn bpw | "
                    "Linear Attn SQNR (dB) | Linear Attn bpw | MLP SQNR (dB) | MLP bpw |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        lt_map: dict[tuple[str, float], dict[str, Any]] = {}
        for lt, rows in exp1["summary"]["by_layer_type"].items():
            for r in rows:
                if abs(float(r["gamma"]) - 1.5) <= 1e-6:
                    lt_map[(lt, float(r["target_bpw"]))] = r
        for tb in exp1["target_bpws"]:
            fa = lt_map.get(("full_attention", float(tb)), {})
            la = lt_map.get(("linear_attention", float(tb)), {})
            ml = lt_map.get(("mlp", float(tb)), {})
            lines.append(
                f"| {tb:.2f} | {fa.get('weighted_sqnr_db', 0):.3f} | "
                f"{fa.get('physical_bpw', 0):.4f} | "
                f"{la.get('weighted_sqnr_db', 0):.3f} | "
                f"{la.get('physical_bpw', 0):.4f} | "
                f"{ml.get('weighted_sqnr_db', 0):.3f} | "
                f"{ml.get('physical_bpw', 0):.4f} |"
            )
        lines.append("")

    # --- Exp 2 ---
    exp2 = report.get("exp2_gemma4_26b")
    if exp2:
        lines.extend(
            [
                "## 实验 2：Gemma 4 26B 代表层（Full Attn / SWA / Dense MLP / MoE 专家）率失真对比",
                "",
                (
                    f"- 代表层: `{exp2['rep_layers']}`（类型 `{exp2['rep_layer_types']}`），"
                    f"每层 MoE 128 专家等距抽样 `{len(exp2['moe_expert_ids'])}` 个"
                    f"（`{exp2['moe_expert_ids']}`），`gamma={exp2['gamma']}`，"
                    f"耗时 `{exp2['elapsed_sec']}s`。"
                ),
                (
                    "- **关键几何发现**: Gemma 4 26B `experts.down_proj` 形状为 "
                    "`[128, 2816, 704]`，`K=704` 非 `256` 整数倍（`num_kb=3`, `pad_cols=64`），"
                    "导致 4-bit 主平面 + 偏移 + 尺度的物理底噪高达 `~4.48 bpw`；"
                    "`target_bpw <= 4.45` 时 `down_proj` 逃逸字节预算归零"
                    "（退化为纯 4-bit 主平面），"
                    "而 `experts.gate_up_proj`（`K=2816 = 11×256`）零填充损耗。"
                ),
                "",
                (
                    "| `target_bpw` | Full Attn SQNR (bpw) | SWA Attn SQNR (bpw) | "
                    "Dense MLP SQNR (bpw) | MoE `gate_up` SQNR (bpw) | "
                    "MoE `down` SQNR (bpw) | MoE 整体 SQNR (bpw) |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        g_lt: dict[tuple[str, float], dict[str, Any]] = {}
        for lt, rows in exp2["summary"]["by_layer_type"].items():
            for r in rows:
                g_lt[(lt, float(r["target_bpw"]))] = r
        g_pr: dict[tuple[str, float], dict[str, Any]] = {}
        for pk, rows in exp2["summary"]["by_projection"].items():
            for r in rows:
                g_pr[(pk, float(r["target_bpw"]))] = r
        for tb in exp2["target_bpws"]:
            fa = g_lt.get(("full_attention", float(tb)), {})
            sw = g_lt.get(("sliding_attention", float(tb)), {})
            dm = g_lt.get(("dense_mlp", float(tb)), {})
            gu = g_pr.get(("moe_expert.gate_up_proj", float(tb)), {})
            dn = g_pr.get(("moe_expert.down_proj", float(tb)), {})
            mo = g_lt.get(("moe_expert", float(tb)), {})
            lines.append(
                f"| {tb:.2f} | "
                f"{fa.get('weighted_sqnr_db', 0):.3f} ({fa.get('physical_bpw', 0):.3f}) | "
                f"{sw.get('weighted_sqnr_db', 0):.3f} ({sw.get('physical_bpw', 0):.3f}) | "
                f"{dm.get('weighted_sqnr_db', 0):.3f} ({dm.get('physical_bpw', 0):.3f}) | "
                f"{gu.get('weighted_sqnr_db', 0):.3f} ({gu.get('physical_bpw', 0):.3f}) | "
                f"{dn.get('weighted_sqnr_db', 0):.3f} ({dn.get('physical_bpw', 0):.3f}) | "
                f"{mo.get('weighted_sqnr_db', 0):.3f} ({mo.get('physical_bpw', 0):.3f}) |"
            )
        lines.append("")

    # --- Exp 3 ---
    exp3 = report.get("exp3_waterfill_and_throat")
    if exp3:
        lines.extend(
            [
                "## 实验 3：跨层拉格朗日 RD 水注与咽喉层 (`embed_tokens` / `lm_head`) ROI",
                "",
                "### 3.1 Qwen3.5-4B 跨层 RD 水注对比均匀预算（全量 248 矩阵下凸包，`gamma=1.5`）",
                "",
                (
                    "| 总主干目标 | 均匀预算 SQNR (dB) | 水注(MSE) ΔSQNR / MSE降幅 | "
                    "水注(Rel-MSE) ΔSQNR / MSE降幅 | 水注+FullAttn≥4.60 ΔSQNR / MSE降幅 | "
                    "FullAttn 实配 bpw (SQNR) | MLP 实配 bpw (SQNR) |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in exp3["qwen35_4b_cross_layer_waterfill"]:
            u = row["uniform"]
            wm = row["wf_mse"]
            wr = row["wf_rel_mse"]
            wp = row["wf_full_attn_floor_460"]
            fa_p = wp["by_layer_type"].get("full_attention", {})
            ml_p = wp["by_layer_type"].get("mlp", {})
            lines.append(
                f"| {row['target_bpw']:.2f} | {u['weighted_sqnr_db']:.3f} | "
                f"{wm['delta_weighted_sqnr_db']:+.3f} dB / {wm['mse_reduction_pct']:+.2f}% | "
                f"{wr['delta_weighted_sqnr_db']:+.3f} dB / {wr['mse_reduction_pct']:+.2f}% | "
                f"{wp['delta_weighted_sqnr_db']:+.3f} dB / {wp['mse_reduction_pct']:+.2f}% | "
                f"{fa_p.get('physical_bpw', 0):.3f} ({fa_p.get('weighted_sqnr_db', 0):.2f}) | "
                f"{ml_p.get('physical_bpw', 0):.3f} ({ml_p.get('weighted_sqnr_db', 0):.2f}) |"
            )

        lines.extend(["", "### 3.2 咽喉层 (`embed_tokens` + `lm_head`) ROI 精确核算", ""])
        for model_key, label in (("qwen35_4b", "Qwen3.5-4B"), ("gemma4_26b", "Gemma 4 26B")):
            info = exp3["throat_roi"][model_key]
            inv = info["inventory"]
            lines.extend(
                [
                    f"#### {label}",
                    (
                        f"- `tie_word_embeddings={inv['tie_word_embeddings']}`"
                        f"（无独立 `lm_head.weight`，仅共享 `embed_tokens`："
                        f"`{inv['embed_params'] / 1e9:.3f}B`，占整机 "
                        f"`{inv['embed_share_total_pct']:.2f}%`；总参数 "
                        f"`{inv['total_params'] / 1e9:.3f}B`，主干 "
                        f"`{inv['backbone_total_params'] / 1e9:.3f}B`）。"
                    ),
                    (
                        f"- 实测 `embed_tokens`：`bitmap_bf16` = "
                        f"`{inv['embed_measured_bitmap_bf16_bpw']:.4f} bpw`（0-ULP 无损）"
                        f" vs `bitmap_fp8` = "
                        f"`{inv['embed_measured_bitmap_fp8_bpw']:.4f} bpw`"
                        f"（SQNR `{inv['embed_measured_bitmap_fp8_sqnr_db']:.2f} dB`）。"
                    ),
                    "",
                    (
                        "| 主干 bpw | 整机 GiB (`bf16` 12.1) | 整机 GiB (`fp8` 7.2) | "
                        "节省 GiB (名义/实测) | 整机有效 bpw (`bf16` / `fp8`) | "
                        "纯文本 GiB (`bf16` / `fp8`) |"
                    ),
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for tr in info["table"]:
                lines.append(
                    f"| {tr['backbone_bpw']:.2f} | {tr['full_gib_bf16_nom']:.3f} | "
                    f"{tr['full_gib_fp8_nom']:.3f} | "
                    f"{tr['delta_gib_nom']:.3f} / {tr['delta_gib_meas']:.3f} | "
                    f"{tr['whole_bpw_bf16_nom']:.3f} / {tr['whole_bpw_fp8_nom']:.3f} | "
                    f"{tr['text_gib_bf16_nom']:.3f} / {tr['text_gib_fp8_nom']:.3f} |"
                )
            lines.append("")

    # --- Exp 4 ---
    exp4 = report.get("exp4_silver_checkpoints")
    if exp4:
        lines.extend(
            [
                "## 实验 4：Qwen3.5-4B Silver Format v2 实包产物与校验",
                "",
                (
                    "| 目标档位 | 输出路径 | `format_version` | 已包 2D 线性层 | "
                    "主干实测 bpw | 主干加权 SQNR (dB) | 逃逸率 | "
                    "总权重体积 (GiB) | `v2` 守卫 / CPU 反量化 |"
                ),
                "|---:|---|:---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for ck in exp4["checkpoints"]:
            v_ok = "PASS" if ck["dequant_roundtrip_ok"] else "FAIL"
            n_pref = ck["v2_guard"]["verified_lossy_prefixes"]
            lines.append(
                f"| `{ck['expected_target_bpw']:.2f}` | `{ck['ckpt_dir']}` | "
                f"`{ck['v2_guard']['format_version']}` "
                f"(gold `{ck['v2_guard']['gold_version']}`) | "
                f"{ck['packed_dense_layers']} | {ck['dense_effective_bpw']:.4f} | "
                f"{ck['dense_weighted_sqnr_db']:.3f} | {ck['lossy_escape_rate'] * 100:.2f}% | "
                f"{ck['total_checkpoint_gib']:.3f} | "
                f"`v2` PASS ({n_pref} prefixes) / {v_ok} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W099 BitLoom Silver CPU RD ablation & packer")
    parser.add_argument("--qwen-dir", type=Path, default=DEFAULT_QWEN_DIR)
    parser.add_argument("--gemma-dir", type=Path, default=DEFAULT_GEMMA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rows", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exp1", action="store_true")
    parser.add_argument("--exp2", action="store_true")
    parser.add_argument("--exp3", action="store_true")
    parser.add_argument("--exp4", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)

    run_all = args.all or not (args.exp1 or args.exp2 or args.exp3 or args.exp4)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "w099-silver-ablation.json"
    md_path = out_dir / "w099-silver-ablation.md"

    report: dict[str, Any] = {}
    if json_path.is_file():
        try:
            report = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}

    if run_all or args.exp1:
        print(
            f"[Exp 1] Running Qwen3.5-4B 248-matrix Silver sweep "
            f"(workers={args.workers}, sample_rows={args.sample_rows})...",
            flush=True,
        )
        report["exp1_qwen35_4b"] = run_exp1_qwen35_4b(
            args.qwen_dir, sample_rows=args.sample_rows, workers=args.workers
        )
        print(f"[Exp 1] Done in {report['exp1_qwen35_4b']['elapsed_sec']}s", flush=True)

    if run_all or args.exp2:
        print(
            f"[Exp 2] Running Gemma 4 26B representative layer sweep "
            f"(workers={args.workers}, sample_rows={args.sample_rows})...",
            flush=True,
        )
        report["exp2_gemma4_26b"] = run_exp2_gemma4_26b(
            args.gemma_dir, sample_rows=args.sample_rows, workers=args.workers
        )
        print(f"[Exp 2] Done in {report['exp2_gemma4_26b']['elapsed_sec']}s", flush=True)

    if run_all or args.exp3:
        if "exp1_qwen35_4b" not in report:
            raise RuntimeError("Exp 3 requires Exp 1 results (run --exp1 first or --all)")
        print("[Exp 3] Running cross-layer RD water-filling + throat ROI analysis...", flush=True)
        report["exp3_waterfill_and_throat"] = run_exp3_waterfill_and_throat(
            report["exp1_qwen35_4b"],
            args.qwen_dir,
            args.gemma_dir,
            exp2_data=report.get("exp2_gemma4_26b"),
        )
        print("[Exp 3] Done.", flush=True)

    # Save Exp 1-3 report immediately before long Exp 4 checkpoint packing.
    def _save_report() -> None:
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(format_silver_ablation_markdown(report), encoding="utf-8")

    _save_report()

    if run_all or args.exp4:
        t4 = time.perf_counter()
        target_map = {
            4.40: out_dir / "ckpt-qwen35-4b-silver-440",
            4.25: out_dir / "ckpt-qwen35-4b-silver-425",
        }
        print(
            f"[Exp 4] Packing dual Qwen3.5-4B Silver Format v2 checkpoints on CPU "
            f"(workers={args.workers})...",
            flush=True,
        )
        pack_silver_v2_dual_checkpoints_cpu(
            args.qwen_dir,
            target_map,
            workers=args.workers,
        )
        ck_reports = [
            verify_packed_silver_checkpoint_cpu(path, expected_target_bpw=tb)
            for tb, path in target_map.items()
        ]
        report["exp4_silver_checkpoints"] = {
            "elapsed_sec": round(time.perf_counter() - t4, 2),
            "checkpoints": ck_reports,
        }
        _save_report()
        print(
            f"[Exp 4] Done in {report['exp4_silver_checkpoints']['elapsed_sec']}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
