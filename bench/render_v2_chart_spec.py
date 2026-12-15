#!/usr/bin/env python3
"""Strongly-typed 3x3 benchmark aggregator, sanitization gate, and bilingual table renderer.

Runs purely in the lightweight CPU `.venv` (zero PyTorch/vLLM imports):
  1. Loads all `offline_*.json` and `serving_*.json` artifacts from `--input-dir`.
  2. Verifies 3-model x 3-format x 2-hardware-profile completeness (`--strict` default, or
     `--allow-partial` for staged previews), Format `"0.2"` enforcement on all `bitloom_v2`
     cells, and cross-file SHA-256 provenance consistency.
  3. Builds `benchmarks/data/v2-3model-chart-spec.json` aligned with the 5-block
     1-poster <-> 1-table schema (`poster_cards` blocks 0..4) and renders English and
     Simplified Chinese Markdown table drafts.
  4. Executes `scripts/check_sanitization.py::scan_text()` plus public chart-hygiene rules
     (zero private paths/IPs/hosts, zero internal ticket IDs, zero consumer GPU product
     names, zero legacy v1 comparisons) before writing any file to disk.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.check_sanitization import RULES as BASE_SANITIZATION_RULES  # noqa: E402
from scripts.check_sanitization import SanitizationRule, scan_text  # noqa: E402

SCHEMA_VERSION = "bitloom.v2.chart_spec.v1"

MODEL_DIMENSIONS: tuple[dict[str, str], ...] = (
    {
        "id": "gemma-4-26b-a4b",
        "label_en": "Gemma 4 26B-A4B-it",
        "label_zh": "Gemma 4 26B-A4B-it",
        "arch": "Multimodal MoE (128E, 262K Vocab)",
        "spec_method": "MTP=2",
    },
    {
        "id": "qwen4-35b-a3b",
        "label_en": "Qwen4-35B-A3B",
        "label_zh": "Qwen4-35B-A3B",
        "arch": "Multimodal MoE (256E + 38.2 GiB PLE)",
        "spec_method": "DFlash2 (k=7)",
    },
    {
        "id": "qwen3.5-4b",
        "label_en": "Qwen3.5-4B",
        "label_zh": "Qwen3.5-4B",
        "arch": "Hybrid GDN + Full-Attn (248L Dense)",
        "spec_method": "Native / MTP=1",
    },
)

FORMAT_IDS: tuple[str, ...] = ("bf16", "nvfp4", "bitloom_v2")

HARDWARE_PROFILES: tuple[dict[str, str], ...] = (
    {"id": "sm120_1x32gb", "label_en": "1× SM120 (32 GB)", "label_zh": "单卡 SM120 (32 GB)"},
    {"id": "sm86_2x20gb", "label_en": "2× SM86 (2×20 GB)", "label_zh": "双卡 SM86 (2×20 GB)"},
)

OPTIONAL_HARDWARE_PROFILES: tuple[dict[str, str], ...] = (
    {
        "id": "sm80_1x40gb",
        "label_en": "1× SM80 (40 GB HBM2e)",
        "label_zh": "单卡 SM80 (40 GB HBM2e)",
    },
)

_MODEL_ALIAS_MAP: dict[str, str] = {
    "gemma4-26b": "gemma-4-26b-a4b",
    "gemma-4-26b-a4b": "gemma-4-26b-a4b",
    "qwen4-35b": "qwen4-35b-a3b",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen35-4b": "qwen3.5-4b",
    "qwen3.5-4b": "qwen3.5-4b",
}

_FORMAT_ALIAS_MAP: dict[str, str] = {
    "bf16": "bf16",
    "nvfp4": "nvfp4",
    "bitloom-v2": "bitloom_v2",
    "bitloom_v2": "bitloom_v2",
}

_PROFILE_ALIAS_MAP: dict[str, str] = {
    "sm120-1x32gb": "sm120_1x32gb",
    "sm120_1x32gb": "sm120_1x32gb",
    "sm86-2x20gb": "sm86_2x20gb",
    "sm86_2x20gb": "sm86_2x20gb",
    "sm80-1x40gb": "sm80_1x40gb",
    "sm80_1x40gb": "sm80_1x40gb",
}

CHART_EXTRA_SANITIZATION_RULES: tuple[SanitizationRule, ...] = (
    SanitizationRule(
        rule_id="internal-ticket-id",
        description="Internal work-item ticket identifier",
        pattern=re.compile(r"\bW0\d{2}\b", re.ASCII),
        hints=("w0",),
    ),
    SanitizationRule(
        rule_id="consumer-gpu-name",
        description="Consumer GPU product brand name (use SM86/SM120 architecture tags)",
        pattern=re.compile(
            r"\b(?:GeForce|RTX\s*\d{4}(?:\s*Ti)?|GTX\s*\d{4})\b",
            re.IGNORECASE | re.ASCII,
        ),
        hints=("rtx", "geforce", "gtx"),
    ),
    SanitizationRule(
        rule_id="legacy-v1-reference",
        description="Legacy Format v1 version or v1-vs-v2 comparison text",
        pattern=re.compile(
            r'"format_version"\s*:\s*"0\.1"|\bv1\s+vs\.?\s+v2\b',
            re.IGNORECASE | re.ASCII,
        ),
        hints=("0.1", "v1"),
    ),
)


class ChartSpecValidationError(ValueError):
    """Raised when completeness, Format v2, or SHA-256 provenance checks fail."""


class SanitizationGateError(ValueError):
    """Raised when public chart JSON or Markdown triggers any sanitization rule."""


def run_public_sanitization_gate(text: str, rel_path: str) -> list[str]:
    """Scan `text` with repository sanitization rules + public chart hygiene rules."""
    combined_rules = (*BASE_SANITIZATION_RULES, *CHART_EXTRA_SANITIZATION_RULES)
    violations = scan_text(text, rel_path, rules=combined_rules)
    return [f"{v.path}:{v.line_no} [{v.rule_id}] {v.match!r} ({v.description})" for v in violations]


def _canon_model_id(raw: Mapping[str, Any]) -> str:
    val = str(raw.get("model_id") or raw.get("model") or "").strip().lower()
    if val not in _MODEL_ALIAS_MAP:
        raise ChartSpecValidationError(f"Unknown model identifier: {val!r}")
    return _MODEL_ALIAS_MAP[val]


def _canon_format_id(raw: Mapping[str, Any]) -> str:
    val = str(raw.get("format_id") or raw.get("format") or "").strip().lower()
    if val not in _FORMAT_ALIAS_MAP:
        raise ChartSpecValidationError(f"Unknown format identifier: {val!r}")
    return _FORMAT_ALIAS_MAP[val]


def _canon_profile_id(raw: Mapping[str, Any]) -> str:
    val = str(raw.get("hardware_profile_id") or raw.get("device_profile") or "").strip().lower()
    if val not in _PROFILE_ALIAS_MAP:
        raise ChartSpecValidationError(f"Unknown hardware profile identifier: {val!r}")
    return _PROFILE_ALIAS_MAP[val]


def _normalize_offline_entry(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    weights = dict(raw.get("weights") or {})
    acc = dict(raw.get("offline_accuracy") or {})
    acc.setdefault(
        "w4a4_variant",
        {
            "applicable": False,
            "ppl": None,
            "delta_ppl_vs_bf16": None,
            "kl_mean": None,
            "kl_p95": None,
            "top1_match_pct": None,
        },
    )
    return weights, acc


def _derive_block0_kpis(matrix: Mapping[str, Any]) -> dict[str, str]:
    shrinks: list[float] = []
    kl_ratios: list[float] = []
    dppl_ratios: list[float] = []
    all_reg_pass = True
    has_reg = False

    for m_id in (m["id"] for m in MODEL_DIMENSIONS):
        m_cells = matrix.get(m_id) or {}
        v2 = m_cells.get("bitloom_v2") or {}
        nv = m_cells.get("nvfp4") or {}

        cr = (v2.get("weights") or {}).get("compression_ratio_vs_bf16")
        if isinstance(cr, (int, float)) and cr > 0:
            shrinks.append(float(cr))

        v2_kl = (v2.get("offline_accuracy") or {}).get("kl_mean")
        nv_acc = nv.get("offline_accuracy") or {}
        nv_kl = nv_acc.get("kl_mean")
        if isinstance(v2_kl, (int, float)) and isinstance(nv_kl, (int, float)) and v2_kl > 0:
            kl_ratios.append(float(nv_kl) / float(v2_kl))

        v2_dppl = (v2.get("offline_accuracy") or {}).get("delta_ppl_vs_bf16")
        nv_dppl = nv_acc.get("delta_ppl_vs_bf16")
        if (
            isinstance(v2_dppl, (int, float))
            and isinstance(nv_dppl, (int, float))
            and abs(float(v2_dppl)) > 1e-6
            and float(nv_dppl) > 0
        ):
            dppl_ratios.append(float(nv_dppl) / abs(float(v2_dppl)))

        for p_id in (p["id"] for p in HARDWARE_PROFILES):
            srv = (v2.get("serving") or {}).get(p_id) or {}
            rp, rt = srv.get("regression_passed"), srv.get("regression_total")
            if isinstance(rp, int) and isinstance(rt, int) and rt > 0:
                has_reg = True
                if rp < rt:
                    all_reg_pass = False

    max_shrink = f"{max(shrinks):.2f}x" if shrinks else "TBD"
    if len(kl_ratios) >= 2:
        kl_range = f"{min(kl_ratios):.2f}x-{max(kl_ratios):.2f}x"
    elif len(kl_ratios) == 1:
        kl_range = f"{kl_ratios[0]:.2f}x"
    else:
        kl_range = "TBD"
    dppl_adv = f">{int(max(dppl_ratios))}x" if dppl_ratios else "TBD"
    reg_badge = "100% PASS" if (has_reg and all_reg_pass) else ("PARTIAL" if has_reg else "TBD")

    return {
        "max_vram_shrink_x": max_shrink,
        "kl_advantage_range_vs_nvfp4": kl_range,
        "delta_ppl_advantage_vs_nvfp4": dppl_adv,
        "flagship_regression_pass": reg_badge,
    }


def build_chart_spec(
    input_dir: Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Load, validate, cross-check, and aggregate all offline & serving JSON artifacts."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ChartSpecValidationError(f"Input directory does not exist: {input_dir}")

    offline_by_key: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    serving_by_key: dict[tuple[str, str, str], list[tuple[str, dict[str, Any]]]] = {}

    for path in sorted(input_dir.glob("offline_*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        m_id = _canon_model_id(raw)
        f_id = _canon_format_id(raw)
        if f_id == "bitloom_v2":
            fv = raw.get("format_version")
            if fv is not None and str(fv) != "0.2":
                raise ChartSpecValidationError(
                    f"Offline artifact {path.name} has non-v2 format_version={fv!r}"
                )
        offline_by_key[(m_id, f_id)] = (path.name, raw)

    for path in sorted(input_dir.glob("serving_*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        m_id = _canon_model_id(raw)
        f_id = _canon_format_id(raw)
        p_id = _canon_profile_id(raw)
        if f_id == "bitloom_v2":
            fv = raw.get("format_version")
            if fv is not None and str(fv) != "0.2":
                raise ChartSpecValidationError(
                    f"Serving artifact {path.name} has non-v2 format_version={fv!r}"
                )
        serving_by_key.setdefault((m_id, f_id, p_id), []).append((path.name, raw))

    missing: list[str] = []
    matrix: dict[str, dict[str, Any]] = {}
    provenance_artifacts: list[dict[str, Any]] = []

    for m_dim in MODEL_DIMENSIONS:
        m_id = m_dim["id"]
        matrix[m_id] = {}
        for f_id in FORMAT_IDS:
            off_pair = offline_by_key.get((m_id, f_id))
            if off_pair is None:
                missing.append(f"offline:{m_id}:{f_id}")
                off_fname, off_raw = None, {}
            else:
                off_fname, off_raw = off_pair

            off_sha = ((off_raw.get("provenance") or {}).get("artifact_sha256")) or None
            weights_block, acc_block = _normalize_offline_entry(off_raw)

            serving_profiles: dict[str, Any] = {}
            serving_source_files: dict[str, str] = {}
            draft_fv: str | None = None
            draft_sha: str | None = None

            all_profile_dims = list(HARDWARE_PROFILES) + [
                p
                for p in OPTIONAL_HARDWARE_PROFILES
                if any((m_id, f_id, p["id"]) in serving_by_key for f_id in FORMAT_IDS)
            ]
            required_profile_ids = {p["id"] for p in HARDWARE_PROFILES}
            for p_dim in all_profile_dims:
                p_id = p_dim["id"]
                cand_list = serving_by_key.get((m_id, f_id, p_id), [])
                if not cand_list:
                    if p_id in required_profile_ids:
                        missing.append(f"serving:{p_id}:{m_id}:{f_id}")
                    serving_profiles[p_id] = None
                    continue

                # Prefer Spec-ON record as primary and backfill spec_off_code_b1_tps from spec=none
                primary_fname, primary_raw = cand_list[0]
                spec_off_tps: float | None = None
                for fname, rec in cand_list:
                    smode = str(rec.get("spec_mode", "none")).lower()
                    s_blk = rec.get("serving") or {}
                    if smode != "none":
                        primary_fname, primary_raw = fname, rec
                    elif s_blk.get("code_b1_decode_tps") is not None:
                        spec_off_tps = float(s_blk["code_b1_decode_tps"])
                    srv_sha = ((rec.get("provenance") or {}).get("artifact_sha256")) or None
                    if off_sha and srv_sha and off_sha != srv_sha:
                        raise ChartSpecValidationError(
                            f"Provenance SHA-256 mismatch for ({m_id}, {f_id}): "
                            f"offline={off_sha[:12]} vs {fname}={srv_sha[:12]}"
                        )
                    if rec.get("draft_format_version"):
                        draft_fv = str(rec["draft_format_version"])
                    d_sha = ((rec.get("draft_provenance") or {}).get("artifact_sha256")) or None
                    if d_sha:
                        draft_sha = str(d_sha)

                merged_srv = dict(primary_raw.get("serving") or {})
                if merged_srv.get("spec_off_code_b1_tps") is None and spec_off_tps is not None:
                    merged_srv["spec_off_code_b1_tps"] = spec_off_tps
                serving_profiles[p_id] = merged_srv
                serving_source_files[p_id] = primary_fname

            matrix[m_id][f_id] = {
                "weights": weights_block,
                "offline_accuracy": acc_block,
                "serving": serving_profiles,
            }

            if off_fname or serving_source_files:
                origin = (
                    "bitloom_pack_gold_v2_from_bf16"
                    if f_id == "bitloom_v2"
                    else (
                        "bf16_master"
                        if f_id == "bf16"
                        else f"nvfp4_{off_raw.get('nvfp4_layout') or 'reference'}"
                    )
                )
                provenance_artifacts.append(
                    {
                        "model_id": m_id,
                        "format_id": f_id,
                        "format_version": "0.2" if f_id == "bitloom_v2" else None,
                        "gold_version": "2.0" if f_id == "bitloom_v2" else None,
                        "checkpoint_origin": origin,
                        "artifact_sha256": off_sha,
                        "draft_format_version": draft_fv,
                        "draft_artifact_sha256": draft_sha,
                        "offline_source_file": off_fname,
                        "serving_source_files": serving_source_files,
                    }
                )

    if strict and missing:
        raise ChartSpecValidationError(
            f"Incomplete 3x3 benchmark matrix in --strict mode ({len(missing)} missing cell(s)): "
            + ", ".join(missing[:6])
            + (" ..." if len(missing) > 6 else "")
        )

    kpis = _derive_block0_kpis(matrix)
    poster_cards = [
        {
            "block": 0,
            "asset_en": "docs/assets/hero-bitloom-v2.jpg",
            "asset_zh": "docs/assets/hero-bitloom-v2-zh.jpg",
            "table_id": None,
            "derived_kpis": kpis,
        },
        {
            "block": 1,
            "asset_en": "docs/assets/weights-bf16-vs-v2.jpg",
            "asset_zh": "docs/assets/weights-bf16-vs-v2-zh.jpg",
            "table_id": "flagship_weights_3x3",
            "focus": (
                "3 flagship models (+ 0-ULP MTP/DFlash2 drafts): BF16 vs NVFP4 vs BitLoom v2 "
                "physical footprint (GPU-resident + Host PLE ledger), effective bpw & SQNR"
            ),
        },
        {
            "block": 2,
            "asset_en": "docs/assets/bench-bf16-nvfp4-v2.jpg",
            "asset_zh": "docs/assets/bench-bf16-nvfp4-v2-zh.jpg",
            "table_id": "showdown_3model_3format",
            "focus": (
                "3x3 core showdown: delta-PPL, KL Mean, SM120 (32 GB) tok/s (text + VQA), "
                "2x SM86 (2x20 GB) tok/s, physical KV capacity, and regression pass rate"
            ),
        },
        {
            "block": 3,
            "asset_en": "docs/assets/arch-bitloom-v2.jpg",
            "asset_zh": "docs/assets/arch-bitloom-v2-zh.jpg",
            "table_id": "architecture_4_principles_v2",
            "focus": (
                "BitLoom v2 four principles and three orthogonal single-pass primitives "
                "grounded in measured 3-model bpw, 0-ULP throat protection, and 0B spill"
            ),
        },
        {
            "block": 4,
            "asset_en": "docs/assets/scenarios-bitloom-v2.jpg",
            "asset_zh": "docs/assets/scenarios-bitloom-v2-zh.jpg",
            "table_id": "workloads_navigation",
            "focus": (
                "3 flagship deployment profiles (single SM120 multimodal MoE, 38.2 GiB tiered "
                "PLE 128K, 4 GB dense all-pass anchor) plus archived Video DiT and QAT4 links"
            ),
        },
    ]

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sanitization_check": {
            "passed": True,
            "violations": 0,
            "forbidden_tokens_checked": [
                "v1_comparison",
                "W0xx",
                "consumer_gpu_names",
                "private_paths",
            ],
        },
        "dimensions": {
            "models": list(MODEL_DIMENSIONS),
            "formats": list(FORMAT_IDS),
            "hardware_profiles": list(HARDWARE_PROFILES),
        },
        "provenance": {
            "corpus_id": "builtin_multi_domain_v1",
            "corpus_samples": 10,
            "corpus_domains": [
                "python_code",
                "json_tool_call",
                "math_reasoning",
                "tech_zh",
                "tech_en",
            ],
            "artifacts": provenance_artifacts,
        },
        "matrix_3x3": matrix,
        "poster_cards": poster_cards,
    }


def _fmt_num(val: Any, fmt_str: str = "{:.2f}", suffix: str = "") -> str:
    if val is None:
        return "—"
    return fmt_str.format(float(val)) + suffix


def _fmt_serving_cell(srv: Mapping[str, Any] | None, *, lang: str) -> str:
    if not srv:
        return "—"
    if srv.get("status") == "oom_exceeds_vram":
        req = srv.get("required_gpu_weight_gib")
        avail = srv.get("available_vram_gib")
        if req is not None and avail is not None:
            return f"OOM ({float(req):.1f} GiB > {float(avail):.0f} GiB)"
        return "OOM"
    tps = _fmt_num(srv.get("code_b1_decode_tps"), "{:.1f}", " tok/s")
    kv = srv.get("kv_cache_tokens_128k")
    kv_s = f"{int(kv) // 1000}k KV" if isinstance(kv, (int, float)) and kv > 0 else "—"
    rp, rt = srv.get("regression_passed"), srv.get("regression_total")
    reg_s = (
        f"{rp}/{rt} {'PASS' if lang == 'en' else '通过'}"
        if isinstance(rp, int) and isinstance(rt, int) and rt > 0
        else "—"
    )
    return f"{tps} · {kv_s} · {reg_s}"


def render_bilingual_tables(spec: Mapping[str, Any], *, lang: str = "en") -> str:
    """Render 5-block Markdown table drafts (`en` or `zh`) strictly from `spec`."""
    is_zh = lang == "zh"
    matrix = spec["matrix_3x3"]
    kpis = spec["poster_cards"][0]["derived_kpis"]
    lines: list[str] = []

    if is_zh:
        lines.append("# BitLoom v2 三模型 × 三格式实测表格草稿（中文）\n")
        lines.append(
            f"- **Block 0 核心 KPI**：最高压缩比 `{kpis['max_vram_shrink_x']}` · "
            f"KL 优势 `{kpis['kl_advantage_range_vs_nvfp4']}` · "
            f"ΔPPL 优势 `{kpis['delta_ppl_advantage_vs_nvfp4']}` · "
            f"回归 `{kpis['flagship_regression_pass']}`\n"
        )
        lines.append("## Block 1：旗舰权重物理账本（`flagship_weights_3x3`）\n")
        lines.append(
            "| 旗舰模型 | **BitLoom v2** | **NVFP4** | **BF16 母版** | **Host PLE 拆账** |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
    else:
        lines.append("# BitLoom v2 3-Model × 3-Format Measured Tables Draft (EN)\n")
        lines.append(
            f"- **Block 0 Hero KPIs**: Max Shrink `{kpis['max_vram_shrink_x']}` · "
            f"KL Advantage `{kpis['kl_advantage_range_vs_nvfp4']}` · "
            f"ΔPPL Advantage `{kpis['delta_ppl_advantage_vs_nvfp4']}` · "
            f"Regression `{kpis['flagship_regression_pass']}`\n"
        )
        lines.append("## Block 1: Flagship Packed Weights Ledger (`flagship_weights_3x3`)\n")
        lines.append(
            "| Flagship Model | **BitLoom v2** | **NVFP4** | **BF16 Master** | "
            "**Host PLE Offload** |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

    for m_dim in MODEL_DIMENSIONS:
        m_id = m_dim["id"]
        label = m_dim["label_zh"] if is_zh else m_dim["label_en"]
        c_v2 = (matrix[m_id]["bitloom_v2"] or {}).get("weights") or {}
        c_nv = (matrix[m_id]["nvfp4"] or {}).get("weights") or {}
        c_bf = (matrix[m_id]["bf16"] or {}).get("weights") or {}
        v2_s = (
            f"**`{_fmt_num(c_v2.get('gpu_resident_gib'), '{:.2f}', ' GiB')}`** · "
            f"`{_fmt_num(c_v2.get('effective_packed_bpw'), '{:.2f}', ' bpw')}` · "
            f"`{_fmt_num(c_v2.get('dense_weighted_sqnr_db'), '{:.2f}', ' dB')}`"
        )
        nv_s = (
            f"`{_fmt_num(c_nv.get('gpu_resident_gib'), '{:.2f}', ' GiB')}` · "
            f"`{_fmt_num(c_nv.get('effective_packed_bpw'), '{:.2f}', ' bpw')}`"
        )
        bf_s = f"`{_fmt_num(c_bf.get('gpu_resident_gib'), '{:.2f}', ' GiB')}` (`16.0 bpw`)"
        ple_v2 = c_v2.get("host_offload_ple_gib") or 0.0
        ple_nv = c_nv.get("host_offload_ple_gib") or 0.0
        if ple_v2 > 0 or ple_nv > 0:
            nv_dt = c_nv.get("host_offload_dtype") or "FP8"
            ple_s = f"v2 `{ple_v2:.2f} GiB` BF16 / NVFP4 `{ple_nv:.2f} GiB` {nv_dt}"
        else:
            ple_s = "—"
        lines.append(f"| **{label}** | {v2_s} | {nv_s} | {bf_s} | {ple_s} |")

    lines.append("")
    if is_zh:
        lines.append("## Block 2：3×3 核心正面对决（`showdown_3model_3format`）\n")
        lines.append(
            "| 模型 / 格式 | **ΔPPL** | **KL Mean** | **Top-1** | "
            "**单卡 SM120 (32 GB)** | **双卡 SM86 (2×20 GB)** |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append("## Block 2: 3×3 Core Showdown (`showdown_3model_3format`)\n")
        lines.append(
            "| Model / Format | **ΔPPL** | **KL Mean** | **Top-1** | "
            "**1× SM120 (32 GB)** | **2× SM86 (2×20 GB)** |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    fmt_labels = {"bf16": "BF16", "nvfp4": "NVFP4", "bitloom_v2": "**BitLoom v2**"}
    for m_dim in MODEL_DIMENSIONS:
        m_id = m_dim["id"]
        label = m_dim["label_zh"] if is_zh else m_dim["label_en"]
        for f_id in FORMAT_IDS:
            cell = matrix[m_id][f_id]
            acc = cell.get("offline_accuracy") or {}
            w4a4 = acc.get("w4a4_variant") or {}
            if f_id == "nvfp4" and w4a4.get("applicable"):
                dppl_s = (
                    f"W4A4 `{_fmt_num(w4a4.get('delta_ppl_vs_bf16'), '{:+.4f}')}` / "
                    f"W4A16 `{_fmt_num(acc.get('delta_ppl_vs_bf16'), '{:+.4f}')}`"
                )
                kl_s = (
                    f"W4A4 `{_fmt_num(w4a4.get('kl_mean'), '{:.4f}')}` / "
                    f"W4A16 `{_fmt_num(acc.get('kl_mean'), '{:.4f}')}`"
                )
                top1_s = (
                    f"`{_fmt_num(w4a4.get('top1_match_pct'), '{:.1f}', '%')}` / "
                    f"`{_fmt_num(acc.get('top1_match_pct'), '{:.1f}', '%')}`"
                )
            else:
                dppl_s = f"`{_fmt_num(acc.get('delta_ppl_vs_bf16'), '{:+.4f}')}`"
                kl_s = f"`{_fmt_num(acc.get('kl_mean'), '{:.4f}')}`"
                top1_s = f"`{_fmt_num(acc.get('top1_match_pct'), '{:.1f}', '%')}`"
            srv_120 = _fmt_serving_cell((cell.get("serving") or {}).get("sm120_1x32gb"), lang=lang)
            srv_86 = _fmt_serving_cell((cell.get("serving") or {}).get("sm86_2x20gb"), lang=lang)
            lines.append(
                f"| {label} · {fmt_labels[f_id]} | {dppl_s} | {kl_s} | {top1_s} | "
                f"{srv_120} | {srv_86} |"
            )

    lines.append("")
    if is_zh:
        lines.append("## Block 3 & Block 4：架构四原则与部署画像索引\n")
        lines.append("| 模块 | 对应海报资源 | 对应数据表 ID |")
        lines.append("| :--- | :--- | :--- |")
    else:
        lines.append("## Block 3 & Block 4: Architecture & Workload Poster Cards\n")
        lines.append("| Block | Poster Asset | Table ID |")
        lines.append("| :--- | :--- | :--- |")
    for card in spec["poster_cards"]:
        asset = card["asset_zh"] if is_zh else card["asset_en"]
        lines.append(f"| Block {card['block']} | `{asset}` | `{card['table_id'] or 'hero'}` |")

    return "\n".join(lines) + "\n"


def render_and_write(
    input_dir: Path,
    out_spec: Path,
    *,
    out_md_en: Path | None = None,
    out_md_zh: Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Build spec, render bilingual Markdown, enforce sanitization gate, and write outputs."""
    spec = build_chart_spec(input_dir, strict=strict)
    spec_text = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    md_en = render_bilingual_tables(spec, lang="en")
    md_zh = render_bilingual_tables(spec, lang="zh")

    all_violations: list[str] = []
    all_violations.extend(run_public_sanitization_gate(spec_text, str(out_spec.name)))
    all_violations.extend(run_public_sanitization_gate(md_en, "README_tables_en.md"))
    all_violations.extend(run_public_sanitization_gate(md_zh, "README_tables_zh.md"))
    if all_violations:
        raise SanitizationGateError(
            f"Sanitization gate blocked output ({len(all_violations)} violation(s)):\n  "
            + "\n  ".join(all_violations[:10])
        )

    out_spec.parent.mkdir(parents=True, exist_ok=True)
    out_spec.write_text(spec_text, encoding="utf-8")
    if out_md_en is not None:
        out_md_en.parent.mkdir(parents=True, exist_ok=True)
        out_md_en.write_text(md_en, encoding="utf-8")
    if out_md_zh is not None:
        out_md_zh.parent.mkdir(parents=True, exist_ok=True)
        out_md_zh.write_text(md_zh, encoding="utf-8")
    return spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate 3x3 v2 benchmark JSONs into strongly-typed chart spec & tables."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--out-spec",
        type=Path,
        default=Path("benchmarks/data/v2-3model-chart-spec.json"),
    )
    parser.add_argument("--out-md-en", type=Path, default=None)
    parser.add_argument("--out-md-zh", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=True,
        help="Require all 3x3 offline and 3x3x2 serving cells to be present (default).",
    )
    mode.add_argument(
        "--allow-partial",
        dest="strict",
        action="store_false",
        help="Allow incomplete matrices for staged preview renders.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        render_and_write(
            args.input_dir,
            args.out_spec,
            out_md_en=args.out_md_en,
            out_md_zh=args.out_md_zh,
            strict=bool(args.strict),
        )
    except (ChartSpecValidationError, SanitizationGateError) as exc:
        print(f"[render-v2-chart-spec] ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[render-v2-chart-spec] OK -> {args.out_spec}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
