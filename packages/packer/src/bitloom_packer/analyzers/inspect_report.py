"""Gate 1 weight inspection, parameter-weighted aggregation, and Markdown report rendering."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bitloom_packer.analyzers.entropy import (
    LAYER_TYPES,
    Bf16ExponentReport,
    EscapeSweepPoint,
    classify_layer_name,
    probe_bf16_exponent_entropy,
    simulate_nvfp4_e2m1,
    simulate_rtn_int6,
    sweep_escape_int6,
)
from bitloom_packer.safetensors_io import iter_loaded_safetensors, iter_safetensors_entries
from bitloom_packer.transforms.sinq import SinqResult, sinq_normalize


@dataclass(frozen=True)
class TensorInspectStats:
    """Unrounded per-tensor inspection results used for parameter-weighted aggregation."""

    name: str
    layer_type: str
    dtype: str
    shape: tuple[int, int]
    num_params: int
    nvfp4_sqnr_db: float
    nvfp4_bpw: float
    rtn_int6_sqnr_db: float
    rtn_int6_bpw: float
    bf16: Bf16ExponentReport
    sinq_imbalance_before: float | None
    sinq_imbalance_after: float | None
    sweep: list[EscapeSweepPoint]
    no_sinq_sweep: list[EscapeSweepPoint] | None


def safe_round(value: float | None, digits: int = 3) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def sweep_point_to_dict(pt: EscapeSweepPoint) -> dict[str, Any]:
    return {
        "escape_target": pt.escape_target,
        "actual_escape_rate": round(pt.actual_escape_rate, 4),
        "shannon_entropy_bits": round(pt.shannon_entropy_bits, 3),
        "effective_bpw_esc8": round(pt.effective_bpw_esc8, 3),
        "effective_bpw_esc6": round(pt.effective_bpw_esc6, 3),
        "sqnr_db": safe_round(pt.sqnr_db, 3),
        "clipped_fraction": round(pt.clipped_fraction, 6),
    }


def iter_inspect_tensors(
    path: Path,
    *,
    name_filter: str,
    skip_vision: bool,
    limit: int,
    min_dim: int,
) -> tuple[Iterator[tuple[str, str, np.ndarray]], dict[str, int]]:
    counters = {"skipped_vision_tensors": 0}

    if path.is_file() and path.suffix == ".npy":
        arr = np.load(path)
        name = path.stem

        def _npy_iter() -> Iterator[tuple[str, str, np.ndarray]]:
            if arr.ndim != 2:
                return
            if name_filter and name_filter not in name:
                return
            if skip_vision and classify_layer_name(name) == "vision":
                counters["skipped_vision_tensors"] += 1
                return
            yield name, str(arr.dtype), arr.astype(np.float32)

        return _npy_iter(), counters

    if path.is_dir() or (path.is_file() and path.suffix == ".safetensors"):
        selected = []
        for entry in iter_safetensors_entries(path):
            if len(entry.shape) != 2 or min(entry.shape) < min_dim:
                continue
            if name_filter and name_filter not in entry.name:
                continue
            if skip_vision and classify_layer_name(entry.name) == "vision":
                counters["skipped_vision_tensors"] += 1
                continue
            selected.append(entry)
            if limit > 0 and len(selected) >= limit:
                break

        def _st_iter() -> Iterator[tuple[str, str, np.ndarray]]:
            for entry, mat in iter_loaded_safetensors(selected):
                yield entry.name, entry.dtype, mat

        return _st_iter(), counters

    raise ValueError(
        f"unsupported path: {path} (supported: .npy file, .safetensors file, or model directory)"
    )


def weighted_avg(
    items: list[TensorInspectStats],
    value_fn: Callable[[TensorInspectStats], float | None],
) -> float | None:
    num = 0.0
    den = 0.0
    for item in items:
        val = value_fn(item)
        if val is None or not math.isfinite(val):
            continue
        w = float(item.num_params)
        num += w * val
        den += w
    if den <= 0.0:
        return None
    return num / den


def aggregate_group(
    items: list[TensorInspectStats],
    *,
    targets: list[float],
    total_params: int,
    include_ablation: bool,
) -> dict[str, Any]:
    group_params = sum(item.num_params for item in items)
    share_pct = (100.0 * group_params / total_params) if total_params > 0 else 0.0

    nv_sqnr = weighted_avg(items, lambda x: x.nvfp4_sqnr_db)
    nv_bpw = weighted_avg(items, lambda x: x.nvfp4_bpw)
    rtn_sqnr = weighted_avg(items, lambda x: x.rtn_int6_sqnr_db)
    rtn_bpw = weighted_avg(items, lambda x: x.rtn_int6_bpw)

    sinq_before = weighted_avg(items, lambda x: x.sinq_imbalance_before)
    sinq_after = weighted_avg(items, lambda x: x.sinq_imbalance_after)
    sinq_reduction = (
        sinq_before / max(sinq_after, 1e-12)
        if sinq_before is not None and sinq_after is not None
        else None
    )

    bf16_unique = weighted_avg(items, lambda x: float(x.bf16.unique_exponents))
    bf16_entropy = weighted_avg(items, lambda x: x.bf16.exponent_shannon_entropy)
    bf16_bpw = weighted_avg(items, lambda x: x.bf16.theoretical_lossless_bpw)
    bf16_top4 = weighted_avg(items, lambda x: x.bf16.top4_exponent_coverage)

    sweep_agg: list[dict[str, Any]] = []
    for idx, target in enumerate(targets):
        esc_rate = weighted_avg(items, lambda x, i=idx: x.sweep[i].actual_escape_rate)
        entropy = weighted_avg(items, lambda x, i=idx: x.sweep[i].shannon_entropy_bits)
        bpw8 = weighted_avg(items, lambda x, i=idx: x.sweep[i].effective_bpw_esc8)
        bpw6 = weighted_avg(items, lambda x, i=idx: x.sweep[i].effective_bpw_esc6)
        sqnr = weighted_avg(items, lambda x, i=idx: x.sweep[i].sqnr_db)
        clipped = weighted_avg(items, lambda x, i=idx: x.sweep[i].clipped_fraction)
        delta_nv = sqnr - nv_sqnr if sqnr is not None and nv_sqnr is not None else None
        delta_rtn = sqnr - rtn_sqnr if sqnr is not None and rtn_sqnr is not None else None
        sweep_agg.append(
            {
                "escape_target": target,
                "actual_escape_rate": safe_round(esc_rate, 4),
                "shannon_entropy_bits": safe_round(entropy, 3),
                "effective_bpw_esc8": safe_round(bpw8, 3),
                "effective_bpw_esc6": safe_round(bpw6, 3),
                "sqnr_db": safe_round(sqnr, 3),
                "clipped_fraction": safe_round(clipped, 6),
                "delta_sqnr_vs_nvfp4_db": safe_round(delta_nv, 3),
                "delta_sqnr_vs_rtn_int6_db": safe_round(delta_rtn, 3),
            }
        )

    out: dict[str, Any] = {
        "num_tensors": len(items),
        "num_params": group_params,
        "param_share_pct": round(share_pct, 2),
        "nvfp4_bpw": safe_round(nv_bpw, 3),
        "nvfp4_sqnr_db": safe_round(nv_sqnr, 3),
        "rtn_int6_bpw": safe_round(rtn_bpw, 3),
        "rtn_int6_sqnr_db": safe_round(rtn_sqnr, 3),
        "sinq_imbalance_before": safe_round(sinq_before, 3),
        "sinq_imbalance_after": safe_round(sinq_after, 3),
        "sinq_imbalance_reduction": safe_round(sinq_reduction, 3),
        "bf16_unique_exponents_mean": safe_round(bf16_unique, 2),
        "bf16_exponent_entropy_bits": safe_round(bf16_entropy, 3),
        "bf16_theoretical_lossless_bpw": safe_round(bf16_bpw, 3),
        "bf16_top4_exponent_coverage": safe_round(bf16_top4, 4),
        "escape_int6_sweep": sweep_agg,
    }

    if include_ablation:
        no_sinq_agg: list[dict[str, Any]] = []
        for idx, target in enumerate(targets):
            esc_rate = weighted_avg(
                items,
                lambda x, i=idx: (
                    x.no_sinq_sweep[i].actual_escape_rate if x.no_sinq_sweep is not None else None
                ),
            )
            entropy = weighted_avg(
                items,
                lambda x, i=idx: (
                    x.no_sinq_sweep[i].shannon_entropy_bits if x.no_sinq_sweep is not None else None
                ),
            )
            bpw8 = weighted_avg(
                items,
                lambda x, i=idx: (
                    x.no_sinq_sweep[i].effective_bpw_esc8 if x.no_sinq_sweep is not None else None
                ),
            )
            bpw6 = weighted_avg(
                items,
                lambda x, i=idx: (
                    x.no_sinq_sweep[i].effective_bpw_esc6 if x.no_sinq_sweep is not None else None
                ),
            )
            ns_sqnr = weighted_avg(
                items,
                lambda x, i=idx: (
                    x.no_sinq_sweep[i].sqnr_db if x.no_sinq_sweep is not None else None
                ),
            )
            sinq_sqnr = weighted_avg(items, lambda x, i=idx: x.sweep[i].sqnr_db)
            sinq_gain = (
                sinq_sqnr - ns_sqnr if sinq_sqnr is not None and ns_sqnr is not None else None
            )
            no_sinq_agg.append(
                {
                    "escape_target": target,
                    "actual_escape_rate": safe_round(esc_rate, 4),
                    "shannon_entropy_bits": safe_round(entropy, 3),
                    "effective_bpw_esc8": safe_round(bpw8, 3),
                    "effective_bpw_esc6": safe_round(bpw6, 3),
                    "sqnr_db": safe_round(ns_sqnr, 3),
                    "sinq_sqnr_gain_db": safe_round(sinq_gain, 3),
                }
            )
        out["escape_int6_no_sinq_sweep"] = no_sinq_agg

    return out


def _fmt(value: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:{spec}}{suffix}"


def inspect_packed_checkpoint(path: Path) -> dict[str, Any]:
    """Inspect a packed BitLoom checkpoint directory (`bitloom_config.json` + `.safetensors`).

    Accurately aggregates physical bytes and bpw per primitive (`lut4_silver`, `lut5_sel`,
    `bitmap_bf16`, `bf16_super_experts`, `passthrough`, etc.) directly from safetensors headers
    and `pack_manifest.json` when present.
    """
    from bitloom_core.schema import (  # noqa: PLC0415
        TENSOR_SUFFIX_LUT4_NIB,
        TENSOR_SUFFIX_LUT4_SEL,
        TENSOR_SUFFIX_LUT5_MAG,
        TENSOR_SUFFIX_LUT5_SEL,
        TENSOR_SUFFIX_LUT5_SIGN,
        BitLoomConfig,
        FormatPrimitive,
    )

    cfg_path = path / "bitloom_config.json"
    cfg = BitLoomConfig.from_json(cfg_path.read_text(encoding="utf-8"))
    entries = list(iter_safetensors_entries(path))

    manifest_path = path / "pack_manifest.json"
    manifest_data: dict[str, Any] | None = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    )

    by_primitive_bytes: dict[str, int] = {}
    by_primitive_tensors: dict[str, int] = {}
    lut4_prefixes: set[str] = set()
    lut5_prefixes: set[str] = set()
    bitmap_prefixes: set[str] = set()

    for entry in entries:
        name = entry.name
        for suf in (f".{TENSOR_SUFFIX_LUT4_NIB}", f"_w13_{TENSOR_SUFFIX_LUT4_NIB}"):
            if name.endswith(suf):
                lut4_prefixes.add(name.rsplit(".", 1)[0])
        if name.endswith((f"w13_{TENSOR_SUFFIX_LUT4_NIB}", f"w2_{TENSOR_SUFFIX_LUT4_NIB}")):
            lut4_prefixes.add(name.rsplit(".", 1)[0] if "." in name else "")
        if name.endswith(
            (
                f".{TENSOR_SUFFIX_LUT5_MAG}",
                f"w13_{TENSOR_SUFFIX_LUT5_MAG}",
                f"w2_{TENSOR_SUFFIX_LUT5_MAG}",
            )
        ):
            lut5_prefixes.add(name.rsplit(".", 1)[0] if "." in name else "")
        if name.endswith(".sign_mant"):
            bitmap_prefixes.add(name[: -len(".sign_mant")])

    total_bytes = 0
    lut4_bytes = 0
    lut4_params = 0
    lut5_bytes = 0
    bitmap_bytes = 0
    super_bf16_bytes = 0
    passthrough_bytes = 0

    for entry in entries:
        nbytes = int(entry.data_offsets[1] - entry.data_offsets[0])
        total_bytes += nbytes
        name = entry.name
        stem = name.rsplit(".", 1)[0] if "." in name else ""
        leaf = name.rsplit(".", 1)[-1]

        spec = cfg.spec_for_layer(stem)
        is_lut4_tensor = leaf in (
            TENSOR_SUFFIX_LUT4_NIB,
            f"w13_{TENSOR_SUFFIX_LUT4_NIB}",
            f"w2_{TENSOR_SUFFIX_LUT4_NIB}",
        ) or (
            spec.primitive is FormatPrimitive.LUT4_SILVER
            and leaf
            in (
                TENSOR_SUFFIX_LUT4_SEL,
                "row_scale",
                f"w13_{TENSOR_SUFFIX_LUT4_SEL}",
                f"w2_{TENSOR_SUFFIX_LUT4_SEL}",
                "w13_row_scale",
                "w2_row_scale",
            )
        )
        is_lut5_tensor = leaf in (
            TENSOR_SUFFIX_LUT5_MAG,
            TENSOR_SUFFIX_LUT5_SIGN,
            f"w13_{TENSOR_SUFFIX_LUT5_MAG}",
            f"w2_{TENSOR_SUFFIX_LUT5_MAG}",
            f"w13_{TENSOR_SUFFIX_LUT5_SIGN}",
            f"w2_{TENSOR_SUFFIX_LUT5_SIGN}",
            f"shared_w13_{TENSOR_SUFFIX_LUT5_MAG}",
            f"shared_w2_{TENSOR_SUFFIX_LUT5_MAG}",
            f"shared_w13_{TENSOR_SUFFIX_LUT5_SIGN}",
            f"shared_w2_{TENSOR_SUFFIX_LUT5_SIGN}",
            f"shared_w13_{TENSOR_SUFFIX_LUT5_SEL}",
            f"shared_w2_{TENSOR_SUFFIX_LUT5_SEL}",
            "shared_w13_row_scale",
            "shared_w2_row_scale",
        ) or (
            spec.primitive is FormatPrimitive.LUT5_SEL
            and leaf
            in (
                TENSOR_SUFFIX_LUT4_SEL,
                "row_scale",
                f"w13_{TENSOR_SUFFIX_LUT4_SEL}",
                f"w2_{TENSOR_SUFFIX_LUT4_SEL}",
                "w13_row_scale",
                "w2_row_scale",
            )
        )

        if is_lut4_tensor:
            bucket = FormatPrimitive.LUT4_SILVER.value
            lut4_bytes += nbytes
        elif is_lut5_tensor:
            bucket = FormatPrimitive.LUT5_SEL.value
            lut5_bytes += nbytes
        elif leaf in ("super_w13", "super_w2"):
            bucket = "bf16_super_experts"
            super_bf16_bytes += nbytes
        elif stem in bitmap_prefixes or leaf in (
            "sign_mant",
            "exp_bitmap",
            "exp_dict",
            "escape_exps",
            "block_escape_offsets",
        ):
            bucket = FormatPrimitive.BITMAP_BF16_FP8.value
            bitmap_bytes += nbytes
        else:
            bucket = "passthrough"
            passthrough_bytes += nbytes

        by_primitive_bytes[bucket] = by_primitive_bytes.get(bucket, 0) + nbytes
        by_primitive_tensors[bucket] = by_primitive_tensors.get(bucket, 0) + 1

    has_lut4_silver = lut4_bytes > 0 or bool(lut4_prefixes)
    if has_lut4_silver:
        if manifest_data is not None:
            m_sum = manifest_data.get("summary", {})
            lut4_params = int(m_sum.get("lut4_silver_params", 0))
            if lut4_params == 0:
                for rec in manifest_data.get("moe_layers", []):
                    if rec.get("primitive") == FormatPrimitive.LUT4_SILVER.value:
                        b_exp = int(rec.get("backbone_experts", 0))
                        h = int(rec.get("hidden_size", 0))
                        inter = int(rec.get("intermediate_size", 0))
                        lut4_params += b_exp * (2 * inter * h + h * inter)
            if (
                lut4_params == 0
                and manifest_data.get("moe_primitive") == FormatPrimitive.LUT4_SILVER.value
            ):
                lut4_params = int(m_sum.get("moe_backbone_params", 0))
        if lut4_params == 0:
            for entry in entries:
                if entry.name.endswith(
                    (f"w13_{TENSOR_SUFFIX_LUT4_NIB}", f"w2_{TENSOR_SUFFIX_LUT4_NIB}")
                ):
                    if len(entry.shape) == 5:
                        e_b, n16, k64 = (
                            int(entry.shape[0]),
                            int(entry.shape[1]),
                            int(entry.shape[2]),
                        )
                        lut4_params += e_b * (n16 * 16) * (k64 * 64)

    lut4_bpw = (
        round((lut4_bytes * 8.0) / lut4_params, 4)
        if (has_lut4_silver and lut4_params > 0)
        else None
    )

    return {
        "file": str(path),
        "checkpoint_type": "bitloom_packed",
        "format_version": cfg.format_version,
        "tier": cfg.metadata.get("tier", "gold"),
        "recipe": cfg.metadata.get("recipe"),
        "total_tensors": len(entries),
        "total_bytes": total_bytes,
        "by_primitive": {
            k: {"tensors": by_primitive_tensors[k], "bytes": v}
            for k, v in sorted(by_primitive_bytes.items())
        },
        "lut4_silver": {
            "params": lut4_params,
            "packed_bytes": lut4_bytes,
            "effective_bpw": lut4_bpw,
        },
        "summary": {
            "lut4_silver_params": lut4_params,
            "lut4_silver_packed_bytes": lut4_bytes,
            "lut4_silver_effective_bpw": lut4_bpw,
            "lut5_sel_packed_bytes": lut5_bytes,
            "bitmap_bf16_packed_bytes": bitmap_bytes,
            "super_experts_bf16_bytes": super_bf16_bytes,
            "passthrough_bytes": passthrough_bytes,
            "total_checkpoint_tensor_bytes": total_bytes,
            **(
                {"manifest_summary": manifest_data.get("summary", {})}
                if manifest_data is not None
                else {}
            ),
        },
    }


def format_inspect_markdown(report: dict[str, Any]) -> str:
    """Render a reusable Gate 1 Markdown summary report from inspect JSON output."""
    if report.get("checkpoint_type") == "bitloom_packed":
        l4 = report.get("lut4_silver", {})
        by_prim = report.get("by_primitive", {})
        lines = [
            "# BitLoom Packed Checkpoint Inspection Report",
            "",
            f"- **Path**: `{report['file']}`",
            f"- **Format Version**: `{report.get('format_version')}`",
            f"- **Tier / Recipe**: `{report.get('tier')}` / `{report.get('recipe')}`",
            f"- **Total Bytes**: `{report.get('total_bytes', 0):,}`",
        ]
        if l4.get("packed_bytes", 0) > 0 or l4.get("params", 0) > 0:
            lines.append(
                f"- **LUT4 Silver**: `{l4.get('packed_bytes', 0):,}` bytes "
                f"(`{l4.get('effective_bpw')}` bpw over `{l4.get('params', 0):,}` params)"
            )
        if by_prim:
            lines.extend(
                [
                    "",
                    "| Primitive | Tensors | Bytes |",
                    "| --- | ---: | ---: |",
                ]
            )
            for prim_name, prim_info in sorted(by_prim.items()):
                lines.append(
                    f"| `{prim_name}` | {prim_info.get('tensors', 0):,} | "
                    f"{prim_info.get('bytes', 0):,} |"
                )
        lines.append("")
        return "\n".join(lines)
    summary = report["summary"]
    by_type: dict[str, dict[str, Any]] = summary["by_layer_type"]
    global_agg: dict[str, Any] | None = summary["global"]
    excl_agg: dict[str, Any] | None = summary.get("global_excl_embed_head")

    logical_bits = report["logical_bits"]
    sinq_label = "SINQ + escape_int" if report["sinq"] else "No-SINQ escape_int"
    targets_str = ", ".join(f"{t:.2f}" for t in report["escape_targets"])
    total_params_m = (global_agg["num_params"] / 1e6) if global_agg else 0.0

    lines: list[str] = [
        "# BitLoom Gate 1 Weight Inspection Report",
        "",
        f"- **Source**: `{report['file']}`",
        f"- **Inspected 2D Tensors**: {len(report['tensors'])} "
        f"({total_params_m:.2f}M params, skipped vision: {report['skipped_vision_tensors']})",
        f"- **Config**: logical INT{logical_bits}, SINQ={'on' if report['sinq'] else 'off'}, "
        f"ablate_no_sinq={'on' if report['ablate_no_sinq'] else 'off'}, "
        f"escape_targets=[{targets_str}]",
        "",
    ]

    if global_agg is None:
        lines.append("_No matching 2D weight tensors found._")
        return "\n".join(lines) + "\n"

    ordered_groups: list[tuple[str, dict[str, Any]]] = list(by_type.items())
    if excl_agg is not None:
        ordered_groups.append(("**Global (excl. embed/head)**", excl_agg))
    ordered_groups.append(("**Global (All)**", global_agg))

    lines.extend(
        [
            "## 1. Baselines, SINQ Imbalance & BF16 Exponent Entropy (Parameter-Weighted)",
            "",
            "| Layer Type | Tensors | Params (M) | Share | NVFP4 (bpw / SQNR) | "
            "RTN-INT6 (bpw / SQNR) | SINQ Imbalance (Before -> After, Gain) | "
            "BF16 Exp (Unique / H(exp) / Lossless bpw / Top4) |",
            "| --- | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
    )

    for label, grp in ordered_groups:
        params_m = grp["num_params"] / 1e6
        nv_cell = f"{_fmt(grp['nvfp4_bpw'], '.2f')} / {_fmt(grp['nvfp4_sqnr_db'], '.2f')} dB"
        rtn_cell = f"{_fmt(grp['rtn_int6_bpw'], '.2f')} / {_fmt(grp['rtn_int6_sqnr_db'], '.2f')} dB"
        if grp["sinq_imbalance_before"] is not None and grp["sinq_imbalance_after"] is not None:
            sinq_cell = (
                f"{_fmt(grp['sinq_imbalance_before'], '.2f')} -> "
                f"{_fmt(grp['sinq_imbalance_after'], '.2f')} "
                f"({_fmt(grp['sinq_imbalance_reduction'], '.2f')}x)"
            )
        else:
            sinq_cell = "-"
        top4_pct = (
            grp["bf16_top4_exponent_coverage"] * 100.0
            if grp["bf16_top4_exponent_coverage"] is not None
            else None
        )
        bf16_cell = (
            f"{_fmt(grp['bf16_unique_exponents_mean'], '.1f')} / "
            f"{_fmt(grp['bf16_exponent_entropy_bits'], '.3f')}b / "
            f"{_fmt(grp['bf16_theoretical_lossless_bpw'], '.2f')} bpw / "
            f"{_fmt(top4_pct, '.1f', '%')}"
        )
        lines.append(
            f"| {label} | {grp['num_tensors']} | {params_m:.2f} | "
            f"{grp['param_share_pct']:.1f}% | {nv_cell} | {rtn_cell} | {sinq_cell} | {bf16_cell} |"
        )

    lines.extend(
        [
            "",
            f"## 2. {sinq_label}{logical_bits} Rate-Distortion Sweep (Parameter-Weighted)",
            "",
            "| Layer Type | Target Esc | Actual Esc | H(q) (bits) | bpw (esc8) | "
            "bpw (esc6) | SQNR (dB) | vs NVFP4 (dB) | vs RTN-INT6 (dB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for label, grp in ordered_groups:
        for pt in grp["escape_int6_sweep"]:
            esc_pct = (
                pt["actual_escape_rate"] * 100.0 if pt["actual_escape_rate"] is not None else None
            )
            lines.append(
                f"| {label} | {pt['escape_target']:.2f} | "
                f"{_fmt(esc_pct, '.2f', '%')} | "
                f"{_fmt(pt['shannon_entropy_bits'], '.3f')} | "
                f"{_fmt(pt['effective_bpw_esc8'], '.3f')} | "
                f"{_fmt(pt['effective_bpw_esc6'], '.3f')} | "
                f"{_fmt(pt['sqnr_db'], '.2f')} | "
                f"{_fmt(pt['delta_sqnr_vs_nvfp4_db'], '+.2f')} | "
                f"{_fmt(pt['delta_sqnr_vs_rtn_int6_db'], '+.2f')} |"
            )

    if report["ablate_no_sinq"] and report["sinq"]:
        lines.extend(
            [
                "",
                (
                    f"## 3. SINQ Ablation: SINQ vs No-SINQ "
                    f"(escape_int{logical_bits}, Parameter-Weighted)"
                ),
                "",
                "| Layer Type | Target Esc | SINQ bpw (esc8) | SINQ SQNR (dB) | "
                "No-SINQ bpw (esc8) | No-SINQ SQNR (dB) | SINQ Gain (dB) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, grp in ordered_groups:
            sinq_pts = grp["escape_int6_sweep"]
            no_sinq_pts = grp.get("escape_int6_no_sinq_sweep", [])
            for sp, nsp in zip(sinq_pts, no_sinq_pts, strict=True):
                lines.append(
                    f"| {label} | {sp['escape_target']:.2f} | "
                    f"{_fmt(sp['effective_bpw_esc8'], '.3f')} | "
                    f"{_fmt(sp['sqnr_db'], '.2f')} | "
                    f"{_fmt(nsp['effective_bpw_esc8'], '.3f')} | "
                    f"{_fmt(nsp['sqnr_db'], '.2f')} | "
                    f"{_fmt(nsp['sinq_sqnr_gain_db'], '+.2f')} |"
                )

    return "\n".join(lines) + "\n"


def inspect_weights(
    path: Path,
    *,
    targets: list[float],
    logical_bits: int = 6,
    use_sinq: bool = True,
    include_ablation: bool = False,
    name_filter: str = "",
    skip_vision: bool = True,
    limit: int = 0,
    min_dim: int = 16,
) -> dict[str, Any]:
    """Run Gate 1 weight inspection and return the structured JSON-serializable report."""
    if not path.exists():
        raise FileNotFoundError(f"weight path not found: {path}")

    if path.is_dir() and (path / "bitloom_config.json").is_file():
        return inspect_packed_checkpoint(path)

    tensor_iter, counters = iter_inspect_tensors(
        path,
        name_filter=name_filter,
        skip_vision=skip_vision,
        limit=limit,
        min_dim=min_dim,
    )

    report_tensors: list[dict[str, Any]] = []
    stats_list: list[TensorInspectStats] = []

    for name, src_dtype, mat in tensor_iter:
        layer_type = classify_layer_name(name)
        rows, cols = int(mat.shape[0]), int(mat.shape[1])
        num_params = rows * cols

        nv_sqnr, nv_bpw = simulate_nvfp4_e2m1(mat, group_size=16)
        rtn6_sqnr, rtn6_bpw = simulate_rtn_int6(mat)
        bf16_rep = probe_bf16_exponent_entropy(mat)

        sinq_res: SinqResult | None = sinq_normalize(mat) if use_sinq else None
        points = sweep_escape_int6(
            mat,
            escape_targets=targets,
            logical_bits=logical_bits,
            use_sinq=use_sinq,
            sinq_result=sinq_res,
        )
        no_sinq_points = (
            sweep_escape_int6(
                mat,
                escape_targets=targets,
                logical_bits=logical_bits,
                use_sinq=False,
            )
            if include_ablation
            else None
        )

        # Pick representative operating point (closest to 0.15) for backward-compatible flat fields
        rep_pt = min(points, key=lambda p: abs(p.escape_target - 0.15))

        sinq_before = sinq_res.imbalance_before if sinq_res is not None else None
        sinq_after = sinq_res.imbalance_after if sinq_res is not None else None
        sinq_ratio = (
            sinq_before / max(sinq_after, 1e-12)
            if sinq_before is not None and sinq_after is not None
            else None
        )

        entry: dict[str, Any] = {
            "tensor": name,
            "layer_type": layer_type,
            "dtype": src_dtype,
            "shape": [rows, cols],
            "num_params": num_params,
            "nvfp4_sqnr_db": safe_round(nv_sqnr, 3),
            "nvfp4_bpw": round(nv_bpw, 3),
            "rtn_int6_sqnr_db": safe_round(rtn6_sqnr, 3),
            "rtn_int6_bpw": round(rtn6_bpw, 3),
            "bf16_unique_exponents": bf16_rep.unique_exponents,
            "bf16_exponent_entropy_bits": round(bf16_rep.exponent_shannon_entropy, 3),
            "bf16_theoretical_lossless_bpw": round(bf16_rep.theoretical_lossless_bpw, 3),
            "bf16_top4_exponent_coverage": round(bf16_rep.top4_exponent_coverage, 4),
            "sinq_imbalance_before": safe_round(sinq_before, 3),
            "sinq_imbalance_after": safe_round(sinq_after, 3),
            "sinq_imbalance_reduction": safe_round(sinq_ratio, 3),
            # Representative operating point (backward-compatible flat fields)
            "escape_rate": round(rep_pt.actual_escape_rate, 4),
            "shannon_entropy_bits": round(rep_pt.shannon_entropy_bits, 3),
            "effective_bpw_esc8": round(rep_pt.effective_bpw_esc8, 3),
            "effective_bpw_esc6": round(rep_pt.effective_bpw_esc6, 3),
            "escape_int6_sqnr_db": safe_round(rep_pt.sqnr_db, 3),
            "escape_int6_sweep": [sweep_point_to_dict(p) for p in points],
        }
        if no_sinq_points is not None:
            entry["escape_int6_no_sinq_sweep"] = [sweep_point_to_dict(p) for p in no_sinq_points]

        report_tensors.append(entry)
        stats_list.append(
            TensorInspectStats(
                name=name,
                layer_type=layer_type,
                dtype=src_dtype,
                shape=(rows, cols),
                num_params=num_params,
                nvfp4_sqnr_db=nv_sqnr,
                nvfp4_bpw=nv_bpw,
                rtn_int6_sqnr_db=rtn6_sqnr,
                rtn_int6_bpw=rtn6_bpw,
                bf16=bf16_rep,
                sinq_imbalance_before=sinq_before,
                sinq_imbalance_after=sinq_after,
                sweep=points,
                no_sinq_sweep=no_sinq_points,
            )
        )

    total_params = sum(s.num_params for s in stats_list)
    by_layer_type: dict[str, dict[str, Any]] = {}
    for ltype in LAYER_TYPES:
        subset = [s for s in stats_list if s.layer_type == ltype]
        if subset:
            by_layer_type[ltype] = aggregate_group(
                subset,
                targets=targets,
                total_params=total_params,
                include_ablation=include_ablation,
            )

    global_summary = (
        aggregate_group(
            stats_list,
            targets=targets,
            total_params=total_params,
            include_ablation=include_ablation,
        )
        if stats_list
        else None
    )

    non_embed = [s for s in stats_list if s.layer_type != "embed_or_head"]
    has_embed = len(non_embed) < len(stats_list)
    global_excl_embed = (
        aggregate_group(
            non_embed,
            targets=targets,
            total_params=total_params,
            include_ablation=include_ablation,
        )
        if (has_embed and non_embed)
        else None
    )

    return {
        "file": str(path),
        "logical_bits": logical_bits,
        "sinq": use_sinq,
        "ablate_no_sinq": include_ablation,
        "skip_vision": bool(skip_vision),
        "skipped_vision_tensors": counters["skipped_vision_tensors"],
        "escape_targets": targets,
        "summary": {
            "by_layer_type": by_layer_type,
            "global": global_summary,
            "global_excl_embed_head": global_excl_embed,
        },
        "tensors": report_tensors,
    }


__all__ = [
    "TensorInspectStats",
    "aggregate_group",
    "format_inspect_markdown",
    "inspect_packed_checkpoint",
    "inspect_weights",
    "iter_inspect_tensors",
    "safe_round",
    "sweep_point_to_dict",
    "weighted_avg",
]
