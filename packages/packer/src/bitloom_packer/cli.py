"""BitLoom CLI: weight inspection, compression, packing, and MoE budget tools."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from bitloom_packer.analyzers.entropy import simulate_nvfp4_e2m1, sweep_escape_int6
from bitloom_packer.analyzers.inspect_report import (
    format_inspect_markdown,
    inspect_weights,
    sweep_point_to_dict,
)
from bitloom_packer.analyzers.moe_probe import compute_moe_breakeven
from bitloom_packer.encoders.checkpoint import pack_model_dir, resolve_pack_device
from bitloom_packer.encoders.moe_checkpoint import pack_gold_checkpoint, pack_silver_checkpoint
from bitloom_packer.encoders.ple_fp8 import upgrade_checkpoint_ple_to_fp8

DEFAULT_ESCAPE_TARGETS = "0.10,0.12,0.15,0.18,0.22"


MAX_SUPER_EXPERTS_LIMIT = 4


def _parse_shape(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"expected ROWSxCOLS shape, got {spec!r}")
    rows, cols = int(parts[0]), int(parts[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"shape dimensions must be positive (> 0), got {spec!r}")
    return rows, cols


def _parse_shape_arg(spec: str) -> str:
    try:
        _parse_shape(spec)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return spec


def _validate_escape_target_value(target: float, *, flag_name: str = "--escape-target") -> float:
    val = float(target)
    if not (math.isfinite(val) and 0.0 < val < 0.5):
        raise ValueError(f"{flag_name} must be a finite float in (0.0, 0.5), got {target!r}")
    return val


def _parse_escape_target_arg(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--escape-target must be a finite float in (0.0, 0.5), got {raw!r}"
        ) from exc
    try:
        return _validate_escape_target_value(val, flag_name="--escape-target")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_super_experts_arg(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--max-super-experts must be an integer in [0, {MAX_SUPER_EXPERTS_LIMIT}], got {raw!r}"
        ) from exc
    if not (0 <= val <= MAX_SUPER_EXPERTS_LIMIT):
        raise argparse.ArgumentTypeError(
            f"--max-super-experts must be in [0, {MAX_SUPER_EXPERTS_LIMIT}] "
            f"(architecture limit m <= {MAX_SUPER_EXPERTS_LIMIT}), got {val}"
        )
    return val


def _parse_nonneg_finite_float_arg(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative finite float (>= 0.0), got {raw!r}"
        ) from exc
    if not (math.isfinite(val) and val >= 0.0):
        raise argparse.ArgumentTypeError(
            f"expected a non-negative finite float (>= 0.0), got {raw!r}"
        )
    return val


def _parse_positive_int_arg(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer (> 0), got {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer (> 0), got {val}")
    return val


def _parse_nonneg_int_arg(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer (>= 0), got {raw!r}"
        ) from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer (>= 0), got {val}")
    return val


def _parse_escape_targets(targets_spec: str, single_target: float | None) -> list[float]:
    if single_target is not None:
        targets = [float(single_target)]
    else:
        raw_parts = [part.strip() for part in targets_spec.split(",") if part.strip()]
        if not raw_parts:
            raise ValueError("--escape-targets must specify at least one target escape rate")
        targets = [float(part) for part in raw_parts]
    for target in targets:
        _validate_escape_target_value(target, flag_name="escape target")
    return targets


def validate_cli_args(args: argparse.Namespace) -> None:
    """Validate cross-field and programmatic CLI argument invariants."""
    cmd = getattr(args, "command", None)
    if cmd == "simulate":
        _parse_shape(args.shape)
        if args.escape_target is not None:
            _validate_escape_target_value(args.escape_target)
    elif cmd == "inspect":
        _parse_escape_targets(args.escape_targets, args.escape_target)
        if args.min_dim <= 0:
            raise ValueError(f"--min-dim must be > 0, got {args.min_dim}")
        if args.limit < 0:
            raise ValueError(f"--limit must be >= 0, got {args.limit}")
    elif cmd == "moe-budget":
        if args.experts <= 0:
            raise ValueError(f"--experts must be > 0, got {args.experts}")
        if not (0 < args.top_k <= args.experts):
            raise ValueError(f"--top-k must be in [1, {args.experts}], got {args.top_k}")
        if not (0 <= args.super_experts <= args.experts):
            raise ValueError(
                f"--super-experts must be in [0, {args.experts}], got {args.super_experts}"
            )
    elif cmd in ("pack", "pack-gold", "pack-silver"):
        if cmd != "pack-silver":
            _validate_escape_target_value(args.escape_target)
        if args.min_dim <= 0:
            raise ValueError(f"--min-dim must be > 0, got {args.min_dim}")
        in_resolved = Path(args.input_path).expanduser().resolve()
        out_resolved = Path(args.output_dir).expanduser().resolve()
        if in_resolved == out_resolved:
            raise ValueError(
                f"--output-dir ({args.output_dir!r}) must not equal "
                f"input_path ({args.input_path!r})"
            )
        if cmd == "pack" and args.limit < 0:
            raise ValueError(f"--limit must be >= 0, got {args.limit}")
        if cmd == "pack-silver":
            if not (0 <= args.max_super_experts <= MAX_SUPER_EXPERTS_LIMIT):
                raise ValueError(
                    f"--max-super-experts must be in [0, {MAX_SUPER_EXPERTS_LIMIT}] "
                    f"(architecture limit m <= {MAX_SUPER_EXPERTS_LIMIT}), "
                    f"got {args.max_super_experts}"
                )
            if not (math.isfinite(args.max_shard_size_gb) and args.max_shard_size_gb >= 0.0):
                raise ValueError(
                    f"--max-shard-size-gb must be a finite float >= 0.0, "
                    f"got {args.max_shard_size_gb}"
                )
        if cmd == "pack-gold":
            tier = str(getattr(args, "tier", "gold")).strip().lower()
            if tier not in ("gold", "silver"):
                raise ValueError(f"--tier must be 'gold' or 'silver', got {tier!r}")
            recipe = str(getattr(args, "recipe", "auto")).strip().lower()
            fmt_ver = getattr(args, "format_version", None)
            if fmt_ver is None:
                if tier == "gold" and (
                    getattr(args, "target_bpw", None) is not None
                    or recipe == "deepseek-v41-lossless"
                ):
                    fmt_ver = "0.2"
                else:
                    fmt_ver = "0.3"
                args.format_version = fmt_ver
            if tier == "silver":
                if fmt_ver != "0.3":
                    raise ValueError(
                        f"--tier silver requires --format-version 0.3, got {fmt_ver!r}"
                    )
                if getattr(args, "target_bpw", None) is not None:
                    raise ValueError(
                        "--tier silver uses fixed-width lut4_silver and cannot be combined "
                        "with legacy Format v2 --target-bpw"
                    )
                if getattr(args, "all_bitmap_bf16", False):
                    raise ValueError("--tier silver cannot be combined with --all-bitmap-bf16")
                if recipe == "deepseek-v41-lossless":
                    raise ValueError(
                        "--tier silver cannot be combined with --recipe deepseek-v41-lossless"
                    )
            if recipe == "deepseek-v41-lossless" and fmt_ver != "0.2":
                raise ValueError("--recipe deepseek-v41-lossless requires --format-version 0.2")
            if (
                fmt_ver == "0.2"
                and not getattr(args, "all_bitmap_bf16", False)
                and recipe != "deepseek-v41-lossless"
                and not (args.logical_bits == 7 and args.escape_value_bits == 6)
            ):
                raise ValueError(
                    "--format-version 0.2 requires --logical-bits 7 and --escape-value-bits 6"
                )
            if fmt_ver in ("0.1", "0.2") and args.k_group not in (128, 256):
                raise ValueError(
                    f"--format-version {fmt_ver} requires --k-group in (128, 256), "
                    f"got {args.k_group}"
                )
            if not (0 <= args.max_super_experts <= MAX_SUPER_EXPERTS_LIMIT):
                raise ValueError(
                    f"--max-super-experts must be in [0, {MAX_SUPER_EXPERTS_LIMIT}] "
                    f"(architecture limit m <= {MAX_SUPER_EXPERTS_LIMIT}), "
                    f"got {args.max_super_experts}"
                )
            if not (math.isfinite(args.max_shard_size_gb) and args.max_shard_size_gb >= 0.0):
                raise ValueError(
                    f"--max-shard-size-gb must be a finite float >= 0.0, "
                    f"got {args.max_shard_size_gb}"
                )


def _sample_matrix(rows: int, cols: int, dist: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dist == "laplace":
        w = rng.laplace(loc=0.0, scale=1.0 / np.sqrt(2.0), size=(rows, cols))
    elif dist == "gaussian":
        w = rng.standard_normal(size=(rows, cols))
    elif dist == "student_t":
        w = rng.standard_t(df=4.0, size=(rows, cols)) / np.sqrt(2.0)
    else:
        raise ValueError(f"unsupported distribution: {dist!r}")
    # Inject mild channel-scale imbalance typical of LLM weights
    col_scales = rng.lognormal(mean=0.0, sigma=0.35, size=(1, cols))
    return (w * col_scales).astype(np.float32)


def _cmd_simulate(args: argparse.Namespace) -> dict[str, Any]:
    rows, cols = _parse_shape(args.shape)
    w = _sample_matrix(rows, cols, args.dist, args.seed)
    nvfp4_sqnr, nvfp4_bpw = simulate_nvfp4_e2m1(w, group_size=16)
    targets = [args.escape_target] if args.escape_target is not None else [0.10, 0.12, 0.15, 0.18]
    points = sweep_escape_int6(
        w,
        escape_targets=targets,
        logical_bits=args.logical_bits,
        use_sinq=not args.no_sinq,
    )
    return {
        "shape": [rows, cols],
        "dist": args.dist,
        "sinq": not args.no_sinq,
        "nvfp4_e2m1_g16": {"sqnr_db": round(nvfp4_sqnr, 3), "bpw": round(nvfp4_bpw, 3)},
        "escape_int6_sweep": [sweep_point_to_dict(p) for p in points],
    }


def _cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    targets = _parse_escape_targets(args.escape_targets, args.escape_target)
    use_sinq = not args.no_sinq
    report = inspect_weights(
        Path(args.path),
        targets=targets,
        logical_bits=args.logical_bits,
        use_sinq=use_sinq,
        include_ablation=bool(args.ablate_no_sinq and use_sinq),
        name_filter=args.filter,
        skip_vision=args.skip_vision,
        limit=args.limit,
        min_dim=args.min_dim,
    )
    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        md_path = Path(args.output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_inspect_markdown(report), encoding="utf-8")
    return report


def _cmd_moe_budget(args: argparse.Namespace) -> dict[str, Any]:
    rep = compute_moe_breakeven(
        num_routed_experts=args.experts,
        top_k=args.top_k,
        shared_scale=args.shared_scale,
        num_super_experts=args.super_experts,
        low_bits=args.low_bits,
        high_bits=args.high_bits,
    )
    return {
        "num_routed_experts": rep.num_routed_experts,
        "top_k": rep.top_k,
        "shared_scale": rep.shared_scale,
        "num_super_experts": rep.num_super_experts,
        "low_bits": rep.low_bits,
        "high_bits": rep.high_bits,
        "static_delta_vs_shared_pct": round(rep.static_delta_vs_shared_pct, 2),
        "b1_active_bits_strategy_a": round(rep.b1_active_bits_strategy_a, 2),
        "b1_active_bits_strategy_b": round(rep.b1_active_bits_strategy_b, 2),
        "b1_active_savings_pct": round(rep.b1_active_savings_pct, 2),
        "breakeven_concurrency": (
            round(rep.breakeven_concurrency, 2) if np.isfinite(rep.breakeven_concurrency) else "inf"
        ),
    }


def _cli_progress_callback(msg: str) -> None:
    print(f"[bitloom] {msg}", file=sys.stderr, flush=True)


def _emit_pack_start_banner(
    input_path: str,
    output_dir: str,
    *,
    tier: str,
    device: str,
) -> str:
    resolved_device = resolve_pack_device(device)
    print(
        f"[bitloom] Packing {input_path} -> {output_dir} (tier={tier}, device={resolved_device})",
        file=sys.stderr,
        flush=True,
    )
    if resolved_device == "cpu":
        print(
            "[bitloom] Running on CPU (NumPy); for GPU-accelerated packing run: "
            "uv sync --extra gpu",
            file=sys.stderr,
            flush=True,
        )
    return resolved_device


def _cmd_pack(args: argparse.Namespace) -> dict[str, Any]:
    _emit_pack_start_banner(
        args.input_path,
        args.output_dir,
        tier=f"pack-v{args.format_version}",
        device=args.device,
    )
    return pack_model_dir(
        args.input_path,
        args.output_dir,
        logical_bits=args.logical_bits,
        escape_target=args.escape_target,
        use_sinq=not args.no_sinq,
        k_group=args.k_group,
        skip_embed_and_head=args.skip_embed_head,
        skip_vision=args.skip_vision,
        name_filter=args.filter,
        min_dim=args.min_dim,
        limit=args.limit,
        output_format=args.format,
        device=args.device,
        escape_value_bits=args.escape_value_bits,
        format_version=args.format_version,
        progress_callback=_cli_progress_callback,
    )


def _cmd_pack_gold(args: argparse.Namespace) -> dict[str, Any]:
    tier = str(getattr(args, "tier", "gold")).strip().lower()
    fmt_ver = str(getattr(args, "format_version", "0.3") or "0.3")
    _emit_pack_start_banner(
        args.input_path,
        args.output_dir,
        tier=tier,
        device=args.device,
    )
    resume = bool(getattr(args, "resume", False))
    if resume and fmt_ver == "0.3":
        print(
            "[bitloom] Warning: --resume is currently only supported for Format 0.1/0.2 "
            "streaming paths; Format 0.3 (lut5_sel/lut4_silver) will run a full repack.",
            file=sys.stderr,
            flush=True,
        )
    skip_pats = tuple(p.strip() for p in args.skip_patterns.split(",") if p.strip())
    return pack_gold_checkpoint(
        args.input_path,
        args.output_dir,
        logical_bits=args.logical_bits,
        escape_value_bits=args.escape_value_bits,
        escape_target=args.escape_target,
        use_sinq=not args.no_sinq,
        k_group=args.k_group,
        max_super_experts=args.max_super_experts,
        pack_embed_bitmap=args.pack_embed_bitmap,
        all_bitmap_bf16=args.all_bitmap_bf16,
        skip_vision=args.skip_vision,
        skip_patterns=skip_pats,
        min_dim=args.min_dim,
        max_shard_size_gb=args.max_shard_size_gb,
        device=args.device,
        progress_callback=_cli_progress_callback,
        format_version=args.format_version,
        target_bpw=getattr(args, "target_bpw", None),
        recipe=getattr(args, "recipe", "auto"),
        resume=resume,
        lut5_dense_group_size=getattr(args, "lut5_dense_group_size", None),
        lut5_moe_group_size=getattr(args, "lut5_moe_group_size", None),
        tier=tier,
        ple_dtype=getattr(args, "ple_dtype", "fp8"),
    )


def _cmd_upgrade_ple_fp8(args: argparse.Namespace) -> dict[str, Any]:
    return upgrade_checkpoint_ple_to_fp8(
        args.input_path,
        args.output_dir,
        max_shard_size_gb=args.max_shard_size_gb,
        device=args.device,
        progress_callback=_cli_progress_callback,
    )


def _cmd_pack_silver(args: argparse.Namespace) -> dict[str, Any]:
    _emit_pack_start_banner(
        args.input_path,
        args.output_dir,
        tier="silver",
        device=args.device,
    )
    skip_pats = tuple(p.strip() for p in args.skip_patterns.split(",") if p.strip())
    return pack_silver_checkpoint(
        args.input_path,
        args.output_dir,
        dense_group_size=int(getattr(args, "lut5_dense_group_size", None) or 32),
        max_super_experts=args.max_super_experts,
        pack_embed_bitmap=args.pack_embed_bitmap,
        skip_vision=args.skip_vision,
        skip_patterns=skip_pats,
        min_dim=args.min_dim,
        max_shard_size_gb=args.max_shard_size_gb,
        device=args.device,
        progress_callback=_cli_progress_callback,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bitloom",
        description="BitLoom weight inspection, compression, and packing CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser(
        "simulate", help="Simulate SINQ + escape_int6 vs NVFP4 on synthetic data"
    )
    p_sim.add_argument(
        "--shape", type=_parse_shape_arg, default="1024x1024", help="Matrix shape ROWSxCOLS"
    )
    p_sim.add_argument("--dist", choices=("laplace", "gaussian", "student_t"), default="laplace")
    p_sim.add_argument("--logical-bits", type=int, choices=(6, 7), default=6)
    p_sim.add_argument("--escape-target", type=_parse_escape_target_arg, default=None)
    p_sim.add_argument("--no-sinq", action="store_true")
    p_sim.add_argument("--seed", type=int, default=42)

    p_ins = sub.add_parser(
        "inspect",
        help=(
            "Inspect raw weights (.npy/.safetensors/HF model dir) or verify a packed "
            "BitLoom checkpoint directory"
        ),
    )
    p_ins.add_argument(
        "path",
        help="Path to raw weights (.npy/.safetensors/model dir) or a packed BitLoom checkpoint dir",
    )
    p_ins.add_argument("--filter", default="", help="Substring filter for tensor names")
    p_ins.add_argument(
        "--limit", type=_parse_nonneg_int_arg, default=0, help="Max 2D tensors to probe (0 = all)"
    )
    p_ins.add_argument(
        "--min-dim", type=_parse_positive_int_arg, default=16, help="Min dimension for 2D weights"
    )
    p_ins.add_argument("--logical-bits", type=int, choices=(6, 7), default=6)
    p_ins.add_argument(
        "--escape-targets",
        default=DEFAULT_ESCAPE_TARGETS,
        help=f"Comma-separated target escape rates (default: {DEFAULT_ESCAPE_TARGETS})",
    )
    p_ins.add_argument(
        "--escape-target",
        type=_parse_escape_target_arg,
        default=None,
        help="Optional single target escape rate override (backward compatibility)",
    )
    p_ins.add_argument("--no-sinq", action="store_true", help="Disable SINQ normalization")
    p_ins.add_argument(
        "--ablate-no-sinq",
        action="store_true",
        help="Also run no-SINQ escape_int6 sweep for side-by-side ablation comparison",
    )
    p_ins.add_argument(
        "--skip-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip vision layers such as visual.* (default: on; use --no-skip-vision to include)",
    )
    p_ins.add_argument("--output-json", default=None, help="Write full JSON inspection report")
    p_ins.add_argument("--output-md", default=None, help="Write Markdown summary report")

    p_moe = sub.add_parser("moe-budget", help="Compute Reverse MoE Super Expert break-even B*")
    p_moe.add_argument("--experts", type=_parse_positive_int_arg, default=256)
    p_moe.add_argument("--top-k", type=_parse_positive_int_arg, default=8)
    p_moe.add_argument("--shared-scale", type=_parse_nonneg_finite_float_arg, default=1.0)
    p_moe.add_argument("--super-experts", type=_parse_nonneg_int_arg, default=4)
    p_moe.add_argument("--low-bits", type=float, default=5.2)
    p_moe.add_argument("--high-bits", type=float, default=11.0)

    p_pack = sub.add_parser(
        "pack",
        help="Pack a .safetensors shard or model directory into a Gate 2 BitLoom checkpoint",
    )
    p_pack.add_argument("input_path", help="Path to a .safetensors file or model directory")
    p_pack.add_argument("--output-dir", required=True, help="Output directory for packed files")
    p_pack.add_argument("--logical-bits", type=int, choices=(6, 7), default=7)
    p_pack.add_argument("--escape-value-bits", type=int, choices=(6, 8), default=None)
    p_pack.add_argument(
        "--format-version",
        choices=("0.1", "0.2"),
        default="0.1",
        help="BitLoom physical format version ('0.1' default, '0.2' Format v2)",
    )
    p_pack.add_argument("--escape-target", type=_parse_escape_target_arg, default=0.18)
    p_pack.add_argument("--no-sinq", action="store_true", help="Disable SINQ normalization")
    p_pack.add_argument("--k-group", type=int, choices=(128, 256), default=256)
    p_pack.add_argument(
        "--skip-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip vision layers such as visual.* (default: on)",
    )
    p_pack.add_argument(
        "--skip-embed-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip embed_tokens/lm_head layers and record bitmap_bf16_fp8 override (default: on)",
    )
    p_pack.add_argument("--filter", default="", help="Substring filter for tensor names")
    p_pack.add_argument(
        "--min-dim", type=_parse_positive_int_arg, default=16, help="Min dim for 2D linear weights"
    )
    p_pack.add_argument(
        "--limit", type=_parse_nonneg_int_arg, default=0, help="Max 2D tensors to pack (0 = all)"
    )
    p_pack.add_argument("--format", choices=("npz", "safetensors"), default="npz")
    p_pack.add_argument(
        "--device",
        default="auto",
        help="Packing device: 'auto' (streaming CUDA if available, else CPU), 'cpu', or 'cuda[:i]'",
    )

    p_gold = sub.add_parser(
        "pack-gold",
        help=(
            "Pack a BF16 model into BitLoom Gold (Selectable E4M3 LUT5 + 0-ULP bitmap_bf16 + "
            "Reverse MoE); for MoE Silver use 'bitloom pack-silver'"
        ),
    )
    p_gold.add_argument("input_path", help="Path to a .safetensors file or HF model directory")
    p_gold.add_argument(
        "--output-dir", required=True, help="Output directory for packed checkpoint"
    )
    p_gold.add_argument("--logical-bits", type=int, choices=(6, 7), default=7)
    p_gold.add_argument("--escape-value-bits", type=int, choices=(6, 8), default=6)
    p_gold.add_argument(
        "--tier",
        choices=("gold", "silver"),
        default="gold",
        help=(
            "Target tier: 'gold' (default, Selectable E4M3 LUT5 for Dense + MoE) or "
            "'silver' (compatibility alias; prefer `bitloom pack-silver` for MoE models)"
        ),
    )
    p_gold.add_argument(
        "--format-version",
        choices=("0.1", "0.2", "0.3"),
        default=None,
        help=(
            "Advanced: physical format version (default: '0.3' LUT5 Gold; "
            "legacy '0.2' is auto-selected for --recipe deepseek-v41-lossless or --target-bpw)"
        ),
    )
    p_gold.add_argument(
        "--recipe",
        choices=("auto", "deepseek-v41-lossless"),
        default="auto",
        help=(
            "Packing recipe: 'auto' (standard LUT5 Gold; hybrid MXFP4/MXFP8 auto-detection "
            "applies only under --format-version 0.2) or 'deepseek-v41-lossless' "
            "(explicit 0-ULP streaming transcode)"
        ),
    )
    p_gold.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Resume an interrupted streaming pack from staging state "
            "(legacy --format-version 0.2 streaming path only; default: off)"
        ),
    )
    p_gold.add_argument("--escape-target", type=_parse_escape_target_arg, default=0.18)
    p_gold.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        help=(
            "Advanced/legacy: explicit Format 0.2 variable-length target bpw "
            "(for fixed-width MoE Silver, use `bitloom pack-silver` instead)"
        ),
    )
    p_gold.add_argument("--no-sinq", action="store_true", help="Disable SINQ normalization")
    p_gold.add_argument("--k-group", type=int, choices=(32, 64, 128, 256), default=256)
    p_gold.add_argument(
        "--lut5-dense-group-size",
        type=int,
        choices=(32, 64),
        default=None,
        help="Optional Format v3 lut5_sel dense group size override (default: 32)",
    )
    p_gold.add_argument(
        "--lut5-moe-group-size",
        type=int,
        choices=(32, 64),
        default=None,
        help="Optional Format v3 lut5_sel MoE group size override (default: 64)",
    )
    p_gold.add_argument(
        "--max-super-experts",
        type=_parse_super_experts_arg,
        default=4,
        help="Calibration-free Super Experts per MoE layer (0..4, default: 4)",
    )
    p_gold.add_argument(
        "--pack-embed-bitmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack embed_tokens into 0-ULP bitmap_bf16 on disk (default: on)",
    )
    p_gold.add_argument(
        "--all-bitmap-bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pack all eligible 2D linear & embed weights as 0-ULP lossless bitmap_bf16 "
        "(for MTP/DFlash draft heads)",
    )
    p_gold.add_argument(
        "--skip-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep multimodal vision/audio towers in native BF16 (default: on)",
    )
    p_gold.add_argument(
        "--skip-patterns",
        default="router",
        help="Comma-separated skip patterns kept in native BF16 (default: router)",
    )
    p_gold.add_argument(
        "--min-dim", type=_parse_positive_int_arg, default=16, help="Min dim for 2D linear weights"
    )
    p_gold.add_argument(
        "--max-shard-size-gb",
        type=_parse_nonneg_finite_float_arg,
        default=5.0,
        help="Split output weights into multi-shard safetensors + index.json above this size in GB "
        "(default: 5.0; 0 disables sharding)",
    )
    p_gold.add_argument(
        "--ple-dtype",
        choices=("fp8", "bf16"),
        default="fp8",
        help=(
            "Host PLE N-gram embedding storage dtype for Format v3 checkpoints: "
            "'fp8' (default, Diamond FP8 E4M3 + global F32 weight_scale for native FULL CUDA "
            "Graphs and 2x host RAM shrink) or 'bf16' (passthrough raw BF16)"
        ),
    )
    p_gold.add_argument(
        "--device",
        default="auto",
        help="Packing device: 'auto' (streaming CUDA if available, else CPU), 'cpu', or 'cuda[:i]'",
    )

    p_silver = sub.add_parser(
        "pack-silver",
        help=(
            "BitLoom Silver fixed-width MoE packer (routed MoE -> lut4_silver 4.34 bpw, "
            "Dense/Shared MLP -> lut5_sel Gold, Super Experts -> BF16; MoE models only)"
        ),
    )
    p_silver.add_argument(
        "input_path", help="Path to a .safetensors file or HF MoE model directory"
    )
    p_silver.add_argument(
        "--output-dir", required=True, help="Output directory for packed Silver checkpoint"
    )
    p_silver.add_argument(
        "--lut5-dense-group-size",
        type=int,
        choices=(32, 64),
        default=32,
        help="Dense & Shared MLP lut5_sel group size (default: 32)",
    )
    p_silver.add_argument(
        "--max-super-experts",
        type=_parse_super_experts_arg,
        default=4,
        help="Calibration-free Super Experts per MoE layer (0..4, default: 4)",
    )
    p_silver.add_argument(
        "--pack-embed-bitmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-pack embed_tokens into 0-ULP bitmap_bf16 on disk (default: on)",
    )
    p_silver.add_argument(
        "--skip-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep multimodal vision/audio towers in native BF16 (default: on)",
    )
    p_silver.add_argument(
        "--skip-patterns",
        default="router",
        help="Comma-separated skip patterns kept in native BF16 (default: router)",
    )
    p_silver.add_argument(
        "--min-dim", type=_parse_positive_int_arg, default=16, help="Min dim for 2D linear weights"
    )
    p_silver.add_argument(
        "--max-shard-size-gb",
        type=_parse_nonneg_finite_float_arg,
        default=5.0,
        help="Split output weights into multi-shard safetensors + index.json above this size in GB "
        "(default: 5.0; 0 disables sharding)",
    )
    p_silver.add_argument(
        "--device",
        default="auto",
        help="Packing device: 'auto' (streaming CUDA if available, else CPU), 'cpu', or 'cuda[:i]'",
    )

    p_ple = sub.add_parser(
        "upgrade-ple-fp8",
        help=(
            "Incrementally upgrade an existing packed checkpoint's BF16 Host PLE N-gram shards "
            "to Diamond FP8 E4M3 + weight_scale while reusing GPU shards byte-for-byte"
        ),
    )
    p_ple.add_argument("input_path", help="Path to existing packed checkpoint directory")
    p_ple.add_argument(
        "--output-dir", required=True, help="Output directory for upgraded checkpoint"
    )
    p_ple.add_argument(
        "--max-shard-size-gb",
        type=_parse_nonneg_finite_float_arg,
        default=5.0,
        help="Maximum safetensors shard size in GB for newly written PLE shards (default: 5.0)",
    )
    p_ple.add_argument(
        "--device",
        default="auto",
        help="Quantization device: 'auto' (CUDA if available, else CPU), 'cpu', or 'cuda[:i]'",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_cli_args(args)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        if args.command == "simulate":
            out = _cmd_simulate(args)
        elif args.command == "inspect":
            out = _cmd_inspect(args)
        elif args.command == "moe-budget":
            out = _cmd_moe_budget(args)
        elif args.command == "pack":
            out = _cmd_pack(args)
        elif args.command == "pack-gold":
            out = _cmd_pack_gold(args)
        elif args.command == "pack-silver":
            out = _cmd_pack_silver(args)
        elif args.command == "upgrade-ple-fp8":
            out = _cmd_upgrade_ple_fp8(args)
        else:
            parser.error(f"unknown command: {args.command}")
            return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if os.environ.get("BITLOOM_DEBUG", "").strip().lower() in ("1", "true", "yes"):
            raise
        print(f"[bitloom] Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
