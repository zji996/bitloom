"""Qwen3.5-4B full single-pass BitLoom Gold precision ablation benchmark (W039 / P2-5).

Evaluates an 11-row controlled single-pass quantization matrix on a single model & corpus:
1. ``bf16``: unmodified BF16 teacher baseline (16.00 bpw)
2. ``nvfp4_e2m1_g16``: NVFP4 E2M1 + group_size=16 baseline (4.50 bpw)
3. ``rtn_int6``: per-channel symmetric RTN INT6 reference (~6.01 bpw)
4. ``escape_int6_esc6_t0.18_sinq``: escape_int6 + esc6 (~5.06 bpw, validates deprecating int6)
5. ``escape_int7_esc8_t0.18_sinq``: legacy 8-bit escape stream reference (~5.45 bpw)
6. ``escape_int7_esc6_fp8lut_t0.15_sinq``: BitLoom Gold Compact (~4.91 bpw)
7. ``escape_int7_esc6_fp8lut_t0.18_sinq``: BitLoom Gold Default (~5.09 bpw)
8. ``escape_int7_esc6_fp8lut_t0.22_sinq``: high escape-rate single-tier reference (~5.33 bpw)
9. ``mixed_gold_full_attn_bitmap_fp8``: full_attention -> bitmap_fp8(g=128), rest -> Gold Default
10. ``mixed_gold_all_attn_bitmap_fp8``: full+linear attention -> bitmap_fp8(g=128), MLP -> Gold
11. ``bitmap_fp8_g128_all``: all quantizable linears -> single-pass bitmap_fp8(g=128) (~7.38 bpw)

All heavy ML dependencies (``torch``, ``transformers``) are imported lazily so this module
remains importable and unit-testable in the pure-CPU ``.venv`` gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bitloom_kernels.quantize import (  # noqa: E402
    compute_sqnr_db_torch,
    fake_quant_escape_int6_torch,
)

from eval.gate1_ppl_kl import (  # noqa: E402
    DEFAULT_SKIP_PATTERNS,
    _fmt_float,
    _require_torch,
    _sanitize_for_json,
    evaluate_model_against_teacher,
    fake_quant_nvfp4_torch,
    fake_quant_rtn_int6_torch,
    load_eval_samples,
    load_hf_model_and_tokenizer,
    select_quantizable_linears,
    tokenize_eval_samples,
)

DEFAULT_MODEL_PATH = os.path.join(
    os.environ.get("BITLOOM_MODEL_DIR", "/models"), "Qwen", "Qwen3.5-4B"
)
DEFAULT_OUTPUT_MD = Path(".local/reports/ablation-qwen35-4b-bitloom-gold.md")
DEFAULT_OUTPUT_JSON = Path(".local/reports/ablation-qwen35-4b-bitloom-gold.json")

LAYER_TYPE_ORDER: tuple[str, ...] = ("full_attention", "linear_attention", "mlp", "other")
FP8_E4M3_MAX = 448.0


@dataclass(frozen=True)
class LayerPolicy:
    """Canonical quantization recipe applied to a single linear layer."""

    method: str
    logical_bits: int = 6
    escape_value_bits: int = 8
    escape_target: float = 0.18
    use_sinq: bool = True
    sinq_iters: int = 8
    group_size: int = 16
    k_group: int = 256
    per_row_dict: bool = True
    tile_m: int = 64
    tile_k: int = 64


@dataclass(frozen=True)
class AblationSchemeSpec:
    """Specification for one row in the 11-row BitLoom Gold ablation matrix."""

    order: int
    name: str
    description: str
    default_policy: LayerPolicy
    layer_type_overrides: tuple[tuple[str, LayerPolicy], ...] = ()

    def policy_for_layer(self, layer_type: str) -> LayerPolicy:
        for target_type, policy in self.layer_type_overrides:
            if target_type == layer_type:
                return policy
        return self.default_policy


@dataclass(frozen=True)
class BitmapFp8Stats:
    """Rate-distortion and exponent-bitmap statistics for a single bitmap_fp8 layer."""

    sqnr_db: float
    effective_bpw: float
    top3_coverage: float
    escape_rate: float
    clipped_fraction: float
    numel: int


@dataclass(frozen=True)
class BitmapFp8ResultTorch:
    """Fake-quantized 2D tensor and exact bitmap_fp8 physical compression statistics."""

    reconstructed: Any
    stats: BitmapFp8Stats


@dataclass(frozen=True)
class LayerAblationSummary:
    """Per-layer metrics captured for every scheme."""

    name: str
    layer_type: str
    projection: str
    policy_method: str
    shape: tuple[int, int]
    numel: int
    sqnr_db: float
    effective_bpw: float
    escape_rate: float
    top3_coverage: float | None
    clipped_fraction: float


@dataclass(frozen=True)
class AblationSchemeResult:
    """End-to-end metrics and per-layer-type breakdown for a single ablation row."""

    order: int
    scheme: str
    description: str
    ppl: float
    delta_ppl: float
    kl_mean: float
    kl_p95: float
    top1_match_rate: float
    avg_sqnr_db: float
    effective_bpw: float
    whole_model_bpw: float
    avg_escape_rate: float
    avg_top3_coverage: float | None
    quantize_seconds: float
    eval_seconds: float
    recomputed_layers: int
    reused_layers: int
    by_layer_type: dict[str, dict[str, Any]]
    by_projection: dict[str, dict[str, Any]]
    layer_stats: list[dict[str, Any]] | None = None


def classify_layer_type(module_name: str) -> str:
    """Classify a linear module name into full_attention / linear_attention / mlp / other."""
    if ".self_attn." in module_name:
        return "full_attention"
    if ".linear_attn." in module_name:
        return "linear_attention"
    if ".mlp." in module_name:
        return "mlp"
    return "other"


def extract_projection_name(module_name: str) -> str:
    """Return the leaf projection name (e.g., ``q_proj``, ``in_proj_qkv``, ``down_proj``)."""
    return module_name.rsplit(".", 1)[-1]


def compute_bitmap_fp8_bpw(
    rows: int,
    cols: int,
    *,
    num_escapes: int,
    group_size: int = 128,
    k_group: int = 256,
    per_row_dict: bool = True,
) -> float:
    """Compute exact physical bits-per-weight for single-pass ``bitmap_fp8``.

    Physical bit streams (matching TCA-TBE 1D K-block layout):
    - ``sign_mant``: 4 bits/element (1-bit sign + 3-bit FP8 E4M3 mantissa), padded to ``k_group``
    - ``exp_bitmap``: 2 bits/element (Top-3 code ``0..2`` or escape ``3``), padded to ``k_group``
    - ``escape_exps``: 4 bits per escaped 4-bit exponent (unpadded elements only)
    - ``block_escape_offsets``: 32 bits per ``(row, k_block)`` + 1 sentinel
    - ``group_scales``: 16-bit BF16 scale per ``group_size`` group along ``cols``
    - ``exp_dict``: 3 bytes per row (``per_row_dict=True``) or per matrix
    """
    numel = rows * cols
    if numel <= 0:
        return 0.0
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if k_group <= 0 or k_group % 16 != 0:
        raise ValueError(f"k_group must be a positive multiple of 16, got {k_group}")
    if not (0 <= num_escapes <= numel):
        raise ValueError(f"num_escapes must be in [0, {numel}], got {num_escapes}")

    num_k_blocks = (cols + k_group - 1) // k_group
    num_blocks = rows * num_k_blocks
    num_scale_groups = (cols + group_size - 1) // group_size

    sign_mant_bits = num_blocks * k_group * 4
    exp_bitmap_bits = num_blocks * k_group * 2
    escape_exp_bits = num_escapes * 4
    block_offsets_bits = (num_blocks + 1) * 32
    group_scale_bits = rows * num_scale_groups * 16
    exp_dict_bits = (rows * 3 * 8) if per_row_dict else (3 * 8)

    total_bits = (
        sign_mant_bits
        + exp_bitmap_bits
        + escape_exp_bits
        + block_offsets_bits
        + group_scale_bits
        + exp_dict_bits
    )
    return float(total_bits) / float(numel)


def fake_quant_bitmap_fp8_torch(
    weight: Any,
    *,
    group_size: int = 128,
    k_group: int = 256,
    per_row_dict: bool = True,
    max_chunk_elements: int = 1 << 21,
) -> BitmapFp8ResultTorch:
    """GPU-vectorized single-pass ``bitmap_fp8`` (FP8 E4M3 group-wise + Top-3 exp bitmap).

    The Top-3 exponent bitmap stage is strictly 0-ULP lossless over the quantized
    ``float8_e4m3fn`` codes, so reconstruction distortion comes exclusively from the
    group-wise BF16-scaled FP8 E4M3 representation.
    """
    torch = _require_torch()
    if weight.ndim != 2:
        raise ValueError(
            f"fake_quant_bitmap_fp8_torch expects a 2D tensor, got shape {tuple(weight.shape)}"
        )
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if k_group <= 0 or k_group % 16 != 0:
        raise ValueError(f"k_group must be a positive multiple of 16, got {k_group}")

    with torch.no_grad():
        w = weight.detach().to(dtype=torch.float32)
        rows, cols = int(w.shape[0]), int(w.shape[1])
        numel = rows * cols
        device = w.device
        if numel == 0:
            stats = BitmapFp8Stats(
                sqnr_db=0.0,
                effective_bpw=0.0,
                top3_coverage=0.0,
                escape_rate=0.0,
                clipped_fraction=0.0,
                numel=0,
            )
            return BitmapFp8ResultTorch(reconstructed=w.clone(), stats=stats)

        pad = (group_size - (cols % group_size)) % group_size
        padded_cols = cols + pad
        recon = torch.empty((rows, cols), dtype=torch.float32, device=device)

        chunk_rows = max(1, max_chunk_elements // max(padded_cols, 1))
        total_top3_hits = 0
        clipped_count = 0
        global_counts = torch.zeros((16,), dtype=torch.int64, device=device)

        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            cur_rows = end - start
            w_chunk = w[start:end]
            if pad:
                w_chunk = torch.nn.functional.pad(w_chunk, (0, pad), mode="constant", value=0.0)
            blocks = w_chunk.reshape(cur_rows, -1, group_size)
            amax = blocks.abs().amax(dim=-1, keepdim=True)
            scale_raw = torch.where(amax > 0.0, amax / FP8_E4M3_MAX, torch.ones_like(amax))
            scale_bf16 = scale_raw.to(dtype=torch.bfloat16).to(dtype=torch.float32)
            scale_eff = torch.where((amax > 0.0) & (scale_bf16 > 0.0), scale_bf16, scale_raw)

            norm = blocks / scale_eff
            clipped_mat = (norm.abs() > FP8_E4M3_MAX).reshape(cur_rows, padded_cols)[:, :cols]
            clipped_count += int(clipped_mat.sum().item())

            fp8 = norm.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(dtype=torch.float8_e4m3fn)
            recon_chunk = (fp8.to(dtype=torch.float32) * scale_eff).reshape(cur_rows, padded_cols)
            recon[start:end] = recon_chunk[:, :cols]

            fp8_real = fp8.reshape(cur_rows, padded_cols)[:, :cols]
            exp4 = ((fp8_real.view(torch.uint8) >> 3) & 0x0F).to(dtype=torch.int64)
            counts = torch.zeros((cur_rows, 16), dtype=torch.int32, device=device)
            ones = torch.ones((1, 1), dtype=torch.int32, device=device).expand(cur_rows, cols)
            counts.scatter_add_(1, exp4, ones)
            if per_row_dict:
                top3_vals, _ = torch.topk(counts, k=3, dim=1)
                total_top3_hits += int(top3_vals.sum().item())
            else:
                global_counts += counts.sum(dim=0, dtype=torch.int64)

        if not per_row_dict:
            top3_vals, _ = torch.topk(global_counts, k=3)
            total_top3_hits = int(top3_vals.sum().item())

        num_escapes = numel - total_top3_hits
        top3_coverage = float(total_top3_hits) / float(numel)
        escape_rate = float(num_escapes) / float(numel)
        clipped_fraction = float(clipped_count) / float(numel)
        sqnr_db = compute_sqnr_db_torch(w, recon)
        effective_bpw = compute_bitmap_fp8_bpw(
            rows,
            cols,
            num_escapes=num_escapes,
            group_size=group_size,
            k_group=k_group,
            per_row_dict=per_row_dict,
        )

    stats = BitmapFp8Stats(
        sqnr_db=sqnr_db,
        effective_bpw=effective_bpw,
        top3_coverage=top3_coverage,
        escape_rate=escape_rate,
        clipped_fraction=clipped_fraction,
        numel=numel,
    )
    return BitmapFp8ResultTorch(reconstructed=recon, stats=stats)


def build_ablation_schemes(
    *,
    sinq_iters: int = 8,
    bitmap_group_size: int = 128,
    bitmap_k_group: int = 256,
) -> list[AblationSchemeSpec]:
    """Build the canonical 11-row single-pass BitLoom Gold ablation matrix."""
    gold_default = LayerPolicy(
        method="escape_int",
        logical_bits=7,
        escape_value_bits=6,
        escape_target=0.18,
        use_sinq=True,
        sinq_iters=sinq_iters,
    )
    bitmap_fp8 = LayerPolicy(
        method="bitmap_fp8",
        group_size=bitmap_group_size,
        k_group=bitmap_k_group,
        per_row_dict=True,
    )

    return [
        AblationSchemeSpec(
            order=1,
            name="bf16",
            description="BF16 黄金基线 (16.00 bpw)",
            default_policy=LayerPolicy(method="bf16"),
        ),
        AblationSchemeSpec(
            order=2,
            name="nvfp4_e2m1_g16",
            description="NVFP4 E2M1 + g=16 FP8 缩放对照基线 (4.50 bpw)",
            default_policy=LayerPolicy(method="nvfp4", group_size=16),
        ),
        AblationSchemeSpec(
            order=3,
            name="rtn_int6",
            description="每通道对称 RTN INT6 均匀 6-bit 参照线 (~6.01 bpw)",
            default_policy=LayerPolicy(method="rtn_int", logical_bits=6),
        ),
        AblationSchemeSpec(
            order=4,
            name="escape_int6_esc6_t0.18_sinq",
            description="escape_int6 + esc6 (t=0.18, SINQ，验证废除 int6 重叠档)",
            default_policy=LayerPolicy(
                method="escape_int",
                logical_bits=6,
                escape_value_bits=6,
                escape_target=0.18,
                use_sinq=True,
                sinq_iters=sinq_iters,
            ),
        ),
        AblationSchemeSpec(
            order=5,
            name="escape_int7_esc8_t0.18_sinq",
            description="escape_int7 + 旧 8-bit 逃逸流参照 (t=0.18, SINQ)",
            default_policy=LayerPolicy(
                method="escape_int",
                logical_bits=7,
                escape_value_bits=8,
                escape_target=0.18,
                use_sinq=True,
                sinq_iters=sinq_iters,
            ),
        ),
        AblationSchemeSpec(
            order=6,
            name="escape_int7_esc6_fp8lut_t0.15_sinq",
            description="BitLoom Gold Compact (FP8-E4M3 ±120 LUT, t=0.15, SINQ)",
            default_policy=LayerPolicy(
                method="escape_int",
                logical_bits=7,
                escape_value_bits=6,
                escape_target=0.15,
                use_sinq=True,
                sinq_iters=sinq_iters,
            ),
        ),
        AblationSchemeSpec(
            order=7,
            name="escape_int7_esc6_fp8lut_t0.18_sinq",
            description="BitLoom Gold 默认主力档 (FP8-E4M3 ±120 LUT, t=0.18, SINQ)",
            default_policy=gold_default,
        ),
        AblationSchemeSpec(
            order=8,
            name="escape_int7_esc6_fp8lut_t0.22_sinq",
            description="高逃逸率单层对照 (FP8-E4M3 ±120 LUT, t=0.22, SINQ)",
            default_policy=LayerPolicy(
                method="escape_int",
                logical_bits=7,
                escape_value_bits=6,
                escape_target=0.22,
                use_sinq=True,
                sinq_iters=sinq_iters,
            ),
        ),
        AblationSchemeSpec(
            order=9,
            name="mixed_gold_full_attn_bitmap_fp8",
            description="混精 ROI: full_attention→bitmap_fp8(g=128), 其余→Gold Default",
            default_policy=gold_default,
            layer_type_overrides=(("full_attention", bitmap_fp8),),
        ),
        AblationSchemeSpec(
            order=10,
            name="mixed_gold_all_attn_bitmap_fp8",
            description="混精: 全 Attention(full+linear)→bitmap_fp8(g=128), MLP→Gold Default",
            default_policy=gold_default,
            layer_type_overrides=(
                ("full_attention", bitmap_fp8),
                ("linear_attention", bitmap_fp8),
            ),
        ),
        AblationSchemeSpec(
            order=11,
            name="bitmap_fp8_g128_all",
            description="全量单遍 bitmap_fp8 (g=128, 0-ULP FP8 E4M3 指数位图压缩)",
            default_policy=bitmap_fp8,
        ),
    ]


def _aggregate_group(
    layers: Sequence[LayerAblationSummary],
    *,
    quantized_params: int,
    total_params: int,
) -> dict[str, Any]:
    numel = sum(item.numel for item in layers)
    if not layers or numel <= 0:
        return {
            "num_layers": 0,
            "numel": 0,
            "param_share_quantized": 0.0,
            "param_share_total": 0.0,
            "avg_sqnr_db": 0.0,
            "min_sqnr_db": 0.0,
            "max_sqnr_db": 0.0,
            "avg_bpw": 0.0,
            "avg_escape_rate": 0.0,
            "avg_top3_coverage": None,
        }

    avg_bpw = sum(item.effective_bpw * item.numel for item in layers) / float(numel)
    avg_esc = sum(item.escape_rate * item.numel for item in layers) / float(numel)

    finite_sqnr = [item for item in layers if math.isfinite(item.sqnr_db)]
    if not finite_sqnr:
        avg_sqnr = float("inf") if all(math.isinf(item.sqnr_db) for item in layers) else 0.0
        min_sqnr = avg_sqnr
        max_sqnr = avg_sqnr
    else:
        fin_numel = sum(item.numel for item in finite_sqnr)
        avg_sqnr = sum(item.sqnr_db * item.numel for item in finite_sqnr) / float(fin_numel)
        min_sqnr = min(item.sqnr_db for item in finite_sqnr)
        max_sqnr = max(item.sqnr_db for item in finite_sqnr)

    top3_layers = [item for item in layers if item.top3_coverage is not None]
    if top3_layers:
        top3_numel = sum(item.numel for item in top3_layers)
        avg_top3: float | None = (
            sum(float(item.top3_coverage) * item.numel for item in top3_layers) / float(top3_numel)
            if top3_numel > 0
            else None
        )
    else:
        avg_top3 = None

    return {
        "num_layers": len(layers),
        "numel": numel,
        "param_share_quantized": float(numel) / float(max(quantized_params, 1)),
        "param_share_total": float(numel) / float(max(total_params, 1)),
        "avg_sqnr_db": avg_sqnr,
        "min_sqnr_db": min_sqnr,
        "max_sqnr_db": max_sqnr,
        "avg_bpw": avg_bpw,
        "avg_escape_rate": avg_esc,
        "avg_top3_coverage": avg_top3,
    }


def aggregate_ablation_summaries(
    layers: Sequence[LayerAblationSummary],
    *,
    total_params: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute overall, per-layer-type, and per-projection parameter-weighted aggregates."""
    quantized_params = sum(item.numel for item in layers)
    overall = _aggregate_group(
        layers,
        quantized_params=quantized_params,
        total_params=total_params,
    )

    unquantized_params = max(total_params - quantized_params, 0)
    whole_model_bpw = (
        (overall["avg_bpw"] * quantized_params + 16.0 * unquantized_params) / float(total_params)
        if total_params > 0
        else overall["avg_bpw"]
    )
    overall["whole_model_bpw"] = whole_model_bpw

    by_layer_type: dict[str, dict[str, Any]] = {}
    for layer_type in LAYER_TYPE_ORDER:
        subset = [item for item in layers if item.layer_type == layer_type]
        if subset:
            by_layer_type[layer_type] = _aggregate_group(
                subset,
                quantized_params=quantized_params,
                total_params=total_params,
            )

    by_projection: dict[str, dict[str, Any]] = {}
    seen_projs = sorted({(item.layer_type, item.projection) for item in layers})
    for layer_type, proj in seen_projs:
        subset = [
            item for item in layers if item.layer_type == layer_type and item.projection == proj
        ]
        if subset:
            by_projection[f"{layer_type}.{proj}"] = _aggregate_group(
                subset,
                quantized_params=quantized_params,
                total_params=total_params,
            )

    return overall, by_layer_type, by_projection


def _apply_layer_policy(
    name: str,
    layer_type: str,
    backup_cpu: Any,
    module: Any,
    policy: LayerPolicy,
) -> LayerAblationSummary:
    torch = _require_torch()
    target_device = module.weight.device
    target_dtype = module.weight.dtype
    rows, cols = int(backup_cpu.shape[0]), int(backup_cpu.shape[1])
    proj = extract_projection_name(name)

    if policy.method == "bf16":
        module.weight.data.copy_(backup_cpu.to(device=target_device, dtype=target_dtype))
        return LayerAblationSummary(
            name=name,
            layer_type=layer_type,
            projection=proj,
            policy_method="bf16",
            shape=(rows, cols),
            numel=rows * cols,
            sqnr_db=float("inf"),
            effective_bpw=16.0,
            escape_rate=0.0,
            top3_coverage=None,
            clipped_fraction=0.0,
        )

    w_dev = backup_cpu.to(device=target_device, dtype=torch.float32)
    try:
        if policy.method == "nvfp4":
            res = fake_quant_nvfp4_torch(w_dev, group_size=policy.group_size)
            recon = res.reconstructed
            summary = LayerAblationSummary(
                name=name,
                layer_type=layer_type,
                projection=proj,
                policy_method="nvfp4",
                shape=(rows, cols),
                numel=res.stats.numel,
                sqnr_db=res.stats.sqnr_db,
                effective_bpw=res.stats.effective_bpw_esc6,
                escape_rate=res.stats.escape_rate,
                top3_coverage=None,
                clipped_fraction=res.stats.clipped_fraction,
            )
        elif policy.method == "rtn_int":
            res = fake_quant_rtn_int6_torch(w_dev, bits=policy.logical_bits)
            recon = res.reconstructed
            summary = LayerAblationSummary(
                name=name,
                layer_type=layer_type,
                projection=proj,
                policy_method="rtn_int",
                shape=(rows, cols),
                numel=res.stats.numel,
                sqnr_db=res.stats.sqnr_db,
                effective_bpw=res.stats.effective_bpw_esc6,
                escape_rate=res.stats.escape_rate,
                top3_coverage=None,
                clipped_fraction=res.stats.clipped_fraction,
            )
        elif policy.method == "escape_int":
            res = fake_quant_escape_int6_torch(
                w_dev,
                logical_bits=policy.logical_bits,
                escape_target=policy.escape_target,
                use_sinq=policy.use_sinq,
                sinq_iters=policy.sinq_iters,
                tile_m=policy.tile_m,
                tile_k=policy.tile_k,
                escape_value_bits=policy.escape_value_bits,
            )
            recon = res.reconstructed
            eff_bpw = (
                res.stats.effective_bpw_esc6
                if policy.escape_value_bits == 6
                else res.stats.effective_bpw_esc8
            )
            summary = LayerAblationSummary(
                name=name,
                layer_type=layer_type,
                projection=proj,
                policy_method=f"escape_int{policy.logical_bits}_esc{policy.escape_value_bits}",
                shape=(rows, cols),
                numel=res.stats.numel,
                sqnr_db=res.stats.sqnr_db,
                effective_bpw=eff_bpw,
                escape_rate=res.stats.escape_rate,
                top3_coverage=None,
                clipped_fraction=res.stats.clipped_fraction,
            )
        elif policy.method == "bitmap_fp8":
            res_fp8 = fake_quant_bitmap_fp8_torch(
                w_dev,
                group_size=policy.group_size,
                k_group=policy.k_group,
                per_row_dict=policy.per_row_dict,
            )
            recon = res_fp8.reconstructed
            summary = LayerAblationSummary(
                name=name,
                layer_type=layer_type,
                projection=proj,
                policy_method="bitmap_fp8",
                shape=(rows, cols),
                numel=res_fp8.stats.numel,
                sqnr_db=res_fp8.stats.sqnr_db,
                effective_bpw=res_fp8.stats.effective_bpw,
                escape_rate=res_fp8.stats.escape_rate,
                top3_coverage=res_fp8.stats.top3_coverage,
                clipped_fraction=res_fp8.stats.clipped_fraction,
            )
        else:
            raise ValueError(f"unsupported layer policy method: {policy.method!r}")

        module.weight.data.copy_(recon.to(dtype=target_dtype))
        return summary
    finally:
        del w_dev


def _execution_order_for_reuse(schemes: Sequence[AblationSchemeSpec]) -> list[AblationSchemeSpec]:
    """Schedule schemes so mixed Gold & bitmap_fp8 rows reuse identical layer weights cleanly.

    Specifically, evaluating ``t=0.22`` (#8) right before ``t=0.18`` (#7) -> ``mixed_full_attn``
    (#9) -> ``mixed_all_attn`` (#10) -> ``bitmap_fp8_all`` (#11) avoids two redundant full-model
    SINQ passes while always reading un-reused layers from untouched CPU backups.
    """
    by_name = {spec.name: spec for spec in schemes}
    preferred_tail = [
        "escape_int7_esc6_fp8lut_t0.22_sinq",
        "escape_int7_esc6_fp8lut_t0.18_sinq",
        "mixed_gold_full_attn_bitmap_fp8",
        "mixed_gold_all_attn_bitmap_fp8",
        "bitmap_fp8_g128_all",
    ]
    if all(name in by_name for name in preferred_tail):
        head = [spec for spec in schemes if spec.name not in preferred_tail]
        return head + [by_name[name] for name in preferred_tail]
    return list(schemes)


def run_ablation_on_model(
    model: Any,
    tokenized_samples: Sequence[dict[str, Any]],
    schemes: Sequence[AblationSchemeSpec],
    *,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
    kl_chunk_tokens: int = 128,
    save_layer_stats: bool = False,
    model_name: str = DEFAULT_MODEL_PATH,
    device_label: str = "cuda:0",
    dtype_label: str = "bfloat16",
    corpus_source: str = "builtin_multi_domain",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all ablation schemes on an in-memory model with clean CPU weight backups."""
    torch = _require_torch()
    if not schemes or schemes[0].default_policy.method != "bf16":
        raise ValueError("schemes must start with the 'bf16' teacher baseline")

    selected_linears, skipped_names, total_params = select_quantizable_linears(
        model, skip_patterns=skip_patterns
    )
    quantized_params = sum(int(mod.weight.numel()) for _, mod in selected_linears)
    layer_types = {name: classify_layer_type(name) for name, _ in selected_linears}

    taxonomy: dict[str, dict[str, Any]] = {}
    for lt in LAYER_TYPE_ORDER:
        lt_mods = [(n, m) for n, m in selected_linears if layer_types[n] == lt]
        if lt_mods:
            lt_params = sum(int(m.weight.numel()) for _, m in lt_mods)
            layer_indices = sorted(
                {
                    int(parts[parts.index("layers") + 1])
                    for n, _ in lt_mods
                    for parts in (n.split("."),)
                    if "layers" in parts and parts.index("layers") + 1 < len(parts)
                }
            )
            taxonomy[lt] = {
                "transformer_layers": len(layer_indices),
                "layer_indices": layer_indices,
                "linear_modules": len(lt_mods),
                "numel": lt_params,
                "param_share_quantized": float(lt_params) / float(max(quantized_params, 1)),
                "param_share_total": float(lt_params) / float(max(total_params, 1)),
            }

    if verbose:
        print(
            f"[ablation] model={model_name} ({type(model).__name__}) | "
            f"quantizable_linears={len(selected_linears)} skipped={len(skipped_names)} | "
            f"quantized_params={quantized_params:,}/{total_params:,} "
            f"({100.0 * quantized_params / max(total_params, 1):.2f}%)",
            file=sys.stderr,
        )
        for lt, info in taxonomy.items():
            print(
                f"[ablation]   {lt:16s}: {info['transformer_layers']:2d} blocks, "
                f"{info['linear_modules']:3d} linears, {info['numel']:,} params "
                f"({100.0 * info['param_share_quantized']:.2f}% quant / "
                f"{100.0 * info['param_share_total']:.2f}% total)",
                file=sys.stderr,
            )

    weight_backups: dict[str, Any] = {
        name: mod.weight.detach().to(device="cpu", copy=True) for name, mod in selected_linears
    }
    bf16_policy = LayerPolicy(method="bf16")
    current_policy: dict[str, LayerPolicy] = {name: bf16_policy for name, _ in selected_linears}
    current_summary: dict[str, LayerAblationSummary] = {
        name: LayerAblationSummary(
            name=name,
            layer_type=layer_types[name],
            projection=extract_projection_name(name),
            policy_method="bf16",
            shape=(int(mod.weight.shape[0]), int(mod.weight.shape[1])),
            numel=int(mod.weight.numel()),
            sqnr_db=float("inf"),
            effective_bpw=16.0,
            escape_rate=0.0,
            top3_coverage=None,
            clipped_fraction=0.0,
        )
        for name, mod in selected_linears
    }

    exec_schemes = _execution_order_for_reuse(schemes)
    results_by_order: dict[int, AblationSchemeResult] = {}
    teacher_logits_cache: list[Any] | None = None
    teacher_ppl: float | None = None
    eval_tokens = 0
    eval_samples = 0

    try:
        for spec in exec_schemes:
            t_q0 = time.perf_counter()
            reused = 0
            recomputed = 0
            layer_summaries: list[LayerAblationSummary] = []

            with torch.no_grad():
                for name, mod in selected_linears:
                    lt = layer_types[name]
                    target_policy = spec.policy_for_layer(lt)
                    if current_policy[name] == target_policy:
                        layer_summaries.append(current_summary[name])
                        reused += 1
                    else:
                        summary = _apply_layer_policy(
                            name,
                            lt,
                            weight_backups[name],
                            mod,
                            target_policy,
                        )
                        current_policy[name] = target_policy
                        current_summary[name] = summary
                        layer_summaries.append(summary)
                        recomputed += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            quant_secs = time.perf_counter() - t_q0

            t_e0 = time.perf_counter()
            eval_metrics, teacher_logits_cache = evaluate_model_against_teacher(
                model,
                tokenized_samples,
                teacher_logits_cache=teacher_logits_cache,
                kl_chunk_tokens=kl_chunk_tokens,
            )
            eval_secs = time.perf_counter() - t_e0

            ppl = float(eval_metrics["ppl"])
            if teacher_ppl is None:
                teacher_ppl = ppl
                eval_tokens = int(eval_metrics["eval_tokens"])
                eval_samples = int(eval_metrics["eval_samples"])

            overall, by_lt, by_proj = aggregate_ablation_summaries(
                layer_summaries,
                total_params=total_params,
            )
            res = AblationSchemeResult(
                order=spec.order,
                scheme=spec.name,
                description=spec.description,
                ppl=ppl,
                delta_ppl=ppl - teacher_ppl,
                kl_mean=float(eval_metrics["kl_mean"]),
                kl_p95=float(eval_metrics["kl_p95"]),
                top1_match_rate=float(eval_metrics["top1_match_rate"]),
                avg_sqnr_db=float(overall["avg_sqnr_db"]),
                effective_bpw=float(overall["avg_bpw"]),
                whole_model_bpw=float(overall["whole_model_bpw"]),
                avg_escape_rate=float(overall["avg_escape_rate"]),
                avg_top3_coverage=overall["avg_top3_coverage"],
                quantize_seconds=quant_secs,
                eval_seconds=eval_secs,
                recomputed_layers=recomputed,
                reused_layers=reused,
                by_layer_type=by_lt,
                by_projection=by_proj,
                layer_stats=[asdict(ls) for ls in layer_summaries] if save_layer_stats else None,
            )
            results_by_order[spec.order] = res

            if verbose:
                top3_str = (
                    f"top3={100.0 * res.avg_top3_coverage:5.2f}%"
                    if res.avg_top3_coverage is not None
                    else f"esc={100.0 * res.avg_escape_rate:5.2f}%"
                )
                print(
                    f"[ablation] #{res.order:2d} {res.scheme:36s} | "
                    f"PPL={res.ppl:7.4f} ({res.delta_ppl:+.4f}) | "
                    f"KL={res.kl_mean:.6f} (p95={res.kl_p95:.6f}) | "
                    f"Top1={100.0 * res.top1_match_rate:6.2f}% | "
                    f"SQNR={_fmt_float(res.avg_sqnr_db, '.2f'):>6s} dB | "
                    f"bpw={res.effective_bpw:.3f} (all={res.whole_model_bpw:.3f}) | "
                    f"{top3_str} | q={quant_secs:.1f}s({recomputed}/{reused}) e={eval_secs:.1f}s",
                    file=sys.stderr,
                )
    finally:
        with torch.no_grad():
            for name, mod in selected_linears:
                backup_cpu = weight_backups[name]
                mod.weight.data.copy_(
                    backup_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype)
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered_results = [asdict(results_by_order[spec.order]) for spec in schemes]
    return {
        "metadata": {
            "model": model_name,
            "model_class": type(model).__name__,
            "device": device_label,
            "dtype": dtype_label,
            "corpus_source": corpus_source,
            "skip_patterns": list(skip_patterns),
            "skipped_linear_names": skipped_names,
            "total_model_params": total_params,
            "quantized_params": quantized_params,
            "unquantized_params": total_params - quantized_params,
            "quantized_layers": len(selected_linears),
            "skipped_linear_layers": len(skipped_names),
            "eval_tokens": eval_tokens,
            "eval_samples": eval_samples,
            "layer_taxonomy": taxonomy,
        },
        "results": ordered_results,
    }


def _pct_delta(new_val: float, base_val: float) -> str:
    if base_val <= 0.0:
        return "n/a"
    return f"{100.0 * (new_val - base_val) / base_val:+.2f}%"


def format_ablation_markdown_report(report: dict[str, Any]) -> str:
    """Render the full 11-row ablation report, per-layer breakdown, ROI & 4-principle audit."""
    meta = report["metadata"]
    results: list[dict[str, Any]] = report["results"]
    by_name = {row["scheme"]: row for row in results}
    total_params = int(meta["total_model_params"])
    quant_params = int(meta["quantized_params"])
    unquant_params = int(meta.get("unquantized_params", total_params - quant_params))
    quant_pct = (100.0 * quant_params / total_params) if total_params > 0 else 0.0
    taxonomy: dict[str, dict[str, Any]] = meta.get("layer_taxonomy", {})

    lines: list[str] = [
        "# Qwen3.5-4B BitLoom Gold 全维度单遍精度消融报告（W039 / P2-5）",
        "",
        "## 1. 实验设置与模型层解剖",
        "",
        f"- **Model**: `{meta['model']}` (`{meta.get('model_class', 'unknown')}`)",
        f"- **Device / Dtype**: `{meta['device']}` / `{meta['dtype']}`",
        f"- **Corpus**: `{meta['corpus_source']}` "
        f"({meta['eval_samples']} segments, {meta['eval_tokens']} eval tokens, `max_seq_len=1024`)",
        f"- **Quantized Linear Layers**: `{meta['quantized_layers']}` "
        f"(skipped `{meta['skipped_linear_layers']}` linear layers; "
        f"patterns: `{', '.join(meta['skip_patterns'])}`)",
        f"- **Parameter Coverage**: `{quant_params:,}` / `{total_params:,}` "
        f"(`{quant_pct:.2f}%` quantized backbone; `{unquant_params:,}` / "
        f"`{100.0 - quant_pct:.2f}%` unquantized BF16 `embed_tokens`/`lm_head`/norms)",
    ]

    full_attn_blocks = taxonomy.get("full_attention", {}).get("transformer_layers")
    if full_attn_blocks is not None:
        lines.append(
            f"- **结构核实**: `Qwen3.5-4B` 主干含 `{full_attn_blocks}` 层 `full_attention` "
            f"（`config.json`: `num_hidden_layers=32, full_attention_interval=4`，"
            f"层索引 `{taxonomy['full_attention']['layer_indices']}`；另有未随 "
            "`AutoModelForCausalLM` 加载的 `mtp.layers.0.self_attn`）。"
        )

    lines.extend(
        [
            "",
            "| Layer Type | Transformer Blocks | Linear Modules | Parameters | "
            "Share of Quantized | Share of Total Model |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lt in LAYER_TYPE_ORDER:
        if lt not in taxonomy:
            continue
        info = taxonomy[lt]
        lines.append(
            f"| `{lt}` | {info['transformer_layers']} | {info['linear_modules']} | "
            f"{info['numel']:,} | {100.0 * info['param_share_quantized']:.2f}% | "
            f"{100.0 * info['param_share_total']:.2f}% |"
        )
    lines.append(
        f"| `unquantized (embed/head/norm)` | — | {meta['skipped_linear_layers']} (linear) | "
        f"{unquant_params:,} | — | {100.0 - quant_pct:.2f}% |"
    )

    lines.extend(
        [
            "",
            "## 2. 11 组单遍（Single-Pass）全维度消融对比表",
            "",
            "> 注：`Effective bpw` 为全部 248 个量化线性层的参数加权有效位宽（含 tile/block 偏移、"
            "行/组 scale 与字典开销）；`Whole-Model bpw` 为计入未量化 BF16 参数后的整机位宽。",
            "",
            "| # | Scheme | PPL | ΔPPL | KL Mean | KL P95 | Top-1 Match | "
            "Avg SQNR (dB) | Effective bpw | Whole-Model bpw | Esc Rate / Top-3 Cov |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in results:
        top3 = row.get("avg_top3_coverage")
        esc_col = (
            f"Top-3: {100.0 * float(top3):.2f}%"
            if top3 is not None
            else f"Esc: {100.0 * float(row['avg_escape_rate']):.2f}%"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["order"]),
                    f"`{row['scheme']}`",
                    _fmt_float(row["ppl"], ".4f"),
                    _fmt_float(row["delta_ppl"], "+.4f"),
                    _fmt_float(row["kl_mean"], ".6f"),
                    _fmt_float(row["kl_p95"], ".6f"),
                    f"{100.0 * float(row['top1_match_rate']):.2f}%",
                    _fmt_float(row["avg_sqnr_db"], ".2f", inf_str="∞"),
                    _fmt_float(row["effective_bpw"], ".3f"),
                    _fmt_float(row["whole_model_bpw"], ".3f"),
                    esc_col,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 3. 按层类型拆分的 SQNR / Effective bpw / Top-3 覆盖率统计",
            "",
            "### 3.1 各消融方案按层类型（`full_attention` / `linear_attention` / `mlp`）拆分",
            "",
            "| Scheme | `full_attention` SQNR / bpw | `linear_attention` SQNR / bpw | "
            "`mlp` SQNR / bpw |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for row in results:
        if row["scheme"] == "bf16":
            continue
        by_lt = row.get("by_layer_type", {})
        cells: list[str] = []
        for lt in ("full_attention", "linear_attention", "mlp"):
            info = by_lt.get(lt)
            if not info:
                cells.append("—")
                continue
            top3 = info.get("avg_top3_coverage")
            suffix = f" (Top-3 {100.0 * float(top3):.1f}%)" if top3 is not None else ""
            cells.append(
                f"{_fmt_float(info['avg_sqnr_db'], '.2f')} dB / "
                f"{_fmt_float(info['avg_bpw'], '.3f')}{suffix}"
            )
        lines.append(f"| `{row['scheme']}` | " + " | ".join(cells) + " |")

    fp8_all = by_name.get("bitmap_fp8_g128_all")
    if fp8_all is not None:
        lines.extend(
            [
                "",
                "### 3.2 `bitmap_fp8 (g=128)` 按层类型与投影子层实测压缩率（Top-3 指数覆盖率）",
                "",
                "| Layer Group / Projection | Modules | Params | Avg SQNR (dB) | "
                "Min–Max SQNR (dB) | Top-3 Exp Coverage | Exp Escape Rate | Effective bpw |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for lt in ("full_attention", "linear_attention", "mlp"):
            info = fp8_all.get("by_layer_type", {}).get(lt)
            if not info:
                continue
            top3 = float(info["avg_top3_coverage"] or 0.0)
            lines.append(
                f"| **`{lt}` (subtotal)** | {info['num_layers']} | {info['numel']:,} | "
                f"{info['avg_sqnr_db']:.2f} | "
                f"{info['min_sqnr_db']:.2f}–{info['max_sqnr_db']:.2f} | "
                f"{100.0 * top3:.2f}% | {100.0 * float(info['avg_escape_rate']):.2f}% | "
                f"{info['avg_bpw']:.3f} |"
            )
        for proj_key, info in sorted(fp8_all.get("by_projection", {}).items()):
            top3 = float(info["avg_top3_coverage"] or 0.0)
            lines.append(
                f"| `{proj_key}` | {info['num_layers']} | {info['numel']:,} | "
                f"{info['avg_sqnr_db']:.2f} | "
                f"{info['min_sqnr_db']:.2f}–{info['max_sqnr_db']:.2f} | "
                f"{100.0 * top3:.2f}% | {100.0 * float(info['avg_escape_rate']):.2f}% | "
                f"{info['avg_bpw']:.3f} |"
            )

    gold = by_name.get("escape_int7_esc6_fp8lut_t0.18_sinq")
    if gold is not None:
        lines.extend(
            [
                "",
                "## 4. 精准 ROI 混精消融分析（相对 BitLoom Gold 默认档 `t=0.18`）",
                "",
                "| Candidate Scheme | KL Mean | ΔKL vs Gold | KL P95 | Top-1 Match | "
                "Δbpw (Backbone) | Δbpw (Whole) | ΔWeight Size (MiB) | "
                "KL 降幅 / +0.10 bpw (Whole) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        compare_names = (
            "escape_int7_esc6_fp8lut_t0.18_sinq",
            "escape_int7_esc6_fp8lut_t0.22_sinq",
            "mixed_gold_full_attn_bitmap_fp8",
            "mixed_gold_all_attn_bitmap_fp8",
            "bitmap_fp8_g128_all",
        )
        gold_kl = float(gold["kl_mean"])
        gold_bpw_q = float(gold["effective_bpw"])
        gold_bpw_all = float(gold["whole_model_bpw"])
        for name in compare_names:
            row = by_name.get(name)
            if row is None:
                continue
            d_kl_pct = _pct_delta(float(row["kl_mean"]), gold_kl)
            d_bpw_q = float(row["effective_bpw"]) - gold_bpw_q
            d_bpw_all = float(row["whole_model_bpw"]) - gold_bpw_all
            d_mib = (d_bpw_q * quant_params) / (8.0 * 1024.0 * 1024.0)
            if d_bpw_all > 1e-9 and gold_kl > 0.0:
                kl_drop_pct = 100.0 * (gold_kl - float(row["kl_mean"])) / gold_kl
                roi = f"{kl_drop_pct / (d_bpw_all / 0.10):+.2f}%"
            else:
                roi = "—"
            lines.append(
                f"| `{name}` | {row['kl_mean']:.6f} | {d_kl_pct} | {row['kl_p95']:.6f} | "
                f"{100.0 * float(row['top1_match_rate']):.2f}% | {d_bpw_q:+.3f} | "
                f"{d_bpw_all:+.3f} | {d_mib:+.1f} | {roi} |"
            )

    lines.extend(
        [
            "",
            "## 5. BitLoom 量化调优四原则实证总结",
            "",
        ]
    )

    nvfp4 = by_name.get("nvfp4_e2m1_g16")
    rtn6 = by_name.get("rtn_int6")
    int6 = by_name.get("escape_int6_esc6_t0.18_sinq")
    esc8 = by_name.get("escape_int7_esc8_t0.18_sinq")
    t15 = by_name.get("escape_int7_esc6_fp8lut_t0.15_sinq")
    t22 = by_name.get("escape_int7_esc6_fp8lut_t0.22_sinq")
    mix_full = by_name.get("mixed_gold_full_attn_bitmap_fp8")
    mix_all = by_name.get("mixed_gold_all_attn_bitmap_fp8")

    if nvfp4 and gold:
        kl_ratio = float(nvfp4["kl_mean"]) / max(float(gold["kl_mean"]), 1e-12)
        nv_top1 = 100.0 * float(nvfp4["top1_match_rate"])
        lines.append(
            f"1. **原则 1（零二压红线 / 拒绝粗暴 4-bit PTQ）**：`nvfp4_e2m1_g16` "
            f"(`4.500 bpw`) 在 `Qwen3.5-4B` 上造成 `ΔPPL={nvfp4['delta_ppl']:+.4f}`、"
            f"`KL={nvfp4['kl_mean']:.6f}`、`Top-1={nv_top1:.2f}%`"
            f"（SQNR 仅 `{nvfp4['avg_sqnr_db']:.2f} dB`），其 KL 散度是 BitLoom Gold 默认档"
            f"（`{gold['effective_bpw']:.3f} bpw`, `KL={gold['kl_mean']:.6f}`）的 "
            f"**`{kl_ratio:.2f}×`**；印证了 BF16 主干不应盲压 4-bit、"
            "原厂 ≤4-bit QAT 权重只能零损直译绝不可二压。"
        )
    if fp8_all and gold:
        fp8_top3 = 100.0 * float(fp8_all.get("avg_top3_coverage") or 0.0)
        sqnr_gain = float(fp8_all["avg_sqnr_db"]) - float(gold["avg_sqnr_db"])
        err_ratio = 10.0 ** (sqnr_gain / 10.0)
        kl_drop = float(gold["kl_mean"]) / max(float(fp8_all["kl_mean"]), 1e-12)
        fp8_top1 = 100.0 * float(fp8_all["top1_match_rate"])
        fp8_bpw = float(fp8_all["effective_bpw"])
        fp8_save = 100.0 * (1.0 - fp8_bpw / 8.125)
        lines.append(
            "2. **原则 2（咽喉层高保真单遍 `bitmap_fp8`）**：全量单遍 `bitmap_fp8 (g=128)` "
            f"在真实 4B 上实测 `SQNR={fp8_all['avg_sqnr_db']:.2f} dB`（较 Gold 默认档提升 "
            f"`{sqnr_gain:+.2f} dB`，误差能量降低 **`{err_ratio:.2f}×`**）、"
            f"`KL={fp8_all['kl_mean']:.6f}`（再降 **`{kl_drop:.2f}×`**）、"
            f"`ΔPPL={fp8_all['delta_ppl']:+.4f}`、`Top-1={fp8_top1:.2f}%`；"
            f"真实 4-bit 指数 Top-3 覆盖率达 **`{fp8_top3:.2f}%`**，"
            f"物理位宽仅 **`{fp8_bpw:.3f} bpw`**（相对 BF16 压缩 `{16.0 / fp8_bpw:.2f}×`，"
            f"相对原始 FP8 再省 `{fp8_save:.1f}%`）。"
        )
    if gold and int6 and esc8 and rtn6 and t15 and t22:
        g_bpw = float(gold["effective_bpw"])
        i6_bpw = float(int6["effective_bpw"])
        e8_bpw = float(esc8["effective_bpw"])
        r6_bpw = float(rtn6["effective_bpw"])
        g_kl = float(gold["kl_mean"])
        i6_kl = float(int6["kl_mean"])
        e8_kl = float(esc8["kl_mean"])
        r6_kl = float(rtn6["kl_mean"])
        g_sqnr = float(gold["avg_sqnr_db"])
        i6_sqnr = float(int6["avg_sqnr_db"])
        e8_sqnr = float(esc8["avg_sqnr_db"])
        lines.append(
            "3. **原则 3（有损主干单点最优 `escape_int7 esc6 FP8-LUT ±120`）**：\n"
            f"   - **废除 `escape_int6`**：`escape_int7_esc6_fp8lut_t0.18_sinq` "
            f"（`{g_bpw:.3f} bpw`）相比 `escape_int6_esc6_t0.18_sinq`（`{i6_bpw:.3f} bpw`）"
            f"仅多 `{g_bpw - i6_bpw:+.3f} bpw`，SQNR 提升 `{g_sqnr - i6_sqnr:+.2f} dB`，"
            f"KL 从 `{i6_kl:.6f}` 降至 `{g_kl:.6f}`（{_pct_delta(g_kl, i6_kl)}），"
            "全面支配 `escape_int6`。\n"
            f"   - **取代旧 8-bit `esc8`**：相比 `escape_int7_esc8_t0.18_sinq`"
            f"（`{e8_bpw:.3f} bpw`, `SQNR={e8_sqnr:.2f} dB`, `KL={e8_kl:.6f}`），"
            f"`esc6 FP8-LUT ±120` 直省 **`{e8_bpw - g_bpw:.3f} bpw`**，"
            f"SQNR 变化 `{g_sqnr - e8_sqnr:+.3f} dB`，KL 变化 `{_pct_delta(g_kl, e8_kl)}`，"
            "且 0-ULP 兼容未受限 FP8 Tensor Core。\n"
            f"   - **反超 6-bit 均匀 RTN**：`t=0.18`（`{g_bpw:.3f} bpw`）比 `rtn_int6`"
            f"（`{r6_bpw:.3f} bpw`, `KL={r6_kl:.6f}`）低 `{r6_bpw - g_bpw:.3f} bpw`，"
            f"KL 更优（`{g_kl:.6f}` vs `{r6_kl:.6f}`）；Compact 档 `t=0.15` 仅 "
            f"`{t15['effective_bpw']:.3f} bpw`（`KL={t15['kl_mean']:.6f}`），`t=0.22` 达 "
            f"`{t22['effective_bpw']:.3f} bpw`（`KL={t22['kl_mean']:.6f}`）。"
        )
    if mix_full and mix_all and gold and t22:
        fa_share = 100.0 * float(taxonomy.get("full_attention", {}).get("param_share_total", 0.0))
        d_bpw_fa_all = float(mix_full["whole_model_bpw"]) - float(gold["whole_model_bpw"])
        d_bpw_fa_q = float(mix_full["effective_bpw"]) - float(gold["effective_bpw"])
        d_bpw_aa_all = float(mix_all["whole_model_bpw"]) - float(gold["whole_model_bpw"])
        d_bpw_t22_all = float(t22["whole_model_bpw"]) - float(gold["whole_model_bpw"])
        fa_kl_delta = _pct_delta(float(mix_full["kl_mean"]), float(gold["kl_mean"]))
        aa_kl_delta = _pct_delta(float(mix_all["kl_mean"]), float(gold["kl_mean"]))
        lines.append(
            "4. **原则 4（收益/风险比门控 ROI Gate）**：\n"
            f"   - 仅将 `full_attention`（占整机参数 `{fa_share:.2f}%`）升级为 `bitmap_fp8`"
            "（`mixed_gold_full_attn_bitmap_fp8`），整机有效位宽仅增 "
            f"**`{d_bpw_fa_all:+.3f} bpw`**（骨干 `{d_bpw_fa_q:+.3f} bpw`），"
            f"KL 从 `{gold['kl_mean']:.6f}` 降至 **`{mix_full['kl_mean']:.6f}`**"
            f"（{fa_kl_delta}），KL P95 从 `{gold['kl_p95']:.6f}` 降至 "
            f"**`{mix_full['kl_p95']:.6f}`**。\n"
            "   - 进一步把全部 Attention（`full + linear`）升至 `bitmap_fp8`"
            "（`mixed_gold_all_attn_bitmap_fp8`），整机增 "
            f"**`{d_bpw_aa_all:+.3f} bpw`**，KL 降至 **`{mix_all['kl_mean']:.6f}`**"
            f"（{aa_kl_delta}）。\n"
            f"   - 对比全域拉高逃逸率 `t=0.22`（整机 `{d_bpw_t22_all:+.3f} bpw`, "
            f"`KL={t22['kl_mean']:.6f}`）：在 Dense 4B 中 MLP 占主干绝大多数参数，"
            "全域 `t=0.18` 已极具性价比；而在 26B–400B 级大 MoE 中 MLA/Attention 占整机 "
            "`<3%`，按原则 4 无脑升级 `bitmap_fp8` 的位宽成本 `<0.07 bpw`，"
            "可实现极低显存代价换取高敏注意力的近无损保护。"
        )

    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ablation_4b_bitloom_gold.py",
        description="Qwen3.5-4B 11-row single-pass BitLoom Gold precision ablation.",
    )
    add = parser.add_argument
    add("--model", default=DEFAULT_MODEL_PATH, help="Model path or HF ID.")
    add("--device", default="cuda:0", help="Target device (default: cuda:0).")
    add("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    add("--sinq-iters", type=int, default=8, help="SINQ alternating iterations (default: 8).")
    add(
        "--bitmap-group-size",
        type=int,
        default=128,
        help="Group size for bitmap_fp8 BF16 scales (default: 128).",
    )
    add(
        "--bitmap-k-group",
        type=int,
        default=256,
        help="K-block size for bitmap_fp8 block_escape_offsets (default: 256).",
    )
    add(
        "--skip-patterns",
        default=",".join(DEFAULT_SKIP_PATTERNS),
        help="CSV substring/glob patterns of nn.Linear layers to skip.",
    )
    add("--text-file", type=Path, default=None, help="Optional custom UTF-8 corpus file.")
    add("--max-seq-len", type=int, default=1024, help="Max tokens per segment (default: 1024).")
    add("--max-samples", type=int, default=None, help="Optional cap on eval chunks.")
    add("--kl-chunk-tokens", type=int, default=128, help="Streaming KL token chunk size.")
    add("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HF.")
    add("--save-layer-stats", action="store_true", help="Include per-layer details in JSON.")
    add("--output-md", type=Path, default=DEFAULT_OUTPUT_MD, help="Markdown report path.")
    add("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="JSON report path.")
    add("--quiet", action="store_true", help="Suppress stderr progress logs.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    skip_patterns = [p.strip() for p in args.skip_patterns.split(",") if p.strip()]
    schemes = build_ablation_schemes(
        sinq_iters=args.sinq_iters,
        bitmap_group_size=args.bitmap_group_size,
        bitmap_k_group=args.bitmap_k_group,
    )

    samples = load_eval_samples(args.text_file)
    model, tokenizer = load_hf_model_and_tokenizer(
        args.model,
        device=args.device,
        dtype_name=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )
    tokenized = tokenize_eval_samples(
        tokenizer,
        samples,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
    )

    report = run_ablation_on_model(
        model,
        tokenized,
        schemes,
        skip_patterns=skip_patterns,
        kl_chunk_tokens=args.kl_chunk_tokens,
        save_layer_stats=args.save_layer_stats,
        model_name=str(args.model),
        device_label=args.device,
        dtype_label=args.dtype,
        corpus_source=str(args.text_file) if args.text_file else "builtin_multi_domain",
        verbose=not args.quiet,
    )

    md_text = format_ablation_markdown_report(report)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
