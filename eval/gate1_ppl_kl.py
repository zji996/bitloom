"""Gate 1 end-to-end fake-quantization PPL & KL divergence benchmark for BitLoom.

Designed for dual RTX 3080 20GB (Ampere SM86, BF16) evaluation of HuggingFace/ModelScope
models (including multimodal wrappers such as ``Qwen3_5ForConditionalGeneration``).

Compares:
- ``bf16``: unmodified BF16 teacher baseline
- ``nvfp4_e2m1_g16``: NVFP4 E2M1 + group_size=16 FP8 scale weight fake quantization
- ``rtn_int6``: per-channel symmetric INT6 baseline
- ``escape_int6``: SINQ + escape INT6/INT7 across multiple ``escape_target`` values
  (with optional ``--ablate-no-sinq`` ablation)

All heavy ML dependencies (``torch``, ``transformers``, ``accelerate``) are imported lazily
so the core NumPy reference math, scheme builders, corpus utilities, and report formatters
remain testable in the zero-heavy-dependency CPU ``.venv``.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_kernels.quantize import (
    FakeQuantResultTorch,
    FakeQuantStats,
    compute_sqnr_db_torch,
    fake_quant_escape_int6_torch,
    rowwise_quantile_torch,
)
from bitloom_kernels.quantize import (
    SinqResultTorch as SinqResultTorch,
)
from bitloom_kernels.quantize import (
    compute_escape_meta_bpw as compute_escape_meta_bpw,
)
from bitloom_kernels.quantize import (
    sinq_normalize_torch as sinq_normalize_torch,
)
from bitloom_packer.analyzers.entropy import (
    E2M1_LEVELS,
    compute_sqnr_db,
    sweep_escape_int6,
)
from bitloom_packer.encoders.escape_int6 import dequantize_escape_int6, quantize_escape_int6
from bitloom_packer.transforms.sinq import SinqResult, sinq_normalize

E2M1_LEVELS_NP = E2M1_LEVELS
_E2M1_MIDPOINTS_NP = (E2M1_LEVELS_NP[:-1] + E2M1_LEVELS_NP[1:]) * np.float32(0.5)

SinqResultNp = SinqResult
compute_sqnr_db_np = compute_sqnr_db
sinq_normalize_np = sinq_normalize
_compute_sqnr_db_torch = compute_sqnr_db_torch
_rowwise_quantile_torch = rowwise_quantile_torch

DEFAULT_SKIP_PATTERNS: tuple[str, ...] = ("lm_head", "embed_tokens", "visual", "vision")
DEFAULT_ESCAPE_TARGETS: tuple[float, ...] = (0.12, 0.15, 0.18)
_BUILTIN_CORPUS_PATH = Path(__file__).resolve().parent / "corpora" / "builtin_multi_domain.json"


@dataclass(frozen=True)
class EvalSample:
    """Single evaluation text sample with domain tag."""

    domain: str
    title: str
    text: str


@functools.lru_cache(maxsize=1)
def _load_builtin_eval_samples() -> tuple[EvalSample, ...]:
    """Load the multi-domain built-in evaluation corpus on demand from JSON."""
    raw = json.loads(_BUILTIN_CORPUS_PATH.read_text(encoding="utf-8"))
    return tuple(
        EvalSample(domain=item["domain"], title=item["title"], text=item["text"]) for item in raw
    )


def __getattr__(name: str) -> Any:
    if name == "BUILTIN_EVAL_SAMPLES":
        return _load_builtin_eval_samples()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class FakeQuantResultNp:
    """NumPy fake-quantized 2D matrix and its rate-distortion statistics."""

    reconstructed: np.ndarray
    stats: FakeQuantStats


@dataclass(frozen=True)
class QuantSchemeSpec:
    """Specification for a single quantization scheme evaluated in the benchmark."""

    name: str
    family: str
    escape_target: float | None = None
    logical_bits: int = 6
    use_sinq: bool = True
    sinq_iters: int = 8
    group_size: int = 16
    tile_m: int = 64
    tile_k: int = 64


@dataclass(frozen=True)
class LayerQuantSummary:
    """Per-layer quantization metrics aggregated across a model."""

    name: str
    shape: tuple[int, int]
    numel: int
    sqnr_db: float
    effective_bpw_esc8: float
    effective_bpw_esc6: float
    escape_rate: float
    clipped_fraction: float


@dataclass(frozen=True)
class SchemeEvalResult:
    """End-to-end evaluation result for a single quantization scheme."""

    scheme: str
    family: str
    ppl: float
    delta_ppl: float
    kl_mean: float
    kl_p95: float
    top1_match_rate: float
    avg_sqnr_db: float
    avg_bpw_esc8: float
    avg_bpw_esc6: float
    avg_escape_rate: float
    total_model_params: int
    quantized_params: int
    quantized_layers: int
    skipped_linear_layers: int
    eval_tokens: int
    eval_samples: int
    quantize_seconds: float
    eval_seconds: float
    config: dict[str, Any]
    layer_stats: list[dict[str, Any]] | None = None


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise RuntimeError(
            "PyTorch is required for GPU fake quantization and model evaluation. "
            "Run this script inside the GPU virtual environment."
        ) from exc
    return torch


def _require_transformers() -> Any:
    try:
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only without transformers
        raise RuntimeError(
            "transformers is required for loading HuggingFace/ModelScope models. "
            "Run this script inside the GPU virtual environment."
        ) from exc
    return transformers


# ---------------------------------------------------------------------------
# Pure NumPy Reference Implementations (delegating to bitloom_packer)
# ---------------------------------------------------------------------------


def fake_quant_escape_int6_np(
    weight: np.ndarray,
    *,
    logical_bits: int = 6,
    escape_target: float = 0.15,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    tile_m: int = 64,
    tile_k: int = 64,
    eps: float = 1e-6,
) -> FakeQuantResultNp:
    """Pure NumPy reference fake quantization for escape_int6/INT7 via ``bitloom_packer``."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"fake_quant_escape_int6_np expects a 2D matrix, got shape {w.shape}")
    if logical_bits not in (6, 7):
        raise ValueError(f"logical_bits must be 6 or 7, got {logical_bits}")
    if not (0.0 <= escape_target < 0.5):
        raise ValueError(f"escape_target must be in [0.0, 0.5), got {escape_target}")

    rows, cols = w.shape
    sinq = sinq_normalize(w, num_iters=sinq_iters, eps=eps) if use_sinq else None
    sweep_pt = sweep_escape_int6(
        w,
        escape_targets=(escape_target,),
        logical_bits=logical_bits,
        use_sinq=use_sinq,
        sinq_iters=sinq_iters,
        tile_m=tile_m,
        tile_k=tile_k,
        sinq_result=sinq,
    )[0]
    work = sinq.normalized if sinq is not None else w
    encoded = quantize_escape_int6(
        work,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=False,
        rd_waterfill=False,
    )
    recon = dequantize_escape_int6(encoded)
    if sinq is not None:
        recon = (recon * sinq.row_scales[:, None]) * sinq.col_scales[None, :]

    stats = FakeQuantStats(
        sqnr_db=sweep_pt.sqnr_db,
        effective_bpw_esc8=sweep_pt.effective_bpw_esc8,
        effective_bpw_esc6=sweep_pt.effective_bpw_esc6,
        escape_rate=sweep_pt.actual_escape_rate,
        clipped_fraction=sweep_pt.clipped_fraction,
        numel=rows * cols,
    )
    return FakeQuantResultNp(reconstructed=recon, stats=stats)


def fake_quant_nvfp4_np(
    weight: np.ndarray,
    *,
    group_size: int = 16,
) -> FakeQuantResultNp:
    """Pure NumPy reference fake quantization for NVFP4 E2M1 + group_size FP8 scale."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"fake_quant_nvfp4_np expects a 2D matrix, got shape {w.shape}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    w_pad = np.pad(w, ((0, 0), (0, pad)), mode="constant") if pad else w
    blocks = w_pad.reshape(rows, -1, group_size)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = np.where(amax > 0, amax / np.float32(6.0), np.float32(1.0)).astype(np.float32)
    idx = np.searchsorted(_E2M1_MIDPOINTS_NP, blocks / scale, side="left")
    recon = (E2M1_LEVELS_NP[idx] * scale).reshape(rows, -1)[:, :cols]

    sqnr = compute_sqnr_db(w, recon)
    bpw = 4.0 + 8.0 / float(group_size)
    stats = FakeQuantStats(
        sqnr_db=sqnr,
        effective_bpw_esc8=bpw,
        effective_bpw_esc6=bpw,
        escape_rate=0.0,
        clipped_fraction=0.0,
        numel=rows * cols,
    )
    return FakeQuantResultNp(reconstructed=recon, stats=stats)


def fake_quant_rtn_int6_np(
    weight: np.ndarray,
    *,
    bits: int = 6,
) -> FakeQuantResultNp:
    """Pure NumPy reference fake quantization for per-channel symmetric RTN INT6."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"fake_quant_rtn_int6_np expects a 2D matrix, got shape {w.shape}")
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")

    rows, cols = w.shape
    q_max = (1 << (bits - 1)) - 1
    row_max = np.max(np.abs(w), axis=1)
    scale = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)
    raw_q = np.rint(w / scale[:, None])
    clipped_frac = float(np.mean(np.abs(raw_q) > q_max))
    recon = np.clip(raw_q, -q_max, q_max).astype(np.float32) * scale[:, None]

    sqnr = compute_sqnr_db(w, recon)
    bpw = float(bits) + 16.0 / float(cols)
    stats = FakeQuantStats(
        sqnr_db=sqnr,
        effective_bpw_esc8=bpw,
        effective_bpw_esc6=bpw,
        escape_rate=0.0,
        clipped_fraction=clipped_frac,
        numel=rows * cols,
    )
    return FakeQuantResultNp(reconstructed=recon, stats=stats)


def compute_logits_metrics_np(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """Reference NumPy computation of PPL, KL(teacher||student) mean/p95, and Top-1 match."""
    t_arr = np.asarray(teacher_logits, dtype=np.float64)
    s_arr = np.asarray(student_logits, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    if t_arr.ndim != 2 or s_arr.shape != t_arr.shape:
        raise ValueError(f"expected matching 2D logits, got {t_arr.shape} vs {s_arr.shape}")
    if tgt.ndim != 1 or tgt.shape[0] != t_arr.shape[0]:
        raise ValueError(f"targets shape {tgt.shape} does not match tokens {t_arr.shape[0]}")
    if t_arr.shape[0] == 0:
        return {"ppl": 1.0, "kl_mean": 0.0, "kl_p95": 0.0, "top1_match_rate": 1.0}

    t_shift = t_arr - np.max(t_arr, axis=-1, keepdims=True)
    s_shift = s_arr - np.max(s_arr, axis=-1, keepdims=True)
    t_log_p = t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True))
    s_log_p = s_shift - np.log(np.sum(np.exp(s_shift), axis=-1, keepdims=True))
    t_prob = np.exp(t_log_p)

    kl_per_tok = np.maximum(np.sum(t_prob * (t_log_p - s_log_p), axis=-1), 0.0)
    nll = -s_log_p[np.arange(t_arr.shape[0]), tgt]
    top1_match = np.argmax(t_arr, axis=-1) == np.argmax(s_arr, axis=-1)

    return {
        "ppl": float(math.exp(float(np.mean(nll)))),
        "kl_mean": float(np.mean(kl_per_tok)),
        "kl_p95": float(np.quantile(kl_per_tok, 0.95)),
        "top1_match_rate": float(np.mean(top1_match)),
    }


# ---------------------------------------------------------------------------
# GPU-Accelerated Baseline Fake Quantizers (SINQ / escape_int6 live in bitloom_kernels.quantize)
# ---------------------------------------------------------------------------


def fake_quant_nvfp4_torch(
    weight: Any,
    *,
    group_size: int = 16,
    max_chunk_elements: int = 1 << 21,
) -> FakeQuantResultTorch:
    """GPU-vectorized PyTorch fake quantization for NVFP4 E2M1 + group_size FP8 scale."""
    torch = _require_torch()
    if weight.ndim != 2:
        raise ValueError(
            f"fake_quant_nvfp4_torch expects a 2D tensor, got shape {tuple(weight.shape)}"
        )
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    with torch.no_grad():
        w = weight.detach().to(dtype=torch.float32)
        rows, cols = w.shape
        device = w.device
        pad = (group_size - (cols % group_size)) % group_size
        padded_cols = cols + pad
        levels = torch.tensor(E2M1_LEVELS_NP, dtype=torch.float32, device=device)
        recon = torch.empty((rows, cols), dtype=torch.float32, device=device)

        chunk_rows = max(1, max_chunk_elements // max(padded_cols, 1))
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            w_chunk = w[start:end]
            if pad:
                w_chunk = torch.nn.functional.pad(w_chunk, (0, pad), mode="constant", value=0.0)
            blocks = w_chunk.reshape(end - start, -1, group_size)
            amax = blocks.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
            norm = blocks / scale
            idx = torch.argmin((norm[..., None] - levels).abs(), dim=-1)
            recon_chunk = (levels[idx] * scale).reshape(end - start, padded_cols)
            recon[start:end] = recon_chunk[:, :cols]

        sqnr = compute_sqnr_db_torch(w, recon)

    bpw = 4.0 + 8.0 / float(group_size)
    stats = FakeQuantStats(
        sqnr_db=sqnr,
        effective_bpw_esc8=bpw,
        effective_bpw_esc6=bpw,
        escape_rate=0.0,
        clipped_fraction=0.0,
        numel=rows * cols,
    )
    return FakeQuantResultTorch(reconstructed=recon, stats=stats)


def fake_quant_rtn_int6_torch(
    weight: Any,
    *,
    bits: int = 6,
) -> FakeQuantResultTorch:
    """GPU-vectorized PyTorch fake quantization for per-channel symmetric RTN INT6."""
    torch = _require_torch()
    if weight.ndim != 2:
        raise ValueError(
            f"fake_quant_rtn_int6_torch expects a 2D tensor, got shape {tuple(weight.shape)}"
        )
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")

    with torch.no_grad():
        w = weight.detach().to(dtype=torch.float32)
        rows, cols = w.shape
        q_max = (1 << (bits - 1)) - 1
        row_max = w.abs().amax(dim=1)
        scale = torch.where(row_max > 0, row_max / float(q_max), torch.ones_like(row_max))
        raw_q = torch.round(w / scale[:, None])
        clipped_frac = float((raw_q.abs() > q_max).to(dtype=torch.float64).mean().item())
        q = torch.clamp(raw_q, -float(q_max), float(q_max))
        recon = q * scale[:, None]
        sqnr = compute_sqnr_db_torch(w, recon)

    bpw = float(bits) + 16.0 / float(cols)
    stats = FakeQuantStats(
        sqnr_db=sqnr,
        effective_bpw_esc8=bpw,
        effective_bpw_esc6=bpw,
        escape_rate=0.0,
        clipped_fraction=clipped_frac,
        numel=rows * cols,
    )
    return FakeQuantResultTorch(reconstructed=recon, stats=stats)


# ---------------------------------------------------------------------------
# Layer Selection, Scheme Planning, Corpus Loading, and Report Formatting
# ---------------------------------------------------------------------------


def should_skip_module(module_name: str, skip_patterns: Sequence[str]) -> bool:
    """Return True if a module name matches any substring or glob skip pattern."""
    for raw_pat in skip_patterns:
        pat = raw_pat.strip()
        if not pat:
            continue
        if any(ch in pat for ch in "*?[]"):
            if fnmatch.fnmatch(module_name, pat):
                return True
        elif pat in module_name:
            return True
    return False


def build_scheme_specs(
    *,
    escape_targets: Sequence[float] = DEFAULT_ESCAPE_TARGETS,
    logical_bits: Sequence[int] = (6,),
    ablate_no_sinq: bool = False,
    sinq_iters: int = 8,
    nvfp4_group_size: int = 16,
    tile_m: int = 64,
    tile_k: int = 64,
    include_schemes: Sequence[str] | None = None,
) -> list[QuantSchemeSpec]:
    """Construct the ordered list of quantization schemes (always starting with bf16)."""
    all_specs: list[QuantSchemeSpec] = [
        QuantSchemeSpec(name="bf16", family="bf16"),
        QuantSchemeSpec(
            name=f"nvfp4_e2m1_g{nvfp4_group_size}",
            family="nvfp4",
            group_size=nvfp4_group_size,
        ),
        QuantSchemeSpec(name="rtn_int6", family="rtn_int6", logical_bits=6),
    ]

    for bits in logical_bits:
        if bits not in (6, 7):
            raise ValueError(f"logical_bits entries must be 6 or 7, got {bits}")
        for target in escape_targets:
            if not (0.0 <= target < 0.5):
                raise ValueError(f"escape_target must be in [0.0, 0.5), got {target}")
            t_label = f"{target:g}"
            for use_sinq in (True, False) if ablate_no_sinq else (True,):
                suffix = "sinq" if use_sinq else "nosinq"
                all_specs.append(
                    QuantSchemeSpec(
                        name=f"escape_int{bits}_t{t_label}_{suffix}",
                        family="escape_int6",
                        escape_target=float(target),
                        logical_bits=int(bits),
                        use_sinq=use_sinq,
                        sinq_iters=sinq_iters,
                        tile_m=tile_m,
                        tile_k=tile_k,
                    )
                )

    if not include_schemes:
        return all_specs

    allowed = {s.strip() for s in include_schemes if s.strip()}
    return [
        spec
        for spec in all_specs
        if spec.family == "bf16" or spec.name in allowed or spec.family in allowed
    ]


def aggregate_layer_stats(layers: Sequence[LayerQuantSummary]) -> dict[str, float]:
    """Compute parameter-count-weighted averages across quantized linear layers."""
    total_numel = sum(layer.numel for layer in layers)
    if not layers or total_numel <= 0:
        return {
            "avg_sqnr_db": 0.0,
            "avg_bpw_esc8": 0.0,
            "avg_bpw_esc6": 0.0,
            "avg_escape_rate": 0.0,
        }

    bpw8 = sum(layer.effective_bpw_esc8 * layer.numel for layer in layers) / float(total_numel)
    bpw6 = sum(layer.effective_bpw_esc6 * layer.numel for layer in layers) / float(total_numel)
    esc = sum(layer.escape_rate * layer.numel for layer in layers) / float(total_numel)

    finite_layers = [layer for layer in layers if math.isfinite(layer.sqnr_db)]
    if not finite_layers:
        avg_sqnr = float("inf") if all(math.isinf(x.sqnr_db) for x in layers) else 0.0
    else:
        finite_numel = sum(layer.numel for layer in finite_layers)
        avg_sqnr = sum(layer.sqnr_db * layer.numel for layer in finite_layers) / float(finite_numel)

    return {
        "avg_sqnr_db": avg_sqnr,
        "avg_bpw_esc8": bpw8,
        "avg_bpw_esc6": bpw6,
        "avg_escape_rate": esc,
    }


def load_eval_samples(text_file: Path | None = None) -> list[EvalSample]:
    """Load built-in multi-domain evaluation samples or split a custom UTF-8 text file."""
    if text_file is None:
        return list(_load_builtin_eval_samples())

    raw = text_file.read_text(encoding="utf-8")
    blocks = [blk.strip() for blk in raw.split("\n\n") if blk.strip()]
    if not blocks:
        stripped = raw.strip()
        if not stripped:
            raise ValueError(f"text file is empty: {text_file}")
        blocks = [stripped]
    return [
        EvalSample(domain="custom", title=f"{text_file.name}#chunk{idx}", text=blk)
        for idx, blk in enumerate(blocks)
    ]


def _sanitize_for_json(value: Any) -> Any:
    """Convert non-finite floats (inf/nan) to None for strict RFC 8259 JSON serialization."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _fmt_float(value: float | None, fmt: str = ".4f", inf_str: str = "inf") -> str:
    if value is None:
        return inf_str
    if math.isinf(value):
        return inf_str
    if math.isnan(value):
        return "nan"
    return format(value, fmt)


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render benchmark results as a GitHub-Flavored Markdown summary report."""
    meta = report["metadata"]
    results = report["results"]
    total_params = int(meta.get("total_model_params", 0))
    quant_params = int(meta.get("quantized_params", 0))
    coverage_pct = (100.0 * quant_params / total_params) if total_params > 0 else 0.0

    lines = [
        "# BitLoom Gate 1 Fake-Quantization PPL & KL Benchmark",
        "",
        f"- **Model**: `{meta['model']}` (`{meta.get('model_class', 'unknown')}`)",
        f"- **Device / Dtype**: `{meta['device']}` / `{meta['dtype']}`",
        f"- **Corpus**: `{meta['corpus_source']}` "
        f"({meta['eval_samples']} segments, {meta['eval_tokens']} eval tokens)",
        f"- **Quantized Linear Layers**: {meta['quantized_layers']} "
        f"(skipped {meta['skipped_linear_layers']} linear layers; "
        f"patterns: `{', '.join(meta['skip_patterns'])}`)",
        f"- **Quantized Params**: {quant_params:,} / {total_params:,} ({coverage_pct:.2f}%)",
        "",
        (
            "| Scheme | PPL | ΔPPL | KL Mean | KL P95 | Top-1 Match | "
            "Avg SQNR (dB) | BPW (esc8) | BPW (esc6) | Esc Rate |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['scheme']}`",
                    _fmt_float(row["ppl"], ".4f"),
                    _fmt_float(row["delta_ppl"], "+.4f"),
                    _fmt_float(row["kl_mean"], ".6f"),
                    _fmt_float(row["kl_p95"], ".6f"),
                    f"{100.0 * float(row['top1_match_rate']):.2f}%",
                    _fmt_float(row["avg_sqnr_db"], ".2f", inf_str="∞"),
                    _fmt_float(row["avg_bpw_esc8"], ".3f"),
                    _fmt_float(row["avg_bpw_esc6"], ".3f"),
                    f"{100.0 * float(row['avg_escape_rate']):.2f}%",
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End PyTorch / HuggingFace Evaluation Pipeline
# ---------------------------------------------------------------------------


def _resolve_torch_dtype(dtype_name: str) -> Any:
    torch = _require_torch()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_name.strip().lower()
    if key not in mapping:
        raise ValueError(f"unsupported dtype '{dtype_name}', expected one of {sorted(mapping)}")
    return mapping[key]


def load_hf_model_and_tokenizer(
    model_id: str,
    *,
    device: str = "cuda:0",
    dtype_name: str = "bfloat16",
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load HF/ModelScope model & tokenizer with CausalLM -> ImageTextToText -> AutoModel fallback.

    Supports multimodal wrapper models like ``Qwen3_5ForConditionalGeneration`` and multi-GPU
    placement via ``device="auto"`` (``device_map="auto"``).
    """
    transformers = _require_transformers()
    torch_dtype = _resolve_torch_dtype(dtype_name)

    tokenizer_errors: list[str] = []
    tokenizer = None
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        tokenizer_errors.append(f"AutoTokenizer: {exc}")
        if hasattr(transformers, "AutoProcessor"):
            try:
                processor = transformers.AutoProcessor.from_pretrained(
                    model_id,
                    trust_remote_code=trust_remote_code,
                )
                tokenizer = getattr(processor, "tokenizer", processor)
            except Exception as proc_exc:
                tokenizer_errors.append(f"AutoProcessor: {proc_exc}")
    if tokenizer is None:
        raise RuntimeError(f"failed to load tokenizer for '{model_id}': {tokenizer_errors}")

    loader_names = ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel")
    load_errors: list[str] = []
    model = None

    for cls_name in loader_names:
        auto_cls = getattr(transformers, cls_name, None)
        if auto_cls is None:
            continue
        base_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if device == "auto":
            base_kwargs["device_map"] = "auto"

        # Prefer transformers 5.x ``dtype=``; fall back to ``torch_dtype=`` for 4.x compatibility.
        for dtype_key in ("dtype", "torch_dtype"):
            kwargs = dict(base_kwargs)
            kwargs[dtype_key] = torch_dtype
            try:
                model = auto_cls.from_pretrained(model_id, **kwargs)
                break
            except TypeError as exc:
                if dtype_key == "dtype" and "dtype" in str(exc):
                    continue
                load_errors.append(f"{cls_name}({dtype_key}): {exc}")
                break
            except Exception as exc:
                load_errors.append(f"{cls_name}({dtype_key}): {exc}")
                break
        if model is not None:
            break

    if model is None:
        raise RuntimeError(f"failed to load model '{model_id}': {load_errors}")

    if device != "auto":
        model = model.to(device)
    model.eval()
    return model, tokenizer


def select_quantizable_linears(
    model: Any,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
) -> tuple[list[tuple[str, Any]], list[str], int]:
    """Identify text-backbone 2D nn.Linear modules to fake-quantize."""
    torch = _require_torch()
    selected: list[tuple[str, Any]] = []
    skipped: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if module.weight is None or module.weight.ndim != 2:
            skipped.append(name)
            continue
        if should_skip_module(name, skip_patterns):
            skipped.append(name)
            continue
        selected.append((name, module))

    total_params = sum(int(p.numel()) for p in model.parameters())
    return selected, skipped, total_params


def get_model_input_device(model: Any) -> Any:
    """Resolve the device where input_ids should be placed (handles device_map='auto')."""
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            return emb.weight.device
    for param in model.parameters():
        return param.device
    torch = _require_torch()
    return torch.device("cpu")


def ensure_bos_token_ids(
    ids: list[int],
    tokenizer: Any,
    *,
    max_length: int | None = None,
) -> list[int]:
    """Prepend `tokenizer.bos_token_id` when defined and missing (e.g., Gemma 4 raw encode)."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    out = [int(x) for x in ids]
    if isinstance(bos_id, int) and (not out or out[0] != bos_id):
        out = [bos_id, *out]
    if max_length is not None and len(out) > max_length:
        out = out[:max_length]
    return out


def encode_text_with_bos(
    tokenizer: Any,
    text: str,
    *,
    max_length: int | None = None,
) -> list[int]:
    """Tokenize `text` with `add_special_tokens=True` and enforce leading `<bos>` if defined."""
    kwargs: dict[str, Any] = {"add_special_tokens": True, "return_attention_mask": False}
    if max_length is not None:
        kwargs["truncation"] = True
        kwargs["max_length"] = int(max_length)
    encoded = tokenizer(text, **kwargs)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ensure_bos_token_ids(ids, tokenizer, max_length=max_length)


def tokenize_eval_samples(
    tokenizer: Any,
    samples: Sequence[EvalSample],
    *,
    max_seq_len: int = 1024,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Tokenize evaluation samples into [1, L] LongTensors, chunking long texts at max_seq_len."""
    torch = _require_torch()
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")

    bos_id = getattr(tokenizer, "bos_token_id", None)
    has_bos = isinstance(bos_id, int)
    chunk_step = (max_seq_len - 1) if has_bos else max_seq_len

    tokenized: list[dict[str, Any]] = []
    for sample in samples:
        encoded = tokenizer(sample.text, add_special_tokens=True, return_attention_mask=False)
        ids = encoded["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        # Strip leading BOS before chunking so every chunk uniformly prepends exactly one BOS.
        if has_bos and ids and int(ids[0]) == bos_id:
            ids = ids[1:]
        if len(ids) < (1 if has_bos else 2):
            continue
        for chunk_idx, start in enumerate(range(0, len(ids), chunk_step)):
            raw_chunk = ids[start : start + chunk_step]
            chunk = ensure_bos_token_ids(raw_chunk, tokenizer, max_length=max_seq_len)
            if len(chunk) < 2:
                continue
            title = sample.title if chunk_idx == 0 else f"{sample.title}#part{chunk_idx}"
            tokenized.append(
                {
                    "domain": sample.domain,
                    "title": title,
                    "input_ids": torch.tensor([chunk], dtype=torch.long),
                }
            )
            if max_samples is not None and len(tokenized) >= max_samples:
                return tokenized

    if not tokenized:
        raise ValueError("no evaluation samples produced >= 2 tokens")
    return tokenized


def _extract_logits(model_output: Any) -> Any:
    if hasattr(model_output, "logits"):
        return model_output.logits
    if isinstance(model_output, (tuple, list)) and model_output:
        return model_output[0]
    raise TypeError(f"unexpected model forward output type: {type(model_output)!r}")


def _forward_logits(model: Any, input_ids: Any) -> Any:
    try:
        output = model(input_ids=input_ids, use_cache=False)
    except TypeError:
        output = model(input_ids=input_ids)
    return _extract_logits(output)


def evaluate_model_against_teacher(
    model: Any,
    tokenized_samples: Sequence[dict[str, Any]],
    *,
    teacher_logits_cache: list[Any] | None = None,
    kl_chunk_tokens: int = 128,
) -> tuple[dict[str, float | int], list[Any]]:
    """Run forward passes over tokenized samples to compute PPL, KL mean/p95, and Top-1 match.

    When ``teacher_logits_cache`` is None, this runs the BF16 teacher baseline and caches each
    sample's shifted logits on CPU in low-overhead dtype (preserving BF16/FP16 losslessly).
    When ``teacher_logits_cache`` is provided, each sample's cached teacher logits are streamed
    to the student logits' device in token chunks of ``kl_chunk_tokens`` to bound VRAM usage.
    """
    torch = _require_torch()
    input_device = get_model_input_device(model)
    is_teacher_pass = teacher_logits_cache is None
    cache_out: list[Any] = [] if is_teacher_pass else teacher_logits_cache

    total_nll = 0.0
    total_tokens = 0
    top1_correct = 0
    kl_arrays: list[np.ndarray] = []

    with torch.inference_mode():
        for idx, item in enumerate(tokenized_samples):
            input_ids = item["input_ids"].to(device=input_device)
            full_logits = _forward_logits(model, input_ids)
            # Shift for causal next-token prediction: positions 0..L-2 predict tokens 1..L-1.
            logits = full_logits[0, :-1, :]
            targets = input_ids[0, 1:].to(device=logits.device)
            seq_len = int(logits.shape[0])
            if seq_len <= 0:
                continue

            if is_teacher_pass:
                cache_dtype = (
                    logits.dtype
                    if logits.dtype in (torch.bfloat16, torch.float16)
                    else (torch.float32 if logits.numel() <= 1_000_000 else torch.float16)
                )
                cache_out.append(logits.detach().to(device="cpu", dtype=cache_dtype, copy=True))
                top1_correct += seq_len

            teacher_cpu = None if is_teacher_pass else cache_out[idx]
            for start in range(0, seq_len, kl_chunk_tokens):
                end = min(start + kl_chunk_tokens, seq_len)
                s_chunk = logits[start:end].to(dtype=torch.float32)
                s_log_p = torch.nn.functional.log_softmax(s_chunk, dim=-1)
                nll_chunk = -s_log_p.gather(dim=-1, index=targets[start:end, None]).squeeze(-1)
                total_nll += float(nll_chunk.to(dtype=torch.float64).sum().item())
                if teacher_cpu is not None:
                    t_chunk = teacher_cpu[start:end].to(device=logits.device, dtype=torch.float32)
                    t_log_p = torch.nn.functional.log_softmax(t_chunk, dim=-1)
                    kl_chunk = (t_log_p.exp() * (t_log_p - s_log_p)).sum(dim=-1).clamp_min(0.0)
                    kl_arrays.append(kl_chunk.detach().cpu().numpy().astype(np.float64))
                    top1_correct += int(
                        (s_chunk.argmax(dim=-1) == t_chunk.argmax(dim=-1)).sum().item()
                    )
            total_tokens += seq_len
            del full_logits, logits

    ppl = float(math.exp(total_nll / float(max(total_tokens, 1))))
    if is_teacher_pass:
        kl_mean = 0.0
        kl_p95 = 0.0
    else:
        all_kls = np.concatenate(kl_arrays) if kl_arrays else np.zeros(0, dtype=np.float64)
        kl_mean = float(np.mean(all_kls)) if all_kls.size else 0.0
        kl_p95 = float(np.quantile(all_kls, 0.95)) if all_kls.size else 0.0

    metrics: dict[str, float | int] = {
        "ppl": ppl,
        "kl_mean": kl_mean,
        "kl_p95": kl_p95,
        "top1_match_rate": float(top1_correct) / float(max(total_tokens, 1)),
        "eval_tokens": total_tokens,
        "eval_samples": len(tokenized_samples),
    }
    return metrics, cache_out


def _bf16_layer_summary(name: str, rows: int, cols: int) -> LayerQuantSummary:
    return LayerQuantSummary(
        name=name,
        shape=(rows, cols),
        numel=rows * cols,
        sqnr_db=float("inf"),
        effective_bpw_esc8=16.0,
        effective_bpw_esc6=16.0,
        escape_rate=0.0,
        clipped_fraction=0.0,
    )


def apply_scheme_from_backup(
    selected_linears: Sequence[tuple[str, Any]],
    weight_backups: dict[str, Any],
    spec: QuantSchemeSpec,
) -> list[LayerQuantSummary]:
    """Fake-quantize every selected linear layer from its clean CPU weight backup on its device."""
    torch = _require_torch()
    summaries: list[LayerQuantSummary] = []

    with torch.no_grad():
        for name, module in selected_linears:
            backup_cpu = weight_backups[name]
            target_device = module.weight.device
            target_dtype = module.weight.dtype
            rows, cols = int(backup_cpu.shape[0]), int(backup_cpu.shape[1])

            if spec.family == "bf16":
                module.weight.data.copy_(backup_cpu.to(device=target_device, dtype=target_dtype))
                summaries.append(_bf16_layer_summary(name, rows, cols))
                continue

            w_dev = backup_cpu.to(device=target_device, dtype=torch.float32)
            if spec.family == "nvfp4":
                res = fake_quant_nvfp4_torch(w_dev, group_size=spec.group_size)
            elif spec.family == "rtn_int6":
                res = fake_quant_rtn_int6_torch(w_dev, bits=spec.logical_bits)
            elif spec.family == "escape_int6":
                res = fake_quant_escape_int6_torch(
                    w_dev,
                    logical_bits=spec.logical_bits,
                    escape_target=0.15 if spec.escape_target is None else spec.escape_target,
                    use_sinq=spec.use_sinq,
                    sinq_iters=spec.sinq_iters,
                    tile_m=spec.tile_m,
                    tile_k=spec.tile_k,
                )
            else:
                raise ValueError(f"unsupported scheme family: {spec.family}")

            module.weight.data.copy_(res.reconstructed.to(dtype=target_dtype))
            summaries.append(
                LayerQuantSummary(
                    name=name,
                    shape=(rows, cols),
                    numel=res.stats.numel,
                    sqnr_db=res.stats.sqnr_db,
                    effective_bpw_esc8=res.stats.effective_bpw_esc8,
                    effective_bpw_esc6=res.stats.effective_bpw_esc6,
                    escape_rate=res.stats.escape_rate,
                    clipped_fraction=res.stats.clipped_fraction,
                )
            )
            del w_dev, res

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summaries


def evaluate_schemes_on_model(
    model: Any,
    tokenized_samples: Sequence[dict[str, Any]],
    schemes: Sequence[QuantSchemeSpec],
    *,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
    kl_chunk_tokens: int = 128,
    save_layer_stats: bool = False,
    model_name: str = "custom_model",
    device_label: str = "unknown",
    dtype_label: str = "bfloat16",
    corpus_source: str = "builtin",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run BF16 teacher caching + multi-scheme fake quantization benchmark on an in-memory model."""
    torch = _require_torch()
    if not schemes or schemes[0].family != "bf16":
        raise ValueError("schemes must start with the 'bf16' teacher baseline")

    selected_linears, skipped_names, total_params = select_quantizable_linears(
        model, skip_patterns=skip_patterns
    )
    quantized_params = sum(int(mod.weight.numel()) for _, mod in selected_linears)

    if verbose:
        print(
            f"[gate1] model={model_name} ({type(model).__name__}) | "
            f"quantizable_linears={len(selected_linears)} skipped={len(skipped_names)} | "
            f"quantized_params={quantized_params:,}/{total_params:,}",
            file=sys.stderr,
        )

    # Back up clean weights once to CPU memory so each scheme mutates from exact originals.
    weight_backups: dict[str, Any] = {
        name: mod.weight.detach().to(device="cpu", copy=True) for name, mod in selected_linears
    }

    results: list[SchemeEvalResult] = []
    teacher_logits_cache: list[Any] | None = None
    teacher_ppl: float | None = None

    try:
        for spec in schemes:
            t_q0 = time.perf_counter()
            if spec.family == "bf16":
                layer_summaries = [
                    _bf16_layer_summary(name, int(mod.weight.shape[0]), int(mod.weight.shape[1]))
                    for name, mod in selected_linears
                ]
            else:
                layer_summaries = apply_scheme_from_backup(selected_linears, weight_backups, spec)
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
            agg = aggregate_layer_stats(layer_summaries)

            res = SchemeEvalResult(
                scheme=spec.name,
                family=spec.family,
                ppl=ppl,
                delta_ppl=ppl - teacher_ppl,
                kl_mean=float(eval_metrics["kl_mean"]),
                kl_p95=float(eval_metrics["kl_p95"]),
                top1_match_rate=float(eval_metrics["top1_match_rate"]),
                avg_sqnr_db=agg["avg_sqnr_db"],
                avg_bpw_esc8=agg["avg_bpw_esc8"],
                avg_bpw_esc6=agg["avg_bpw_esc6"],
                avg_escape_rate=agg["avg_escape_rate"],
                total_model_params=total_params,
                quantized_params=quantized_params,
                quantized_layers=len(selected_linears),
                skipped_linear_layers=len(skipped_names),
                eval_tokens=int(eval_metrics["eval_tokens"]),
                eval_samples=int(eval_metrics["eval_samples"]),
                quantize_seconds=quant_secs,
                eval_seconds=eval_secs,
                config=asdict(spec),
                layer_stats=[asdict(ls) for ls in layer_summaries] if save_layer_stats else None,
            )
            results.append(res)

            if verbose:
                print(
                    f"[gate1] {res.scheme:26s} | PPL={res.ppl:8.4f} ({res.delta_ppl:+.4f}) | "
                    f"KL={res.kl_mean:.6f} (p95={res.kl_p95:.6f}) | "
                    f"Top1={100.0 * res.top1_match_rate:6.2f}% | "
                    f"SQNR={_fmt_float(res.avg_sqnr_db, '.2f'):>6s} dB | "
                    f"bpw8={res.avg_bpw_esc8:.3f} bpw6={res.avg_bpw_esc6:.3f} | "
                    f"esc={100.0 * res.avg_escape_rate:5.2f}% | "
                    f"q={quant_secs:.1f}s e={eval_secs:.1f}s",
                    file=sys.stderr,
                )
    finally:
        # Always leave the in-memory model with clean original weights.
        with torch.no_grad():
            for name, mod in selected_linears:
                backup_cpu = weight_backups[name]
                mod.weight.data.copy_(
                    backup_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype)
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    first = results[0]
    report = {
        "metadata": {
            "model": model_name,
            "model_class": type(model).__name__,
            "device": device_label,
            "dtype": dtype_label,
            "corpus_source": corpus_source,
            "skip_patterns": list(skip_patterns),
            "total_model_params": total_params,
            "quantized_params": quantized_params,
            "quantized_layers": len(selected_linears),
            "skipped_linear_layers": len(skipped_names),
            "eval_tokens": first.eval_tokens,
            "eval_samples": first.eval_samples,
        },
        "results": [asdict(r) for r in results],
    }
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_csv(raw: str, cast: Any, label: str) -> list[Any]:
    vals = [cast(item.strip()) for item in raw.split(",") if item.strip()]
    if not vals:
        raise ValueError(f"expected at least one {label} value")
    return vals


def _parse_csv_strings(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gate1_ppl_kl.py",
        description=(
            "BitLoom Gate 1 end-to-end fake-quantization PPL & KL benchmark "
            "(bf16 vs nvfp4_e2m1_g16 vs rtn_int6 vs escape_int6)."
        ),
    )
    add = parser.add_argument
    add("--model", required=True, help="HF/ModelScope model ID or local checkpoint dir.")
    add("--device", default="cuda:0", help="Target device: cuda:0, cuda:1, auto, or cpu.")
    add("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    add(
        "--escape-targets",
        default=",".join(f"{t:g}" for t in DEFAULT_ESCAPE_TARGETS),
        help="Comma-separated escape_int6 target escape rates (default: 0.12,0.15,0.18).",
    )
    add("--logical-bits", default="6", help="Comma-separated logical bit-widths (e.g. '6,7').")
    add("--ablate-no-sinq", action="store_true", help="Also evaluate escape_int6 without SINQ.")
    add("--sinq-iters", type=int, default=8, help="Alternating SINQ iterations (default: 8).")
    add("--nvfp4-group-size", type=int, default=16, help="NVFP4 E2M1 group size (default: 16).")
    add("--schemes", default=None, help="Optional CSV filter of scheme names or families.")
    add(
        "--skip-patterns",
        default=",".join(DEFAULT_SKIP_PATTERNS),
        help="CSV substring/glob patterns of nn.Linear layers to skip.",
    )
    add("--text-file", type=Path, default=None, help="Optional UTF-8 custom eval corpus.")
    add("--max-seq-len", type=int, default=1024, help="Max tokens per chunk (default: 1024).")
    add("--max-samples", type=int, default=None, help="Optional cap on eval chunks.")
    add("--kl-chunk-tokens", type=int, default=128, help="Streaming KL token chunk size.")
    add("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HF.")
    add("--save-layer-stats", action="store_true", help="Include per-layer stats in JSON.")
    add("--output-json", type=Path, default=None, help="Optional JSON report output path.")
    add("--output-md", type=Path, default=None, help="Optional Markdown report output path.")
    add("--quiet", action="store_true", help="Suppress progress logs on stderr.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    escape_targets = _parse_csv(args.escape_targets, float, "float")
    logical_bits = _parse_csv(args.logical_bits, int, "integer")
    skip_patterns = _parse_csv_strings(args.skip_patterns)
    include_schemes = _parse_csv_strings(args.schemes) if args.schemes else None

    schemes = build_scheme_specs(
        escape_targets=escape_targets,
        logical_bits=logical_bits,
        ablate_no_sinq=args.ablate_no_sinq,
        sinq_iters=args.sinq_iters,
        nvfp4_group_size=args.nvfp4_group_size,
        include_schemes=include_schemes,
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

    report = evaluate_schemes_on_model(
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

    md_text = format_markdown_report(report)
    print(md_text)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
