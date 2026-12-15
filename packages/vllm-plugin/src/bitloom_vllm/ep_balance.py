"""Offline Expert Parallelism (`EP >= 2`) load-balancing partitioner for Reverse MoE.

Implements W076 (Astra §6.3 P0):
- Zero weight-encoding changes: solves a deterministic expert-to-rank bijection
  `ep_expert_to_rank[layer][expert_id] -> rank` from representative routing statistics
  (`freq[E]`, `cooccur[E, E]`, optional `expert_bytes[E]`, and `super_experts`).
- Enforces strict per-rank expert capacity (`E // ep_size` experts per rank) and strict
  even dispersion of lossless BF16 Super Experts (`max - min <= 1`, e.g. `1` per card
  for Gemma 4 `m_s=2, ep_size=2`).
- Jointly minimizes:
    1. Expected per-rank hit-frequency variance,
    2. Expected weighted HBM byte-read variance + static HBM byte footprint variance,
    3. Intra-step / intra-MTP-tree same-rank expert co-occurrence penalty,
  via deterministic largest-cost-first greedy seeding followed by vectorized 2-opt
  cross-rank pairwise swap local search (millisecond-level across 30 layers x 128 experts).
- Pure Python + NumPy with zero top-level `torch` or `vllm` imports so the pure-CPU
  verification gate executes with zero heavy dependencies.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._ep_balance_planner import (
    _MOE_CANONICAL_RE as _MOE_CANONICAL_RE,
)
from ._ep_balance_planner import (
    EP_BALANCE_PLAN_FILENAME,
    EP_BALANCE_SCHEMA_VERSION,
    EPBalanceWeights,
    PartitionSkewMetrics,
    _compute_exact_objective,
    _greedy_largest_cost_seed,
    _normalize_super_experts,
    _repair_sequential_supers,
    _run_2opt_local_search,
    _synthesize_correlated_step_counts,
    canonical_moe_layer_key,
    collect_routing_stats,
    default_sequential_expert_to_rank,
    evaluate_partition_skew,
    match_layer_entry,
    owned_experts_for_rank,
    random_balanced_expert_to_rank,
    steps_to_expert_counts,
    validate_expert_to_rank_map,
)
from ._ep_balance_planner import (
    _dot_prefix_related as _dot_prefix_related,
)
from ._ep_balance_planner import (
    _is_strict_int as _is_strict_int,
)
from ._ep_balance_planner import (
    _parse_expert_key as _parse_expert_key,
)
from ._ep_balance_planner import (
    _same_rank_cooccur_ratio as _same_rank_cooccur_ratio,
)
from ._ep_balance_planner import (
    _variance_balance_scale as _variance_balance_scale,
)


@dataclass(frozen=True)
class LayerBalanceSummary:
    """Serializable before/after load-balance summary for one MoE layer."""

    layer_name: str
    num_experts: int
    ep_size: int
    super_experts: tuple[int, ...]
    experts_per_rank: tuple[int, ...]
    super_per_rank_before: tuple[int, ...]
    super_per_rank_after: tuple[int, ...]
    objective_before: float
    objective_after: float
    swaps_applied: int
    same_rank_cooccur_before: float
    same_rank_cooccur_after: float
    rank_hit_shares_before: tuple[float, ...]
    rank_hit_shares_after: tuple[float, ...]
    rank_byte_read_shares_before: tuple[float, ...]
    rank_byte_read_shares_after: tuple[float, ...]
    rank_static_byte_shares_before: tuple[float, ...]
    rank_static_byte_shares_after: tuple[float, ...]
    before_p50_skew: float
    before_p95_skew: float
    after_p50_skew: float
    after_p95_skew: float
    before_p50_byte_skew: float
    before_p95_byte_skew: float
    after_p50_byte_skew: float
    after_p95_byte_skew: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "num_experts": self.num_experts,
            "ep_size": self.ep_size,
            "super_experts": list(self.super_experts),
            "experts_per_rank": list(self.experts_per_rank),
            "super_per_rank_before": list(self.super_per_rank_before),
            "super_per_rank_after": list(self.super_per_rank_after),
            "objective_before": round(self.objective_before, 10),
            "objective_after": round(self.objective_after, 10),
            "swaps_applied": self.swaps_applied,
            "same_rank_cooccur_before": round(self.same_rank_cooccur_before, 8),
            "same_rank_cooccur_after": round(self.same_rank_cooccur_after, 8),
            "rank_hit_shares_before": [round(x, 8) for x in self.rank_hit_shares_before],
            "rank_hit_shares_after": [round(x, 8) for x in self.rank_hit_shares_after],
            "rank_byte_read_shares_before": [
                round(x, 8) for x in self.rank_byte_read_shares_before
            ],
            "rank_byte_read_shares_after": [round(x, 8) for x in self.rank_byte_read_shares_after],
            "rank_static_byte_shares_before": [
                round(x, 8) for x in self.rank_static_byte_shares_before
            ],
            "rank_static_byte_shares_after": [
                round(x, 8) for x in self.rank_static_byte_shares_after
            ],
            "before_p50_skew": round(self.before_p50_skew, 6),
            "before_p95_skew": round(self.before_p95_skew, 6),
            "after_p50_skew": round(self.after_p50_skew, 6),
            "after_p95_skew": round(self.after_p95_skew, 6),
            "before_p50_byte_skew": round(self.before_p50_byte_skew, 6),
            "before_p95_byte_skew": round(self.before_p95_byte_skew, 6),
            "after_p50_byte_skew": round(self.after_p50_byte_skew, 6),
            "after_p95_byte_skew": round(self.after_p95_byte_skew, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LayerBalanceSummary:
        return cls(
            layer_name=str(data["layer_name"]),
            num_experts=int(data["num_experts"]),
            ep_size=int(data["ep_size"]),
            super_experts=tuple(int(x) for x in data.get("super_experts", ())),
            experts_per_rank=tuple(int(x) for x in data["experts_per_rank"]),
            super_per_rank_before=tuple(int(x) for x in data.get("super_per_rank_before", ())),
            super_per_rank_after=tuple(int(x) for x in data.get("super_per_rank_after", ())),
            objective_before=float(data["objective_before"]),
            objective_after=float(data["objective_after"]),
            swaps_applied=int(data.get("swaps_applied", 0)),
            same_rank_cooccur_before=float(data.get("same_rank_cooccur_before", 0.0)),
            same_rank_cooccur_after=float(data.get("same_rank_cooccur_after", 0.0)),
            rank_hit_shares_before=tuple(float(x) for x in data.get("rank_hit_shares_before", ())),
            rank_hit_shares_after=tuple(float(x) for x in data.get("rank_hit_shares_after", ())),
            rank_byte_read_shares_before=tuple(
                float(x) for x in data.get("rank_byte_read_shares_before", ())
            ),
            rank_byte_read_shares_after=tuple(
                float(x) for x in data.get("rank_byte_read_shares_after", ())
            ),
            rank_static_byte_shares_before=tuple(
                float(x) for x in data.get("rank_static_byte_shares_before", ())
            ),
            rank_static_byte_shares_after=tuple(
                float(x) for x in data.get("rank_static_byte_shares_after", ())
            ),
            before_p50_skew=float(data.get("before_p50_skew", 1.0)),
            before_p95_skew=float(data.get("before_p95_skew", 1.0)),
            after_p50_skew=float(data.get("after_p50_skew", 1.0)),
            after_p95_skew=float(data.get("after_p95_skew", 1.0)),
            before_p50_byte_skew=float(data.get("before_p50_byte_skew", 1.0)),
            before_p95_byte_skew=float(data.get("before_p95_byte_skew", 1.0)),
            after_p50_byte_skew=float(data.get("after_p50_byte_skew", 1.0)),
            after_p95_byte_skew=float(data.get("after_p95_byte_skew", 1.0)),
        )


@dataclass(frozen=True)
class LayerBalanceResult:
    """Single-layer solver output pairing validated `expert_to_rank` with before/after summary."""

    layer_name: str
    expert_to_rank: tuple[int, ...]
    summary: LayerBalanceSummary


def balance_layer_experts(
    freq: Sequence[float] | np.ndarray,
    cooccur: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    ep_size: int = 2,
    expert_bytes: Sequence[float] | np.ndarray | None = None,
    super_experts: Iterable[int] | None = None,
    layer_name: str = "layers.0.mlp.experts",
    weights: EPBalanceWeights | None = None,
    eval_topk_ids: np.ndarray | Sequence[Any] | None = None,
    eval_step_counts: np.ndarray | None = None,
    tokens_per_step: int = 1,
    eval_pairs_per_step: int = 24,
    eval_num_steps: int = 256,
    eval_seed: int = 0,
) -> LayerBalanceResult:
    """Compute a deterministic balanced `expert_id -> rank` partition for one MoE layer."""
    if not _is_strict_int(ep_size) or int(ep_size) < 2:
        raise ValueError(f"ep_size must be an integer >= 2, got {ep_size!r}")
    r_total = int(ep_size)

    f_vec = np.asarray(freq, dtype=np.float64)
    if f_vec.ndim != 1 or f_vec.shape[0] <= 0:
        raise ValueError(f"freq must be a non-empty 1D array, got shape {f_vec.shape}")
    if np.any(~np.isfinite(f_vec)) or np.any(f_vec < 0.0):
        raise ValueError("freq must contain finite non-negative numbers")

    e_total = int(f_vec.shape[0])
    if e_total % r_total != 0:
        raise ValueError(f"num_experts ({e_total}) must be divisible by ep_size ({r_total})")

    if cooccur is None:
        c_mat = np.zeros((e_total, e_total), dtype=np.float64)
    else:
        c_raw = np.asarray(cooccur, dtype=np.float64)
        if c_raw.shape != (e_total, e_total):
            raise ValueError(f"cooccur shape {c_raw.shape} != expected ({e_total}, {e_total})")
        if np.any(~np.isfinite(c_raw)) or np.any(c_raw < 0.0):
            raise ValueError("cooccur must contain finite non-negative numbers")
        c_mat = 0.5 * (c_raw + c_raw.T)
        np.fill_diagonal(c_mat, 0.0)

    if expert_bytes is None:
        b_vec = np.ones(e_total, dtype=np.float64)
    else:
        b_vec = np.asarray(expert_bytes, dtype=np.float64)
        if b_vec.shape != (e_total,):
            raise ValueError(f"expert_bytes shape {b_vec.shape} != expected ({e_total},)")
        if np.any(~np.isfinite(b_vec)) or np.any(b_vec < 0.0):
            raise ValueError("expert_bytes must contain finite non-negative numbers")

    supers = _normalize_super_experts(super_experts, e_total)
    super_set = set(supers)
    super_mask = np.zeros(e_total, dtype=np.bool_)
    if supers:
        super_mask[list(supers)] = True

    eff_weights = weights if weights is not None else EPBalanceWeights()

    f_sum = float(f_vec.sum())
    f_hat = (f_vec / f_sum) if f_sum > 0.0 else np.full(e_total, 1.0 / e_total, dtype=np.float64)

    b_sum = float(b_vec.sum())
    b_hat = (b_vec / b_sum) if b_sum > 0.0 else np.full(e_total, 1.0 / e_total, dtype=np.float64)

    # Dynamic weighted HBM byte-read cost per expert: frequency * physical bytes.
    d_raw = f_vec * b_vec if f_sum > 0.0 else b_vec.copy()
    d_sum = float(d_raw.sum())
    d_hat = (d_raw / d_sum) if d_sum > 0.0 else b_hat.copy()

    c_upper_sum = float(np.triu(c_mat, k=1).sum())
    if c_upper_sum > 0.0:
        c_pair_hat = c_mat / c_upper_sum
        b_sqrt = np.sqrt(np.maximum(b_hat, 1e-12))
        c_byte_raw = c_mat * (b_sqrt[:, None] * b_sqrt[None, :])
        cb_sum = float(np.triu(c_byte_raw, k=1).sum())
        c_byte_hat = (c_byte_raw / cb_sum) if cb_sum > 0.0 else c_pair_hat
        c_hat = 0.5 * c_pair_hat + 0.5 * c_byte_hat
    else:
        c_hat = np.zeros_like(c_mat)

    seq_tuple = default_sequential_expert_to_rank(e_total, r_total)
    seq_arr = np.asarray(seq_tuple, dtype=np.int64)
    obj_before = _compute_exact_objective(
        seq_arr,
        ep_size=r_total,
        f_hat=f_hat,
        d_hat=d_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        weights=eff_weights,
    )

    greedy_seed = _greedy_largest_cost_seed(
        num_experts=e_total,
        ep_size=r_total,
        f_hat=f_hat,
        d_hat=d_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        super_set=super_set,
        weights=eff_weights,
    )
    cand_greedy, swaps_greedy = _run_2opt_local_search(
        greedy_seed,
        ep_size=r_total,
        f_hat=f_hat,
        d_hat=d_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        super_mask=super_mask,
        weights=eff_weights,
    )
    obj_greedy = _compute_exact_objective(
        cand_greedy,
        ep_size=r_total,
        f_hat=f_hat,
        d_hat=d_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        weights=eff_weights,
    )

    seq_repaired = _repair_sequential_supers(seq_arr, ep_size=r_total, super_mask=super_mask)
    obj_seq_init = _compute_exact_objective(
        seq_repaired,
        ep_size=r_total,
        f_hat=f_hat,
        d_hat=d_hat,
        b_hat=b_hat,
        c_hat=c_hat,
        weights=eff_weights,
    )
    if obj_seq_init <= obj_greedy + 1e-9:
        cand_seq, swaps_seq = _run_2opt_local_search(
            seq_repaired,
            ep_size=r_total,
            f_hat=f_hat,
            d_hat=d_hat,
            b_hat=b_hat,
            c_hat=c_hat,
            super_mask=super_mask,
            weights=eff_weights,
        )
        obj_seq = _compute_exact_objective(
            cand_seq,
            ep_size=r_total,
            f_hat=f_hat,
            d_hat=d_hat,
            b_hat=b_hat,
            c_hat=c_hat,
            weights=eff_weights,
        )
    else:
        cand_seq, swaps_seq, obj_seq = cand_greedy, swaps_greedy, obj_greedy

    if obj_seq < obj_greedy - 1e-13:
        best_arr, best_obj, swaps_used = cand_seq, obj_seq, swaps_seq
    else:
        best_arr, best_obj, swaps_used = cand_greedy, obj_greedy, swaps_greedy

    best_tuple = validate_expert_to_rank_map(
        best_arr,
        num_experts=e_total,
        ep_size=r_total,
        super_experts=supers,
    )

    if eval_step_counts is not None:
        step_counts = np.asarray(eval_step_counts, dtype=np.float64)
    elif eval_topk_ids is not None:
        step_counts = steps_to_expert_counts(
            eval_topk_ids, e_total, tokens_per_step=tokens_per_step
        )
    else:
        step_counts = _synthesize_correlated_step_counts(
            f_vec,
            c_mat,
            pairs_per_step=eval_pairs_per_step,
            num_steps=eval_num_steps,
            seed=eval_seed,
        )

    skew_before = evaluate_partition_skew(
        seq_tuple,
        step_counts,
        num_experts=e_total,
        ep_size=r_total,
        expert_bytes=b_vec,
        super_experts=supers,
        cooccur=c_mat,
    )
    skew_after = evaluate_partition_skew(
        best_tuple,
        step_counts,
        num_experts=e_total,
        ep_size=r_total,
        expert_bytes=b_vec,
        super_experts=supers,
        cooccur=c_mat,
    )

    hit_before = tuple(
        float(x) for x in np.bincount(seq_arr, weights=f_hat, minlength=r_total).tolist()
    )
    hit_after = tuple(
        float(x) for x in np.bincount(best_arr, weights=f_hat, minlength=r_total).tolist()
    )
    d_before = tuple(
        float(x) for x in np.bincount(seq_arr, weights=d_hat, minlength=r_total).tolist()
    )
    d_after = tuple(
        float(x) for x in np.bincount(best_arr, weights=d_hat, minlength=r_total).tolist()
    )
    b_before = tuple(
        float(x) for x in np.bincount(seq_arr, weights=b_hat, minlength=r_total).tolist()
    )
    b_after = tuple(
        float(x) for x in np.bincount(best_arr, weights=b_hat, minlength=r_total).tolist()
    )
    s_before = tuple(int(np.sum(super_mask & (seq_arr == rk))) for rk in range(r_total))
    s_after = tuple(int(np.sum(super_mask & (best_arr == rk))) for rk in range(r_total))
    exp_per_rank = tuple(int(np.sum(best_arr == rk)) for rk in range(r_total))

    summary = LayerBalanceSummary(
        layer_name=layer_name,
        num_experts=e_total,
        ep_size=r_total,
        super_experts=supers,
        experts_per_rank=exp_per_rank,
        super_per_rank_before=s_before,
        super_per_rank_after=s_after,
        objective_before=obj_before,
        objective_after=best_obj,
        swaps_applied=swaps_used,
        same_rank_cooccur_before=skew_before.same_rank_cooccur_ratio,
        same_rank_cooccur_after=skew_after.same_rank_cooccur_ratio,
        rank_hit_shares_before=hit_before,
        rank_hit_shares_after=hit_after,
        rank_byte_read_shares_before=d_before,
        rank_byte_read_shares_after=d_after,
        rank_static_byte_shares_before=b_before,
        rank_static_byte_shares_after=b_after,
        before_p50_skew=skew_before.p50_pair_skew,
        before_p95_skew=skew_before.p95_pair_skew,
        after_p50_skew=skew_after.p50_pair_skew,
        after_p95_skew=skew_after.p95_pair_skew,
        before_p50_byte_skew=skew_before.p50_byte_skew,
        before_p95_byte_skew=skew_before.p95_byte_skew,
        after_p50_byte_skew=skew_after.p50_byte_skew,
        after_p95_byte_skew=skew_after.p95_byte_skew,
    )
    return LayerBalanceResult(
        layer_name=layer_name,
        expert_to_rank=best_tuple,
        summary=summary,
    )


@dataclass(frozen=True)
class EPBalancePlan:
    """Whole-model serializable `ep_balance_plan.json` container and lookup/validation helper."""

    ep_size: int
    ep_expert_to_rank: dict[str, tuple[int, ...]]
    layer_summaries: dict[str, LayerBalanceSummary] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = EP_BALANCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Strictly validate schema version, `ep_size`, and every layer's expert bijection."""
        if self.schema_version != EP_BALANCE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported ep_balance_plan schema_version {self.schema_version!r} "
                f"(expected {EP_BALANCE_SCHEMA_VERSION})"
            )
        if not _is_strict_int(self.ep_size) or int(self.ep_size) < 2:
            raise ValueError(f"EPBalancePlan.ep_size must be an integer >= 2, got {self.ep_size!r}")
        if not isinstance(self.ep_expert_to_rank, Mapping) or not self.ep_expert_to_rank:
            raise ValueError("EPBalancePlan.ep_expert_to_rank must be a non-empty layer mapping")

        for layer_name, rank_map in self.ep_expert_to_rank.items():
            if not isinstance(layer_name, str) or not layer_name.strip():
                raise ValueError(f"Invalid layer name {layer_name!r} in EPBalancePlan")
            if not isinstance(rank_map, (Sequence, Mapping, np.ndarray)) or isinstance(
                rank_map, (str, bytes, bytearray)
            ):
                raise ValueError(
                    f"Layer {layer_name!r} ep_expert_to_rank must be a sequence or mapping"
                )
            num_e = len(rank_map)
            if num_e <= 0:
                raise ValueError(f"Layer {layer_name!r} ep_expert_to_rank cannot be empty")
            summary = self.layer_summaries.get(layer_name)
            supers = summary.super_experts if summary is not None else None
            validate_expert_to_rank_map(
                rank_map,
                num_experts=num_e,
                ep_size=self.ep_size,
                super_experts=supers,
            )

    def resolve_layer_map(
        self,
        layer_name: str,
        *,
        num_experts: int | None = None,
        ep_size: int | None = None,
    ) -> tuple[int, ...] | None:
        """Look up and validate `expert_id -> rank` for `layer_name` if `ep_size` matches."""
        if ep_size is not None and int(ep_size) != self.ep_size:
            return None
        matched = match_layer_entry(layer_name, self.ep_expert_to_rank)
        if matched is None:
            return None
        matched_key, raw_map = matched
        expected_e = int(num_experts) if num_experts is not None else len(raw_map)
        summary = self.layer_summaries.get(matched_key)
        supers = summary.super_experts if summary is not None else None
        return validate_expert_to_rank_map(
            raw_map,
            num_experts=expected_e,
            ep_size=self.ep_size,
            super_experts=supers,
        )

    def aggregate_summary(self) -> dict[str, Any]:
        """Compute model-wide mean and worst-layer before/after skew metrics."""
        if not self.layer_summaries:
            return {"num_layers": len(self.ep_expert_to_rank), "ep_size": self.ep_size}
        items = list(self.layer_summaries.values())
        return {
            "num_layers": len(items),
            "ep_size": self.ep_size,
            "total_swaps_applied": int(sum(s.swaps_applied for s in items)),
            "mean_before_p50_skew": round(float(np.mean([s.before_p50_skew for s in items])), 6),
            "mean_after_p50_skew": round(float(np.mean([s.after_p50_skew for s in items])), 6),
            "mean_before_p95_skew": round(float(np.mean([s.before_p95_skew for s in items])), 6),
            "mean_after_p95_skew": round(float(np.mean([s.after_p95_skew for s in items])), 6),
            "max_before_p95_skew": round(float(np.max([s.before_p95_skew for s in items])), 6),
            "max_after_p95_skew": round(float(np.max([s.after_p95_skew for s in items])), 6),
            "mean_before_p95_byte_skew": round(
                float(np.mean([s.before_p95_byte_skew for s in items])), 6
            ),
            "mean_after_p95_byte_skew": round(
                float(np.mean([s.after_p95_byte_skew for s in items])), 6
            ),
            "mean_same_rank_cooccur_before": round(
                float(np.mean([s.same_rank_cooccur_before for s in items])), 6
            ),
            "mean_same_rank_cooccur_after": round(
                float(np.mean([s.same_rank_cooccur_after for s in items])), 6
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ep_size": self.ep_size,
            "ep_expert_to_rank": {
                layer: [int(rk) for rk in rank_map]
                for layer, rank_map in self.ep_expert_to_rank.items()
            },
            "aggregate_summary": self.aggregate_summary(),
            "layer_summaries": {
                layer: summary.to_dict() for layer, summary in self.layer_summaries.items()
            },
            "metadata": dict(self.metadata),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write plan JSON to `path` (or `<path>/ep_balance_plan.json` if `path` is a dir)."""
        target = Path(path)
        if target.exists() and target.is_dir():
            target = target / EP_BALANCE_PLAN_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EPBalancePlan:
        if not isinstance(data, Mapping):
            raise ValueError(f"EPBalancePlan JSON must be an object, got {type(data).__name__}")
        schema_ver = int(data.get("schema_version", EP_BALANCE_SCHEMA_VERSION))
        raw_ep_size = data.get("ep_size")
        if not _is_strict_int(raw_ep_size):
            raise ValueError(f"EPBalancePlan missing valid integer ep_size: {raw_ep_size!r}")
        ep_size = int(raw_ep_size)

        raw_maps = data.get("ep_expert_to_rank")
        if not isinstance(raw_maps, Mapping) or not raw_maps:
            raise ValueError("EPBalancePlan missing non-empty 'ep_expert_to_rank' mapping")

        raw_summaries = data.get("layer_summaries", {})
        summaries: dict[str, LayerBalanceSummary] = {}
        if isinstance(raw_summaries, Mapping):
            for lyr, s_dict in raw_summaries.items():
                if isinstance(s_dict, Mapping):
                    summaries[str(lyr)] = LayerBalanceSummary.from_dict(s_dict)

        normalized_maps: dict[str, tuple[int, ...]] = {}
        for lyr, lyr_map in raw_maps.items():
            lyr_str = str(lyr)
            if not isinstance(lyr_map, (Sequence, Mapping, np.ndarray)) or isinstance(
                lyr_map, (str, bytes, bytearray)
            ):
                raise ValueError(f"Invalid ep_expert_to_rank entry for layer {lyr_str!r}")
            if len(lyr_map) <= 0:
                raise ValueError(f"Empty ep_expert_to_rank entry for layer {lyr_str!r}")
            supers = summaries[lyr_str].super_experts if lyr_str in summaries else None
            normalized_maps[lyr_str] = validate_expert_to_rank_map(
                lyr_map,
                num_experts=len(lyr_map),
                ep_size=ep_size,
                super_experts=supers,
            )

        raw_meta = data.get("metadata", {})
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        return cls(
            ep_size=ep_size,
            ep_expert_to_rank=normalized_maps,
            layer_summaries=summaries,
            metadata=meta,
            schema_version=schema_ver,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> EPBalancePlan:
        """Load and validate an `EPBalancePlan` from a file path or checkpoint directory."""
        resolved = Path(path)
        if resolved.is_dir():
            resolved = resolved / EP_BALANCE_PLAN_FILENAME
        raw_data = json.loads(resolved.read_text(encoding="utf-8"))
        return cls.from_dict(raw_data)


@dataclass(frozen=True)
class LayerRoutingStatsInput:
    """Per-layer input bundle for `balance_model_experts`."""

    freq: Sequence[float] | np.ndarray
    cooccur: Sequence[Sequence[float]] | np.ndarray | None = None
    expert_bytes: Sequence[float] | np.ndarray | None = None
    super_experts: Iterable[int] | None = None
    eval_topk_ids: np.ndarray | Sequence[Any] | None = None
    eval_step_counts: np.ndarray | None = None
    tokens_per_step: int = 1


def balance_model_experts(
    layer_stats: Mapping[str, LayerRoutingStatsInput | Mapping[str, Any]],
    *,
    ep_size: int = 2,
    weights: EPBalanceWeights | None = None,
    metadata: Mapping[str, Any] | None = None,
    eval_pairs_per_step: int = 24,
    eval_num_steps: int = 256,
    eval_seed: int = 0,
) -> EPBalancePlan:
    """Solve balanced `expert_id -> rank` mappings across all MoE layers of a model."""
    if not layer_stats:
        raise ValueError("layer_stats must contain at least one MoE layer")

    maps: dict[str, tuple[int, ...]] = {}
    summaries: dict[str, LayerBalanceSummary] = {}

    for idx, (layer_name, raw_spec) in enumerate(layer_stats.items()):
        if isinstance(raw_spec, LayerRoutingStatsInput):
            res = balance_layer_experts(
                raw_spec.freq,
                raw_spec.cooccur,
                ep_size=ep_size,
                expert_bytes=raw_spec.expert_bytes,
                super_experts=raw_spec.super_experts,
                layer_name=layer_name,
                weights=weights,
                eval_topk_ids=raw_spec.eval_topk_ids,
                eval_step_counts=raw_spec.eval_step_counts,
                tokens_per_step=raw_spec.tokens_per_step,
                eval_pairs_per_step=eval_pairs_per_step,
                eval_num_steps=eval_num_steps,
                eval_seed=eval_seed + idx,
            )
        elif isinstance(raw_spec, Mapping):
            res = balance_layer_experts(
                raw_spec["freq"],
                raw_spec.get("cooccur"),
                ep_size=ep_size,
                expert_bytes=raw_spec.get("expert_bytes"),
                super_experts=raw_spec.get("super_experts"),
                layer_name=layer_name,
                weights=weights,
                eval_topk_ids=raw_spec.get("eval_topk_ids"),
                eval_step_counts=raw_spec.get("eval_step_counts"),
                tokens_per_step=int(raw_spec.get("tokens_per_step", 1)),
                eval_pairs_per_step=eval_pairs_per_step,
                eval_num_steps=eval_num_steps,
                eval_seed=eval_seed + idx,
            )
        else:
            raise ValueError(
                f"Unsupported layer_stats value for {layer_name!r}: {type(raw_spec).__name__}"
            )
        maps[layer_name] = res.expert_to_rank
        summaries[layer_name] = res.summary

    return EPBalancePlan(
        ep_size=ep_size,
        ep_expert_to_rank=maps,
        layer_summaries=summaries,
        metadata=dict(metadata) if metadata is not None else {},
    )


def simulate_clustered_zipf_moe_routes(
    *,
    num_steps: int,
    tokens_per_step: int,
    num_experts: int = 128,
    top_k: int = 8,
    super_experts: Sequence[int] = (5, 19),
    num_clusters: int = 16,
    zipf_alpha: float = 0.85,
    cluster_boost: float = 28.0,
    index_locality_bias: float = 1.35,
    super_hit_prob: float = 0.28,
    mtp_tree_stickiness: float = 0.85,
    mtp_group_size: int = 3,
    backbone_base_bytes: float = 3.78e6,
    super_bytes: float = 11.89e6,
    seed: int = 2026,
    route_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic MoE routing traces `[num_steps, M, top_k]` and `expert_bytes[E]`.

    `seed` fixes the layer's structural expert identities (`expert_bytes`, Zipf popularity,
    and semantic co-occurrence cliques), while `route_seed` (defaulting to `seed + 10007`)
    drives the prompt/token sampling stream so calibration and held-out evaluation traces
    share the exact same MoE layer weights without train/test leakage.
    """
    if num_experts < top_k or top_k <= 0:
        raise ValueError(f"Expected 0 < top_k <= num_experts, got top_k={top_k}, E={num_experts}")

    layer_rng = np.random.default_rng(seed)
    supers = _normalize_super_experts(super_experts, num_experts)
    super_set = set(supers)

    # Physical per-expert compressed weight size (bytes): BF16 Super vs escape_int7 Backbone
    # with realistic +-6% tail escape-rate variance across backbone experts.
    jitter = layer_rng.uniform(0.94, 1.06, size=num_experts)
    expert_bytes = backbone_base_bytes * jitter
    for s_eid in supers:
        expert_bytes[s_eid] = super_bytes

    # Partition experts into semantic co-occurrence cliques (e.g. code syntax, prose grammar,
    # VQA spatial blocks) with Zipf cluster popularity and checkpoint index-locality bias.
    eff_clusters = max(1, min(int(num_clusters), num_experts))
    clique_size = max(top_k + 2, num_experts // eff_clusters)
    cluster_members: list[np.ndarray] = []
    for c_idx in range(eff_clusters):
        start = (c_idx * (num_experts // eff_clusters)) % num_experts
        members = (np.arange(clique_size) + start) % num_experts
        cluster_members.append(members)

    # Smooth within-clique expert affinity + mild Zipf background & lower-half locality drift.
    half = num_experts // 2
    intra_rank = (np.arange(num_experts) % max(num_experts // eff_clusters, 1)) + 1
    locality_mult = np.where(np.arange(num_experts) < half, index_locality_bias, 1.0)
    base_weights = (1.0 / (intra_rank.astype(np.float64) ** 0.55)) * locality_mult

    cluster_probs = 1.0 / (np.arange(1, eff_clusters + 1, dtype=np.float64) ** zipf_alpha)
    cluster_probs /= cluster_probs.sum()

    # Precompute normalized per-cluster sampling distributions over non-super experts.
    cluster_expert_probs: list[np.ndarray] = []
    for c_idx in range(eff_clusters):
        w = base_weights.copy()
        w[cluster_members[c_idx]] *= cluster_boost
        for s_eid in supers:
            w[s_eid] = 0.0
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            w = np.where(np.isin(np.arange(num_experts), list(super_set)), 0.0, 1.0)
            w_sum = float(w.sum())
        cluster_expert_probs.append(w / w_sum)

    stream_rng = np.random.default_rng(seed + 10007 if route_seed is None else route_seed)
    routes = np.empty((num_steps, tokens_per_step, top_k), dtype=np.int32)
    eff_mtp_group = max(1, int(mtp_group_size))

    for step in range(num_steps):
        req_cluster = int(stream_rng.choice(eff_clusters, p=cluster_probs))
        for tok in range(tokens_per_step):
            # In batched MTP (e.g. M=24 = B=8 requests x 3 MTP tokens), each 3-token draft
            # tree corresponds to an independent request sharing temporal stickiness.
            if tok > 0 and (tok % eff_mtp_group) == 0:
                req_cluster = int(stream_rng.choice(eff_clusters, p=cluster_probs))
            if (tok % eff_mtp_group) == 0 or stream_rng.random() < mtp_tree_stickiness:
                c_id = req_cluster
            else:
                c_id = int(stream_rng.choice(eff_clusters, p=cluster_probs))

            chosen: list[int] = []
            for s_eid in supers:
                if len(chosen) < top_k and stream_rng.random() < super_hit_prob:
                    chosen.append(s_eid)

            rem = top_k - len(chosen)
            if rem > 0:
                picks = stream_rng.choice(
                    num_experts,
                    size=rem,
                    replace=False,
                    p=cluster_expert_probs[c_id],
                )
                chosen.extend(int(x) for x in picks.tolist())

            routes[step, tok, :] = np.asarray(chosen[:top_k], dtype=np.int32)

    return routes, expert_bytes


__all__ = [
    "EP_BALANCE_PLAN_FILENAME",
    "EP_BALANCE_SCHEMA_VERSION",
    "EPBalancePlan",
    "EPBalanceWeights",
    "LayerBalanceResult",
    "LayerBalanceSummary",
    "LayerRoutingStatsInput",
    "PartitionSkewMetrics",
    "balance_layer_experts",
    "balance_model_experts",
    "canonical_moe_layer_key",
    "collect_routing_stats",
    "default_sequential_expert_to_rank",
    "evaluate_partition_skew",
    "match_layer_entry",
    "owned_experts_for_rank",
    "random_balanced_expert_to_rank",
    "simulate_clustered_zipf_moe_routes",
    "steps_to_expert_counts",
    "validate_expert_to_rank_map",
]
