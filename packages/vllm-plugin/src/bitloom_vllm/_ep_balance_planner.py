"""Offline Expert Parallelism (`EP >= 2`) routing stats, metrics & 2-opt solver helpers.

Internal module split out of :mod:`bitloom_vllm.ep_balance` to keep every file
compact and modular. Public and backward-compatible imports are re-exported
from :mod:`bitloom_vllm.ep_balance`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

EP_BALANCE_PLAN_FILENAME = "ep_balance_plan.json"
EP_BALANCE_SCHEMA_VERSION = 1

_MOE_CANONICAL_RE = re.compile(r"(?:^|\.)(layers\.\d+(?:\..+)?)$")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _parse_expert_key(raw_key: Any) -> int:
    if _is_strict_int(raw_key):
        return int(raw_key)
    if isinstance(raw_key, str):
        stripped = raw_key.strip()
        if stripped.isdigit() and (len(stripped) == 1 or not stripped.startswith("0")):
            return int(stripped)
    raise ValueError(
        f"Invalid expert_id key {raw_key!r} in ep_expert_to_rank (expected canonical int)"
    )


def canonical_moe_layer_key(layer_name: str) -> str:
    """Extract canonical `layers.<idx>...` tail if present, else strip leading/trailing dots."""
    clean = layer_name.strip().strip(".")
    match = _MOE_CANONICAL_RE.search(clean)
    if match is not None:
        return match.group(1)
    return clean


def _dot_prefix_related(a: str, b: str) -> bool:
    return a == b or a.startswith(f"{b}.") or b.startswith(f"{a}.")


def match_layer_entry(layer_name: str, table: Mapping[str, Any]) -> tuple[str, Any] | None:
    """Resolve `layer_name` against a layer-keyed mapping across HF and vLLM module prefixes.

    Uses strict dot-boundary matching so `layers.1` never collides with `layers.10`..`layers.19`.
    """
    if not table:
        return None
    if layer_name in table:
        return layer_name, table[layer_name]

    clean_query = layer_name.strip().strip(".")
    if clean_query in table:
        return clean_query, table[clean_query]

    best_key: str | None = None
    best_len = -1
    for cand_key in table:
        clean_cand = str(cand_key).strip().strip(".")
        if not clean_cand:
            continue
        if _dot_prefix_related(clean_query, clean_cand) and len(clean_cand) > best_len:
            best_key = cand_key
            best_len = len(clean_cand)
    if best_key is not None:
        return best_key, table[best_key]

    query_match = _MOE_CANONICAL_RE.search(clean_query)
    if query_match is not None:
        query_tail = query_match.group(1)
        best_tail_len = -1
        for cand_key in table:
            cand_match = _MOE_CANONICAL_RE.search(str(cand_key).strip().strip("."))
            if cand_match is None:
                continue
            cand_tail = cand_match.group(1)
            if _dot_prefix_related(query_tail, cand_tail) and len(cand_tail) > best_tail_len:
                best_key = cand_key
                best_tail_len = len(cand_tail)
        if best_key is not None:
            return best_key, table[best_key]

    return None


def _normalize_super_experts(
    super_experts: Iterable[int] | None, num_experts: int
) -> tuple[int, ...]:
    if super_experts is None:
        return ()
    seen: set[int] = set()
    for raw in super_experts:
        if not _is_strict_int(raw):
            raise ValueError(f"super_experts elements must be integers, got {raw!r}")
        eid = int(raw)
        if not (0 <= eid < num_experts):
            raise ValueError(f"Super expert id {eid} out of range [0, {num_experts})")
        seen.add(eid)
    return tuple(sorted(seen))


def default_sequential_expert_to_rank(num_experts: int, ep_size: int) -> tuple[int, ...]:
    """Return the default contiguous block assignment `[0..local_e-1] -> 0`, etc."""
    if not _is_strict_int(num_experts) or int(num_experts) <= 0:
        raise ValueError(f"num_experts must be a positive integer, got {num_experts!r}")
    if not _is_strict_int(ep_size) or int(ep_size) < 1:
        raise ValueError(f"ep_size must be an integer >= 1, got {ep_size!r}")
    e_total = int(num_experts)
    r_total = int(ep_size)
    if e_total % r_total != 0:
        raise ValueError(f"num_experts ({e_total}) must be divisible by ep_size ({r_total})")
    local_e = e_total // r_total
    return tuple(eid // local_e for eid in range(e_total))


def random_balanced_expert_to_rank(
    num_experts: int,
    ep_size: int,
    *,
    seed: int = 0,
    disperse_supers: bool = False,
    super_experts: Iterable[int] | None = None,
) -> tuple[int, ...]:
    """Build a uniform random capacity-balanced `expert_id -> rank` assignment."""
    base = list(default_sequential_expert_to_rank(num_experts, ep_size))
    rng = np.random.default_rng(seed)
    e_total = int(num_experts)
    r_total = int(ep_size)

    if not disperse_supers or super_experts is None:
        perm = rng.permutation(e_total)
        out = [0] * e_total
        for pos, eid in enumerate(perm.tolist()):
            out[int(eid)] = base[pos]
        return tuple(out)

    supers = _normalize_super_experts(super_experts, e_total)
    super_set = set(supers)
    local_e = e_total // r_total
    rank_counts = [0] * r_total
    out = [-1] * e_total

    super_perm = [supers[i] for i in rng.permutation(len(supers)).tolist()]
    rank_order = rng.permutation(r_total).tolist()
    for idx, eid in enumerate(super_perm):
        rk = int(rank_order[idx % r_total])
        out[eid] = rk
        rank_counts[rk] += 1

    rem_slots: list[int] = []
    for rk in range(r_total):
        rem_slots.extend([rk] * (local_e - rank_counts[rk]))
    rng.shuffle(rem_slots)
    backbones = [eid for eid in range(e_total) if eid not in super_set]
    for eid, rk in zip(backbones, rem_slots, strict=True):
        out[eid] = rk
    return tuple(out)


def validate_expert_to_rank_map(
    expert_to_rank: Sequence[int] | Mapping[Any, Any] | np.ndarray,
    *,
    num_experts: int,
    ep_size: int,
    super_experts: Iterable[int] | None = None,
) -> tuple[int, ...]:
    """Validate strict balanced bijection `{0..E-1} <-> {(rank, local_slot)}` and return tuple."""
    if not _is_strict_int(num_experts) or int(num_experts) <= 0:
        raise ValueError(f"num_experts must be a positive integer, got {num_experts!r}")
    if not _is_strict_int(ep_size) or int(ep_size) < 1:
        raise ValueError(f"ep_size must be an integer >= 1, got {ep_size!r}")
    e_total = int(num_experts)
    r_total = int(ep_size)
    if e_total % r_total != 0:
        raise ValueError(
            f"num_experts ({e_total}) must be divisible by ep_size ({r_total}) "
            "for balanced EP partitioning"
        )

    rank_list = [-1] * e_total

    if isinstance(expert_to_rank, Mapping):
        if len(expert_to_rank) != e_total:
            raise ValueError(
                f"ep_expert_to_rank mapping length {len(expert_to_rank)} != num_experts ({e_total})"
            )
        seen_eids: set[int] = set()
        for raw_k, raw_v in expert_to_rank.items():
            eid = _parse_expert_key(raw_k)
            if not (0 <= eid < e_total):
                raise ValueError(f"ep_expert_to_rank expert_id {eid} out of range [0, {e_total})")
            if eid in seen_eids:
                raise ValueError(f"Duplicate expert_id {eid} in ep_expert_to_rank mapping")
            if not _is_strict_int(raw_v):
                raise ValueError(f"ep_expert_to_rank[{eid}] must be an integer rank, got {raw_v!r}")
            rk = int(raw_v)
            if not (0 <= rk < r_total):
                raise ValueError(f"ep_expert_to_rank[{eid}]={rk} out of range [0, {r_total})")
            seen_eids.add(eid)
            rank_list[eid] = rk
        if len(seen_eids) != e_total:
            raise ValueError("ep_expert_to_rank keys do not form a bijection over 0..num_experts-1")
    elif isinstance(expert_to_rank, np.ndarray):
        if expert_to_rank.ndim != 1:
            raise ValueError(
                f"ep_expert_to_rank ndarray must be 1D, got shape {expert_to_rank.shape}"
            )
        if not np.issubdtype(expert_to_rank.dtype, np.integer) or expert_to_rank.dtype == np.bool_:
            raise ValueError(
                f"ep_expert_to_rank ndarray must have integer dtype, got {expert_to_rank.dtype}"
            )
        arr_len = int(expert_to_rank.shape[0])
        if arr_len != e_total:
            raise ValueError(f"ep_expert_to_rank length {arr_len} != num_experts ({e_total})")
        for eid, rk in enumerate(expert_to_rank.tolist()):
            rk_i = int(rk)
            if not (0 <= rk_i < r_total):
                raise ValueError(f"ep_expert_to_rank[{eid}]={rk_i} out of range [0, {r_total})")
            rank_list[eid] = rk_i
    elif isinstance(expert_to_rank, Sequence) and not isinstance(
        expert_to_rank, (str, bytes, bytearray)
    ):
        if len(expert_to_rank) != e_total:
            raise ValueError(
                f"ep_expert_to_rank length {len(expert_to_rank)} != num_experts ({e_total})"
            )
        for eid, raw_v in enumerate(expert_to_rank):
            if not _is_strict_int(raw_v):
                raise ValueError(f"ep_expert_to_rank[{eid}] must be an integer rank, got {raw_v!r}")
            rk = int(raw_v)
            if not (0 <= rk < r_total):
                raise ValueError(f"ep_expert_to_rank[{eid}]={rk} out of range [0, {r_total})")
            rank_list[eid] = rk
    else:
        raise ValueError(
            f"Unsupported ep_expert_to_rank container type: {type(expert_to_rank).__name__}"
        )

    local_target = e_total // r_total
    rank_counts = [0] * r_total
    slot_bijection: set[tuple[int, int]] = set()
    for rk in rank_list:
        local_slot = rank_counts[rk]
        rank_counts[rk] += 1
        slot_bijection.add((rk, local_slot))

    if any(cnt != local_target for cnt in rank_counts) or len(slot_bijection) != e_total:
        raise ValueError(
            f"Unbalanced ep_expert_to_rank: rank counts {rank_counts} != expected "
            f"{local_target} experts per rank (num_experts={e_total}, ep_size={r_total})"
        )

    if super_experts is not None:
        supers = _normalize_super_experts(super_experts, e_total)
        if supers:
            s_counts = [0] * r_total
            for s_eid in supers:
                s_counts[rank_list[s_eid]] += 1
            if max(s_counts) - min(s_counts) > 1:
                raise ValueError(
                    f"Super Experts {supers} are unevenly distributed across ranks: "
                    f"per-rank counts {s_counts} (ep_size={r_total})"
                )

    return tuple(rank_list)


def owned_experts_for_rank(
    expert_to_rank: Sequence[int] | Mapping[Any, Any] | np.ndarray,
    *,
    num_experts: int,
    ep_size: int,
    ep_rank: int,
) -> tuple[int, ...]:
    """Return sorted global expert IDs assigned to `ep_rank` after strict bijection validation."""
    if not _is_strict_int(ep_rank) or not (0 <= int(ep_rank) < int(ep_size)):
        raise ValueError(f"ep_rank {ep_rank!r} out of range [0, {ep_size})")
    validated = validate_expert_to_rank_map(
        expert_to_rank,
        num_experts=num_experts,
        ep_size=ep_size,
    )
    target_rank = int(ep_rank)
    return tuple(eid for eid, rk in enumerate(validated) if rk == target_rank)


def steps_to_expert_counts(
    topk_ids: np.ndarray | Sequence[Any],
    num_experts: int,
    *,
    tokens_per_step: int = 1,
) -> np.ndarray:
    """Convert `[total_tokens, top_k]` or `[num_steps, M, top_k]` routes into `[num_steps, E]`.

    Negative or `>= num_experts` padding slots are ignored without affecting valid pair counts.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if tokens_per_step <= 0:
        raise ValueError(f"tokens_per_step must be positive, got {tokens_per_step}")

    arr = np.asarray(topk_ids, dtype=np.int64)
    if arr.ndim == 3:
        num_steps, m_tok, top_k = arr.shape
        step_slots = arr.reshape(num_steps, m_tok * top_k)
    elif arr.ndim == 2:
        total_tokens, top_k = arr.shape
        if total_tokens % tokens_per_step != 0:
            raise ValueError(
                f"total_tokens ({total_tokens}) must be divisible by "
                f"tokens_per_step ({tokens_per_step})"
            )
        num_steps = total_tokens // tokens_per_step
        step_slots = arr.reshape(num_steps, tokens_per_step * top_k)
    else:
        raise ValueError(f"topk_ids must be 2D or 3D, got shape {arr.shape}")

    if num_steps == 0:
        return np.zeros((0, num_experts), dtype=np.float64)

    valid_mask = (step_slots >= 0) & (step_slots < num_experts)
    step_ids = np.broadcast_to(np.arange(num_steps, dtype=np.int64)[:, None], step_slots.shape)
    flat_offsets = step_ids[valid_mask] * num_experts + step_slots[valid_mask]
    flat_counts = np.bincount(flat_offsets, minlength=num_steps * num_experts)
    return flat_counts.reshape(num_steps, num_experts).astype(np.float64)


def collect_routing_stats(
    topk_ids: np.ndarray | Sequence[Any],
    num_experts: int,
    *,
    tokens_per_step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(freq[E], cooccur[E, E])` from representative 2D/3D routing traces.

    `cooccur[i, j]` (`i != j`) measures the step-level pair co-occurrence `sum_t c_{t,i} * c_{t,j}`
    across synchronized MoE steps of `tokens_per_step` tokens (e.g. `M=3` for `MTP=2`).
    """
    counts = steps_to_expert_counts(topk_ids, num_experts, tokens_per_step=tokens_per_step)
    freq = counts.sum(axis=0, dtype=np.float64)
    cooccur = counts.T @ counts
    np.fill_diagonal(cooccur, 0.0)
    return freq, cooccur


@dataclass(frozen=True)
class EPBalanceWeights:
    """Hyperparameters governing the joint EP load-balancing objective and 2-opt search."""

    freq_weight: float = 1.0
    byte_weight: float = 1.0
    cooccur_weight: float = 1.5
    static_byte_weight: float = 0.25
    max_2opt_iters: int = 256


@dataclass(frozen=True)
class PartitionSkewMetrics:
    """Empirical straggler & balance statistics for an `expert_id -> rank` partition."""

    p50_pair_skew: float
    p95_pair_skew: float
    p99_pair_skew: float
    mean_pair_skew: float
    max_pair_skew: float
    p50_byte_skew: float
    p95_byte_skew: float
    mean_byte_skew: float
    super_rank_hit_skew: float
    super_single_card_rate: float
    same_rank_cooccur_ratio: float
    rank_hit_shares: tuple[float, ...]
    rank_static_byte_shares: tuple[float, ...]


def _same_rank_cooccur_ratio(rank_arr: np.ndarray, cooccur: np.ndarray) -> float:
    c_mat = np.asarray(cooccur, dtype=np.float64)
    upper_total = float(np.triu(c_mat, k=1).sum())
    if upper_total <= 0.0:
        return 0.0
    same_mask = rank_arr[:, None] == rank_arr[None, :]
    same_upper = float(np.triu(c_mat * same_mask, k=1).sum())
    return same_upper / upper_total


def evaluate_partition_skew(
    expert_to_rank: Sequence[int] | Mapping[Any, Any] | np.ndarray,
    steps_input: np.ndarray | Sequence[Any],
    *,
    num_experts: int,
    ep_size: int = 2,
    tokens_per_step: int = 1,
    expert_bytes: Sequence[float] | np.ndarray | None = None,
    super_experts: Iterable[int] = (),
    cooccur: np.ndarray | None = None,
) -> PartitionSkewMetrics:
    """Evaluate P50/P95/P99 straggler skew `max_rank_load / mean_rank_load` on step traces.

    `steps_input` may be either pre-aggregated `[num_steps, num_experts]` expert counts
    or raw 2D/3D `topk_ids` (converted via `steps_to_expert_counts`).
    """
    validated = validate_expert_to_rank_map(
        expert_to_rank, num_experts=num_experts, ep_size=ep_size
    )
    rank_arr = np.asarray(validated, dtype=np.int64)
    raw_arr = np.asarray(steps_input)
    if (
        raw_arr.ndim == 2
        and raw_arr.shape[1] == num_experts
        and np.issubdtype(raw_arr.dtype, np.floating)
    ):
        counts = raw_arr.astype(np.float64, copy=False)
    else:
        counts = steps_to_expert_counts(raw_arr, num_experts, tokens_per_step=tokens_per_step)

    b_vec = (
        np.ones(num_experts, dtype=np.float64)
        if expert_bytes is None
        else np.asarray(expert_bytes, dtype=np.float64)
    )
    if b_vec.shape != (num_experts,) or np.any(~np.isfinite(b_vec)) or np.any(b_vec < 0):
        raise ValueError(f"expert_bytes must be finite non-negative shape ({num_experts},)")

    # Build [E, R] one-hot indicator matrix for fast vectorized per-step rank aggregation.
    rank_onehot = np.zeros((num_experts, ep_size), dtype=np.float64)
    rank_onehot[np.arange(num_experts), rank_arr] = 1.0

    if counts.shape[0] == 0:
        uniform_share = tuple(1.0 / ep_size for _ in range(ep_size))
        return PartitionSkewMetrics(
            p50_pair_skew=1.0,
            p95_pair_skew=1.0,
            p99_pair_skew=1.0,
            mean_pair_skew=1.0,
            max_pair_skew=1.0,
            p50_byte_skew=1.0,
            p95_byte_skew=1.0,
            mean_byte_skew=1.0,
            super_rank_hit_skew=1.0,
            super_single_card_rate=0.0,
            same_rank_cooccur_ratio=0.0,
            rank_hit_shares=uniform_share,
            rank_static_byte_shares=uniform_share,
        )

    step_rank_pairs = counts @ rank_onehot  # [T, R]
    mean_pairs = step_rank_pairs.mean(axis=1)
    max_pairs = step_rank_pairs.max(axis=1)
    pair_skews = np.where(mean_pairs > 0.0, max_pairs / np.maximum(mean_pairs, 1e-12), 1.0)

    # Unique active-expert HBM weight read bytes per step + marginal per-pair compute weight.
    active_mask = (counts > 0.0).astype(np.float64)
    mean_b = float(np.mean(b_vec)) if float(np.sum(b_vec)) > 0.0 else 1.0
    step_byte_cost = active_mask * b_vec[None, :] + 0.05 * mean_b * counts
    step_rank_bytes = step_byte_cost @ rank_onehot
    mean_bytes = step_rank_bytes.mean(axis=1)
    max_bytes = step_rank_bytes.max(axis=1)
    byte_skews = np.where(mean_bytes > 0.0, max_bytes / np.maximum(mean_bytes, 1e-12), 1.0)

    supers = _normalize_super_experts(super_experts, num_experts)
    if supers:
        s_idx = np.asarray(supers, dtype=np.int64)
        s_counts = counts[:, s_idx]  # [T, m_s]
        s_onehot = rank_onehot[s_idx, :]  # [m_s, R]
        step_s_rank = s_counts @ s_onehot  # [T, R]
        total_s_per_rank = step_s_rank.sum(axis=0)
        mean_total_s = float(total_s_per_rank.mean())
        super_rank_hit_skew = (
            float(total_s_per_rank.max() / mean_total_s) if mean_total_s > 0.0 else 1.0
        )
        # Steps where >= 2 super slots fire: fraction where 100% of super hits land on 1 card.
        step_s_sum = step_s_rank.sum(axis=1)
        multi_s_mask = step_s_sum >= 2.0
        if np.any(multi_s_mask):
            single_card = step_s_rank[multi_s_mask].max(axis=1) == step_s_sum[multi_s_mask]
            super_single_card_rate = float(np.mean(single_card))
        else:
            any_s_mask = step_s_sum >= 1.0
            if np.any(any_s_mask) and len(supers) >= ep_size:
                # Fallback if steps only ever hit 1 super at a time: measure cumulative imbalance.
                super_single_card_rate = float(
                    max(0.0, (super_rank_hit_skew - 1.0) / max(ep_size - 1, 1))
                )
            else:
                super_single_card_rate = 0.0
    else:
        super_rank_hit_skew = 1.0
        super_single_card_rate = 0.0

    if cooccur is None:
        eff_cooccur = counts.T @ counts
        np.fill_diagonal(eff_cooccur, 0.0)
    else:
        eff_cooccur = cooccur
    cooccur_ratio = _same_rank_cooccur_ratio(rank_arr, eff_cooccur)

    total_hits_per_rank = step_rank_pairs.sum(axis=0)
    total_hits = float(total_hits_per_rank.sum())
    hit_shares = (
        tuple(float(x / total_hits) for x in total_hits_per_rank.tolist())
        if total_hits > 0.0
        else tuple(1.0 / ep_size for _ in range(ep_size))
    )

    static_bytes_per_rank = b_vec @ rank_onehot
    total_static_bytes = float(static_bytes_per_rank.sum())
    byte_shares = (
        tuple(float(x / total_static_bytes) for x in static_bytes_per_rank.tolist())
        if total_static_bytes > 0.0
        else tuple(1.0 / ep_size for _ in range(ep_size))
    )

    return PartitionSkewMetrics(
        p50_pair_skew=float(np.percentile(pair_skews, 50)),
        p95_pair_skew=float(np.percentile(pair_skews, 95)),
        p99_pair_skew=float(np.percentile(pair_skews, 99)),
        mean_pair_skew=float(np.mean(pair_skews)),
        max_pair_skew=float(np.max(pair_skews)),
        p50_byte_skew=float(np.percentile(byte_skews, 50)),
        p95_byte_skew=float(np.percentile(byte_skews, 95)),
        mean_byte_skew=float(np.mean(byte_skews)),
        super_rank_hit_skew=super_rank_hit_skew,
        super_single_card_rate=super_single_card_rate,
        same_rank_cooccur_ratio=cooccur_ratio,
        rank_hit_shares=hit_shares,
        rank_static_byte_shares=byte_shares,
    )


def _synthesize_correlated_step_counts(
    freq: np.ndarray,
    cooccur: np.ndarray,
    *,
    pairs_per_step: int = 24,
    num_steps: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically sample `[num_steps, E]` correlated step counts from `(freq, cooccur)`.

    Used when callers provide summary `(freq, cooccur)` matrices without raw `topk_ids` traces
    so `LayerBalanceSummary` always reports deterministic before/after P50/P95 skew ratios.
    """
    e_total = int(freq.shape[0])
    p_total = max(1, int(pairs_per_step))
    t_total = max(1, int(num_steps))

    f_sum = float(freq.sum())
    if f_sum <= 0.0:
        base_prob = np.full(e_total, 1.0 / e_total, dtype=np.float64)
    else:
        base_prob = freq / f_sum

    row_sums = cooccur.sum(axis=1, keepdims=True)
    cond = np.where(row_sums > 0.0, cooccur / np.maximum(row_sums, 1e-12), 0.0)
    has_cooccur = float(cooccur.sum()) > 0.0

    rng = np.random.default_rng(seed)
    counts = np.zeros((t_total, e_total), dtype=np.float64)

    top_k = min(8, e_total, p_total)
    num_tokens = max(1, (p_total + top_k - 1) // top_k)
    rem_total = p_total

    step_boost = np.zeros((t_total, e_total), dtype=np.float64)
    rows_idx = np.arange(t_total, dtype=np.int64)

    for tok in range(num_tokens):
        k_this = min(top_k, rem_total)
        if k_this <= 0:
            break
        rem_total -= k_this
        chosen_mask = np.zeros((t_total, e_total), dtype=np.bool_)

        for slot in range(k_this):
            if has_cooccur and (slot > 0 or tok > 0):
                denom = float(max(slot + tok * top_k, 1))
                weights = 0.25 * base_prob[None, :] + 0.75 * (step_boost / denom)
            else:
                weights = np.broadcast_to(base_prob[None, :], (t_total, e_total)).copy()

            weights[chosen_mask] = 0.0
            w_sums = weights.sum(axis=1, keepdims=True)
            zero_rows = (w_sums <= 1e-15).reshape(-1)
            if np.any(zero_rows):
                fallback = (~chosen_mask[zero_rows]).astype(np.float64)
                f_sums = np.maximum(fallback.sum(axis=1, keepdims=True), 1e-12)
                weights[zero_rows] = fallback / f_sums
                w_sums = weights.sum(axis=1, keepdims=True)

            cdf = np.cumsum(weights / w_sums, axis=1)
            cdf[:, -1] = 1.0
            u = rng.random((t_total, 1))
            picked = np.clip((u > cdf).sum(axis=1), 0, e_total - 1)

            chosen_mask[rows_idx, picked] = True
            counts[rows_idx, picked] += 1.0
            if has_cooccur:
                step_boost += cond[picked]

    return counts


def _variance_balance_scale(ep_size: int) -> float:
    """Dimensionless scale aligning quadratic rank-share variance with linear co-occurrence."""
    return 25.0 * float(ep_size * ep_size)


def _compute_exact_objective(
    rank_arr: np.ndarray,
    *,
    ep_size: int,
    f_hat: np.ndarray,
    d_hat: np.ndarray,
    b_hat: np.ndarray,
    c_hat: np.ndarray,
    weights: EPBalanceWeights,
) -> float:
    target = 1.0 / ep_size
    v_scale = _variance_balance_scale(ep_size)
    f_r = np.bincount(rank_arr, weights=f_hat, minlength=ep_size)
    d_r = np.bincount(rank_arr, weights=d_hat, minlength=ep_size)
    b_r = np.bincount(rank_arr, weights=b_hat, minlength=ep_size)

    j_freq = v_scale * float(np.sum((f_r - target) ** 2))
    j_byte = v_scale * float(
        np.sum((d_r - target) ** 2) + weights.static_byte_weight * np.sum((b_r - target) ** 2)
    )
    same_mask = rank_arr[:, None] == rank_arr[None, :]
    j_cooccur = float(np.triu(c_hat * same_mask, k=1).sum())
    return (
        weights.freq_weight * j_freq
        + weights.byte_weight * j_byte
        + weights.cooccur_weight * j_cooccur
    )


def _greedy_largest_cost_seed(
    *,
    num_experts: int,
    ep_size: int,
    f_hat: np.ndarray,
    d_hat: np.ndarray,
    b_hat: np.ndarray,
    c_hat: np.ndarray,
    super_set: set[int],
    weights: EPBalanceWeights,
) -> np.ndarray:
    """Phase 1: deterministic largest-cost-first greedy assignment with strict super dispersion."""
    local_cap = num_experts // ep_size
    target = 1.0 / ep_size
    v_scale = _variance_balance_scale(ep_size)

    c_deg = c_hat.sum(axis=1)
    priority = (
        weights.freq_weight * f_hat
        + weights.byte_weight * (d_hat + weights.static_byte_weight * b_hat)
        + weights.cooccur_weight * c_deg
    )

    supers = sorted(super_set, key=lambda e: (-float(priority[e]), e))
    backbones = sorted(
        (e for e in range(num_experts) if e not in super_set),
        key=lambda e: (-float(priority[e]), e),
    )

    rank_arr = np.full(num_experts, -1, dtype=np.int64)
    counts = [0] * ep_size
    super_counts = [0] * ep_size
    f_r = np.zeros(ep_size, dtype=np.float64)
    d_r = np.zeros(ep_size, dtype=np.float64)
    b_r = np.zeros(ep_size, dtype=np.float64)
    cooccur_to_rank = np.zeros((ep_size, num_experts), dtype=np.float64)

    def _place(eid: int, candidate_ranks: list[int], *, is_super: bool) -> None:
        fe = float(f_hat[eid])
        de = float(d_hat[eid])
        be = float(b_hat[eid])
        best_key: tuple[float, int, int] | None = None
        best_rk = candidate_ranks[0]
        for rk in candidate_ranks:
            df = v_scale * ((f_r[rk] + fe - target) ** 2 - (f_r[rk] - target) ** 2)
            dd = v_scale * ((d_r[rk] + de - target) ** 2 - (d_r[rk] - target) ** 2)
            db = v_scale * ((b_r[rk] + be - target) ** 2 - (b_r[rk] - target) ** 2)
            dc = float(cooccur_to_rank[rk, eid])
            delta = (
                weights.freq_weight * df
                + weights.byte_weight * (dd + weights.static_byte_weight * db)
                + weights.cooccur_weight * dc
            )
            cand_key = (round(delta, 15), counts[rk], rk)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_rk = rk

        rank_arr[eid] = best_rk
        counts[best_rk] += 1
        if is_super:
            super_counts[best_rk] += 1
        f_r[best_rk] += fe
        d_r[best_rk] += de
        b_r[best_rk] += be
        cooccur_to_rank[best_rk] += c_hat[eid]

    for s_eid in supers:
        avail = [rk for rk in range(ep_size) if counts[rk] < local_cap]
        min_sc = min(super_counts[rk] for rk in avail)
        cands = [rk for rk in avail if super_counts[rk] == min_sc]
        _place(s_eid, cands, is_super=True)

    for b_eid in backbones:
        cands = [rk for rk in range(ep_size) if counts[rk] < local_cap]
        _place(b_eid, cands, is_super=False)

    return rank_arr


def _repair_sequential_supers(
    seq_arr: np.ndarray,
    *,
    ep_size: int,
    super_mask: np.ndarray,
) -> np.ndarray:
    """Minimally swap excess Super Experts with Backbone Experts for balanced dispersion."""
    arr = seq_arr.copy()
    m_s = int(super_mask.sum())
    if m_s == 0:
        return arr

    s_counts = [int(np.sum(super_mask & (arr == rk))) for rk in range(ep_size)]
    low_cap = m_s // ep_size
    high_cap = low_cap + (1 if (m_s % ep_size) != 0 else 0)

    while max(s_counts) > high_cap or min(s_counts) < low_cap:
        r_hi = max(range(ep_size), key=lambda r: (s_counts[r], -r))
        r_lo = min(range(ep_size), key=lambda r: (s_counts[r], r))
        if s_counts[r_hi] - s_counts[r_lo] <= 1:
            break
        u_cands = np.flatnonzero((arr == r_hi) & super_mask)
        v_cands = np.flatnonzero((arr == r_lo) & (~super_mask))
        if u_cands.size == 0 or v_cands.size == 0:
            break
        u = int(u_cands[-1])
        v = int(v_cands[0])
        arr[u], arr[v] = r_lo, r_hi
        s_counts[r_hi] -= 1
        s_counts[r_lo] += 1
    return arr


def _run_2opt_local_search(
    init_rank_arr: np.ndarray,
    *,
    ep_size: int,
    f_hat: np.ndarray,
    d_hat: np.ndarray,
    b_hat: np.ndarray,
    c_hat: np.ndarray,
    super_mask: np.ndarray,
    weights: EPBalanceWeights,
) -> tuple[np.ndarray, int]:
    """Phase 2: vectorized deterministic 2-opt cross-rank pairwise swap local search."""
    rank_arr = init_rank_arr.copy()
    e_total = int(rank_arr.shape[0])

    f_r = np.bincount(rank_arr, weights=f_hat, minlength=ep_size).astype(np.float64)
    d_r = np.bincount(rank_arr, weights=d_hat, minlength=ep_size).astype(np.float64)
    b_r = np.bincount(rank_arr, weights=b_hat, minlength=ep_size).astype(np.float64)
    super_counts = [int(np.sum(super_mask & (rank_arr == rk))) for rk in range(ep_size)]

    # M[e, r] = sum_{j in S_r} c_hat[e, j] (since diag(c_hat) == 0).
    onehot = np.zeros((e_total, ep_size), dtype=np.float64)
    onehot[np.arange(e_total), rank_arr] = 1.0
    m_mat = c_hat @ onehot  # [E, R]

    v_scale = _variance_balance_scale(ep_size)
    w_f = weights.freq_weight * v_scale
    w_d = weights.byte_weight * v_scale
    w_b = weights.byte_weight * weights.static_byte_weight * v_scale
    w_c = weights.cooccur_weight

    swaps = 0
    for _it in range(weights.max_2opt_iters):
        best_delta = -1e-12
        best_move: tuple[int, int, int, int] | None = None

        members = [np.flatnonzero(rank_arr == rk) for rk in range(ep_size)]

        for r_a in range(ep_size):
            u_idx = members[r_a]
            if u_idx.size == 0:
                continue
            u_super = super_mask[u_idx]
            sc_a = super_counts[r_a]

            for r_b in range(r_a + 1, ep_size):
                v_idx = members[r_b]
                if v_idx.size == 0:
                    continue
                v_super = super_mask[v_idx]
                sc_b = super_counts[r_b]

                # Capacity- and Super-dispersion-preserving swap validity mask [|U|, |V|].
                valid = u_super[:, None] == v_super[None, :]
                if sc_a > sc_b:
                    valid = valid | (u_super[:, None] & (~v_super[None, :]))
                elif sc_b > sc_a:
                    valid = valid | ((~u_super[:, None]) & v_super[None, :])

                df = f_hat[v_idx][None, :] - f_hat[u_idx][:, None]
                dd = d_hat[v_idx][None, :] - d_hat[u_idx][:, None]
                db = b_hat[v_idx][None, :] - b_hat[u_idx][:, None]

                delta_mat = (
                    w_f * (2.0 * df * ((f_r[r_a] - f_r[r_b]) + df))
                    + w_d * (2.0 * dd * ((d_r[r_a] - d_r[r_b]) + dd))
                    + w_b * (2.0 * db * ((b_r[r_a] - b_r[r_b]) + db))
                )
                if w_c != 0.0:
                    du_c = m_mat[u_idx, r_b] - m_mat[u_idx, r_a]
                    dv_c = m_mat[v_idx, r_a] - m_mat[v_idx, r_b]
                    dc = du_c[:, None] + dv_c[None, :] - 2.0 * c_hat[u_idx][:, v_idx]
                    delta_mat = delta_mat + w_c * dc

                delta_mat = np.where(valid, delta_mat, np.inf)
                flat_pos = int(np.argmin(delta_mat))
                cand_delta = float(delta_mat.reshape(-1)[flat_pos])
                if cand_delta < best_delta - 1e-15:
                    ui, vi = divmod(flat_pos, int(v_idx.size))
                    best_delta = cand_delta
                    best_move = (r_a, r_b, int(u_idx[ui]), int(v_idx[vi]))

        if best_move is None:
            break

        r_a, r_b, u_eid, v_eid = best_move
        rank_arr[u_eid] = r_b
        rank_arr[v_eid] = r_a

        df_uv = float(f_hat[v_eid] - f_hat[u_eid])
        dd_uv = float(d_hat[v_eid] - d_hat[u_eid])
        db_uv = float(b_hat[v_eid] - b_hat[u_eid])
        f_r[r_a] += df_uv
        f_r[r_b] -= df_uv
        d_r[r_a] += dd_uv
        d_r[r_b] -= dd_uv
        b_r[r_a] += db_uv
        b_r[r_b] -= db_uv

        if bool(super_mask[u_eid]) != bool(super_mask[v_eid]):
            if super_mask[u_eid]:
                super_counts[r_a] -= 1
                super_counts[r_b] += 1
            else:
                super_counts[r_a] += 1
                super_counts[r_b] -= 1

        delta_col = c_hat[:, v_eid] - c_hat[:, u_eid]
        m_mat[:, r_a] += delta_col
        m_mat[:, r_b] -= delta_col
        swaps += 1

    return rank_arr, swaps
