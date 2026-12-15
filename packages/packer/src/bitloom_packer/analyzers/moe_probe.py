"""Reverse MoE Super Expert sensitivity probe and concurrency break-even math."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MoEBudgetReport:
    """Comparison between Strategy A (shared BF16) and Strategy B (m Super Experts BF16)."""

    num_routed_experts: int
    top_k: int
    shared_scale: float
    num_super_experts: int
    low_bits: float
    high_bits: float
    static_delta_vs_shared_pct: float
    b1_active_bits_strategy_a: float
    b1_active_bits_strategy_b: float
    b1_active_savings_pct: float
    breakeven_concurrency: float


def compute_moe_breakeven(
    *,
    num_routed_experts: int = 256,
    top_k: int = 8,
    shared_scale: float = 1.0,
    num_super_experts: int = 4,
    low_bits: float = 5.2,
    high_bits: float = 11.0,
) -> MoEBudgetReport:
    """Compute static VRAM delta, B=1 active bandwidth savings, and break-even batch B*.

    Note: default high_bits=11.0 reflects lossless bitmap_bf16_fp8 (~30% smaller than raw BF16);
    pass high_bits=16.0 for raw uncompressed BF16.
    """
    if num_routed_experts <= 0 or top_k <= 0 or top_k > num_routed_experts:
        raise ValueError("invalid num_routed_experts / top_k")
    if num_super_experts < 0 or num_super_experts > num_routed_experts:
        raise ValueError("invalid num_super_experts")

    f_bar = top_k / float(num_routed_experts)
    delta_b = high_bits - low_bits

    base_static = (num_routed_experts + shared_scale) * low_bits
    static_a = base_static + shared_scale * delta_b
    static_b = base_static + num_super_experts * delta_b
    static_delta_pct = 100.0 * (static_b - static_a) / static_a

    base_active = (top_k + shared_scale) * low_bits
    active_a = base_active + shared_scale * delta_b
    active_b = base_active + (num_super_experts * f_bar) * delta_b
    savings_pct = 100.0 * (active_a - active_b) / active_a

    if num_super_experts == 0 or shared_scale >= num_super_experts:
        b_star = float("inf")
    else:
        b_star = math.log(1.0 - shared_scale / float(num_super_experts)) / math.log(1.0 - f_bar)

    return MoEBudgetReport(
        num_routed_experts=num_routed_experts,
        top_k=top_k,
        shared_scale=shared_scale,
        num_super_experts=num_super_experts,
        low_bits=low_bits,
        high_bits=high_bits,
        static_delta_vs_shared_pct=static_delta_pct,
        b1_active_bits_strategy_a=active_a,
        b1_active_bits_strategy_b=active_b,
        b1_active_savings_pct=savings_pct,
        breakeven_concurrency=b_star,
    )


def select_super_experts_by_sensitivity(
    expert_weights: list[np.ndarray],
    *,
    max_super_experts: int = 4,
) -> list[tuple[int, float]]:
    """Rank routed experts strictly by weight outlier sensitivity w_i (NOT routing frequency).

    Sensitivity score combines peak-to-RMS ratio (crest factor) and excess kurtosis on
    the expert projection weights (typically down_proj).
    """
    if max_super_experts <= 0:
        return []

    scored: list[tuple[int, float]] = []
    for idx, w in enumerate(expert_weights):
        arr = np.asarray(w, dtype=np.float64).ravel()
        if arr.size == 0:
            scored.append((idx, 0.0))
            continue
        rms = float(np.sqrt(np.mean(arr * arr))) + 1e-12
        crest = float(np.max(np.abs(arr))) / rms
        centered = arr - float(np.mean(arr))
        var = float(np.mean(centered * centered)) + 1e-12
        kurtosis = float(np.mean(centered**4)) / (var * var)
        score = crest * math.log1p(max(kurtosis, 0.0))
        scored.append((idx, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:max_super_experts]
