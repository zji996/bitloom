"""Gate 1 probe for native QAT FP4 (E2M1 + UE8M0 block=32) weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bitloom_packer.analyzers.entropy import compute_shannon_entropy


@dataclass(frozen=True)
class QatProbeReport:
    """Statistics for E2M1+UE8M0 discrete QAT weights."""

    num_weights: int
    num_blocks: int
    e2m1_shannon_entropy: float
    ue8m0_shannon_entropy: float
    zero_fraction: float
    tail_abs6_fraction: float
    k128_exp_delta_le3_ratio: float
    theoretical_lossless_bpw: float


def probe_e2m1_ue8m0(
    e2m1_nibbles: np.ndarray,
    ue8m0_exponents: np.ndarray,
    *,
    block_size: int = 32,
) -> QatProbeReport:
    """Measure discrete code entropy and consecutive-block UE8M0 exponent locality.

    Args:
        e2m1_nibbles: uint8 array of E2M1 4-bit codes in [0, 15].
        ue8m0_exponents: uint8 array of UE8M0 exponents, shape (..., num_k_blocks).
        block_size: microscaling block size (default 32 for OCP MXFP4 / DeepSeek QAT).
    """
    codes = np.asarray(e2m1_nibbles, dtype=np.uint8) & 0x0F
    # Canonicalize -0 (0x8) to +0 (0x0) since E2M1 wastes -0.
    canonical = np.where(codes == 0x08, 0, codes)
    exps = np.asarray(ue8m0_exponents, dtype=np.int32)

    e2m1_h = compute_shannon_entropy(canonical)
    ue8m0_h = compute_shannon_entropy(exps)

    zero_frac = float(np.mean(canonical == 0))
    # E2M1 magnitude 6.0 corresponds to code 0x7 (+6) and 0xF (-6)
    tail_frac = float(np.mean((canonical == 0x07) | (canonical == 0x0F)))

    # Measure fraction of 4-block (k=128) groups with max(exp) - min(exp) <= 3
    if exps.ndim >= 1 and exps.shape[-1] >= 4:
        usable = (exps.shape[-1] // 4) * 4
        groups = exps[..., :usable].reshape(-1, 4)
        span = np.max(groups, axis=1) - np.min(groups, axis=1)
        delta_le3 = float(np.mean(span <= 3))
    else:
        delta_le3 = 0.0

    # Lower bound on lossless bpw: E2M1 entropy + UE8M0 entropy amortized over block_size
    lossless_bpw = e2m1_h + ue8m0_h / float(block_size)

    return QatProbeReport(
        num_weights=int(canonical.size),
        num_blocks=int(exps.size),
        e2m1_shannon_entropy=e2m1_h,
        ue8m0_shannon_entropy=ue8m0_h,
        zero_fraction=zero_frac,
        tail_abs6_fraction=tail_frac,
        k128_exp_delta_le3_ratio=delta_le3,
        theoretical_lossless_bpw=lossless_bpw,
    )
