"""Shannon entropy, SQNR, NVFP4/RTN-INT6 baselines, BF16 exponent probe, and escape_int6 sweep."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bitloom_packer.transforms.sinq import SinqResult, sinq_normalize

# Exact 15 representable levels of FP4 E2M1 (excluding redundant -0).
E2M1_LEVELS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float32,
)
_E2M1_MIDPOINTS = (E2M1_LEVELS[:-1] + E2M1_LEVELS[1:]) * np.float32(0.5)

LAYER_TYPES: tuple[str, ...] = (
    "linear_attention",
    "full_attention",
    "mlp",
    "moe_expert",
    "embed_or_head",
    "vision",
    "other",
)


@dataclass(frozen=True)
class EscapeSweepPoint:
    """Single operating point on the escape_int6 rate-distortion curve."""

    escape_target: float
    actual_escape_rate: float
    shannon_entropy_bits: float
    effective_bpw_esc8: float
    effective_bpw_esc6: float
    sqnr_db: float
    clipped_fraction: float


@dataclass(frozen=True)
class Bf16ExponentReport:
    """BF16 8-bit exponent distribution statistics for lossless bitmap_bf16 probing."""

    num_elements: int
    unique_exponents: int
    exponent_shannon_entropy: float
    theoretical_lossless_bpw: float
    top4_exponent_coverage: float


def compute_shannon_entropy(codes: np.ndarray) -> float:
    """Compute empirical first-order Shannon entropy H(X) in bits per symbol."""
    flat = np.asarray(codes).ravel()
    if flat.size == 0:
        return 0.0
    if flat.dtype == np.uint8:
        counts = np.bincount(flat, minlength=256)
        counts = counts[counts > 0]
    elif np.issubdtype(flat.dtype, np.integer):
        cmin = int(flat.min())
        cmax = int(flat.max())
        if cmax - cmin <= 65536:
            shifted = flat.astype(np.int64) - cmin if cmin != 0 else flat
            counts = np.bincount(shifted)
            counts = counts[counts > 0]
        else:
            _, counts = np.unique(flat, return_counts=True)
    else:
        _, counts = np.unique(flat, return_counts=True)
    probs = counts.astype(np.float64) / float(flat.size)
    return float(-np.sum(probs * np.log2(probs)))


def compute_sqnr_db(reference: np.ndarray, quantized: np.ndarray) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB."""
    ref = np.asarray(reference, dtype=np.float64)
    approx = np.asarray(quantized, dtype=np.float64)
    sig = float(np.mean(ref * ref))
    err = float(np.mean((ref - approx) ** 2))
    if err <= 0.0:
        return float("inf")
    if sig <= 0.0:
        return 0.0
    return 10.0 * float(np.log10(sig / err))


def _sqnr_from_sums(sig_sum: float, err_sum: float) -> float:
    if err_sum <= 0.0:
        return float("inf")
    if sig_sum <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_sum / err_sum)


def simulate_nvfp4_e2m1(weight: np.ndarray, *, group_size: int = 16) -> tuple[float, float]:
    """Simulate RTN NVFP4 (E2M1 + group_size=16 FP8 scale) and return (sqnr_db, bpw)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("simulate_nvfp4_e2m1 expects a 2D matrix")
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size

    sig_sum = 0.0
    err_sum = 0.0
    chunk_rows = 4096
    for start in range(0, rows, chunk_rows):
        chunk = w[start : start + chunk_rows]
        c_rows = chunk.shape[0]
        if pad:
            chunk_pad = np.pad(chunk, ((0, 0), (0, pad)), mode="constant")
        else:
            chunk_pad = chunk
        blocks = chunk_pad.reshape(c_rows, -1, group_size)
        amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scale = np.where(amax > 0, amax / np.float32(6.0), np.float32(1.0)).astype(np.float32)
        norm = blocks / scale
        # Nearest E2M1 level (exact match with argmin tie-breaking via side="left")
        idx = np.searchsorted(_E2M1_MIDPOINTS, norm, side="left")
        recon = (E2M1_LEVELS[idx] * scale).reshape(c_rows, -1)[:, :cols]

        ref64 = chunk.astype(np.float64)
        diff64 = ref64 - recon.astype(np.float64)
        sig_sum += float(np.sum(ref64 * ref64))
        err_sum += float(np.sum(diff64 * diff64))

    sqnr = _sqnr_from_sums(sig_sum, err_sum)
    # 4-bit payload + 8-bit FP8 scale per group_size elements
    bpw = 4.0 + 8.0 / float(group_size)
    return sqnr, bpw


def simulate_rtn_int6(weight: np.ndarray) -> tuple[float, float]:
    """Simulate per-channel symmetric RTN INT6 ([-31, 31]) with BF16 scale.

    Returns (sqnr_db, bpw) where bpw = 6.0 + 16.0 / cols.
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("simulate_rtn_int6 expects a 2D matrix")
    rows, cols = w.shape
    if rows == 0 or cols == 0:
        raise ValueError(f"simulate_rtn_int6 expects non-empty 2D matrix, got {w.shape}")

    sig_sum = 0.0
    err_sum = 0.0
    chunk_rows = 4096
    for start in range(0, rows, chunk_rows):
        chunk = w[start : start + chunk_rows]
        row_max = np.max(np.abs(chunk), axis=1)
        scale = np.where(row_max > 0, row_max / np.float32(31.0), np.float32(1.0)).astype(
            np.float32
        )
        q = np.clip(np.rint(chunk / scale[:, None]), -31.0, 31.0).astype(np.float32)
        recon = q * scale[:, None]

        ref64 = chunk.astype(np.float64)
        diff64 = ref64 - recon.astype(np.float64)
        sig_sum += float(np.sum(ref64 * ref64))
        err_sum += float(np.sum(diff64 * diff64))

    sqnr = _sqnr_from_sums(sig_sum, err_sum)
    bpw = 6.0 + 16.0 / float(cols)
    return sqnr, bpw


def _float32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to IEEE 754 BF16 (round-to-nearest-even) and return uint16 bits."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    u32 = flat.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    nan_bits = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_bits, rounded).astype(np.uint16)


def probe_bf16_exponent_entropy(weight: np.ndarray) -> Bf16ExponentReport:
    """Round float32 weights to BF16 and measure 8-bit exponent entropy and lossless bpw.

    Theoretical lossless bitmap_bf16 effective bitwidth is 1 (sign) + 7 (mantissa) + H(exp).
    """
    w = np.asarray(weight, dtype=np.float32).ravel()
    n = int(w.size)
    if n == 0:
        return Bf16ExponentReport(
            num_elements=0,
            unique_exponents=0,
            exponent_shannon_entropy=0.0,
            theoretical_lossless_bpw=8.0,
            top4_exponent_coverage=0.0,
        )

    counts = np.zeros(256, dtype=np.int64)
    chunk_size = 4_194_304
    for start in range(0, n, chunk_size):
        bf16_u16 = _float32_to_bf16_bits(w[start : start + chunk_size])
        exps = ((bf16_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
        counts += np.bincount(exps, minlength=256)

    nonzero = counts[counts > 0]
    unique_exponents = int(nonzero.size)
    probs = nonzero.astype(np.float64) / float(n)
    exp_entropy = float(-np.sum(probs * np.log2(probs)))
    top4_cov = float(np.sort(nonzero)[-4:].sum() / float(n))
    return Bf16ExponentReport(
        num_elements=n,
        unique_exponents=unique_exponents,
        exponent_shannon_entropy=exp_entropy,
        theoretical_lossless_bpw=1.0 + 7.0 + exp_entropy,
        top4_exponent_coverage=top4_cov,
    )


def classify_layer_name(name: str) -> str:
    """Classify a weight tensor name into a canonical LLM layer type.

    Supports Qwen3.5 (hybrid linear_attn + self_attn + visual), Qwen/Llama/DeepSeek/Mixtral
    naming conventions. Returns one of:
    'linear_attention', 'full_attention', 'mlp', 'moe_expert',
    'embed_or_head', 'vision', 'other'.
    """
    low = name.strip().lower()
    parts = set(low.split("."))

    # 1. Vision encoder / multimodal projector (check first: vision blocks contain attn/mlp)
    if (
        "visual" in parts
        or "vision_tower" in parts
        or "vision_model" in parts
        or "vision_encoder" in parts
        or "embed_vision" in parts
        or "audio_tower" in parts
        or "embed_audio" in parts
        or "mm_projector" in parts
        or "multi_modal_projector" in parts
        or low.startswith(("visual.", "vision.", "vision_"))
        or ".visual." in low
        or "patch_embed" in low
    ):
        return "vision"

    # 2. Token embeddings and LM head
    if (
        "lm_head" in parts
        or "embed_tokens" in parts
        or "word_embeddings" in parts
        or "tok_embeddings" in parts
        or "token_embedding" in parts
        or "wte" in parts
        or "wpe" in parts
        or low in {"output.weight", "shared.weight", "lm_head", "embed_tokens"}
        or "embed_tokens" in low
        or "lm_head" in low
    ):
        return "embed_or_head"

    # 3. MoE experts and routers (check before dense mlp since experts often live under .mlp.)
    if (
        "experts" in parts
        or "shared_expert" in parts
        or "shared_experts" in parts
        or "shared_expert_gate" in parts
        or "block_sparse_moe" in parts
        or "moe" in parts
        or "router" in parts
        or "shared_expert" in low
        or (("mlp" in parts or "moe" in parts or "block_sparse_moe" in parts) and "gate" in parts)
    ):
        return "moe_expert"

    # 4. Linear attention / Gated DeltaNet / SSM (check before full_attention)
    if (
        "linear_attn" in parts
        or "linear_attention" in parts
        or "deltanet" in parts
        or "gated_deltanet" in parts
        or "mamba" in parts
        or "ssm" in parts
        or "gla" in parts
        or "retnet" in parts
        or "rwkv" in parts
        or "linear_attn" in low
        or "in_proj_qkvz" in low
        or "in_proj_ba" in low
    ):
        return "linear_attention"

    # 5. Full self-attention / GQA / MLA
    if (
        "self_attn" in parts
        or "attention" in parts
        or "attn" in parts
        or "mha" in parts
        or "gqa" in parts
        or "mla" in parts
        or any(
            tok in parts
            for tok in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "qkv_proj",
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "c_attn",
                "wq",
                "wk",
                "wv",
                "wo",
            )
        )
    ):
        return "full_attention"

    # 6. Dense MLP / FFN
    if (
        "mlp" in parts
        or "feed_forward" in parts
        or "ffn" in parts
        or any(
            tok in parts
            for tok in (
                "gate_proj",
                "up_proj",
                "down_proj",
                "gate_up_proj",
                "fc1",
                "fc2",
                "w1",
                "w2",
                "w3",
                "c_fc",
                "dense_h_to_4h",
                "dense_4h_to_h",
            )
        )
    ):
        return "mlp"

    return "other"


def sweep_escape_int6(
    weight: np.ndarray,
    *,
    escape_targets: Sequence[float] = (0.05, 0.10, 0.12, 0.15, 0.18, 0.22),
    logical_bits: int = 6,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    tile_m: int = 64,
    tile_k: int = 64,
    sinq_result: SinqResult | None = None,
) -> list[EscapeSweepPoint]:
    """Fast vectorized sweep over escape_target values without bit-by-bit packing."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"sweep_escape_int6 expects a 2D matrix, got {w.shape}")
    q_max = (1 << (logical_bits - 1)) - 1

    if use_sinq:
        sinq = sinq_result if sinq_result is not None else sinq_normalize(w, num_iters=sinq_iters)
        work = sinq.normalized
        row_scales = sinq.row_scales
        col_scales = sinq.col_scales
    else:
        work = w
        row_scales = np.ones(w.shape[0], dtype=np.float32)
        col_scales = np.ones(w.shape[1], dtype=np.float32)

    abs_w = np.abs(work)
    row_max = np.max(abs_w, axis=1)
    min_step = np.where(row_max > 0, row_max / float(q_max), 1.0).astype(np.float32)

    rows, cols = w.shape
    num_tiles = ((rows + tile_m - 1) // tile_m) * ((cols + tile_k - 1) // tile_k)
    meta_bpw = ((num_tiles + 1) * 32 + rows * 16) / float(rows * cols)

    results: list[EscapeSweepPoint] = []
    for target in escape_targets:
        if target > 0.0:
            q_val = np.quantile(abs_w, 1.0 - target, axis=1).astype(np.float32)
            step = np.maximum(np.where(q_val > 0, q_val / 7.5, min_step), min_step)
        else:
            step = np.maximum(row_max / 7.0, 1e-8).astype(np.float32)

        raw_q = np.rint(work / step[:, None])
        clipped_frac = float(np.mean(np.abs(raw_q) > q_max))
        q = np.clip(raw_q, -q_max, q_max).astype(np.int32)
        esc_rate = float(np.mean(np.abs(q) >= 8))
        entropy = compute_shannon_entropy(q)
        recon = ((q.astype(np.float32) * step[:, None]) * row_scales[:, None]) * col_scales[None, :]
        sqnr = compute_sqnr_db(w, recon)

        results.append(
            EscapeSweepPoint(
                escape_target=float(target),
                actual_escape_rate=esc_rate,
                shannon_entropy_bits=entropy,
                effective_bpw_esc8=4.0 + 8.0 * esc_rate + meta_bpw,
                effective_bpw_esc6=4.0 + 6.0 * esc_rate + meta_bpw,
                sqnr_db=sqnr,
                clipped_fraction=clipped_frac,
            )
        )
    return results
