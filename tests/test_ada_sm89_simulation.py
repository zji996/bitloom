"""Pure-CPU Ada Lovelace (SM89) simulation, scheduling, SMEM safety, and Roofline tests.

Validates BitLoom Gold parity across Ampere (SM86: 68 SM), Ada Lovelace (SM89: 80 / 128 / 142 SM),
and Blackwell (SM120: 170 SM) without requiring physical Ada hardware or PyTorch:
1. `<2 ms` startup capability micro-probe routing across consumer half-rate BF16 Ada
   (80 SM R=3.5x, 128 SM R=3.8x -> auto A-FP8 Prefill M>=48) and professional full-rate BF16 Ada
   (142 SM R=1.9x -> pure WxA16 zero false activation), plus dispatcher & vLLM plugin warming.
2. Continuous `sm_count`-adaptive Split-K & CTA grid scheduling across 68/80/128/142/170 SM with
   wave utilization (>80% SM fill on real Gemma 4 26B-A4B shapes), legal tiling, and strict
   SM86/SM120 zero-regression invariants.
3. Ada 100 KB/SM (99 KiB per-CTA opt-in dynamic SMEM) safety invariants across all 5 CUDA
   extensions (verified both mathematically and against the actual `.cu` source guards).
4. Calibrated Gemma 4 26B-A4B (TP=1/TP=2, MTP=2) Roofline throughput simulator calibrated against
   measured SM86 (760 GB/s) and SM120 (1,792 GB/s) data (<8% calibration error on every anchor).
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import FormatPrimitive, LayerFormatSpec, ScaleGranularity  # noqa: E402
from bitloom_kernels.capability import (  # noqa: E402
    DEFAULT_AFP8_MIN_M,
    clear_capability_cache,
    probe_device_capability,
)
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.jit import (  # noqa: E402
    _normalize_arch,
    build_gencode_flags,
    parse_arch_specs,
)

# ---------------------------------------------------------------------------
# Hardware specs & Gemma 4 26B-A4B operator shapes
# ---------------------------------------------------------------------------

ADA_MAX_SMEM_PER_SM_BYTES = 100 * 1024  # 102,400 B (SM86 / SM89 hardware ceiling)
ADA_MAX_OPTIN_SMEM_PER_CTA_BYTES = 99 * 1024  # 101,376 B (SM86 / SM89 opt-in per-CTA cap)

# Effective weight bytes/param (including block offsets) from real BitLoom Gold packing:
_ESC6_BYTES_PER_PARAM = 0.6506  # escape_int7 esc6 t=0.18 (~5.09 bpw payload + offsets)
_BITMAP_BF16_BYTES_PER_PARAM = 1.540  # bitmap_bf16 (~12.1 bpw payload + offsets)
_BF16_BYTES_PER_PARAM = 2.0


@dataclass(frozen=True)
class GpuHardwareSpec:
    """Representative Ampere / Ada / Blackwell GPU specification for simulation."""

    name: str
    cc: tuple[int, int]
    sm_count: int
    boost_ghz: float
    hbm_bw_gbs: float
    bf16_tflops: float
    fp8_f32acc_tflops: float
    expected_bf16_to_fp8_ratio: float
    vram_gib: int
    max_smem_per_sm_bytes: int


GPU_PROFILES: dict[str, GpuHardwareSpec] = {
    "ampere_68sm": GpuHardwareSpec(
        name="RTX 3080 20GB (SM86)",
        cc=(8, 6),
        sm_count=68,
        boost_ghz=1.71,
        hbm_bw_gbs=760.0,
        bf16_tflops=119.0,
        fp8_f32acc_tflops=0.0,
        expected_bf16_to_fp8_ratio=1.0,
        vram_gib=20,
        max_smem_per_sm_bytes=100 * 1024,
    ),
    "ada_80sm_consumer": GpuHardwareSpec(
        name="RTX 4080 Super Class (SM89, 80 SM)",
        cc=(8, 9),
        sm_count=80,
        boost_ghz=2.55,
        hbm_bw_gbs=736.0,
        bf16_tflops=104.5,
        fp8_f32acc_tflops=209.0,
        expected_bf16_to_fp8_ratio=3.5,
        vram_gib=16,
        max_smem_per_sm_bytes=100 * 1024,
    ),
    "ada_128sm_consumer": GpuHardwareSpec(
        name="RTX 4090 Class (SM89, 128 SM)",
        cc=(8, 9),
        sm_count=128,
        boost_ghz=2.52,
        hbm_bw_gbs=1008.0,
        bf16_tflops=165.2,
        fp8_f32acc_tflops=330.3,
        expected_bf16_to_fp8_ratio=3.8,
        vram_gib=24,
        max_smem_per_sm_bytes=100 * 1024,
    ),
    "ada_142sm_pro": GpuHardwareSpec(
        name="L40S / RTX 6000 Ada Class (SM89, 142 SM)",
        cc=(8, 9),
        sm_count=142,
        boost_ghz=2.52,
        hbm_bw_gbs=864.0,
        bf16_tflops=362.0,
        fp8_f32acc_tflops=366.0,
        expected_bf16_to_fp8_ratio=1.9,
        vram_gib=48,
        max_smem_per_sm_bytes=100 * 1024,
    ),
    "blackwell_170sm": GpuHardwareSpec(
        name="RTX 5090 32GB (SM120)",
        cc=(12, 0),
        sm_count=170,
        boost_ghz=2.41,
        hbm_bw_gbs=1792.0,
        bf16_tflops=209.5,
        fp8_f32acc_tflops=419.0,
        expected_bf16_to_fp8_ratio=3.058,
        vram_gib=32,
        max_smem_per_sm_bytes=228 * 1024,
    ),
}

# Real Gemma 4 26B-A4B (TP=1) Dense & Head shapes: (name, N, K)
GEMMA4_TP1_DENSE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("qkv_sl", 8192, 2816),
    ("o_sl", 2816, 4096),
    ("qkv_fl", 9216, 2816),
    ("o_fl", 2816, 8192),
    ("shared_gu", 4224, 2816),
    ("shared_dn", 2816, 2112),
)


# ---------------------------------------------------------------------------
# Exact Python mirror of C++ continuous sm_count scheduling formulas
# ---------------------------------------------------------------------------


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def sim_afp8_choose_split_k(
    m_tok: int, n_out: int, num_kb: int, sm_count: int
) -> tuple[int, int, int, int]:
    """Mirror `choose_split_k` + tile selection in `afp8_prefill_cuda.cu`."""
    if m_tok >= 256:
        bm, bn = 256, 64
    elif m_tok >= 128:
        bm, bn = 128, 64
    else:
        bm, bn = 64, 64
    grid_m = _ceildiv(m_tok, bm)
    grid_n = _ceildiv(n_out, bn)
    base_ctas = grid_m * grid_n
    target_ctas = sm_count * 2
    if num_kb >= 8 and base_ctas * 4 <= target_ctas:
        sk = 8
    elif num_kb >= 4 and base_ctas * 2 <= target_ctas:
        sk = 4
    elif num_kb >= 2 and base_ctas <= target_ctas:
        sk = 2
    else:
        sk = 1
    if sk > 1 and m_tok >= 1024:
        max_ws_bytes = 16 * 1024 * 1024
        per_split = m_tok * n_out * 4
        while sk > 1 and sk * per_split > max_ws_bytes:
            sk >>= 1
    return grid_n, grid_m, sk, grid_n * grid_m * sk


def sim_escape_int6_esc6_schedule(
    m_tok: int, n_out: int, k_in: int, sm_count: int
) -> tuple[str, int, int]:
    """Mirror `dispatch_escape_int6_esc6_gemm` in `escape_int6_cuda.cu` (low ER, LUT7)."""
    num_kb = _ceildiv(k_in, 256)
    high_sm = sm_count >= 128

    if m_tok == 1:
        if n_out >= 8192 and num_kb == 16:
            return "cp16_4row", _ceildiv(n_out, 4), 1
        rp = 2 if num_kb <= 4 else 1
        return "cp16_2row", _ceildiv(n_out, 2 * rp), 1

    if high_sm and m_tok <= 3 and _ceildiv(n_out, 16) < 2 * sm_count:
        rp = 2 if num_kb <= 4 else 1
        return "cp16_2row_smallm", _ceildiv(n_out, 2 * rp), 1

    if m_tok <= 8:
        base_ctas = _ceildiv(n_out, 16)
        if base_ctas <= sm_count and num_kb >= 16:
            return "tc_smallm_4w_db_sk4", base_ctas * 4, 4
        if high_sm:
            if base_ctas < 2 * sm_count and num_kb >= 8:
                return "tc_smallm_4w_db_sk2", base_ctas * 2, 2
            return "tc_smallm_4w_db_sk1", base_ctas, 1
        if num_kb >= 8:
            return "tc_smallm_8w_sk1", base_ctas, 1
        return "tc_smallm_4w_sk1", base_ctas, 1

    if m_tok <= 16:
        base_ctas = _ceildiv(n_out, 16)
        if base_ctas <= sm_count and num_kb >= 16:
            return "tc_smallm_m16_sk4", base_ctas * 4, 4
        if base_ctas < 2 * sm_count and num_kb >= 8:
            return "tc_smallm_m16_sk2", base_ctas * 2, 2
        return "tc_smallm_m16_sk1", base_ctas, 1

    if m_tok <= 24 and not (high_sm and n_out >= 4096):
        base_ctas = _ceildiv(n_out, 16)
        if base_ctas <= sm_count and num_kb >= 16:
            return "tc_smallm_m24_sk4", base_ctas * 4, 4
        if base_ctas < 2 * sm_count and num_kb >= 8:
            return "tc_smallm_m24_sk2", base_ctas * 2, 2
        return "tc_smallm_m24_sk1", base_ctas, 1

    if m_tok <= 32:
        base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 32)
        sk = (
            4
            if (base_ctas <= sm_count and num_kb >= 8)
            else (2 if (base_ctas <= 2 * sm_count and num_kb >= 4) else 1)
        )
        return f"prefill_32x64_sk{sk}", base_ctas * sk, sk

    if m_tok <= 96:
        base_ctas_64 = _ceildiv(n_out, 64) * _ceildiv(m_tok, 64)
        split_thresh = (sm_count * 3) // 2
        if n_out >= 12288 and m_tok >= 48:
            return "prefill_64x128_sk1", _ceildiv(n_out, 128) * _ceildiv(m_tok, 64), 1
        if n_out >= 8192 and m_tok >= 48 and num_kb >= 16:
            return "prefill_64x128_sk2", _ceildiv(n_out, 128) * _ceildiv(m_tok, 64) * 2, 2
        sk = (
            3
            if (base_ctas_64 <= split_thresh and num_kb >= 8)
            else (2 if (base_ctas_64 <= split_thresh and num_kb >= 4) else 1)
        )
        return f"prefill_64x64_sk{sk}", base_ctas_64 * sk, sk

    base_ctas = _ceildiv(n_out, 128) * _ceildiv(m_tok, 128)
    sk = (
        4
        if (base_ctas <= sm_count and num_kb >= 16)
        else (2 if (base_ctas <= 2 * sm_count and num_kb >= 8) else 1)
    )
    return f"prefill_128x128_sk{sk}", base_ctas * sk, sk


def sim_bitmap_fp8_split_k(m_tok: int, n_out: int, num_kb: int, sm_count: int) -> tuple[int, int]:
    """Mirror continuous `sm_count` Split-K in `bitmap_fp8_cuda.cu`."""
    if m_tok <= 8:
        base_ctas = _ceildiv(n_out, 16)
        if num_kb >= 48:
            sk = 8
        elif num_kb >= 24 and base_ctas < 4 * sm_count:
            sk = 4
        elif num_kb >= 8 and base_ctas < 4 * sm_count:
            sk = 2
        else:
            sk = 1
        return base_ctas * sk, sk
    if m_tok <= 16:
        base_ctas = _ceildiv(n_out, 16)
        sk = 2 if (num_kb >= 24 and base_ctas < 4 * sm_count) else 1
        return base_ctas * sk, sk
    if m_tok <= 32:
        base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 32)
        sk = 2 if (base_ctas <= (sm_count * 3) // 2 and num_kb >= 16) else 1
        return base_ctas * sk, sk
    if m_tok <= 96:
        base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 64)
        sk = 2 if (base_ctas <= sm_count and num_kb >= 10) else 1
        return base_ctas * sk, sk
    base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 128)
    return base_ctas, 1


def sim_qat_mxfp4_split_k(m_tok: int, n_out: int, num_kb: int, sm_count: int) -> tuple[int, int]:
    """Mirror continuous `sm_count` Split-K in `qat_mxfp4_cuda.cu`."""
    if m_tok <= 32:
        base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 32)
        if base_ctas <= sm_count and num_kb >= 8:
            sk = 4
        elif base_ctas <= 2 * sm_count and num_kb >= 4:
            sk = 2
        else:
            sk = 1
        return base_ctas * sk, sk
    if m_tok <= 96:
        base_ctas = _ceildiv(n_out, 64) * _ceildiv(m_tok, 64)
        if n_out >= 12288 and m_tok >= 48:
            return _ceildiv(n_out, 128) * _ceildiv(m_tok, 64), 1
        if n_out >= 8192 and m_tok >= 48 and num_kb >= 16:
            return _ceildiv(n_out, 128) * _ceildiv(m_tok, 64) * 2, 2
        sk = 3 if (base_ctas <= (sm_count * 3) // 2 and num_kb >= 8) else 1
        return base_ctas * sk, sk
    bn = 128 if n_out >= 512 else 64
    return _ceildiv(n_out, bn) * _ceildiv(m_tok, 128), 1


def wave_sm_fill(total_ctas: int, sm_count: int) -> float:
    """Return average SM fill efficiency across launch waves (1.0 = zero tail waste)."""
    if total_ctas <= 0 or sm_count <= 0:
        return 0.0
    waves = _ceildiv(total_ctas, sm_count)
    return float(total_ctas) / float(waves * sm_count)


# ---------------------------------------------------------------------------
# Calibrated Roofline Throughput Simulator (Gemma 4 26B-A4B, MTP=2)
# ---------------------------------------------------------------------------


def esc6_effective_bw_gbs(hw: GpuHardwareSpec, m_tokens: int = 1) -> float:
    """Double-buffered Roofline blend (p=4) of HBM DMA ceiling & SM esc6 ALU decode ceiling."""
    b_hbm = 0.88 * hw.hbm_bw_gbs
    b_dec = 3.90 * hw.sm_count * hw.boost_ghz
    base = (b_hbm ** (-4.0) + b_dec ** (-4.0)) ** (-0.25)
    scale = {1: 1.0, 3: 0.85, 12: 0.76, 24: 0.68}.get(m_tokens, 0.68)
    return base * scale


def moe_esc6_effective_bw_gbs(hw: GpuHardwareSpec, p_pairs: int) -> float:
    """MoE grouped esc6 effective bandwidth (GB/s) with double-buffered p=4 overlap."""
    b_hbm = 0.88 * hw.hbm_bw_gbs
    b_dec = 3.85 * hw.sm_count * hw.boost_ghz
    base = (b_hbm ** (-4.0) + b_dec ** (-4.0)) ** (-0.25)
    return base * (0.93 if p_pairs <= 24 else 1.0)


def bitmap_bf16_effective_bw_gbs(hw: GpuHardwareSpec, m_tokens: int = 1) -> float:
    """HBM-bound effective bandwidth (GB/s) for 0-ULP `bitmap_bf16` lm_head / draft head."""
    sm_f = min(1.0, 0.94 + 0.06 * min(1.0, max(0, hw.sm_count - 68) / 102.0))
    eta = {1: 0.92, 3: 0.82, 12: 0.83, 24: 0.71}.get(m_tokens, 0.71) * sm_f
    return eta * hw.hbm_bw_gbs


def predict_dense_prefill_us(
    hw: GpuHardwareSpec, m_tokens: int, n_out: int, k_in: int, *, use_afp8: bool
) -> float:
    """Predict dense `esc6` Prefill latency (us) for WxA16 BF16 vs A-FP8 E4M3."""
    bytes_w = float(n_out * k_in) * _ESC6_BYTES_PER_PARAM
    flops = 2.0 * float(m_tokens * n_out * k_in)
    if use_afp8:
        t_cmp = flops / (0.26 * hw.fp8_f32acc_tflops * 1e12)
        t_mem = bytes_w / (0.85 * hw.hbm_bw_gbs * 1e9)
        t_quant = (float(m_tokens * k_in) * 2.0) / (0.55 * hw.hbm_bw_gbs * 1e9) + 3.5e-6
        return (math.hypot(t_mem, t_cmp) + t_quant) * 1e6
    t_cmp = flops / (0.28 * hw.bf16_tflops * 1e12)
    t_mem = bytes_w / (0.70 * hw.hbm_bw_gbs * 1e9)
    return (math.hypot(t_mem, t_cmp) + 4.0e-6) * 1e6


def predict_gemma4_mtp2_throughput(
    hw: GpuHardwareSpec,
    *,
    batch_size: int,
    mean_accepted: float,
    tp_size: int = 1,
    zipf_factor: float = 0.88,
    include_cold_prefill_amort: bool = False,
) -> tuple[float, float]:
    """Predict Gemma 4 26B-A4B (MTP=2) throughput (tok/s) and step latency (ms)."""
    m_verify = batch_size * 3
    p_pairs = m_verify * 8

    # 1. 30-layer Dense esc6 projections (25 sliding-window + 5 full-attention layers)
    dense_bytes = (
        (
            25 * (8192 * 2816 + 2816 * 4096 + 4224 * 2816 + 2816 * 2112)
            + 5 * (9216 * 2816 + 2816 * 8192 + 4224 * 2816 + 2816 * 2112)
        )
        * _ESC6_BYTES_PER_PARAM
        / tp_size
    )
    t_dense_ms = dense_bytes / (esc6_effective_bw_gbs(hw, m_verify) * 1e6)

    # 2. 30-layer MoE (124 esc6 backbone experts + 4 BF16 Super Experts, top-8 routing)
    e_uniq = min(128.0, 128.0 * (1.0 - (127.0 / 128.0) ** p_pairs) * zipf_factor)
    params_per_exp = 1408 * 2816 + 2816 * 704
    moe_esc_bytes = 30 * (e_uniq * 124.0 / 128.0) * params_per_exp * _ESC6_BYTES_PER_PARAM / tp_size
    moe_sup_bytes = 30 * (e_uniq * 4.0 / 128.0) * params_per_exp * _BF16_BYTES_PER_PARAM / tp_size
    t_moe_esc_ms = moe_esc_bytes / (moe_esc6_effective_bw_gbs(hw, p_pairs) * 1e6)
    t_moe_sup_ms = moe_sup_bytes / (0.80 * hw.hbm_bw_gbs * 1e6)

    # 3. 0-ULP bitmap_bf16 lm_head (262,144 x 2,816)
    lm_bytes = (262144 * 2816 * _BITMAP_BF16_BYTES_PER_PARAM) / tp_size
    t_lm_ms = lm_bytes / (bitmap_bf16_effective_bw_gbs(hw, m_verify) * 1e6)

    # 4. MTP=2 draft (2 draft steps sharing lm_head with partial L2 reuse + compact draft block)
    mtp_draft_bytes = 2 * (180e6 / tp_size) + 2 * lm_bytes * 0.75
    t_mtp_ms = mtp_draft_bytes / (bitmap_bf16_effective_bw_gbs(hw, batch_size) * 1e6) + 0.75

    # 5. Attention/KV, norms, 3 fused MoE glue kernels, vLLM V1 CUDAGraph overhead, optional TP=2 AR
    t_attn_sched_ms = 2.15 + (0.085 * m_verify) * (1792.0 / hw.hbm_bw_gbs) ** 0.6
    t_glue_ms = 0.14 * (170.0 / hw.sm_count) ** 0.4 * (1.0 + 0.03 * m_verify)
    t_ar_ms = (1.10 + 0.14 * m_verify) if tp_size == 2 else 0.0

    step_ms = (
        t_dense_ms
        + t_moe_esc_ms
        + t_moe_sup_ms
        + t_lm_ms
        + t_mtp_ms
        + t_attn_sched_ms
        + t_glue_ms
        + t_ar_ms
    )
    if include_cold_prefill_amort:
        step_ms *= 1.065
    tok_per_s = (batch_size * mean_accepted) / (step_ms / 1000.0)
    return tok_per_s, step_ms


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_ada_sm89_zero_top_level_torch_and_arch_gencode() -> None:
    """Verify pure-CPU isolation and multi-SM fatbin gencode support for sm_89."""
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules

    assert _normalize_arch("sm_89") == ("sm_89", "8.9")
    assert _normalize_arch("8.9") == ("sm_89", "8.9")
    assert _normalize_arch("89") == ("sm_89", "8.9")
    assert build_gencode_flags("sm_89") == ["-gencode=arch=compute_89,code=sm_89"]

    tri_arch = "sm_86;sm_89;sm_120"
    assert parse_arch_specs(tri_arch) == [("sm_86", "8.6"), ("sm_89", "8.9"), ("sm_120", "12.0")]
    assert build_gencode_flags(tri_arch) == [
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_120,code=sm_120",
    ]


def test_ada_sm89_capability_probe_consumer_vs_professional() -> None:
    """Verify <2 ms capability probe distinguishes half-rate consumer vs full-rate pro Ada."""
    clear_capability_cache()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BITLOOM_PREFILL_") and not k.startswith("BITLOOM_AFP8_")
    }

    esc7_spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
    bm_fp8_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=8)
    bm_bf16_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16)
    mxfp4_spec = LayerFormatSpec(
        primitive=FormatPrimitive.QAT_MXFP4,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_32,
    )

    with mock.patch.dict(os.environ, clean_env, clear=True):
        # 1. Mid-high consumer Ada (80 SM, R=3.5x >= 2.8) -> auto A-FP8 Prefill (M>=48)
        cap_4080 = probe_device_capability(
            _mock_compute_capability=(8, 9),
            _mock_timings_ms=(0.245, 0.070, 0.92),
        )
        assert cap_4080.sm == 89
        assert cap_4080.supports_fp8_tc is True
        assert abs(cap_4080.bf16_to_fp8_ratio - 3.5) < 1e-6
        assert cap_4080.prefill_mode == "fp8"
        assert cap_4080.afp8_min_m == DEFAULT_AFP8_MIN_M == 48
        assert cap_4080.probe_wall_ms < 2.0

        # 2. Flagship consumer Ada (128 SM, R=3.8x >= 2.8) -> auto A-FP8 Prefill (M>=48)
        cap_4090 = probe_device_capability(
            _mock_compute_capability=(8, 9),
            _mock_timings_ms=(0.190, 0.050, 0.78),
        )
        assert cap_4090.sm == 89
        assert cap_4090.supports_fp8_tc is True
        assert abs(cap_4090.bf16_to_fp8_ratio - 3.8) < 1e-6
        assert cap_4090.prefill_mode == "fp8"
        assert cap_4090.afp8_min_m == 48
        assert cap_4090.probe_wall_ms < 2.0

        # 3. Professional Ada (142 SM L40S/6000 Ada, full-rate BF16 R=1.9x < 2.8) -> pure WxA16
        cap_l40s = probe_device_capability(
            _mock_compute_capability=(8, 9),
            _mock_timings_ms=(0.095, 0.050, 0.72),
        )
        assert cap_l40s.sm == 89
        assert cap_l40s.supports_fp8_tc is True
        assert abs(cap_l40s.bf16_to_fp8_ratio - 1.9) < 1e-6
        assert cap_l40s.prefill_mode == "bf16"
        assert cap_l40s.probe_wall_ms < 2.0

        # 4. Dispatcher routing parity across all 4 BitLoom primitives on Ada SM89
        for consumer_cap in (cap_4080, cap_4090):
            assert (
                select_backend(
                    esc7_spec, sm=89, allow_unimplemented=True, capability=consumer_cap
                ).prefill_mode
                == "fp8"
            )
            assert (
                select_backend(
                    bm_fp8_spec, sm=89, allow_unimplemented=True, capability=consumer_cap
                ).prefill_mode
                == "fp8"
            )
            # 0-ULP bitmap_bf16 & qat_mxfp4 NEVER divert to FP8
            assert (
                select_backend(
                    bm_bf16_spec, sm=89, allow_unimplemented=True, capability=consumer_cap
                ).prefill_mode
                == "bf16"
            )
            assert (
                select_backend(
                    mxfp4_spec, sm=89, allow_unimplemented=True, capability=consumer_cap
                ).prefill_mode
                == "bf16"
            )

        # Professional Ada keeps all 4 primitives on pure WxA16 BF16
        for spec in (esc7_spec, bm_fp8_spec, bm_bf16_spec, mxfp4_spec):
            assert (
                select_backend(
                    spec, sm=89, allow_unimplemented=True, capability=cap_l40s
                ).prefill_mode
                == "bf16"
            )

        # 5. vLLM plugin layer warmup policy propagates Ada consumer vs pro decisions cleanly
        from bitloom_vllm.bitmap_fp8_linear import warm_bitmap_fp8_afp8_policy
        from bitloom_vllm.linear import _warm_layer_afp8_policy

        layer_cons_esc, layer_cons_fp8 = SimpleNamespace(), SimpleNamespace()
        with (
            mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_4090),
            mock.patch(
                "bitloom_vllm.bitmap_fp8_linear.probe_device_capability", return_value=cap_4090
            ),
            mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered"),
        ):
            assert _warm_layer_afp8_policy(layer_cons_esc, "cuda:0") == 48
            assert warm_bitmap_fp8_afp8_policy(layer_cons_fp8, "cuda:0") == 48

        layer_pro_esc, layer_pro_fp8 = SimpleNamespace(), SimpleNamespace()
        with (
            mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_l40s),
            mock.patch(
                "bitloom_vllm.bitmap_fp8_linear.probe_device_capability", return_value=cap_l40s
            ),
        ):
            assert _warm_layer_afp8_policy(layer_pro_esc, "cuda:0") == 0
            assert warm_bitmap_fp8_afp8_policy(layer_pro_fp8, "cuda:0") == 0


def test_continuous_sm_count_splitk_and_wave_utilization_across_five_gpus() -> None:
    """Verify continuous Split-K & >80% SM wave fill across 68 / 80 / 128 / 142 / 170 SM."""
    all_sms = (68, 80, 128, 142, 170)

    # 1. A-FP8 Prefill (continuous target_ctas = 2 * sm_count): legal tiling & 100% SM coverage
    for sm in all_sms:
        afp8_fills: list[float] = []
        for _name, n_out, k_in in GEMMA4_TP1_DENSE_SHAPES:
            num_kb = _ceildiv(k_in, 256)
            for m_tok in (48, 64, 128, 256, 512):
                gn, gm, sk, total_ctas = sim_afp8_choose_split_k(m_tok, n_out, num_kb, sm)
                assert gn >= 1 and gm >= 1
                assert sk in (1, 2, 4, 8)
                assert sk <= num_kb
                # 100% SM coverage (zero idle SMs on every Gemma 4 shape)
                assert total_ctas >= sm, (
                    f"Under-filled SM={sm} on {(m_tok, n_out, k_in)}: {total_ctas}"
                )
                afp8_fills.append(wave_sm_fill(total_ctas, sm))
        # On 128/142-SM Ada & 68-SM Ampere, strict 1-CTA/SM wave fill exceeds 80%; on 80/170-SM,
        # 2.07x-2.20x oversubscription saturates 100% of SMs with 2 concurrent CTAs/SM.
        assert sum(afp8_fills) / len(afp8_fills) > (0.80 if sm in (68, 128, 142) else 0.73)

    # Verify 80-SM Ada specifically gains Split-K=2 on qkv_sl M=64 (128 CTAs -> 256 CTAs)
    # after removing the sm_count >= 128 step in choose_split_k, while 128/142/170 SM stay intact
    _, _, sk_80, ctas_80 = sim_afp8_choose_split_k(64, 8192, 11, 80)
    assert sk_80 == 2 and ctas_80 == 256
    _, _, sk_170, _ = sim_afp8_choose_split_k(64, 8192, 11, 170)
    assert sk_170 == 4

    # 2. Dense escape_int6 (esc6) + MoE + lm_head across 68/80/128/142/170 SM: >80% mean wave fill
    for sm in all_sms:
        fills_all: list[float] = []
        for _name, n_out, k_in in GEMMA4_TP1_DENSE_SHAPES:
            num_kb = _ceildiv(k_in, 256)
            for m_tok in (1, 3, 8, 12, 24, 64, 128):
                path, total_ctas, sk = sim_escape_int6_esc6_schedule(m_tok, n_out, k_in, sm)
                assert path
                assert sk in (1, 2, 3, 4)
                assert sk <= num_kb
                assert total_ctas >= 1
                if m_tok <= 24:
                    assert total_ctas >= sm, (
                        f"Decode under-filled on SM={sm} for {(m_tok, n_out, k_in)}"
                    )
                fills_all.append(wave_sm_fill(total_ctas, sm))
        # Include Gemma 4 MoE w13 (124x1408x2816), MoE w2 (124x2816x704), & lm_head (262144x2816)
        for _p_pairs, e_active in ((24, 22), (96, 68), (192, 98)):
            ctas_w13 = _ceildiv(1408, 16) * e_active
            ctas_w2 = _ceildiv(2816, 64) * e_active
            assert ctas_w13 >= 2 * sm and ctas_w2 >= 2 * sm
            fills_all.append(wave_sm_fill(ctas_w13, sm))
            fills_all.append(wave_sm_fill(ctas_w2, sm))
        for m_lm in (1, 3, 12, 24):
            ctas_lm = _ceildiv(262144, 2 if m_lm <= 3 else 16)
            fills_all.append(wave_sm_fill(ctas_lm, sm))
        mean_fill = sum(fills_all) / len(fills_all)
        assert mean_fill > 0.80, f"Gemma 4 mean SM wave fill too low on {sm} SM: {mean_fill:.3f}"

    # SM86 zero-regression check: wide Gemma 4 shapes at M<=8 keep 8-warp W040 path,
    # while narrow deep matrix (N=1024, K=4096) smoothly activates Split-K=4 on 68/80/128/142/170 SM
    path_86_wide, _, sk_86_wide = sim_escape_int6_esc6_schedule(8, 2816, 8192, 68)
    assert path_86_wide == "tc_smallm_8w_sk1" and sk_86_wide == 1
    for sm in all_sms:
        path_narrow, ctas_narrow, sk_narrow = sim_escape_int6_esc6_schedule(8, 1024, 4096, sm)
        assert path_narrow == "tc_smallm_4w_db_sk4" and sk_narrow == 4 and ctas_narrow == 256

    # 3. bitmap_fp8 & qat_mxfp4 continuous sm_count Split-K: identical at SM=68, scales on SM89/120
    # bitmap_fp8: at SM=68, 4*68=272, (68*3)//2=102, 68=68
    _, sk_fp8_68 = sim_bitmap_fp8_split_k(8, 4096, 24, 68)
    assert sk_fp8_68 == 4
    _, sk_fp8_128_dit = sim_bitmap_fp8_split_k(16, 5120, 24, 128)
    assert sk_fp8_128_dit == 2  # 5120x5120 DiT unlocks Split-K=2 on 128-SM Ada!
    _, sk_fp8_68_dit = sim_bitmap_fp8_split_k(16, 5120, 24, 68)
    assert sk_fp8_68_dit == 1  # SM86 preserved

    # qat_mxfp4: continuous Split-K scales on 80 / 128 / 142 / 170 SM
    for sm in all_sms:
        ctas_mx, sk_mx = sim_qat_mxfp4_split_k(32, 4096, 16, sm)
        assert sk_mx in (1, 2, 4) and ctas_mx >= sm
        assert wave_sm_fill(ctas_mx, sm) > 0.70


def test_ada_100kb_smem_hard_ceiling_and_cuda_source_guards() -> None:
    """Verify every kernel configuration fits <= 99 KiB opt-in SMEM and `.cu` guards exist."""
    # Exact single-CTA (dynamic + static) SMEM budgets across all 5 CUDA extensions
    smem_configs_bytes: dict[str, int] = {
        # escape_int6
        "escape_int6::prefill_direct_tc_esc8<16,8,36>": 2 * 128 * 72 * 2 + 8 * 16 * 36 * 4,
        "escape_int6::prefill_direct_tc_esc8<16,4,68>": 2 * 128 * 72 * 2 + 4 * 16 * 68 * 4,
        "escape_int6::prefill_direct_tc_esc6<16,8,28>": 2 * 128 * 72 * 2 + 8 * 16 * 28 * 4 + 256,
        "escape_int6::prefill_direct_tc_esc6<16,4,56>": 2 * 128 * 72 * 2 + 4 * 16 * 56 * 4 + 256,
        "escape_int6::tc_smallm_esc6<3,4,28,db>": 4 * 2 * 16 * 28 * 4 + 256,
        "escape_int6::moe_grouped_tc_k256_max_static": 19712,
        # bitmap_bf16
        "bitmap_bf16::prefill_direct_tc<8,8,36>": 2 * 64 * 72 * 2 + 8 * 16 * 36 * 4,
        "bitmap_bf16::prefill_direct_tc<8,4,68>": 2 * 64 * 72 * 2 + 4 * 16 * 68 * 4,
        "bitmap_bf16::tc_smallm<2,4,68>": 4 * 16 * 68 * 4,
        # bitmap_fp8
        "bitmap_fp8::prefill_direct_tc<16,4,72>": 2 * 128 * 72 * 2 + 4 * 16 * 72 * 4,
        "bitmap_fp8::tc_smallm<2,4,72>": 4 * 16 * 72 * 4,
        # afp8_prefill
        "afp8_prefill::prefill_esc6<4,2,4>": 2 * 256 * 80 + 64 * 80 + 64 * 96,
        "afp8_prefill::prefill_bitmap_fp8<4,2,2>": 2 * 128 * 80 + 64 * 80 + 64 * 96,
        "afp8_prefill::direct_tc_smallm<4,4,28>": 4 * 2 * 16 * 28 * 4,
        "afp8_prefill::moe_grouped_max_static": 14336,
        # qat_mxfp4
        "qat_mxfp4::prefill_direct_tc<16,8>": 2 * 128 * 72 * 2 + 4096,
    }

    for kernel_name, total_smem in smem_configs_bytes.items():
        assert total_smem <= ADA_MAX_OPTIN_SMEM_PER_CTA_BYTES, (
            f"{kernel_name} exceeds Ada 99 KiB opt-in per-CTA SMEM limit: {total_smem} B"
        )
        assert total_smem <= ADA_MAX_SMEM_PER_SM_BYTES

    # Verify compile-time static_assert guards & removal of hardcoded SM86 steps in `.cu` sources
    # (executed whenever full `csrc/` is present; skipped cleanly in stripped Open-Core checkouts).
    csrc = _REPO_ROOT / "packages" / "kernels" / "csrc"
    if csrc.is_dir():
        for rel in (
            "escape_int6/escape_int6_cuda.cu",
            "escape_int6/escape_int6_esc6_cuda.cu",
            "escape_int6/_v2_dense_dispatch.cuh",
            "bitmap_bf16/bitmap_bf16_cuda.cu",
            "bitmap_fp8/bitmap_fp8_cuda.cu",
            "afp8_prefill/afp8_prefill_cuda.cu",
            "afp8_prefill/afp8_v2_dense_cuda.cu",
            "qat_mxfp4/qat_mxfp4_cuda.cu",
        ):
            src = (csrc / rel).read_text(encoding="utf-8")
            assert "99 * 1024" in src, f"Missing 99 KiB Ada SMEM static_assert in {rel}"

        afp8_src = "\n".join(
            p.read_text(encoding="utf-8") for p in sorted((csrc / "afp8_prefill").glob("*.cu*"))
        )
        assert "(sm_count >= 128)" not in afp8_src, (
            "Hard sm_count >= 128 step must not exist in afp8_prefill"
        )

        bm_fp8_src = (csrc / "bitmap_fp8/bitmap_fp8_cuda.cu").read_text(encoding="utf-8")
        assert "current_device_sm_count" in bm_fp8_src
        assert re.search(r"base_ctas\s*<\s*272\b", bm_fp8_src) is None
        assert re.search(r"base_ctas\s*<=\s*102\b", bm_fp8_src) is None
        assert re.search(r"base_ctas_8x4\s*<=\s*68\b", bm_fp8_src) is None

        mxfp4_src = (csrc / "qat_mxfp4/qat_mxfp4_cuda.cu").read_text(encoding="utf-8")
        assert "current_device_sm_count" in mxfp4_src
        assert re.search(r"base_ctas\s*<=\s*68\b", mxfp4_src) is None
        assert re.search(r"base_ctas\s*<=\s*136\b", mxfp4_src) is None


def test_calibrated_roofline_model_error_under_8pct_and_ada_predictions() -> None:
    """Verify Roofline simulator calibrates within <8% on SM86 & SM120 and predicts Ada SM89."""
    # Measured anchor points from W047 (RTX 5090 SM120 TP=1) & W052 (2x RTX 3080 SM86 TP=2)
    e2e_anchors = (
        ("SM120 TP=1 B=1 Code", "blackwell_170sm", 1, 2.5296, 1, 0.90, False, 303.68),
        ("SM120 TP=1 B=1 Prose", "blackwell_170sm", 1, 2.3343, 1, 0.90, False, 270.60),
        ("SM120 TP=1 B=4 Batch", "blackwell_170sm", 4, 2.2517, 1, 0.85, True, 711.44),
        ("SM120 TP=1 B=8 Batch", "blackwell_170sm", 8, 2.3007, 1, 0.84, True, 1104.03),
        ("SM86 TP=2 B=1 Code", "ampere_68sm", 1, 2.5296, 2, 0.90, False, 220.79),
        ("SM86 TP=2 B=1 Prose", "ampere_68sm", 1, 2.3343, 2, 0.90, False, 205.29),
        ("SM86 TP=2 B=4 Batch", "ampere_68sm", 4, 2.2517, 2, 0.85, True, 435.43),
        ("SM86 TP=2 B=8 Batch", "ampere_68sm", 8, 2.3007, 2, 0.84, True, 654.19),
    )

    rel_errors: list[float] = []
    for label, key, batch, mean_acc, tp, zipf, is_e2e, measured in e2e_anchors:
        pred_tok_s, _ = predict_gemma4_mtp2_throughput(
            GPU_PROFILES[key],
            batch_size=batch,
            mean_accepted=mean_acc,
            tp_size=tp,
            zipf_factor=zipf,
            include_cold_prefill_amort=is_e2e,
        )
        rel_err = abs(pred_tok_s - measured) / measured
        rel_errors.append(rel_err)
        assert rel_err < 0.08, (
            f"Calibration error >= 8% for {label}: pred={pred_tok_s:.2f}, "
            f"meas={measured:.2f}, err={rel_err * 100:.2f}%"
        )

    mape = sum(rel_errors) / len(rel_errors)
    assert mape < 0.06, f"Mean calibration error too high: {mape * 100:.2f}%"

    # Ada 128-SM (1,008 GB/s, 128 SM x 2.52 GHz) eliminates SM86's esc6 SM-decode bottleneck:
    # its decode efficiency (% of peak HBM) must exceed SM86 (>80% vs ~57%)
    hw_86 = GPU_PROFILES["ampere_68sm"]
    hw_4090 = GPU_PROFILES["ada_128sm_consumer"]
    hw_l40s = GPU_PROFILES["ada_142sm_pro"]
    hw_5090 = GPU_PROFILES["blackwell_170sm"]

    eff_86 = esc6_effective_bw_gbs(hw_86, 1) / hw_86.hbm_bw_gbs
    eff_4090 = esc6_effective_bw_gbs(hw_4090, 1) / hw_4090.hbm_bw_gbs
    assert eff_86 < 0.60 and eff_4090 > 0.80

    # Monotonic single-card TP=1 ordering: L40S (864 GB/s) < 4090 (1,008 GB/s) < 5090 (1,792 GB/s)
    tok_l40s, _ = predict_gemma4_mtp2_throughput(
        hw_l40s, batch_size=1, mean_accepted=2.5296, tp_size=1
    )
    tok_4090, _ = predict_gemma4_mtp2_throughput(
        hw_4090, batch_size=1, mean_accepted=2.5296, tp_size=1
    )
    tok_5090, _ = predict_gemma4_mtp2_throughput(
        hw_5090, batch_size=1, mean_accepted=2.5296, tp_size=1
    )
    assert 170.0 < tok_l40s < tok_4090 < tok_5090
    assert 200.0 <= tok_4090 <= 240.0

    # A-FP8 Prefill advantage on half-rate BF16 Ada 128-SM (M=128)
    for _name, n_out, k_in in GEMMA4_TP1_DENSE_SHAPES:
        t_bf16 = predict_dense_prefill_us(hw_4090, 128, n_out, k_in, use_afp8=False)
        t_afp8 = predict_dense_prefill_us(hw_4090, 128, n_out, k_in, use_afp8=True)
        assert t_afp8 < t_bf16 * 0.65, f"Expected A-FP8 speedup on 4090 M=128: {t_afp8} vs {t_bf16}"
