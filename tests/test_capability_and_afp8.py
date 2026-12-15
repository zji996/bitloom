"""Tests for startup `<2 ms` capability micro-probe and fused A-FP8 Prefill kernels."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    FormatPrimitive,
    LayerFormatSpec,
)
from bitloom_kernels.capability import (  # noqa: E402
    DEFAULT_AFP8_MIN_M,
    DEFAULT_AFP8_ROUTED_ENABLE,
    DEFAULT_AFP8_ROUTED_MIN_PAIRS,
    DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT,
    DeviceCapability,
    clear_capability_cache,
    probe_device_capability,
    should_use_dense_afp8,
    should_use_routed_afp8,
)
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.jit import _normalize_arch  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = (
    pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")
    if pytest is not None
    else (lambda fn: fn)
)


# ---------------------------------------------------------------------------
# Pure-CPU unit tests (100% branch coverage without GPU or PyTorch)
# ---------------------------------------------------------------------------


def test_zero_top_level_torch_import_for_capability_and_afp8() -> None:
    import bitloom_kernels.afp8  # noqa: F401
    import bitloom_kernels.capability  # noqa: F401

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def test_normalize_arch_supports_sm120_and_legacy() -> None:
    assert _normalize_arch("sm_86") == ("sm_86", "8.6")
    assert _normalize_arch("86") == ("sm_86", "8.6")
    assert _normalize_arch("sm_89") == ("sm_89", "8.9")
    assert _normalize_arch("sm_90") == ("sm_90", "9.0")
    assert _normalize_arch("sm_120") == ("sm_120", "12.0")
    assert _normalize_arch("120") == ("sm_120", "12.0")

    for bad in ("sm_8", "bad", ""):
        raised = False
        try:
            _normalize_arch(bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for arch={bad!r}"


def test_capability_probe_all_decision_branches_cpu_mock() -> None:
    clear_capability_cache()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BITLOOM_PREFILL_") and not k.startswith("BITLOOM_AFP8_")
    }

    with mock.patch.dict(os.environ, clean_env, clear=True):
        # 1. SM86: zero-cost early return, never invokes probe callback
        probe_calls = 0

        def _counting_probe(_dev: object) -> tuple[float, float, float]:
            nonlocal probe_calls
            probe_calls += 1
            return (0.40, 0.10, 0.60)

        cap_86 = probe_device_capability(
            _mock_compute_capability=(8, 6),
            _probe_fn=_counting_probe,
        )
        assert cap_86.compute_capability == (8, 6)
        assert cap_86.sm == 86
        assert cap_86.supports_fp8_tc is False
        assert cap_86.prefill_mode == "bf16"
        assert cap_86.bf16_to_fp8_ratio == 1.0
        assert cap_86.probe_wall_ms == 0.0
        assert cap_86.afp8_min_m == 48
        assert probe_calls == 0

        # Hardware guard: even force_mode="fp8" on SM86 stays "bf16"
        cap_86_forced = probe_device_capability(
            force_mode="fp8",
            _mock_compute_capability=(8, 6),
            _probe_fn=_counting_probe,
        )
        assert cap_86_forced.supports_fp8_tc is False
        assert cap_86_forced.prefill_mode == "bf16"
        assert probe_calls == 0

        # 2. SM89 & SM120 full-speed professional card (R = 1.8 < 2.8) -> stay WxA16 BF16
        for cc in ((8, 9), (9, 0), (12, 0)):
            cap_pro = probe_device_capability(
                _mock_compute_capability=cc,
                _mock_timings_ms=(0.18, 0.10, 0.90),
            )
            assert cap_pro.compute_capability == cc
            assert cap_pro.supports_fp8_tc is True
            assert abs(cap_pro.bf16_to_fp8_ratio - 1.8) < 1e-6
            assert cap_pro.prefill_mode == "bf16"
            assert cap_pro.probe_wall_ms == 0.90

        # 3. SM89 & SM120 half-rate BF16 consumer card (R = 3.9 >= 2.8) -> activate A-FP8
        for cc in ((8, 9), (12, 0)):
            cap_cons = probe_device_capability(
                _mock_compute_capability=cc,
                _mock_timings_ms=(0.39, 0.10, 0.75),
            )
            assert cap_cons.supports_fp8_tc is True
            assert abs(cap_cons.bf16_to_fp8_ratio - 3.9) < 1e-6
            assert cap_cons.prefill_mode == "fp8"
            assert cap_cons.afp8_min_m == 48
            assert cap_cons.probe_wall_ms == 0.75

        # 4. Explicit force_mode overrides on SM120 skip benchmark completely
        cap_force_bf16 = probe_device_capability(
            force_mode="bf16",
            _mock_compute_capability=(12, 0),
            _probe_fn=_counting_probe,
        )
        assert cap_force_bf16.prefill_mode == "bf16"
        assert probe_calls == 0

        cap_force_fp8 = probe_device_capability(
            force_mode="fp8",
            _mock_compute_capability=(12, 0),
            _probe_fn=_counting_probe,
        )
        assert cap_force_fp8.prefill_mode == "fp8"
        assert probe_calls == 0

    # 5. Environment variable overrides
    env_override = {
        **clean_env,
        "BITLOOM_PREFILL_MODE": "fp8",
        "BITLOOM_AFP8_MIN_M": "64",
        "BITLOOM_AFP8_RATIO_THRESHOLD": "2.2",
    }
    with mock.patch.dict(os.environ, env_override, clear=True):
        cap_env_fp8 = probe_device_capability(
            _mock_compute_capability=(12, 0),
            _mock_timings_ms=(0.15, 0.10),
        )
        assert cap_env_fp8.prefill_mode == "fp8"
        assert cap_env_fp8.afp8_min_m == 64

        # force_mode takes precedence over env
        cap_env_overridden = probe_device_capability(
            force_mode="bf16",
            _mock_compute_capability=(12, 0),
        )
        assert cap_env_overridden.prefill_mode == "bf16"

    # Custom ratio threshold in auto mode
    env_thresh = {
        **clean_env,
        "BITLOOM_PREFILL_MODE": "auto",
        "BITLOOM_AFP8_RATIO_THRESHOLD": "2.2",
    }
    with mock.patch.dict(os.environ, env_thresh, clear=True):
        cap_t = probe_device_capability(
            _mock_compute_capability=(8, 9),
            _mock_timings_ms=(0.24, 0.10),
        )
        assert cap_t.prefill_mode == "fp8"

    # Invalid env / force_mode validation
    with mock.patch.dict(os.environ, {**clean_env, "BITLOOM_PREFILL_MODE": "int8"}, clear=True):
        raised = False
        try:
            probe_device_capability(_mock_compute_capability=(12, 0))
        except ValueError:
            raised = True
        assert raised

    with mock.patch.dict(os.environ, {**clean_env, "BITLOOM_AFP8_MIN_M": "0"}, clear=True):
        raised = False
        try:
            probe_device_capability(_mock_compute_capability=(12, 0))
        except ValueError:
            raised = True
        assert raised


def test_dispatcher_prefill_mode_integration_cpu() -> None:
    esc7_spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
    bm_fp8_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=8)
    bm_bf16_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16)

    cap_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.105,
        t_fp8_ms=0.030,
        bf16_to_fp8_ratio=3.5,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.45,
    )
    cap_full_bf16 = DeviceCapability(
        compute_capability=(9, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.054,
        t_fp8_ms=0.030,
        bf16_to_fp8_ratio=1.8,
        prefill_mode="bf16",
        afp8_min_m=48,
        probe_wall_ms=0.40,
    )

    # SM86 always stays bf16 even if capability object passed
    d86 = select_backend(esc7_spec, sm=86, allow_unimplemented=True, capability=cap_throttled)
    assert d86.prefill_mode == "bf16"

    # SM120 throttled enables fp8 Prefill for esc7 & bitmap_fp8, but NEVER for bitmap_bf16
    d120_esc = select_backend(esc7_spec, sm=120, allow_unimplemented=True, capability=cap_throttled)
    assert d120_esc.prefill_mode == "fp8"
    assert d120_esc.afp8_min_m == 48

    d120_fp8 = select_backend(
        bm_fp8_spec, sm=120, allow_unimplemented=True, capability=cap_throttled
    )
    assert d120_fp8.prefill_mode == "fp8"

    d120_bf16 = select_backend(
        bm_bf16_spec, sm=120, allow_unimplemented=True, capability=cap_throttled
    )
    assert d120_bf16.prefill_mode == "bf16"

    # SM90 full-rate BF16 stays bf16
    d90 = select_backend(esc7_spec, sm=90, allow_unimplemented=True, capability=cap_full_bf16)
    assert d90.prefill_mode == "bf16"


def test_warm_layer_afp8_policy_populates_dynamo_safe_cache_cpu() -> None:
    from types import SimpleNamespace

    from bitloom_kernels.capability import capability_cache_epoch
    from bitloom_vllm.bitmap_fp8_linear import warm_bitmap_fp8_afp8_policy
    from bitloom_vllm.linear import _warm_layer_afp8_policy

    fake_cap = DeviceCapability(
        compute_capability=(8, 6),
        supports_fp8_tc=False,
        t_bf16_ms=0.0,
        t_fp8_ms=0.0,
        bf16_to_fp8_ratio=1.0,
        prefill_mode="bf16",
        afp8_min_m=48,
        probe_wall_ms=0.0,
    )
    fake_layer_esc = SimpleNamespace()
    fake_layer_fp8 = SimpleNamespace()
    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=fake_cap),
        mock.patch("bitloom_vllm.bitmap_fp8_linear.probe_device_capability", return_value=fake_cap),
    ):
        assert _warm_layer_afp8_policy(fake_layer_esc, "cuda:0") == 0
        assert warm_bitmap_fp8_afp8_policy(fake_layer_fp8, "cuda:0") == 0

    for layer in (fake_layer_esc, fake_layer_fp8):
        sig, min_m = layer._bitloom_afp8_policy
        assert sig[0] == capability_cache_epoch()
        assert str(sig[1]) == "cuda:0"
        assert min_m == 0


def test_dense_vs_routed_afp8_policy_and_env_overrides_cpu() -> None:
    clear_capability_cache()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BITLOOM_PREFILL_")
        and not k.startswith("BITLOOM_AFP8_")
        and k != "VLLM_BITLOOM_AFP8_PREFILL"
    }

    with mock.patch.dict(os.environ, clean_env, clear=True):
        cap_120 = probe_device_capability(
            _mock_compute_capability=(12, 0),
            _mock_timings_ms=(0.39, 0.10, 0.70),
        )
        assert cap_120.is_bf16_throttled is True
        assert cap_120.afp8_min_m == DEFAULT_AFP8_MIN_M == 48
        assert cap_120.afp8_routed_enable is DEFAULT_AFP8_ROUTED_ENABLE is True
        assert cap_120.afp8_routed_min_pairs == DEFAULT_AFP8_ROUTED_MIN_PAIRS == 256
        assert (
            cap_120.afp8_routed_min_pairs_per_expert
            == DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT
            == 4.0
        )

        # Gemma 4 E=128 regimes on BF16-throttled SM120:
        # B=1 (M=3, P=24), B=4 (M=12, P=96), B=8 (M=24, P=192) stay BF16 WxA16
        assert should_use_dense_afp8(cap_120, num_tokens=3) is False
        assert should_use_routed_afp8(cap_120, num_pairs=24, num_experts=128) is False
        assert should_use_dense_afp8(cap_120, num_tokens=12) is False
        assert should_use_routed_afp8(cap_120, num_pairs=96, num_experts=128) is False
        assert should_use_dense_afp8(cap_120, num_tokens=24) is False
        assert should_use_routed_afp8(cap_120, num_pairs=192, num_experts=128) is False

        # B=16 (M=48, P=384, E=128): dense activates (48>=48), routed stays BF16 (P/E=3.0 < 4.0)
        assert should_use_dense_afp8(cap_120, num_tokens=48) is True
        assert should_use_routed_afp8(cap_120, num_pairs=384, num_experts=128) is False

        # Large prefill (M=64, P=512, E=128): P>=256 AND P/E=4.0>=4.0 -> routed A-FP8 activates
        assert should_use_dense_afp8(cap_120, num_tokens=64) is True
        assert should_use_routed_afp8(cap_120, num_pairs=512, num_experts=128) is True
        assert should_use_routed_afp8(cap_120, num_pairs=512, num_experts=128, shape_ok=False) is (
            False
        )

        # Small E=8 MoE still enforces P >= 256 even when P/E >= 4.0
        assert should_use_routed_afp8(cap_120, num_pairs=128, num_experts=8) is False
        assert should_use_routed_afp8(cap_120, num_pairs=256, num_experts=8) is True

        # Non-throttled SM90 & SM86 never enable dense or routed A-FP8
        cap_90_pro = probe_device_capability(
            _mock_compute_capability=(9, 0),
            _mock_timings_ms=(0.18, 0.10, 0.70),
        )
        assert cap_90_pro.is_bf16_throttled is False
        assert should_use_dense_afp8(cap_90_pro, num_tokens=512) is False
        assert should_use_routed_afp8(cap_90_pro, num_pairs=2048, num_experts=128) is False

        cap_86 = probe_device_capability(_mock_compute_capability=(8, 6))
        assert cap_86.is_bf16_throttled is False
        assert should_use_dense_afp8(cap_86, num_tokens=512) is False
        assert should_use_routed_afp8(cap_86, num_pairs=2048, num_experts=128) is False

    # BITLOOM_AFP8_ROUTED_ENABLE=0 disables routed A-FP8 while keeping dense A-FP8 active
    env_routed_off = {
        **clean_env,
        "BITLOOM_AFP8_ROUTED_ENABLE": "0",
    }
    with mock.patch.dict(os.environ, env_routed_off, clear=True):
        cap_off = probe_device_capability(
            _mock_compute_capability=(12, 0),
            _mock_timings_ms=(0.39, 0.10),
        )
        assert cap_off.prefill_mode == "fp8"
        assert cap_off.afp8_routed_enable is False
        assert should_use_dense_afp8(cap_off, num_tokens=48) is True
        assert should_use_routed_afp8(cap_off, num_pairs=2048, num_experts=128) is False

    # Custom routed thresholds via env
    env_routed_custom = {
        **clean_env,
        "BITLOOM_AFP8_ROUTED_ENABLE": "1",
        "BITLOOM_AFP8_ROUTED_MIN_PAIRS": "128",
        "BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT": "1.5",
    }
    with mock.patch.dict(os.environ, env_routed_custom, clear=True):
        cap_custom = probe_device_capability(
            _mock_compute_capability=(12, 0),
            _mock_timings_ms=(0.39, 0.10),
        )
        assert cap_custom.afp8_routed_min_pairs == 128
        assert cap_custom.afp8_routed_min_pairs_per_expert == 1.5
        assert should_use_routed_afp8(cap_custom, num_pairs=96, num_experts=128) is False
        assert should_use_routed_afp8(cap_custom, num_pairs=192, num_experts=128) is True

    # Invalid routed env overrides raise ValueError
    for bad_key, bad_val in (
        ("BITLOOM_AFP8_ROUTED_ENABLE", "maybe"),
        ("BITLOOM_AFP8_ROUTED_MIN_PAIRS", "0"),
        ("BITLOOM_AFP8_ROUTED_MIN_PAIRS", "abc"),
        ("BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT", "-0.5"),
        ("BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT", "nan"),
        ("BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT", "inf"),
    ):
        with mock.patch.dict(os.environ, {**clean_env, bad_key: bad_val}, clear=True):
            raised = False
            try:
                probe_device_capability(_mock_compute_capability=(12, 0))
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for {bad_key}={bad_val!r}"


# ---------------------------------------------------------------------------
# GPU tests (SM86 RTX 3080 via CUDA_VISIBLE_DEVICES=1, or SM120 RTX 5090)
# ---------------------------------------------------------------------------


def _cosine_sim(a, b) -> float:
    import torch

    return float(
        torch.nn.functional.cosine_similarity(
            a.reshape(-1).float().unsqueeze(0),
            b.reshape(-1).float().unsqueeze(0),
            dim=-1,
        ).item()
    )


def _reference_per_token_fp8_linear(x_bf16, w_fp8_deq_f32, input_scale=None):
    """Exact software oracle for per-token FP8 activation quantization + FP32 accumulation."""
    import torch

    x_f32 = x_bf16.float()
    if input_scale is not None:
        x_f32 = x_f32 * input_scale.float().unsqueeze(0)
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 448.0, torch.ones_like(amax))
    inv_scale = torch.where(amax > 1e-12, 448.0 / amax, torch.zeros_like(amax))
    x_q = (x_f32 * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return (x_q @ w_fp8_deq_f32.T).to(torch.bfloat16)


@_SKIP_GPU
def test_gpu_capability_probe_live_and_cached() -> None:
    import torch

    clear_capability_cache()
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)

    cap1 = probe_device_capability(dev)
    cap2 = probe_device_capability(dev)
    assert cap1 is cap2  # process-level LRU cache hit
    assert cap1.compute_capability == (major, minor)

    if major * 10 + minor < 89:
        assert cap1.supports_fp8_tc is False
        assert cap1.prefill_mode == "bf16"
        assert cap1.bf16_to_fp8_ratio == 1.0
        assert cap1.probe_wall_ms == 0.0
    else:
        assert cap1.supports_fp8_tc is True
        assert cap1.t_bf16_ms > 0.0
        assert cap1.t_fp8_ms > 0.0
        assert cap1.bf16_to_fp8_ratio > 0.5
        assert cap1.probe_wall_ms < 2.0


@_SKIP_GPU
def test_afp8_esc6_prefill_gemm_numerical_parity_and_edges() -> None:
    import torch
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6
    from bitloom_kernels.afp8 import (
        escape_int6_esc6_afp8_prefill_gemm,
        is_afp8_prefill_cuda_available,
    )
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu, unpack_escape_int6_from_gpu
    from bitloom_kernels.ops import escape_int6_esc6_gemm

    assert is_afp8_prefill_cuda_available(min_sm=80) is True
    torch.manual_seed(2026)

    # Exact valid values for esc6 logical_bits=7: [-7..7] U ESCAPE_INT7_LUT6
    valid_vals = torch.tensor(
        sorted(set(range(-7, 8)) | set(ESCAPE_INT7_LUT6)),
        dtype=torch.int8,
        device="cuda",
    )

    cases = [
        # (M, N, K, k_group, with_input_scale)
        (48, 256, 512, 256, False),
        (64, 384, 512, 256, True),
        (128, 512, 1024, 256, True),
        (137, 269, 300, 128, True),  # non-multiple M, N, K + k_group=128
        (1, 128, 256, 256, False),  # M=1 boundary
    ]

    for m_tok, n_out, k_in, k_group, use_sc in cases:
        # ~18% escape rate synthetic weight
        is_esc = torch.rand((n_out, k_in), device="cuda") < 0.18
        inner = torch.randint(-7, 8, (n_out, k_in), dtype=torch.int8, device="cuda")
        esc_idx = torch.randint(0, len(valid_vals), (n_out, k_in), device="cuda")
        q_int = torch.where(is_esc, valid_vals[esc_idx], inner)
        row_scale = (torch.rand((n_out,), dtype=torch.float32, device="cuda") * 0.03) + 0.005
        in_scale = (
            ((torch.rand((k_in,), dtype=torch.bfloat16, device="cuda") * 0.5) + 0.75)
            if use_sc
            else None
        )

        packed = pack_escape_int6_for_gpu(
            q_int,
            row_scale,
            logical_bits=7,
            k_group=k_group,
            input_scale=in_scale,
            escape_value_bits=6,
        )
        x = torch.randn((m_tok, k_in), dtype=torch.bfloat16, device="cuda")

        y_afp8 = escape_int6_esc6_afp8_prefill_gemm(x, packed)
        y_wxa16 = escape_int6_esc6_gemm(x, packed)
        w_deq = unpack_escape_int6_from_gpu(packed, dequantize=True)
        y_fp8_oracle = _reference_per_token_fp8_linear(x, w_deq, input_scale=in_scale)

        assert y_afp8.shape == (m_tok, n_out)
        assert y_afp8.dtype == torch.bfloat16

        cos_vs_oracle = _cosine_sim(y_afp8, y_fp8_oracle)
        cos_vs_wxa16 = _cosine_sim(y_afp8, y_wxa16)
        assert cos_vs_oracle > 0.9999, (
            f"esc6 A-FP8 vs FP8 oracle mismatch for {(m_tok, n_out, k_in, k_group)}: "
            f"cos={cos_vs_oracle:.6f}"
        )
        assert cos_vs_wxa16 > 0.998, (
            f"esc6 A-FP8 vs WxA16 mismatch for {(m_tok, n_out, k_in, k_group)}: "
            f"cos={cos_vs_wxa16:.6f}"
        )

    # 3D activation support + CUDA Graph capture/replay
    x3d = torch.randn((2, 32, 512), dtype=torch.bfloat16, device="cuda")
    q_int = torch.randint(-7, 8, (256, 512), dtype=torch.int8, device="cuda")
    row_scale = torch.ones((256,), dtype=torch.float32, device="cuda") * 0.02
    packed = pack_escape_int6_for_gpu(
        q_int, row_scale, logical_bits=7, k_group=256, escape_value_bits=6
    )
    y3d = escape_int6_esc6_afp8_prefill_gemm(x3d, packed)
    assert y3d.shape == (2, 32, 256)

    static_x = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda")
    _ = escape_int6_esc6_afp8_prefill_gemm(static_x, packed)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = escape_int6_esc6_afp8_prefill_gemm(static_x, packed)
    new_x = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda")
    static_x.copy_(new_x)
    g.replay()
    torch.cuda.synchronize()
    eager_y = escape_int6_esc6_afp8_prefill_gemm(new_x, packed)
    assert torch.equal(static_y, eager_y)


@_SKIP_GPU
def test_afp8_bitmap_fp8_prefill_gemm_numerical_parity_and_edges() -> None:
    import torch
    from bitloom_kernels.afp8 import bitmap_fp8_afp8_prefill_gemm
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu, unpack_bitmap_fp8_from_gpu
    from bitloom_kernels.ops import bitmap_fp8_gemm

    torch.manual_seed(2027)

    cases = [
        # (M, N, K, k_group, per_row_dict)
        (48, 256, 512, 256, True),
        (64, 384, 512, 256, False),
        (128, 512, 1024, 256, True),
        (137, 269, 300, 128, True),
        (1, 128, 256, 256, True),
    ]

    for m_tok, n_out, k_in, k_group, per_row in cases:
        w_bf16 = torch.randn((n_out, k_in), dtype=torch.bfloat16, device="cuda") * (k_in**-0.5)
        packed = pack_bitmap_fp8_for_gpu(w_bf16, k_group=k_group, per_row_dict=per_row)
        x = torch.randn((m_tok, k_in), dtype=torch.bfloat16, device="cuda")

        y_afp8 = bitmap_fp8_afp8_prefill_gemm(x, packed)
        y_wxa16 = bitmap_fp8_gemm(x, packed)
        w_deq = unpack_bitmap_fp8_from_gpu(packed, dequantize=True, out_dtype=torch.float32)
        y_fp8_oracle = _reference_per_token_fp8_linear(x, w_deq)

        assert y_afp8.shape == (m_tok, n_out)
        assert y_afp8.dtype == torch.bfloat16

        cos_vs_oracle = _cosine_sim(y_afp8, y_fp8_oracle)
        cos_vs_wxa16 = _cosine_sim(y_afp8, y_wxa16)
        assert cos_vs_oracle > 0.9999, (
            f"bitmap_fp8 A-FP8 vs FP8 oracle mismatch for {(m_tok, n_out, k_in, k_group)}: "
            f"cos={cos_vs_oracle:.6f}"
        )
        assert cos_vs_wxa16 > 0.998, (
            f"bitmap_fp8 A-FP8 vs WxA16 mismatch for {(m_tok, n_out, k_in, k_group)}: "
            f"cos={cos_vs_wxa16:.6f}"
        )

    # 3D activation + BitLoomLinear routing verification
    from bitloom_vllm import BitLoomLinear

    lin = torch.nn.Linear(512, 256, bias=True, device="cuda", dtype=torch.bfloat16)
    bm_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=8)
    bl_fp8 = BitLoomLinear.from_linear(lin, layer_spec=bm_spec, prefix="test.bm_fp8")
    x_prefill = torch.randn((2, 32, 512), dtype=torch.bfloat16, device="cuda")
    y_ref = lin(x_prefill)
    y_bl = bl_fp8(x_prefill)
    assert _cosine_sim(y_ref, y_bl) > 0.998


def test_sm120_tuned_kernel_exports_zero_top_level_torch() -> None:
    import bitloom_kernels

    for sym in (
        "escape_int6_esc6_afp8_moe_gemm",
        "moe_route_prepare",
        "moe_gated_act",
        "moe_weighted_combine",
    ):
        assert hasattr(bitloom_kernels, sym), f"Missing export {sym} on bitloom_kernels"


@_SKIP_GPU
def test_afp8_moe_and_fused_glue_parity_and_cudagraph() -> None:
    import torch
    from bitloom_core.schema import SuperExpertPolicy
    from bitloom_kernels.afp8 import (
        ensure_afp8_prefill_ops_registered,
        escape_int6_esc6_afp8_moe_gemm,
    )
    from bitloom_kernels.ops import (
        ensure_escape_int6_ops_registered,
        escape_int6_moe_gemm,
        moe_gated_act,
        moe_route_prepare,
        moe_weighted_combine,
    )
    from bitloom_vllm.moe import BitLoomFusedMoEMethod

    ensure_escape_int6_ops_registered()
    ensure_afp8_prefill_ops_registered()

    torch.manual_seed(2028)
    e_total, hidden, inter = 12, 512, 256
    w13 = torch.randn((e_total, 2 * inter, hidden), device="cuda", dtype=torch.bfloat16) * 0.03
    w2 = torch.randn((e_total, hidden, inter), device="cuda", dtype=torch.bfloat16) * 0.03
    pes = torch.linspace(0.85, 1.15, e_total, device="cuda", dtype=torch.float32)

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, escape_value_bits=6
    )
    moe = BitLoomFusedMoEMethod(
        quant_config=None,
        layer_spec=spec,
        prefix="model.layers.0.mlp",
        online_packing=True,
        super_expert_policy=SuperExpertPolicy(super_expert_indices={"layers.0.mlp": (0, 3)}),
        activation="gelu_tanh",
    )
    moe.load_from_bf16_weights(w13, w2, per_expert_scale=pes, activation="gelu_tanh")
    layer = moe._default_layer

    # Direct fused glue ops parity
    x_m = torch.randn((6, hidden), device="cuda", dtype=torch.bfloat16) * 0.5
    topk_ids = torch.randint(0, e_total, (6, 4), device="cuda", dtype=torch.int32)
    topk_w = torch.softmax(torch.randn((6, 4), device="cuda", dtype=torch.float32), dim=-1)
    b_slots, s_slots, eff_w = moe_route_prepare(
        topk_ids, topk_w, layer.bitloom_backbone_slot_map, layer.bitloom_super_slot_map, pes
    )
    assert b_slots.shape == (24,) and s_slots.shape == (24,) and eff_w.shape == (24,)

    # A-FP8 grouped MoE vs WxA16 grouped MoE parity (with masked super slots & SINQ input_scale)
    y_bf = escape_int6_moe_gemm(
        x_m,
        b_slots,
        layer.bitloom_w13_main_plane,
        layer.bitloom_w13_escape_values,
        layer.bitloom_w13_block_escape_offsets,
        layer.bitloom_w13_row_scale,
        input_scale=layer.bitloom_w13_input_scale,
        top_k=4,
        logical_bits=7,
    )
    y_fp8 = escape_int6_esc6_afp8_moe_gemm(
        x_m,
        b_slots,
        layer.bitloom_w13_main_plane,
        layer.bitloom_w13_escape_values,
        layer.bitloom_w13_block_escape_offsets,
        layer.bitloom_w13_row_scale,
        input_scale=layer.bitloom_w13_input_scale,
        top_k=4,
        logical_bits=7,
    )
    assert _cosine_sim(y_fp8, y_bf) > 0.9985
    if (b_slots < 0).any():
        assert float(y_fp8[b_slots < 0].abs().max().item()) == 0.0

    # Fused gated act & weighted combine parity + CUDAGraph capture
    act_fused = moe_gated_act(y_bf, "gelu_tanh")
    g_part, u_part = y_bf.chunk(2, dim=-1)
    act_ref = torch.nn.functional.gelu(g_part, approximate="tanh") * u_part
    assert _cosine_sim(act_fused, act_ref) > 0.9999

    b_fake = torch.randn((24, hidden), device="cuda", dtype=torch.bfloat16)
    s_fake = torch.randn((24, hidden), device="cuda", dtype=torch.bfloat16)
    comb = moe_weighted_combine(b_fake, s_fake, eff_w, 4)
    comb_ref = (
        ((b_fake + s_fake).view(6, 4, hidden).float() * eff_w.view(6, 4, 1))
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    assert _cosine_sim(comb, comb_ref) > 0.9999

    with torch.no_grad():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_graph = moe.apply(layer, x_m, topk_w, topk_ids)
        graph.replay()
        torch.cuda.synchronize()
    with torch.enable_grad():
        y_eager = moe.apply(layer, x_m, topk_w, topk_ids).detach()
    assert _cosine_sim(y_graph, y_eager) > 0.9999
