"""Unit & GPU parity tests for W096: Format v2 (`escape_int7_v2`) A-FP8 Prefill (Dense + MoE)."""

from __future__ import annotations

import importlib.util
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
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

from bitloom_core.schema import FormatPrimitive, LayerFormatSpec  # noqa: E402
from bitloom_kernels.capability import (  # noqa: E402
    DeviceCapability,
    capability_cache_epoch,
    clear_capability_cache,
    probe_device_capability,
)
from bitloom_kernels.jit import get_kernel_extension_spec  # noqa: E402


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
# Pure-CPU tests (run in lightweight CPU .venv and Open-Core csrc-free exports)
# ---------------------------------------------------------------------------


def _fp8_e4m3_to_float(byte: int) -> float:
    sign = -1.0 if (byte & 0x80) else 1.0
    exp4 = (byte >> 3) & 0xF
    mant3 = byte & 0x7
    if exp4 == 0:
        return sign * (mant3 / 512.0)
    if exp4 == 15 and mant3 == 7:
        return float("nan")
    return sign * (2.0 ** (exp4 - 7)) * (1.0 + mant3 / 8.0)


def test_esc7_v2_alu_fp8_e4m3_64_codes_zero_ulp() -> None:
    """Verify Format v2 LSB-sign ALU formula `((c & 1) << 7) | (0x50 + (c >> 1))` is 0-ULP."""
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6

    # Format v2 LSB-sign ordering: c = (j << 1) | neg, j in [0..31], neg in {0, 1}.
    # Positive values in ESCAPE_INT7_LUT6 live at indices 32..63 (`8..120`).
    pos_lut = ESCAPE_INT7_LUT6[32:]
    assert len(pos_lut) == 32

    seen_vals: set[float] = set()
    for c in range(64):
        j = c >> 1
        neg = c & 1
        expected = float(-pos_lut[j] if neg else pos_lut[j])

        # 1. Exact ALU FP8 E4M3 formula used in afp8_esc7_v2_code_to_e4m3_alu
        fp8_u8 = ((c & 1) << 7) | (0x50 + (c >> 1))
        assert 0 <= fp8_u8 <= 0xFF
        assert (fp8_u8 & 0x7F) != 0x7F  # never E4M3 NaN
        decoded_fp8 = _fp8_e4m3_to_float(fp8_u8)
        assert decoded_fp8 == expected, (
            f"c={c} (j={j}, neg={neg}): fp8={fp8_u8:#x} decoded={decoded_fp8} != {expected}"
        )

        # 2. Exact IEEE-754 FP32/BF16 formula used in escape_int7_v2_kernels.cuh
        f32_bits = (neg << 31) | (0x41000000 + (j << 20))
        assert (f32_bits & 0x000FFFFF) == 0
        decoded_f32 = struct.unpack("<f", struct.pack("<I", f32_bits))[0]
        assert decoded_f32 == expected
        assert decoded_fp8 == decoded_f32
        seen_vals.add(expected)

    assert len(seen_vals) == 64
    # Sub-mode prefix property: 4-bit (0..15) -> +-8..+-15; 5-bit (0..31) -> +-8..+-30
    vals_4b = sorted(abs(_fp8_e4m3_to_float(((c & 1) << 7) | (0x50 + (c >> 1)))) for c in range(16))
    vals_5b = sorted(abs(_fp8_e4m3_to_float(((c & 1) << 7) | (0x50 + (c >> 1)))) for c in range(32))
    assert max(vals_4b) == 15.0 and min(vals_4b) == 8.0
    assert max(vals_5b) == 30.0 and min(vals_5b) == 8.0


def test_afp8_v2_extension_spec_and_exports_cpu() -> None:
    import bitloom_kernels
    import bitloom_kernels.afp8 as afp8_mod

    spec = get_kernel_extension_spec("afp8_prefill")
    assert "afp8_escape_int7_v2_gemm" in spec.op_names
    assert "afp8_escape_int7_v2_moe_gemm" in spec.op_names
    assert hasattr(afp8_mod, "afp8_escape_int7_v2_gemm")
    assert hasattr(afp8_mod, "afp8_escape_int7_v2_moe_gemm")
    assert "afp8_escape_int7_v2_gemm" in bitloom_kernels.__all__
    assert "afp8_escape_int7_v2_moe_gemm" in bitloom_kernels.__all__
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def test_v2_afp8_capability_env_alias_and_sm86_guard_cpu() -> None:
    clear_capability_cache()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BITLOOM_PREFILL_")
        and not k.startswith("BITLOOM_AFP8_")
        and k != "VLLM_BITLOOM_AFP8_PREFILL"
    }

    with mock.patch.dict(os.environ, {**clean_env, "VLLM_BITLOOM_AFP8_PREFILL": "1"}, clear=True):
        # SM120 / SM89 respect explicit VLLM_BITLOOM_AFP8_PREFILL=1
        cap_120 = probe_device_capability(_mock_compute_capability=(12, 0))
        assert cap_120.prefill_mode == "fp8"
        assert cap_120.afp8_min_m == 48

        cap_89 = probe_device_capability(_mock_compute_capability=(8, 9))
        assert cap_89.prefill_mode == "fp8"

        # SM86 hardware guard stays strictly WxA16 BF16 even when forced
        cap_86 = probe_device_capability(_mock_compute_capability=(8, 6))
        assert cap_86.supports_fp8_tc is False
        assert cap_86.prefill_mode == "bf16"

    # BITLOOM_PREFILL_MODE takes precedence over VLLM_BITLOOM_AFP8_PREFILL
    with mock.patch.dict(
        os.environ,
        {**clean_env, "VLLM_BITLOOM_AFP8_PREFILL": "1", "BITLOOM_PREFILL_MODE": "bf16"},
        clear=True,
    ):
        cap_override = probe_device_capability(_mock_compute_capability=(12, 0))
        assert cap_override.prefill_mode == "bf16"


def test_v2_linear_afp8_eligibility_and_frozen_policy_cpu() -> None:
    from bitloom_vllm.linear import (
        _inspect_layer_afp8_eligibility,
        _resolve_layer_afp8_policy,
        summarize_afp8_load_policy,
    )

    cap_sm120_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.31,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.1,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )
    cap_sm86 = DeviceCapability(
        compute_capability=(8, 6),
        supports_fp8_tc=False,
        t_bf16_ms=0.0,
        t_fp8_ms=0.0,
        bf16_to_fp8_ratio=1.0,
        prefill_mode="bf16",
        afp8_min_m=48,
        probe_wall_ms=0.0,
    )

    v2_layer = SimpleNamespace(
        bitloom_offset_page_bases=object(),
        bitloom_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7),
    )
    assert _inspect_layer_afp8_eligibility(v2_layer) == (True, 7, True)

    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_sm120_throttled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
    ):
        min_m = _resolve_layer_afp8_policy(v2_layer, "cuda:0")
        assert min_m == 48
        assert v2_layer._bitloom_afp8_eligible is True
        assert v2_layer._bitloom_afp8_min_m == 48
        assert v2_layer._bitloom_afp8_epoch == capability_cache_epoch()
        summary = summarize_afp8_load_policy([v2_layer], device="cuda:0", log=False)
        assert summary.esc6_eligible_layers == 1
        assert summary.other_excluded_layers == 0
        assert summary.effective_afp8_min_m == 48

    # SM86 stays pure WxA16 (afp8_min_m == 0)
    with mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_sm86):
        min_m_86 = _resolve_layer_afp8_policy(v2_layer, "cuda:0")
        assert min_m_86 == 0
        assert v2_layer._bitloom_afp8_eligible is True
        assert v2_layer._bitloom_afp8_min_m == 0

    # Registration error falls back cleanly to 0
    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_sm120_throttled),
        mock.patch(
            "bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered",
            side_effect=RuntimeError("mock missing afp8_prefill.so"),
        ),
    ):
        assert _resolve_layer_afp8_policy(v2_layer, "cuda:0") == 0
        assert v2_layer._bitloom_afp8_reg_error is not None


def test_v2_moe_afp8_policy_and_shape_gating_cpu() -> None:
    from bitloom_vllm.moe import _moe_v2_afp8_shape_ok, _resolve_moe_afp8_policy

    cap_sm120_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.31,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.1,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )
    cap_sm86 = DeviceCapability(
        compute_capability=(8, 6),
        supports_fp8_tc=False,
        t_bf16_ms=0.0,
        t_fp8_ms=0.0,
        bf16_to_fp8_ratio=1.0,
        prefill_mode="bf16",
        afp8_min_m=48,
        probe_wall_ms=0.0,
    )

    moe_v2_layer = SimpleNamespace(
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_shared_mode="escape_int7_v2",
        bitloom_w13_main_plane=SimpleNamespace(shape=(8, 1024, 4, 32)),
        bitloom_w2_main_plane=SimpleNamespace(shape=(8, 1024, 2, 32)),
    )
    assert _moe_v2_afp8_shape_ok(moe_v2_layer, hidden_size=1024, inter_size=512) is True

    moe_k128_layer = SimpleNamespace(
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_w13_main_plane=SimpleNamespace(shape=(8, 1024, 8, 16)),
        bitloom_w2_main_plane=SimpleNamespace(shape=(8, 1024, 4, 16)),
    )
    assert _moe_v2_afp8_shape_ok(moe_k128_layer, hidden_size=1024, inter_size=512) is False

    moe_v1_layer = SimpleNamespace(bitloom_backbone_mode="escape_int6", bitloom_shared_mode="none")

    with (
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_sm120_throttled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
    ):
        assert _resolve_moe_afp8_policy(moe_v2_layer, "cuda:0") == 48
        assert moe_v2_layer._bitloom_afp8_eligible is True
        assert moe_v2_layer._bitloom_afp8_min_m == 48
        assert _resolve_moe_afp8_policy(moe_v1_layer, "cuda:0") == 0
        assert moe_v1_layer._bitloom_afp8_eligible is False

    with mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_sm86):
        assert _resolve_moe_afp8_policy(moe_v2_layer, "cuda:0") == 0
        assert moe_v2_layer._bitloom_afp8_min_m == 0


def test_w106_moe_routed_vs_dense_policy_and_zero_sync_cpu() -> None:
    from bitloom_vllm.moe import (
        _get_moe_afp8_min_m,
        _resolve_moe_afp8_policy,
        _should_use_moe_routed_afp8,
    )

    cap_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.39,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.9,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
        afp8_routed_enable=True,
        afp8_routed_min_pairs=256,
        afp8_routed_min_pairs_per_expert=4.0,
    )
    cap_routed_disabled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.39,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.9,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
        afp8_routed_enable=False,
        afp8_routed_min_pairs=256,
        afp8_routed_min_pairs_per_expert=4.0,
    )

    # Gemma 4 26B geometry: E=128 (124 backbone + 4 super), H=2816, I=704
    gemma_layer = SimpleNamespace(
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_shared_mode="escape_int7_v2",
        bitloom_num_experts=128,
        bitloom_w13_main_plane=SimpleNamespace(shape=(124, 1408, 11, 32)),
        bitloom_w2_main_plane=SimpleNamespace(shape=(124, 2816, 3, 32)),
    )

    # Fake torch module simulating active CUDA Graph capture (no probing or host sync allowed)
    fake_capturing_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_current_stream_capturing=lambda: True,
        ),
    )

    with (
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
    ):
        assert _resolve_moe_afp8_policy(gemma_layer, "cuda:0") == 48
        assert gemma_layer._bitloom_afp8_routed_enable is True
        assert gemma_layer._bitloom_afp8_routed_min_pairs == 256
        assert gemma_layer._bitloom_afp8_routed_min_pairs_per_expert == 4.0

    # Under CUDA Graph capture, frozen policy must never call probe_device_capability again
    with mock.patch(
        "bitloom_vllm.moe.probe_device_capability",
        side_effect=AssertionError("Must not re-probe during CUDA Graph capture"),
    ):
        # Dense shared expert threshold remains 48
        assert _get_moe_afp8_min_m(gemma_layer, "cuda:0", fake_capturing_torch) == 48

        # Gemma 4 B=4 (M=12, P=96) and B=8 (M=24, P=192) stay on BF16 WxA16
        assert (
            _should_use_moe_routed_afp8(
                gemma_layer,
                "cuda:0",
                fake_capturing_torch,
                num_pairs=96,
                num_experts=128,
                hidden_size=2816,
                inter_size=704,
            )
            is False
        )
        assert (
            _should_use_moe_routed_afp8(
                gemma_layer,
                "cuda:0",
                fake_capturing_torch,
                num_pairs=192,
                num_experts=128,
                hidden_size=2816,
                inter_size=704,
            )
            is False
        )
        # B=16 (M=48, P=384): P>=256 but P/E=3.0 < 4.0 -> routed stays BF16
        assert (
            _should_use_moe_routed_afp8(
                gemma_layer,
                "cuda:0",
                fake_capturing_torch,
                num_pairs=384,
                num_experts=128,
                hidden_size=2816,
                inter_size=704,
            )
            is False
        )
        # Large prefill (M=64, P=512, P/E=4.0) activates routed A-FP8
        assert (
            _should_use_moe_routed_afp8(
                gemma_layer,
                "cuda:0",
                fake_capturing_torch,
                num_pairs=512,
                num_experts=128,
                hidden_size=2816,
                inter_size=704,
            )
            is True
        )

    # BITLOOM_AFP8_ROUTED_ENABLE=0 disables routed A-FP8 while keeping dense shared active
    with (
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_routed_disabled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
    ):
        assert _resolve_moe_afp8_policy(gemma_layer, "cuda:0") == 48
        assert gemma_layer._bitloom_afp8_min_m == 48
        assert gemma_layer._bitloom_afp8_routed_enable is False
        assert (
            _should_use_moe_routed_afp8(
                gemma_layer,
                "cuda:0",
                fake_capturing_torch,
                num_pairs=2048,
                num_experts=128,
                hidden_size=2816,
                inter_size=704,
            )
            is False
        )

    # Registration failure disables both dense and routed cleanly
    with (
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
        mock.patch(
            "bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered",
            side_effect=RuntimeError("mock missing afp8_prefill.so"),
        ),
    ):
        assert _resolve_moe_afp8_policy(gemma_layer, "cuda:0") == 0
        assert gemma_layer._bitloom_afp8_routed_enable is False


def test_w106_moe_gated_act_w2_input_scale_feature_detect_cpu() -> None:
    from bitloom_vllm.moe import _run_moe_gated_act_with_optional_scale

    gu_tok = SimpleNamespace(name="gu")
    slots_tok = SimpleNamespace(name="slots")
    scale_2d = SimpleNamespace(ndim=2, name="w2_scale_2d")
    scale_1d = SimpleNamespace(ndim=1, name="w2_scale_1d")

    # 1. Legacy moe_gated_act(gu, activation="silu") -> seamless fallback to W2 input_scale
    seen_legacy: list[tuple[object, str]] = []

    def _legacy_gated_act(gu, activation="silu"):
        seen_legacy.append((gu, activation))
        return "act_legacy"

    with mock.patch("bitloom_vllm.moe.moe_gated_act", _legacy_gated_act):
        act, rem = _run_moe_gated_act_with_optional_scale(
            gu_tok,
            "gelu_tanh",
            scale_2d,
            backbone_slots=slots_tok,
            has_super_experts=True,
        )
        assert act == "act_legacy"
        assert rem is scale_2d
        assert seen_legacy == [(gu_tok, "gelu_tanh")]

    # 2. Generic (*args, **kwargs) wrapper must NOT falsely trigger scale fusion
    def _varargs_gated_act(*args, **kwargs):
        assert "w2_input_scale" not in kwargs and "output_scale" not in kwargs
        return "act_varargs"

    with mock.patch("bitloom_vllm.moe.moe_gated_act", _varargs_gated_act):
        act, rem = _run_moe_gated_act_with_optional_scale(
            gu_tok,
            "silu",
            scale_2d,
            backbone_slots=slots_tok,
            has_super_experts=False,
        )
        assert act == "act_varargs"
        assert rem is scale_2d

    # 3. Fused op with w2_input_scale + backbone_slots fuses 2D per-expert scale (even w/ Super)
    seen_fused: list[dict[str, object]] = []

    def _fused_gated_act(gu, activation="silu", *, w2_input_scale=None, backbone_slots=None):
        seen_fused.append(
            {
                "gu": gu,
                "activation": activation,
                "w2_input_scale": w2_input_scale,
                "backbone_slots": backbone_slots,
            }
        )
        return "act_fused"

    with mock.patch("bitloom_vllm.moe.moe_gated_act", _fused_gated_act):
        act, rem = _run_moe_gated_act_with_optional_scale(
            gu_tok,
            "gelu_tanh",
            scale_2d,
            backbone_slots=slots_tok,
            has_super_experts=True,
        )
        assert act == "act_fused"
        assert rem is None  # W2 receives input_scale=None
        assert seen_fused[-1] == {
            "gu": gu_tok,
            "activation": "gelu_tanh",
            "w2_input_scale": scale_2d,
            "backbone_slots": slots_tok,
        }

        # Builtin shared expert (1D scale, no slots) also fuses when slots param is optional
        act_sh, rem_sh = _run_moe_gated_act_with_optional_scale(
            gu_tok,
            "silu",
            scale_1d,
            backbone_slots=None,
            has_super_experts=False,
        )
        assert act_sh == "act_fused"
        assert rem_sh is None
        assert seen_fused[-1]["w2_input_scale"] is scale_1d
        assert seen_fused[-1]["backbone_slots"] is None

    # 4. Alternate kwarg names (output_scale + slot_ids) work seamlessly
    seen_alt: list[dict[str, object]] = []

    def _alt_gated_act(gu, activation="silu", *, output_scale=None, slot_ids=None):
        seen_alt.append({"output_scale": output_scale, "slot_ids": slot_ids})
        return "act_alt"

    with mock.patch("bitloom_vllm.moe.moe_gated_act", _alt_gated_act):
        act, rem = _run_moe_gated_act_with_optional_scale(
            gu_tok, "silu", scale_2d, backbone_slots=slots_tok, has_super_experts=True
        )
        assert act == "act_alt"
        assert rem is None
        assert seen_alt == [{"output_scale": scale_2d, "slot_ids": slots_tok}]

    # 5. 1D-only output_scale op (no slots param): fuses 1D shared, refuses 2D or Super-shared 1D
    seen_1d: list[object] = []

    def _scale_1d_only_act(gu, activation="silu", *, output_scale=None):
        seen_1d.append(output_scale)
        return "act_1d"

    with mock.patch("bitloom_vllm.moe.moe_gated_act", _scale_1d_only_act):
        _, rem_2d = _run_moe_gated_act_with_optional_scale(
            gu_tok, "silu", scale_2d, backbone_slots=slots_tok, has_super_experts=False
        )
        assert rem_2d is scale_2d  # Must NOT pass 2D [E_b, I] without slot indexing
        assert seen_1d[-1] is None

        _, rem_super = _run_moe_gated_act_with_optional_scale(
            gu_tok, "silu", scale_1d, backbone_slots=slots_tok, has_super_experts=True
        )
        assert rem_super is scale_1d  # Must NOT corrupt unscaled Super Expert rows
        assert seen_1d[-1] is None

        _, rem_dense = _run_moe_gated_act_with_optional_scale(
            gu_tok, "silu", scale_1d, backbone_slots=None, has_super_experts=False
        )
        assert rem_dense is None
        assert seen_1d[-1] is scale_1d


def test_w106_apply_routed_cuda_policy_reuse_and_zero_item_sync_cpu() -> None:
    """Exercise `_apply_routed_cuda` end-to-end on pure CPU with poison `.item()` tensors."""
    from bitloom_vllm.moe import BitLoomFusedMoEMethod, ReverseMoEPartition

    class _NoSyncTensor:
        def __init__(self, shape: tuple[int, ...], *, dtype: str = "bf16", device: str = "cuda:0"):
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self.ndim = len(shape)

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> _NoSyncTensor:
            return self

        def to(self, dtype: str) -> _NoSyncTensor:
            return _NoSyncTensor(self.shape, dtype=dtype, device=self.device)

        def item(self) -> float:
            raise AssertionError("Forbidden host-device .item() sync in routed MoE hot path!")

        def tolist(self) -> list[object]:
            raise AssertionError("Forbidden host-device .tolist() sync in routed MoE hot path!")

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        is_grad_enabled=lambda: False,
        empty=lambda shape, dtype="bf16", device="cuda:0": _NoSyncTensor(
            tuple(shape), dtype=dtype, device=device
        ),
        zeros=lambda shape, dtype="bf16", device="cuda:0": _NoSyncTensor(
            tuple(shape), dtype=dtype, device=device
        ),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_current_stream_capturing=lambda: False,
        ),
    )

    cap_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.39,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.9,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )

    part = ReverseMoEPartition(
        layer_name="layers.0.mlp",
        num_experts=128,
        super_expert_ids=(0, 1, 2, 3),
        backbone_expert_ids=tuple(range(4, 128)),
    )
    w2_scale_2d = _NoSyncTensor((124, 704))
    layer = SimpleNamespace(
        bitloom_partition=part,
        bitloom_num_experts=128,
        bitloom_hidden_size=2816,
        bitloom_intermediate_size=704,
        bitloom_logical_bits=7,
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_shared_mode="none",
        bitloom_super_hit_count=_NoSyncTensor((1,)),
        bitloom_w13_main_plane=_NoSyncTensor((124, 1408, 11, 32)),
        bitloom_w13_escape_values=_NoSyncTensor((1024,)),
        bitloom_w13_offset_page_bases=_NoSyncTensor((64,)),
        bitloom_w13_offset_local_u16=_NoSyncTensor((1024,)),
        bitloom_w13_row_scale=_NoSyncTensor((124, 1408)),
        bitloom_w13_input_scale=_NoSyncTensor((124, 2816)),
        bitloom_w2_main_plane=_NoSyncTensor((124, 2816, 3, 32)),
        bitloom_w2_escape_values=_NoSyncTensor((1024,)),
        bitloom_w2_offset_page_bases=_NoSyncTensor((64,)),
        bitloom_w2_offset_local_u16=_NoSyncTensor((1024,)),
        bitloom_w2_row_scale=_NoSyncTensor((124, 2816)),
        bitloom_w2_input_scale=w2_scale_2d,
        bitloom_super_w13=_NoSyncTensor((4, 1408, 2816)),
        bitloom_super_w2=_NoSyncTensor((4, 2816, 704)),
    )
    method = BitLoomFusedMoEMethod(
        quant_config=None,
        layer_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7),
        prefix="layers.0.mlp",
    )

    events: dict[str, list[dict[str, object]]] = {
        "build_groups": [],
        "bf16_moe": [],
        "afp8_moe": [],
        "super_moe": [],
        "gated_act": [],
    }

    def _spy_build_groups(slots, num_experts, *, top_k=1, num_tokens=0, hit_counter=None):
        token = (f"groups_{len(events['build_groups'])}", num_experts, top_k, num_tokens)
        events["build_groups"].append(
            {"num_experts": num_experts, "top_k": top_k, "token": token, "is_super": hit_counter}
        )
        return token

    def _spy_bf16_moe(
        x,
        slots,
        mp,
        ev,
        pb,
        loc,
        rs,
        *,
        input_scale=None,
        top_k=1,
        out=None,
        skip_invalid_zero=False,
        prebuilt_groups=None,
        use_pairs_as_tokens=False,
    ):
        events["bf16_moe"].append(
            {
                "input_scale": input_scale,
                "top_k": top_k,
                "prebuilt_groups": prebuilt_groups,
                "use_pairs_as_tokens": use_pairs_as_tokens,
            }
        )
        return out

    def _spy_afp8_prebuilt_moe(
        x,
        slots,
        mp,
        ev,
        pb,
        loc,
        rs,
        input_scale=None,
        *,
        token_indices=None,
        top_k=1,
        out=None,
        skip_invalid_zero=False,
        prebuilt_groups=None,
        use_pairs_as_tokens=False,
    ):
        events["afp8_moe"].append(
            {
                "input_scale": input_scale,
                "top_k": top_k,
                "out": out,
                "skip_invalid_zero": skip_invalid_zero,
                "prebuilt_groups": prebuilt_groups,
                "use_pairs_as_tokens": use_pairs_as_tokens,
            }
        )
        return out if out is not None else _NoSyncTensor((slots.shape[0], mp.shape[1]))

    def _spy_super_moe(*args, **kwargs):
        events["super_moe"].append(kwargs)
        return kwargs.get("out")

    def _spy_gated_act_fused(gu, activation="silu", *, w2_input_scale=None, backbone_slots=None):
        events["gated_act"].append(
            {"w2_input_scale": w2_input_scale, "backbone_slots": backbone_slots}
        )
        return _NoSyncTensor((gu.shape[0], gu.shape[1] // 2))

    def _spy_combine(out_buf, s_out, eff_w, top_k, **kwargs):
        return _NoSyncTensor((eff_w.shape[0] // top_k, out_buf.shape[1]))

    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
        mock.patch("bitloom_vllm.moe.escape_int6_moe_build_groups", side_effect=_spy_build_groups),
        mock.patch("bitloom_vllm.moe.escape_int7_v2_moe_gemm", side_effect=_spy_bf16_moe),
        mock.patch("bitloom_vllm.moe.afp8_escape_int7_v2_moe_gemm", _spy_afp8_prebuilt_moe),
        mock.patch("bitloom_vllm.moe.bf16_indexed_moe_gemm", side_effect=_spy_super_moe),
        mock.patch("bitloom_vllm.moe.moe_gated_act", _spy_gated_act_fused),
        mock.patch("bitloom_vllm.moe.moe_weighted_combine", side_effect=_spy_combine),
    ):
        # 1. Gemma 4 B=4 (M=12, P=96) and B=8 (M=24, P=192): MUST stay BF16 WxA16!
        for m_tok in (12, 24):
            for lst in events.values():
                lst.clear()
            p_len = m_tok * 8
            y = method._apply_routed_cuda(
                layer,
                _NoSyncTensor((m_tok, 2816)),
                _NoSyncTensor((p_len,)),
                _NoSyncTensor((p_len,)),
                8,
                activation="gelu_tanh",
                eff_weights=_NoSyncTensor((p_len,)),
            )
            assert y.shape == (m_tok, 2816)
            assert len(events["afp8_moe"]) == 0
            assert len(events["bf16_moe"]) == 2
            # Single backbone group-build reused across W13 and W2
            b_builds = [e for e in events["build_groups"] if e["num_experts"] == 124]
            assert len(b_builds) == 1
            assert events["bf16_moe"][0]["prebuilt_groups"] is b_builds[0]["token"]
            assert events["bf16_moe"][1]["prebuilt_groups"] is b_builds[0]["token"]
            assert events["bf16_moe"][1]["use_pairs_as_tokens"] is True
            # Fused w2_input_scale passed to moe_gated_act and removed from W2
            assert events["gated_act"][0]["w2_input_scale"] is w2_scale_2d
            assert events["bf16_moe"][1]["input_scale"] is None

        # 2. Large prefill (M=64, P=512, P/E=4.0): activates routed A-FP8 + single group-build reuse
        for lst in events.values():
            lst.clear()
        y_prefill = method._apply_routed_cuda(
            layer,
            _NoSyncTensor((64, 2816)),
            _NoSyncTensor((512,)),
            _NoSyncTensor((512,)),
            8,
            activation="gelu_tanh",
            eff_weights=_NoSyncTensor((512,)),
        )
        assert y_prefill.shape == (64, 2816)
        assert len(events["bf16_moe"]) == 0
        assert len(events["afp8_moe"]) == 2
        b_builds = [e for e in events["build_groups"] if e["num_experts"] == 124]
        assert len(b_builds) == 1
        assert events["afp8_moe"][0]["prebuilt_groups"] is b_builds[0]["token"]
        assert events["afp8_moe"][1]["prebuilt_groups"] is b_builds[0]["token"]
        assert events["afp8_moe"][0]["use_pairs_as_tokens"] is False
        assert events["afp8_moe"][1]["use_pairs_as_tokens"] is True
        assert events["afp8_moe"][0]["skip_invalid_zero"] is True
        assert events["afp8_moe"][1]["skip_invalid_zero"] is True
        assert events["gated_act"][0]["w2_input_scale"] is w2_scale_2d
        assert events["afp8_moe"][1]["input_scale"] is None

    # 3. Legacy A-FP8 (no prebuilt_groups) & legacy moe_gated_act (no w2_input_scale) fallback
    def _spy_afp8_legacy_moe(
        x,
        slots,
        mp,
        ev,
        pb,
        loc,
        rs,
        input_scale=None,
        *,
        token_indices=None,
        top_k=1,
    ):
        events["afp8_moe"].append({"input_scale": input_scale, "top_k": top_k})
        return _NoSyncTensor((slots.shape[0], mp.shape[1]))

    def _spy_gated_act_legacy(gu, activation="silu"):
        events["gated_act"].append({"activation": activation})
        return _NoSyncTensor((gu.shape[0], gu.shape[1] // 2))

    for lst in events.values():
        lst.clear()
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered", return_value=None),
        mock.patch("bitloom_vllm.moe.escape_int6_moe_build_groups", side_effect=_spy_build_groups),
        mock.patch("bitloom_vllm.moe.escape_int7_v2_moe_gemm", side_effect=_spy_bf16_moe),
        mock.patch("bitloom_vllm.moe.afp8_escape_int7_v2_moe_gemm", _spy_afp8_legacy_moe),
        mock.patch("bitloom_vllm.moe.bf16_indexed_moe_gemm", side_effect=_spy_super_moe),
        mock.patch("bitloom_vllm.moe.moe_gated_act", _spy_gated_act_legacy),
        mock.patch("bitloom_vllm.moe.moe_weighted_combine", side_effect=_spy_combine),
    ):
        y_legacy = method._apply_routed_cuda(
            layer,
            _NoSyncTensor((64, 2816)),
            _NoSyncTensor((512,)),
            _NoSyncTensor((512,)),
            8,
            activation="gelu_tanh",
            eff_weights=_NoSyncTensor((512,)),
        )
        assert y_legacy.shape == (64, 2816)
        assert len(events["afp8_moe"]) == 2
        b_builds = [e for e in events["build_groups"] if e["num_experts"] == 124]
        assert len(b_builds) == 0  # Do not waste a group-build launch when op cannot consume it
        assert events["afp8_moe"][1]["input_scale"] is w2_scale_2d  # Seamless W2 fallback


def test_afp8_v2_cuda_source_contracts_cpu() -> None:
    """Static source-level contracts for W096 v2 CUDA kernels (skipped in csrc-free exports)."""
    csrc_dir = _REPO_ROOT / "packages" / "kernels" / "csrc" / "afp8_prefill"
    kernels_path = csrc_dir / "afp8_prefill_kernels.cuh"
    bindings_path = csrc_dir / "bindings.cpp"
    if not kernels_path.exists():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    kernels_cuh = "\n".join(p.read_text(encoding="utf-8") for p in sorted(csrc_dir.glob("*.cuh")))
    cuda_cu = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted([*csrc_dir.glob("*.cu"), csrc_dir / "_afp8_cuda_common.cuh"])
    )
    bindings_cpp = bindings_path.read_text(encoding="utf-8")

    # Pure-ALU v2 primitives and zero constant-memory LUTs
    assert "__constant__" not in kernels_cuh
    assert "kEsc6Lut" not in kernels_cuh
    assert "afp8_esc7_v2_code_to_e4m3_alu" in kernels_cuh
    assert "afp8_load_esc_v2_block_range" in kernels_cuh
    assert "afp8_prefetch_esc7_v2_16row_warp" in kernels_cuh
    assert "afp8_decode_esc7_v2_word8_direct_smem" in kernels_cuh
    assert "afp8_decode_esc7_v2_word8_direct_gmem_cold" in kernels_cuh
    assert "afp8_prefill_esc7_v2_gemm_kernel" in kernels_cuh
    assert "afp8_esc7_v2_direct_tc_smallm_kernel" in kernels_cuh
    assert "afp8_esc7_v2_moe_grouped_kernel" in kernels_cuh

    # Grouped MoE kernels must never fall back to per-CTA quant64
    grouped_start = kernels_cuh.index("afp8_esc6_moe_grouped_kernel(")
    assert "afp8_quant64_bf16_to_e4m3x4" not in kernels_cuh[grouped_start:]

    # Dispatchers & bindings
    assert "afp8_escape_int7_v2_gemm_cuda" in cuda_cu
    assert "afp8_escape_int7_v2_moe_gemm_cuda" in cuda_cu
    assert "afp8_escape_int7_v2_moe_gemm_out_cuda" in cuda_cu
    assert "afp8_moe_quantize_routed_act_prebuilt_kernel" in cuda_cu
    assert "afp8_esc7_v2_moe_grouped_kernel<1, 4, 28, 4, true, 1>" in cuda_cu
    assert "afp8_esc7_v2_moe_grouped_kernel<1, 4, 28, 3, true, 2>" in cuda_cu
    assert "afp8_esc7_v2_moe_grouped_kernel<1, 4, 28, 3, true, 4>" in cuda_cu
    assert "(sm_count >= 128)" not in cuda_cu
    assert "afp8_escape_int7_v2_gemm(" in bindings_cpp
    assert "afp8_escape_int7_v2_moe_gemm(" in bindings_cpp
    assert "afp8_escape_int7_v2_moe_gemm_out(" in bindings_cpp


def test_w109_afp8_moe_prebuilt_caps_detected_cpu() -> None:
    """W109: afp8_escape_int7_v2_moe_gemm advertises prebuilt_groups, out, skip_invalid_zero."""
    import inspect

    from bitloom_kernels.afp8 import afp8_escape_int7_v2_moe_gemm
    from bitloom_vllm.moe import _AFP8_MOE_CAPS_CACHE, _detect_afp8_moe_prebuilt_caps

    _AFP8_MOE_CAPS_CACHE.pop(afp8_escape_int7_v2_moe_gemm, None)
    caps = _detect_afp8_moe_prebuilt_caps(afp8_escape_int7_v2_moe_gemm)
    assert caps.supports_prebuilt is True
    assert caps.supports_out is True
    assert caps.supports_skip_invalid_zero is True

    # Backward compatibility: input_scale remains positional-or-keyword
    sig = inspect.signature(afp8_escape_int7_v2_moe_gemm)
    assert sig.parameters["input_scale"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD


# ---------------------------------------------------------------------------
# GPU numerical parity & vLLM wiring tests (SM86 CUDA_VISIBLE_DEVICES=1 / SM89 / SM120)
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


def _reference_per_token_fp8_linear(x_bf16, w_deq_f32, input_scale=None):
    import torch

    x_f32 = x_bf16.float()
    if input_scale is not None:
        x_f32 = x_f32 * input_scale.float().unsqueeze(0)
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 448.0, torch.ones_like(amax))
    inv_scale = torch.where(amax > 1e-12, 448.0 / amax, torch.zeros_like(amax))
    x_q = (x_f32 * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return (x_q @ w_deq_f32.T).to(torch.bfloat16)


def _reference_grouped_moe_interleaved_quant64(
    x_bf16,
    slot_ids,
    w_deq_f32,  # [E_b, N, K]
    input_scale=None,
    token_indices=None,
    top_k: int = 1,
):
    import torch

    p_len = slot_ids.shape[0]
    m_in, k_dim = x_bf16.shape
    e_b, n_out, _ = w_deq_f32.shape
    y_ref = torch.zeros((p_len, n_out), dtype=torch.bfloat16, device=x_bf16.device)

    k_u4 = k_dim // 8
    num_kb = (k_dim + 255) // 256
    qgrp_indices: list[torch.Tensor] = []
    for kb in range(num_kb):
        for half_off in (0, 16):
            if kb * 32 + half_off >= k_u4:
                continue
            for pair_off in (0, 2):
                cols: list[int] = []
                for t in range(4):
                    xb = kb * 32 + half_off + t * 4 + pair_off
                    if xb < k_u4:
                        cols.extend(range(xb * 8, (xb + 2) * 8))
                if cols:
                    qgrp_indices.append(torch.tensor(cols, dtype=torch.long, device=x_bf16.device))

    for p in range(p_len):
        slot = int(slot_ids[p].item())
        if slot < 0 or slot >= e_b:
            continue
        tok = int(token_indices[p].item()) if token_indices is not None else (p // top_k)
        if tok < 0 or tok >= m_in:
            continue
        x_row = x_bf16[tok]
        if input_scale is not None:
            x_row = (x_row * input_scale[slot]).to(torch.bfloat16)
        x_f32 = x_row.float()
        acc = torch.zeros((n_out,), dtype=torch.float32, device=x_bf16.device)
        w_e = w_deq_f32[slot]
        for cols_t in qgrp_indices:
            sub_x = x_f32.index_select(0, cols_t)
            amax = float(sub_x.abs().max().item())
            if amax > 1e-12:
                sc = amax / 448.0
                inv_s = 448.0 / amax
                sub_q = (sub_x * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc
                acc = acc + w_e.index_select(1, cols_t) @ sub_q
        y_ref[p] = acc.to(torch.bfloat16)
    return y_ref


def _make_mixed_v2_quantized_matrix(
    rows: int,
    cols: int,
    *,
    seed: int,
    high_escape: bool = False,
):
    """Build quantized int8 matrix exercising 4-bit, 5-bit, 6-bit, and 0-escape v2 blocks."""
    import torch

    g = torch.Generator().manual_seed(seed)
    q = torch.randint(-7, 8, (rows, cols), dtype=torch.int16, generator=g)
    # Assign distinct block regimes across rows to hit mode=0 (4b), mode=1 (5b), mode=2 (6b),
    # and zero-escape blocks, plus optional high-escape-rate blocks (> 96 escapes/block)
    for r in range(rows):
        regime = r % 5
        if high_escape:
            # ~55% escapes including large values -> triggers high_er & cold GMEM fallback
            mask = torch.rand((cols,), generator=g) < 0.55
            vals = torch.tensor(
                [-120, -96, -48, -24, -15, -8, 8, 12, 20, 40, 80, 120], dtype=torch.int16
            )
            idx = torch.randint(0, vals.numel(), (cols,), generator=g)
            q[r] = torch.where(mask, vals[idx], q[r])
        elif regime == 0:
            # 0-escape block
            pass
        elif regime == 1:
            # 4-bit escape mode (+-8..+-15)
            mask = torch.rand((cols,), generator=g) < 0.22
            vals = torch.tensor([-15, -13, -10, -8, 8, 9, 12, 15], dtype=torch.int16)
            idx = torch.randint(0, vals.numel(), (cols,), generator=g)
            q[r] = torch.where(mask, vals[idx], q[r])
        elif regime == 2:
            # 5-bit escape mode (+-8..+-30)
            mask = torch.rand((cols,), generator=g) < 0.20
            vals = torch.tensor([-30, -24, -18, -14, -9, 8, 15, 22, 28, 30], dtype=torch.int16)
            idx = torch.randint(0, vals.numel(), (cols,), generator=g)
            q[r] = torch.where(mask, vals[idx], q[r])
        elif regime == 3:
            # 6-bit escape mode (+-8..+-120)
            mask = torch.rand((cols,), generator=g) < 0.18
            vals = torch.tensor(
                [-120, -104, -72, -44, -16, -8, 8, 18, 36, 64, 96, 120], dtype=torch.int16
            )
            idx = torch.randint(0, vals.numel(), (cols,), generator=g)
            q[r] = torch.where(mask, vals[idx], q[r])
        else:
            # Mixed across K blocks in the same row
            for kb_start in range(0, cols, 256):
                kb_end = min(cols, kb_start + 256)
                klen = kb_end - kb_start
                sub_mode = (kb_start // 256 + r) % 3
                if sub_mode == 0:
                    vals = torch.tensor([-15, -11, -8, 8, 11, 15], dtype=torch.int16)
                elif sub_mode == 1:
                    vals = torch.tensor([-28, -20, -12, 10, 20, 30], dtype=torch.int16)
                else:
                    vals = torch.tensor([-112, -56, -9, 9, 52, 120], dtype=torch.int16)
                mask = torch.rand((klen,), generator=g) < 0.20
                idx = torch.randint(0, vals.numel(), (klen,), generator=g)
                q[r, kb_start:kb_end] = torch.where(mask, vals[idx], q[r, kb_start:kb_end])

    row_scale = (torch.rand((rows,), generator=g, dtype=torch.float32) * 0.04 + 0.01).contiguous()
    return q.to(torch.int8), row_scale


def _pack_v2_moe_3d(q_3d, rs_2d, *, k_group: int = 256, device: str = "cuda"):
    """Pack [E_b, N, K] int8 + [E_b, N] fp32 into contiguous 3D Format v2 GPU tensors."""
    import torch
    from bitloom_core.format_v2 import (
        ESCAPE_V2_LOCAL_MASK,
        ESCAPE_V2_MODE_SHIFT,
        ESCAPE_V2_PAGE_BLOCKS,
        pad_varstream_bytes,
    )
    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_for_gpu

    e_b, n_out, k_dim = q_3d.shape
    mps = []
    raw_esc_chunks: list[bytes] = []
    block_lens: list[int] = []
    block_modes: list[int] = []
    num_kb = 0

    for e in range(e_b):
        pk = pack_escape_int7_v2_for_gpu(q_3d[e], rs_2d[e], k_group=k_group, device="cpu")
        mps.append(pk.main_plane)
        num_kb = int(pk.main_plane.shape[1])
        pb = pk.offset_page_bases.tolist()
        loc = pk.offset_local_u16.tolist()
        esc_bytes = bytes(pk.escape_values.tolist())
        n_blk = n_out * num_kb
        for b in range(n_blk):
            raw0 = loc[b]
            raw1 = loc[b + 1]
            s = pb[b // ESCAPE_V2_PAGE_BLOCKS] + (raw0 & ESCAPE_V2_LOCAL_MASK)
            t = pb[(b + 1) // ESCAPE_V2_PAGE_BLOCKS] + (raw1 & ESCAPE_V2_LOCAL_MASK)
            mode = raw0 >> ESCAPE_V2_MODE_SHIFT
            raw_esc_chunks.append(esc_bytes[s:t])
            block_lens.append(t - s)
            block_modes.append(mode)

    total_blocks = e_b * n_out * num_kb
    cum = 0
    page_bases: list[int] = []
    local_u16: list[int] = []
    for i in range(total_blocks + 1):
        if i % ESCAPE_V2_PAGE_BLOCKS == 0:
            page_bases.append(cum)
        local_off = cum - page_bases[i // ESCAPE_V2_PAGE_BLOCKS]
        mode = block_modes[i] if i < total_blocks else 0
        local_u16.append((mode << ESCAPE_V2_MODE_SHIFT) | local_off)
        if i < total_blocks:
            cum += block_lens[i]

    padded_esc = pad_varstream_bytes(b"".join(raw_esc_chunks))
    mp_t = torch.stack(mps, dim=0).to(device=device).contiguous()
    esc_t = torch.tensor(list(padded_esc), dtype=torch.uint8, device=device)
    pb_t = torch.tensor(page_bases, dtype=torch.uint32, device=device)
    loc_t = torch.tensor(local_u16, dtype=torch.uint16, device=device)
    rs_t = rs_2d.to(device=device, dtype=torch.float32).contiguous()
    return mp_t, esc_t, pb_t, loc_t, rs_t


@_SKIP_GPU
def test_gpu_afp8_v2_dense_gemm_parity_all_modes_and_paths() -> None:
    import torch
    from bitloom_kernels.afp8 import afp8_escape_int7_v2_gemm, ensure_afp8_prefill_ops_registered
    from bitloom_kernels.escape_int6 import (
        pack_escape_int7_v2_for_gpu,
        unpack_escape_int7_v2_from_gpu,
    )

    ensure_afp8_prefill_ops_registered()
    dev = torch.device("cuda:0")

    # 1. Mixed 4/5/6-bit modes + page boundary crossing (96 * 4 = 384 blocks = 6 pages!)
    #    Covers small-M direct TC (M=1,8,17,32), BM=64 (M=48), BM=128 (M=128), BM=256 (M=256),
    #    with and without input_scale, plus 3D input and EscapeInt7V2GpuWeight overload.
    n_out, k_dim = 96, 1024
    q_int8, rs = _make_mixed_v2_quantized_matrix(n_out, k_dim, seed=9601, high_escape=False)
    pk = pack_escape_int7_v2_for_gpu(q_int8, rs, k_group=256, device=dev)
    w_deq = unpack_escape_int7_v2_from_gpu(pk, dequantize=True).float().to(dev)
    in_scale = (torch.linspace(0.7, 1.3, k_dim, device=dev, dtype=torch.bfloat16)).contiguous()

    gen = torch.Generator(device=dev).manual_seed(9602)
    for m_tok in (1, 8, 17, 32, 48, 128, 256):
        x = torch.randn((m_tok, k_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        for sc in (None, in_scale):
            y_ref = _reference_per_token_fp8_linear(x, w_deq, input_scale=sc)
            y_got = afp8_escape_int7_v2_gemm(x, pk, input_scale=sc)
            assert y_got.shape == (m_tok, n_out)
            assert y_got.dtype == torch.bfloat16
            cos = _cosine_sim(y_got, y_ref)
            max_err = float((y_got.float() - y_ref.float()).abs().max().item())
            scale_ref = float(y_ref.float().abs().max().item()) + 1e-6
            assert cos > 0.9998, f"M={m_tok}, has_sc={sc is not None}: cos={cos:.6f}"
            assert max_err / scale_ref < 0.015, (
                f"M={m_tok}, has_sc={sc is not None}: rel_max_err={max_err / scale_ref:.5f}"
            )

    # 3D [B, S, K] input + M=0 edge case
    x_3d = torch.randn((2, 24, k_dim), device=dev, dtype=torch.bfloat16, generator=gen)
    y_3d = afp8_escape_int7_v2_gemm(x_3d, pk)
    y_2d = afp8_escape_int7_v2_gemm(x_3d.reshape(48, k_dim), pk)
    assert y_3d.shape == (2, 24, n_out)
    assert torch.equal(y_3d.reshape(48, n_out), y_2d)

    x_empty = torch.empty((0, k_dim), device=dev, dtype=torch.bfloat16)
    y_empty = afp8_escape_int7_v2_gemm(x_empty, pk)
    assert y_empty.shape == (0, n_out)

    # 2. High escape rate (> 48 bytes/block & > 96 escapes/block -> cold GMEM fallback!)
    q_hi, rs_hi = _make_mixed_v2_quantized_matrix(64, 512, seed=9603, high_escape=True)
    pk_hi = pack_escape_int7_v2_for_gpu(q_hi, rs_hi, k_group=256, device=dev)
    w_hi_deq = unpack_escape_int7_v2_from_gpu(pk_hi, dequantize=True).float().to(dev)
    for m_tok in (12, 64):
        x_hi = torch.randn((m_tok, 512), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        y_ref = _reference_per_token_fp8_linear(x_hi, w_hi_deq)
        y_got = afp8_escape_int7_v2_gemm(x_hi, pk_hi)
        assert _cosine_sim(y_got, y_ref) > 0.9998

    # 3. k_group=128 + non-256-aligned K (K=384)
    q_128, rs_128 = _make_mixed_v2_quantized_matrix(48, 384, seed=9604, high_escape=False)
    pk_128 = pack_escape_int7_v2_for_gpu(q_128, rs_128, k_group=128, device=dev)
    w_128_deq = unpack_escape_int7_v2_from_gpu(pk_128, dequantize=True).float().to(dev)
    x_128 = torch.randn((64, 384), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    y_ref_128 = _reference_per_token_fp8_linear(x_128, w_128_deq)
    y_got_128 = afp8_escape_int7_v2_gemm(x_128, pk_128)
    assert _cosine_sim(y_got_128, y_ref_128) > 0.9998

    # 4. Large-K Split-K path (K=2048 -> num_kb=8, triggers Split-K > 1)
    q_sk, rs_sk = _make_mixed_v2_quantized_matrix(64, 2048, seed=9605, high_escape=False)
    pk_sk = pack_escape_int7_v2_for_gpu(q_sk, rs_sk, k_group=256, device=dev)
    w_sk_deq = unpack_escape_int7_v2_from_gpu(pk_sk, dequantize=True).float().to(dev)
    for m_tok in (8, 48):
        x_sk = torch.randn((m_tok, 2048), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        y_ref_sk = _reference_per_token_fp8_linear(x_sk, w_sk_deq)
        y_got_sk = afp8_escape_int7_v2_gemm(x_sk, pk_sk)
        assert _cosine_sim(y_got_sk, y_ref_sk) > 0.9998


@_SKIP_GPU
def test_gpu_afp8_v2_moe_gemm_parity_all_dispatch_paths() -> None:
    import torch
    from bitloom_kernels.afp8 import (
        afp8_escape_int7_v2_moe_gemm,
        ensure_afp8_prefill_ops_registered,
    )
    from bitloom_kernels.escape_int6 import (
        EscapeInt7V2GpuWeight,
        unpack_escape_int7_v2_from_gpu,
    )

    ensure_afp8_prefill_ops_registered()
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9610)

    def _unpack_3d(q_3d, rs_2d):
        from bitloom_kernels.escape_int6 import pack_escape_int7_v2_for_gpu

        ws = []
        for e in range(q_3d.shape[0]):
            pk = pack_escape_int7_v2_for_gpu(q_3d[e], rs_2d[e], k_group=256, device="cpu")
            ws.append(unpack_escape_int7_v2_from_gpu(pk, dequantize=True).float())
        return torch.stack(ws, dim=0).to(dev)

    # Case A: w13 general K (num_kb=4, K=1024, N=128, E_b=6, top_k=2, with input_scale & -1 mask)
    e_b, n_out, k_dim = 6, 128, 1024
    qs, rss = [], []
    for e in range(e_b):
        qe, rse = _make_mixed_v2_quantized_matrix(n_out, k_dim, seed=9620 + e, high_escape=False)
        qs.append(qe)
        rss.append(rse)
    q_3d = torch.stack(qs, dim=0)
    rs_2d = torch.stack(rss, dim=0)
    mp, esc, pb, loc, rs = _pack_v2_moe_3d(q_3d, rs_2d, device=str(dev))
    w_deq = _unpack_3d(q_3d, rs_2d)
    in_sc = torch.rand((e_b, k_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5 + 0.75

    m_in, top_k = 40, 2
    p_len = m_in * top_k
    x = torch.randn((m_in, k_dim), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    slot_ids = torch.randint(-1, e_b, (p_len,), device=dev, dtype=torch.int32, generator=gen)
    slot_ids[0] = -1  # guarantee masked slot

    y_ref = _reference_grouped_moe_interleaved_quant64(
        x, slot_ids, w_deq, input_scale=in_sc, top_k=top_k
    )
    y_got = afp8_escape_int7_v2_moe_gemm(
        x, slot_ids, mp, esc, pb, loc, rs, input_scale=in_sc, top_k=top_k
    )
    assert y_got.shape == (p_len, n_out)
    assert torch.all(y_got[slot_ids < 0] == 0.0)
    valid = slot_ids >= 0
    assert _cosine_sim(y_got[valid], y_ref[valid]) > 0.9998

    # Case B: w2 small num_kb=3 (K=704, non-256-aligned K % 32 == 0) + explicit token_indices
    #         Also tests 1-warp zero-bar.sync path when n64_ctas * max_active >= 2 * sm_count
    e_b2, n_out2, k_dim2 = 16, 512, 704
    qs2, rss2 = [], []
    for e in range(e_b2):
        qe, rse = _make_mixed_v2_quantized_matrix(n_out2, k_dim2, seed=9640 + e, high_escape=False)
        qs2.append(qe)
        rss2.append(rse)
    q2_3d = torch.stack(qs2, dim=0)
    rs2_2d = torch.stack(rss2, dim=0)
    mp2, esc2, pb2, loc2, rs2 = _pack_v2_moe_3d(q2_3d, rs2_2d, device=str(dev))
    w2_deq = _unpack_3d(q2_3d, rs2_2d)

    for p_test in (64, 320):  # covers both small-P and large-P (> 256) w2 kernels
        x2 = torch.randn((p_test, k_dim2), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
        slots2 = torch.arange(p_test, device=dev, dtype=torch.int32) % e_b2
        slots2[3] = -1
        tok_idx = torch.arange(p_test, device=dev, dtype=torch.int32)
        y2_ref = _reference_grouped_moe_interleaved_quant64(
            x2, slots2, w2_deq, token_indices=tok_idx, top_k=1
        )
        y2_got = afp8_escape_int7_v2_moe_gemm(
            x2, slots2, mp2, esc2, pb2, loc2, rs2, token_indices=tok_idx, top_k=1
        )
        assert torch.all(y2_got[slots2 < 0] == 0.0)
        v2 = slots2 >= 0
        assert _cosine_sim(y2_got[v2], y2_ref[v2]) > 0.9998

    # Case C: High escape rate (`high_er` -> SMEM_W_STRIDE=56 path)
    e_b3, n_out3, k_dim3 = 4, 64, 512
    qs3, rss3 = [], []
    for e in range(e_b3):
        qe, rse = _make_mixed_v2_quantized_matrix(n_out3, k_dim3, seed=9670 + e, high_escape=True)
        qs3.append(qe)
        rss3.append(rse)
    q3_3d = torch.stack(qs3, dim=0)
    rs3_2d = torch.stack(rss3, dim=0)
    mp3, esc3, pb3, loc3, rs3 = _pack_v2_moe_3d(q3_3d, rs3_2d, device=str(dev))
    w3_deq = _unpack_3d(q3_3d, rs3_2d)
    x3 = torch.randn((32, k_dim3), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    slots3 = torch.randint(0, e_b3, (32,), device=dev, dtype=torch.int32, generator=gen)
    y3_ref = _reference_grouped_moe_interleaved_quant64(x3, slots3, w3_deq, top_k=1)
    y3_got = afp8_escape_int7_v2_moe_gemm(x3, slots3, mp3, esc3, pb3, loc3, rs3, top_k=1)
    assert _cosine_sim(y3_got, y3_ref) > 0.9998

    # Keep EscapeInt7V2GpuWeight import referenced for lint cleanliness
    assert EscapeInt7V2GpuWeight is not None


@_SKIP_GPU
def test_gpu_afp8_v2_fake_meta_validation() -> None:
    import torch
    from bitloom_kernels.afp8 import ensure_afp8_prefill_ops_registered
    from torch._subclasses.fake_tensor import FakeTensorMode

    ensure_afp8_prefill_ops_registered()
    dev = torch.device("cuda:0")

    with FakeTensorMode():
        x = torch.empty((48, 512), dtype=torch.bfloat16, device=dev)
        mp = torch.empty((64, 2, 32), dtype=torch.uint32, device=dev)
        esc = torch.empty((256,), dtype=torch.uint8, device=dev)
        pb = torch.empty(((64 * 2) // 64 + 1,), dtype=torch.uint32, device=dev)
        loc = torch.empty((64 * 2 + 1,), dtype=torch.uint16, device=dev)
        rs = torch.empty((64,), dtype=torch.float32, device=dev)
        y = torch.ops.bitloom.afp8_escape_int7_v2_gemm(x, mp, esc, pb, loc, rs, None)
        assert y.shape == (48, 64) and y.dtype == torch.bfloat16

        # MoE FakeTensor check
        slots = torch.empty((96,), dtype=torch.int32, device=dev)
        mp_m = torch.empty((4, 64, 2, 32), dtype=torch.uint32, device=dev)
        pb_m = torch.empty(((4 * 64 * 2) // 64 + 1,), dtype=torch.uint32, device=dev)
        loc_m = torch.empty((4 * 64 * 2 + 1,), dtype=torch.uint16, device=dev)
        rs_m = torch.empty((4, 64), dtype=torch.float32, device=dev)
        y_m = torch.ops.bitloom.afp8_escape_int7_v2_moe_gemm(
            x, slots, mp_m, esc, pb_m, loc_m, rs_m, None, None, 2
        )
        assert y_m.shape == (96, 64) and y_m.dtype == torch.bfloat16

        # MoE _out FakeTensor check with prebuilt 5-tuple
        out_m = torch.empty((96, 64), dtype=torch.bfloat16, device=dev)
        ae_m = torch.empty((4,), dtype=torch.int32, device=dev)
        go_m = torch.empty((5,), dtype=torch.int32, device=dev)
        sp_m = torch.empty((96,), dtype=torch.int32, device=dev)
        st_m = torch.empty((96,), dtype=torch.int32, device=dev)
        mc_m = torch.empty((2,), dtype=torch.int32, device=dev)
        y_m_out = torch.ops.bitloom.afp8_escape_int7_v2_moe_gemm_out(
            x,
            slots,
            mp_m,
            esc,
            pb_m,
            loc_m,
            rs_m,
            out_m,
            None,
            None,
            2,
            True,
            ae_m,
            go_m,
            sp_m,
            st_m,
            mc_m,
        )
        assert y_m_out is out_m
        assert y_m_out.shape == (96, 64) and y_m_out.dtype == torch.bfloat16

        # Partial prebuilt tensors must fail fake check
        partial_raised = False
        try:
            torch.ops.bitloom.afp8_escape_int7_v2_moe_gemm_out(
                x,
                slots,
                mp_m,
                esc,
                pb_m,
                loc_m,
                rs_m,
                out_m,
                None,
                None,
                2,
                False,
                ae_m,
                go_m,
                None,
                None,
                None,
            )
        except RuntimeError:
            partial_raised = True
        assert partial_raised, "Expected RuntimeError for partial prebuilt_groups"

        # Unaligned escape_values must fail fake check
        bad_esc = torch.empty((255,), dtype=torch.uint8, device=dev)
        raised = False
        try:
            torch.ops.bitloom.afp8_escape_int7_v2_gemm(x, mp, bad_esc, pb, loc, rs, None)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError for unaligned escape_values"


@_SKIP_GPU
def test_gpu_vllm_linear_and_moe_v2_afp8_dispatch_wiring() -> None:
    import torch
    import torch.nn as nn
    from bitloom_core.schema import SuperExpertPolicy
    from bitloom_kernels.afp8 import afp8_escape_int7_v2_gemm, afp8_escape_int7_v2_moe_gemm
    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_for_gpu
    from bitloom_vllm.config import BitLoomQuantConfig
    from bitloom_vllm.linear import BitLoomLinearMethod
    from bitloom_vllm.moe import BitLoomFusedMoEMethod, ReverseMoEPartition

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9690)

    cap_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.31,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.1,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )

    # 1. BitLoomLinearMethod Format v2 wiring
    q_lin, rs_lin = _make_mixed_v2_quantized_matrix(64, 512, seed=9691)
    pk_lin = pack_escape_int7_v2_for_gpu(q_lin, rs_lin, k_group=256, device=dev)
    qcfg = BitLoomQuantConfig.from_config({"online_packing": False})
    lm = BitLoomLinearMethod(qcfg, qcfg.bitloom_config.default_layer_spec, prefix="lin_v2")
    layer = nn.Module()
    lm.load_prepacked_weights(layer, pk_lin, device=dev)
    assert layer._bitloom_afp8_eligible is True
    # On local SM86, real probe keeps afp8_min_m == 0
    major, minor = torch.cuda.get_device_capability(dev)
    if major * 10 + minor < 89:
        assert layer._bitloom_afp8_min_m == 0

    x_small = torch.randn((16, 512), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    x_large = torch.randn((64, 512), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    y_large_bf16 = lm.apply(layer, x_large)

    # Mock throttled SM120 capability -> M=16 stays BF16, M=64 routes to afp8_escape_int7_v2_gemm
    clear_capability_cache()
    dense_calls = 0

    def _spy_dense(*args, **kwargs):
        nonlocal dense_calls
        dense_calls += 1
        return afp8_escape_int7_v2_gemm(*args, **kwargs)

    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_throttled),
        mock.patch("bitloom_vllm.linear.afp8_escape_int7_v2_gemm", side_effect=_spy_dense),
    ):
        _ = lm.apply(layer, x_small)
        assert dense_calls == 0
        y_large_afp8 = lm.apply(layer, x_large)
        assert dense_calls == 1
        assert _cosine_sim(y_large_afp8, y_large_bf16) > 0.999

    # 2. BitLoomFusedMoEMethod Format v2 wiring (with 1 Super Expert + Builtin Shared Expert!)
    num_experts, hidden, inter = 5, 512, 256
    e_b = 4
    w13_q = torch.stack(
        [_make_mixed_v2_quantized_matrix(2 * inter, hidden, seed=9700 + e)[0] for e in range(e_b)]
    )
    w13_rs = torch.stack(
        [_make_mixed_v2_quantized_matrix(2 * inter, hidden, seed=9700 + e)[1] for e in range(e_b)]
    )
    w2_q = torch.stack(
        [_make_mixed_v2_quantized_matrix(hidden, inter, seed=9720 + e)[0] for e in range(e_b)]
    )
    w2_rs = torch.stack(
        [_make_mixed_v2_quantized_matrix(hidden, inter, seed=9720 + e)[1] for e in range(e_b)]
    )
    w13_mp, w13_ev, w13_pb, w13_loc, w13_rs_t = _pack_v2_moe_3d(w13_q, w13_rs, device=str(dev))
    w2_mp, w2_ev, w2_pb, w2_loc, w2_rs_t = _pack_v2_moe_3d(w2_q, w2_rs, device=str(dev))

    sh_w13_q, sh_w13_rs = _make_mixed_v2_quantized_matrix(2 * inter, hidden, seed=9740)
    sh_w2_q, sh_w2_rs = _make_mixed_v2_quantized_matrix(hidden, inter, seed=9741)
    sh_w13_pk = pack_escape_int7_v2_for_gpu(sh_w13_q, sh_w13_rs, k_group=256, device=dev)
    sh_w2_pk = pack_escape_int7_v2_for_gpu(sh_w2_q, sh_w2_rs, k_group=256, device=dev)

    part = ReverseMoEPartition(
        layer_name="moe_v2",
        num_experts=num_experts,
        super_expert_ids=(4,),
        backbone_expert_ids=(0, 1, 2, 3),
    )
    moe_layer = SimpleNamespace(
        bitloom_partition=part,
        bitloom_num_experts=num_experts,
        bitloom_hidden_size=hidden,
        bitloom_intermediate_size=inter,
        bitloom_k_group=256,
        bitloom_logical_bits=7,
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_shared_mode="escape_int7_v2",
        bitloom_backbone_slot_map=torch.tensor([0, 1, 2, 3, -1], dtype=torch.int32, device=dev),
        bitloom_super_slot_map=torch.tensor([-1, -1, -1, -1, 0], dtype=torch.int32, device=dev),
        bitloom_super_hit_count=torch.zeros((1,), dtype=torch.int32, device=dev),
        bitloom_w13_main_plane=w13_mp,
        bitloom_w13_escape_values=w13_ev,
        bitloom_w13_offset_page_bases=w13_pb,
        bitloom_w13_offset_local_u16=w13_loc,
        bitloom_w13_row_scale=w13_rs_t,
        bitloom_w13_input_scale=None,
        bitloom_w2_main_plane=w2_mp,
        bitloom_w2_escape_values=w2_ev,
        bitloom_w2_offset_page_bases=w2_pb,
        bitloom_w2_offset_local_u16=w2_loc,
        bitloom_w2_row_scale=w2_rs_t,
        bitloom_w2_input_scale=None,
        bitloom_super_w13=(
            torch.randn((1, 2 * inter, hidden), device=dev, dtype=torch.bfloat16) * 0.05
        ),
        bitloom_super_w2=(torch.randn((1, hidden, inter), device=dev, dtype=torch.bfloat16) * 0.05),
        bitloom_shared_w13_main_plane=sh_w13_pk.main_plane,
        bitloom_shared_w13_escape_values=sh_w13_pk.escape_values,
        bitloom_shared_w13_offset_page_bases=sh_w13_pk.offset_page_bases,
        bitloom_shared_w13_offset_local_u16=sh_w13_pk.offset_local_u16,
        bitloom_shared_w13_row_scale=sh_w13_pk.row_scale,
        bitloom_shared_w13_input_scale=None,
        bitloom_shared_w2_main_plane=sh_w2_pk.main_plane,
        bitloom_shared_w2_escape_values=sh_w2_pk.escape_values,
        bitloom_shared_w2_offset_page_bases=sh_w2_pk.offset_page_bases,
        bitloom_shared_w2_offset_local_u16=sh_w2_pk.offset_local_u16,
        bitloom_shared_w2_row_scale=sh_w2_pk.row_scale,
        bitloom_shared_w2_input_scale=None,
        per_expert_scale=None,
        activation="silu",
    )
    moe_method = BitLoomFusedMoEMethod(
        qcfg,
        qcfg.bitloom_config.default_layer_spec,
        super_expert_policy=SuperExpertPolicy(max_super_experts_per_layer=1),
        prefix="moe_v2",
    )

    x_m = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.4
    topk_ids = torch.randint(0, num_experts, (128, 2), device=dev, dtype=torch.int32, generator=gen)
    topk_ids[0, 0] = 4  # ensure super expert hit
    topk_weights = torch.full((128, 2), 0.5, device=dev, dtype=torch.float32)

    with torch.no_grad():
        clear_capability_cache()
        y_moe_bf16 = moe_method.apply(moe_layer, x_m, topk_weights, topk_ids)

        moe_calls = 0
        shared_calls = 0

        def _spy_moe(*args, **kwargs):
            nonlocal moe_calls
            moe_calls += 1
            return afp8_escape_int7_v2_moe_gemm(*args, **kwargs)

        def _spy_shared(*args, **kwargs):
            nonlocal shared_calls
            shared_calls += 1
            return afp8_escape_int7_v2_gemm(*args, **kwargs)

        clear_capability_cache()
        with (
            mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
            mock.patch("bitloom_vllm.moe.afp8_escape_int7_v2_moe_gemm", side_effect=_spy_moe),
            mock.patch("bitloom_vllm.moe.afp8_escape_int7_v2_gemm", side_effect=_spy_shared),
        ):
            # Small M=8 (num_pairs=16) stays BF16 on both routed & shared
            _ = moe_method.apply(moe_layer, x_m[:8], topk_weights[:8], topk_ids[:8])
            assert moe_calls == 0 and shared_calls == 0

            # Medium M=48 (num_pairs=96 < 256): dense shared activates A-FP8, routed stays BF16!
            _ = moe_method.apply(moe_layer, x_m[:48], topk_weights[:48], topk_ids[:48])
            assert moe_calls == 0
            assert shared_calls == 2  # shared_w13 + shared_w2

            # Large M=128 (num_pairs=256 >= 256, P/E=51.2 >= 4.0): both routed & shared use A-FP8!
            y_moe_afp8 = moe_method.apply(moe_layer, x_m, topk_weights, topk_ids)
            assert moe_calls == 2  # w13 + w2
            assert shared_calls == 4  # +2 for shared_w13 + shared_w2
            assert _cosine_sim(y_moe_afp8, y_moe_bf16) > 0.995


@_SKIP_GPU
def test_gpu_w109_afp8_v2_moe_prebuilt_groups_parity() -> None:
    """W109: bit-exact parity for prebuilt_groups reuse across W13, W2, -1 masks, and out=."""
    import torch
    from bitloom_core.schema import SuperExpertPolicy
    from bitloom_kernels.afp8 import afp8_escape_int7_v2_moe_gemm
    from bitloom_kernels.ops import escape_int6_moe_build_groups
    from bitloom_vllm.config import BitLoomQuantConfig
    from bitloom_vllm.moe import BitLoomFusedMoEMethod, ReverseMoEPartition

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(10901)

    # 1. W13 (use_pairs_as_tokens=False) with input_scale and slot == -1 masks
    e_b, n_w13, k_w13 = 8, 128, 1024
    m_in, top_k = 32, 4
    p_len = m_in * top_k

    q_w13 = torch.stack(
        [_make_mixed_v2_quantized_matrix(n_w13, k_w13, seed=10910 + e)[0] for e in range(e_b)]
    )
    rs_w13 = torch.stack(
        [_make_mixed_v2_quantized_matrix(n_w13, k_w13, seed=10910 + e)[1] for e in range(e_b)]
    )
    mp13, esc13, pb13, loc13, rs13 = _pack_v2_moe_3d(q_w13, rs_w13, device=str(dev))
    in_sc13 = torch.rand((e_b, k_w13), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5 + 0.75

    x13 = torch.randn((m_in, k_w13), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5
    slot_ids = torch.randint(-1, e_b, (p_len,), device=dev, dtype=torch.int32, generator=gen)
    slot_ids[0] = -1
    slot_ids[17] = -1
    slot_ids[-1] = -1
    valid = slot_ids >= 0
    invalid = ~valid

    prebuilt = escape_int6_moe_build_groups(slot_ids, e_b, top_k=top_k, num_tokens=m_in)

    y13_base = afp8_escape_int7_v2_moe_gemm(
        x13, slot_ids, mp13, esc13, pb13, loc13, rs13, input_scale=in_sc13, top_k=top_k
    )
    y13_pre = afp8_escape_int7_v2_moe_gemm(
        x13,
        slot_ids,
        mp13,
        esc13,
        pb13,
        loc13,
        rs13,
        input_scale=in_sc13,
        top_k=top_k,
        prebuilt_groups=prebuilt,
    )
    assert torch.equal(y13_pre, y13_base), "W13 prebuilt_groups output must be bit-identical"
    assert torch.all(y13_pre[invalid] == 0.0)

    # out= with skip_invalid_zero=True leaves invalid rows untouched (Super Expert sharing)
    sentinel = torch.tensor(123.5, dtype=torch.bfloat16, device=dev)
    out13_skip = torch.full((p_len, n_w13), 123.5, dtype=torch.bfloat16, device=dev)
    ret13 = afp8_escape_int7_v2_moe_gemm(
        x13,
        slot_ids,
        mp13,
        esc13,
        pb13,
        loc13,
        rs13,
        input_scale=in_sc13,
        top_k=top_k,
        out=out13_skip,
        skip_invalid_zero=True,
        prebuilt_groups=prebuilt,
    )
    assert ret13.data_ptr() == out13_skip.data_ptr()
    assert torch.equal(out13_skip[valid], y13_base[valid])
    assert torch.all(out13_skip[invalid] == sentinel)

    # out= with skip_invalid_zero=False must zero invalid rows
    out13_zero = torch.full((p_len, n_w13), 123.5, dtype=torch.bfloat16, device=dev)
    afp8_escape_int7_v2_moe_gemm(
        x13,
        slot_ids,
        mp13,
        esc13,
        pb13,
        loc13,
        rs13,
        input_scale=in_sc13,
        top_k=top_k,
        out=out13_zero,
        skip_invalid_zero=False,
        prebuilt_groups=prebuilt,
    )
    assert torch.equal(out13_zero, y13_base)

    # 2. W2 (use_pairs_as_tokens=True) reusing the EXACT SAME prebuilt tuple from W13!
    #    Non-256-aligned K=704 (K % 32 == 0) + both with and without input_scale
    n_w2, k_w2 = 512, 704
    q_w2 = torch.stack(
        [_make_mixed_v2_quantized_matrix(n_w2, k_w2, seed=10930 + e)[0] for e in range(e_b)]
    )
    rs_w2 = torch.stack(
        [_make_mixed_v2_quantized_matrix(n_w2, k_w2, seed=10930 + e)[1] for e in range(e_b)]
    )
    mp2, esc2, pb2, loc2, rs2 = _pack_v2_moe_3d(q_w2, rs_w2, device=str(dev))
    in_sc2 = torch.rand((e_b, k_w2), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5 + 0.75
    act2 = torch.randn((p_len, k_w2), device=dev, dtype=torch.bfloat16, generator=gen) * 0.5

    for sc_case in (None, in_sc2):
        y2_base = afp8_escape_int7_v2_moe_gemm(
            act2, slot_ids, mp2, esc2, pb2, loc2, rs2, input_scale=sc_case, top_k=1
        )
        y2_pre = afp8_escape_int7_v2_moe_gemm(
            act2,
            slot_ids,
            mp2,
            esc2,
            pb2,
            loc2,
            rs2,
            input_scale=sc_case,
            top_k=1,
            prebuilt_groups=prebuilt,
            use_pairs_as_tokens=True,
        )
        assert torch.equal(y2_pre, y2_base), (
            f"W2 prebuilt_groups parity failed (input_scale={sc_case is not None})"
        )

        out2_skip = torch.full((p_len, n_w2), 123.5, dtype=torch.bfloat16, device=dev)
        afp8_escape_int7_v2_moe_gemm(
            act2,
            slot_ids,
            mp2,
            esc2,
            pb2,
            loc2,
            rs2,
            input_scale=sc_case,
            top_k=1,
            out=out2_skip,
            skip_invalid_zero=True,
            prebuilt_groups=prebuilt,
            use_pairs_as_tokens=True,
        )
        assert torch.equal(out2_skip[valid], y2_base[valid])
        assert torch.all(out2_skip[invalid] == sentinel)

    # 3. All-invalid slots (0 active backbone experts): meta_counts[0] == 0
    all_neg1 = torch.full((p_len,), -1, dtype=torch.int32, device=dev)
    prebuilt_empty = escape_int6_moe_build_groups(all_neg1, e_b, top_k=top_k, num_tokens=m_in)
    y_empty_zero = afp8_escape_int7_v2_moe_gemm(
        x13, all_neg1, mp13, esc13, pb13, loc13, rs13, top_k=top_k, prebuilt_groups=prebuilt_empty
    )
    assert torch.all(y_empty_zero == 0.0)
    out_empty_skip = torch.full((p_len, n_w13), 123.5, dtype=torch.bfloat16, device=dev)
    afp8_escape_int7_v2_moe_gemm(
        x13,
        all_neg1,
        mp13,
        esc13,
        pb13,
        loc13,
        rs13,
        top_k=top_k,
        out=out_empty_skip,
        skip_invalid_zero=True,
        prebuilt_groups=prebuilt_empty,
    )
    assert torch.all(out_empty_skip == sentinel)

    # 4. End-to-end BitLoomFusedMoEMethod on GPU with real afp8_escape_int7_v2_moe_gemm:
    #    verifies single backbone group-build reuse + shared out buffer with Super Expert!
    num_experts, hidden, inter = 5, 512, 256
    eb_e2e = 4
    w13_pairs = [
        _make_mixed_v2_quantized_matrix(2 * inter, hidden, seed=10950 + e) for e in range(eb_e2e)
    ]
    w13_q = torch.stack([p[0] for p in w13_pairs])
    w13_rs = torch.stack([p[1] for p in w13_pairs])
    w2_q = torch.stack(
        [_make_mixed_v2_quantized_matrix(hidden, inter, seed=10960 + e)[0] for e in range(eb_e2e)]
    )
    w2_rs = torch.stack(
        [_make_mixed_v2_quantized_matrix(hidden, inter, seed=10960 + e)[1] for e in range(eb_e2e)]
    )
    e2e_w13 = _pack_v2_moe_3d(w13_q, w13_rs, device=str(dev))
    e2e_w2 = _pack_v2_moe_3d(w2_q, w2_rs, device=str(dev))
    part = ReverseMoEPartition(
        layer_name="moe_w109",
        num_experts=num_experts,
        super_expert_ids=(4,),
        backbone_expert_ids=(0, 1, 2, 3),
    )
    qcfg = BitLoomQuantConfig.from_config({"online_packing": False})
    moe_layer = SimpleNamespace(
        bitloom_partition=part,
        bitloom_num_experts=num_experts,
        bitloom_hidden_size=hidden,
        bitloom_intermediate_size=inter,
        bitloom_k_group=256,
        bitloom_logical_bits=7,
        bitloom_backbone_mode="escape_int7_v2",
        bitloom_shared_mode="none",
        bitloom_backbone_slot_map=torch.tensor([0, 1, 2, 3, -1], dtype=torch.int32, device=dev),
        bitloom_super_slot_map=torch.tensor([-1, -1, -1, -1, 0], dtype=torch.int32, device=dev),
        bitloom_super_hit_count=torch.zeros((1,), dtype=torch.int32, device=dev),
        bitloom_w13_main_plane=e2e_w13[0],
        bitloom_w13_escape_values=e2e_w13[1],
        bitloom_w13_offset_page_bases=e2e_w13[2],
        bitloom_w13_offset_local_u16=e2e_w13[3],
        bitloom_w13_row_scale=e2e_w13[4],
        bitloom_w13_input_scale=(
            torch.rand((eb_e2e, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.4
            + 0.8
        ),
        bitloom_w2_main_plane=e2e_w2[0],
        bitloom_w2_escape_values=e2e_w2[1],
        bitloom_w2_offset_page_bases=e2e_w2[2],
        bitloom_w2_offset_local_u16=e2e_w2[3],
        bitloom_w2_row_scale=e2e_w2[4],
        bitloom_w2_input_scale=(
            torch.rand((eb_e2e, inter), device=dev, dtype=torch.bfloat16, generator=gen) * 0.4 + 0.8
        ),
        bitloom_super_w13=(
            torch.randn((1, 2 * inter, hidden), device=dev, dtype=torch.bfloat16, generator=gen)
            * 0.05
        ),
        bitloom_super_w2=(
            torch.randn((1, hidden, inter), device=dev, dtype=torch.bfloat16, generator=gen) * 0.05
        ),
        per_expert_scale=None,
        activation="silu",
    )
    moe_method = BitLoomFusedMoEMethod(
        qcfg,
        qcfg.bitloom_config.default_layer_spec,
        super_expert_policy=SuperExpertPolicy(max_super_experts_per_layer=1),
        prefix="moe_w109",
    )
    x_e2e = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16, generator=gen) * 0.4
    topk_ids = torch.randint(0, num_experts, (128, 2), device=dev, dtype=torch.int32, generator=gen)
    topk_ids[0, 0] = 4
    topk_ids[5, 1] = 4
    topk_w = torch.full((128, 2), 0.5, device=dev, dtype=torch.float32)

    cap_throttled = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=0.31,
        t_fp8_ms=0.10,
        bf16_to_fp8_ratio=3.1,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )
    build_calls: list[int] = []

    def _wrap_build_groups(slots, num_experts_arg, **kwargs):
        build_calls.append(int(num_experts_arg))
        return escape_int6_moe_build_groups(slots, num_experts_arg, **kwargs)

    with torch.no_grad():
        clear_capability_cache()
        y_bf16 = moe_method.apply(moe_layer, x_e2e, topk_w, topk_ids)
        clear_capability_cache()
        with (
            mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=cap_throttled),
            mock.patch(
                "bitloom_vllm.moe.escape_int6_moe_build_groups", side_effect=_wrap_build_groups
            ),
        ):
            y_afp8 = moe_method.apply(moe_layer, x_e2e, topk_w, topk_ids)
    # Exactly 1 backbone group-build (num_experts=4) shared across W13 and W2!
    assert build_calls.count(eb_e2e) == 1
    assert _cosine_sim(y_afp8, y_bf16) > 0.995


if __name__ == "__main__":  # pragma: no cover - direct GPU runner
    for _fn in (
        test_esc7_v2_alu_fp8_e4m3_64_codes_zero_ulp,
        test_afp8_v2_extension_spec_and_exports_cpu,
        test_v2_afp8_capability_env_alias_and_sm86_guard_cpu,
        test_v2_linear_afp8_eligibility_and_frozen_policy_cpu,
        test_v2_moe_afp8_policy_and_shape_gating_cpu,
        test_w106_moe_routed_vs_dense_policy_and_zero_sync_cpu,
        test_w106_moe_gated_act_w2_input_scale_feature_detect_cpu,
        test_w106_apply_routed_cuda_policy_reuse_and_zero_item_sync_cpu,
        test_afp8_v2_cuda_source_contracts_cpu,
        test_w109_afp8_moe_prebuilt_caps_detected_cpu,
        test_gpu_afp8_v2_dense_gemm_parity_all_modes_and_paths,
        test_gpu_afp8_v2_moe_gemm_parity_all_dispatch_paths,
        test_gpu_afp8_v2_fake_meta_validation,
        test_gpu_vllm_linear_and_moe_v2_afp8_dispatch_wiring,
        test_gpu_w109_afp8_v2_moe_prebuilt_groups_parity,
    ):
        print(f"Running {_fn.__name__} ...", flush=True)
        _fn()
        print(f"  PASS {_fn.__name__}", flush=True)
    print("ALL W096 TESTS PASSED!", flush=True)
