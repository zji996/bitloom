"""Tests for WxA16 kernel dispatcher, Out-of-Tree vLLM plugin, and Reverse MoE."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_vllm.compat.vllm_v1 import (  # noqa: E402
    UnquantizedLinearMethodBase,
    check_vllm_abi_compat,
    reset_registration_cache,
)
from bitloom_vllm.config import (  # noqa: E402
    BitLoomQuantConfig,
    build_execution_plan,
    replace_linear_modules_with_bitloom,
)
from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: E402
from bitloom_vllm.moe import BitLoomFusedMoEMethod, ReverseMoEPartition  # noqa: E402
from bitloom_vllm.plugin import BitLoomQuantConfigAdapter, register  # noqa: E402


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
# Pure-CPU tests (always executed in `.venv` fast gate without `torch`/`vllm`)
# ---------------------------------------------------------------------------


def test_dispatcher_enforces_wxa16_and_gate1_fallback() -> None:
    esc_spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6)

    # Gate 1: implemented_only falls back cleanly to reference oracle (unless CUDA built)
    d_gate1 = select_backend(esc_spec, activation=ActivationDtype.BF16, sm=86)
    assert d_gate1.activation is ActivationDtype.BF16
    if not _HAS_CUDA_SM80:
        assert d_gate1.backend.name == "bitloom_reference_cpu"
        assert d_gate1.fallback_reason is not None

    # Gate 2 target resolution selects fused SM80+ BF16 kernel
    d_gate2 = select_backend(
        esc_spec, activation=ActivationDtype.BF16, sm=86, allow_unimplemented=True
    )
    assert d_gate2.backend.name == "bitloom_escape_int6_wxa16"
    assert d_gate2.backend.fused_register_decode is True

    # Non-BF16 Turing SM75 downgrades BF16 -> FP16 template fallback
    plain_spec = LayerFormatSpec(primitive=FormatPrimitive.PLAIN_INT, logical_bits=6)
    d_turing = select_backend(plain_spec, activation=ActivationDtype.BF16, sm=75)
    assert d_turing.activation is ActivationDtype.FP16
    assert d_turing.backend.name == "external_humming_marlin_wxa16"


def test_vllm_plugin_plan_and_super_expert_stripping() -> None:
    cfg = BitLoomConfig(
        activation_dtype=ActivationDtype.BF16,
        default_layer_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6),
        layer_overrides={
            "lm_head": LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16),
            "model.layers.0.mlp.experts": LayerFormatSpec(
                primitive=FormatPrimitive.QAT_MXFP4,
                logical_bits=4,
                scale_granularity=ScaleGranularity.GROUP_32,
            ),
        },
        super_expert_policy=SuperExpertPolicy(
            enabled=True,
            max_super_experts_per_layer=4,
            super_expert_indices={"model.layers.0.mlp.experts": [3, 17]},
        ),
    )

    plan = build_execution_plan(
        cfg,
        ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.experts", "lm_head"],
        sm=86,
        allow_unimplemented=True,
    )
    by_name = {layer.layer_name: layer for layer in plan.layers}
    assert by_name["model.layers.0.self_attn.q_proj"].dispatch.backend.name == (
        "bitloom_escape_int6_wxa16"
    )
    assert by_name["model.layers.0.mlp.experts"].dispatch.backend.name == (
        "bitloom_qat_mxfp4_wxa16"
    )
    assert by_name["model.layers.0.mlp.experts"].stripped_super_experts == (3, 17)
    assert by_name["lm_head"].dispatch.backend.name == "bitloom_bitmap_fp_wxa16"

    adapter = BitLoomQuantConfigAdapter.from_config(cfg.to_dict())
    assert adapter.get_name() == "bitloom"
    assert adapter.online_packing is False
    hf_offline = BitLoomQuantConfig.from_config(
        {"quant_method": "bitloom", "online_packing": False, "logical_bits": 7, "k_group": 256}
    )
    assert hf_offline.online_packing is False
    status = register()
    assert isinstance(status.installed, bool)


def test_vllm_compat_isolation_and_zero_eager_torch_import() -> None:
    # In CPU-only `.venv`, importing bitloom_vllm & bitloom_kernels.quantize must not import torch.
    import bitloom_kernels.quantize  # noqa: F401
    import bitloom_vllm  # noqa: F401

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
    if importlib.util.find_spec("vllm") is None:
        assert "vllm" not in sys.modules

    # Architectural red line: all `vllm` imports must live strictly inside `compat/`.
    plugin_root = Path(__file__).resolve().parents[1] / "packages/vllm-plugin/src/bitloom_vllm"
    for py_file in plugin_root.rglob("*.py"):
        if "compat" in py_file.parts:
            continue
        source = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(source.splitlines(), start=1):
            stripped = line.strip()
            assert not stripped.startswith("import vllm"), f"{py_file}:{lineno} imports vllm"
            assert not stripped.startswith("from vllm"), f"{py_file}:{lineno} imports vllm"


def test_mock_vllm_registration_idempotent_and_abi_check() -> None:
    registry: dict[str, type] = {}
    register_calls: list[str] = []

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__version__ = "0.8.2"  # type: ignore[attr-defined]
    fake_me = types.ModuleType("vllm.model_executor")
    fake_layers = types.ModuleType("vllm.model_executor.layers")
    fake_quant = types.ModuleType("vllm.model_executor.layers.quantization")
    fake_base_cfg = types.ModuleType("vllm.model_executor.layers.quantization.base_config")
    fake_linear = types.ModuleType("vllm.model_executor.layers.linear")
    fake_moe = types.ModuleType("vllm.model_executor.layers.fused_moe")
    fake_moe_base = types.ModuleType("vllm.model_executor.layers.fused_moe.fused_moe_method_base")
    fake_routed = types.ModuleType("vllm.model_executor.layers.fused_moe.routed_experts")

    from abc import ABC

    fake_base_cfg.QuantizationConfig = type("QuantizationConfig", (ABC,), {})  # type: ignore[attr-defined]
    fake_linear.LinearMethodBase = type("LinearMethodBase", (ABC,), {})  # type: ignore[attr-defined]
    fake_moe_base.FusedMoEMethodBase = type("FusedMoEMethodBase", (ABC,), {})  # type: ignore[attr-defined]
    fake_moe.FusedMoEMethodBase = fake_moe_base.FusedMoEMethodBase  # type: ignore[attr-defined]
    fake_routed.RoutedExperts = type("RoutedExperts", (), {})  # type: ignore[attr-defined]

    def _register_quantization_config(name: str):
        def _decorator(cls: type) -> type:
            if not issubclass(cls, fake_base_cfg.QuantizationConfig):
                raise ValueError("The quantization config must be a subclass of QuantizationConfig")
            if name in registry:
                raise ValueError(f"Quantization method {name!r} is already registered")
            registry[name] = cls
            register_calls.append(name)
            return cls

        return _decorator

    fake_quant.register_quantization_config = _register_quantization_config  # type: ignore[attr-defined]

    injected = {
        "vllm": fake_vllm,
        "vllm.model_executor": fake_me,
        "vllm.model_executor.layers": fake_layers,
        "vllm.model_executor.layers.quantization": fake_quant,
        "vllm.model_executor.layers.quantization.base_config": fake_base_cfg,
        "vllm.model_executor.layers.linear": fake_linear,
        "vllm.model_executor.layers.fused_moe": fake_moe,
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base": fake_moe_base,
        "vllm.model_executor.layers.fused_moe.routed_experts": fake_routed,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        reset_registration_cache()

        abi_ok, reason = check_vllm_abi_compat()
        assert abi_ok is True and reason is None

        status1 = register()
        assert status1.installed is True
        assert status1.version == "0.8.2"
        assert status1.supports_register_quant_config is True
        assert status1.abi_ok is True
        assert status1.registered is True
        assert registry["bitloom"] is BitLoomQuantConfig
        assert issubclass(BitLoomQuantConfig, fake_base_cfg.QuantizationConfig)
        assert issubclass(BitLoomQuantConfigAdapter, fake_base_cfg.QuantizationConfig)
        assert issubclass(BitLoomLinearMethod, fake_linear.LinearMethodBase)
        assert issubclass(BitLoomFusedMoEMethod, fake_moe_base.FusedMoEMethodBase)

        # Calling register() again must be idempotent (no duplicate registration error)
        status2 = register()
        assert status2.registered is True
        assert register_calls == ["bitloom"]

        # Even if cache is cleared, vLLM's "already registered" ValueError is handled gracefully
        reset_registration_cache()
        status3 = register()
        assert status3.registered is True

        # Verify ABI version gate rejects unsupported older vLLM versions
        fake_vllm.__version__ = "0.5.1"  # type: ignore[attr-defined]
        old_ok, old_reason = check_vllm_abi_compat()
        assert old_ok is False
        assert old_reason is not None and "0.5.1" in old_reason
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        reset_registration_cache()


def test_quant_config_wxa16_contract_and_layer_dispatch() -> None:
    cfg = BitLoomQuantConfig.from_config(
        {
            "quant_method": "bitloom",
            "logical_bits": 7,
            "escape_target": 0.16,
            "skip_layers": ["lm_head", "visual"],
            "super_expert_policy": {
                "enabled": True,
                "max_super_experts_per_layer": 4,
                "quantize_shared_experts": True,
                "super_expert_indices": {"model.layers.0.mlp.experts": [2, 9]},
            },
        }
    )

    assert cfg.get_name() == "bitloom"
    assert cfg.get_min_capability() == 80
    assert cfg.get_config_filenames() == ["bitloom_config.json"]
    assert cfg.get_scaled_act_names() == []

    # Strictly BF16 & FP16 only (never INT8/FP8)
    act_dtypes = cfg.get_supported_act_dtypes()
    assert len(act_dtypes) == 2
    dtype_names = {str(d).lower() for d in act_dtypes}
    assert any("bf16" in s or "bfloat16" in s for s in dtype_names)
    assert any("fp16" in s or "float16" in s for s in dtype_names)
    assert not any("int8" in s or "float8" in s for s in dtype_names)

    class _FakeColumnParallelLinear:
        input_size = 512
        output_size = 1024

    class _FakeFusedMoE:
        num_experts = 16

    class _FakeRMSNorm:
        eps = 1e-6

    linear_method = cfg.get_quant_method(
        _FakeColumnParallelLinear(), "model.layers.0.self_attn.q_proj"
    )
    assert isinstance(linear_method, BitLoomLinearMethod)
    assert linear_method.layer_spec.logical_bits == 7

    moe_method = cfg.get_quant_method(_FakeFusedMoE(), "model.layers.0.mlp.experts")
    assert isinstance(moe_method, BitLoomFusedMoEMethod)
    assert moe_method.super_expert_policy.super_expert_indices["model.layers.0.mlp.experts"] == [
        2,
        9,
    ]

    skipped_method = cfg.get_quant_method(_FakeColumnParallelLinear(), "lm_head")
    assert isinstance(skipped_method, UnquantizedLinearMethodBase)

    norm_method = cfg.get_quant_method(_FakeRMSNorm(), "model.layers.0.input_layernorm")
    assert norm_method is None


def test_reverse_moe_partition_and_pure_python_route_split() -> None:
    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={"model.layers.0.mlp.experts": [11, 3]},
    )
    part = ReverseMoEPartition.from_policy("model.layers.0.mlp.experts", 16, policy)
    assert part.super_expert_ids == (3, 11)
    assert len(part.backbone_expert_ids) == 14
    assert 3 not in part.backbone_expert_ids and 11 not in part.backbone_expert_ids
    assert part.quantize_shared_experts is True

    # Case 1: Batch with zero Super Expert hits -> zero extra branch work
    no_hit = part.split_routes([[0, 1], [2, 4], [5, 15]])
    assert no_hit.any_super_hit is False
    assert no_hit.super_hits == {}
    assert no_hit.super_token_count == 0
    assert no_hit.masked_topk_ids == ((0, 1), (2, 4), (5, 15))

    # Case 2: Batch with Super Expert hits -> masked from backbone, routed to sparse super branch
    with_hit = part.split_routes([[3, 1], [2, 11], [3, 11], [0, 5]])
    assert with_hit.any_super_hit is True
    assert with_hit.super_token_count == 3
    assert with_hit.backbone_mask == (
        (False, True),
        (True, False),
        (False, False),
        (True, True),
    )
    assert with_hit.masked_topk_ids == ((-1, 1), (2, -1), (-1, -1), (0, 5))
    assert with_hit.super_hits == {
        3: ((0, 0), (2, 0)),
        11: ((1, 1), (2, 1)),
    }


def test_moe_activation_and_config_forwarding_pure_cpu() -> None:
    spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
    m_default = BitLoomFusedMoEMethod(None, spec, prefix="moe")
    assert m_default.activation == "silu"

    m_geglu = BitLoomFusedMoEMethod(None, spec, prefix="moe", activation="gelu_pytorch_tanh")
    assert m_geglu.activation == "gelu_tanh"

    m_enum = BitLoomFusedMoEMethod(
        None, spec, prefix="moe", activation=types.SimpleNamespace(value="gelu_tanh")
    )
    assert m_enum.activation == "gelu_tanh"

    bad_raised = False
    try:
        BitLoomFusedMoEMethod(None, spec, prefix="moe", activation="unknown_act")
    except ValueError:
        bad_raised = True
    assert bad_raised, "Expected ValueError on unsupported MoE activation"

    cfg = BitLoomQuantConfig()

    class _FakeGemma4MoE:
        num_experts = 128
        activation = types.SimpleNamespace(value="gelu_tanh")

    qm = cfg.get_quant_method(_FakeGemma4MoE(), "model.language_model.layers.0.experts")
    assert isinstance(qm, BitLoomFusedMoEMethod)
    assert qm.activation == "gelu_tanh"


# ---------------------------------------------------------------------------
# GPU / PyTorch tests (executed on RTX 3080 SM86)
# ---------------------------------------------------------------------------


def _max_bf16_ulp(a, b) -> int:
    import torch

    a_bits = a.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    b_bits = b.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    a_ord = torch.where((a_bits & 0x8000) != 0, -(a_bits & 0x7FFF), a_bits & 0x7FFF)
    b_ord = torch.where((b_bits & 0x8000) != 0, -(b_bits & 0x7FFF), b_bits & 0x7FFF)
    return int((a_ord - b_ord).abs().max().item())


def _compute_sqnr_db(ref, approx) -> float:
    import math

    ref_f = ref.float()
    err_f = ref_f - approx.float()
    sig = float((ref_f * ref_f).mean().item())
    noise = float((err_f * err_f).mean().item())
    if noise <= 0.0:
        return float("inf")
    return 10.0 * math.log10(sig / noise)


def _reference_bf16_moe_forward(
    hidden_states,
    topk_weights,
    topk_ids,
    w13_weight,
    w2_weight,
    *,
    shared_w13=None,
    shared_w2=None,
    activation: str = "silu",
    per_expert_scale=None,
):
    import torch
    import torch.nn.functional as F

    def _act_fn(g, u):
        if activation in ("gelu_tanh", "gelu_pytorch_tanh"):
            return F.gelu(g, approximate="tanh") * u
        if activation == "gelu":
            return F.gelu(g) * u
        return F.silu(g) * u

    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, orig_shape[-1]).to(torch.bfloat16)
    w_2d = topk_weights.reshape(x_2d.shape[0], -1).to(torch.float32)
    ids_2d = topk_ids.reshape(x_2d.shape[0], -1)
    if per_expert_scale is not None:
        pes_f32 = per_expert_scale.to(device=x_2d.device, dtype=torch.float32)
    else:
        pes_f32 = None
    out_f32 = torch.zeros((x_2d.shape[0], x_2d.shape[1]), dtype=torch.float32, device=x_2d.device)

    num_experts = int(w13_weight.shape[0])
    for eid in range(num_experts):
        tok_idx, slot_idx = torch.where(ids_2d == eid)
        if tok_idx.numel() == 0:
            continue
        x_e = x_2d.index_select(0, tok_idx)
        gate_up = F.linear(x_e, w13_weight[eid].to(torch.bfloat16))
        gate, up = gate_up.chunk(2, dim=-1)
        act = _act_fn(gate, up)
        y_e = F.linear(act, w2_weight[eid].to(torch.bfloat16)).to(torch.float32)
        scale = w_2d[tok_idx, slot_idx]
        if pes_f32 is not None:
            scale = scale * pes_f32[eid]
        out_f32.index_add_(0, tok_idx, y_e * scale.unsqueeze(-1))

    out = out_f32.to(torch.bfloat16)
    if shared_w13 is not None and shared_w2 is not None:
        s_gu = F.linear(x_2d, shared_w13.to(torch.bfloat16))
        sg, su = s_gu.chunk(2, dim=-1)
        out = out + F.linear(_act_fn(sg, su), shared_w2.to(torch.bfloat16))

    return out.reshape(orig_shape).to(hidden_states.dtype)


@_SKIP_GPU
def test_bitloom_linear_prepacked_online_bitmap_and_cpu_fallback() -> None:
    import torch
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu
    from bitloom_kernels.ops import escape_int6_gemm
    from bitloom_vllm import BitLoomLinear
    from bitloom_vllm.linear import BitLoomLinear as LinearModBitLoomLinear

    assert BitLoomLinear is LinearModBitLoomLinear
    assert issubclass(BitLoomLinear, torch.nn.Module)

    torch.manual_seed(42)

    # 1. Direct pre-packed GPU layout + input_scale + bias + 3D activation
    n_out, k_in = 384, 512
    q_int = torch.randint(-40, 41, (n_out, k_in), dtype=torch.int8, device="cuda")
    row_scales = (torch.rand((n_out,), dtype=torch.float32, device="cuda") * 0.04) + 0.01
    packed = pack_escape_int6_for_gpu(q_int, row_scales, logical_bits=7, k_group=256)
    input_scale = (torch.rand((k_in,), dtype=torch.bfloat16, device="cuda") * 0.5) + 0.75
    bias = torch.randn((n_out,), dtype=torch.bfloat16, device="cuda") * 0.1

    layer_pre = BitLoomLinear.from_prepacked(
        packed, bias=bias, input_scale=input_scale, prefix="prepacked"
    )
    assert isinstance(layer_pre, torch.nn.Module)
    assert isinstance(layer_pre, BitLoomLinear)
    assert not hasattr(layer_pre, "weight")

    x3d = torch.randn((2, 7, k_in), dtype=torch.bfloat16, device="cuda")
    y_actual = layer_pre(x3d)
    y_fused_direct = escape_int6_gemm(x3d, packed, input_scale=input_scale) + bias
    assert torch.equal(y_actual, y_fused_direct)
    y_two_stage = escape_int6_gemm(x3d * input_scale, packed) + bias
    assert _max_bf16_ulp(y_actual, y_two_stage) <= 2

    # 2. Offline `bitloom pack` unified 1D K-block layout zero-conversion loading
    import numpy as np
    from bitloom_packer.encoders.checkpoint import export_packed_layer

    rng = np.random.default_rng(2026)
    w_offline = (rng.laplace(0.0, 0.35, (64, 140)) * rng.lognormal(0.0, 0.4, (1, 140))).astype(
        np.float32
    )
    exported = export_packed_layer(
        "proj.weight",
        w_offline,
        logical_bits=7,
        escape_target=0.18,
        use_sinq=True,
        k_group=128,
        sinq_absorbed=False,
    )
    blk_spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6,
        logical_bits=7,
        k_group=128,
        sinq_absorbed=False,
    )
    layer_prepacked_dict = BitLoomLinear.from_prepacked(
        exported.tensors,
        in_features=140,
        out_features=64,
        layer_spec=blk_spec,
        prefix="proj",
        k_group=128,
        device="cuda",
    )
    x_blk = torch.randn((32, 140), dtype=torch.bfloat16, device="cuda")
    y_blk = layer_prepacked_dict(x_blk)
    w_orig_cuda = torch.from_numpy(w_offline).to(device="cuda", dtype=torch.float32)
    y_orig = (x_blk.float() @ w_orig_cuda.T).to(torch.bfloat16)
    blk_sqnr = _compute_sqnr_db(y_orig, y_blk)
    assert blk_sqnr > 25.0
    assert abs(blk_sqnr - exported.sqnr_db) < 1.5

    # 3. Online packing from raw BF16 nn.Linear (SINQ + escape_int7)
    lin = torch.nn.Linear(1024, 512, bias=True, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        # Heavy-tailed Gaussian weights with 16x column variance imbalance
        col_imbal = torch.linspace(0.25, 4.0, 1024, device="cuda", dtype=torch.bfloat16)
        w_base = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16) * (1024**-0.5)
        lin.weight.copy_(w_base * col_imbal.unsqueeze(0))
    bl_lin = BitLoomLinear.from_linear(lin, prefix="online.proj", use_sinq=True)
    assert not hasattr(bl_lin, "weight")
    assert bl_lin.effective_bpw() < 6.0
    x_on = torch.randn((3, 5, 1024), dtype=torch.bfloat16, device="cuda")
    y_bf16 = lin(x_on)
    y_bl = bl_lin(x_on)
    # Analytical escape_target=0.18 Gaussian SQNR is ~25.74 dB (cosine sim > 0.998)
    assert _compute_sqnr_db(y_bf16, y_bl) > 24.5
    cos_on = float(
        torch.nn.functional.cosine_similarity(
            y_bf16.reshape(-1, 512).float(), y_bl.reshape(-1, 512).float(), dim=-1
        )
        .mean()
        .item()
    )
    assert cos_on > 0.998

    # 4. BITMAP_BF16_FP8 executes fused 0-ULP bitmap_bf16_gemm (16-bit) & bitmap_fp8_gemm (8-bit)
    bm_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16)
    bm_lin = BitLoomLinear.from_linear(lin, layer_spec=bm_spec, prefix="lm_head")
    assert bm_lin.bitloom_execution_mode == "bitmap_bf16_fused"
    assert bm_lin.bitloom_fallback_reason is None
    assert not hasattr(bm_lin, "weight")
    assert bm_lin.effective_bpw() < 14.0
    assert torch.equal(
        bm_lin.quant_method.dequantize_weight(bm_lin).view(torch.int16),
        lin.weight.data.view(torch.int16),
    )
    y_bm = bm_lin(x_on)
    assert _compute_sqnr_db(y_bf16, y_bm) > 45.0

    bm_fp8_spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=8)
    bm_fp8_lin = BitLoomLinear.from_linear(lin, layer_spec=bm_fp8_spec, prefix="dit_head")
    assert bm_fp8_lin.bitloom_execution_mode == "bitmap_fp8_fused"
    assert bm_fp8_lin.bitloom_fallback_reason is None
    assert not hasattr(bm_fp8_lin, "weight")
    assert bm_fp8_lin.effective_bpw() < 8.0
    y_bm_fp8 = bm_fp8_lin(x_on)
    assert _compute_sqnr_db(y_bf16, y_bm_fp8) > 30.5

    # 5. CPU reference fallback works cleanly
    bl_cpu = bl_lin.to("cpu")
    y_cpu = bl_cpu(x_on.cpu())
    assert _compute_sqnr_db(y_bl.cpu(), y_cpu) > 35.0

    # 6. Single-path WxA16 rejects INT8 activations
    raised = False
    try:
        bl_lin.to("cuda")(torch.randint(-10, 10, (2, 1024), dtype=torch.int8, device="cuda"))
    except TypeError:
        raised = True
    assert raised, "BitLoomLinear must reject INT8 activations"


@_SKIP_GPU
def test_bitloom_linear_cuda_graph_and_multi_gpu() -> None:
    import torch
    from bitloom_vllm import BitLoomLinear

    torch.manual_seed(7)
    lin = torch.nn.Linear(1024, 512, bias=True, device="cuda:0", dtype=torch.bfloat16)
    bl = BitLoomLinear.from_linear(lin, prefix="graph.proj", use_sinq=True)

    # CUDA Graph capture + replay for Decode (2D) and Prefill (3D)
    for shape in ((1, 1024), (2, 8, 1024)):
        static_x = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16)
        # Warmup on default stream before capture
        _ = bl(static_x)
        torch.cuda.synchronize("cuda:0")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_y = bl(static_x)

        for step in range(3):
            new_x = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16) * (1.0 + step * 0.5)
            static_x.copy_(new_x)
            graph.replay()
            torch.cuda.synchronize("cuda:0")
            eager_y = bl(new_x)
            assert torch.equal(static_y, eager_y), f"CUDA Graph mismatch for shape={shape}"

    # Verify model.to(dtype=torch.bfloat16) preserves FP32 row_scale
    bl.to(dtype=torch.bfloat16)
    assert bl.bitloom_row_scale.dtype == torch.float32
    assert bl.bitloom_row_scales.dtype == torch.float32

    # Multi-GPU check on dual RTX 3080 (cuda:0 + cuda:1)
    if torch.cuda.device_count() >= 2:
        x0 = torch.randn((4, 1024), device="cuda:0", dtype=torch.bfloat16)
        y0 = bl(x0)

        bl_gpu1 = BitLoomLinear.from_linear(
            lin.to("cuda:1"), prefix="graph.proj.gpu1", use_sinq=True, device="cuda:1"
        )
        y1 = bl_gpu1(x0.to("cuda:1"))
        assert y1.device.index == 1
        assert torch.allclose(y0.cpu(), y1.cpu(), atol=1e-2, rtol=1e-2)


@_SKIP_GPU
def test_reverse_moe_gpu_parity_and_super_expert_zero_error() -> None:
    import torch

    torch.manual_seed(123)
    num_experts, hidden, inter = 16, 512, 1024
    w13 = torch.randn((num_experts, 2 * inter, hidden), device="cuda:0", dtype=torch.bfloat16) * (
        hidden**-0.5
    )
    w2 = torch.randn((num_experts, hidden, inter), device="cuda:0", dtype=torch.bfloat16) * (
        inter**-0.5
    )
    shared_w13 = torch.randn((2 * inter, hidden), device="cuda:0", dtype=torch.bfloat16) * (
        hidden**-0.5
    )
    shared_w2 = torch.randn((hidden, inter), device="cuda:0", dtype=torch.bfloat16) * (inter**-0.5)

    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={"model.layers.0.mlp.experts": [3, 11]},
    )
    spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)

    # --- Test A: Contiguous 3D/4D buffers + routed Super Expert zero quantization error ---
    moe_routed = BitLoomFusedMoEMethod(
        None, spec, prefix="model.layers.0.mlp.experts", super_expert_policy=policy, use_sinq=True
    )
    part = moe_routed.load_from_bf16_weights(w13, w2)
    assert part.super_expert_ids == (3, 11) and len(part.backbone_expert_ids) == 14
    holder = moe_routed._default_layer
    assert not hasattr(holder, "bitloom_backbone_w13")
    assert holder.bitloom_backbone_slot_map.shape == (16,)
    assert holder.bitloom_backbone_slot_map.dtype == torch.int32
    assert holder.bitloom_super_slot_map.shape == (16,)
    assert holder.bitloom_super_slot_map.dtype == torch.int32
    assert holder.bitloom_w13_main_plane.shape == (14, 2 * inter, hidden // 256, 32)
    assert holder.bitloom_w2_main_plane.shape == (14, hidden, inter // 256, 32)
    assert holder.bitloom_super_w13.shape == (2, 2 * inter, hidden)
    assert holder.bitloom_super_w2.shape == (2, hidden, inter)

    # Batch 1: ZERO Super Expert hits -> zero Super Expert HBM weight reads (0 device hits)
    x_no_hit = torch.randn((8, hidden), device="cuda:0", dtype=torch.bfloat16)
    ids_no_hit = torch.tensor(
        [[0, 1], [2, 4], [5, 6], [7, 8], [9, 10], [12, 13], [14, 15], [0, 2]],
        device="cuda:0",
        dtype=torch.long,
    )
    weights_no_hit = torch.full((8, 2), 0.5, device="cuda:0", dtype=torch.bfloat16)

    moe_routed.reset_stats()
    y_no_hit = moe_routed.forward(x_no_hit, weights_no_hit, ids_no_hit)
    ref_no_hit = _reference_bf16_moe_forward(x_no_hit, weights_no_hit, ids_no_hit, w13, w2)
    assert moe_routed.stats["forward_calls"] == 1
    assert moe_routed.stats["backbone_kernel_calls"] == 2
    assert moe_routed.stats["super_kernel_calls"] == 2
    assert moe_routed.get_runtime_stats()["super_slot_hits"] == 0
    cos_no_hit = float(
        torch.nn.functional.cosine_similarity(y_no_hit.float(), ref_no_hit.float(), dim=-1)
        .mean()
        .item()
    )
    assert cos_no_hit > 0.995, f"Backbone MoE cosine similarity too low: {cos_no_hit}"

    # Batch 2: Tokens 0..3 route ONLY to Super Experts {3, 11}; 4..7 mixed; 8..11 backbone-only
    x_mix = torch.randn((12, hidden), device="cuda:0", dtype=torch.bfloat16)
    ids_mix = torch.tensor(
        [
            [3, 11],
            [11, 3],
            [3, 3],
            [11, 11],
            [3, 0],
            [11, 1],
            [2, 3],
            [4, 11],
            [0, 1],
            [5, 6],
            [7, 8],
            [12, 15],
        ],
        device="cuda:0",
        dtype=torch.long,
    )
    weights_mix = torch.tensor([[0.6, 0.4]] * 12, device="cuda:0", dtype=torch.bfloat16)

    moe_routed.reset_stats()
    y_mix = moe_routed.forward(x_mix, weights_mix, ids_mix)
    ref_mix = _reference_bf16_moe_forward(x_mix, weights_mix, ids_mix, w13, w2)
    assert moe_routed.get_runtime_stats()["super_slot_hits"] == 12

    max_super_err = float((y_mix[:4] - ref_mix[:4]).abs().max().item())
    cos_super = float(
        torch.nn.functional.cosine_similarity(y_mix[:4].float(), ref_mix[:4].float(), dim=-1)
        .min()
        .item()
    )
    assert max_super_err <= 2e-2 and cos_super > 0.9999
    cos_mix = float(
        torch.nn.functional.cosine_similarity(y_mix.float(), ref_mix.float(), dim=-1).mean().item()
    )
    assert cos_mix > 0.995

    # --- Test B: Shared expert compressed with escape_int7 + CPU reference fallback ---
    moe_shared = BitLoomFusedMoEMethod(
        None, spec, prefix="model.layers.0.mlp.experts", super_expert_policy=policy, use_sinq=True
    )
    moe_shared.load_from_bf16_weights(w13, w2, shared_w13=shared_w13, shared_w2=shared_w2)
    assert moe_shared._default_layer.bitloom_shared_mode == "escape_int7"
    y_shared = moe_shared.forward(x_mix, weights_mix, ids_mix)
    ref_shared = _reference_bf16_moe_forward(
        x_mix, weights_mix, ids_mix, w13, w2, shared_w13=shared_w13, shared_w2=shared_w2
    )
    cos_shared = float(
        torch.nn.functional.cosine_similarity(y_shared.float(), ref_shared.float(), dim=-1)
        .mean()
        .item()
    )
    assert cos_shared > 0.995

    moe_cpu = BitLoomFusedMoEMethod(
        None, spec, prefix="model.layers.0.mlp.experts", super_expert_policy=policy, use_sinq=True
    )
    moe_cpu.load_from_bf16_weights(
        w13.cpu(), w2.cpu(), shared_w13=shared_w13.cpu(), shared_w2=shared_w2.cpu()
    )
    y_cpu = moe_cpu.forward(x_mix.cpu(), weights_mix.cpu(), ids_mix.cpu())
    assert _compute_sqnr_db(y_shared.cpu(), y_cpu) > 35.0


@_SKIP_GPU
def test_replace_linear_modules_with_bitloom_end_to_end_gpu() -> None:
    import torch
    from bitloom_vllm import BitLoomLinear

    torch.manual_seed(99)

    class _ToyVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(64, 512)
            self.visual = torch.nn.Sequential(torch.nn.Linear(512, 512, bias=False))
            self.q_proj = torch.nn.Linear(512, 512, bias=False)
            self.o_proj = torch.nn.Linear(512, 512, bias=True)
            self.lm_head = torch.nn.Linear(512, 64, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            h = torch.nn.functional.silu(self.q_proj(h))
            h = self.o_proj(h)
            return self.lm_head(h)

    model = _ToyVLM().to(device="cuda:0", dtype=torch.bfloat16).eval()
    tokens = torch.randint(0, 64, (2, 6), device="cuda:0")
    with torch.no_grad():
        ref_logits = model(tokens)

    report = replace_linear_modules_with_bitloom(model)
    assert set(report.replaced_layers) == {"q_proj", "o_proj"}
    assert "visual.0" in report.skipped_layers
    assert "lm_head" in report.skipped_layers
    assert isinstance(model.q_proj, BitLoomLinear)
    assert isinstance(model.o_proj, BitLoomLinear)
    assert isinstance(model.lm_head, torch.nn.Linear)
    assert report.compression_ratio_vs_bf16 > 2.5

    with torch.no_grad():
        bl_logits = model(tokens)
    cos = float(
        torch.nn.functional.cosine_similarity(
            ref_logits.reshape(-1, 64).float(), bl_logits.reshape(-1, 64).float(), dim=-1
        )
        .mean()
        .item()
    )
    assert cos > 0.995


@_SKIP_GPU
def test_vllm_v1_offline_weight_loader_and_tp2_sharding_parity() -> None:
    import torch
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu
    from bitloom_kernels.ops import escape_int6_gemm

    torch.manual_seed(20261210)
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256)

    def _make_packed(
        n_rows: int, k_cols: int, *, with_input_scale: bool = False, scale_seed: int = 0
    ):
        g = torch.Generator(device="cpu").manual_seed(1000 + scale_seed)
        q = torch.randint(-45, 46, (n_rows, k_cols), generator=g, dtype=torch.int8)
        rs = (torch.rand((n_rows,), generator=g, dtype=torch.float32) * 0.04) + 0.01
        isc = None
        if with_input_scale:
            isc = ((torch.rand((k_cols,), generator=g, dtype=torch.float32) * 0.6) + 0.7).to(
                torch.bfloat16
            )
        return pack_escape_int6_for_gpu(q, rs, logical_bits=7, k_group=256, input_scale=isc)

    def _feed_packed(
        layer_mod: torch.nn.Module,
        packed_cpu,
        *,
        shard_id=None,
        via_attr: bool = False,
        reverse_order: bool = False,
    ) -> None:
        params = dict(layer_mod.named_parameters())
        assert {
            "main_plane",
            "escape_values",
            "block_escape_offsets",
            "row_scale",
            "input_scale",
        }.issubset(params.keys())
        items = [
            ("main_plane", packed_cpu.main_plane),
            ("block_escape_offsets", packed_cpu.block_escape_offsets),
            ("escape_values", packed_cpu.escape_values),
            ("row_scale", packed_cpu.row_scale),
        ]
        if packed_cpu.input_scale is not None:
            items.append(("input_scale", packed_cpu.input_scale))
        if reverse_order:
            items = list(reversed(items))
        for suffix, tensor in items:
            p = params[suffix]
            w = tensor.clone()
            if shard_id is not None and via_attr:
                w.shard_id = shard_id  # type: ignore[attr-defined]
                p.weight_loader(p, w)  # type: ignore[attr-defined]
            elif shard_id is not None:
                p.weight_loader(p, w, shard_id)  # type: ignore[attr-defined]
            else:
                p.weight_loader(p, w)  # type: ignore[attr-defined]

    # 1. ColumnParallelLinear TP=2 (with fused input_scale + reverse tensor arrival order on rank 1)
    class _SimColumnParallelLinear(torch.nn.Module):
        def __init__(self, in_f: int, out_f: int, tp_rank: int, tp_size: int, device: torch.device):
            super().__init__()
            self.input_size = in_f
            self.output_size = out_f
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="col_tp2", online_packing=False, k_group=256
            )
            with device:
                self.quant_method.create_weights(
                    self,
                    input_size_per_partition=in_f,
                    output_partition_sizes=[out_f // tp_size],
                    input_size=in_f,
                    output_size=out_f,
                    params_dtype=torch.bfloat16,
                )

    packed_col = _make_packed(512, 512, with_input_scale=True, scale_seed=1)
    col0 = _SimColumnParallelLinear(512, 512, 0, 2, dev0)
    col1 = _SimColumnParallelLinear(512, 512, 1, 2, dev1)
    _feed_packed(col0, packed_col, reverse_order=False)
    _feed_packed(col1, packed_col, reverse_order=True)
    col0.quant_method.process_weights_after_loading(col0)
    col1.quant_method.process_weights_after_loading(col1)
    assert dict(col0.named_parameters()) == {}

    x_col = torch.randn((5, 512), dtype=torch.bfloat16, device=dev0)
    y_col_tp = torch.cat(
        [
            col0.quant_method.apply(col0, x_col),
            col1.quant_method.apply(col1, x_col.to(dev1)).to(dev0),
        ],
        dim=-1,
    )
    y_col_ref = escape_int6_gemm(x_col, packed_col.to(dev0))
    assert _max_bf16_ulp(y_col_tp, y_col_ref) == 0
    assert torch.equal(y_col_tp, y_col_ref)

    # 2. QKVParallelLinear TP=2 (GQA total_num_kv_heads=2 AND MQA total_num_kv_heads=1 replication)
    class _SimQKVParallelLinear(torch.nn.Module):
        def __init__(
            self,
            hidden_size: int,
            head_size: int,
            total_heads: int,
            total_kv_heads: int,
            tp_rank: int,
            tp_size: int,
            device: torch.device,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.head_size = head_size
            self.v_head_size = head_size
            self.total_num_heads = total_heads
            self.total_num_kv_heads = total_kv_heads
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.num_heads = total_heads // tp_size
            if tp_size >= total_kv_heads:
                self.num_kv_heads = 1
                self.num_kv_head_replicas = tp_size // total_kv_heads
            else:
                self.num_kv_heads = total_kv_heads // tp_size
                self.num_kv_head_replicas = 1
            self.output_sizes = [
                self.num_heads * head_size * tp_size,
                self.num_kv_heads * head_size * tp_size,
                self.num_kv_heads * head_size * tp_size,
            ]
            part_sizes = [s // tp_size for s in self.output_sizes]
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="qkv_tp2", online_packing=False, k_group=256
            )
            with device:
                self.quant_method.create_weights(
                    self,
                    input_size_per_partition=hidden_size,
                    output_partition_sizes=part_sizes,
                    input_size=hidden_size,
                    output_size=sum(self.output_sizes),
                    params_dtype=torch.bfloat16,
                )

    for total_kv in (2, 1):
        packed_q = _make_packed(8 * 64, 512, scale_seed=10 + total_kv)
        packed_k = _make_packed(total_kv * 64, 512, scale_seed=20 + total_kv)
        packed_v = _make_packed(total_kv * 64, 512, scale_seed=30 + total_kv)
        qkv0 = _SimQKVParallelLinear(512, 64, 8, total_kv, 0, 2, dev0)
        qkv1 = _SimQKVParallelLinear(512, 64, 8, total_kv, 1, 2, dev1)
        for rank_mod in (qkv0, qkv1):
            _feed_packed(rank_mod, packed_q, shard_id="q", via_attr=False)
            _feed_packed(rank_mod, packed_k, shard_id="k", via_attr=True)
            _feed_packed(rank_mod, packed_v, shard_id="v", via_attr=True, reverse_order=True)
            rank_mod.quant_method.process_weights_after_loading(rank_mod)

        x_qkv = torch.randn((6, 512), dtype=torch.bfloat16, device=dev0)
        yq_full = escape_int6_gemm(x_qkv, packed_q.to(dev0))
        yk_full = escape_int6_gemm(x_qkv, packed_k.to(dev0))
        yv_full = escape_int6_gemm(x_qkv, packed_v.to(dev0))
        y0 = qkv0.quant_method.apply(qkv0, x_qkv)
        y1 = qkv1.quant_method.apply(qkv1, x_qkv.to(dev1)).to(dev0)
        kv1_slice = slice(0, 64) if total_kv == 1 else slice(64, 128)
        ref0 = torch.cat([yq_full[:, :256], yk_full[:, :64], yv_full[:, :64]], dim=-1)
        ref1 = torch.cat([yq_full[:, 256:], yk_full[:, kv1_slice], yv_full[:, kv1_slice]], dim=-1)
        assert torch.equal(y0, ref0)
        assert torch.equal(y1, ref1)

    # 3. MergedColumnParallelLinear TP=2 (Qwen3.5 GDN `in_proj_qkvz`: shard_id=(0,1,2) + int 3)
    class _SimMergedColumnParallelLinear(torch.nn.Module):
        def __init__(
            self,
            in_f: int,
            output_sizes: list[int],
            tp_rank: int,
            tp_size: int,
            device: torch.device,
        ):
            super().__init__()
            self.input_size = in_f
            self.output_sizes = list(output_sizes)
            self.output_size = sum(output_sizes)
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="in_proj_qkvz", online_packing=False, k_group=256
            )
            with device:
                self.quant_method.create_weights(
                    self,
                    input_size_per_partition=in_f,
                    output_partition_sizes=[s // tp_size for s in output_sizes],
                    input_size=in_f,
                    output_size=sum(output_sizes),
                    params_dtype=torch.bfloat16,
                )

    packed_qkv_3 = _make_packed(3 * 256, 512, with_input_scale=True, scale_seed=40)
    packed_z_raw = _make_packed(256, 512, with_input_scale=False, scale_seed=41)
    # Share identical input_scale across fused projections
    from dataclasses import replace as dc_replace

    packed_z = dc_replace(packed_z_raw, input_scale=packed_qkv_3.input_scale.clone())
    m0 = _SimMergedColumnParallelLinear(512, [256, 256, 256, 256], 0, 2, dev0)
    m1 = _SimMergedColumnParallelLinear(512, [256, 256, 256, 256], 1, 2, dev1)
    for rank_mod in (m0, m1):
        _feed_packed(rank_mod, packed_qkv_3, shard_id=(0, 1, 2), via_attr=True)
        _feed_packed(rank_mod, packed_z, shard_id=3, via_attr=True)
        rank_mod.quant_method.process_weights_after_loading(rank_mod)

    x_m = torch.randn((4, 512), dtype=torch.bfloat16, device=dev0)
    y_qkv_full = escape_int6_gemm(x_m, packed_qkv_3.to(dev0))
    y_z_full = escape_int6_gemm(x_m, packed_z.to(dev0))
    ym0 = m0.quant_method.apply(m0, x_m)
    ym1 = m1.quant_method.apply(m1, x_m.to(dev1)).to(dev0)
    expected_m0 = torch.cat(
        [y_qkv_full[:, 0:128], y_qkv_full[:, 256:384], y_qkv_full[:, 512:640], y_z_full[:, 0:128]],
        dim=-1,
    )
    expected_m1 = torch.cat(
        [
            y_qkv_full[:, 128:256],
            y_qkv_full[:, 384:512],
            y_qkv_full[:, 640:768],
            y_z_full[:, 128:256],
        ],
        dim=-1,
    )
    assert torch.equal(ym0, expected_m0)
    assert torch.equal(ym1, expected_m1)

    # Mismatched input_scale across fused shards must raise ValueError
    m_bad = _SimMergedColumnParallelLinear(512, [256, 256], 0, 1, dev0)
    _feed_packed(m_bad, _make_packed(256, 512, with_input_scale=True, scale_seed=50), shard_id=0)
    _feed_packed(m_bad, _make_packed(256, 512, with_input_scale=True, scale_seed=51), shard_id=1)
    bad_raised = False
    try:
        m_bad.quant_method.process_weights_after_loading(m_bad)
    except ValueError:
        bad_raised = True
    assert bad_raised, "Expected ValueError on mismatched fused shard input_scale"

    # 4. RowParallelLinear TP=2 (K-dim k_group=256 slicing + fused input_scale + AllReduce parity)
    class _SimRowParallelLinear(torch.nn.Module):
        def __init__(self, in_f: int, out_f: int, tp_rank: int, tp_size: int, device: torch.device):
            super().__init__()
            self.input_size = in_f
            self.output_size = out_f
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="row_tp2", online_packing=False, k_group=256
            )
            with device:
                self.quant_method.create_weights(
                    self,
                    input_size_per_partition=in_f // tp_size,
                    output_partition_sizes=[out_f],
                    input_size=in_f,
                    output_size=out_f,
                    params_dtype=torch.bfloat16,
                )

    g_row = torch.Generator(device="cpu").manual_seed(1060)
    q_row = torch.randint(-45, 46, (384, 1024), generator=g_row, dtype=torch.int8)
    rs_row = (torch.rand((384,), generator=g_row, dtype=torch.float32) * 0.04) + 0.01
    isc_row = ((torch.rand((1024,), generator=g_row, dtype=torch.float32) * 0.6) + 0.7).to(
        torch.bfloat16
    )
    packed_row = pack_escape_int6_for_gpu(
        q_row, rs_row, logical_bits=7, k_group=256, input_scale=isc_row
    )
    p_row_half0 = pack_escape_int6_for_gpu(
        q_row[:, :512], rs_row, logical_bits=7, k_group=256, input_scale=isc_row[:512]
    ).to(dev0)
    p_row_half1 = pack_escape_int6_for_gpu(
        q_row[:, 512:], rs_row, logical_bits=7, k_group=256, input_scale=isc_row[512:]
    ).to(dev0)

    row0 = _SimRowParallelLinear(1024, 384, 0, 2, dev0)
    row1 = _SimRowParallelLinear(1024, 384, 1, 2, dev1)
    _feed_packed(row0, packed_row)
    _feed_packed(row1, packed_row, reverse_order=True)
    row0.quant_method.process_weights_after_loading(row0)
    row1.quant_method.process_weights_after_loading(row1)

    for m_batch in (1, 8, 32):
        x_row = torch.randn((m_batch, 1024), dtype=torch.bfloat16, device=dev0)
        yr0 = row0.quant_method.apply(row0, x_row[:, :512])
        yr1 = row1.quant_method.apply(row1, x_row[:, 512:].to(dev1)).to(dev0)
        assert torch.equal(yr0, escape_int6_gemm(x_row[:, :512], p_row_half0))
        assert torch.equal(yr1, escape_int6_gemm(x_row[:, 512:], p_row_half1))
        y_row_tp = yr0 + yr1
        y_row_ref = escape_int6_gemm(x_row, packed_row.to(dev0))
        cos_row = float(
            torch.nn.functional.cosine_similarity(y_row_tp.float(), y_row_ref.float(), dim=-1)
            .min()
            .item()
        )
        assert cos_row > 0.9999

    # Non-canceling positive weights + activations verify AllReduce sum stays within <= 2 BF16 ULP
    packed_row_pos = pack_escape_int6_for_gpu(
        q_row.abs(), rs_row, logical_bits=7, k_group=256, input_scale=isc_row
    )
    row0_pos = _SimRowParallelLinear(1024, 384, 0, 2, dev0)
    row1_pos = _SimRowParallelLinear(1024, 384, 1, 2, dev1)
    _feed_packed(row0_pos, packed_row_pos)
    _feed_packed(row1_pos, packed_row_pos, reverse_order=True)
    row0_pos.quant_method.process_weights_after_loading(row0_pos)
    row1_pos.quant_method.process_weights_after_loading(row1_pos)
    x_pos = torch.rand((8, 1024), dtype=torch.bfloat16, device=dev0) + 0.25
    y_pos_tp = row0_pos.quant_method.apply(row0_pos, x_pos[:, :512]) + (
        row1_pos.quant_method.apply(row1_pos, x_pos[:, 512:].to(dev1)).to(dev0)
    )
    y_pos_ref = escape_int6_gemm(x_pos, packed_row_pos.to(dev0))
    assert _max_bf16_ulp(y_pos_tp, y_pos_ref) <= 2


@_SKIP_GPU
def test_reverse_moe_cuda_graph_3_routes_and_shared_experts() -> None:
    import torch

    torch.manual_seed(3030)
    num_experts, hidden, inter = 16, 512, 1024
    w13 = torch.randn((num_experts, 2 * inter, hidden), device="cuda:0", dtype=torch.bfloat16) * (
        hidden**-0.5
    )
    w2 = torch.randn((num_experts, hidden, inter), device="cuda:0", dtype=torch.bfloat16) * (
        inter**-0.5
    )
    sh_w13 = torch.randn((2 * inter, hidden), device="cuda:0", dtype=torch.bfloat16) * (
        hidden**-0.5
    )
    sh_w2 = torch.randn((hidden, inter), device="cuda:0", dtype=torch.bfloat16) * (inter**-0.5)

    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={"moe": [2, 9]},
    )
    spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7)
    moe = BitLoomFusedMoEMethod(None, spec, prefix="moe", super_expert_policy=policy, use_sinq=True)
    moe.load_from_bf16_weights(w13, w2)

    # Single CUDAGraph captured once and replayed across 3 disjoint routing regimes:
    # (1) 0 Super hits, (2) 100% Super hits, (3) mixed Backbone + Super hits
    static_x = torch.randn((8, hidden), device="cuda:0", dtype=torch.bfloat16)
    static_w = torch.tensor([[0.65, 0.35]] * 8, device="cuda:0", dtype=torch.float32)
    static_ids = torch.zeros((8, 2), device="cuda:0", dtype=torch.int32)

    _ = moe.forward(static_x, static_w, static_ids)
    torch.cuda.synchronize("cuda:0")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = moe.forward(static_x, static_w, static_ids)

    routes = [
        (
            "no_hit",
            torch.tensor(
                [[0, 1], [3, 4], [5, 6], [7, 8], [10, 11], [12, 13], [14, 15], [1, 5]],
                device="cuda:0",
                dtype=torch.int32,
            ),
            0,
        ),
        (
            "all_super",
            torch.tensor(
                [[2, 9], [9, 2], [2, 2], [9, 9], [2, 9], [9, 2], [2, 9], [9, 2]],
                device="cuda:0",
                dtype=torch.int32,
            ),
            16,
        ),
        (
            "mixed",
            torch.tensor(
                [[2, 0], [9, 1], [4, 2], [5, 9], [0, 1], [6, 7], [2, 9], [12, 15]],
                device="cuda:0",
                dtype=torch.int32,
            ),
            6,
        ),
    ]
    for mode_name, route_ids, expected_hits in routes:
        new_x = torch.randn((8, hidden), device="cuda:0", dtype=torch.bfloat16)
        moe.reset_stats()
        static_x.copy_(new_x)
        static_ids.copy_(route_ids)
        graph.replay()
        torch.cuda.synchronize("cuda:0")
        graph_hits = moe.get_runtime_stats()["super_slot_hits"]
        assert graph_hits == expected_hits, f"{mode_name}: hits {graph_hits} != {expected_hits}"

        eager_y = moe.forward(new_x, static_w, route_ids)
        assert torch.equal(static_y, eager_y), f"CUDA Graph vs eager mismatch on {mode_name}"
        ref_y = _reference_bf16_moe_forward(new_x, static_w, route_ids, w13, w2)
        cos_vec = torch.nn.functional.cosine_similarity(static_y.float(), ref_y.float(), dim=-1)
        if mode_name == "all_super":
            max_err = float((static_y - ref_y).abs().max().item())
            assert max_err <= 2e-2 and float(cos_vec.min().item()) > 0.9999
        else:
            assert float(cos_vec.mean().item()) > 0.995 and float(cos_vec.min().item()) > 0.993

    # Verify CUDA Graph capture + replay for built-in (escape_int7/bf16) and external shared_experts
    ext_lin = torch.nn.Linear(hidden, hidden, bias=False, device="cuda:0", dtype=torch.bfloat16)
    for quant_se, use_ext in ((True, False), (False, False), (False, True)):
        pol_s = SuperExpertPolicy(
            enabled=True,
            max_super_experts_per_layer=4,
            quantize_shared_experts=quant_se,
            super_expert_indices={"moe_s": [2, 9]},
        )
        ms = BitLoomFusedMoEMethod(
            None, spec, prefix="moe_s", super_expert_policy=pol_s, use_sinq=True
        )
        if use_ext:
            ms.load_from_bf16_weights(w13, w2)
        else:
            ms.load_from_bf16_weights(w13, w2, shared_w13=sh_w13, shared_w2=sh_w2)
        lyr = ms._default_layer
        sx = torch.randn((2, 4, hidden), device="cuda:0", dtype=torch.bfloat16)
        sse_in = torch.randn((2, 4, hidden), device="cuda:0", dtype=torch.bfloat16)
        sw = torch.full((8, 2), 0.5, device="cuda:0", dtype=torch.float32)
        sids = routes[2][1].to(torch.int64)
        ext_cb = ext_lin if use_ext else None

        _ = ms.apply(lyr, sx, sw, sids, ext_cb, sse_in if use_ext else None)
        torch.cuda.synchronize("cuda:0")
        gs = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gs):
            sy = ms.apply(lyr, sx, sw, sids, ext_cb, sse_in if use_ext else None)
        nx = torch.randn_like(sx)
        sx.copy_(nx)
        gs.replay()
        torch.cuda.synchronize("cuda:0")
        ey = ms.apply(lyr, nx, sw, sids, ext_cb, sse_in if use_ext else None)
        assert torch.equal(sy, ey)


@_SKIP_GPU
def test_reverse_moe_dual_gpu_and_vllm_v1_router_delegation() -> None:
    import torch
    from bitloom_vllm.compat.vllm_v1 import FusedMoEMethodBase, select_experts

    torch.manual_seed(4040)
    num_experts, hidden, inter = 8, 256, 512
    spec_k128 = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=128)
    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        super_expert_indices={"moe_v1": [1, 6]},
    )

    class _SimRoutedExperts(torch.nn.Module):
        def __init__(self, dev: torch.device) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.quant_method = BitLoomFusedMoEMethod(
                None, spec_k128, prefix="moe_v1", super_expert_policy=policy, k_group=128
            )
            with dev:
                self.quant_method.create_weights(
                    self, num_experts, hidden, inter, params_dtype=torch.bfloat16
                )

    w13_cpu = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16) * (hidden**-0.5)
    w2_cpu = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * (inter**-0.5)

    dev0 = torch.device("cuda:0")
    mod0 = _SimRoutedExperts(dev0)
    with torch.no_grad():
        mod0.w13_weight.copy_(w13_cpu.to(dev0))
        mod0.w2_weight.copy_(w2_cpu.to(dev0))
    mod0.quant_method.process_weights_after_loading(mod0)

    x_cpu = torch.randn((6, hidden), dtype=torch.bfloat16)
    logits_cpu = torch.randn((6, num_experts), dtype=torch.bfloat16)

    # CPU select_experts fallback + CUDA select_experts (delegates to vLLM fused_topk when present)
    cw_cpu, cids_cpu = select_experts(x_cpu, logits_cpu, top_k=2, renormalize=True)
    assert cw_cpu.shape == (6, 2) and cids_cpu.dtype == torch.int32
    x0, log0 = x_cpu.to(dev0), logits_cpu.to(dev0)
    tw0, tids0 = select_experts(x0, log0, top_k=2, renormalize=True)
    assert tw0.shape == (6, 2) and tids0.shape == (6, 2)

    # vLLM 0.34 6-arg positional apply(layer, x, topk_weights, topk_ids, shared_experts, se_input)
    # vs router_logits keyword delegation + EP negative (-1) masked topk_ids safety
    y_pos = mod0.quant_method.apply(mod0, x0, tw0, tids0, None, None)
    y_rot = mod0.quant_method.apply(mod0, x0, router_logits=log0, top_k=2, renormalize=True)
    assert torch.equal(y_pos, y_rot)

    ep_ids = torch.tensor([[-1, 1], [6, -1], [-1, -1], [0, 2], [3, 4], [5, 7]], device=dev0)
    y_ep = mod0.quant_method.apply(
        mod0, x0, torch.full((6, 2), 0.5, device=dev0), ep_ids, None, None
    )
    assert torch.all(y_ep[2] == 0)

    # Degenerate E_b == 0 (all Super Experts) empty block_escape_offsets buffer check
    pol_all_s = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=4, super_expert_indices={"all_s": [0, 1]}
    )
    m_all_s = BitLoomFusedMoEMethod(
        None,
        LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7),
        prefix="all_s",
        super_expert_policy=pol_all_s,
    )
    m_all_s.load_from_bf16_weights(w13_cpu[:2].to(dev0), w2_cpu[:2].to(dev0))
    assert m_all_s._default_layer.bitloom_w13_block_escape_offsets.numel() == 0
    y_all_s = m_all_s.forward(
        x0,
        torch.full((6, 2), 0.5, device=dev0),
        torch.tensor([[0, 1]] * 6, device=dev0, dtype=torch.int32),
    )
    assert y_all_s.shape == (6, hidden)

    # Dual-GPU (cuda:0 + cuda:1) isolation & CUDAGraph parity on cuda:1
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        mod1 = _SimRoutedExperts(dev1)
        with torch.no_grad():
            mod1.w13_weight.copy_(w13_cpu.to(dev1))
            mod1.w2_weight.copy_(w2_cpu.to(dev1))
        mod1.quant_method.process_weights_after_loading(mod1)
        x1, tw1, tids1 = x0.to(dev1), tw0.to(dev1), tids0.to(dev1)
        y1_eager = mod1.quant_method.apply(mod1, x1, tw1, tids1, None, None)
        assert y1_eager.device == dev1
        assert torch.allclose(y_pos.cpu(), y1_eager.cpu(), atol=1e-2, rtol=1e-2)

        with torch.cuda.device(dev1):
            s1 = torch.cuda.Stream(device=dev1)
            s1.wait_stream(torch.cuda.current_stream(dev1))
            with torch.cuda.stream(s1):
                _ = mod1.quant_method.apply(mod1, x1, tw1, tids1, None, None)
            torch.cuda.current_stream(dev1).wait_stream(s1)
            torch.cuda.synchronize(dev1)

            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, stream=s1):
                y1_graph = mod1.quant_method.apply(mod1, x1, tw1, tids1, None, None)
            new_x1 = torch.randn_like(x1)
            x1.copy_(new_x1)
            g1.replay()
            torch.cuda.synchronize(dev1)
            assert torch.equal(
                y1_graph, mod1.quant_method.apply(mod1, new_x1, tw1, tids1, None, None)
            )

    # Live vLLM 0.34.0 runtime verification when vLLM is installed in the active environment
    if importlib.util.find_spec("vllm") is not None:
        status = register()
        assert status.installed is True and status.registered is True
        real_base = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.fused_moe_method_base"
        ).FusedMoEMethodBase
        assert FusedMoEMethodBase is real_base
        assert issubclass(BitLoomFusedMoEMethod, real_base)
        assert mod0.quant_method.is_monolithic is False
        assert mod0.quant_method.supports_internal_mk is False
        assert mod0.quant_method.mk_can_overlap_shared_experts is False

        router_mod = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.router.fused_topk_router"
        )
        real_router = router_mod.FusedTopKRouter(
            top_k=2, global_num_experts=num_experts, renormalize=True
        )
        rw, rids = select_experts(x0, log0, router=real_router)
        assert torch.equal(rw, tw0) and torch.equal(rids, tids0)


@_SKIP_GPU
def test_gemma4_geglu_per_expert_scale_and_k352_k704_cuda_graph() -> None:
    import torch

    torch.manual_seed(20261211)
    dev = torch.device("cuda:0")
    num_experts, hidden = 12, 512

    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={"gemma4.experts": [1, 7]},
    )

    for inter, ev_bits, act_alias in (
        (352, 6, "gelu_pytorch_tanh"),
        (704, 8, "gelu_tanh"),
    ):
        w13 = torch.randn((num_experts, 2 * inter, hidden), device=dev, dtype=torch.bfloat16) * (
            hidden**-0.5
        )
        w2 = torch.randn((num_experts, hidden, inter), device=dev, dtype=torch.bfloat16) * (
            inter**-0.5
        )
        sh_w13 = torch.randn((2 * inter, hidden), device=dev, dtype=torch.bfloat16) * (hidden**-0.5)
        sh_w2 = torch.randn((hidden, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
        pes = torch.linspace(0.45, 1.85, num_experts, device=dev, dtype=torch.bfloat16)

        spec = LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=7,
            k_group=256,
            escape_value_bits=ev_bits,
        )
        moe = BitLoomFusedMoEMethod(
            None,
            spec,
            prefix="gemma4.experts",
            super_expert_policy=policy,
            use_sinq=True,
            activation=act_alias,
        )
        moe.load_from_bf16_weights(
            w13, w2, shared_w13=sh_w13, shared_w2=sh_w2, per_expert_scale=pes
        )
        lyr = moe._default_layer
        expected_kb_w2 = (inter + 255) // 256
        assert lyr.bitloom_w2_main_plane.shape == (10, hidden, expected_kb_w2, 32)
        if ev_bits == 6:
            assert lyr.bitloom_w13_escape_values.dtype == torch.uint8
            assert lyr.bitloom_w2_escape_values.dtype == torch.uint8

        x = torch.randn((8, hidden), device=dev, dtype=torch.bfloat16)
        tw = torch.tensor([[0.6, 0.4]] * 8, device=dev, dtype=torch.float32)
        ids_mix = torch.tensor(
            [[1, 7], [7, 1], [1, 1], [7, 7], [1, 0], [2, 7], [3, 4], [8, 11]],
            device=dev,
            dtype=torch.int32,
        )

        y_geglu = moe.forward(x, tw, ids_mix)
        y_swiglu = moe.forward(x, tw, ids_mix, activation="silu")
        assert not torch.allclose(y_geglu, y_swiglu, atol=1e-3), (
            "gelu_tanh output must differ from silu"
        )

        ref_geglu = _reference_bf16_moe_forward(
            x,
            tw,
            ids_mix,
            w13,
            w2,
            shared_w13=sh_w13,
            shared_w2=sh_w2,
            activation="gelu_tanh",
            per_expert_scale=pes,
        )
        cos_all = float(
            torch.nn.functional.cosine_similarity(y_geglu.float(), ref_geglu.float(), dim=-1)
            .mean()
            .item()
        )
        assert cos_all > 0.995, f"Gemma4 GeGLU MoE cos too low ({cos_all}) at inter={inter}"

        # Verify Super-Expert-only accuracy (without quantized shared expert)
        moe_ns = BitLoomFusedMoEMethod(
            None,
            spec,
            prefix="gemma4.experts",
            super_expert_policy=policy,
            use_sinq=True,
        )
        moe_ns.load_from_bf16_weights(w13, w2)
        # Set layer.activation dynamically (simulating vLLM RoutedExperts.activation)
        moe_ns._default_layer.activation = types.SimpleNamespace(value="gelu_tanh")
        y_ns = moe_ns.apply(moe_ns._default_layer, x, tw, ids_mix, per_expert_scale=pes)
        ref_ns = _reference_bf16_moe_forward(
            x, tw, ids_mix, w13, w2, activation="gelu_tanh", per_expert_scale=pes
        )
        max_super_err = float((y_ns[:4] - ref_ns[:4]).abs().max().item())
        cos_super = float(
            torch.nn.functional.cosine_similarity(y_ns[:4].float(), ref_ns[:4].float(), dim=-1)
            .min()
            .item()
        )
        assert max_super_err <= 2e-2 and cos_super > 0.9999

        # Verify EP/padding `-1` slots with per_expert_scale
        ep_ids = torch.tensor(
            [[-1, 1], [7, -1], [-1, -1], [0, 2], [3, -1], [5, 6], [8, 9], [10, 11]],
            device=dev,
            dtype=torch.int32,
        )
        y_ep = moe_ns.apply(moe_ns._default_layer, x, tw, ep_ids, per_expert_scale=pes)
        assert torch.all(y_ep[2] == 0)

        # Verify CPU fallback parity for GeGLU + per_expert_scale + esc6/esc8
        moe_cpu = BitLoomFusedMoEMethod(
            None,
            spec,
            prefix="gemma4.experts",
            super_expert_policy=policy,
            use_sinq=True,
            activation=act_alias,
        )
        moe_cpu.load_from_bf16_weights(
            w13.cpu(),
            w2.cpu(),
            shared_w13=sh_w13.cpu(),
            shared_w2=sh_w2.cpu(),
            per_expert_scale=pes.cpu(),
        )
        y_cpu = moe_cpu.forward(x.cpu(), tw.cpu(), ids_mix.cpu())
        assert _compute_sqnr_db(y_geglu.cpu(), y_cpu) > 35.0

        # Single CUDAGraph capture & replay across 0-hit / all-Super / mixed routing
        sx = torch.randn((8, hidden), device=dev, dtype=torch.bfloat16)
        sw = tw.clone()
        sids = torch.zeros((8, 2), device=dev, dtype=torch.int32)
        _ = moe.forward(sx, sw, sids)
        torch.cuda.synchronize(dev)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sy = moe.forward(sx, sw, sids)

        for route_list, exp_hits in (
            ([[0, 2], [3, 4], [5, 6], [8, 9], [10, 11], [0, 5], [2, 8], [4, 11]], 0),
            ([[1, 7], [7, 1], [1, 1], [7, 7], [1, 7], [7, 1], [1, 7], [7, 1]], 16),
            ([[1, 0], [7, 2], [3, 1], [5, 7], [0, 4], [6, 8], [1, 7], [9, 11]], 6),
        ):
            nx = torch.randn((8, hidden), device=dev, dtype=torch.bfloat16)
            rids = torch.tensor(route_list, device=dev, dtype=torch.int32)
            moe.reset_stats()
            sx.copy_(nx)
            sids.copy_(rids)
            g.replay()
            torch.cuda.synchronize(dev)
            assert moe.get_runtime_stats()["super_slot_hits"] == exp_hits
            assert torch.equal(sy, moe.forward(nx, sw, rids))


def test_parallel_lm_head_draft_config_and_mapper_pure_cpu() -> None:
    """Verify Hook 1/2/3/5 config routing on pure CPU without importing torch or vLLM."""
    from types import SimpleNamespace

    from bitloom_vllm.linear import BitLoomEmbeddingMethod

    class _FakeVocabParallelEmbedding:
        def __init__(self) -> None:
            self.embedding_dim = 256
            self.input_size_per_partition = 256
            self.output_size_per_partition = 512

    class _FakeParallelLMHead(_FakeVocabParallelEmbedding):
        pass

    emb = _FakeVocabParallelEmbedding()
    head = _FakeParallelLMHead()

    # Default ESCAPE_INT6 config must never quantize embed_tokens or lm_head with lossy escape_int6
    base_cfg = BitLoomQuantConfig(
        BitLoomConfig(
            default_layer_spec=LayerFormatSpec(
                primitive=FormatPrimitive.ESCAPE_INT6,
                logical_bits=7,
                escape_value_bits=6,
            ),
            super_expert_policy=SuperExpertPolicy(
                enabled=True,
                super_expert_indices={"model.language_model.layers.0.experts": [1, 3]},
            ),
        ),
        skip_layers=("embed_tokens", "lm_head"),
    )
    assert base_cfg.get_quant_method(emb, "language_model.model.embed_tokens") is None
    assert base_cfg.get_quant_method(head, "language_model.lm_head") is None

    # Explicit lm_head_bitmap_bf16=True attaches lossless BitLoomEmbeddingMethod
    head_cfg = BitLoomQuantConfig.from_config(
        {
            "primitive": "escape_int6",
            "logical_bits": 7,
            "escape_value_bits": 6,
            "skip_layers": ["embed_tokens", "lm_head"],
            "lm_head_bitmap_bf16": True,
            "super_expert_policy": {
                "enabled": True,
                "super_expert_indices": {"model.language_model.layers.0.experts": [0, 2]},
            },
        }
    )
    assert head_cfg.bitloom_config.default_layer_spec.escape_value_bits == 6
    hm = head_cfg.get_quant_method(head, "language_model.lm_head")
    assert isinstance(hm, BitLoomEmbeddingMethod)

    # Canonical tail matching + apply_vllm_mapper bridges Gemma4ForConditionalGeneration prefixes
    part = ReverseMoEPartition.from_policy(
        "language_model.model.layers.0.experts",
        8,
        head_cfg.bitloom_config.super_expert_policy,
    )
    assert part.super_expert_ids == (0, 2)

    fake_mapper = SimpleNamespace(
        apply_dict=lambda d: {
            k.replace("model.language_model.", "language_model.model."): v for k, v in d.items()
        },
        apply_list=lambda xs: xs,
    )
    head_cfg.apply_vllm_mapper(fake_mapper)
    assert (
        "language_model.model.layers.0.experts"
        in head_cfg.bitloom_config.super_expert_policy.super_expert_indices
    )

    # Draft MTP quant config defaults to 0-ULP lossless bitmap_bf16 and supports bf16/none
    draft_cfg = head_cfg.make_draft_quant_config()
    assert draft_cfg is not None
    assert draft_cfg.bitloom_config.default_layer_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
    assert draft_cfg.bitloom_config.default_layer_spec.logical_bits == 16
    assert isinstance(draft_cfg.get_quant_method(head, "lm_head"), BitLoomEmbeddingMethod)
    assert head_cfg.make_draft_quant_config("bf16") is None


def test_gemma4_sandwich_norm_sinq_topology_and_classify_pure_cpu() -> None:
    """Verify Gemma 4 sandwich-norm + dual-FFN SINQ topology discovery and vision classification."""
    from pathlib import Path

    from bitloom_packer.analyzers.entropy import classify_layer_name
    from bitloom_packer.encoders.checkpoint import _discover_sinq_topology
    from bitloom_packer.safetensors_io import SafetensorEntry

    assert classify_layer_name("model.embed_vision.embedding_projection.weight") == "vision"
    assert classify_layer_name("model.audio_tower.encoder.layers.0.q_proj.weight") == "vision"

    def _entry(name: str, shape: tuple[int, ...]) -> SafetensorEntry:
        return SafetensorEntry(
            name=name,
            dtype="BF16",
            shape=shape,
            data_offsets=(0, 0),
            shard_path=Path("dummy.safetensors"),
            data_start=0,
        )

    lp = "model.language_model.layers.0"
    entries = {
        f"{lp}.input_layernorm.weight": _entry(f"{lp}.input_layernorm.weight", (256,)),
        f"{lp}.post_attention_layernorm.weight": _entry(
            f"{lp}.post_attention_layernorm.weight", (256,)
        ),
        f"{lp}.pre_feedforward_layernorm.weight": _entry(
            f"{lp}.pre_feedforward_layernorm.weight", (256,)
        ),
        f"{lp}.pre_feedforward_layernorm_2.weight": _entry(
            f"{lp}.pre_feedforward_layernorm_2.weight", (256,)
        ),
        f"{lp}.self_attn.q_proj.weight": _entry(f"{lp}.self_attn.q_proj.weight", (256, 256)),
        f"{lp}.self_attn.k_proj.weight": _entry(f"{lp}.self_attn.k_proj.weight", (128, 256)),
        f"{lp}.mlp.gate_proj.weight": _entry(f"{lp}.mlp.gate_proj.weight", (704, 256)),
        f"{lp}.mlp.up_proj.weight": _entry(f"{lp}.mlp.up_proj.weight", (704, 256)),
        f"{lp}.mlp.down_proj.weight": _entry(f"{lp}.mlp.down_proj.weight", (256, 704)),
        f"{lp}.experts.gate_up_proj": _entry(f"{lp}.experts.gate_up_proj", (8, 1408, 256)),
        f"{lp}.experts.down_proj": _entry(f"{lp}.experts.down_proj", (8, 256, 704)),
    }
    selected = {
        f"{lp}.self_attn.q_proj.weight",
        f"{lp}.self_attn.k_proj.weight",
        f"{lp}.mlp.gate_proj.weight",
        f"{lp}.mlp.up_proj.weight",
        f"{lp}.mlp.down_proj.weight",
    }
    down_to_up, norm_groups = _discover_sinq_topology(entries, selected)
    assert down_to_up[f"{lp}.mlp.down_proj.weight"] == (f"{lp}.mlp.up_proj.weight", None)
    assert f"{lp}.post_attention_layernorm.weight" not in norm_groups
    assert norm_groups[f"{lp}.pre_feedforward_layernorm.weight"] == (
        None,
        [f"{lp}.mlp.gate_proj.weight", f"{lp}.mlp.up_proj.weight"],
    )


@_SKIP_GPU
def test_tied_bitmap_bf16_embedding_0ulp_and_esc6_offline_moe_tp2(tmp_path) -> None:
    """Verify 0-ULP tied `bitmap_bf16` embedding+LMHead and offline `esc6` MoE on GPU."""
    import torch
    from bitloom_packer.encoders.moe_checkpoint import pack_moe_checkpoint
    from bitloom_vllm.linear import BitLoomEmbeddingMethod
    from bitloom_vllm.moe_weight_loader import (
        feed_offline_moe_weights,
        finalize_offline_moe_weights,
        register_offline_moe_parameters,
    )

    torch.manual_seed(42)
    vocab, hidden = 300, 352  # non-256-aligned K & padded vocab test

    class _MockShardIdx:
        org_vocab_start_index = 0
        org_vocab_end_index = vocab

    class _MockEmbed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prefix = "model.embed_tokens"
            self.embedding_dim = hidden
            self.input_size_per_partition = hidden
            self.output_size_per_partition = 320  # padded to 64
            self.shard_indices = _MockShardIdx()
            self.params_dtype = torch.bfloat16
            self.quant_method = None

        def weight_loader(self, param: torch.nn.Parameter, loaded: torch.Tensor) -> None:
            param.data[: loaded.shape[0]].copy_(loaded)
            param.data[loaded.shape[0] :].zero_()

    class _MockLMHead(_MockEmbed):
        pass

    emb = _MockEmbed()
    lm = _MockLMHead()
    emb_method = BitLoomEmbeddingMethod(None, prefix="lm_head", online_packing=True, k_group=256)
    emb.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty((320, hidden), dtype=torch.bfloat16, device="cuda")),
    )
    emb_method.create_weights(lm, hidden, [320], hidden, 320, torch.bfloat16)
    lm.quant_method = emb_method
    emb_method.tie_weights(lm, emb)
    assert isinstance(emb.quant_method, BitLoomEmbeddingMethod)

    raw_vocab = torch.randn((vocab, hidden), device="cuda", dtype=torch.bfloat16) * 0.03
    emb.weight_loader(emb.weight, raw_vocab)

    emb.quant_method.process_weights_after_loading(emb)
    lm.quant_method.process_weights_after_loading(lm)

    assert not hasattr(emb, "weight") and not hasattr(lm, "weight")
    assert emb.bitloom_sign_mant.data_ptr() == lm.bitloom_sign_mant.data_ptr()

    ids = torch.tensor([[0, 17, 299, 310], [5, 128, 255, 0]], device="cuda", dtype=torch.long)
    ref_padded = torch.zeros((320, hidden), device="cuda", dtype=torch.bfloat16)
    ref_padded[:vocab] = raw_vocab
    looked_up = emb.quant_method.embedding(emb, ids)
    assert torch.equal(
        looked_up.view(torch.int16),
        torch.nn.functional.embedding(ids, ref_padded).view(torch.int16),
    )

    # Verify CUDAGraph capture on both embedding() and apply()
    sx = torch.randn((4, hidden), device="cuda", dtype=torch.bfloat16)
    sids = torch.tensor([1, 42, 199, 299], device="cuda", dtype=torch.long)
    _ = emb.quant_method.embedding(emb, sids)
    _ = lm.quant_method.apply(lm, sx)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        se = emb.quant_method.embedding(emb, sids)
        sl = lm.quant_method.apply(lm, sx)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        se.view(torch.int16), torch.nn.functional.embedding(sids, ref_padded).view(torch.int16)
    )
    assert _compute_sqnr_db(torch.nn.functional.linear(sx, ref_padded), sl) > 45.0

    # Regression guard: online BitLoomLinearMethod sets input_dim=1, output_dim=0 for TP>1 loaders,
    # and bitmap_bf16_gemm runs lockstep on odd num_k_blocks (K=256 -> num_k_blocks=1) at M=1..3.
    bm_lin_shell = torch.nn.Module()
    bm_lin_method = BitLoomLinearMethod(
        None,
        LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16),
        prefix="draft_model.layers.0.self_attn.o_proj",
        online_packing=True,
    )
    bm_lin_method.create_weights(bm_lin_shell, 256, [128], 512, 128, torch.bfloat16)
    assert bm_lin_shell.weight.input_dim == 1 and bm_lin_shell.weight.output_dim == 0
    bm_lin_shell.to("cuda")
    bm_lin_shell.weight.data.copy_(
        torch.randn((128, 256), device="cuda", dtype=torch.bfloat16) * 0.03
    )
    w_odd_ref = bm_lin_shell.weight.data.clone()
    bm_lin_method.process_weights_after_loading(bm_lin_shell)
    for m_dec in (1, 2, 3):
        x_dec = torch.randn((m_dec, 256), device="cuda", dtype=torch.bfloat16)
        y_dec = bm_lin_method.apply(bm_lin_shell, x_dec)
        assert _compute_sqnr_db(torch.nn.functional.linear(x_dec, w_odd_ref), y_dec) > 45.0

    # Verify offline `esc6` (`escape_value_bits=6`) MoE packing + TP=2 unaligned w2 (inter=352) load
    e_cnt, inter_full = 6, 704
    w13 = torch.randn((e_cnt, 2 * inter_full, hidden), device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((e_cnt, hidden, inter_full), device="cuda", dtype=torch.bfloat16) * 0.05
    pol = SuperExpertPolicy(
        enabled=True,
        super_expert_indices={"model.language_model.layers.0.experts": [1, 4]},
    )
    out_dir = tmp_path / "esc6_moe_ckpt"
    pack_moe_checkpoint(
        {"model.language_model.layers.0.experts": {"w13": w13, "w2": w2}},
        out_dir,
        super_expert_policy=pol,
        logical_bits=7,
        escape_value_bits=6,
    )
    from safetensors.torch import load_file

    st = load_file(str(out_dir / "model.bitloom.safetensors"), device="cuda")
    assert st["model.language_model.layers.0.experts.w13_escape_values"].dtype == torch.uint8

    x_moe = torch.randn((5, hidden), device="cuda", dtype=torch.bfloat16)
    tw = torch.softmax(torch.randn((5, 2), device="cuda", dtype=torch.float32), dim=-1)
    tids = torch.tensor([[0, 1], [2, 4], [3, 5], [1, 4], [0, 2]], device="cuda", dtype=torch.int32)

    spec6 = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, escape_value_bits=6
    )
    tp_sum = torch.zeros((5, hidden), device="cuda", dtype=torch.bfloat16)
    for rank in (0, 1):
        shell = torch.nn.Module()
        shell.tp_size = 2
        shell.tp_rank = rank
        shell.to("cuda")
        register_offline_moe_parameters(
            shell,
            prefix="language_model.model.layers.0.experts",
            num_experts=e_cnt,
            hidden_size=hidden,
            intermediate_size_per_partition=inter_full // 2,
            k_group=256,
            logical_bits=7,
            super_expert_policy=pol,
            backbone_primitive=FormatPrimitive.ESCAPE_INT6,
            extra_weight_attrs={"global_num_experts": e_cnt},
        )
        # Move placeholder params to cuda so weight_loader targets cuda
        shell.to("cuda")
        stripped_st = {
            k.removeprefix("model.language_model.layers.0.experts."): v for k, v in st.items()
        }
        loaded = feed_offline_moe_weights(shell, stripped_st, prefix="")
        assert "w13_escape_values" in loaded and "super_w13" in loaded
        finalize_offline_moe_weights(shell)
        assert shell.bitloom_w13_escape_values.dtype == torch.uint8
        assert shell.bitloom_w2_escape_values.dtype == torch.uint8
        m_rank = BitLoomFusedMoEMethod(
            None, spec6, prefix="language_model.model.layers.0.experts", activation="gelu_tanh"
        )
        m_rank.partition = shell.bitloom_partition
        tp_sum = tp_sum + m_rank.apply(shell, x_moe, tw, tids)

    ref_m = BitLoomFusedMoEMethod(
        None,
        spec6,
        prefix="model.language_model.layers.0.experts",
        super_expert_policy=pol,
        activation="gelu_tanh",
    )
    ref_m.load_from_bf16_weights(w13, w2, activation="gelu_tanh")
    y_ref = ref_m.forward(x_moe, tw, tids)
    assert _compute_sqnr_db(y_ref, tp_sum) > 38.0


def test_moe_chunk_size_resolution_pure_cpu() -> None:
    """Verify `BITLOOM_MOE_CHUNK_SIZE` parsing and default threshold without requiring PyTorch."""
    import os
    from unittest import mock

    from bitloom_vllm.moe import DEFAULT_MOE_CHUNK_SIZE, _resolve_moe_chunk_size

    assert DEFAULT_MOE_CHUNK_SIZE == 512
    assert _resolve_moe_chunk_size(256) == 256
    assert _resolve_moe_chunk_size(0) == 0

    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("BITLOOM_MOE_CHUNK_SIZE", None)
        assert _resolve_moe_chunk_size() == DEFAULT_MOE_CHUNK_SIZE

    with mock.patch.dict(os.environ, {"BITLOOM_MOE_CHUNK_SIZE": "256"}):
        assert _resolve_moe_chunk_size() == 256
        assert _resolve_moe_chunk_size(128) == 128

    with mock.patch.dict(os.environ, {"BITLOOM_MOE_CHUNK_SIZE": "0"}):
        assert _resolve_moe_chunk_size() == 0

    with mock.patch.dict(os.environ, {"BITLOOM_MOE_CHUNK_SIZE": "not_an_int"}):
        assert _resolve_moe_chunk_size() == DEFAULT_MOE_CHUNK_SIZE


@_SKIP_GPU
def test_reverse_moe_large_m_chunked_bit_parity_and_peak_memory() -> None:
    """Chunked large-M MoE forward matches un-chunked bit-for-bit, cuts VRAM, stays Graph-safe."""
    import gc

    import torch

    torch.manual_seed(2026)
    device = torch.device("cuda:0")
    e_cnt, hidden, inter, top_k = 8, 512, 256, 4

    w13 = torch.randn((e_cnt, 2 * inter, hidden), device=device, dtype=torch.bfloat16) * 0.03
    w2 = torch.randn((e_cnt, hidden, inter), device=device, dtype=torch.bfloat16) * 0.03
    shared_w13 = torch.randn((2 * inter, hidden), device=device, dtype=torch.bfloat16) * 0.03
    shared_w2 = torch.randn((hidden, inter), device=device, dtype=torch.bfloat16) * 0.03
    per_expert_scale = torch.linspace(0.8, 1.3, e_cnt, device=device, dtype=torch.float32)

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6,
        logical_bits=7,
        k_group=256,
        escape_value_bits=6,
    )
    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=2,
        super_expert_indices={"layers.0.experts": (1, 5)},
    )
    moe = BitLoomFusedMoEMethod(
        None,
        spec,
        prefix="layers.0.experts",
        super_expert_policy=policy,
        activation="gelu_tanh",
    )
    moe.load_from_bf16_weights(
        w13,
        w2,
        shared_w13=shared_w13,
        shared_w2=shared_w2,
        per_expert_scale=per_expert_scale,
    )

    m_large = 1024
    x = torch.randn((m_large, hidden), device=device, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, e_cnt, (m_large, top_k), device=device, dtype=torch.long)
    topk_w = torch.softmax(
        torch.randn((m_large, top_k), device=device, dtype=torch.float32), dim=-1
    )

    with torch.inference_mode():
        # 1. Un-chunked reference (`moe_chunk_size=0`)
        moe.moe_chunk_size = 0
        moe.reset_stats()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before_unchunked = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        y_unchunked = moe.forward(x, topk_w, topk_ids)
        torch.cuda.synchronize()
        peak_unchunked = torch.cuda.max_memory_allocated(device) - before_unchunked
        stats_unchunked = moe.get_runtime_stats()
        assert stats_unchunked["forward_calls"] == 1
        assert stats_unchunked["backbone_kernel_calls"] == 2
        assert stats_unchunked["super_kernel_calls"] == 2

        # 2. Chunked (`moe_chunk_size=256` -> 4 chunks)
        moe.moe_chunk_size = 256
        moe.reset_stats()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before_chunked = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        y_chunked = moe.forward(x, topk_w, topk_ids)
        torch.cuda.synchronize()
        peak_chunked = torch.cuda.max_memory_allocated(device) - before_chunked
        stats_chunked = moe.get_runtime_stats()

        assert torch.equal(y_chunked, y_unchunked), "Chunked MoE output diverged from un-chunked"
        assert stats_chunked["forward_calls"] == 1
        assert stats_chunked["backbone_kernel_calls"] == 8
        assert stats_chunked["super_kernel_calls"] == 8
        assert stats_chunked["super_slot_hits"] == stats_unchunked["super_slot_hits"]
        assert peak_chunked < peak_unchunked * 0.5, (
            f"Expected >50% transient peak reduction: "
            f"chunked={peak_chunked} vs unchunked={peak_unchunked}"
        )

        # 3. Small-M fast path (`M=16 <= default 512`) inside CUDAGraph
        moe.moe_chunk_size = None
        x_s = torch.randn((16, hidden), device=device, dtype=torch.bfloat16)
        ids_s = torch.randint(0, e_cnt, (16, top_k), device=device, dtype=torch.long)
        w_s = torch.softmax(torch.randn((16, top_k), device=device, dtype=torch.float32), dim=-1)
        moe.reset_stats()
        ref_s = moe.forward(x_s, w_s, ids_s)
        assert moe.stats["backbone_kernel_calls"] == 2
        assert moe.stats["super_kernel_calls"] == 2

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = moe.forward(x_s, w_s, ids_s)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, ref_s)


def test_should_skip_layer_expands_packed_modules_mapping_pure_cpu() -> None:
    cfg = BitLoomQuantConfig(
        skip_layers=(
            "model.language_model.layers.1.ple.key_proj",
            "model.language_model.layers.1.ple.value_proj",
            "router",
        )
    )
    cfg.packed_modules_mapping = {
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    }
    assert cfg.should_skip_layer("model.layers.1.ple.kv_proj") is True
    assert cfg.should_skip_layer("model.language_model.layers.1.ple.kv_proj") is True
    assert cfg.should_skip_layer("model.layers.0.linear_attn.in_proj_qkvz") is False
    assert cfg.should_skip_layer("model.layers.2.ple.kv_proj") is False
    assert cfg.should_skip_layer("model.layers.0.mlp.router") is True


if __name__ == "__main__":
    test_dispatcher_enforces_wxa16_and_gate1_fallback()
    test_vllm_plugin_plan_and_super_expert_stripping()
    test_vllm_compat_isolation_and_zero_eager_torch_import()
    test_mock_vllm_registration_idempotent_and_abi_check()
    test_quant_config_wxa16_contract_and_layer_dispatch()
    test_reverse_moe_partition_and_pure_python_route_split()
    test_moe_activation_and_config_forwarding_pure_cpu()
    test_moe_chunk_size_resolution_pure_cpu()
    if _HAS_CUDA_SM80:
        test_bitloom_linear_prepacked_online_bitmap_and_cpu_fallback()
        test_bitloom_linear_cuda_graph_and_multi_gpu()
        test_reverse_moe_gpu_parity_and_super_expert_zero_error()
        test_replace_linear_modules_with_bitloom_end_to_end_gpu()
        test_vllm_v1_offline_weight_loader_and_tp2_sharding_parity()
        test_reverse_moe_cuda_graph_3_routes_and_shared_experts()
        test_reverse_moe_dual_gpu_and_vllm_v1_router_delegation()
        test_gemma4_geglu_per_expert_scale_and_k352_k704_cuda_graph()
        test_reverse_moe_large_m_chunked_bit_parity_and_peak_memory()
        print("ALL CPU + CUDA SM86 PLUGIN & REVERSE MOE TESTS PASSED!")
    else:
        print("ALL CPU PLUGIN TESTS PASSED (CUDA SM>=80 not available).")
