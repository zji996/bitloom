"""End-to-end CPU & GPU integration tests for Format v3 (`format_version="0.3"`, `lut5_sel`).

Pure-Python/NumPy tests (config round-trip, synthetic `pack_gold_checkpoint` Format `"0.3"`,
zero-unpack TP/EP slicing, Open-Core-guarded source checks, file-size modularity checks, and
backward compatibility with `"0.1"`/`"0.2"`) always run in `./scripts/verify.sh`.

GPU tests (full `pack-gold --format-version 0.3` -> `BitLoomLinearMethod` TP=1/TP=2 BF16+A-FP8
& `BitLoomFusedMoEMethod` TP=1/TP=2/EP=2 + `ep_balance_v1` + Super Experts + `torch.compile`
+ `torch.cuda.CUDAGraph` route-mutated replay) run whenever PyTorch + SM>=80 CUDA GPU exist.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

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
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    LUT5_CODEBOOK_SHA256,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    VALID_LUT5_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.lut5_sel import (  # noqa: E402
    csrc_lut5_sel_dir,
    pack_lut5_sel_numpy,
    slice_lut5_sel_experts_numpy,
    slice_lut5_sel_k_numpy,
    slice_lut5_sel_n_numpy,
    unpack_lut5_sel_f32_numpy,
)
from bitloom_packer.cli import build_parser, validate_cli_args  # noqa: E402
from bitloom_packer.encoders.lut5_sel_ckpt import quantize_lut5_sel_numpy  # noqa: E402
from bitloom_packer.encoders.moe_checkpoint import pack_gold_checkpoint  # noqa: E402
from bitloom_packer.safetensors_io import (  # noqa: E402
    iter_safetensors_entries,
    write_safetensors_file,
)
from bitloom_vllm.config import BitLoomQuantConfig  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # noqa: PLC0415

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


def _build_synthetic_hybrid_checkpoint(
    src_dir: Path,
    *,
    seed: int = 130,
    hidden: int = 128,
    inter_dense: int = 128,
    num_experts: int = 6,
    inter_moe: int = 128,
    vocab: int = 64,
) -> dict[str, np.ndarray]:
    """Create a synthetic hybrid Dense + MoE BF16 checkpoint on disk."""
    rng = np.random.default_rng(seed)
    src_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.05).astype(
            np.float32
        ),
        "model.layers.0.input_layernorm.weight": (
            np.ones((hidden,), dtype=np.float32)
            + rng.normal(0.0, 0.02, size=(hidden,)).astype(np.float32)
        ),
        "model.layers.0.self_attn.q_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": (
            rng.standard_normal((hidden // 2, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": (
            rng.standard_normal((hidden // 2, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": (
            rng.standard_normal((inter_dense, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": (
            rng.standard_normal((inter_dense, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": (
            rng.standard_normal((hidden, inter_dense)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.router.weight": (
            rng.standard_normal((num_experts, hidden)) * 0.03
        ).astype(np.float32),
    }

    w13 = (rng.standard_normal((num_experts, 2 * inter_moe, hidden)) * 0.04).astype(np.float32)
    w2 = (rng.standard_normal((num_experts, hidden, inter_moe)) * 0.04).astype(np.float32)
    # Inject strong outlier columns into experts 1 and 4 so Super Expert detector picks them.
    if num_experts > 1:
        w2[1, :4, 0] = 3.5
    if num_experts > 4:
        w2[4, :4, 1] = -3.2
    arrays["model.layers.0.mlp.experts.gate_up_proj"] = w13
    arrays["model.layers.0.mlp.experts.down_proj"] = w2

    bf16_keys = set(arrays.keys())
    write_safetensors_file(src_dir / "model.safetensors", arrays, bf16_keys=bf16_keys)
    hf_cfg = {
        "model_type": "gemma4_text",
        "hidden_size": hidden,
        "intermediate_size": inter_dense,
        "moe_intermediate_size": inter_moe,
        "num_experts": num_experts,
        "vocab_size": vocab,
    }
    (src_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")
    return arrays


# ---------------------------------------------------------------------------
# 1. Pure-CPU Schema, Config, Packer, Slicing & Modularity Tests
# ---------------------------------------------------------------------------


def test_format_v3_schema_and_backward_compat() -> None:
    assert FORMAT_VERSION == "0.1"
    assert FORMAT_VERSION_V2 == "0.2"
    assert FORMAT_VERSION_V3 == "0.3"
    assert SUPPORTED_FORMAT_VERSIONS == ("0.1", "0.2", "0.3")
    assert VALID_LUT5_K_GROUPS == (32, 64)
    assert TENSOR_SUFFIX_LUT5_MAG == "q_mag"
    assert TENSOR_SUFFIX_LUT5_SIGN == "q_sign"
    assert TENSOR_SUFFIX_LUT5_SEL == "q_sel"
    assert TENSOR_SUFFIX_LUT5_ROW_SCALE == "row_scale"
    assert len(LUT5_CODEBOOK_SHA256) == 64

    # LUT5_SEL validates k_group in (32, 64) and forbids Hadamard.
    spec_32 = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        scale_granularity=ScaleGranularity.GROUP_32,
        k_group=32,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    spec_64 = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        scale_granularity=ScaleGranularity.GROUP_64,
        k_group=64,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    with pytest.raises(ValueError, match="k_group"):
        LayerFormatSpec(primitive=FormatPrimitive.LUT5_SEL, logical_bits=5, k_group=256)
    with pytest.raises(ValueError, match="Hadamard"):
        LayerFormatSpec(
            primitive=FormatPrimitive.LUT5_SEL, logical_bits=5, k_group=32, use_hadamard=True
        )
    # Existing escape_int6 still strictly enforces (128, 256).
    with pytest.raises(ValueError, match="k_group"):
        LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, k_group=64)

    cfg_v3 = BitLoomConfig(
        format_version=FORMAT_VERSION_V3,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=spec_32,
        layer_overrides={
            "model.layers.0.mlp.experts": spec_64,
            "model.embed_tokens": LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                k_group=256,
                sinq_absorbed=False,
            ),
        },
        super_expert_policy=SuperExpertPolicy(
            enabled=True,
            max_super_experts_per_layer=4,
            super_expert_indices={"model.layers.0.mlp.experts": [1, 4]},
        ),
        metadata={"gold_version": "3.0", "lut5_codebook_sha256": LUT5_CODEBOOK_SHA256},
    )
    reloaded = BitLoomConfig.from_json(cfg_v3.to_json())
    assert reloaded == cfg_v3
    reloaded.ensure_version(FORMAT_VERSION_V3)

    # Concise HF config.json round-trip into BitLoomQuantConfig.
    qcfg_full = BitLoomQuantConfig.from_config(cfg_v3.to_dict())
    assert qcfg_full.bitloom_config.format_version == FORMAT_VERSION_V3
    assert qcfg_full.k_group == 32
    qcfg_concise = BitLoomQuantConfig.from_config(
        {
            "quant_method": "bitloom",
            "format_version": "0.3",
            "online_packing": False,
            "lm_head_bitmap_bf16": True,
        }
    )
    assert qcfg_concise.bitloom_config.default_layer_spec.primitive is FormatPrimitive.LUT5_SEL
    assert qcfg_concise.k_group == 32
    # Draft config safely uses k_group=256 for bitmap_bf16 even when main default is k_group=32.
    draft_cfg = qcfg_concise.make_draft_quant_config("bitmap_bf16")
    assert draft_cfg is not None
    assert draft_cfg.k_group == 256

    # Dispatcher resolves LUT5_SEL cleanly on CPU/SM86.
    dec = select_backend(spec_32, activation=ActivationDtype.BF16, sm=86, allow_unimplemented=True)
    assert dec.backend.name in ("bitloom_lut5_sel_wxa16", "bitloom_reference_cpu")

    # Format "0.2" backward compatibility intact.
    cfg_v2 = BitLoomConfig(
        format_version=FORMAT_VERSION_V2,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=7,
            escape_value_bits=6,
            k_group=256,
        ),
    )
    assert BitLoomConfig.from_json(cfg_v2.to_json()) == cfg_v2


def test_cli_pack_gold_format_v3_args(tmp_path: Path) -> None:
    parser = build_parser()
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    args_v3 = parser.parse_args(
        [
            "pack-gold",
            str(src),
            "--output-dir",
            str(dst),
            "--format-version",
            "0.3",
            "--lut5-dense-group-size",
            "32",
            "--lut5-moe-group-size",
            "64",
        ]
    )
    validate_cli_args(args_v3)
    assert args_v3.format_version == "0.3"
    assert args_v3.lut5_dense_group_size == 32
    assert args_v3.lut5_moe_group_size == 64

    args_bad_v2 = parser.parse_args(
        [
            "pack-gold",
            str(src),
            "--output-dir",
            str(dst),
            "--format-version",
            "0.2",
            "--k-group",
            "64",
        ]
    )
    with pytest.raises(ValueError, match="k-group"):
        validate_cli_args(args_bad_v2)


def test_pack_gold_format_v3_cpu_synthetic_and_zero_pad(tmp_path: Path) -> None:
    src_dir = tmp_path / "hf_src"
    out_dir = tmp_path / "bitloom_v3"
    # Use inter_moe=704 to prove ZERO K=704 pad waste (704 = 11 * 64)!
    orig_arrays = _build_synthetic_hybrid_checkpoint(
        src_dir,
        hidden=128,
        inter_dense=128,
        num_experts=6,
        inter_moe=704,
        vocab=64,
    )

    manifest = pack_gold_checkpoint(
        src_dir,
        out_dir,
        format_version=FORMAT_VERSION_V3,
        max_super_experts=2,
        device="cpu",
    )
    assert manifest["format_version"] == "0.3"
    assert manifest["gold_version"] == "3.0"
    assert manifest["use_sinq"] is False
    assert manifest["lut5_codebook_sha256"] == LUT5_CODEBOOK_SHA256
    assert manifest["summary"]["packed_moe_layers"] == 1
    assert manifest["summary"]["packed_dense_layers"] == 7
    assert manifest["summary"]["packed_bitmap_embed_layers"] == 1
    assert manifest["summary"]["gpu_resident_bytes"] > 0
    assert manifest["summary"]["lossy_bpw"] > 4.8
    assert manifest["summary"]["lossy_bpw"] < 5.5
    assert manifest["summary"]["dense_weighted_sqnr_db"] > 24.0
    assert manifest["summary"]["moe_w2_weighted_sqnr_db"] > 23.0

    # Verify bitloom_config.json & config.json
    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    assert bl_cfg.format_version == "0.3"
    assert bl_cfg.default_layer_spec.primitive is FormatPrimitive.LUT5_SEL
    assert bl_cfg.default_layer_spec.k_group == 32
    assert bl_cfg.metadata["gold_version"] == "3.0"
    assert bl_cfg.metadata["lut5_codebook_sha256"] == LUT5_CODEBOOK_SHA256
    assert bl_cfg.spec_for_layer("model.layers.0.mlp.experts").k_group == 64
    assert bl_cfg.spec_for_layer("model.embed_tokens").primitive is FormatPrimitive.BITMAP_BF16_FP8
    assert bl_cfg.super_expert_policy.enabled is True
    assert bl_cfg.super_expert_policy.super_expert_indices["model.layers.0.mlp.experts"] == [1, 4]

    hf_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert hf_cfg["quantization_config"]["format_version"] == "0.3"
    assert hf_cfg["quantization_config"]["primitive"] == "lut5_sel"

    # Verify safetensors layout: ZERO input_scale, ZERO K=704 pad waste, exact RMSNorm passthrough!
    entries = {e.name: e for e in iter_safetensors_entries(out_dir)}
    assert not any("input_scale" in k for k in entries)
    # Dense g=32: q_sel has shape [num_n16, num_k64, 8, 2]
    assert entries["model.layers.0.self_attn.q_proj.q_mag"].dtype == "U32"
    assert entries["model.layers.0.self_attn.q_proj.q_mag"].shape == (8, 2, 32, 4)
    assert entries["model.layers.0.self_attn.q_proj.q_sign"].shape == (8, 2, 32)
    assert entries["model.layers.0.self_attn.q_proj.q_sel"].shape == (8, 2, 8, 2)
    assert entries["model.layers.0.self_attn.q_proj.row_scale"].shape == (128,)
    # MoE g=64 with I=704 -> w2 num_k64 == 11 (exact 704 / 64, ZERO pad waste!)
    assert entries["model.layers.0.mlp.experts.w2_q_mag"].shape == (4, 8, 11, 32, 4)
    assert entries["model.layers.0.mlp.experts.w2_q_sel"].shape == (4, 8, 11, 8)
    assert entries["model.layers.0.mlp.experts.super_w2"].shape == (2, 128, 704)
    assert entries["model.layers.0.mlp.experts.super_w2"].dtype == "BF16"
    # RMSNorm & router preserved unmodified
    assert "model.layers.0.input_layernorm.weight" in entries
    assert "model.layers.0.mlp.router.weight" in entries
    assert entries["model.layers.0.input_layernorm.weight"].shape == (
        orig_arrays["model.layers.0.input_layernorm.weight"].shape
    )


def test_lut5_zero_unpack_n_k_and_ep_slicing_parity() -> None:
    rng = np.random.default_rng(7)
    # 2D Dense g=32: N=128, K=256
    w2d = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    mag, sgn, sel, rs, _ = quantize_lut5_sel_numpy(w2d, group_size=32)
    pk = pack_lut5_sel_numpy(mag, sgn, sel, rs, group_size=32)
    full_f32 = unpack_lut5_sel_f32_numpy(pk, apply_row_scale=True)

    # N-slice (N16 aligned)
    pk_n0 = slice_lut5_sel_n_numpy(pk, 0, 64)
    pk_n1 = slice_lut5_sel_n_numpy(pk, 64, 128)
    np.testing.assert_array_equal(
        np.concatenate(
            [unpack_lut5_sel_f32_numpy(pk_n0), unpack_lut5_sel_f32_numpy(pk_n1)], axis=0
        ),
        full_f32,
    )

    # K-slice (K64 aligned zero-unpack)
    pk_k0 = slice_lut5_sel_k_numpy(pk, 0, 128)
    pk_k1 = slice_lut5_sel_k_numpy(pk, 128, 256)
    np.testing.assert_array_equal(
        np.concatenate(
            [unpack_lut5_sel_f32_numpy(pk_k0), unpack_lut5_sel_f32_numpy(pk_k1)], axis=1
        ),
        full_f32,
    )

    # 3D MoE g=64 with K=704 -> TP=2 split at 352 (K32 0-ULP g=64->g=32 exact parity!)
    w3d = (rng.standard_normal((4, 64, 704)) * 0.05).astype(np.float32)
    mags, sgns, sels, rss = [], [], [], []
    for e in range(4):
        m, s, u, r, _ = quantize_lut5_sel_numpy(w3d[e], group_size=64)
        mags.append(m)
        sgns.append(s)
        sels.append(u)
        rss.append(r)
    pk3 = pack_lut5_sel_numpy(
        np.stack(mags), np.stack(sgns), np.stack(sels), np.stack(rss), group_size=64
    )
    full3_f32 = unpack_lut5_sel_f32_numpy(pk3, apply_row_scale=True)

    # EP slice (dim 0)
    ep0 = slice_lut5_sel_experts_numpy(pk3, 0, 2)
    ep1 = slice_lut5_sel_experts_numpy(pk3, 2, 4)
    np.testing.assert_array_equal(
        np.concatenate([unpack_lut5_sel_f32_numpy(ep0), unpack_lut5_sel_f32_numpy(ep1)], axis=0),
        full3_f32,
    )

    # K=704 TP=2 split [0:352] and [352:704] -> 0-ULP BIT-EXACT!
    tp0 = slice_lut5_sel_k_numpy(pk3, 0, 352)
    tp1 = slice_lut5_sel_k_numpy(pk3, 352, 704)
    assert tp0.group_size == 64 or tp0.group_size == 32
    assert tp1.group_size == 32
    np.testing.assert_array_equal(
        np.concatenate([unpack_lut5_sel_f32_numpy(tp0), unpack_lut5_sel_f32_numpy(tp1)], axis=2),
        full3_f32,
    )


def test_packages_modularity_and_open_core_csrc_guard() -> None:
    """Every Python file in `packages/` stays < 1,450 lines; csrc checks guard Open-Core."""
    for py_file in sorted((_REPO_ROOT / "packages").glob("*/src/**/*.py")):
        lines = len(py_file.read_text(encoding="utf-8").splitlines())
        assert lines < 1450, f"{py_file.relative_to(_REPO_ROOT)} has {lines} lines (limit < 1450)"

    src_dir = csrc_lut5_sel_dir()
    if not src_dir.is_dir():
        pytest.skip("packages/kernels/csrc/lut5_sel absent in Open-Core export")
    assert (src_dir / "bindings.cpp").is_file()
    assert (src_dir / "lut5_sel_cuda.cu").is_file()


# ---------------------------------------------------------------------------
# 2. GPU End-to-End Integration Tests (Linear TP=1/2, MoE TP/EP, Compile, Graph)
# ---------------------------------------------------------------------------


def _load_safetensors_pt(ckpt_dir: Path) -> dict[str, object]:
    from safetensors import safe_open  # noqa: PLC0415

    tensors: dict[str, object] = {}
    for st_path in sorted(ckpt_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    return tensors


@_SKIP_GPU
def test_gpu_format_v3_linear_tp1_tp2_bf16_afp8_compile_and_cudagraph(tmp_path: Path) -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.capability import clear_capability_cache  # noqa: PLC0415
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415

    src_dir = tmp_path / "src_lin"
    out_dir = tmp_path / "v3_lin"
    _build_synthetic_hybrid_checkpoint(
        src_dir, hidden=256, inter_dense=256, num_experts=4, inter_moe=128, vocab=64
    )
    pack_gold_checkpoint(src_dir, out_dir, format_version=FORMAT_VERSION_V3, device="cuda:0")
    st = _load_safetensors_pt(out_dir)

    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    qcfg = BitLoomQuantConfig(bl_cfg, online_packing=False)
    spec = bl_cfg.default_layer_spec
    device = torch.device("cuda:0")

    # 1) TP=1 ColumnParallel offline load + BF16/A-FP8 parity + 3D input + bias
    class _FakeColumnParallelLinear(torch.nn.Module):
        def __init__(self, tp_size: int = 1, tp_rank: int = 0) -> None:
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank

    method_col = BitLoomLinearMethod(
        qcfg, spec, prefix="model.layers.0.self_attn.q_proj", online_packing=False, k_group=32
    )
    with torch.device(device):
        lyr1 = _FakeColumnParallelLinear()
        method_col.create_weights(lyr1, 256, [256], 256, 256, torch.bfloat16)
    for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
        p = getattr(lyr1, suf)
        p.weight_loader(p, st[f"model.layers.0.self_attn.q_proj.{suf}"])
    method_col.process_weights_after_loading(lyr1)
    assert lyr1.bitloom_execution_mode == "lut5_sel_fused"
    w_ref = method_col.dequantize_weight(lyr1).to(torch.float32)

    torch.manual_seed(0)
    bias = torch.randn((256,), dtype=torch.bfloat16, device=device) * 0.1
    for m_val in (1, 8, 24, 64, 128):
        x = torch.randn((m_val, 256), dtype=torch.bfloat16, device=device)
        y = method_col.apply(lyr1, x, bias=bias)
        y_ref = F.linear(x.float(), w_ref, bias.float()).to(torch.bfloat16)
        torch.testing.assert_close(y, y_ref, atol=2.5e-2, rtol=2.5e-2)

    # 3D activation shape [B, S, K]
    x3 = torch.randn((2, 7, 256), dtype=torch.bfloat16, device=device)
    y3 = method_col.apply(lyr1, x3, bias=bias)
    assert y3.shape == (2, 7, 256)
    torch.testing.assert_close(
        y3, F.linear(x3.float(), w_ref, bias.float()).to(torch.bfloat16), atol=2.5e-2, rtol=2.5e-2
    )

    # A-FP8 dispatch check (simulate SM120 capability probe returning prefill_mode="fp8", min_m=48)
    from bitloom_kernels.capability import DeviceCapability  # noqa: PLC0415

    sm120_cap = DeviceCapability(
        compute_capability=(12, 0),
        supports_fp8_tc=True,
        t_bf16_ms=1.0,
        t_fp8_ms=0.25,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )
    with mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=sm120_cap):
        clear_capability_cache()
        x_afp8 = torch.randn((64, 256), dtype=torch.bfloat16, device=device)
        y_afp8 = method_col.apply(lyr1, x_afp8)
        assert lyr1._bitloom_afp8_min_m == 48
        y_afp8_ref = F.linear(x_afp8.float(), w_ref).to(torch.bfloat16)
        cos = F.cosine_similarity(y_afp8.float().flatten(), y_afp8_ref.float().flatten(), dim=0)
        assert float(cos.item()) > 0.998
    clear_capability_cache()

    # 2) TP=2 MergedColumnParallel (`gate_up_proj`) + TP=2 RowParallel (`down_proj`)
    class _FakeMergedColumnParallelLinear(torch.nn.Module):
        def __init__(self, tp_size: int, tp_rank: int) -> None:
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.output_sizes = [256, 256]

    class _FakeRowParallelLinear(torch.nn.Module):
        def __init__(self, tp_size: int, tp_rank: int) -> None:
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.input_size_per_partition = 256 // tp_size
            self.input_size = 256

    method_gu = BitLoomLinearMethod(
        qcfg, spec, prefix="model.layers.0.mlp.gate_up_proj", online_packing=False, k_group=32
    )
    method_dn = BitLoomLinearMethod(
        qcfg, spec, prefix="model.layers.0.mlp.down_proj", online_packing=False, k_group=32
    )

    # Load TP=1 reference for gate, up, down
    with torch.device(device):
        gu_tp1 = _FakeMergedColumnParallelLinear(1, 0)
        dn_tp1 = _FakeRowParallelLinear(1, 0)
        method_gu.create_weights(gu_tp1, 256, [256, 256], 256, 512, torch.bfloat16)
        method_dn.create_weights(dn_tp1, 256, [256], 256, 256, torch.bfloat16)
    for sid, stem in ((0, "gate_proj"), (1, "up_proj")):
        for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
            p = getattr(gu_tp1, suf)
            p.weight_loader(p, st[f"model.layers.0.mlp.{stem}.{suf}"], sid)
    for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
        p = getattr(dn_tp1, suf)
        p.weight_loader(p, st[f"model.layers.0.mlp.down_proj.{suf}"])
    method_gu.process_weights_after_loading(gu_tp1)
    method_dn.process_weights_after_loading(dn_tp1)

    # Load TP=2 rank 0 and rank 1
    x_mlp = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    g1, u1 = method_gu.apply(gu_tp1, x_mlp).chunk(2, dim=-1)
    y_tp1 = method_dn.apply(dn_tp1, F.silu(g1) * u1)

    tp2_partials = []
    for rank in (0, 1):
        with torch.device(device):
            gu_r = _FakeMergedColumnParallelLinear(2, rank)
            dn_r = _FakeRowParallelLinear(2, rank)
            method_gu.create_weights(gu_r, 256, [128, 128], 256, 512, torch.bfloat16)
            method_dn.create_weights(dn_r, 128, [256], 256, 256, torch.bfloat16)
        for sid, stem in ((0, "gate_proj"), (1, "up_proj")):
            for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
                p = getattr(gu_r, suf)
                p.weight_loader(p, st[f"model.layers.0.mlp.{stem}.{suf}"], sid)
        for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
            p = getattr(dn_r, suf)
            p.weight_loader(p, st[f"model.layers.0.mlp.down_proj.{suf}"])
        method_gu.process_weights_after_loading(gu_r)
        method_dn.process_weights_after_loading(dn_r)
        gr, ur = method_gu.apply(gu_r, x_mlp).chunk(2, dim=-1)
        tp2_partials.append(method_dn.apply(dn_r, F.silu(gr) * ur))

    y_tp2 = (tp2_partials[0].float() + tp2_partials[1].float()).to(torch.bfloat16)
    torch.testing.assert_close(y_tp2, y_tp1, atol=3e-2, rtol=3e-2)

    # 3) torch.compile(fullgraph=True) + CUDA Graph replay
    def _fn(inp: torch.Tensor) -> torch.Tensor:
        return method_col.apply(lyr1, inp)

    compiled = torch.compile(_fn, fullgraph=True)
    x_cg = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    y_eager = _fn(x_cg)
    y_comp = compiled(x_cg)
    torch.testing.assert_close(y_comp, y_eager, atol=0.0, rtol=0.0)

    static_x = x_cg.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = _fn(static_x)
    x_new = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    static_x.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_y, _fn(x_new), atol=0.0, rtol=0.0)


@_SKIP_GPU
def test_gpu_format_v3_moe_tp1_tp2_ep2_balance_compile_and_cudagraph(tmp_path: Path) -> None:
    import torch  # noqa: PLC0415
    from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: PLC0415

    src_dir = tmp_path / "src_moe"
    out_dir = tmp_path / "v3_moe"
    # Use inter_moe=704 to test BOTH zero K=704 pad waste AND TP=2 I=704->352 0-ULP slicing!
    _build_synthetic_hybrid_checkpoint(
        src_dir,
        hidden=128,
        inter_dense=128,
        num_experts=6,
        inter_moe=704,
        vocab=64,
    )
    pack_gold_checkpoint(
        src_dir,
        out_dir,
        format_version=FORMAT_VERSION_V3,
        max_super_experts=2,
        device="cuda:0",
    )
    st = _load_safetensors_pt(out_dir)

    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    qcfg = BitLoomQuantConfig(bl_cfg, online_packing=False)
    moe_prefix = "model.layers.0.mlp.experts"
    moe_spec = bl_cfg.spec_for_layer(moe_prefix)
    assert moe_spec.primitive is FormatPrimitive.LUT5_SEL
    assert moe_spec.k_group == 64
    device = torch.device("cuda:0")

    def _load_moe_rank(
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        ep_map: list[int] | None = None,
    ) -> tuple[BitLoomFusedMoEMethod, torch.nn.Module]:
        class _MoEShell(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tp_size = tp_size
                self.tp_rank = tp_rank
                self.ep_size = ep_size
                self.ep_rank = ep_rank
                self.global_num_experts = 6
                self.intermediate_size_per_partition = 704 // tp_size
                self.activation = "gelu_tanh"

        method = BitLoomFusedMoEMethod(
            qcfg,
            moe_spec,
            prefix=moe_prefix,
            online_packing=False,
            k_group=64,
            activation="gelu_tanh",
            ep_expert_to_rank=ep_map,
        )
        with torch.device(device):
            shell = _MoEShell()
            local_e = (
                6
                if ep_size == 1
                else sum(1 for r in (ep_map or [0, 0, 0, 1, 1, 1]) if r == ep_rank)
            )
            method.create_weights(shell, local_e, 128, 704 // tp_size, torch.bfloat16)
        for pname in (
            "w13_q_mag",
            "w13_q_sign",
            "w13_q_sel",
            "w13_row_scale",
            "w2_q_mag",
            "w2_q_sign",
            "w2_q_sel",
            "w2_row_scale",
            "super_w13",
            "super_w2",
        ):
            p = getattr(shell, pname)
            p.weight_loader(p, st[f"{moe_prefix}.{pname}"])
        method.process_weights_after_loading(shell)
        return method, shell

    m_tp1, lyr_tp1 = _load_moe_rank(tp_size=1, ep_size=1)
    assert lyr_tp1.bitloom_backbone_mode == "lut5_sel"
    assert lyr_tp1.bitloom_w13_q_mag.shape[0] == 4
    assert lyr_tp1.bitloom_super_w13.shape[0] == 2

    # 1) Compare TP=1 GPU vs CPU reference across P=2..384 (including Super Expert hits!)
    torch.manual_seed(42)
    for num_tokens, top_k in ((1, 2), (8, 4), (48, 4), (96, 4)):
        x = torch.randn((num_tokens, 128), dtype=torch.bfloat16, device=device)
        topk_ids = torch.randint(0, 6, (num_tokens, top_k), dtype=torch.int32, device=device)
        # Ensure Super Expert 1 is hit
        topk_ids[0, 0] = 1
        topk_w = torch.softmax(torch.randn((num_tokens, top_k), device=device), dim=-1)
        y_gpu = m_tp1.apply(lyr_tp1, x, topk_w, topk_ids)

        # Reference on CPU using exact unpacked weights
        lyr_cpu = SimpleNamespace(
            bitloom_partition=lyr_tp1.bitloom_partition,
            bitloom_hidden_size=128,
            bitloom_intermediate_size=704,
            bitloom_backbone_mode="lut5_sel",
            bitloom_w13_q_mag=lyr_tp1.bitloom_w13_q_mag.cpu(),
            bitloom_w13_q_sign=lyr_tp1.bitloom_w13_q_sign.cpu(),
            bitloom_w13_q_sel=lyr_tp1.bitloom_w13_q_sel.cpu(),
            bitloom_w13_row_scale=lyr_tp1.bitloom_w13_row_scale.cpu(),
            bitloom_w13_lut5_group_size=lyr_tp1.bitloom_w13_lut5_group_size,
            bitloom_w2_q_mag=lyr_tp1.bitloom_w2_q_mag.cpu(),
            bitloom_w2_q_sign=lyr_tp1.bitloom_w2_q_sign.cpu(),
            bitloom_w2_q_sel=lyr_tp1.bitloom_w2_q_sel.cpu(),
            bitloom_w2_row_scale=lyr_tp1.bitloom_w2_row_scale.cpu(),
            bitloom_w2_lut5_group_size=lyr_tp1.bitloom_w2_lut5_group_size,
            bitloom_super_w13=lyr_tp1.bitloom_super_w13.cpu(),
            bitloom_super_w2=lyr_tp1.bitloom_super_w2.cpu(),
            bitloom_backbone_slot_map=lyr_tp1.bitloom_backbone_slot_map.cpu(),
            bitloom_super_slot_map=lyr_tp1.bitloom_super_slot_map.cpu(),
            bitloom_super_hit_count=torch.zeros((1,), dtype=torch.int32),
            bitloom_shared_mode="none",
            bitloom_num_experts=6,
        )
        y_cpu = m_tp1.apply(lyr_cpu, x.cpu(), topk_w.cpu(), topk_ids.cpu()).to(device)
        torch.testing.assert_close(y_gpu, y_cpu, atol=3e-2, rtol=3e-2)

    # 2) TP=2 parity (including I=704 -> 352 0-ULP repack on w2!)
    m_tp2_0, lyr_tp2_0 = _load_moe_rank(tp_size=2, tp_rank=0)
    m_tp2_1, lyr_tp2_1 = _load_moe_rank(tp_size=2, tp_rank=1)
    assert lyr_tp2_1.bitloom_w2_lut5_group_size == 32
    x_t = torch.randn((16, 128), dtype=torch.bfloat16, device=device)
    ids_t = torch.randint(0, 6, (16, 4), dtype=torch.int32, device=device)
    w_t = torch.softmax(torch.randn((16, 4), device=device), dim=-1)
    y_tp1 = m_tp1.apply(lyr_tp1, x_t, w_t, ids_t)
    y_tp2 = (
        m_tp2_0.apply(lyr_tp2_0, x_t, w_t, ids_t).float()
        + m_tp2_1.apply(lyr_tp2_1, x_t, w_t, ids_t).float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(y_tp2, y_tp1, atol=3e-2, rtol=3e-2)

    # 3) EP=2 with non-contiguous ep_balance_v1 expert-rank remapping!
    ep_map = [0, 1, 0, 1, 0, 1]  # Splits both backbone and Super Experts (1 on rank 1, 4 on rank 0)
    m_ep0, lyr_ep0 = _load_moe_rank(ep_size=2, ep_rank=0, ep_map=ep_map)
    m_ep1, lyr_ep1 = _load_moe_rank(ep_size=2, ep_rank=1, ep_map=ep_map)
    y_ep0 = m_ep0.apply(lyr_ep0, x_t, w_t, ids_t)
    y_ep1 = m_ep1.apply(lyr_ep1, x_t, w_t, ids_t)
    y_ep_sum = (y_ep0.float() + y_ep1.float()).to(torch.bfloat16)
    torch.testing.assert_close(y_ep_sum, y_tp1, atol=2e-2, rtol=2e-2)

    # 4) torch.compile(fullgraph=True) + CUDA Graph route-mutated bit-exact replay!
    def _moe_fn(inp: torch.Tensor, tw: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        return m_tp1.apply(lyr_tp1, inp, tw, ti)

    compiled_moe = torch.compile(_moe_fn, fullgraph=True)
    y_eager = _moe_fn(x_t, w_t, ids_t)
    y_comp = compiled_moe(x_t, w_t, ids_t)
    torch.testing.assert_close(y_comp, y_eager, atol=1e-2, rtol=1e-2)

    static_x = x_t.clone()
    static_w = w_t.clone()
    static_ids = ids_t.clone()
    # Warmup before capture
    _ = _moe_fn(static_x, static_w, static_ids)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        static_out = _moe_fn(static_x, static_w, static_ids)

    # Route-mutated replay 1: all Super Experts
    x_r1 = torch.randn_like(static_x)
    w_r1 = torch.softmax(torch.randn_like(static_w), dim=-1)
    ids_r1 = torch.tensor([[1, 4, 1, 4]] * 16, dtype=torch.int32, device=device)
    static_x.copy_(x_r1)
    static_w.copy_(w_r1)
    static_ids.copy_(ids_r1)
    cg.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, _moe_fn(x_r1, w_r1, ids_r1), atol=0.0, rtol=0.0)

    # Route-mutated replay 2: zero Super Experts (all backbone)
    x_r2 = torch.randn_like(static_x)
    w_r2 = torch.softmax(torch.randn_like(static_w), dim=-1)
    ids_r2 = torch.tensor([[0, 2, 3, 5]] * 16, dtype=torch.int32, device=device)
    static_x.copy_(x_r2)
    static_w.copy_(w_r2)
    static_ids.copy_(ids_r2)
    cg.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, _moe_fn(x_r2, w_r2, ids_r2), atol=0.0, rtol=0.0)
