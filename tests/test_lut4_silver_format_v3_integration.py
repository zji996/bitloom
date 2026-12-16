"""End-to-end CPU & GPU Gate 3 integration tests for fixed-width MoE Silver (`lut4_silver`).

Pure-Python/NumPy & CPU PyTorch tests (schema, registry, dispatcher, pure-dense refusal guard,
synthetic `pack_silver_checkpoint` / CLI `pack-silver` / `pack-gold --tier silver`, zero `K=704`
pad, EP/TP slicing including `K=704 -> K=352`, `inspect` / `pack_manifest.json` byte+bpw ledger,
mock vLLM offline load, A-FP8 policy resolution, and Format `"0.2"`/`"0.3"` Gold regression) always
run in `./scripts/verify.sh`.

GPU tests (real RTX 3080 pack -> mixed Gold Dense + Silver MoE + BF16 Super Experts + Gold Shared
load -> `BitLoomFusedMoEMethod` TP=1 (`K=704`), TP=2 (`K=352`), EP=2, BF16 (`lut_mode=1`) & A-FP8
(`lut_mode=0`), and `torch.cuda.CUDAGraph` route-mutated replay) run whenever PyTorch + SM>=80
CUDA GPU are available.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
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

from bitloom_core.registry import resolve_backends  # noqa: E402
from bitloom_core.schema import (  # noqa: E402
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    LUT4_CODEBOOK_SHA256,
    LUT5_CODEBOOK_SHA256,
    TENSOR_SUFFIX_LUT4_NIB,
    TENSOR_SUFFIX_LUT4_ROW_SCALE,
    TENSOR_SUFFIX_LUT4_SEL,
    VALID_LUT4_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_kernels.capability import DeviceCapability  # noqa: E402
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.lut4_silver import (  # noqa: E402
    DEFAULT_LUT4_AFP8_LUT_MODE,
    DEFAULT_LUT4_BF16_LUT_MODE,
    csrc_lut4_silver_dir,
    pack_lut4_silver_numpy,
    parse_lut4_e4m3_bytes,
    slice_lut4_silver_experts_numpy,
    slice_lut4_silver_k_numpy,
    slice_lut4_silver_n_numpy,
    unpack_lut4_silver_f32_numpy,
    unpack_lut4_silver_logical_numpy,
)
from bitloom_packer.analyzers.inspect_report import (  # noqa: E402
    format_inspect_markdown,
    inspect_weights,
)
from bitloom_packer.cli import build_parser, validate_cli_args  # noqa: E402
from bitloom_packer.cli import main as cli_main  # noqa: E402
from bitloom_packer.encoders.lut4_silver_ckpt import (  # noqa: E402
    pack_lut4_silver_arrays_numpy,
    quantize_lut4_silver_numpy,
    unpack_lut4_silver_arrays_numpy,
)
from bitloom_packer.encoders.moe_checkpoint import (  # noqa: E402
    pack_gold_checkpoint,
    pack_silver_checkpoint,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    iter_safetensors_entries,
    write_safetensors_file,
)
from bitloom_vllm.config import BitLoomQuantConfig  # noqa: E402

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _detect_cuda_sm80() -> bool:
    if not _HAS_TORCH:
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_TORCH = (
    pytest.mark.skipif(not _HAS_TORCH, reason="Requires PyTorch")
    if pytest is not None
    else (lambda fn: fn)
)
_SKIP_GPU = (
    pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")
    if pytest is not None
    else (lambda fn: fn)
)


def _build_synthetic_moe_checkpoint(
    src_dir: Path,
    *,
    seed: int = 144,
    hidden: int = 128,
    inter_dense: int = 128,
    num_experts: int = 6,
    inter_moe: int = 704,
    vocab: int = 64,
    include_builtin_shared: bool = False,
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
    if num_experts > 1:
        w2[1, :4, 0] = 3.5
    if num_experts > 4:
        w2[4, :4, 1] = -3.2
    arrays["model.layers.0.mlp.experts.gate_up_proj"] = w13
    arrays["model.layers.0.mlp.experts.down_proj"] = w2

    if include_builtin_shared:
        arrays["model.layers.0.mlp.experts.shared_w13_weight"] = (
            rng.standard_normal((2 * inter_dense, hidden)) * 0.04
        ).astype(np.float32)
        arrays["model.layers.0.mlp.experts.shared_w2_weight"] = (
            rng.standard_normal((hidden, inter_dense)) * 0.04
        ).astype(np.float32)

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


def _build_synthetic_pure_dense_checkpoint(
    src_dir: Path,
    *,
    seed: int = 99,
    hidden: int = 128,
    inter: int = 128,
    vocab: int = 64,
) -> None:
    """Create a pure-dense BF16 checkpoint (no MoE routed experts, like Qwen3.5-4B)."""
    rng = np.random.default_rng(seed)
    src_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.05).astype(
            np.float32
        ),
        "model.layers.0.input_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": (
            rng.standard_normal((hidden, hidden)) * 0.04
        ).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": (rng.standard_normal((inter, hidden)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.mlp.up_proj.weight": (rng.standard_normal((inter, hidden)) * 0.04).astype(
            np.float32
        ),
        "model.layers.0.mlp.down_proj.weight": (rng.standard_normal((hidden, inter)) * 0.04).astype(
            np.float32
        ),
    }
    write_safetensors_file(src_dir / "model.safetensors", arrays, bf16_keys=set(arrays.keys()))
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_text", "hidden_size": hidden, "vocab_size": vocab})
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Core Schema, Registry, Dispatcher & Codec Tests (Pure CPU)
# ---------------------------------------------------------------------------


def test_lut4_silver_core_schema_registry_and_dispatcher() -> None:
    assert FormatPrimitive.LUT4_SILVER.value == "lut4_silver"
    assert VALID_LUT4_K_GROUPS == (64,)
    assert TENSOR_SUFFIX_LUT4_NIB == "q_nib"
    assert TENSOR_SUFFIX_LUT4_SEL == "q_sel"
    assert TENSOR_SUFFIX_LUT4_ROW_SCALE == "row_scale"
    assert LUT4_CODEBOOK_SHA256 == (
        "c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb"
    )
    assert parse_lut4_e4m3_bytes().shape == (64, 8)
    assert DEFAULT_LUT4_BF16_LUT_MODE == 1
    assert DEFAULT_LUT4_AFP8_LUT_MODE == 0

    spec_l4 = LayerFormatSpec(
        primitive=FormatPrimitive.LUT4_SILVER,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_64,
        k_group=64,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    assert LayerFormatSpec.from_dict({"primitive": "lut4_silver"}) == spec_l4
    with pytest.raises(ValueError, match="k_group"):
        LayerFormatSpec(primitive=FormatPrimitive.LUT4_SILVER, logical_bits=4, k_group=256)
    with pytest.raises(ValueError, match="Hadamard"):
        LayerFormatSpec(
            primitive=FormatPrimitive.LUT4_SILVER, logical_bits=4, k_group=64, use_hadamard=True
        )
    with pytest.raises(ValueError, match="logical_bits"):
        LayerFormatSpec(primitive=FormatPrimitive.LUT4_SILVER, logical_bits=5, k_group=64)

    # Registry declares fused SM80+ kernel and CPU reference.
    backends = resolve_backends(FormatPrimitive.LUT4_SILVER, ActivationDtype.BF16, sm=86)
    assert [b.name for b in backends] == ["bitloom_lut4_silver_wxa16", "bitloom_reference_cpu"]
    assert backends[0].min_sm == 80
    assert backends[0].fused_register_decode is True

    # Dispatcher resolves LUT4_SILVER + A-FP8 prefill policy on SM>=89 throttled GPUs.
    dec_sm86 = select_backend(spec_l4, activation=ActivationDtype.BF16, sm=86)
    assert dec_sm86.backend.name in ("bitloom_lut4_silver_wxa16", "bitloom_reference_cpu")
    assert dec_sm86.prefill_mode == "bf16"

    throttled_cap = DeviceCapability(
        compute_capability=(8, 9),
        supports_fp8_tc=True,
        t_bf16_ms=1.2,
        t_fp8_ms=0.3,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
    )
    dec_sm89 = select_backend(
        spec_l4, activation=ActivationDtype.BF16, sm=89, capability=throttled_cap
    )
    assert dec_sm89.prefill_mode == "fp8"
    assert dec_sm89.afp8_min_m == 48

    # Mixed Format "0.3" Silver BitLoomConfig round-trip + concise QuantConfig.
    spec_l5 = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        scale_granularity=ScaleGranularity.GROUP_32,
        k_group=32,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    cfg = BitLoomConfig(
        format_version=FORMAT_VERSION_V3,
        activation_dtype=ActivationDtype.BF16,
        online_packing=False,
        default_layer_spec=spec_l5,
        layer_overrides={"model.layers.0.mlp.experts": spec_l4},
        super_expert_policy=SuperExpertPolicy(
            enabled=True,
            max_super_experts_per_layer=4,
            super_expert_indices={"model.layers.0.mlp.experts": [1, 4]},
        ),
        metadata={"tier": "silver", "lut4_codebook_sha256": LUT4_CODEBOOK_SHA256},
    )
    reloaded = BitLoomConfig.from_json(cfg.to_json())
    assert reloaded == cfg
    assert reloaded.spec_for_layer("model.layers.0.self_attn.q_proj").primitive is (
        FormatPrimitive.LUT5_SEL
    )
    assert reloaded.spec_for_layer("model.layers.0.mlp.experts").primitive is (
        FormatPrimitive.LUT4_SILVER
    )

    qcfg = BitLoomQuantConfig.from_config({"quant_method": "bitloom", "primitive": "lut4_silver"})
    assert qcfg.bitloom_config.default_layer_spec == spec_l4


def test_lut4_silver_codec_zero_pad_and_ep_tp_slicing() -> None:
    rng = np.random.default_rng(144)
    # 3D MoE with K=704 (exact 11 x 64, ZERO pad waste!)
    w3d = (rng.standard_normal((4, 64, 704)) * 0.05).astype(np.float32)
    nibs, sels, rss = [], [], []
    for e in range(4):
        n, s, r, sqnr = quantize_lut4_silver_numpy(w3d[e])
        assert sqnr > 18.0
        nibs.append(n)
        sels.append(s)
        rss.append(r)

    nib_3d = np.stack(nibs, axis=0)
    sel_3d = np.stack(sels, axis=0)
    rs_2d = np.stack(rss, axis=0)

    # Packer serialize/deserialize parity
    qn, qs, rs = pack_lut4_silver_arrays_numpy(nib_3d, sel_3d, rs_2d)
    assert qn.shape == (4, 4, 11, 32, 4)
    assert qs.shape == (4, 4, 11, 11)
    assert rs.shape == (4, 64)
    # Exact 556 B / tile -> payload+sel = 4.34375 bpw
    payload_sel_bpw = ((qn.nbytes + qs.nbytes) * 8.0) / float(4 * 64 * 704)
    assert payload_sel_bpw == pytest.approx(4.34375, abs=1e-9)

    w_dec_packer = unpack_lut4_silver_arrays_numpy(
        qn, qs, rs, out_features=64, in_features=704, apply_row_scale=True
    )
    pk3 = pack_lut4_silver_numpy(nib_3d, sel_3d, rs_2d)
    w_dec_kern = unpack_lut4_silver_f32_numpy(pk3, apply_row_scale=True)
    np.testing.assert_array_equal(w_dec_packer, w_dec_kern)

    # Logical unpack round-trip parity
    nib_rt, sel_rt = unpack_lut4_silver_logical_numpy(pk3)
    np.testing.assert_array_equal(nib_rt, nib_3d)
    np.testing.assert_array_equal(sel_rt, sel_3d)

    # EP slicing (dim 0, zero-unpack)
    ep0 = slice_lut4_silver_experts_numpy(pk3, 0, 2)
    ep1 = slice_lut4_silver_experts_numpy(pk3, 2, 4)
    np.testing.assert_array_equal(
        np.concatenate(
            [unpack_lut4_silver_f32_numpy(ep0), unpack_lut4_silver_f32_numpy(ep1)], axis=0
        ),
        w_dec_kern,
    )

    # N16-aligned TP slicing (zero-unpack)
    n0 = slice_lut4_silver_n_numpy(pk3, 0, 32)
    n1 = slice_lut4_silver_n_numpy(pk3, 32, 64)
    np.testing.assert_array_equal(
        np.concatenate(
            [unpack_lut4_silver_f32_numpy(n0), unpack_lut4_silver_f32_numpy(n1)], axis=1
        ),
        w_dec_kern,
    )

    # K=704 TP=2 split -> [0:352] and [352:704] (K32 0-ULP bit-exact!)
    k0 = slice_lut4_silver_k_numpy(pk3, 0, 352)
    k1 = slice_lut4_silver_k_numpy(pk3, 352, 704)
    assert k0.in_features == 352
    assert k1.in_features == 352
    np.testing.assert_array_equal(
        np.concatenate(
            [unpack_lut4_silver_f32_numpy(k0), unpack_lut4_silver_f32_numpy(k1)], axis=2
        ),
        w_dec_kern,
    )


# ---------------------------------------------------------------------------
# 2. Packer, CLI, Pure-Dense Guard, Inspect/Manifest & Backward Compat
# ---------------------------------------------------------------------------


def test_pure_dense_silver_guard_fail_closed(tmp_path: Path) -> None:
    dense_src = tmp_path / "dense_model"
    silver_out = tmp_path / "dense_silver_out"
    _build_synthetic_pure_dense_checkpoint(dense_src)

    with pytest.raises(ValueError, match="pack-gold"):
        pack_silver_checkpoint(dense_src, silver_out, device="cpu")
    assert not silver_out.exists(), "Fail-closed guard must not create output directory"

    with pytest.raises(ValueError, match="pack-gold"):
        pack_gold_checkpoint(
            dense_src, silver_out, format_version=FORMAT_VERSION_V3, tier="silver", device="cpu"
        )
    assert not silver_out.exists()


def test_cli_pack_silver_and_tier_validation(tmp_path: Path) -> None:
    parser = build_parser()
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    args_silver = parser.parse_args(["pack-silver", str(src), "--output-dir", str(dst)])
    validate_cli_args(args_silver)
    assert args_silver.command == "pack-silver"
    assert args_silver.lut5_dense_group_size == 32

    args_tier = parser.parse_args(
        ["pack-gold", str(src), "--output-dir", str(dst), "--tier", "silver"]
    )
    validate_cli_args(args_tier)
    assert args_tier.format_version == "0.3"
    assert args_tier.tier == "silver"

    # Reject invalid combinations with --tier silver
    for extra in (
        ["--format-version", "0.2"],
        ["--target-bpw", "4.40"],
        ["--all-bitmap-bf16"],
    ):
        bad = parser.parse_args(
            ["pack-gold", str(src), "--output-dir", str(dst), "--tier", "silver", *extra]
        )
        with pytest.raises(ValueError):
            validate_cli_args(bad)

    # Legacy --target-bpw (without --tier silver) still auto-selects Format "0.2"
    legacy = parser.parse_args(
        ["pack-gold", str(src), "--output-dir", str(dst), "--target-bpw", "4.40"]
    )
    validate_cli_args(legacy)
    assert legacy.format_version == FORMAT_VERSION_V2


def test_pack_silver_cpu_end_to_end_manifest_and_inspect(tmp_path: Path, capsys: object) -> None:
    src_dir = tmp_path / "moe_src"
    out_dir = tmp_path / "silver_v3"
    _build_synthetic_moe_checkpoint(
        src_dir,
        hidden=128,
        inter_dense=128,
        num_experts=6,
        inter_moe=704,
        vocab=64,
        include_builtin_shared=True,
    )

    rc = cli_main(
        [
            "pack-silver",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--max-super-experts",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    manifest = json.loads((out_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "0.3"
    assert manifest["tier"] == "silver"
    assert manifest["recipe"] == "bitloom_silver_v3_lut4_shared11"
    assert manifest["moe_primitive"] == "lut4_silver"
    assert manifest["dense_primitive"] == "lut5_sel"
    assert manifest["lut4_codebook_sha256"] == LUT4_CODEBOOK_SHA256
    assert manifest["lut5_codebook_sha256"] == LUT5_CODEBOOK_SHA256
    assert manifest["use_sinq"] is False

    summary = manifest["summary"]
    assert summary["packed_moe_layers"] == 1
    assert summary["packed_dense_layers"] == 7
    assert summary["packed_bitmap_embed_layers"] == 1
    assert summary["lut4_silver_params"] == 4 * (2 * 704 * 128 + 128 * 704)
    assert summary["lut4_silver_packed_bytes"] > 0
    assert 4.34 < summary["lut4_silver_effective_bpw"] < 4.60
    assert summary["moe_backbone_effective_bpw"] == summary["lut4_silver_effective_bpw"]
    assert summary["moe_w2_weighted_sqnr_db"] > 18.0
    assert summary["dense_weighted_sqnr_db"] > 23.0

    # Verify bitloom_config.json & safetensors layout
    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    assert bl_cfg.format_version == "0.3"
    assert bl_cfg.default_layer_spec.primitive is FormatPrimitive.LUT5_SEL
    assert bl_cfg.default_layer_spec.k_group == 32
    assert bl_cfg.spec_for_layer("model.layers.0.mlp.experts").primitive is (
        FormatPrimitive.LUT4_SILVER
    )
    assert bl_cfg.spec_for_layer("model.embed_tokens").primitive is FormatPrimitive.BITMAP_BF16_FP8
    assert bl_cfg.super_expert_policy.super_expert_indices["model.layers.0.mlp.experts"] == [1, 4]

    entries = {e.name: e for e in iter_safetensors_entries(out_dir)}
    assert not any("input_scale" in k for k in entries)
    # Routed MoE: lut4_silver (K=704 -> num_k64 == 11 exact, q_sel tail == 11)
    assert entries["model.layers.0.mlp.experts.w2_q_nib"].shape == (4, 8, 11, 32, 4)
    assert entries["model.layers.0.mlp.experts.w2_q_sel"].shape == (4, 8, 11, 11)
    assert entries["model.layers.0.mlp.experts.w2_row_scale"].shape == (4, 128)
    assert entries["model.layers.0.mlp.experts.w13_q_nib"].shape == (4, 88, 2, 32, 4)
    assert entries["model.layers.0.mlp.experts.w13_q_sel"].shape == (4, 88, 2, 11)
    # Built-in shared expert stays Gold `lut5_sel` (g=32)
    assert entries["model.layers.0.mlp.experts.shared_w13_q_mag"].shape == (16, 2, 32, 4)
    assert entries["model.layers.0.mlp.experts.shared_w13_q_sel"].shape == (16, 2, 8, 2)
    # Super Experts stay BF16
    assert entries["model.layers.0.mlp.experts.super_w2"].shape == (2, 128, 704)
    assert entries["model.layers.0.mlp.experts.super_w2"].dtype == "BF16"
    # Dense stays Gold `lut5_sel` (g=32)
    assert entries["model.layers.0.self_attn.q_proj.q_mag"].shape == (8, 2, 32, 4)
    assert entries["model.layers.0.self_attn.q_proj.q_sel"].shape == (8, 2, 8, 2)

    # `bitloom inspect <packed_silver_dir>` accurately reports lut4_silver bytes & bpw
    ins_report = inspect_weights(out_dir, targets=[0.15])
    assert ins_report["checkpoint_type"] == "bitloom_packed"
    assert ins_report["tier"] == "silver"
    assert ins_report["lut4_silver"]["params"] == summary["lut4_silver_params"]
    assert ins_report["lut4_silver"]["packed_bytes"] == summary["lut4_silver_packed_bytes"]
    assert ins_report["lut4_silver"]["effective_bpw"] == summary["lut4_silver_effective_bpw"]
    md = format_inspect_markdown(ins_report)
    assert "LUT4 Silver" in md
    assert str(summary["lut4_silver_effective_bpw"]) in md


def test_inspect_gold_moe_does_not_report_lut4_silver(tmp_path: Path) -> None:
    src_dir = tmp_path / "moe_gold_src"
    gold_dir = tmp_path / "gold_v3"
    _build_synthetic_moe_checkpoint(
        src_dir,
        hidden=128,
        inter_dense=128,
        num_experts=6,
        inter_moe=704,
        vocab=64,
        include_builtin_shared=True,
    )

    pack_gold_checkpoint(
        src_dir,
        gold_dir,
        format_version=FORMAT_VERSION_V3,
        max_super_experts=2,
        device="cpu",
    )

    ins_report = inspect_weights(gold_dir, targets=[0.15])
    assert ins_report["checkpoint_type"] == "bitloom_packed"
    assert ins_report["tier"] == "gold"
    assert ins_report["lut4_silver"]["params"] == 0
    assert ins_report["lut4_silver"]["packed_bytes"] == 0
    assert ins_report["lut4_silver"]["effective_bpw"] is None
    assert ins_report["summary"]["lut5_sel_packed_bytes"] > 0

    md = format_inspect_markdown(ins_report)
    assert "LUT4 Silver" not in md
    assert "lut5_sel" in md


def test_cli_help_and_pure_dense_pack_silver_friendly_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    top_help = parser.format_help()
    assert "BitLoom weight inspection, compression, and packing CLI" in top_help
    assert "Gate 1" not in top_help

    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    choices = sub_actions[0].choices
    assert "packed BitLoom checkpoint" in choices["inspect"].format_help()
    assert "pack-silver" in choices["pack-gold"].format_help()

    dense_src = tmp_path / "dense_cli_src"
    silver_out = tmp_path / "dense_cli_silver_out"
    _build_synthetic_pure_dense_checkpoint(dense_src)

    rc = cli_main(
        ["pack-silver", str(dense_src), "--output-dir", str(silver_out), "--device", "cpu"]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "[bitloom] Error:" in captured.err
    assert "pack-gold" in captured.err
    assert "Traceback" not in captured.err
    assert not silver_out.exists()


# ---------------------------------------------------------------------------
# 3. vLLM-Plugin CPU Offline Load, EP/TP Slicing, Policy & Kernel Fallback
# ---------------------------------------------------------------------------


def _load_safetensors_pt(ckpt_dir: Path) -> dict[str, object]:
    from safetensors import safe_open  # noqa: PLC0415

    tensors: dict[str, object] = {}
    for st_path in sorted(ckpt_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    return tensors


@_SKIP_TORCH
def test_vllm_plugin_cpu_offline_load_tp2_ep2_and_afp8_policy(tmp_path: Path) -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.lut4_silver import (  # noqa: PLC0415
        Lut4SilverMoEWeights,
        lut4_silver_dequant_bf16,
        lut4_silver_moe_grouped_afp8,
        lut4_silver_moe_grouped_bf16,
    )
    from bitloom_vllm._moe_policy import (  # noqa: PLC0415
        _moe_v2_afp8_shape_ok,
        _resolve_moe_afp8_policy,
    )
    from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: PLC0415
    from bitloom_vllm.moe_weight_loader import feed_offline_moe_weights  # noqa: PLC0415

    src_dir = tmp_path / "src_cpu"
    out_dir = tmp_path / "silver_cpu"
    _build_synthetic_moe_checkpoint(
        src_dir, hidden=128, inter_dense=128, num_experts=6, inter_moe=704, vocab=64
    )
    pack_silver_checkpoint(src_dir, out_dir, max_super_experts=2, device="cpu")
    st = _load_safetensors_pt(out_dir)

    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    qcfg = BitLoomQuantConfig(bl_cfg, online_packing=False)
    prefix = "model.layers.0.mlp.experts"
    moe_spec = bl_cfg.spec_for_layer(prefix)
    assert moe_spec.primitive is FormatPrimitive.LUT4_SILVER

    # 1) TP=1 CPU offline load + forward
    method = BitLoomFusedMoEMethod(
        qcfg, moe_spec, prefix=prefix, online_packing=False, k_group=64, activation="gelu_tanh"
    )
    layer1 = SimpleNamespace(ep_size=1, ep_rank=0, tp_size=1, tp_rank=0)
    method.create_weights(layer1, 6, 128, 704, torch.bfloat16)
    loaded = feed_offline_moe_weights(layer1, st, prefix=prefix)
    assert "w13_q_nib" in loaded and "w2_q_sel" in loaded and "super_w2" in loaded
    method.process_weights_after_loading(layer1)
    assert layer1.bitloom_backbone_mode == "lut4_silver"
    assert layer1.bitloom_w2_q_nib.shape == (4, 8, 11, 32, 4)

    torch.manual_seed(11)
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 4], [3, 5], [1, 0]], dtype=torch.int64)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8]], dtype=torch.float32
    )
    y_tp1 = method.apply(layer1, x, topk_weights, topk_ids)
    assert y_tp1.shape == (4, 128)
    assert torch.isfinite(y_tp1).all()

    # 2) TP=2 (`I=704 -> 352` per rank) partial-sum matches TP=1!
    y_tp2_sum = torch.zeros_like(y_tp1, dtype=torch.float32)
    for rank in (0, 1):
        m_r = BitLoomFusedMoEMethod(
            qcfg, moe_spec, prefix=prefix, online_packing=False, k_group=64, activation="gelu_tanh"
        )
        lyr_r = SimpleNamespace(ep_size=1, ep_rank=0, tp_size=2, tp_rank=rank)
        m_r.create_weights(lyr_r, 6, 128, 352, torch.bfloat16)
        feed_offline_moe_weights(lyr_r, st, prefix=prefix)
        m_r.process_weights_after_loading(lyr_r)
        assert lyr_r.bitloom_w2_q_nib.shape == (4, 8, 6, 32, 4)
        y_tp2_sum += m_r.apply(lyr_r, x, topk_weights, topk_ids).float()
    torch.testing.assert_close(y_tp2_sum.to(torch.bfloat16), y_tp1, atol=3e-2, rtol=3e-2)

    # 3) EP=2 partial-sum matches EP=1!
    y_ep2_sum = torch.zeros_like(y_tp1, dtype=torch.float32)
    for ep_r in (0, 1):
        m_e = BitLoomFusedMoEMethod(
            qcfg, moe_spec, prefix=prefix, online_packing=False, k_group=64, activation="gelu_tanh"
        )
        lyr_e = SimpleNamespace(ep_size=2, ep_rank=ep_r, tp_size=1, tp_rank=0, global_num_experts=6)
        m_e.create_weights(lyr_e, 3, 128, 704, torch.bfloat16)
        feed_offline_moe_weights(lyr_e, st, prefix=prefix)
        m_e.process_weights_after_loading(lyr_e)
        y_ep2_sum += m_e.apply(lyr_e, x, topk_weights, topk_ids).float()
    torch.testing.assert_close(y_ep2_sum.to(torch.bfloat16), y_tp1, atol=2e-2, rtol=2e-2)

    # 4) Kernel CPU fallback wrappers parity
    w13_obj = Lut4SilverMoEWeights(
        q_nib=layer1.bitloom_w13_q_nib,
        q_sel=layer1.bitloom_w13_q_sel,
        row_scales=layer1.bitloom_w13_row_scale,
        num_experts=4,
        out_features=2 * 704,
        in_features=128,
    )
    slots = torch.tensor([0, 1, 2, 3, 0, -1, 1, 2], dtype=torch.int32)
    y_bf16_cpu = lut4_silver_moe_grouped_bf16(x, slots, w13_obj, top_k=2)
    y_afp8_cpu = lut4_silver_moe_grouped_afp8(x, slots, w13_obj, top_k=2)
    torch.testing.assert_close(y_bf16_cpu, y_afp8_cpu, atol=1e-4, rtol=1e-4)
    w_dq = lut4_silver_dequant_bf16(w13_obj)
    assert w_dq.shape == (4, 2 * 704, 128)

    # 5) A-FP8 policy resolution calls `ensure_lut4_silver_ops_registered`, NOT legacy afp8_prefill
    assert _moe_v2_afp8_shape_ok(layer1, hidden_size=128, inter_size=704) is True
    mock_cap = DeviceCapability(
        compute_capability=(8, 9),
        supports_fp8_tc=True,
        t_bf16_ms=1.2,
        t_fp8_ms=0.3,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.5,
        afp8_routed_enable=True,
        afp8_routed_min_pairs=64,
        afp8_routed_min_pairs_per_expert=1.0,
    )
    called_l4 = []
    with (
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=mock_cap),
        mock.patch(
            "bitloom_kernels.lut4_silver.ensure_lut4_silver_ops_registered",
            side_effect=lambda: called_l4.append(True),
        ),
        mock.patch(
            "bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered",
            side_effect=AssertionError("Must not call legacy afp8_prefill for lut4_silver"),
        ),
    ):
        min_m = _resolve_moe_afp8_policy(layer1, "cuda:0")
        assert min_m == 48
        assert layer1._bitloom_afp8_eligible is True
        assert layer1._bitloom_afp8_routed_enable is True
        assert called_l4 == [True]


def test_lut4_silver_csrc_open_core_guard_and_modularity() -> None:
    for py_file in sorted((_REPO_ROOT / "packages").glob("*/src/**/*.py")):
        lines = len(py_file.read_text(encoding="utf-8").splitlines())
        assert lines < 1450, f"{py_file.relative_to(_REPO_ROOT)} has {lines} lines (limit < 1450)"
    src_dir = csrc_lut4_silver_dir()
    if not src_dir.is_dir():
        pytest.skip("packages/kernels/csrc/lut4_silver absent in Open-Core export")
    assert (src_dir / "bindings.cpp").is_file()
    assert (src_dir / "lut4_silver_cuda.cu").is_file()


# ---------------------------------------------------------------------------
# 4. Real GPU End-to-End Parity on RTX 3080 (Mixed Gold Dense + Silver MoE)
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_silver_full_stack_k704_tp2_ep2_afp8_and_cudagraph(tmp_path: Path) -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.capability import clear_capability_cache  # noqa: PLC0415
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415
    from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: PLC0415
    from bitloom_vllm.moe_weight_loader import feed_offline_moe_weights  # noqa: PLC0415

    src_dir = tmp_path / "src_gpu"
    out_dir = tmp_path / "silver_gpu"
    _build_synthetic_moe_checkpoint(
        src_dir,
        hidden=256,
        inter_dense=256,
        num_experts=6,
        inter_moe=704,
        vocab=64,
        include_builtin_shared=True,
    )
    pack_silver_checkpoint(src_dir, out_dir, max_super_experts=2, device="cuda:0")
    st = _load_safetensors_pt(out_dir)

    bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    qcfg = BitLoomQuantConfig(bl_cfg, online_packing=False)
    device = torch.device("cuda:0")

    # 1) Dense layer from the SAME Silver checkpoint loads & runs as Gold `lut5_sel`!
    dense_prefix = "model.layers.0.self_attn.q_proj"
    dense_spec = bl_cfg.spec_for_layer(dense_prefix)
    assert dense_spec.primitive is FormatPrimitive.LUT5_SEL
    lin_method = BitLoomLinearMethod(
        qcfg, dense_spec, prefix=dense_prefix, online_packing=False, k_group=32
    )

    class _FakeColLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tp_size = 1
            self.tp_rank = 0

    with torch.device(device):
        lin_lyr = _FakeColLinear()
        lin_method.create_weights(lin_lyr, 256, [256], 256, 256, torch.bfloat16)
    for suf in ("q_mag", "q_sign", "q_sel", "row_scale"):
        p = getattr(lin_lyr, suf)
        p.weight_loader(p, st[f"{dense_prefix}.{suf}"])
    lin_method.process_weights_after_loading(lin_lyr)
    assert lin_lyr.bitloom_execution_mode == "lut5_sel_fused"
    x_lin = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    y_lin = lin_method.apply(lin_lyr, x_lin)
    w_lin_ref = lin_method.dequantize_weight(lin_lyr).float()
    torch.testing.assert_close(
        y_lin, F.linear(x_lin.float(), w_lin_ref).to(torch.bfloat16), atol=2.5e-2, rtol=2.5e-2
    )

    # 2) Routed MoE (`lut4_silver`, K=704) + BF16 Super Experts + Gold `lut5_sel` Shared Experts
    moe_prefix = "model.layers.0.mlp.experts"
    moe_spec = bl_cfg.spec_for_layer(moe_prefix)
    assert moe_spec.primitive is FormatPrimitive.LUT4_SILVER

    def _load_moe_gpu(
        *, tp_size: int = 1, tp_rank: int = 0, ep_size: int = 1, ep_rank: int = 0
    ) -> tuple[BitLoomFusedMoEMethod, Any]:
        m = BitLoomFusedMoEMethod(
            qcfg,
            moe_spec,
            prefix=moe_prefix,
            online_packing=False,
            k_group=64,
            activation="gelu_tanh",
        )
        lyr = torch.nn.Module()
        lyr.tp_size = tp_size
        lyr.tp_rank = tp_rank
        lyr.ep_size = ep_size
        lyr.ep_rank = ep_rank
        lyr.global_num_experts = 6
        with torch.device(device):
            m.create_weights(lyr, 6 // ep_size, 256, 704 // tp_size, torch.bfloat16)
        feed_offline_moe_weights(lyr, st, prefix=moe_prefix)
        m.process_weights_after_loading(lyr)
        return m, lyr

    m_gpu, lyr_gpu = _load_moe_gpu()
    assert lyr_gpu.bitloom_backbone_mode == "lut4_silver"
    assert lyr_gpu.bitloom_shared_mode == "lut5_sel"
    assert lyr_gpu.bitloom_w2_q_nib.shape == (4, 16, 11, 32, 4)

    # Build CPU reference layer for exact mathematical parity
    m_cpu = BitLoomFusedMoEMethod(
        qcfg, moe_spec, prefix=moe_prefix, online_packing=False, k_group=64, activation="gelu_tanh"
    )
    lyr_cpu = SimpleNamespace(ep_size=1, ep_rank=0, tp_size=1, tp_rank=0)
    m_cpu.create_weights(lyr_cpu, 6, 256, 704, torch.bfloat16)
    feed_offline_moe_weights(lyr_cpu, st, prefix=moe_prefix)
    m_cpu.process_weights_after_loading(lyr_cpu)

    torch.manual_seed(42)
    for m_tok in (1, 8, 32):
        x_gpu = torch.randn((m_tok, 256), dtype=torch.bfloat16, device=device)
        topk_ids = torch.randint(0, 6, (m_tok, 2), dtype=torch.int64, device=device)
        topk_w = torch.softmax(torch.randn((m_tok, 2), device=device), dim=-1)

        with torch.no_grad():
            y_gpu = m_gpu.apply(lyr_gpu, x_gpu, topk_w, topk_ids)
            y_ref = m_cpu.apply(lyr_cpu, x_gpu.cpu(), topk_w.cpu(), topk_ids.cpu()).to(device)
        torch.testing.assert_close(y_gpu, y_ref, atol=4e-2, rtol=4e-2)

    # 3) Forced A-FP8 routed path (`lut_mode=0`) parity on GPU
    clear_capability_cache()
    forced_cap = DeviceCapability(
        compute_capability=(8, 9),
        supports_fp8_tc=True,
        t_bf16_ms=1.2,
        t_fp8_ms=0.3,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=16,
        probe_wall_ms=0.5,
        afp8_routed_enable=True,
        afp8_routed_min_pairs=16,
        afp8_routed_min_pairs_per_expert=1.0,
    )
    x_pf = torch.randn((32, 256), dtype=torch.bfloat16, device=device)
    ids_pf = torch.randint(0, 6, (32, 2), dtype=torch.int64, device=device)
    w_pf = torch.softmax(torch.randn((32, 2), device=device), dim=-1)
    with (
        torch.no_grad(),
        mock.patch("bitloom_vllm.moe.probe_device_capability", return_value=forced_cap),
    ):
        lyr_gpu._bitloom_afp8_epoch = -999
        y_afp8 = m_gpu.apply(lyr_gpu, x_pf, w_pf, ids_pf)
        assert lyr_gpu._bitloom_afp8_routed_enable is True
    with torch.no_grad():
        y_ref_pf = m_cpu.apply(lyr_cpu, x_pf.cpu(), w_pf.cpu(), ids_pf.cpu()).to(device)
    cos = F.cosine_similarity(y_afp8.float().flatten(), y_ref_pf.float().flatten(), dim=0).item()
    assert cos > 0.995, f"A-FP8 cosine similarity too low: {cos}"
    clear_capability_cache()
    lyr_gpu._bitloom_afp8_epoch = -999

    # 4) TP=2 (`I=704 -> 352`) on GPU matches TP=1
    m_tp0, lyr_tp0 = _load_moe_gpu(tp_size=2, tp_rank=0)
    m_tp1, lyr_tp1 = _load_moe_gpu(tp_size=2, tp_rank=1)
    assert lyr_tp0.bitloom_w2_q_nib.shape == (4, 16, 6, 32, 4)
    assert lyr_tp1.bitloom_w2_q_nib.shape == (4, 16, 6, 32, 4)
    with torch.no_grad():
        y_tp1_gpu = m_gpu.apply(lyr_gpu, x_pf[:8], w_pf[:8], ids_pf[:8])
        y_tp2_gpu = (
            m_tp0.apply(lyr_tp0, x_pf[:8], w_pf[:8], ids_pf[:8]).float()
            + m_tp1.apply(lyr_tp1, x_pf[:8], w_pf[:8], ids_pf[:8]).float()
        ).to(torch.bfloat16)
    torch.testing.assert_close(y_tp2_gpu, y_tp1_gpu, atol=5e-2, rtol=5e-2)

    # 5) EP=2 on GPU matches EP=1
    m_ep0, lyr_ep0 = _load_moe_gpu(ep_size=2, ep_rank=0)
    m_ep1, lyr_ep1 = _load_moe_gpu(ep_size=2, ep_rank=1)
    with torch.no_grad():
        y_ep2_gpu = (
            m_ep0.apply(lyr_ep0, x_pf[:8], w_pf[:8], ids_pf[:8]).float()
            + m_ep1.apply(lyr_ep1, x_pf[:8], w_pf[:8], ids_pf[:8]).float()
        ).to(torch.bfloat16)
    torch.testing.assert_close(y_ep2_gpu, y_tp1_gpu, atol=4e-2, rtol=4e-2)

    # 6) CUDA Graph capture & route-mutated replay (5-tensor PrebuiltMoEGroups)
    s_x = torch.randn((8, 256), dtype=torch.bfloat16, device=device)
    s_ids = torch.tensor(
        [[0, 2], [2, 3], [3, 5], [5, 0], [0, 3], [2, 5], [3, 0], [5, 2]],
        dtype=torch.int64,
        device=device,
    )
    s_w = torch.full((8, 2), 0.5, dtype=torch.float32, device=device)

    with torch.no_grad():
        _ = m_gpu.apply(lyr_gpu, s_x, s_w, s_ids)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        s_out = m_gpu.apply(lyr_gpu, s_x, s_w, s_ids)
    torch.cuda.synchronize(device)

    # Replay with mutated routes including Super Experts (1 and 4)
    s_x.copy_(torch.randn((8, 256), dtype=torch.bfloat16, device=device))
    s_ids.copy_(
        torch.tensor(
            [[1, 4], [4, 0], [1, 2], [3, 4], [5, 1], [0, 1], [4, 5], [2, 4]],
            dtype=torch.int64,
            device=device,
        )
    )
    g.replay()
    torch.cuda.synchronize(device)

    with torch.no_grad():
        eager_mut = m_gpu.apply(lyr_gpu, s_x, s_w, s_ids)
    torch.testing.assert_close(s_out, eager_mut, atol=1e-2, rtol=1e-2)
