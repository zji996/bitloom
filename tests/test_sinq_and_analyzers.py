"""Tests for SINQ normalization, escape_int6 encoder, entropy/QAT/MoE analyzers, and CLI."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
from bitloom_core.bitpack import (
    ESCAPE_INT7_LUT6,
    EscapeInt6BlockPack,
    expected_esc6_bytes,
    pack_escape_int6_matrix,
    unpack_escape_int6_matrix,
)
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ROW_SCALE,
    BitLoomConfig,
    FormatPrimitive,
)
from bitloom_packer.analyzers.entropy import (
    classify_layer_name,
    compute_shannon_entropy,
    compute_sqnr_db,
    probe_bf16_exponent_entropy,
    simulate_nvfp4_e2m1,
    simulate_rtn_int6,
    sweep_escape_int6,
)
from bitloom_packer.analyzers.moe_probe import (
    compute_moe_breakeven,
    select_super_experts_by_sensitivity,
)
from bitloom_packer.analyzers.qat_probe import probe_e2m1_ue8m0
from bitloom_packer.cli import main as cli_main
from bitloom_packer.encoders.checkpoint import (
    dequantize_packed_tensors,
    export_packed_layer,
    pack_escape_int6_numpy,
    pack_model_dir,
    unpack_escape_int6_numpy,
)
from bitloom_packer.encoders.escape_int6 import dequantize_escape_int6, quantize_escape_int6
from bitloom_packer.safetensors_io import iter_loaded_safetensors, iter_safetensors_entries
from bitloom_packer.transforms.sinq import (
    absorb_sinq_into_prev_linear,
    absorb_sinq_into_rmsnorm,
    compute_shared_col_scales,
    sinq_normalize,
)


def _float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE 754 BF16 uint16 (round-to-nearest-even)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    u32 = flat.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2").reshape(arr.shape)


def _write_bf16_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Write a valid binary BF16 .safetensors file using pure Python and return exact BF16 f32."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload_chunks: list[bytes] = []
    exact_bf16_f32: dict[str, np.ndarray] = {}
    offset = 0
    for name, arr in tensors.items():
        u16 = _float32_to_bf16_u16(arr)
        raw = u16.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        payload_chunks.append(raw)
        exact_bf16_f32[name] = (
            (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(arr.shape)
        )
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payload_chunks:
            fh.write(chunk)
    return exact_bf16_f32


def test_sinq_reduces_imbalance_and_reconstructs_exact() -> None:
    rng = np.random.default_rng(7)
    base = rng.laplace(scale=0.5, size=(128, 256)).astype(np.float32)
    row_mult = rng.lognormal(mean=0.0, sigma=0.8, size=(128, 1)).astype(np.float32)
    col_mult = rng.lognormal(mean=0.0, sigma=0.8, size=(1, 256)).astype(np.float32)
    w = base * row_mult * col_mult

    res = sinq_normalize(w, num_iters=10)
    assert res.imbalance_after < res.imbalance_before * 0.2
    assert res.imbalance_after < 1.25
    np.testing.assert_allclose(res.reconstruct(), w, rtol=1e-4, atol=1e-5)


def test_escape_int6_beats_nvfp4_sqnr_at_5p3_bpw() -> None:
    rng = np.random.default_rng(42)
    # Heavy-tail Laplace weights with mild channel imbalance
    w = (
        rng.laplace(scale=1.0 / math.sqrt(2.0), size=(256, 256))
        * rng.lognormal(mean=0.0, sigma=0.35, size=(1, 256))
    ).astype(np.float32)

    nvfp4_sqnr, nvfp4_bpw = simulate_nvfp4_e2m1(w, group_size=16)
    enc = quantize_escape_int6(w, logical_bits=6, escape_target=0.15, use_sinq=True)
    recon = dequantize_escape_int6(enc)

    assert nvfp4_bpw == 4.5
    assert 4.8 <= enc.effective_bpw_esc8 <= 5.50
    # For unit-variance Laplace at p_esc=0.15, Delta ~= 0.179 -> theoretical SQNR ~= 25.73 dB
    assert enc.sqnr_db >= nvfp4_sqnr + 4.5
    assert enc.sqnr_db >= 25.0
    assert recon.shape == w.shape


def test_heavy_tail_has_lower_entropy_than_gaussian_at_matched_step() -> None:
    rng = np.random.default_rng(123)
    lap = rng.laplace(scale=1.0 / math.sqrt(2.0), size=(256, 256)).astype(np.float32)
    gau = rng.standard_normal(size=(256, 256)).astype(np.float32)
    # Matched quantization step delta=0.12 -> heavy-tail Laplace must have strictly lower entropy
    q_lap = np.clip(np.rint(lap / 0.12), -31, 31).astype(np.int32)
    q_gau = np.clip(np.rint(gau / 0.12), -31, 31).astype(np.int32)
    assert compute_shannon_entropy(q_lap) < compute_shannon_entropy(q_gau)


def test_sweep_escape_int6_is_monotonic_in_bpw() -> None:
    rng = np.random.default_rng(11)
    w = rng.laplace(scale=0.7, size=(128, 128)).astype(np.float32)
    pts = sweep_escape_int6(w, escape_targets=(0.08, 0.15, 0.22))
    assert len(pts) == 3
    assert pts[0].effective_bpw_esc8 < pts[1].effective_bpw_esc8 < pts[2].effective_bpw_esc8


def test_qat_probe_detects_low_entropy_and_exponent_locality() -> None:
    rng = np.random.default_rng(99)
    # Skewed discrete E2M1 codes concentrated near 0 and +/-0.5..1.5
    probs = np.array([0.28, 0.16, 0.12, 0.06, 0.03, 0.01, 0.005, 0.002] * 2)
    probs /= probs.sum()
    codes = rng.choice(16, size=(64, 128), p=probs).astype(np.uint8)
    # Locally smooth UE8M0 exponents across consecutive k=32 blocks
    base_exp = rng.integers(120, 126, size=(64, 1))
    offsets = rng.integers(0, 3, size=(64, 4))
    exps = (base_exp + offsets).astype(np.uint8)

    rep = probe_e2m1_ue8m0(codes, exps, block_size=32)
    assert rep.e2m1_shannon_entropy < 3.6
    assert rep.k128_exp_delta_le3_ratio == 1.0
    assert rep.theoretical_lossless_bpw < 3.8


def test_moe_breakeven_and_super_expert_selection() -> None:
    # Matches the 256-choose-8 + 1 shared expert analysis in tmp
    rep = compute_moe_breakeven(
        num_routed_experts=256,
        top_k=8,
        shared_scale=1.0,
        num_super_experts=4,
        low_bits=4.0,
        high_bits=16.0,
    )
    assert math.isclose(rep.b1_active_bits_strategy_a, 48.0, rel_tol=1e-6)
    assert math.isclose(rep.b1_active_bits_strategy_b, 37.5, rel_tol=1e-6)
    assert 8.5 < rep.breakeven_concurrency < 9.5

    rng = np.random.default_rng(5)
    experts = [rng.standard_normal((64, 64)).astype(np.float32) for _ in range(16)]
    # Inject extreme outlier into expert 11 and expert 3
    experts[11][0, 0] = 45.0
    experts[3][5, 5] = -30.0
    top2 = select_super_experts_by_sensitivity(experts, max_super_experts=2)
    assert [idx for idx, _ in top2] == [11, 3]


def test_cli_simulate_inspect_and_moe_budget(tmp_path: Path, capsys) -> None:
    assert cli_main(["simulate", "--shape", "128x128", "--dist", "laplace"]) == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert sim_out["sinq"] is True
    assert len(sim_out["escape_int6_sweep"]) == 4

    npy_path = tmp_path / "layer.npy"
    np.save(npy_path, np.random.default_rng(0).laplace(size=(128, 128)).astype(np.float32))
    assert cli_main(["inspect", str(npy_path), "--escape-target", "0.15"]) == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert len(ins_out["tensors"]) == 1
    assert ins_out["tensors"][0]["escape_int6_sqnr_db"] > ins_out["tensors"][0]["nvfp4_sqnr_db"]

    assert cli_main(["moe-budget", "--experts", "256", "--top-k", "8", "--super-experts", "4"]) == 0
    moe_out = json.loads(capsys.readouterr().out)
    assert moe_out["b1_active_savings_pct"] > 0.0


def test_simulate_rtn_int6_baseline() -> None:
    rng = np.random.default_rng(17)
    w = rng.laplace(scale=0.5, size=(128, 256)).astype(np.float32)

    rtn_sqnr, rtn_bpw = simulate_rtn_int6(w)
    nv_sqnr, _ = simulate_nvfp4_e2m1(w, group_size=16)

    assert math.isclose(rtn_bpw, 6.0 + 16.0 / 256.0, rel_tol=1e-9)
    assert rtn_sqnr > nv_sqnr + 5.0
    assert 22.0 <= rtn_sqnr <= 40.0

    with pytest.raises(ValueError, match="2D matrix"):
        simulate_rtn_int6(np.ones(64, dtype=np.float32))


def test_probe_bf16_exponent_entropy() -> None:
    # Single exponent: all values in [1.0, 2.0) have BF16 exponent 127
    single = np.linspace(1.0, 1.99, 1024, dtype=np.float32).reshape(32, 32)
    rep_single = probe_bf16_exponent_entropy(single)
    assert rep_single.num_elements == 1024
    assert rep_single.unique_exponents == 1
    assert math.isclose(rep_single.exponent_shannon_entropy, 0.0, abs_tol=1e-9)
    assert math.isclose(rep_single.theoretical_lossless_bpw, 8.0, abs_tol=1e-9)
    assert math.isclose(rep_single.top4_exponent_coverage, 1.0, abs_tol=1e-9)

    # Exactly 4 equiprobable exponents -> H(exp) == 2.0, lossless bpw == 10.0
    four = np.tile(np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32), 256).reshape(32, 32)
    rep_four = probe_bf16_exponent_entropy(four)
    assert rep_four.unique_exponents == 4
    assert math.isclose(rep_four.exponent_shannon_entropy, 2.0, rel_tol=1e-6)
    assert math.isclose(rep_four.theoretical_lossless_bpw, 10.0, rel_tol=1e-6)
    assert math.isclose(rep_four.top4_exponent_coverage, 1.0, abs_tol=1e-9)

    # Realistic heavy-tail weights (like lm_head): concentrated exponent distribution (<12.5 bpw)
    rng = np.random.default_rng(23)
    w = rng.normal(loc=0.0, scale=0.02, size=(256, 256)).astype(np.float32)
    rep_w = probe_bf16_exponent_entropy(w)
    assert 4 <= rep_w.unique_exponents <= 32
    assert 8.5 < rep_w.theoretical_lossless_bpw < 12.5
    assert 0.5 < rep_w.top4_exponent_coverage <= 1.0


def test_classify_layer_name() -> None:
    cases = [
        ("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", "linear_attention"),
        ("model.language_model.layers.0.linear_attn.in_proj_ba.weight", "linear_attention"),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", "linear_attention"),
        ("model.language_model.layers.3.self_attn.q_proj.weight", "full_attention"),
        ("model.layers.1.self_attn.o_proj.weight", "full_attention"),
        ("model.language_model.layers.0.mlp.gate_proj.weight", "mlp"),
        ("model.language_model.layers.0.mlp.down_proj.weight", "mlp"),
        ("layers.0.feed_forward.w1.weight", "mlp"),
        ("model.layers.2.mlp.experts.7.up_proj.weight", "moe_expert"),
        ("model.layers.2.mlp.shared_expert.down_proj.weight", "moe_expert"),
        ("model.layers.2.mlp.gate.weight", "moe_expert"),
        ("model.layers.0.block_sparse_moe.experts.0.w2.weight", "moe_expert"),
        ("model.language_model.embed_tokens.weight", "embed_or_head"),
        ("lm_head.weight", "embed_or_head"),
        ("transformer.wte.weight", "embed_or_head"),
        ("model.visual.blocks.0.attn.qkv.weight", "vision"),
        ("model.visual.merger.mlp.0.weight", "vision"),
        ("visual.patch_embed.proj.weight", "vision"),
        ("vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight", "vision"),
        ("mtp.layers.0.eh_proj.weight", "other"),
        ("synthetic_matrix", "other"),
    ]
    for name, expected in cases:
        assert classify_layer_name(name) == expected, f"mismatch for {name}"


def test_bf16_safetensors_exact_decode_and_single_file_inspect(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(101)
    # Include exact BF16 boundary values alongside random Laplace weights
    mat = rng.laplace(scale=0.4, size=(64, 128)).astype(np.float32)
    mat[0, :8] = np.array([-6.5, -1.0, -0.015625, 0.0, 0.25, 1.0, 3.5, 12.0], dtype=np.float32)
    norm_1d = np.ones((128,), dtype=np.float32)

    st_path = tmp_path / "single.safetensors"
    expected = _write_bf16_safetensors(
        st_path,
        {
            "model.layers.0.self_attn.q_proj.weight": mat,
            "model.layers.0.input_layernorm.weight": norm_1d,
        },
    )

    entries = list(iter_safetensors_entries(st_path))
    loaded = {entry.name: arr for entry, arr in iter_loaded_safetensors(entries)}
    assert set(loaded) == set(expected)
    for key, ref in expected.items():
        assert loaded[key].dtype == np.float32
        assert np.array_equal(loaded[key], ref)

    assert cli_main(["inspect", str(st_path), "--escape-targets", "0.12,0.18"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["tensors"]) == 1
    t0 = out["tensors"][0]
    assert t0["tensor"] == "model.layers.0.self_attn.q_proj.weight"
    assert t0["layer_type"] == "full_attention"
    assert t0["dtype"] == "BF16"
    assert len(t0["escape_int6_sweep"]) == 2
    assert t0["rtn_int6_sqnr_db"] > t0["nvfp4_sqnr_db"]


def test_cli_inspect_multishard_bf16_dir_end_to_end(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(2026)

    def _heavy_tail(rows: int, cols: int) -> np.ndarray:
        base = rng.laplace(scale=0.6 / math.sqrt(cols), size=(rows, cols))
        col_scale = rng.lognormal(mean=0.0, sigma=0.45, size=(1, cols))
        return (base * col_scale).astype(np.float32)

    model_dir = tmp_path / "qwen3_5_mini"
    shard1_tensors = {
        "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight": _heavy_tail(64, 128),
        "model.language_model.layers.0.linear_attn.in_proj_ba.weight": _heavy_tail(32, 128),
        "model.language_model.layers.0.mlp.gate_proj.weight": _heavy_tail(128, 64),
        "model.language_model.layers.0.input_layernorm.weight": np.ones((128,), dtype=np.float32),
        "model.visual.blocks.0.attn.qkv.weight": _heavy_tail(64, 64),
    }
    shard2_tensors = {
        "model.language_model.layers.3.self_attn.q_proj.weight": _heavy_tail(64, 128),
        "model.language_model.layers.1.mlp.experts.0.up_proj.weight": _heavy_tail(64, 64),
        "lm_head.weight": _heavy_tail(128, 64),
    }

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    _write_bf16_safetensors(model_dir / s1_name, shard1_tensors)
    _write_bf16_safetensors(model_dir / s2_name, shard2_tensors)

    weight_map = {k: s1_name for k in shard1_tensors} | {k: s2_name for k in shard2_tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    json_out = tmp_path / "reports" / "qwen3_5_mini.json"
    md_out = tmp_path / "reports" / "qwen3_5_mini.md"
    rc = cli_main(
        [
            "inspect",
            str(model_dir),
            "--escape-targets",
            "0.10,0.15,0.22",
            "--ablate-no-sinq",
            "--output-json",
            str(json_out),
            "--output-md",
            str(md_out),
        ]
    )
    assert rc == 0
    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(json_out.read_text(encoding="utf-8"))
    assert stdout_report == file_report

    # Vision layer skipped by default, 1D norm ignored -> 6 inspected 2D language tensors
    assert file_report["skip_vision"] is True
    assert file_report["skipped_vision_tensors"] == 1
    assert file_report["ablate_no_sinq"] is True
    assert len(file_report["tensors"]) == 6

    summary = file_report["summary"]
    by_type = summary["by_layer_type"]
    assert set(by_type.keys()) == {
        "linear_attention",
        "full_attention",
        "mlp",
        "moe_expert",
        "embed_or_head",
    }
    assert by_type["linear_attention"]["num_tensors"] == 2
    assert summary["global"]["num_tensors"] == 6
    assert summary["global_excl_embed_head"]["num_tensors"] == 5
    assert summary["global"]["sinq_imbalance_reduction"] > 1.0
    assert len(summary["global"]["escape_int6_sweep"]) == 3
    assert len(summary["global"]["escape_int6_no_sinq_sweep"]) == 3

    md_text = md_out.read_text(encoding="utf-8")
    assert "# BitLoom Gate 1 Weight Inspection Report" in md_text
    assert "NVFP4 (bpw / SQNR)" in md_text
    assert "RTN-INT6 (bpw / SQNR)" in md_text
    assert "SINQ Imbalance" in md_text
    assert "BF16 Exp" in md_text
    assert "SINQ Ablation" in md_text
    for expected_row in (
        "linear_attention",
        "full_attention",
        "mlp",
        "moe_expert",
        "embed_or_head",
        "**Global (All)**",
        "**Global (excl. embed/head)**",
    ):
        assert expected_row in md_text

    # Re-run with --no-skip-vision and verify vision layer is included
    rc_vis = cli_main(
        [
            "inspect",
            str(model_dir),
            "--no-skip-vision",
            "--escape-targets",
            "0.15",
        ]
    )
    assert rc_vis == 0
    vis_report = json.loads(capsys.readouterr().out)
    assert vis_report["skipped_vision_tensors"] == 0
    assert len(vis_report["tensors"]) == 7
    assert "vision" in vis_report["summary"]["by_layer_type"]

    # Directory without model.safetensors.index.json falls back to sorted *.safetensors
    (model_dir / "model.safetensors.index.json").unlink()
    rc_glob = cli_main(["inspect", str(model_dir), "--escape-targets", "0.15", "--limit", "3"])
    assert rc_glob == 0
    glob_report = json.loads(capsys.readouterr().out)
    assert len(glob_report["tensors"]) == 3


def test_safetensors_without_torch_bf16_fallback(tmp_path: Path, monkeypatch) -> None:
    """When safetensors is installed without torch, BF16 falls back to pure-Python uint16<<16."""
    from bitloom_packer import safetensors_io

    mat = np.array([[1.0, -2.5], [0.125, -0.0625]], dtype=np.float32)
    st_path = tmp_path / "bf16_only.safetensors"
    expected = _write_bf16_safetensors(st_path, {"w": mat})

    class _FakeSafeOpen:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self) -> _FakeSafeOpen:
            return self

        def __exit__(self, *_args) -> None:
            return None

        def get_tensor(self, _name: str) -> np.ndarray:
            raise TypeError("data type 'bfloat16' not understood")

    class _FakeSafetensors:
        safe_open = _FakeSafeOpen

    def _fake_loader(name: str):
        if name == "safetensors":
            return _FakeSafetensors()
        return None

    monkeypatch.setattr(safetensors_io, "_load_optional_module", _fake_loader)
    entries = list(iter_safetensors_entries(st_path))
    loaded = {entry.name: arr for entry, arr in iter_loaded_safetensors(entries)}
    assert np.array_equal(loaded["w"], expected["w"])


def test_default_recipes_upgraded_to_logical_int7_t018() -> None:
    recipes_dir = (
        Path(__file__).resolve().parents[1]
        / "packages"
        / "packer"
        / "src"
        / "bitloom_packer"
        / "recipes"
    )
    for filename in (
        "ampere_wxa16_escape_int6.json",
        "ampere_moe_super_expert_wxa16.json",
    ):
        cfg = BitLoomConfig.from_json((recipes_dir / filename).read_text(encoding="utf-8"))
        assert cfg.default_layer_spec.primitive is FormatPrimitive.ESCAPE_INT6
        assert cfg.default_layer_spec.logical_bits == 7
        assert cfg.default_layer_spec.use_hadamard is False
        assert cfg.metadata["target_escape_rate"] == pytest.approx(0.18)


def test_sinq_absorb_into_rmsnorm_and_shared_col_scales_equivalence() -> None:
    rng = np.random.default_rng(314)
    batch, hidden = 16, 128
    x = rng.standard_normal((batch, hidden)).astype(np.float32)
    norm_weight = rng.uniform(0.5, 2.0, size=(hidden,)).astype(np.float32)

    col_mult = rng.lognormal(mean=0.0, sigma=0.7, size=(1, hidden)).astype(np.float32)
    w_single = (rng.laplace(scale=0.4, size=(96, hidden)) * col_mult).astype(np.float32)

    # Single-layer RMSNorm absorption (standard + zero-centered Qwen3.5/Gemma)
    res = sinq_normalize(w_single, num_iters=8)
    absorbed_norm = absorb_sinq_into_rmsnorm(norm_weight, res.col_scales)
    w_col_absorbed = res.row_scales[:, None] * res.normalized

    y_ref = (x * norm_weight) @ w_single.T
    y_abs = (x * absorbed_norm) @ w_col_absorbed.T
    np.testing.assert_allclose(y_abs, y_ref, rtol=1e-5, atol=1e-5)

    zc_offset = norm_weight - 1.0
    absorbed_zc = absorb_sinq_into_rmsnorm(zc_offset, res.col_scales, zero_centered=True)
    y_zc_ref = (x * (1.0 + zc_offset)) @ w_single.T
    y_zc_abs = (x * (1.0 + absorbed_zc)) @ w_col_absorbed.T
    np.testing.assert_allclose(y_zc_abs, y_zc_ref, rtol=1e-5, atol=1e-5)

    # Multi-way shared RMSNorm absorption (Q/K/V with distinct output dims)
    wq = (rng.laplace(scale=0.35, size=(128, hidden)) * col_mult).astype(np.float32)
    wk = (rng.laplace(scale=0.45, size=(64, hidden)) * col_mult).astype(np.float32)
    wv = (rng.laplace(scale=0.25, size=(64, hidden)) * col_mult).astype(np.float32)

    shared = compute_shared_col_scales([wq, wk, wv], num_iters=8)
    col_scales, per_layer = shared  # verify tuple unpacking as well as attribute access
    assert np.array_equal(col_scales, shared.col_scales)
    assert len(per_layer) == 3

    absorbed_shared_norm = absorb_sinq_into_rmsnorm(norm_weight, col_scales)
    for orig_w, (norm_i, row_scales_i), recon_i in zip(
        (wq, wk, wv), per_layer, shared.reconstruct(), strict=True
    ):
        np.testing.assert_allclose(recon_i, orig_w, rtol=1e-4, atol=1e-5)
        w_eff = row_scales_i[:, None] * norm_i
        y_orig = (x * norm_weight) @ orig_w.T
        y_fused = (x * absorbed_shared_norm) @ w_eff.T
        np.testing.assert_allclose(y_fused, y_orig, rtol=1e-5, atol=1e-5)


def test_sinq_absorb_into_prev_linear_and_activation_safety() -> None:
    rng = np.random.default_rng(2718)
    batch, d_in, d_mid, d_out = 12, 48, 96, 64
    x = rng.standard_normal((batch, d_in)).astype(np.float32)

    w_up = rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.2
    b_up = rng.standard_normal((d_mid,)).astype(np.float32) * 0.1
    w_gate = rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.2
    col_mult = rng.lognormal(mean=0.0, sigma=0.6, size=(1, d_mid)).astype(np.float32)
    w_down = (rng.laplace(scale=0.3, size=(d_out, d_mid)) * col_mult).astype(np.float32)

    sinq = sinq_normalize(w_down, num_iters=8)
    w_down_absorbed = sinq.row_scales[:, None] * sinq.normalized

    # 1. Pure linear path with and without bias
    w_prev_abs, b_prev_abs = absorb_sinq_into_prev_linear(w_up, b_up, sinq.col_scales)
    assert b_prev_abs is not None
    y_lin_ref = (x @ w_up.T + b_up) @ w_down.T
    y_lin_abs = (x @ w_prev_abs.T + b_prev_abs) @ w_down_absorbed.T
    np.testing.assert_allclose(y_lin_abs, y_lin_ref, rtol=1e-5, atol=1e-5)

    w_prev_nobias, b_none = absorb_sinq_into_prev_linear(w_up, None, sinq.col_scales)
    assert b_none is None
    np.testing.assert_allclose(
        (x @ w_prev_nobias.T) @ w_down_absorbed.T, (x @ w_up.T) @ w_down.T, rtol=1e-5, atol=1e-5
    )

    # 2. SwiGLU up_proj -> down_proj (gated_linear branch commutes with col_scales)
    gate_pre = x @ w_gate.T
    gate_act = gate_pre / (1.0 + np.exp(-gate_pre))  # SiLU(gate_proj(x))
    w_up_abs, b_up_abs = absorb_sinq_into_prev_linear(
        w_up, b_up, sinq.col_scales, activation="gated_linear"
    )
    assert b_up_abs is not None
    y_swiglu_ref = (gate_act * (x @ w_up.T + b_up)) @ w_down.T
    y_swiglu_abs = (gate_act * (x @ w_up_abs.T + b_up_abs)) @ w_down_absorbed.T
    np.testing.assert_allclose(y_swiglu_abs, y_swiglu_ref, rtol=1e-5, atol=1e-5)

    # 3. Positively homogeneous ReLU requires strictly positive col_scales
    w_relu_abs, b_relu_abs = absorb_sinq_into_prev_linear(
        w_up, b_up, sinq.col_scales, activation="relu"
    )
    assert b_relu_abs is not None
    y_relu_ref = np.maximum(x @ w_up.T + b_up, 0.0) @ w_down.T
    y_relu_abs = np.maximum(x @ w_relu_abs.T + b_relu_abs, 0.0) @ w_down_absorbed.T
    np.testing.assert_allclose(y_relu_abs, y_relu_ref, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="col_scales > 0"):
        absorb_sinq_into_prev_linear(w_up, None, -sinq.col_scales, activation="relu")

    # 4. Non-homogeneous activations are explicitly rejected
    for bad_act in ("silu", "gelu", "sigmoid", "tanh"):
        with pytest.raises(ValueError, match="non-homogeneous"):
            absorb_sinq_into_prev_linear(w_up, b_up, sinq.col_scales, activation=bad_act)


@pytest.mark.parametrize(
    ("rows", "cols", "k_group", "logical_bits"),
    [
        (1, 1, 256, 7),
        (3, 5, 128, 6),
        (7, 133, 128, 7),
        (64, 256, 256, 7),
        (65, 259, 256, 7),
        (130, 390, 128, 6),
        (130, 390, 256, 7),
    ],
)
def test_pack_escape_int6_numpy_bit_exact_with_core_oracle(
    rows: int, cols: int, k_group: int, logical_bits: int
) -> None:
    rng = np.random.default_rng(rows * 10000 + cols * 10 + logical_bits)
    q_max = (1 << (logical_bits - 1)) - 1
    esc_mask = rng.random((rows, cols)) < 0.22
    normal_vals = rng.integers(-7, 8, size=(rows, cols), dtype=np.int32)
    escaped_vals = rng.integers(-q_max, q_max + 1, size=(rows, cols), dtype=np.int32)
    q = np.where(esc_mask, escaped_vals, normal_vals).astype(np.int32)

    pack_np = pack_escape_int6_numpy(q, k_group=k_group, logical_bits=logical_bits)
    pack_ref = pack_escape_int6_matrix(q.tolist(), k_group=k_group, logical_bits=logical_bits)

    assert pack_np.main_plane == pack_ref.main_plane
    assert pack_np.escape_values == pack_ref.escape_values
    assert pack_np.block_escape_offsets == pack_ref.block_escape_offsets
    assert pack_np == pack_ref

    unpacked_np = unpack_escape_int6_numpy(pack_np)
    assert np.array_equal(unpacked_np, q)


def test_pack_escape_int6_numpy_extremes_and_validation() -> None:
    # Zero escapes (odd element count 15x137, non-divisible K tail)
    rng = np.random.default_rng(55)
    q_zero_esc = rng.integers(-7, 8, size=(15, 137), dtype=np.int32)
    p_zero_np = pack_escape_int6_numpy(q_zero_esc, k_group=128, logical_bits=7)
    p_zero_ref = pack_escape_int6_matrix(q_zero_esc.tolist(), k_group=128, logical_bits=7)
    assert p_zero_np == p_zero_ref
    assert p_zero_np.num_escapes == 0
    assert np.array_equal(unpack_escape_int6_numpy(p_zero_np), q_zero_esc)

    # All escapes (both INT6 and INT7 extremes including +/-63 and +/-8)
    q_all_esc = np.where((np.arange(19)[:, None] + np.arange(261)[None, :]) % 2 == 0, 63, -63)
    q_all_esc[0, 0] = 8
    q_all_esc[0, 1] = -8
    q_all_esc = q_all_esc.astype(np.int32)
    p_all_np = pack_escape_int6_numpy(q_all_esc, k_group=256, logical_bits=7)
    p_all_ref = pack_escape_int6_matrix(q_all_esc.tolist(), k_group=256, logical_bits=7)
    assert p_all_np == p_all_ref
    assert p_all_np.num_escapes == 19 * 261
    assert np.array_equal(unpack_escape_int6_numpy(p_all_np), q_all_esc)

    # Empty matrix matches core oracle
    p_empty_np = pack_escape_int6_numpy(np.empty((0, 0), dtype=np.int32), logical_bits=7)
    p_empty_ref = pack_escape_int6_matrix([], logical_bits=7)
    assert p_empty_np == p_empty_ref

    # Out-of-range rejection
    with pytest.raises(ValueError, match="exceeds logical INT6"):
        pack_escape_int6_numpy(np.array([[32, 0], [0, -1]], dtype=np.int32), logical_bits=6)
    with pytest.raises(ValueError, match="exceeds logical INT7"):
        pack_escape_int6_numpy(np.array([[64, 0], [0, -1]], dtype=np.int32), logical_bits=7)


def test_cli_pack_multishard_bf16_dir_true_sinq_absorption_and_complete_ckpt(
    tmp_path: Path, capsys
) -> None:
    rng = np.random.default_rng(777)

    def _heavy_tail(rows: int, cols: int) -> np.ndarray:
        base = rng.laplace(scale=0.6 / math.sqrt(cols), size=(rows, cols))
        col_scale = rng.lognormal(mean=0.0, sigma=0.45, size=(1, cols))
        return (base * col_scale).astype(np.float32)

    model_dir = tmp_path / "mini_qwen35_model"
    # Layer 0: Qwen3.5 linear_attn (in_proj_qkv + in_proj_z + out_proj) + SwiGLU MLP (gate/up/down)
    # Layer 1: Full self_attn (q/k/v + o_proj)
    shard1_tensors = {
        "model.language_model.layers.0.input_layernorm.weight": rng.uniform(
            -0.1, 0.4, size=(256,)
        ).astype(np.float32),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": _heavy_tail(192, 256),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": _heavy_tail(64, 256),
        "model.language_model.layers.0.linear_attn.out_proj.weight": _heavy_tail(256, 256),
        "model.language_model.layers.0.post_attention_layernorm.weight": rng.uniform(
            -0.2, 0.3, size=(256,)
        ).astype(np.float32),
        "model.language_model.layers.0.mlp.gate_proj.weight": _heavy_tail(512, 256),
        "model.language_model.layers.0.mlp.up_proj.weight": _heavy_tail(512, 256),
        "model.language_model.layers.0.mlp.down_proj.weight": _heavy_tail(256, 512),
        "model.visual.blocks.0.attn.qkv.weight": _heavy_tail(64, 64),
        "model.language_model.embed_tokens.weight": _heavy_tail(128, 256),
    }
    shard2_tensors = {
        "model.language_model.layers.1.input_layernorm.weight": rng.uniform(
            -0.1, 0.5, size=(256,)
        ).astype(np.float32),
        "model.language_model.layers.1.self_attn.q_proj.weight": _heavy_tail(256, 256),
        "model.language_model.layers.1.self_attn.k_proj.weight": _heavy_tail(64, 256),
        "model.language_model.layers.1.self_attn.v_proj.weight": _heavy_tail(64, 256),
        "model.language_model.layers.1.self_attn.o_proj.weight": _heavy_tail(256, 256),
        "model.language_model.norm.weight": np.ones((256,), dtype=np.float32),
        "lm_head.weight": _heavy_tail(128, 256),
    }

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    exact_s1 = _write_bf16_safetensors(model_dir / s1_name, shard1_tensors)
    exact_s2 = _write_bf16_safetensors(model_dir / s2_name, shard2_tensors)
    exact_all = exact_s1 | exact_s2

    weight_map = {k: s1_name for k in shard1_tensors} | {k: s2_name for k in shard2_tensors}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {"model_type": "qwen3_5_text", "hidden_size": 256},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"}, indent=2),
        encoding="utf-8",
    )

    out_dir = tmp_path / "packed_safetensors"
    rc = cli_main(["pack", str(model_dir), "--output-dir", str(out_dir), "--format", "safetensors"])
    assert rc == 0
    stdout_manifest = json.loads(capsys.readouterr().out)

    config_path = out_dir / "bitloom_config.json"
    hf_config_path = out_dir / "config.json"
    weights_path = out_dir / "model.bitloom.safetensors"
    manifest_path = out_dir / "pack_manifest.json"
    assert config_path.is_file()
    assert hf_config_path.is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert weights_path.is_file()
    assert manifest_path.is_file()

    # Check injected HF quantization_config
    hf_out = json.loads(hf_config_path.read_text(encoding="utf-8"))
    assert hf_out["model_type"] == "qwen3_5"
    assert hf_out["quantization_config"]["quant_method"] == "bitloom"
    assert hf_out["quantization_config"]["online_packing"] is False
    assert hf_out["quantization_config"]["k_group"] == 256

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stdout_manifest == manifest
    assert manifest["online_packing"] is False
    assert manifest["rmsnorm_zero_centered"] is True
    assert manifest["k_group"] == 256
    # 10 language 2D layers packed: 8 absorbed (in_proj_qkv, in_proj_z, gate, up, down, q, k, v)
    # and 2 unabsorbed (linear_attn.out_proj, self_attn.o_proj)
    assert manifest["summary"]["packed_layers"] == 10
    assert manifest["summary"]["absorbed_layers"] == 8
    assert manifest["summary"]["unabsorbed_layers"] == 2
    assert manifest["summary"]["skipped_layers"] == 3  # vision + embed_tokens + lm_head
    assert manifest["summary"]["passthrough_tensors"] == 7  # 4 norms + 3 retained 2D weights
    assert manifest["summary"]["compression_ratio_vs_bf16"] > 2.2
    assert manifest["summary"]["weighted_sqnr_db"] > 26.0

    # Truthful BitLoomConfig: default sinq_absorbed=True, unabsorbed o_proj/out_proj overridden
    cfg = BitLoomConfig.from_json(config_path.read_text(encoding="utf-8"))
    assert cfg.online_packing is False
    assert cfg.default_layer_spec.primitive is FormatPrimitive.ESCAPE_INT6
    assert cfg.default_layer_spec.k_group == 256
    assert cfg.default_layer_spec.sinq_absorbed is True
    assert (
        cfg.spec_for_layer("model.language_model.layers.1.self_attn.q_proj").sinq_absorbed is True
    )
    assert cfg.spec_for_layer("model.language_model.layers.0.mlp.down_proj").sinq_absorbed is True
    assert (
        cfg.spec_for_layer("model.language_model.layers.1.self_attn.o_proj").sinq_absorbed is False
    )
    assert (
        cfg.spec_for_layer("model.language_model.layers.0.linear_attn.out_proj").sinq_absorbed
        is False
    )
    assert cfg.spec_for_layer("lm_head").primitive is FormatPrimitive.BITMAP_BF16_FP8
    assert (
        cfg.spec_for_layer("model.language_model.embed_tokens").primitive
        is FormatPrimitive.BITMAP_BF16_FP8
    )

    # Load all tensors from exported model.bitloom.safetensors via pure-Python header/reader
    st_entries = {e.name: e for e in iter_safetensors_entries(weights_path)}
    st_loaded: dict[str, np.ndarray] = {}
    with weights_path.open("rb") as fh:
        for name, e in st_entries.items():
            begin, end = e.data_offsets
            fh.seek(e.data_start + begin)
            raw = fh.read(end - begin)
            if e.dtype == "U32":
                st_loaded[name] = np.frombuffer(raw, dtype="<u4").reshape(e.shape).copy()
            elif e.dtype == "I8":
                st_loaded[name] = np.frombuffer(raw, dtype=np.int8).reshape(e.shape).copy()
            else:
                from bitloom_packer.safetensors_io import decode_safetensor_bytes

                st_loaded[name] = decode_safetensor_bytes(raw, e.dtype, e.shape)

    # Retained passthrough weights exist verbatim in model.bitloom.safetensors
    for retained in (
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.norm.weight",
    ):
        assert retained in st_entries
        assert st_entries[retained].dtype == "BF16"
        np.testing.assert_array_equal(st_loaded[retained], exact_all[retained])
        assert f"{_strip_weight_suffix_test(retained)}.{TENSOR_SUFFIX_MAIN_PLANE}" not in st_entries

    by_prefix = {rec["prefix"]: rec for rec in manifest["layers"]}
    for rec in manifest["layers"]:
        prefix = rec["prefix"]
        rows, cols = rec["shape"]
        num_kb = (cols + 255) // 256
        mp_key = f"{prefix}.{TENSOR_SUFFIX_MAIN_PLANE}"
        ev_key = f"{prefix}.{TENSOR_SUFFIX_ESCAPE_VALUES}"
        bo_key = f"{prefix}.{TENSOR_SUFFIX_BLOCK_OFFSETS}"
        rs_key = f"{prefix}.{TENSOR_SUFFIX_ROW_SCALE}"
        is_key = f"{prefix}.{TENSOR_SUFFIX_INPUT_SCALE}"

        assert st_entries[mp_key].dtype == "U32"
        assert st_entries[mp_key].shape == (rows, num_kb, 32)
        assert st_entries[ev_key].dtype == "I8"
        assert st_entries[bo_key].dtype == "U32"
        assert st_entries[bo_key].shape == (rows * num_kb + 1,)
        assert st_entries[rs_key].dtype == "F32"
        assert st_entries[rs_key].shape == (rows,)
        assert int(st_loaded[bo_key][-1]) == int(st_loaded[ev_key].size)

        if rec["sinq_absorbed"]:
            assert is_key not in st_entries
        else:
            assert is_key in st_entries
            assert st_entries[is_key].dtype == "BF16"
            assert st_entries[is_key].shape == (cols,)

        # Cross-check bit-exact unpacking via bitloom_core.bitpack.EscapeInt6BlockPack
        core_pack = EscapeInt6BlockPack(
            rows=rows,
            cols=cols,
            k_group=256,
            logical_bits=7,
            main_plane=st_loaded[mp_key].astype("<u4").tobytes(),
            escape_values=st_loaded[ev_key].tobytes(),
            block_escape_offsets=tuple(int(v) for v in st_loaded[bo_key].tolist()),
        )
        _ = unpack_escape_int6_matrix(core_pack)

    assert by_prefix["model.language_model.layers.0.mlp.down_proj"]["absorbed_into"] == (
        "model.language_model.layers.0.mlp.up_proj.weight"
    )

    # End-to-end block forward parity with absorbed zero-centered Qwen3_5RMSNorm `(1.0 + weight)`!
    x_hidden = rng.standard_normal((16, 256)).astype(np.float32)

    def _qwen35_rmsnorm(h: np.ndarray, w_norm: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps)
        return (h / rms) * (1.0 + w_norm)

    # 1. Layer 1 Q/K/V shared absorption forward parity
    h_l1_orig = _qwen35_rmsnorm(
        x_hidden, exact_all["model.language_model.layers.1.input_layernorm.weight"]
    )
    h_l1_abs = _qwen35_rmsnorm(
        x_hidden, st_loaded["model.language_model.layers.1.input_layernorm.weight"]
    )
    for proj in ("q_proj", "k_proj", "v_proj"):
        pref = f"model.language_model.layers.1.self_attn.{proj}"
        w_orig = exact_all[f"{pref}.weight"]
        w_deq = dequantize_packed_tensors(
            pref, st_loaded, rows=w_orig.shape[0], cols=w_orig.shape[1], k_group=256, logical_bits=7
        )
        y_orig = h_l1_orig @ w_orig.T
        y_quant = h_l1_abs @ w_deq.T
        assert compute_sqnr_db(y_orig, y_quant) > 25.0

    # 2. Layer 0 full SwiGLU MLP (post_attention_layernorm -> gate/up -> silu(gate)*up -> down)
    h_mlp_orig = _qwen35_rmsnorm(
        x_hidden, exact_all["model.language_model.layers.0.post_attention_layernorm.weight"]
    )
    h_mlp_abs = _qwen35_rmsnorm(
        x_hidden, st_loaded["model.language_model.layers.0.post_attention_layernorm.weight"]
    )
    wg_orig = exact_all["model.language_model.layers.0.mlp.gate_proj.weight"]
    wu_orig = exact_all["model.language_model.layers.0.mlp.up_proj.weight"]
    wd_orig = exact_all["model.language_model.layers.0.mlp.down_proj.weight"]
    wg_q = dequantize_packed_tensors(
        "model.language_model.layers.0.mlp.gate_proj", st_loaded, rows=512, cols=256
    )
    wu_q = dequantize_packed_tensors(
        "model.language_model.layers.0.mlp.up_proj", st_loaded, rows=512, cols=256
    )
    wd_q = dequantize_packed_tensors(
        "model.language_model.layers.0.mlp.down_proj", st_loaded, rows=256, cols=512
    )
    g_orig = h_mlp_orig @ wg_orig.T
    g_q = h_mlp_abs @ wg_q.T
    assert compute_sqnr_db(g_orig, g_q) > 25.0
    mlp_y_orig = ((g_orig / (1.0 + np.exp(-g_orig))) * (h_mlp_orig @ wu_orig.T)) @ wd_orig.T
    mlp_up_down_q = ((g_orig / (1.0 + np.exp(-g_orig))) * (h_mlp_abs @ wu_q.T)) @ wd_q.T
    assert compute_sqnr_db(mlp_y_orig, mlp_up_down_q) > 23.0
    mlp_y_quant = ((g_q / (1.0 + np.exp(-g_q))) * (h_mlp_abs @ wu_q.T)) @ wd_q.T
    assert compute_sqnr_db(mlp_y_orig, mlp_y_quant) > 21.0

    # 3. Unabsorbed o_proj forward parity via its stored `.input_scale`
    wo_orig = exact_all["model.language_model.layers.1.self_attn.o_proj.weight"]
    wo_deq = dequantize_packed_tensors(
        "model.language_model.layers.1.self_attn.o_proj", st_loaded, rows=256, cols=256
    )
    assert compute_sqnr_db(x_hidden @ wo_orig.T, x_hidden @ wo_deq.T) > 25.0

    # Verify --limit, --k-group 128, and --logical-bits 6 CLI options (npz format)
    out_lim = tmp_path / "packed_limited"
    rc_lim = cli_main(
        [
            "pack",
            str(model_dir),
            "--output-dir",
            str(out_lim),
            "--logical-bits",
            "6",
            "--k-group",
            "128",
            "--escape-target",
            "0.15",
            "--limit",
            "2",
        ]
    )
    assert rc_lim == 0
    lim_manifest = json.loads(capsys.readouterr().out)
    assert lim_manifest["logical_bits"] == 6
    assert lim_manifest["k_group"] == 128
    assert lim_manifest["summary"]["packed_layers"] == 2
    lim_cfg = BitLoomConfig.from_json((out_lim / "bitloom_config.json").read_text("utf-8"))
    assert lim_cfg.default_layer_spec.logical_bits == 6
    assert lim_cfg.default_layer_spec.k_group == 128


def _strip_weight_suffix_test(name: str) -> str:
    return name[: -len(".weight")] if name.endswith(".weight") else name


def test_export_packed_layer_isolated_matrix_truthful_unabsorbed_sinq(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    w = rng.laplace(scale=0.3, size=(64, 128)).astype(np.float32)
    exported = export_packed_layer("layer0.proj.weight", w, logical_bits=7, escape_target=0.18)
    assert exported.prefix == "layer0.proj"
    assert exported.sinq_absorbed is False
    assert exported.has_input_scale is True
    assert exported.sqnr_db > 26.0
    recon = dequantize_packed_tensors(
        exported.prefix,
        exported.tensors,
        rows=64,
        cols=128,
        logical_bits=7,
    )
    assert compute_sqnr_db(w, recon) == pytest.approx(exported.sqnr_db, rel=1e-6)

    # Single isolated matrix in safetensors has no upstream norm -> marks sinq_absorbed=False
    st_in = tmp_path / "one.safetensors"
    _write_bf16_safetensors(st_in, {"model.layers.0.mlp.up_proj.weight": w})
    out_st = tmp_path / "out_st"
    manifest = pack_model_dir(st_in, out_st, output_format="safetensors")
    assert manifest["weights_file"] == "model.bitloom.safetensors"
    assert (out_st / "model.bitloom.safetensors").is_file()
    assert manifest["summary"]["absorbed_layers"] == 0
    assert manifest["summary"]["unabsorbed_layers"] == 1
    assert manifest["layers"][0]["sinq_absorbed"] is False
    assert manifest["layers"][0]["has_input_scale"] is True

    cfg = BitLoomConfig.from_json((out_st / "bitloom_config.json").read_text(encoding="utf-8"))
    assert cfg.online_packing is False
    assert cfg.default_layer_spec.sinq_absorbed is False
    assert cfg.spec_for_layer("model.layers.0.mlp.up_proj").sinq_absorbed is False

    out_entries = {
        e.name: e for e in iter_safetensors_entries(out_st / "model.bitloom.safetensors")
    }
    assert set(out_entries.keys()) == {
        "model.layers.0.mlp.up_proj.main_plane",
        "model.layers.0.mlp.up_proj.escape_values",
        "model.layers.0.mlp.up_proj.block_escape_offsets",
        "model.layers.0.mlp.up_proj.row_scale",
        "model.layers.0.mlp.up_proj.input_scale",
    }
    assert out_entries["model.layers.0.mlp.up_proj.main_plane"].dtype == "U32"
    assert out_entries["model.layers.0.mlp.up_proj.block_escape_offsets"].shape == (64 * 1 + 1,)
    assert out_entries["model.layers.0.mlp.up_proj.input_scale"].dtype == "BF16"


@pytest.mark.parametrize("logical_bits", [6, 7])
@pytest.mark.parametrize("k_group", [128, 256])
@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (7, 133), (65, 259), (130, 390)])
def test_pack_escape_int6_numpy_esc6_bit_exact_with_core_oracle(
    rows: int,
    cols: int,
    k_group: int,
    logical_bits: int,
) -> None:
    rng = np.random.default_rng(70000 + rows * 1000 + cols * 10 + logical_bits)
    esc_mask = rng.random((rows, cols)) < 0.22
    normal_vals = rng.integers(-7, 8, size=(rows, cols), dtype=np.int32)
    if logical_bits == 6:
        esc_pool = np.array(list(range(-32, -7)) + list(range(8, 32)), dtype=np.int32)
    else:
        esc_pool = np.array(ESCAPE_INT7_LUT6, dtype=np.int32)
    escaped_vals = esc_pool[rng.integers(0, esc_pool.size, size=(rows, cols))]
    q = np.where(esc_mask, escaped_vals, normal_vals).astype(np.int32)

    pack_np = pack_escape_int6_numpy(
        q, k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )
    pack_ref = pack_escape_int6_matrix(
        q.tolist(), k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )

    assert pack_np == pack_ref
    assert len(pack_np.escape_values) == expected_esc6_bytes(pack_np.num_escapes)
    unpacked_np = unpack_escape_int6_numpy(pack_np)
    assert np.array_equal(unpacked_np, q)


def test_cli_pack_and_encoder_escape_value_bits_6_safetensors_roundtrip(
    tmp_path: Path, capsys
) -> None:
    rng = np.random.default_rng(202606)
    w = (
        rng.laplace(scale=0.35, size=(128, 256))
        * rng.lognormal(mean=0.0, sigma=0.35, size=(1, 256))
    ).astype(np.float32)

    enc8 = quantize_escape_int6(
        w, logical_bits=7, escape_target=0.18, use_sinq=True, escape_value_bits=8
    )
    enc6 = quantize_escape_int6(
        w, logical_bits=7, escape_target=0.18, use_sinq=True, escape_value_bits=6
    )
    enc_int6_esc6 = quantize_escape_int6(
        w, logical_bits=6, escape_target=0.18, use_sinq=True, escape_value_bits=6
    )
    assert enc6.pack.escape_value_bits == 6
    assert enc6.sqnr_db > 25.5
    assert abs(enc6.sqnr_db - enc8.sqnr_db) < 0.50
    assert abs(enc6.sqnr_db - enc_int6_esc6.sqnr_db) < 0.50
    assert enc6.pack.effective_bpw() < enc8.pack.effective_bpw() - 0.30
    recon6 = dequantize_escape_int6(enc6)
    assert compute_sqnr_db(w, recon6) == pytest.approx(enc6.sqnr_db, rel=1e-6)

    # Heavy-tail outlier matrix (row-wise outliers > 63 * target_step without SINQ):
    # +-120 FP8-E4M3 LUT avoids q_max=31/63 step widening and beats both esc8 and int6_esc6!
    w_outlier = (rng.laplace(scale=0.05, size=(64, 256))).astype(np.float32)
    for r in range(64):
        w_outlier[r, (r * 7) % 256] = 5.0 * (1.0 if r % 2 == 0 else -1.0)
    out_enc8 = quantize_escape_int6(
        w_outlier, logical_bits=7, escape_target=0.18, use_sinq=False, escape_value_bits=8
    )
    out_enc6 = quantize_escape_int6(
        w_outlier, logical_bits=7, escape_target=0.18, use_sinq=False, escape_value_bits=6
    )
    out_int6_esc6 = quantize_escape_int6(
        w_outlier, logical_bits=6, escape_target=0.18, use_sinq=False, escape_value_bits=6
    )
    assert out_enc6.sqnr_db > out_enc8.sqnr_db + 3.0
    assert out_enc6.sqnr_db > out_int6_esc6.sqnr_db + 6.0

    st_in = tmp_path / "esc6_src.safetensors"
    exact = _write_bf16_safetensors(st_in, {"model.layers.0.mlp.up_proj.weight": w})
    out_dir = tmp_path / "esc6_out"
    rc = cli_main(
        [
            "pack",
            str(st_in),
            "--output-dir",
            str(out_dir),
            "--logical-bits",
            "7",
            "--escape-value-bits",
            "6",
            "--format",
            "safetensors",
        ]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["escape_value_bits"] == 6
    cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text("utf-8"))
    assert cfg.default_layer_spec.escape_value_bits == 6

    weights_path = out_dir / "model.bitloom.safetensors"
    st_entries = {e.name: e for e in iter_safetensors_entries(weights_path)}
    ev_entry = st_entries["model.layers.0.mlp.up_proj.escape_values"]
    assert ev_entry.dtype == "U8"
    assert ev_entry.shape[0] == expected_esc6_bytes(manifest["layers"][0]["num_escapes"])

    st_loaded: dict[str, np.ndarray] = {}
    with weights_path.open("rb") as fh:
        for name, e in st_entries.items():
            begin, end = e.data_offsets
            fh.seek(e.data_start + begin)
            raw = fh.read(end - begin)
            if e.dtype == "U32":
                st_loaded[name] = np.frombuffer(raw, dtype="<u4").reshape(e.shape).copy()
            elif e.dtype == "U8":
                st_loaded[name] = np.frombuffer(raw, dtype=np.uint8).reshape(e.shape).copy()
            else:
                from bitloom_packer.safetensors_io import decode_safetensor_bytes

                st_loaded[name] = decode_safetensor_bytes(raw, e.dtype, e.shape)

    deq = dequantize_packed_tensors(
        "model.layers.0.mlp.up_proj",
        st_loaded,
        rows=128,
        cols=256,
        logical_bits=7,
    )
    assert compute_sqnr_db(exact["model.layers.0.mlp.up_proj.weight"], deq) == pytest.approx(
        manifest["layers"][0]["sqnr_db"], abs=1e-2
    )
