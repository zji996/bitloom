"""CPU-fast unit tests for Selectable E4M3 LUT5 Gate 1 algebra, byte ledger, and quantizers."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import bench.bench_lut5_sel_gate1 as g1  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Codebook V 0-ULP FP8 E4M3 & BF16 exactness
# ---------------------------------------------------------------------------


def test_lut5_codebook_v_0ulp_fp8_and_bf16_exactness() -> None:
    v_u8 = g1.parse_lut5_e4m3_bytes()
    assert v_u8.shape == (16, 16)
    assert v_u8.dtype == np.uint8

    res = g1.verify_codebook_exactness(v_u8)
    assert res["entries"] == 256
    assert res["all_positive_normal_finite"] is True
    assert res["strictly_increasing_rows"] is True
    assert res["fp8_bf16_0ulp_exact"] is True
    assert res["min_val"] == pytest.approx(0.6875)
    assert res["max_val"] == pytest.approx(448.0)

    # Zero-preserving codebook replaces only column 0 with 0x00 and keeps 1..15 intact.
    v_z0 = g1.make_lut5_z0_bytes(v_u8)
    assert np.all(v_z0[:, 0] == np.uint8(0x00))
    assert np.array_equal(v_z0[:, 1:], v_u8[:, 1:])

    # Verify branchless normal BF16 formula fails on 0x00 (maps to 0x3c00 = 2^-7)
    # whereas the zero-guarded formula maps +/-0x00 exactly to +/-0.0 in BF16.
    assert int(g1.e4m3_normal_u8_to_bf16_u16(np.array([0x00], dtype=np.uint8))[0]) == 0x3C00
    z_bf16 = g1.e4m3_z0_u8_to_bf16_u16(np.array([0x00, 0x80], dtype=np.uint8))
    assert z_bf16.tolist() == [0x0000, 0x8000]


# ---------------------------------------------------------------------------
# 2. Exhaustive 65,536 x 16 x 16 PRMT + LOP3 register-decode algebra check
# ---------------------------------------------------------------------------


def test_prmt_lop3_exhaustive_all_65536_x_16_x_16_states() -> None:
    res = g1.verify_prmt_lop3_exhaustive(include_zero=False)
    assert res["nibble_patterns"] == 65536
    assert res["codebooks"] == 16
    assert res["sign_patterns"] == 16
    assert res["total_4weight_packs_checked"] == 65536 * 16 * 16
    assert res["total_weights_checked"] == 65536 * 16 * 16 * 4
    assert res["fp8_bit_exact"] is True
    assert res["bf16_bit_exact"] is True


def test_prmt_lop3_exhaustive_z0_variant() -> None:
    res = g1.verify_prmt_lop3_exhaustive(include_zero=True)
    assert res["total_4weight_packs_checked"] == 65536 * 16 * 16
    assert res["fp8_bit_exact"] is True
    assert res["bf16_bit_exact"] is True


# ---------------------------------------------------------------------------
# 3. K=704 non-padded physical bpw accounting & partial-group handling
# ---------------------------------------------------------------------------


def test_physical_bpw_ledger_k704_zero_padding_and_partial_groups() -> None:
    # Gemma 4 MoE W2: N=2816, K=704, g=64 -> 704 = 11 * 64 divides EXACTLY (zero K padding!).
    w2 = g1.compute_tensor_physical_bytes(
        2816, 704, variant="lut5_sel", group_size=64, has_input_scale=True
    )
    assert w2["num_groups"] == 11
    assert w2["partial_last_group"] is False
    assert w2["mag_bytes"] == 2816 * 352
    assert w2["sign_bytes"] == 2816 * 88
    assert w2["group_meta_bytes"] == 2816 * 11 // 2
    assert w2["row_scale_bytes"] == 2816 * 4
    assert w2["input_scale_bytes"] == 704 * 2
    assert w2["total_bytes"] == 1_267_200
    assert w2["bpw"] == pytest.approx(
        5.0 + 4.0 / 64.0 + 32.0 / 704.0 + 16.0 / 2816.0, rel=0, abs=1e-9
    )
    # Must save > 60 KB per expert vs padded-to-768 K=256 Gold W2 (1,328,259 B avg).
    assert w2["total_bytes"] < 1_328_259

    # Gemma 4 MoE W13: N=1408, K=2816, g=64.
    w13 = g1.compute_tensor_physical_bytes(
        1408, 2816, variant="lut5_sel", group_size=64, has_input_scale=True
    )
    assert w13["bpw"] == pytest.approx(
        5.0 + 4.0 / 64.0 + 32.0 / 2816.0 + 16.0 / 1408.0, rel=0, abs=1e-9
    )

    # Combined W13 + W2 weighted bpw (~5.09470 bpw).
    comb_bpw = (w13["total_bytes"] + w2["total_bytes"]) * 8.0 / (w13["numel"] + w2["numel"])
    assert comb_bpw == pytest.approx(5.094697, abs=1e-5)

    # Dense Qwen3.5-4B gate/up (9216 x 2560, g=32) with absorbed input scale vs unabsorbed.
    q_abs = g1.compute_tensor_physical_bytes(
        9216, 2560, variant="lut5_sel", group_size=32, has_input_scale=False
    )
    q_unabs = g1.compute_tensor_physical_bytes(
        9216, 2560, variant="lut5_sel", group_size=32, has_input_scale=True
    )
    assert q_unabs["bpw"] == pytest.approx(5.139236, abs=1e-5)
    assert q_abs["total_bytes"] == q_unabs["total_bytes"] - 2 * 2560

    # Partial-group K % g != 0 (e.g. TP=2 shard K=352 with g=64, and odd K=705):
    # Payload is NEVER padded to 256 or to group_size.
    tp2 = g1.compute_tensor_physical_bytes(
        2816, 352, variant="lut5_sel", group_size=64, has_input_scale=True
    )
    assert tp2["num_groups"] == 6
    assert tp2["partial_last_group"] is True
    assert tp2["mag_bytes"] == 2816 * 176
    assert tp2["sign_bytes"] == 2816 * 44
    assert tp2["bpw"] < 5.20

    # INT5 g64 control: 5 + 8/64 + 32/K + 16/N.
    i5 = g1.compute_tensor_physical_bytes(
        1408, 2816, variant="int5_g64", group_size=64, has_input_scale=True
    )
    assert i5["group_meta_bytes"] == 1408 * 44
    assert i5["bpw"] == pytest.approx(5.125 + 32.0 / 2816.0 + 16.0 / 1408.0, rel=0, abs=1e-9)


# ---------------------------------------------------------------------------
# 4. Quantizer parity, partial-group safety, zero-slot & L2 refinement monotonicity
# ---------------------------------------------------------------------------


def test_numpy_quantizers_l2_refinement_monotonicity_and_partial_groups() -> None:
    rng = np.random.default_rng(42)
    # Test both exact multiple (K=128) and partial last group (K=100, K=704%64=0, K=352%64=32).
    for cols, g in ((128, 32), (100, 64), (160, 64)):
        rows = 24
        w = (rng.standard_normal((rows, cols)) * 0.04).astype(np.float32)
        # Inject realistic heavy-tail outliers (~6-7 sigma) + exact zero entries.
        w[0, 3] = 0.25
        w[5, 17] = -0.30
        w[:, 0] = 0.0
        col_scales = rng.uniform(0.7, 1.4, size=(cols,)).astype(np.float32)

        for zero_slot in (False, True):
            y_no_ref, st_no_ref = g1.quantize_dequantize_lut5_numpy(
                w, col_scales, group_size=g, zero_slot=zero_slot, refine_l2=False
            )
            y_ref, st_ref = g1.quantize_dequantize_lut5_numpy(
                w, col_scales, group_size=g, zero_slot=zero_slot, refine_l2=True
            )
            assert y_ref.shape == (rows, cols)
            assert np.all(np.isfinite(y_ref))
            # L2 refinement must NEVER increase per-row MSE or decrease aggregate SQNR.
            row_mse_pre = np.mean((w.astype(np.float64) - y_no_ref.astype(np.float64)) ** 2, axis=1)
            row_mse_post = np.mean((w.astype(np.float64) - y_ref.astype(np.float64)) ** 2, axis=1)
            assert np.all(row_mse_post <= row_mse_pre + 1e-12)
            assert st_ref["sqnr_db"] >= st_no_ref["sqnr_db"] - 1e-9
            assert st_ref["sqnr_db"] > 24.0
            if zero_slot:
                # Exact zero column must map to exact 0.0 under lut5_sel_z0.
                assert np.all(y_ref[:, 0] == 0.0)

        # INT5 g64 control: exact zero preservation & L2 refinement monotonicity.
        y5_pre, st5_pre = g1.quantize_dequantize_int5_g64_numpy(
            w, col_scales, group_size=64, refine_l2=False
        )
        y5_ref, st5_ref = g1.quantize_dequantize_int5_g64_numpy(
            w, col_scales, group_size=64, refine_l2=True
        )
        assert y5_ref.shape == (rows, cols)
        assert np.all(np.isfinite(y5_ref))
        assert np.all(y5_ref[:, 0] == 0.0)
        row_mse_pre5 = np.mean((w.astype(np.float64) - y5_pre.astype(np.float64)) ** 2, axis=1)
        row_mse_post5 = np.mean((w.astype(np.float64) - y5_ref.astype(np.float64)) ** 2, axis=1)
        assert np.all(row_mse_post5 <= row_mse_pre5 + 1e-12)
        assert st5_ref["sqnr_db"] >= st5_pre["sqnr_db"] - 1e-9
        assert st5_ref["sqnr_db"] > 23.0


def test_torch_vs_numpy_quantizer_parity_when_torch_available() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    w_np = (rng.standard_normal((16, 100)) * 0.05).astype(np.float32)
    w_np[2, 5] = 0.85
    w_np[:, 0] = 0.0
    c_np = rng.uniform(0.6, 1.8, size=(100,)).astype(np.float32)

    w_t = torch.from_numpy(w_np)
    c_t = torch.from_numpy(c_np)

    for zero_slot in (False, True):
        y_np, st_np = g1.quantize_dequantize_lut5_numpy(
            w_np, c_np, group_size=32, zero_slot=zero_slot, refine_l2=True
        )
        y_t, st_t = g1.quantize_dequantize_lut5_torch(
            w_t, c_t, group_size=32, zero_slot=zero_slot, refine_l2=True, chunk_rows=8
        )
        assert abs(st_t["sqnr_db"] - st_np["sqnr_db"]) < 1e-3
        assert np.max(np.abs(y_t.numpy() - y_np)) < 2e-5

    y5_np, st5_np = g1.quantize_dequantize_int5_g64_numpy(w_np, c_np, group_size=64, refine_l2=True)
    y5_t, st5_t = g1.quantize_dequantize_int5_g64_torch(
        w_t, c_t, group_size=64, refine_l2=True, chunk_rows=8
    )
    assert abs(st5_t["sqnr_db"] - st5_np["sqnr_db"]) < 1e-3
    assert np.max(np.abs(y5_t.numpy() - y5_np)) < 2e-5

    # Verify torch native float8_e4m3fn & bfloat16 match our pure-NumPy decoder bit-for-bit.
    v_u8 = g1.parse_lut5_e4m3_bytes()
    v_torch = torch.from_numpy(v_u8).view(torch.float8_e4m3fn).float()
    assert torch.equal(v_torch, v_torch.to(torch.float8_e4m3fn).float())
    assert torch.equal(v_torch, v_torch.bfloat16().float())
    assert np.array_equal(v_torch.numpy(), g1.decode_e4m3fn_u8_to_f32(v_u8))


def test_top_level_import_keeps_heavy_deps_deferred() -> None:
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
        "import bench.bench_lut5_sel_gate1\n"
        "heavy = [m for m in ('torch', 'transformers', 'safetensors', 'vllm')\n"
        "         if m in sys.modules]\n"
        "print(json.dumps(heavy))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True)
    assert json.loads(proc.stdout.strip()) == []


def test_classify_projection_family_covers_qwen_and_gemma() -> None:
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", model_slug="qwen35-4b"
        )
        == "GDN"
    )
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.3.self_attn.q_proj.weight", model_slug="qwen35-4b"
        )
        == "Attention"
    )
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.3.mlp.down_proj.weight", model_slug="qwen35-4b"
        )
        == "Dense MLP"
    )
    ltypes = ["sliding_attention", "full_attention"]
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.0.self_attn.q_proj.weight",
            model_slug="gemma4-26b",
            layer_types=ltypes,
        )
        == "Sliding-Attn"
    )
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.1.self_attn.q_proj.weight",
            model_slug="gemma4-26b",
            layer_types=ltypes,
        )
        == "Attention"
    )
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.0.experts.gate_up_proj", model_slug="gemma4-26b"
        )
        == "MoE W13"
    )
    assert (
        g1.classify_projection_family(
            "model.language_model.layers.0.experts.down_proj", model_slug="gemma4-26b"
        )
        == "MoE W2"
    )
    assert math.isfinite(g1.parse_lut5_e4m3_bytes().sum())
