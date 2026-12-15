"""CPU-fast unit tests for 64-Profile Shared-Selector E4M3 LUT4 Gate 1 algebra, ledger & codecs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import bench.bench_lut4_shared_silver_gate1 as s1  # noqa: E402
import bench.bench_lut5_sel_gate1 as g1  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Codebook V (64x8 = 512 B) SHA-256, positive-normal E4M3 & 0-ULP BF16 check
# ---------------------------------------------------------------------------


def test_lut4_codebook_sha256_and_positive_normal_e4m3() -> None:
    v_u8 = s1.parse_lut4_e4m3_bytes()
    assert v_u8.shape == (64, 8)
    assert v_u8.dtype == np.uint8
    assert v_u8.nbytes == 512

    res = s1.verify_lut4_codebook_exactness(v_u8)
    assert res["entries"] == 512
    assert res["shape"] == [64, 8]
    assert res["sha256"] == "c0fab901448bbb49a4f95a808de894c86a17d7c257c7ed4656cda0881dc011eb"
    assert res["min_u8_hex"] == "0x38"
    assert res["max_u8_hex"] == "0x76"
    assert res["min_val"] == pytest.approx(1.0)
    assert res["max_val"] == pytest.approx(224.0)
    assert res["all_positive_normal_finite"] is True
    assert res["strictly_increasing_rows"] is True
    assert res["fp8_bf16_0ulp_exact"] is True


# ---------------------------------------------------------------------------
# 2. Exhaustive 64 x 65,536 (16,777,216 weights) PRMT + LOP3 bit-exact decode
# ---------------------------------------------------------------------------


def test_lut4_prmt_lop3_exhaustive_16777216_weights_fp8_and_bf16() -> None:
    res = s1.verify_lut4_prmt_lop3_exhaustive()
    assert res["profiles"] == 64
    assert res["nibble_patterns"] == 65536
    assert res["total_4weight_packs_checked"] == 64 * 65536
    assert res["total_weights_checked"] == 16_777_216
    assert res["fp8_bit_exact"] is True
    assert res["bf16_bit_exact"] is True


# ---------------------------------------------------------------------------
# 3. MMA interleaved g=16 grouping parity with lut5_sel_ckpt._HALF_COL_MAP
# ---------------------------------------------------------------------------


def test_mma_interleaved_g16_matches_lut5_half_col_map() -> None:
    from bitloom_packer.encoders.lut5_sel_ckpt import _HALF_COL_MAP

    group_a_from_ckpt = tuple(sorted(int(x) for x in _HALF_COL_MAP[0:2].reshape(-1)))
    group_b_from_ckpt = tuple(sorted(int(x) for x in _HALF_COL_MAP[2:4].reshape(-1)))
    assert s1.MMA_GROUP_A_OFFSETS == group_a_from_ckpt
    assert s1.MMA_GROUP_B_OFFSETS == group_b_from_ckpt

    # Verify our (num_k32, 4, 8) involution permutation yields the exact same Group A / B sets.
    cols32 = np.arange(32, dtype=np.int64)
    mma = cols32.reshape(1, 4, 8)[:, s1._MMA_CHUNK_PERM, :].reshape(2, 16)
    assert tuple(int(x) for x in mma[0]) == s1.MMA_GROUP_A_OFFSETS
    assert tuple(int(x) for x in mma[1]) == s1.MMA_GROUP_B_OFFSETS
    # Involution restores original order identically.
    restored = mma.reshape(1, 4, 8)[:, s1._MMA_CHUNK_PERM, :].reshape(32)
    assert np.array_equal(restored, cols32)


# ---------------------------------------------------------------------------
# 4. Physical byte ledger accounting (`lut4_ind6` vs `lut4_shared11`)
# ---------------------------------------------------------------------------


def test_lut4_physical_byte_ledger_tiles_and_k704_zero_padding() -> None:
    # Canonical N16 x K64 MMA tile:
    #   lut4_ind6:     48 B selectors, 4.375 bpw payload+sel
    #   lut4_shared11: 44 B selectors, 4.34375 bpw payload+sel
    t_ind6 = s1.compute_lut4_physical_bytes(16, 64, mode="lut4_ind6")
    assert t_ind6["payload_bytes"] == 16 * 32
    assert t_ind6["selector_bytes"] == 48
    assert t_ind6["row_scale_bytes"] == 64
    assert t_ind6["input_scale_bytes"] == 0
    assert t_ind6["payload_plus_sel_bpw"] == pytest.approx(4.375, abs=1e-12)

    t_sh11 = s1.compute_lut4_physical_bytes(16, 64, mode="lut4_shared11")
    assert t_sh11["payload_bytes"] == 16 * 32
    assert t_sh11["selector_bytes"] == 44
    assert t_sh11["row_scale_bytes"] == 64
    assert t_sh11["input_scale_bytes"] == 0
    assert t_sh11["payload_plus_sel_bpw"] == pytest.approx(4.34375, abs=1e-12)

    # Gemma 4 MoE W2 (N=2816, K=704 = 22 * 32 -> exact zero K padding!)
    w2_sh11 = s1.compute_lut4_physical_bytes(2816, 704, mode="lut4_shared11")
    assert w2_sh11["num_k32"] == 22
    assert w2_sh11["partial_last_k32"] is False
    assert w2_sh11["payload_bytes"] == 2816 * 352
    assert w2_sh11["selector_bytes"] == (2816 * 22 * 11) // 8
    assert w2_sh11["row_scale_bytes"] == 2816 * 4
    assert w2_sh11["bpw"] == pytest.approx(4.34375 + 32.0 / 704.0, abs=1e-9)

    # Gemma 4 MoE W13 (N=1408, K=2816)
    w13_sh11 = s1.compute_lut4_physical_bytes(1408, 2816, mode="lut4_shared11")
    assert w13_sh11["bpw"] == pytest.approx(4.34375 + 32.0 / 2816.0, abs=1e-9)

    # Qwen3.5-4B dense gate/up (N=9216, K=2560) with lut4_ind6
    q_ind6 = s1.compute_lut4_physical_bytes(9216, 2560, mode="lut4_ind6")
    assert q_ind6["bpw"] == pytest.approx(4.375 + 32.0 / 2560.0, abs=1e-9)

    # Partial K % 32 != 0 (e.g., K=100) does not pad payload to 256 or 128.
    p_sh11 = s1.compute_lut4_physical_bytes(24, 100, mode="lut4_shared11")
    assert p_sh11["partial_last_k32"] is True
    assert p_sh11["payload_bytes"] == 24 * 50
    assert p_sh11["num_k32"] == 4
    assert p_sh11["selector_bytes"] == (24 * 4 * 11 + 7) // 8


# ---------------------------------------------------------------------------
# 5. Codec round-trip, lut4_ind6 vs lut4_shared11 dominance & L2 monotonicity
# ---------------------------------------------------------------------------


def test_lut4_codec_roundtrip_ind6_vs_shared11_and_l2_monotonicity() -> None:
    rng = np.random.default_rng(2026)
    for cols in (64, 100, 128):
        rows = 20
        w = (rng.standard_normal((rows, cols)) * 0.04).astype(np.float32)
        w[0, 5] = 0.35
        w[3, 19] = -0.28
        w[7, :] = 0.0  # all-zero row edge case

        y_ind_pre, st_ind_pre = s1.quantize_dequantize_lut4_numpy(
            w, mode="lut4_ind6", refine_l2=False
        )
        y_ind, st_ind = s1.quantize_dequantize_lut4_numpy(
            w, mode="lut4_ind6", refine_l2=True, return_packed=True
        )
        y_sh_pre, st_sh_pre = s1.quantize_dequantize_lut4_numpy(
            w, mode="lut4_shared11", refine_l2=False
        )
        y_sh, st_sh = s1.quantize_dequantize_lut4_numpy(
            w, mode="lut4_shared11", refine_l2=True, return_packed=True
        )

        # Bit-exact pack/unpack round-trip & exact physical byte count parity.
        for mode, y_ref, st in (("lut4_ind6", y_ind, st_ind), ("lut4_shared11", y_sh, st_sh)):
            packed = st["packed"]
            phys = s1.compute_lut4_physical_bytes(rows, cols, mode=mode)
            assert packed["payload"].nbytes == phys["payload_bytes"]
            assert packed["selectors"].nbytes == phys["selector_bytes"]
            assert packed["row_scales"].nbytes == phys["row_scale_bytes"]
            y_unpacked = s1.unpack_lut4_reference_numpy(packed)
            assert np.array_equal(y_unpacked, y_ref)

        # L2 refinement never increases row MSE.
        for y_pre, y_post, st_pre, st_post in (
            (y_ind_pre, y_ind, st_ind_pre, st_ind),
            (y_sh_pre, y_sh, st_sh_pre, st_sh),
        ):
            mse_pre = np.mean((w.astype(np.float64) - y_pre.astype(np.float64)) ** 2, axis=1)
            mse_post = np.mean((w.astype(np.float64) - y_post.astype(np.float64)) ** 2, axis=1)
            assert np.all(mse_post <= mse_pre + 1e-12)
            assert st_post["sqnr_db"] >= st_pre["sqnr_db"] - 1e-9
            assert st_post["sqnr_db"] > 21.0
            assert np.all(y_post[7, :] == 0.0)

        # Before L2 refinement, unconstrained ind6 must have <= per-row MSE vs shared11.
        mse_ind_pre = np.mean((w.astype(np.float64) - y_ind_pre.astype(np.float64)) ** 2, axis=1)
        mse_sh_pre = np.mean((w.astype(np.float64) - y_sh_pre.astype(np.float64)) ** 2, axis=1)
        assert np.all(mse_ind_pre <= mse_sh_pre + 1e-10)
        assert st_ind["sqnr_db"] >= st_sh["sqnr_db"] - 0.05


# ---------------------------------------------------------------------------
# 6. PyTorch (+ Triton CUDA if available) vs NumPy parity & native FP8/BF16 check
# ---------------------------------------------------------------------------


def test_lut4_torch_vs_numpy_parity_when_torch_available() -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(77)
    w_np = (rng.standard_normal((16, 100)) * 0.05).astype(np.float32)
    w_np[2, 5] = 0.65
    w_np[4, 29] = -0.50
    w_t = torch.from_numpy(w_np)

    for mode in ("lut4_ind6", "lut4_shared11"):
        y_np, st_np = s1.quantize_dequantize_lut4_numpy(w_np, mode=mode, refine_l2=True)
        y_cpu, st_cpu = s1.quantize_dequantize_lut4_torch(
            w_t, mode=mode, refine_l2=True, chunk_rows=8, use_triton=False
        )
        assert abs(st_cpu["sqnr_db"] - st_np["sqnr_db"]) < 1e-3
        assert np.max(np.abs(y_cpu.numpy() - y_np)) < 2e-5

        if torch.cuda.is_available():
            w_gpu = w_t.cuda()
            y_gpu, st_gpu = s1.quantize_dequantize_lut4_torch(
                w_gpu, mode=mode, refine_l2=True, chunk_rows=8, use_triton=True
            )
            assert abs(st_gpu["sqnr_db"] - st_np["sqnr_db"]) < 1e-3
            assert np.max(np.abs(y_gpu.cpu().numpy() - y_np)) < 2e-5

    # Native torch float8_e4m3fn & bfloat16 match our pure-NumPy decoder bit-for-bit.
    v_u8 = s1.parse_lut4_e4m3_bytes()
    v_torch = torch.from_numpy(v_u8).view(torch.float8_e4m3fn).float()
    assert torch.equal(v_torch, v_torch.to(torch.float8_e4m3fn).float())
    assert torch.equal(v_torch, v_torch.bfloat16().float())
    assert np.array_equal(v_torch.numpy(), g1.decode_e4m3fn_u8_to_f32(v_u8))


# ---------------------------------------------------------------------------
# 7. Keep heavy ML dependencies deferred at module import time
# ---------------------------------------------------------------------------


def test_top_level_import_keeps_heavy_deps_deferred() -> None:
    probe = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
        "import bench.bench_lut4_shared_silver_gate1\n"
        "heavy = [m for m in ('torch', 'transformers', 'safetensors', 'vllm', 'triton')\n"
        "         if m in sys.modules]\n"
        "print(json.dumps(heavy))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True)
    assert json.loads(proc.stdout.strip()) == []
