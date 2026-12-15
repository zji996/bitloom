"""W080 `qat_mxfp4` P0 microarchitecture regression & 0-ULP parity test suite.

Runs pure-Python/CPU checks in `.venv` (zero top-level `torch` import, compatible with
Open-Core stripped `csrc/`-free export), and executes exhaustive GPU 0-ULP verification
when PyTorch + SM>=80 CUDA GPU are available:
- Exhaustive 16 E2M1 nibbles x 256 UE8M0 scales (incl. `0, 1, 253, 254, 255=NaN`) for
  both v1 (`qat_mxfp4`) and v2 (`qat_mxfp4_v2`, zero-escape Top-7 & with-escape).
- All GEMV warp tiers (`1/2/3/4/7` warps, `M=1,2,3`, `USE_LUT` Variant A & Variant B),
  Small-M TC (`M=8,16,24`), and `sm_count`-driven Prefill TC (`M=24,64,128,256,512`).
- Target & mainstream shapes across `K in {1024, 2048, 2816, 3072, 4096, 7168}` and
  `N in {512, 4096, 8192, 12288}`, plus CUDAGraph capture/replay parity.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution in gpu-venv without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.format_v2 import (  # noqa: E402
    dequantize_qat_mxfp4_v2_to_bf16_bits,
    pack_qat_mxfp4_v2_matrix,
)
from bitloom_core.mxfp4 import (  # noqa: E402
    BF16_QUIET_NAN_BITS,
    MXFP4_GROUP_SIZE,
    dequantize_mxfp4_to_bf16_bits,
    pack_mxfp4_matrix,
)
from bitloom_kernels.qat_mxfp4_cuda import csrc_qat_mxfp4_dir  # noqa: E402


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


def _bf16_ulp_diff(a: object, b: object, ref_f32: object | None = None) -> int:
    import torch  # noqa: PLC0415

    au = a.contiguous().view(torch.uint16).to(torch.int32)
    bu = b.contiguous().view(torch.uint16).to(torch.int32)
    ao = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    diff = (ao - bo).abs()
    if ref_f32 is not None:
        rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
        significant = ref_f32.abs() > (1e-3 * rms)
        return int(diff[significant].max().item()) if bool(significant.any().item()) else 0
    return int(diff.max().item())


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


# ---------------------------------------------------------------------------
# Pure-CPU contract & reference tests (always run in `.venv` & Open-Core export)
# ---------------------------------------------------------------------------


def test_w080_core_4096_codeword_v1_v2_bit_exact() -> None:
    """Verify all 16 E2M1 nibbles x 256 UE8M0 scales (incl. 0/1/253/254/255) match v1 == v2."""
    nibbles = [[c & 0xF for c in range(MXFP4_GROUP_SIZE)] for _ in range(256)]
    scales = [[e] for e in range(256)]
    pack_v1 = pack_mxfp4_matrix(nibbles, scales)
    pack_v2 = pack_qat_mxfp4_v2_matrix(nibbles, scales)

    bits_v1 = dequantize_mxfp4_to_bf16_bits(pack_v1)
    bits_v2 = dequantize_qat_mxfp4_v2_to_bf16_bits(pack_v2)
    assert bits_v1 == bits_v2
    assert all(b == BF16_QUIET_NAN_BITS for b in bits_v1[255])


def test_w080_csrc_p0_optimizations_present() -> None:
    """Verify W080 P0/P1 microarchitectural invariants in csrc when present (private repo)."""
    src_dir = csrc_qat_mxfp4_dir()
    if not src_dir.is_dir():
        return

    kernels_h = (src_dir / "qat_mxfp4_kernels.cuh").read_text(encoding="utf-8")
    v2_h = (src_dir / "qat_mxfp4_v2_kernels.cuh").read_text(encoding="utf-8")
    cuda_cu = (src_dir / "qat_mxfp4_cuda.cu").read_text(encoding="utf-8")

    # Item 1: conditional LUT guard for TM=2/3 (no dead LUT init on short-K, LUT fast path on >=3w)
    assert "constexpr bool USE_LUT" in kernels_h
    assert "if constexpr (USE_LUT)" in kernels_h
    assert "mxfp4_tc_min_blocks" in kernels_h

    # Item 2: 2-warp (num_groups <= 64) and 3-warp (num_groups <= 96) dispatch in v1 & v2
    assert "num_groups <= 64" in cuda_cu
    assert "num_groups <= 96" in cuda_cu
    assert "launch_gemv_cp16<TM, 2>" in cuda_cu
    assert "launch_gemv_cp16<TM, 3>" in cuda_cu
    assert "launch_v2_gemv_cp16<TM, 2>" in cuda_cu
    assert "launch_v2_gemv_cp16<TM, 3>" in cuda_cu

    # Item 3: grid vs sm_count dispatch + Split-K workspace guardrail (no hardcoded N>=12288 cliff)
    assert "N >= 12288" not in cuda_cu
    assert "ws_ok" in cuda_cu
    assert "launch_tc_smallm<3, 8, 2>" in cuda_cu

    # Item 4: v2 dual-32b register PRMT multi-scale decode
    assert "lookup_ue8m0_top7_prmt2" in v2_h
    assert "lookup_ue8m0_top7_prmt4" in v2_h
    assert "prmt.b32" in v2_h


# ---------------------------------------------------------------------------
# GPU 0-ULP & full-shape parity tests (RTX 3080 / SM>=80)
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w080_v1_exhaustive_4096_codewords_all_paths_0ulp() -> None:
    """Bit-exact 0-ULP check of all 16 E2M1 x 256 UE8M0 across every v1 GEMV & TC path."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
    )

    device = torch.device("cuda:0")

    # 1. Exhaustive 16 nibbles x 255 finite UE8M0 scales across ALL GEMV warp tiers:
    #    K=1024 (1w), K=2048 (2w, Variant A no-LUT for M=2/3), K=2816 (3w, Variant B LUT),
    #    K=3072 (3w), K=4096 (4w, Variant B LUT), K=7168 (7w for M=1, 4w for M=2/3).
    for k_cols in (1024, 2048, 2816, 3072, 4096, 7168):
        num_g = k_cols // 32
        # Build [255, k_cols]: row e uses scale e in group 0 and edge/normal scales across groups
        nibs_np = np.zeros((255, k_cols), dtype=np.uint8)
        nibs_np[:, :32] = np.arange(32, dtype=np.uint8) & 0xF
        # Also place nibbles 0..15 in the last group to exercise the final warp/iteration
        nibs_np[:, -32:] = (np.arange(32, dtype=np.uint8) + 7) & 0xF

        sc_np = np.full((255, num_g), 127, dtype=np.uint8)
        sc_np[:, 0] = np.arange(255, dtype=np.uint8)
        sc_np[:, -1] = np.arange(255, dtype=np.uint8)[::-1]

        w = pack_qat_mxfp4_for_gpu(
            torch.from_numpy(nibs_np).to(device),
            torch.from_numpy(sc_np).to(device),
        )
        ref_bf16 = dequantize_qat_mxfp4_to_bf16(w)
        ref_i16 = ref_bf16.view(torch.int16)

        # Probe columns [0..15] and [k_cols-16..k_cols-1] in chunks of M=1, 2, 3
        probe_cols = list(range(16)) + list(range(k_cols - 16, k_cols))
        for m in (1, 2, 3):
            for idx in range(0, len(probe_cols), m):
                cols_slice = probe_cols[idx : idx + m]
                cur_m = len(cols_slice)
                x = torch.zeros((cur_m, k_cols), dtype=torch.bfloat16, device=device)
                for r_i, c_i in enumerate(cols_slice):
                    x[r_i, c_i] = 1.0
                y = qat_mxfp4_gemm(x, w)  # [cur_m, 255]
                got_i16 = y.T.contiguous().view(torch.int16)
                exp_i16 = ref_i16[:, cols_slice].contiguous()
                assert torch.equal(got_i16, exp_i16), (
                    f"v1 0-ULP mismatch at K={k_cols}, M={cur_m}, cols={cols_slice}"
                )

        # Also test TC paths (M=8, 16, 24, 64, 128) on K % 256 == 0
        if k_cols % 256 == 0 and k_cols <= 4096:
            for m in (8, 16, 24, 64, 128):
                # Make first 16 rows select cols 0..15, rest select last group cols
                x = torch.zeros((m, k_cols), dtype=torch.bfloat16, device=device)
                sel = []
                for r_i in range(m):
                    c_i = r_i if r_i < 16 else (k_cols - 16 + (r_i % 16))
                    x[r_i, c_i] = 1.0
                    sel.append(c_i)
                y = qat_mxfp4_gemm(x, w)
                got_i16 = y.T.contiguous().view(torch.int16)
                exp_i16 = ref_i16[:, sel].contiguous()
                assert torch.equal(got_i16, exp_i16), f"v1 TC 0-ULP mismatch at K={k_cols}, M={m}"

    # 2. Verify UE8M0 = 255 (OCP NaN) across M=1, 2, 3, 8, 24, 64 at K=2048 & K=4096
    for k_cols in (2048, 4096):
        nibs_nan = torch.from_numpy(np.tile(np.arange(16, dtype=np.uint8), (32, k_cols // 16))).to(
            device
        )
        sc_nan = torch.full((32, k_cols // 32), 255, dtype=torch.uint8, device=device)
        w_nan = pack_qat_mxfp4_for_gpu(nibs_nan, sc_nan)
        for m in (1, 2, 3, 8, 24, 64):
            x_one = torch.ones((m, k_cols), dtype=torch.bfloat16, device=device)
            y_nan = qat_mxfp4_gemm(x_one, w_nan)
            assert bool(torch.isnan(y_nan).all().item()), f"Expected NaN at K={k_cols}, M={m}"


@_SKIP_GPU
def test_w080_v2_exhaustive_top7_and_escape_0ulp() -> None:
    """Bit-exact 0-ULP check for `qat_mxfp4_v2` Top-7 PRMT (0-escape) & with-escape paths."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    device = torch.device("cuda:0")

    # 1. Zero-escape Top-7 containing edge scales {0, 1, 2, 127, 252, 253, 254} (all 7 slots!)
    #    Verify every 16-nibble x 7-scale pair across K=1024, 2048, 2816, 3072, 4096, 7168
    #    and M=1, 2, 3, 8, 16, 24 matches dequantize_qat_mxfp4_to_bf16 BIT-FOR-BIT!
    edge_dict7 = np.array([0, 1, 2, 127, 252, 253, 254], dtype=np.uint8)
    for k_cols in (1024, 2048, 2816, 3072, 4096, 7168):
        num_g = k_cols // 32
        n_rows = 35  # odd N to stress has_r1 / v0 / v1 masking
        nibs_np = np.zeros((n_rows, k_cols), dtype=np.uint8)
        for r in range(n_rows):
            nibs_np[r, :] = (np.arange(k_cols, dtype=np.uint8) + r) & 0xF
        sc_np = edge_dict7[(np.arange(n_rows)[:, None] + np.arange(num_g)[None, :]) % 7]

        w_v1 = pack_qat_mxfp4_for_gpu(
            torch.from_numpy(nibs_np).to(device),
            torch.from_numpy(sc_np).to(device),
        )
        w_v2 = pack_qat_mxfp4_v2_from_v1(w_v1, device=device)
        assert w_v2.num_scale_escapes == 0
        ref_i16 = dequantize_qat_mxfp4_to_bf16(w_v1).view(torch.int16)

        # Identity probes covering group 0 and final group (testing 12B/3B boundaries)
        probe_cols = list(range(16)) + list(range(k_cols - 16, k_cols))
        m_list = (1, 2, 3, 8, 16, 24) if (k_cols % 256 == 0 and k_cols <= 4096) else (1, 2, 3)
        for m in m_list:
            x = torch.zeros((m, k_cols), dtype=torch.bfloat16, device=device)
            sel = [probe_cols[i % len(probe_cols)] for i in range(m)]
            for r_i, c_i in enumerate(sel):
                x[r_i, c_i] = 1.0
            y_v2 = qat_mxfp4_v2_gemm(x, w_v2)
            assert torch.equal(y_v2.T.contiguous().view(torch.int16), ref_i16[:, sel]), (
                f"v2 0-escape 0-ULP mismatch at K={k_cols}, M={m}"
            )
            if m <= 16:
                y_v1 = qat_mxfp4_gemm(x, w_v1)
                assert torch.equal(y_v2, y_v1), f"v2 != v1 bitwise at K={k_cols}, M={m}"

    # 2. Zero-escape Top-7 containing UE8M0 = 255 (NaN) directly in dictionary
    nan_dict7 = np.array([121, 122, 123, 124, 125, 126, 255], dtype=np.uint8)
    for k_cols in (2048, 4096):
        nibs_np = np.tile(np.arange(16, dtype=np.uint8), (16, k_cols // 16))
        sc_np = np.full((16, k_cols // 32), 124, dtype=np.uint8)
        sc_np[0, :7] = nan_dict7
        sc_np[1:, -1] = 255
        w_v1 = pack_qat_mxfp4_for_gpu(
            torch.from_numpy(nibs_np).to(device),
            torch.from_numpy(sc_np).to(device),
        )
        w_v2 = pack_qat_mxfp4_v2_from_v1(w_v1, device=device)
        assert w_v2.num_scale_escapes == 0
        for m in (1, 2, 3, 8, 16, 24):
            x_one = torch.ones((m, k_cols), dtype=torch.bfloat16, device=device)
            y_v2 = qat_mxfp4_v2_gemm(x_one, w_v2)
            assert bool(torch.isnan(y_v2).all().item()), f"v2 NaN failed at K={k_cols}, M={m}"

    # 3. Exhaustive all 256 UE8M0 scales via with-escape path (rows 0..254 finite + row 255 NaN)
    nibs_256 = np.tile(np.arange(16, dtype=np.uint8), (256, 256 // 16))
    sc_256 = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 8, axis=1)
    w_v1_all = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(nibs_256).to(device),
        torch.from_numpy(sc_256).to(device),
    )
    w_v2_all = pack_qat_mxfp4_v2_from_v1(w_v1_all, device=device)
    assert w_v2_all.num_scale_escapes > 0
    ref_all = dequantize_qat_mxfp4_to_bf16(w_v1_all).view(torch.int16)
    eye16 = torch.zeros((16, 256), dtype=torch.bfloat16, device=device)
    for i in range(16):
        eye16[i, i] = 1.0
    out_all = qat_mxfp4_v2_gemm(eye16, w_v2_all).T.contiguous()
    assert torch.equal(out_all[:255].view(torch.int16), ref_all[:255, :16])
    assert bool(torch.isnan(out_all[255]).all().item())


@_SKIP_GPU
def test_w080_full_shape_matrix_parity_and_cudagraph() -> None:
    """Verify numerical parity across all W080 target M, N, K shapes + CUDAGraph capture."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    device = torch.device("cuda:0")
    rng = np.random.default_rng(20261213)
    top7_pool = np.array([121, 122, 123, 124, 125, 126, 127], dtype=np.uint8)
    gen = torch.Generator(device=device).manual_seed(20261213)

    # Covers every required M in {1,2,3,8,16,24,64,128,256,512},
    # K in {1024,2048,2816,3072,4096,7168}, N in {512,4096,8192,12288}.
    shape_cases = [
        (512, 1024, (1, 2, 3, 8, 16, 24, 64, 128, 256)),
        (512, 4096, (1, 2, 3, 8, 16, 24, 64, 128, 256, 512)),
        (4096, 2048, (1, 2, 3, 8, 16, 24, 64, 128, 256)),
        (4096, 2816, (1, 2, 3)),
        (4096, 3072, (1, 2, 3)),
        (4096, 4096, (1, 2, 3, 8, 16, 24, 64, 128, 256, 512)),
        (4096, 7168, (1, 2, 3, 8, 24, 64, 128)),
        (8192, 4096, (1, 3, 8, 24, 64, 128, 256)),
        (12288, 4096, (1, 3, 24, 64, 128, 256, 512)),
    ]

    for n_rows, k_cols, m_list in shape_cases:
        nib = torch.from_numpy(rng.integers(0, 256, size=(n_rows, k_cols // 2), dtype=np.uint8)).to(
            device
        )
        sc = torch.from_numpy(rng.choice(top7_pool, size=(n_rows, k_cols // 32))).to(device)
        w_v1 = pack_qat_mxfp4_for_gpu(nib, sc)
        w_v2 = pack_qat_mxfp4_v2_from_v1(w_v1, device=device)
        w_ref_f32 = dequantize_qat_mxfp4_to_bf16(w_v1).float()

        for m in m_list:
            x = (
                torch.randn((m, k_cols), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
            ).contiguous()
            y_v1 = qat_mxfp4_gemm(x, w_v1)
            y_ref_f32 = x.float() @ w_ref_f32.T
            y_ref = y_ref_f32.to(torch.bfloat16)

            cos = _cosine_sim(y_v1, y_ref)
            ulp = _bf16_ulp_diff(y_v1, y_ref, y_ref_f32)
            assert cos >= 0.99999, f"v1 cos={cos} on {(m, n_rows, k_cols)}"
            assert ulp <= 2, f"v1 max_ulp={ulp} on {(m, n_rows, k_cols)}"

            if m <= 24:
                y_v2 = qat_mxfp4_v2_gemm(x, w_v2)
                if m <= 16:
                    assert torch.equal(y_v2, y_v1), f"v2 != v1 bitwise on {(m, n_rows, k_cols)}"
                else:
                    assert _cosine_sim(y_v2, y_ref) >= 0.99999
                    assert _bf16_ulp_diff(y_v2, y_ref, y_ref_f32) <= 2

        del nib, sc, w_v1, w_v2, w_ref_f32
        torch.cuda.empty_cache()

    # CUDAGraph capture & replay parity for new dispatch paths (M=2, 3, 24, 64, 128)
    w_cg = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(rng.integers(0, 256, size=(4096, 1024), dtype=np.uint8)).to(device),
        torch.from_numpy(rng.choice(top7_pool, size=(4096, 64))).to(device),
    )
    w_cg_v2 = pack_qat_mxfp4_v2_from_v1(w_cg, device=device)
    for m in (2, 3, 24, 64, 128):
        sx = torch.randn((m, 2048), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                _ = qat_mxfp4_gemm(sx, w_cg)
                if m <= 24:
                    _ = qat_mxfp4_v2_gemm(sx, w_cg_v2)
        torch.cuda.current_stream().wait_stream(side)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=side):
            sy1 = qat_mxfp4_gemm(sx, w_cg)
            sy2 = qat_mxfp4_v2_gemm(sx, w_cg_v2) if m <= 24 else None

        nx = torch.randn((m, 2048), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        sx.copy_(nx)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(sy1, qat_mxfp4_gemm(nx, w_cg))
        if sy2 is not None:
            assert torch.equal(sy2, qat_mxfp4_v2_gemm(nx, w_cg_v2))


if __name__ == "__main__":
    test_w080_core_4096_codeword_v1_v2_bit_exact()
    print("[PASS] test_w080_core_4096_codeword_v1_v2_bit_exact")
    test_w080_csrc_p0_optimizations_present()
    print("[PASS] test_w080_csrc_p0_optimizations_present")
    if _HAS_CUDA_SM80:
        test_w080_v1_exhaustive_4096_codewords_all_paths_0ulp()
        print("[PASS] test_w080_v1_exhaustive_4096_codewords_all_paths_0ulp")
        test_w080_v2_exhaustive_top7_and_escape_0ulp()
        print("[PASS] test_w080_v2_exhaustive_top7_and_escape_0ulp")
        test_w080_full_shape_matrix_parity_and_cudagraph()
        print("[PASS] test_w080_full_shape_matrix_parity_and_cudagraph")
        print("ALL W080 CPU + CUDA SM86 QAT_MXFP4 P0 TESTS PASSED!")
    else:
        print("ALL W080 CPU TESTS PASSED (CUDA SM>=80 not available).")
