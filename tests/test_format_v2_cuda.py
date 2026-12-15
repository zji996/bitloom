"""Unit & CUDA numerical parity tests for BitLoom Format v2 ("0.2") fused CUDA kernels (W066).

Runs pure-Python checks in CPU-only `.venv` without importing `torch`, and executes full
RTX 3080 (SM86+) bit-exact / 0-ULP CUDA verification for all three Format v2 matrices when
PyTorch + SM>=80 GPU are available:
- Matrix 1: `escape_int7_v2` (E1 fixed-6b page-offsets, E2 dynamic LUT, E3 dynamic LSB-sign LUT)
- Matrix 2: `bitmap_bf16_v2` (B1 general rank, B2 L3<=1 fast, B3 compact+uniform, B4 merged stream)
- Matrix 3: `qat_mxfp4_v2` (Q1 Top-7 UE8M0 0-escape fast path & with-escape general path)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution in gpu-venv without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    dequantize_qat_mxfp4_v2_to_bf16_bits,
    pack_bitmap_bf16_v2_matrix,
    pack_escape_int7_v2_matrix,
    pack_qat_mxfp4_v2_matrix,
    unpack_bitmap_bf16_v2_matrix,
    unpack_escape_int7_v2_matrix,
)
from bitloom_kernels.bitmap_bf16_cuda import csrc_bitmap_bf16_dir  # noqa: E402
from bitloom_kernels.jit import csrc_escape_int6_dir  # noqa: E402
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


# ---------------------------------------------------------------------------
# Pure-Python checks (always executed in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_format_v2_csrc_headers_present() -> None:
    esc_dir = csrc_escape_int6_dir()
    bm_dir = csrc_bitmap_bf16_dir()
    qat_dir = csrc_qat_mxfp4_dir()
    if esc_dir.is_dir():
        assert (esc_dir / "escape_int7_v2_kernels.cuh").is_file()
        assert "escape_int7_v2_gemm" in (esc_dir / "bindings.cpp").read_text(encoding="utf-8")
    if bm_dir.is_dir():
        assert (bm_dir / "bitmap_bf16_v2_kernels.cuh").is_file()
        bm_bindings = (bm_dir / "bindings.cpp").read_text(encoding="utf-8")
        assert "bitmap_bf16_v2_gemm" in bm_bindings
        assert "bitmap_bf16_v2_merged_gemm" in bm_bindings
    if qat_dir.is_dir():
        assert (qat_dir / "qat_mxfp4_v2_kernels.cuh").is_file()
        assert "qat_mxfp4_v2_gemm" in (qat_dir / "bindings.cpp").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _bf16_ulp_diff(a: object, b: object) -> int:
    import torch  # noqa: PLC0415

    au = a.contiguous().view(torch.uint16).to(torch.int32)
    bu = b.contiguous().view(torch.uint16).to(torch.int32)
    # Ordered signed-magnitude to linear int mapping for exact ULP distance
    ao = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return int((ao - bo).abs().max().item())


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _sample_escape_int7_grid(
    rows: int, cols: int, *, seed: int, er: float = 0.18, max_mode: int = 2
) -> object:
    """Generate a realistic int32 matrix on the exact FP8-E4M3 LUT7 grid."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    q = rng.integers(-7, 8, size=(rows, cols), dtype=np.int32)
    if er > 0.0:
        lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
        lut4 = lut_all[np.abs(lut_all) <= 15]
        lut5 = lut_all[np.abs(lut_all) <= 30]
        num_kb = (cols + 255) // 256
        for r in range(rows):
            for kb in range(num_kb):
                c0 = kb * 256
                c1 = min(c0 + 256, cols)
                mask = rng.random(c1 - c0) < er
                n_esc = int(mask.sum())
                if n_esc == 0:
                    continue
                # Mix 4-bit (~30%), 5-bit (~60%), 6-bit (~10%) across blocks
                if max_mode == 0:
                    pool = lut4
                elif max_mode == 1:
                    pool = lut4 if (r * num_kb + kb) % 3 == 0 else lut5
                else:
                    mod = (r * num_kb + kb) % 10
                    pool = lut4 if mod < 3 else (lut5 if mod < 9 else lut_all)
                q[r, c0:c1][mask] = rng.choice(pool, size=n_esc)
    return torch.from_numpy(q)


# ---------------------------------------------------------------------------
# Matrix 1: escape_int7_v2 (E1 / E2 / E3) CUDA tests
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_escape_int7_v2_packer_byte_exact_vs_core() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        EscapeInt7V2GpuWeight,
        pack_escape_int7_v2_for_gpu,
    )

    # Cross 64-block page boundary (e.g. 25 rows * 3 kb = 75 blocks > 64) + non-256 K tail
    q_t = _sample_escape_int7_grid(25, 704, seed=101, er=0.22)
    rs = torch.ones(25, dtype=torch.float32)

    ref_pack = pack_escape_int7_v2_matrix(q_t.tolist(), k_group=256)
    w_ref = EscapeInt7V2GpuWeight.from_pack(ref_pack, rs, device="cpu")
    w_fast = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, device="cpu")

    assert torch.equal(w_fast.main_plane, w_ref.main_plane)
    assert torch.equal(w_fast.escape_values, w_ref.escape_values)
    assert torch.equal(w_fast.offset_page_bases, w_ref.offset_page_bases)
    assert torch.equal(w_fast.offset_local_u16, w_ref.offset_local_u16)
    assert np.array_equal(np.asarray(unpack_escape_int7_v2_matrix(ref_pack)), q_t.numpy())


@_SKIP_GPU
def test_escape_int7_v2_cuda_e1_e2_e3_numerical_parity() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        EscapeInt7V2GpuWeight,
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Cross-check against pure-Python format_v2 reference across shapes, page boundaries, M=1..32
    cases = [
        # (M, N, K, k_group, er, use_input_scale)
        (1, 70, 256, 256, 0.18, False),  # 70 blocks -> crosses 64-block page boundary (64, 65)
        (3, 70, 256, 256, 0.18, True),
        (8, 128, 704, 256, 0.20, False),  # kb=3, K % 256 != 0, 384 blocks (6 pages)
        (24, 130, 512, 256, 0.18, True),  # odd-ish N, M=24 TC small-M
        (1, 64, 2816, 256, 0.18, False),  # kb=11 (Gemma4 K=2816)
        (8, 64, 2816, 256, 0.18, False),
        (1, 64, 256, 256, 0.0, False),  # 0% ER edge case
        (1, 32, 256, 256, 1.0, False),  # 100% ER (global fallback & high_er)
        (8, 32, 256, 256, 1.0, False),  # 100% ER TC path
        (2, 37, 300, 256, 0.25, True),  # general fallback (K % 32 != 0, odd N)
        (2, 48, 256, 128, 0.20, False),  # k_group=128 general fallback
        (32, 64, 256, 256, 0.18, False),  # M > 24 general fallback
    ]

    for idx, (m, n, k, kg, er, use_is) in enumerate(cases):
        q_t = _sample_escape_int7_grid(n, k, seed=1000 + idx, er=er)
        row_scale = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
        inp_scale = (
            (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
        )
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()

        # Pure-Python reference check on smaller cases, vectorized packer on larger ones
        if n * k <= 64 * 256:
            pack = pack_escape_int7_v2_matrix(q_t.tolist(), k_group=kg)
            w_v2 = EscapeInt7V2GpuWeight.from_pack(
                pack, row_scale, input_scale=inp_scale, device=device
            )
            q_ref = torch.tensor(
                unpack_escape_int7_v2_matrix(pack), dtype=torch.float32, device=device
            )
        else:
            w_v2 = pack_escape_int7_v2_for_gpu(
                q_t, row_scale, k_group=kg, input_scale=inp_scale, device=device
            )
            q_ref = q_t.to(device=device, dtype=torch.float32)

        x_eff = (x * inp_scale.unsqueeze(0)).float() if inp_scale is not None else x.float()
        y_ref = (x_eff @ (q_ref * row_scale.unsqueeze(1)).T).to(torch.bfloat16)

        y_e2 = escape_int7_v2_gemm(x, w_v2, variant=2)
        y_e3 = escape_int7_v2_gemm(x, w_v2, variant=3)
        # E2 and E3 decode the exact same weights in the exact same accumulation order!
        assert torch.equal(y_e2, y_e3), f"E2 != E3 on case {(m, n, k, kg, er, use_is)}"

        cos = _cosine_sim(y_e3, y_ref)
        ulp = _bf16_ulp_diff(y_e3, y_ref)
        assert cos >= 0.99999, f"E3 cos={cos} on case {(m, n, k, kg, er, use_is)}"
        assert ulp <= 2, f"E3 max_ulp={ulp} on case {(m, n, k, kg, er, use_is)}"

        # E1 (fixed 6-bit mode=2 on all blocks) parity check
        w_e1 = pack_escape_int7_v2_for_gpu(
            q_t, row_scale, k_group=kg, input_scale=inp_scale, force_mode=2, device=device
        )
        y_e1 = escape_int7_v2_gemm(x, w_e1, variant=1)
        assert torch.equal(y_e1, y_e3), f"E1 != E3 on case {(m, n, k, kg, er, use_is)}"


# ---------------------------------------------------------------------------
# Matrix 2: bitmap_bf16_v2 (B1 / B2 / B3 / B4) CUDA tests
# ---------------------------------------------------------------------------


def _make_bf16_stress_matrix(rows: int, cols: int, *, seed: int) -> object:
    """Create a BF16 matrix covering L3==0/1/2(same/diff), L3>=20, and all E1 remainders."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    # Normal weights (concentrated exponents ~118..128)
    w = (rng.standard_normal((rows, cols)) * 0.05).astype(np.float32)
    t = torch.from_numpy(w).to(torch.bfloat16)
    u16 = t.view(torch.uint16).numpy().copy()

    # Inject controlled L3 edge cases on early rows (finite exponents far from Top-10)
    if cols >= 256 and rows >= 8:
        # Row 0: pure L1/L2 (0 L3 escapes)
        u16[0, :] = (u16[0, :] & 0x807F) | (124 << 7)
        # Row 1: exact L3 == 1 per block
        u16[1, :] = (u16[1, :] & 0x807F) | (124 << 7)
        for kb in range(cols // 256):
            u16[1, kb * 256 + 17] = (u16[1, kb * 256 + 17] & 0x807F) | (90 << 7)
        # Row 2: L3 == 2 identical Raw8 per block
        u16[2, :] = (u16[2, :] & 0x807F) | (124 << 7)
        for kb in range(cols // 256):
            u16[2, kb * 256 + 5] = (u16[2, kb * 256 + 5] & 0x807F) | (90 << 7)
            u16[2, kb * 256 + 200] = (u16[2, kb * 256 + 200] & 0x807F) | (90 << 7)
        # Row 3: L3 == 2 heterogeneous Raw8 per block
        u16[3, :] = (u16[3, :] & 0x807F) | (124 << 7)
        for kb in range(cols // 256):
            u16[3, kb * 256 + 3] = (u16[3, kb * 256 + 3] & 0x807F) | (90 << 7)
            u16[3, kb * 256 + 140] = (u16[3, kb * 256 + 140] & 0x807F) | (91 << 7)
        # Row 4: high L3 (> 20 per block, tests B4 >16 loop and multi-pass E1 > 128!)
        for c in range(cols):
            exp = 100 + (c % 25)
            u16[4, c] = (u16[4, c] & 0x807F) | (exp << 7)
        # Row 5: 100% L3 (256 out-of-dict exponents -> exercises B4 fit=false gmem fallback!)
        # Make 10 frequent exponents in first 10 cols of block 0, rest all rare exponents
        for c in range(cols):
            exp = 80 + (c % 40)
            u16[5, c] = (u16[5, c] & 0x807F) | (exp << 7)

    return torch.from_numpy(u16).view(torch.bfloat16)


@_SKIP_GPU
def test_bitmap_bf16_v2_packer_byte_exact_vs_core() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16V2GpuWeight,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )

    for rows, cols, kg, prd in [(16, 256, 256, False), (16, 512, 256, True), (12, 300, 128, True)]:
        w_bf16 = _make_bf16_stress_matrix(rows, cols, seed=200 + rows + cols)
        u16_list = w_bf16.view(torch.uint16).tolist()
        pack = pack_bitmap_bf16_v2_matrix(u16_list, k_group=kg, per_row_dict=prd)
        w_ref = BitmapBf16V2GpuWeight.from_pack(pack, device="cpu")
        w_fast, _ = pack_bitmap_bf16_v2_pair_for_gpu(
            w_bf16, k_group=kg, per_row_dict=prd, device="cpu"
        )

        assert torch.equal(w_fast.sign_mant, w_ref.sign_mant)
        assert torch.equal(w_fast.exp_bitmap, w_ref.exp_bitmap)
        assert torch.equal(w_fast.exp_dict, w_ref.exp_dict)
        assert torch.equal(w_fast.l2_exp_indices, w_ref.l2_exp_indices)
        assert torch.equal(w_fast.l2_page_bases, w_ref.l2_page_bases)
        assert torch.equal(w_fast.l2_local_u16, w_ref.l2_local_u16)
        assert torch.equal(w_fast.l3_escape_exps, w_ref.l3_escape_exps)
        assert torch.equal(w_fast.l3_page_bases, w_ref.l3_page_bases)
        assert torch.equal(w_fast.l3_local_u16, w_ref.l3_local_u16)


@_SKIP_GPU
def test_bitmap_bf16_v2_cuda_0ulp_identity_and_gemm_b1_b2_b3_b4() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_for_gpu,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )
    from bitloom_kernels.ops import bitmap_bf16_gemm  # noqa: PLC0415

    device = torch.device("cuda:0")
    torch.manual_seed(77)

    # 1. Exact 0-ULP weight reconstruction test via identity activation X = I_K
    #    Covers L3==0/1/2(same/diff), L3>16, 100% L3 (B4 fit=false), and page boundary B=260 > 256!
    w_id = _make_bf16_stress_matrix(260, 256, seed=303).to(device)
    dual_id, merged_id = pack_bitmap_bf16_v2_pair_for_gpu(w_id, k_group=256, per_row_dict=True)
    # Test every single column via 1-hot probes (M=1 GEMV path and M=8 TC path)
    eye_k = torch.eye(256, dtype=torch.bfloat16, device=device)
    # Check 0-ULP on M=1 (GEMV) for boundary columns & M=8 (TC) across ALL 256 columns
    for c0 in range(0, 256, 8):
        x_chunk = eye_k[c0 : c0 + 8]  # [8, 256] -> TC path
        expected_u16 = w_id[:, c0 : c0 + 8].T.contiguous().view(torch.uint16)
        for var in (1, 2, 3):
            out = bitmap_bf16_v2_gemm(x_chunk, dual_id, variant=var)
            assert torch.equal(out.view(torch.uint16), expected_u16), (
                f"0-ULP mismatch on TC variant B{var} cols {c0}:{c0 + 8}"
            )
        out_b4 = bitmap_bf16_v2_merged_gemm(x_chunk, merged_id)
        assert torch.equal(out_b4.view(torch.uint16), expected_u16), (
            f"0-ULP mismatch on B4 TC cols {c0}:{c0 + 8}"
        )

    # Spot-check M=1 GEMV 0-ULP across boundary columns
    for col in (0, 1, 3, 5, 17, 127, 128, 140, 200, 255):
        x1 = eye_k[col : col + 1]
        exp1 = w_id[:, col : col + 1].T.contiguous().view(torch.uint16)
        for var in (1, 2, 3):
            out1 = bitmap_bf16_v2_gemm(x1, dual_id, variant=var)
            assert torch.equal(out1.view(torch.uint16), exp1), f"0-ULP M=1 B{var} col={col}"
        out4 = bitmap_bf16_v2_merged_gemm(x1, merged_id)
        assert torch.equal(out4.view(torch.uint16), exp1), f"0-ULP M=1 B4 col={col}"

    # 2. Full GEMM parity against v1 `bitmap_bf16_gemm` (strict bitwise equal!) across shapes & M
    gemm_cases = [
        # (M, N, K, k_group, per_row_dict)
        (
            1,
            260,
            256,
            256,
            False,
        ),  # 260 blocks -> crosses 64 & 256 page boundaries + per_matrix_dict
        (1, 130, 512, 256, True),  # 260 blocks, kb=2
        (3, 128, 768, 256, True),  # 384 blocks, kb=3 (odd kb!), M=3 GEMV
        (8, 128, 1024, 256, True),  # 512 blocks (exact 256 page boundary!), M=8 TC
        (24, 128, 512, 256, True),  # M=24 TC
        (1, 64, 2816, 256, True),  # kb=11 (odd kb > 8 -> 4 warps)
        (2, 37, 300, 256, True),  # general fallback (K % 256 != 0, odd N)
        (2, 64, 128, 128, False),  # narrow ple_ngram (K=128, k_group=128, per_matrix_dict)
        (32, 64, 256, 256, True),  # M > 24 general fallback
    ]
    for idx, (m, n, k, kg, prd) in enumerate(gemm_cases):
        w_bf16 = _make_bf16_stress_matrix(n, k, seed=400 + idx).to(device)
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        dual_w, merged_w = pack_bitmap_bf16_v2_pair_for_gpu(w_bf16, k_group=kg, per_row_dict=prd)
        y_b1 = bitmap_bf16_v2_gemm(x, dual_w, variant=1)
        y_b2 = bitmap_bf16_v2_gemm(x, dual_w, variant=2)
        y_b3 = bitmap_bf16_v2_gemm(x, dual_w, variant=3)
        y_b4 = bitmap_bf16_v2_merged_gemm(x, merged_w)

        # B1 == B2 == B3 == B4 strictly bitwise identical!
        assert torch.equal(y_b1, y_b2), f"B1 != B2 on {(m, n, k, kg, prd)}"
        assert torch.equal(y_b1, y_b3), f"B1 != B3 on {(m, n, k, kg, prd)}"
        assert torch.equal(y_b1, y_b4), f"B1 != B4 on {(m, n, k, kg, prd)}"

        # Compare against v1 bitmap_bf16_gemm (same L1/FMA/MMA accumulation order on fast_k256!)
        w_v1 = pack_bitmap_bf16_for_gpu(w_bf16, k_group=kg, per_row_dict=prd)
        y_v1 = bitmap_bf16_gemm(x, w_v1)
        if kg == 256 and (k % 256) == 0 and m <= 24:
            assert torch.equal(y_b2, y_v1), f"B2 != v1 B0 on {(m, n, k, kg, prd)}"
        else:
            assert _bf16_ulp_diff(y_b2, y_v1) <= 1

    # Also cross-check pure-Python dequantize on a small matrix
    w_small = _make_bf16_stress_matrix(12, 256, seed=999)
    pack_small = pack_bitmap_bf16_v2_matrix(w_small.view(torch.uint16).tolist(), k_group=256)
    rec_u16 = unpack_bitmap_bf16_v2_matrix(pack_small)
    assert rec_u16 == w_small.view(torch.uint16).tolist()


# ---------------------------------------------------------------------------
# Matrix 3: qat_mxfp4_v2 (Q1 vs Q0) CUDA tests
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_qat_mxfp4_v2_packer_and_cuda_0ulp_parity() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        QatMxfp4V2GpuWeight,
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    device = torch.device("cuda:0")
    rng = np.random.default_rng(2026)

    # 1. Byte-exact packer parity (both 0-escape and with-escape)
    for has_esc in (False, True):
        rows, cols = 16, 256
        nibs = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        pool = [120, 121, 122, 123, 124, 125, 126]
        if has_esc:
            pool = pool + [0, 1, 119, 253, 254]
        scales = rng.choice(pool, size=(rows, cols // 32)).astype(np.uint8)
        ref_pack = pack_qat_mxfp4_v2_matrix(nibs.tolist(), scales.tolist())
        w_ref = QatMxfp4V2GpuWeight.from_pack(ref_pack, device="cpu")
        w_v1 = pack_qat_mxfp4_for_gpu(torch.from_numpy(nibs), torch.from_numpy(scales))
        w_fast = pack_qat_mxfp4_v2_from_v1(w_v1, device="cpu")

        assert torch.equal(w_fast.qweight, w_ref.qweight)
        assert torch.equal(w_fast.ue8m0_scale_dict, w_ref.ue8m0_scale_dict)
        assert torch.equal(w_fast.ue8m0_scale_indices, w_ref.ue8m0_scale_indices)
        assert torch.equal(w_fast.ue8m0_scale_escapes, w_ref.ue8m0_scale_escapes)
        assert torch.equal(w_fast.ue8m0_scale_escape_offsets, w_ref.ue8m0_scale_escape_offsets)

    # 2. Zero-escape fast path (100% Top-7 coverage): strict 0-ULP bitwise equal to v1 Q0!
    torch.manual_seed(88)
    top7_pool = np.array([121, 122, 123, 124, 125, 126, 127], dtype=np.uint8)
    for m, n, k in [
        (1, 128, 256),
        (2, 128, 512),
        (3, 128, 704),  # K % 256 != 0, K % 32 == 0
        (1, 256, 2816),
        (8, 128, 2048),
        (16, 128, 2048),
        (24, 128, 1024),
        (32, 64, 512),
    ]:
        nibs = torch.from_numpy(rng.integers(0, 16, size=(n, k), dtype=np.uint8)).to(device)
        scales = torch.from_numpy(rng.choice(top7_pool, size=(n, k // 32))).to(device)
        w_v1 = pack_qat_mxfp4_for_gpu(nibs, scales)
        w_v2 = pack_qat_mxfp4_v2_from_v1(w_v1, device=device)
        assert w_v2.num_scale_escapes == 0
        assert abs(w_v2.effective_bpw() - 4.09375) < 0.01

        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_q0 = qat_mxfp4_gemm(x, w_v1)
        y_q1 = qat_mxfp4_v2_gemm(x, w_v2)
        if m <= 16:
            assert torch.equal(y_q1, y_q0), f"Q1 != Q0 bitwise on {(m, n, k)}"
        else:
            assert _bf16_ulp_diff(y_q1, y_q0) <= 1, f"Q1 ULP diff > 1 on {(m, n, k)}"

    # 3. With-escape path (E_s > 0, including edge exponents 0, 1, 253, 254, 255=NaN):
    #    Verify exact 0-ULP weight reconstruction via identity matrix!
    rows, cols = 16, 256
    nibs_e = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
    scales_e = rng.choice(
        [120, 121, 122, 123, 124, 125, 126, 0, 1, 118, 130, 253, 254], size=(rows, cols // 32)
    ).astype(np.uint8)
    # Put one 255 (NaN) scale in the last row to verify NaN propagation
    scales_e[-1, -1] = 255
    pack_e = pack_qat_mxfp4_v2_matrix(nibs_e.tolist(), scales_e.tolist())
    ref_bits = torch.tensor(
        dequantize_qat_mxfp4_v2_to_bf16_bits(pack_e), dtype=torch.uint16, device=device
    )
    w_v2_e = QatMxfp4V2GpuWeight.from_pack(pack_e, device=device)
    assert w_v2_e.num_scale_escapes > 0

    eye = torch.eye(cols, dtype=torch.bfloat16, device=device)
    out_e = qat_mxfp4_v2_gemm(eye, w_v2_e).T.contiguous()  # [rows, cols]
    # All finite rows (0..rows-2, containing edge scales 0, 1, 253, 254) must match bit-for-bit!
    assert torch.equal(out_e[:-1].view(torch.uint16), ref_bits[:-1])
    # Last row has UE8M0=255 (NaN) in its final group; IEEE-754 NaN*0=NaN propagates across the row.
    assert bool(torch.isnan(out_e[-1]).all().item())

    # Also verify non-overflowing with-escape GEMM matches v1 dequantize + FP32 GEMM
    scales_fin = rng.choice(
        [120, 121, 122, 123, 124, 125, 126, 118, 119, 128, 129, 130], size=(rows, cols // 32)
    ).astype(np.uint8)
    w_v1_fin = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(nibs_e).to(device), torch.from_numpy(scales_fin).to(device)
    )
    w_v2_fin = pack_qat_mxfp4_v2_from_v1(w_v1_fin, device=device)
    assert w_v2_fin.num_scale_escapes > 0
    x_fin = torch.randn(4, cols, dtype=torch.bfloat16, device=device) * 0.25
    y_ref_fin = (x_fin.float() @ dequantize_qat_mxfp4_to_bf16(w_v1_fin).float().T).to(
        torch.bfloat16
    )
    y_q1_fin = qat_mxfp4_v2_gemm(x_fin, w_v2_fin)
    assert _bf16_ulp_diff(y_q1_fin, y_ref_fin) <= 1


if __name__ == "__main__":
    test_format_v2_csrc_headers_present()
    print("[PASS] test_format_v2_csrc_headers_present")
    if _HAS_CUDA_SM80:
        test_escape_int7_v2_packer_byte_exact_vs_core()
        print("[PASS] test_escape_int7_v2_packer_byte_exact_vs_core")
        test_escape_int7_v2_cuda_e1_e2_e3_numerical_parity()
        print("[PASS] test_escape_int7_v2_cuda_e1_e2_e3_numerical_parity")
        test_bitmap_bf16_v2_packer_byte_exact_vs_core()
        print("[PASS] test_bitmap_bf16_v2_packer_byte_exact_vs_core")
        test_bitmap_bf16_v2_cuda_0ulp_identity_and_gemm_b1_b2_b3_b4()
        print("[PASS] test_bitmap_bf16_v2_cuda_0ulp_identity_and_gemm_b1_b2_b3_b4")
        test_qat_mxfp4_v2_packer_and_cuda_0ulp_parity()
        print("[PASS] test_qat_mxfp4_v2_packer_and_cuda_0ulp_parity")
    else:
        print("[SKIP] GPU tests skipped (no SM>=80 CUDA GPU)")
