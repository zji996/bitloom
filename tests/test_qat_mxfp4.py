"""Tests for OCP MXFP4 (`FormatPrimitive.QAT_MXFP4`) bit-exact spec, packer, and SM86 CUDA kernels.

Runs pure-Python & NumPy bit-level reference tests in the fast CPU `.venv` gate (< 0.1s, zero
`torch` import), and runs exhaustive 4,096-codeword GPU bit-exactness, numerical parity
(`max_ulp <= 2`, `cosine_similarity > 0.99999`), `register_fake`, `CUDAGraph`, and coexistence
verification on SM>=80 GPUs.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.mxfp4 import (  # noqa: E402
    BF16_MAX_FINITE_MAG_BITS,
    BF16_QUIET_NAN_BITS,
    E2M1_BASE_BF16_LUT,
    E2M1_CODE_VALUES,
    MXFP4_GROUP_SIZE,
    MXFP4_PHYSICAL_BPW,
    bf16_bits_to_float,
    dequantize_mxfp4_to_bf16_bits,
    dequantize_mxfp4_to_floats,
    e2m1_ue8m0_to_bf16_bits,
    float_to_bf16_bits,
    pack_mxfp4_matrix,
    slice_mxfp4_k,
    slice_mxfp4_n,
    unpack_mxfp4_matrix,
)
from bitloom_core.schema import (  # noqa: E402
    ActivationDtype,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
)
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.qat_mxfp4_cuda import csrc_qat_mxfp4_dir  # noqa: E402
from bitloom_packer.encoders.qat_mxfp4 import (  # noqa: E402
    bf16_bits_to_fp32_numpy,
    dequantize_qat_mxfp4,
    dequantize_qat_mxfp4_bf16_bits,
    pack_qat_mxfp4_numpy,
    quantize_qat_mxfp4,
    transcode_qat_mxfp4,
    unpack_qat_mxfp4_numpy,
)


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
# Pure-CPU tests (always executed in `.venv` gate without PyTorch)
# ---------------------------------------------------------------------------


def test_core_mxfp4_zero_dependencies_and_csrc_present() -> None:
    core_file = _REPO_ROOT / "packages" / "core" / "src" / "bitloom_core" / "mxfp4.py"
    tree = ast.parse(core_file.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"numpy", "torch", "safetensors", "vllm", "triton"}
    assert imported_roots.isdisjoint(forbidden), (
        f"Forbidden imports in core mxfp4: {imported_roots}"
    )

    src_dir = csrc_qat_mxfp4_dir()
    if src_dir.is_dir():
        assert (src_dir / "bindings.cpp").is_file()
        assert (src_dir / "qat_mxfp4_cuda.cu").is_file()
        assert (src_dir / "qat_mxfp4_kernels.cuh").is_file()
    else:
        assert not src_dir.exists()

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
        spec = LayerFormatSpec(
            primitive=FormatPrimitive.QAT_MXFP4,
            logical_bits=4,
            scale_granularity=ScaleGranularity.GROUP_32,
        )
        decision = select_backend(spec, activation=ActivationDtype.BF16, sm=86)
        assert decision.backend.name == "bitloom_reference_cpu"


def test_e2m1_all_16_codewords_and_extreme_ue8m0_oracle() -> None:
    # 1. Unit scale (ue8m0 = 127 -> 2^0 = 1.0): verify all 16 E2M1 codewords
    expected_vals = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    for nib in range(16):
        bits = e2m1_ue8m0_to_bf16_bits(nib, 127)
        assert bits == E2M1_BASE_BF16_LUT[nib]
        val = bf16_bits_to_float(bits)
        assert val == expected_vals[nib]
        assert abs(E2M1_CODE_VALUES[nib]) == abs(expected_vals[nib])

    # Both +0.0 (0x0) and -0.0 (0x8) canonicalize to 0x0000 across all finite scales 0..254
    for sc in (0, 1, 2, 127, 252, 253, 254):
        assert e2m1_ue8m0_to_bf16_bits(0x0, sc) == 0x0000
        assert e2m1_ue8m0_to_bf16_bits(0x8, sc) == 0x0000

    # 2. Underflow flush-to-zero boundary (ue8m0 in {0, 1})
    # ue8m0 = 0 (2^-127): mag 1 (0.5), 2 (1.0), 3 (1.5) have exp_out <= 0 -> 0x0000;
    # mag 4..7 (2.0..6.0) have exp_out in {1, 2} -> normal BF16!
    for nib in (0x1, 0x2, 0x3, 0x9, 0xA, 0xB):
        assert e2m1_ue8m0_to_bf16_bits(nib, 0) == 0x0000
    assert e2m1_ue8m0_to_bf16_bits(0x4, 0) == 0x0080  # +2.0 * 2^-127 = +2^-126
    assert e2m1_ue8m0_to_bf16_bits(0xC, 0) == 0x8080  # -2.0 * 2^-127 = -2^-126
    assert e2m1_ue8m0_to_bf16_bits(0x7, 0) == 0x0140  # +6.0 * 2^-127 = +1.5 * 2^-125

    # ue8m0 = 1 (2^-126): mag 1 (±0.5) has exp_out == 0 -> 0x0000; mag 2 (±1.0) -> ±2^-126
    assert e2m1_ue8m0_to_bf16_bits(0x1, 1) == 0x0000
    assert e2m1_ue8m0_to_bf16_bits(0x9, 1) == 0x0000
    assert e2m1_ue8m0_to_bf16_bits(0x2, 1) == 0x0080
    assert e2m1_ue8m0_to_bf16_bits(0xA, 1) == 0x8080

    # 3. Overflow boundary (ue8m0 in {253, 254}): clamp to ±0x7F7F, NEVER ±Inf (0x7F80) or NaN!
    # ue8m0 = 253 (2^126): mag 5 (3.0) -> exp_out=254 exact (0x7F40); mag 6,7 (4.0, 6.0) -> clamp!
    assert e2m1_ue8m0_to_bf16_bits(0x5, 253) == 0x7F40
    assert e2m1_ue8m0_to_bf16_bits(0xD, 253) == 0xFF40
    for pos_nib in (0x6, 0x7):
        bits_p = e2m1_ue8m0_to_bf16_bits(pos_nib, 253)
        bits_n = e2m1_ue8m0_to_bf16_bits(pos_nib | 0x8, 253)
        assert bits_p == BF16_MAX_FINITE_MAG_BITS  # 0x7F7F
        assert bits_n == (0x8000 | BF16_MAX_FINITE_MAG_BITS)  # 0xFF7F
        assert math.isfinite(bf16_bits_to_float(bits_p))
        assert math.isfinite(bf16_bits_to_float(bits_n))

    # ue8m0 = 254 (2^127): mag 2,3 (1.0, 1.5) -> exp_out=254 exact; mag 4..7 -> clamp!
    assert e2m1_ue8m0_to_bf16_bits(0x3, 254) == 0x7F40
    for pos_nib in (0x4, 0x5, 0x6, 0x7):
        assert e2m1_ue8m0_to_bf16_bits(pos_nib, 254) == 0x7F7F
        assert e2m1_ue8m0_to_bf16_bits(pos_nib | 0x8, 254) == 0xFF7F

    # 4. ue8m0 = 255 (OCP NaN scale): all 16 nibbles decode to canonical quiet NaN 0x7FC0
    for nib in range(16):
        nan_bits = e2m1_ue8m0_to_bf16_bits(nib, 255)
        assert nan_bits == BF16_QUIET_NAN_BITS
        assert math.isnan(bf16_bits_to_float(nan_bits))


def test_exhaustive_4096_pairs_core_vs_packer_bit_exact() -> None:
    # 256 rows (one per UE8M0 0..255), 32 cols (nibbles 0..15 repeated twice = 1 group_32/row)
    nibbles_list = [[c & 0xF for c in range(MXFP4_GROUP_SIZE)] for _ in range(256)]
    scales_list = [[e] for e in range(256)]

    core_pack = pack_mxfp4_matrix(nibbles_list, scales_list)
    assert core_pack.effective_bpw() == MXFP4_PHYSICAL_BPW == 4.25
    assert round(16.0 / core_pack.effective_bpw(), 3) == 3.765

    unpacked_nib, unpacked_sc = unpack_mxfp4_matrix(core_pack)
    assert unpacked_nib == nibbles_list
    assert unpacked_sc == scales_list

    qw_np, sc_np = pack_qat_mxfp4_numpy(
        np.array(nibbles_list, dtype=np.uint8),
        np.array(scales_list, dtype=np.uint8),
    )
    assert np.ascontiguousarray(qw_np, dtype="<u4").tobytes() == core_pack.qweight
    assert sc_np.tobytes() == core_pack.ue8m0_scales

    u_nib_np, u_sc_np = unpack_qat_mxfp4_numpy(qw_np, sc_np)
    assert u_nib_np.tolist() == nibbles_list
    assert u_sc_np.tolist() == scales_list

    core_bf16_bits = dequantize_mxfp4_to_bf16_bits(core_pack)
    packer_bf16_bits = dequantize_qat_mxfp4_bf16_bits(qw_np, sc_np)
    assert packer_bf16_bits.tolist() == core_bf16_bits

    # Verify N-slicing and K-slicing without nibble unpacking
    multi_nib = [row + row[::-1] for row in nibbles_list[:16]]  # 16 x 64
    multi_sc = [[100 + r, 120 + r] for r in range(16)]
    multi_pack = pack_mxfp4_matrix(multi_nib, multi_sc)
    sub_n = slice_mxfp4_n(multi_pack, 3, 11)
    assert dequantize_mxfp4_to_bf16_bits(sub_n) == dequantize_mxfp4_to_bf16_bits(multi_pack)[3:11]
    sub_k = slice_mxfp4_k(multi_pack, 32, 64)
    full_bits = dequantize_mxfp4_to_bf16_bits(multi_pack)
    assert dequantize_mxfp4_to_bf16_bits(sub_k) == [r[32:64] for r in full_bits]

    # Verify float round-trip helper on finite rows
    finite_pack = slice_mxfp4_n(core_pack, 0, 255)
    floats_core = dequantize_mxfp4_to_floats(finite_pack)
    floats_np = bf16_bits_to_fp32_numpy(packer_bf16_bits[:255]).tolist()
    assert floats_core == floats_np
    assert float_to_bf16_bits(1.5) == 0x3FC0


def test_packer_transcode_and_quantize_roundtrip() -> None:
    rng = np.random.default_rng(20261211)
    n_rows, k_cols = 32, 128
    nibbles = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
    # Use normal QAT exponent range [110, 140]
    scales = rng.integers(110, 141, size=(n_rows, k_cols // 32), dtype=np.uint8)

    # 1. Lossless transcode from all 3 QAT checkpoint layouts
    enc_unpacked = transcode_qat_mxfp4(nibbles, scales)
    packed_x2 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)
    enc_x2 = transcode_qat_mxfp4(packed_x2, scales)
    enc_u32 = transcode_qat_mxfp4(enc_unpacked.qweight, scales)

    assert np.array_equal(enc_unpacked.qweight, enc_x2.qweight)
    assert np.array_equal(enc_unpacked.qweight, enc_u32.qweight)
    assert enc_unpacked.effective_bpw == 4.25
    assert enc_unpacked.to_core_pack() == pack_mxfp4_matrix(nibbles.tolist(), scales.tolist())

    # 2. Fake-quantized QAT BF16 checkpoint -> quantize_qat_mxfp4 recovers 100% bit-exact BF16!
    qat_bf16_bits = dequantize_qat_mxfp4_bf16_bits(enc_unpacked.qweight, enc_unpacked.ue8m0_scales)
    qat_f32 = dequantize_qat_mxfp4(enc_unpacked)
    re_enc_from_bits = quantize_qat_mxfp4(qat_bf16_bits)
    re_enc_from_f32 = quantize_qat_mxfp4(qat_f32)
    assert math.isinf(re_enc_from_bits.sqnr_db)
    assert math.isinf(re_enc_from_f32.sqnr_db)
    assert np.array_equal(
        dequantize_qat_mxfp4_bf16_bits(re_enc_from_bits.qweight, re_enc_from_bits.ue8m0_scales),
        qat_bf16_bits,
    )
    assert np.array_equal(
        dequantize_qat_mxfp4_bf16_bits(re_enc_from_f32.qweight, re_enc_from_f32.ue8m0_scales),
        qat_bf16_bits,
    )

    # 3. IEEE round-to-nearest-even midpoint tie breaking at unit scale (amax = 6.0 -> ue8m0 = 127)
    tie_row = np.zeros((1, 32), dtype=np.float32)
    tie_inputs = [0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00, 6.00]
    expected_ties = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0]
    tie_row[0, : len(tie_inputs)] = tie_inputs
    tie_row[0, 8 : 8 + len(tie_inputs)] = [-v for v in tie_inputs]
    tie_enc = quantize_qat_mxfp4(tie_row)
    assert int(tie_enc.ue8m0_scales[0, 0]) == 127
    tie_deq = dequantize_qat_mxfp4(tie_enc)
    assert tie_deq[0, : len(expected_ties)].tolist() == expected_ties
    assert tie_deq[0, 8 : 8 + len(expected_ties)].tolist() == [-v for v in expected_ties]

    # 4. General Gaussian BF16 matrix achieves clean FP4 SQNR (~18-20 dB) at 4.25 bpw
    gauss_w = rng.standard_normal((64, 256), dtype=np.float32) * np.float32(0.05)
    gauss_enc = quantize_qat_mxfp4(gauss_w)
    assert gauss_enc.effective_bpw == 4.25
    assert gauss_enc.sqnr_db > 17.0


# ---------------------------------------------------------------------------
# SM86 CUDA GPU tests (run with `CUDA_VISIBLE_DEVICES=1`)
# ---------------------------------------------------------------------------


def _compute_ref_bf16_full_fp32_accum(x, w_deq_bf16):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    # Disable cuBLAS BF16 Split-K reduced-precision workspace reduction so the reference
    # `F.linear(x, dequant_bf16)` honors true FP32 accumulation like BitLoom's WxA16 contract.
    prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        return F.linear(x, w_deq_bf16)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev


def _assert_bf16_gemm_parity(y_bf16, x_bf16, w_deq_bf16, ref_f32, *, label: str) -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    ref_bf16 = _compute_ref_bf16_full_fp32_accum(x_bf16, w_deq_bf16)
    y_f32 = y_bf16.to(torch.float32)
    ref_bf16_f32 = ref_bf16.to(torch.float32)

    for target_bf16, tag in ((ref_bf16, "cublas_bf16"), (ref_f32.to(torch.bfloat16), "fp32_ref")):
        y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
        r_bits = target_bf16.contiguous().view(torch.int16).to(torch.int32)
        y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
        r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)
        ulp_diff = (y_ord - r_ord).abs()
        rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
        significant = ref_f32.abs() > (1e-3 * rms)
        max_ulp = int(ulp_diff[significant].max().item()) if bool(significant.any().item()) else 0
        assert max_ulp <= 2, f"[{label}:{tag}] max_ulp={max_ulp} > 2"

    cos = float(
        F.cosine_similarity(y_f32.reshape(1, -1), ref_bf16_f32.reshape(1, -1), dim=-1).item()
    )
    assert cos > 0.99999, f"[{label}] cosine_similarity={cos:.8f} <= 0.99999"


@_SKIP_GPU
def test_cuda_exhaustive_4096_pairs_zero_fp_mul_bit_exact() -> None:
    """Exhaustively probe all 4,096 (nibble, ue8m0) pairs across every CUDA kernel tier."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        dequantize_qat_mxfp4_to_bf16,
        pack_qat_mxfp4_for_gpu,
    )

    # 1. Finite scales 0..254 (255 rows x 32 cols: cols 0..15 hold nibbles 0..15, cols 16..31 zero)
    nib_255 = np.zeros((255, 32), dtype=np.uint8)
    for c in range(16):
        nib_255[:, c] = c
    sc_255 = np.arange(255, dtype=np.uint8).reshape(255, 1)

    core_pack_255 = pack_mxfp4_matrix(nib_255.tolist(), sc_255.tolist())
    expected_bits_255 = np.array(dequantize_mxfp4_to_bf16_bits(core_pack_255), dtype=np.uint16)

    gpu_pack_32 = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(nib_255).cuda(),
        torch.from_numpy(sc_255).cuda(),
    )
    deq_gpu_bits = (
        dequantize_qat_mxfp4_to_bf16(gpu_pack_32).cpu().view(torch.int16).numpy().view(np.uint16)
    )
    assert np.array_equal(deq_gpu_bits, expected_bits_255)

    # Probe K=32 through M=1 (GEMV) one-hot basis vectors AND M=32 (general fallback) identity!
    eye32 = torch.eye(32, device="cuda", dtype=torch.bfloat16)
    y_general = qat_mxfp4_gemm(eye32, gpu_pack_32)  # [32, 255] -> transpose is [255, 32]
    got_general_bits = y_general.T.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(got_general_bits[:, :16], expected_bits_255[:, :16])

    got_gemv_cols = []
    for c in range(16):
        y_c = qat_mxfp4_gemm(eye32[c : c + 1], gpu_pack_32)  # [1, 255] -> GEMV path!
        got_gemv_cols.append(y_c.squeeze(0))
    got_gemv = torch.stack(got_gemv_cols, dim=1)  # [255, 16]
    got_gemv_bits = got_gemv.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(got_gemv_bits, expected_bits_255[:, :16])

    # 2. Also probe K=256 fast Tensor Core paths (`tc_smallm` at M=8 & `prefill_direct_tc` at M=32)
    nib_k256 = np.zeros((255, 256), dtype=np.uint8)
    nib_k256[:, :16] = nib_255[:, :16]
    sc_k256 = np.repeat(sc_255, 8, axis=1)
    gpu_pack_256 = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(nib_k256).cuda(),
        torch.from_numpy(sc_k256).cuda(),
    )
    eye256 = torch.eye(256, device="cuda", dtype=torch.bfloat16)

    # M=8 chunks -> exercises Kernel 2 (`decode_qat_mxfp4_tc_smallm_kernel`)
    y_tc8_lo = qat_mxfp4_gemm(eye256[:8], gpu_pack_256)
    y_tc8_hi = qat_mxfp4_gemm(eye256[8:16], gpu_pack_256)
    y_tc8 = torch.cat([y_tc8_lo, y_tc8_hi], dim=0).T.contiguous()
    got_tc8_bits = y_tc8.cpu().view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(got_tc8_bits, expected_bits_255[:, :16])

    # M=32 -> exercises Kernel 3 (`prefill_qat_mxfp4_direct_tc_kernel`)
    y_tc32 = qat_mxfp4_gemm(eye256[:32], gpu_pack_256)[:16].T.contiguous()
    got_tc32_bits = y_tc32.cpu().view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(got_tc32_bits, expected_bits_255[:, :16])

    # 3. Verify ue8m0 == 255 produces NaN in CUDA kernels as well
    nib_nan = np.arange(32, dtype=np.uint8).reshape(1, 32) & 0xF
    sc_nan = np.array([[255]], dtype=np.uint8)
    gpu_nan = pack_qat_mxfp4_for_gpu(
        torch.from_numpy(nib_nan).cuda(),
        torch.from_numpy(sc_nan).cuda(),
    )
    assert bool(torch.isnan(dequantize_qat_mxfp4_to_bf16(gpu_nan)).all().item())
    y_nan = qat_mxfp4_gemm(torch.ones((1, 32), device="cuda", dtype=torch.bfloat16), gpu_nan)
    assert bool(torch.isnan(y_nan).all().item())


@_SKIP_GPU
def test_qat_mxfp4_gemm_numerical_accuracy_grid_and_llm_shapes() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        QatMxfp4GpuWeight,
        dequantize_qat_mxfp4_to_bf16,
        quantize_bf16_to_qat_mxfp4_gpu,
    )

    # 1. Batch grid + 3D input + from_tensors roundtrip on 256 x 1024
    gen = torch.Generator(device="cuda").manual_seed(42)
    w_raw = torch.randn((256, 1024), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    packed = quantize_bf16_to_qat_mxfp4_gpu(w_raw)
    assert packed.effective_bpw() == 4.25

    reloaded = QatMxfp4GpuWeight.from_tensors(
        {"proj.qweight": packed.qweight, "proj.ue8m0_scales": packed.ue8m0_scales},
        prefix="proj",
    )
    assert torch.equal(reloaded.qweight, packed.qweight)
    assert torch.equal(reloaded.ue8m0_scales, packed.ue8m0_scales)

    w_deq_bf16 = dequantize_qat_mxfp4_to_bf16(packed)
    w_deq_f32 = w_deq_bf16.to(torch.float32)

    for m in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        x = torch.randn((m, 1024), generator=gen, device="cuda", dtype=torch.bfloat16)
        y = qat_mxfp4_gemm(x, packed)
        ref_f32 = x.to(torch.float32) @ w_deq_f32.T
        _assert_bf16_gemm_parity(y, x, w_deq_bf16, ref_f32, label=f"grid_256x1024_M{m}")

    # 3D activation [2, 5, 1024] + raw tensor overload
    x3d = torch.randn((2, 5, 1024), generator=gen, device="cuda", dtype=torch.bfloat16)
    y3d = qat_mxfp4_gemm(x3d, packed.qweight, packed.ue8m0_scales)
    assert y3d.shape == (2, 5, 256)
    _assert_bf16_gemm_parity(
        y3d.reshape(10, 256),
        x3d.reshape(10, 1024),
        w_deq_bf16,
        x3d.reshape(10, 1024).float() @ w_deq_f32.T,
        label="3d_2x5x1024",
    )

    # 2. Non-256-aligned K % 32 == 0 and odd N edge shapes
    for m, n_rows, k_cols in (
        (1, 19, 32),
        (2, 37, 96),
        (5, 33, 160),
        (17, 65, 288),
        (65, 97, 512),
    ):
        w_edge = (
            torch.randn((n_rows, k_cols), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
        )
        p_edge = quantize_bf16_to_qat_mxfp4_gpu(w_edge)
        deq_edge = dequantize_qat_mxfp4_to_bf16(p_edge)
        x_edge = torch.randn((m, k_cols), generator=gen, device="cuda", dtype=torch.bfloat16)
        y_edge = qat_mxfp4_gemm(x_edge, p_edge)
        _assert_bf16_gemm_parity(
            y_edge,
            x_edge,
            deq_edge,
            x_edge.float() @ deq_edge.float().T,
            label=f"edge_M{m}_N{n_rows}_K{k_cols}",
        )

    # 3. Real LLM shapes (including 4096x14336, 14336x4096, 8192x8192) at B=1, 8, 64
    from bitloom_kernels.qat_mxfp4_cuda import pack_qat_mxfp4_for_gpu  # noqa: PLC0415

    for n_rows, k_cols in ((4096, 14336), (14336, 4096), (8192, 8192)):
        nib_bytes = torch.randint(
            0, 256, (n_rows, k_cols // 2), generator=gen, device="cuda", dtype=torch.int32
        ).to(torch.uint8)
        sc_gpu = torch.randint(
            118, 129, (n_rows, k_cols // 32), generator=gen, device="cuda", dtype=torch.int32
        ).to(torch.uint8)

        p_llm = pack_qat_mxfp4_for_gpu(nib_bytes, sc_gpu)
        deq_llm = dequantize_qat_mxfp4_to_bf16(p_llm)
        deq_llm_f32 = deq_llm.to(torch.float32)

        for m in (1, 8, 64):
            x_llm = torch.randn((m, k_cols), generator=gen, device="cuda", dtype=torch.bfloat16)
            y_llm = qat_mxfp4_gemm(x_llm, p_llm)
            _assert_bf16_gemm_parity(
                y_llm,
                x_llm,
                deq_llm,
                x_llm.float() @ deq_llm_f32.T,
                label=f"llm_{n_rows}x{k_cols}_B{m}",
            )
        del nib_bytes, sc_gpu, p_llm, deq_llm, deq_llm_f32


@_SKIP_GPU
def test_qat_mxfp4_rejects_int8_activations_and_dispatcher() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import ensure_qat_mxfp4_ops_registered, qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import quantize_bf16_to_qat_mxfp4_gpu  # noqa: PLC0415

    ensure_qat_mxfp4_ops_registered()

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.QAT_MXFP4,
        logical_bits=4,
        scale_granularity=ScaleGranularity.GROUP_32,
    )
    decision = select_backend(spec, activation=ActivationDtype.BF16, sm=86)
    assert decision.backend.name == "bitloom_qat_mxfp4_wxa16"
    assert decision.backend.implemented is True
    assert decision.backend.fused_register_decode is True
    assert decision.fallback_reason is None

    p = quantize_bf16_to_qat_mxfp4_gpu(torch.randn((64, 256), device="cuda", dtype=torch.bfloat16))
    x_int8 = torch.randint(-5, 5, (4, 256), device="cuda", dtype=torch.int8)

    raised_wrapper = False
    try:
        qat_mxfp4_gemm(x_int8, p)
    except TypeError:
        raised_wrapper = True
    assert raised_wrapper, "qat_mxfp4_gemm must reject INT8 activations"

    raised_op = False
    try:
        torch.ops.bitloom.qat_mxfp4_gemm(x_int8, p.qweight, p.ue8m0_scales)
    except RuntimeError:
        raised_op = True
    assert raised_op, "bitloom::qat_mxfp4_gemm C++ op must reject INT8 activations"


@_SKIP_GPU
def test_qat_mxfp4_fake_tensor_cuda_graph_and_coexistence_with_escape_int6() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_escape_int6_ops_registered,
        ensure_qat_mxfp4_ops_registered,
        escape_int6_gemm,
        qat_mxfp4_gemm,
    )
    from bitloom_kernels.qat_mxfp4_cuda import quantize_bf16_to_qat_mxfp4_gpu  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    # 1. Verify TORCH_LIBRARY_FRAGMENT coexistence with escape_int6 in the same process
    ensure_qat_mxfp4_ops_registered()
    ensure_escape_int6_ops_registered()

    gen = torch.Generator(device="cuda").manual_seed(777)
    w_mxfp4 = quantize_bf16_to_qat_mxfp4_gpu(
        torch.randn((512, 1024), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    )
    q_esc = torch.randint(-20, 21, (512, 1024), generator=gen, device="cuda", dtype=torch.int8)
    rs_esc = torch.full((512,), 0.02, device="cuda", dtype=torch.float32)
    w_esc = pack_escape_int6_for_gpu(q_esc, rs_esc, logical_bits=6, k_group=256)

    x_co = torch.randn((4, 1024), generator=gen, device="cuda", dtype=torch.bfloat16)
    assert qat_mxfp4_gemm(x_co, w_mxfp4).shape == (4, 512)
    assert escape_int6_gemm(x_co, w_esc).shape == (4, 512)

    # 2. FakeTensorMode (`register_fake`) verification
    with FakeTensorMode() as fake_mode:
        fx = fake_mode.from_tensor(x_co)
        fqw = fake_mode.from_tensor(w_mxfp4.qweight)
        fsc = fake_mode.from_tensor(w_mxfp4.ue8m0_scales)
        fy = torch.ops.bitloom.qat_mxfp4_gemm(fx, fqw, fsc)
        assert fy.shape == (4, 512)
        assert fy.dtype == torch.bfloat16
        assert fy.device == fx.device

    # 3. CUDAGraph capture & replay bit-exact parity (`torch.equal == True`) for B=1, 8, 64
    for m in (1, 8, 64):
        static_x = torch.randn((m, 1024), generator=gen, device="cuda", dtype=torch.bfloat16)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                _ = qat_mxfp4_gemm(static_x, w_mxfp4)
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side_stream):
            static_y = qat_mxfp4_gemm(static_x, w_mxfp4)

        for step in range(3):
            new_x = torch.randn((m, 1024), generator=gen, device="cuda", dtype=torch.bfloat16) * (
                1.0 + 0.3 * step
            )
            static_x.copy_(new_x)
            graph.replay()
            torch.cuda.synchronize()
            eager_y = qat_mxfp4_gemm(new_x, w_mxfp4)
            assert torch.equal(static_y, eager_y), f"CUDA Graph mismatch at M={m}, step={step}"


if __name__ == "__main__":
    test_core_mxfp4_zero_dependencies_and_csrc_present()
    test_e2m1_all_16_codewords_and_extreme_ue8m0_oracle()
    test_exhaustive_4096_pairs_core_vs_packer_bit_exact()
    test_packer_transcode_and_quantize_roundtrip()
    if _HAS_CUDA_SM80:
        test_cuda_exhaustive_4096_pairs_zero_fp_mul_bit_exact()
        test_qat_mxfp4_gemm_numerical_accuracy_grid_and_llm_shapes()
        test_qat_mxfp4_rejects_int8_activations_and_dispatcher()
        test_qat_mxfp4_fake_tensor_cuda_graph_and_coexistence_with_escape_int6()
        print("ALL CPU + CUDA SM86 QAT_MXFP4 TESTS PASSED!")
    else:
        print("ALL CPU QAT_MXFP4 TESTS PASSED (CUDA SM>=80 not available).")
