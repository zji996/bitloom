"""Tests for lossless `bitmap_bf16` (`bitmap_bf16_fp8`) bit-exact packing and SM86 CUDA kernels.

Runs pure-Python & vectorized NumPy 0-bit lossless verification in the CPU-only `.venv` fast gate
without importing `torch`, and executes full SM86 CUDA numerical parity (`max_ulp <= 2`,
`cosine_similarity > 0.99999`), `torch.cuda.CUDAGraph` capture/replay, `FakeTensorMode`,
safetensors zero-conversion loading, and real-weight (`Qwen3.5-0.8B` + `DFlash2`) verification
when an SM>=80 GPU is available.
"""

from __future__ import annotations

import importlib.util
import math
import os
import struct
import sys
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

from bitloom_core.bitmap import (  # noqa: E402
    BITMAP_ESCAPE_CODE,
    BitmapBf16BlockPack,
    bf16_u16_to_float,
    float_to_bf16_u16,
    pack_bitmap_bf16_matrix,
    reconstruct_bf16_u16,
    slice_bitmap_bf16_blocks_k,
    slice_bitmap_bf16_blocks_n,
    split_bf16_u16,
    unpack_bitmap_bf16_matrix,
)
from bitloom_core.schema import ActivationDtype, FormatPrimitive, LayerFormatSpec  # noqa: E402
from bitloom_kernels.bitmap_bf16_cuda import csrc_bitmap_bf16_dir  # noqa: E402
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_packer.encoders.bitmap_bf16 import (  # noqa: E402
    decode_bitmap_bf16,
    encode_bitmap_bf16,
    pack_bitmap_bf16_numpy,
    unpack_bitmap_bf16_numpy,
)

_MODEL_ROOT = Path(os.environ.get("BITLOOM_MODEL_DIR", "/models"))
_QWEN35_DIR = _MODEL_ROOT / "Qwen" / "Qwen3.5-0.8B"
_DFLASH2_DIR = _MODEL_ROOT / "RadixArk" / "Qwen4-35B-A3B-Dflash2"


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
# Pure-CPU 0-Bit Lossless Tests (always executed in `.venv` fast gate)
# ---------------------------------------------------------------------------


def test_bitmap_csrc_sources_and_lazy_torch_import() -> None:
    src_dir = csrc_bitmap_bf16_dir()
    if src_dir.is_dir():
        assert (src_dir / "bindings.cpp").is_file()
        assert (src_dir / "bitmap_bf16_cuda.cu").is_file()
        assert (src_dir / "bitmap_bf16_kernels.cuh").is_file()
    else:
        assert not src_dir.exists()

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
        decision = select_backend(
            LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16),
            activation=ActivationDtype.BF16,
            sm=86,
        )
        assert decision.backend.name == "bitloom_reference_cpu"
        assert decision.fallback_reason is not None


def test_pure_python_bf16_special_values_and_exhaustive_0bit_roundtrip() -> None:
    # Special IEEE-754 BF16 boundary bit patterns:
    # +0.0, -0.0, min/max subnormals (+ and -), min/max normals (+ and -), +-Inf, qNaN, sNaN
    specials = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # +min subnormal
        0x007F,  # +max subnormal
        0x8001,  # -min subnormal
        0x807F,  # -max subnormal
        0x0080,  # +min normal
        0x7F7F,  # +max normal
        0x8080,  # -min normal
        0xFF7F,  # -max normal
        0x3F80,  # +1.0
        0xBF80,  # -1.0
        0x7F80,  # +Inf
        0xFF80,  # -Inf
        0x7FC0,  # canonical +qNaN
        0xFFC0,  # canonical -qNaN
        0x7FFF,  # max payload NaN
        0x7F81,  # +sNaN payload 1
        0xFF81,  # -sNaN payload 1
    ]
    for u16 in specials:
        sm, exp = split_bf16_u16(u16)
        assert reconstruct_bf16_u16(sm, exp) == u16

    # Check float <-> bf16_u16 signed zero & infinity preservation
    assert float_to_bf16_u16(0.0) == 0x0000
    assert float_to_bf16_u16(-0.0) == 0x8000
    assert math.copysign(1.0, bf16_u16_to_float(0x8000)) == -1.0
    assert math.isinf(bf16_u16_to_float(0x7F80)) and bf16_u16_to_float(0x7F80) > 0
    assert math.isinf(bf16_u16_to_float(0xFF80)) and bf16_u16_to_float(0xFF80) < 0
    assert math.isnan(bf16_u16_to_float(0x7FC0))

    # Build a pure-Python matrix covering special values + heavy-tail exponents + unaligned K
    row0 = [specials[i % len(specials)] for i in range(263)]
    # Heavy-tail LLM-like row (~82% in Top-3 exponents 121, 122, 120)
    heavy_exps = [121] * 110 + [122] * 65 + [120] * 42 + [(90 + (i % 35)) for i in range(46)]
    row1 = [(((i & 1) << 15) | (heavy_exps[i] << 7) | ((i * 37) & 0x7F)) for i in range(263)]
    # 0% escape row (only 2 distinct exponents)
    row2 = [((123 << 7) | (i & 0x7F)) if (i % 3) else ((124 << 7) | (i & 0x7F)) for i in range(263)]
    # 100%-escape K-block under per_row_dict=False (uses exponent 50 absent from global Top-3)
    row3 = [((50 << 7) | (i & 0x7F)) for i in range(263)]
    mat = [row0, row1, row2, row3]

    for k_group in (128, 256):
        for per_row in (True, False):
            pack = pack_bitmap_bf16_matrix(mat, k_group=k_group, per_row_dict=per_row)
            restored = unpack_bitmap_bf16_matrix(pack)
            assert restored == mat

            # Row slicing & K-block slicing 0-bit identity
            sub_n = slice_bitmap_bf16_blocks_n(pack, 1, 3)
            assert unpack_bitmap_bf16_matrix(sub_n) == mat[1:3]
            sub_k = slice_bitmap_bf16_blocks_k(pack, k_group, 263)
            assert unpack_bitmap_bf16_matrix(sub_k) == [r[k_group:263] for r in mat]

    # Empty matrix edge cases
    empty_0x0 = pack_bitmap_bf16_matrix([], k_group=256)
    assert unpack_bitmap_bf16_matrix(empty_0x0) == []
    empty_3x0 = pack_bitmap_bf16_matrix([[], [], []], k_group=256)
    assert unpack_bitmap_bf16_matrix(empty_3x0) == [[], [], []]


def test_numpy_encoder_exhaustive_65536_patterns_and_core_byte_parity() -> None:
    import numpy as np  # noqa: PLC0415

    # Exhaustively test ALL 65,536 16-bit BF16 values (0x0000..0xFFFF) in 256x256
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    p_np = pack_bitmap_bf16_numpy(all_u16, k_group=256, per_row_dict=True)
    assert np.array_equal(unpack_bitmap_bf16_numpy(p_np), all_u16)

    # Byte-for-byte parity between pure-Python oracle and vectorized NumPy encoder
    rng = np.random.default_rng(20261211)
    # Mix heavy-tail normal weights with explicit specials
    w_aligned = (rng.standard_normal((16, 256)) * 0.02).astype(np.float32)
    enc_aligned = encode_bitmap_bf16(w_aligned, k_group=256, per_row_dict=True)
    assert enc_aligned.top3_coverage > 0.65
    assert enc_aligned.effective_bpw < 13.0

    w_f32 = (rng.standard_normal((17, 269)) * 0.02).astype(np.float32)
    encoded = encode_bitmap_bf16(w_f32, k_group=128, per_row_dict=True)
    assert encoded.top3_coverage > 0.65
    u16_from_f32 = decode_bitmap_bf16(encoded, as_u16=True)

    # Inject NaNs, +-Inf, -0.0, subnormals directly into u16
    u16_from_f32[0, 0] = np.uint16(0x8000)
    u16_from_f32[0, 1] = np.uint16(0x0001)
    u16_from_f32[0, 2] = np.uint16(0x7F80)
    u16_from_f32[0, 3] = np.uint16(0xFF80)
    u16_from_f32[0, 4] = np.uint16(0x7FFF)
    u16_from_f32[0, 5] = np.uint16(0xFF81)

    for k_group in (128, 256):
        for per_row in (True, False):
            core_pack = pack_bitmap_bf16_matrix(
                u16_from_f32.tolist(), k_group=k_group, per_row_dict=per_row
            )
            np_pack = pack_bitmap_bf16_numpy(u16_from_f32, k_group=k_group, per_row_dict=per_row)
            assert np_pack == core_pack
            assert np.array_equal(unpack_bitmap_bf16_numpy(np_pack), u16_from_f32)

    # Verify corrupt stream rejection
    bad_pack = BitmapBf16BlockPack(
        rows=core_pack.rows,
        cols=core_pack.cols,
        k_group=core_pack.k_group,
        per_row_dict=core_pack.per_row_dict,
        sign_mant=core_pack.sign_mant,
        exp_bitmap=core_pack.exp_bitmap,
        exp_dict=core_pack.exp_dict,
        escape_exps=core_pack.escape_exps[:-1],
        block_escape_offsets=core_pack.block_escape_offsets,
    )
    raised = False
    try:
        unpack_bitmap_bf16_matrix(bad_pack)
    except ValueError:
        raised = True
    assert raised
    assert BITMAP_ESCAPE_CODE == 3


# ---------------------------------------------------------------------------
# SM86 CUDA Kernel Verification Tests (`CUDA_VISIBLE_DEVICES=0`)
# ---------------------------------------------------------------------------


def _assert_bf16_gemm_close(y_bf16, x_bf16, w_bf16, *, label: str = "") -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    ref_f32 = x_bf16.to(torch.float32) @ w_bf16.to(torch.float32).T
    ref_rn_bf16 = ref_f32.to(torch.bfloat16)
    ref_cublas = F.linear(x_bf16, w_bf16)

    y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
    r_bits = ref_rn_bf16.contiguous().view(torch.int16).to(torch.int32)
    c_bits = ref_cublas.contiguous().view(torch.int16).to(torch.int32)

    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)
    c_ord = torch.where(c_bits < 0, -0x8000 - c_bits, c_bits)

    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    sig = ref_f32.abs() > (1e-3 * rms)
    ulp_vs_f32 = int((y_ord - r_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0
    ulp_vs_cublas = int((y_ord - c_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0
    max_ulp = min(ulp_vs_f32, ulp_vs_cublas)

    cos = float(
        F.cosine_similarity(
            y_bf16.reshape(-1, y_bf16.shape[-1]).float(),
            ref_cublas.reshape(-1, ref_cublas.shape[-1]).float(),
            dim=-1,
        )
        .min()
        .item()
    )
    assert max_ulp <= 2, (
        f"[{label}] max_ulp={max_ulp} (vs_f32={ulp_vs_f32}, vs_cublas={ulp_vs_cublas}), cos={cos}"
    )
    assert cos > 0.99999, f"[{label}] cosine_similarity={cos:.8f} <= 0.99999"


@_SKIP_GPU
def test_gpu_pack_unpack_matches_core_oracle_and_coexists_with_escape_int6() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        pack_bitmap_bf16_for_gpu,
        unpack_bitmap_bf16_from_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_bf16_gemm,
        ensure_bitmap_bf16_ops_registered,
        ensure_escape_int6_ops_registered,
    )

    # Verify TORCH_LIBRARY + TORCH_LIBRARY_FRAGMENT coexist cleanly in one process
    ensure_escape_int6_ops_registered()
    ensure_bitmap_bf16_ops_registered()

    spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16)
    decision = select_backend(spec, activation=ActivationDtype.BF16, sm=86)
    assert decision.backend.name == "bitloom_bitmap_fp_wxa16"
    assert decision.backend.implemented is True
    assert decision.backend.fused_register_decode is True
    assert decision.fallback_reason is None

    gen = torch.Generator(device="cpu").manual_seed(1234)
    for k_group in (128, 256):
        for per_row in (True, False):
            for n_rows, k_cols in ((16, 256), (19, 259), (7, 13)):
                w_cpu = (
                    torch.randn((n_rows, k_cols), generator=gen, dtype=torch.float32) * 0.03
                ).to(torch.bfloat16)
                u16_list = (w_cpu.view(torch.int16).to(torch.int32) & 0xFFFF).tolist()
                core_pack = pack_bitmap_bf16_matrix(u16_list, k_group=k_group, per_row_dict=per_row)
                expected_bo = struct.pack(
                    f"<{len(core_pack.block_escape_offsets)}I", *core_pack.block_escape_offsets
                )

                for dev in ("cpu", "cuda:0"):
                    gpu_pack = pack_bitmap_bf16_for_gpu(
                        w_cpu.to(dev), k_group=k_group, per_row_dict=per_row
                    )
                    assert gpu_pack.num_escapes == core_pack.num_escapes
                    assert gpu_pack.sign_mant.cpu().numpy().tobytes() == core_pack.sign_mant
                    assert (
                        gpu_pack.exp_bitmap.cpu().numpy().astype("<u4").tobytes()
                        == core_pack.exp_bitmap
                    )
                    assert gpu_pack.exp_dict.cpu().numpy().tobytes() == core_pack.exp_dict
                    assert gpu_pack.escape_exps.cpu().numpy().tobytes() == core_pack.escape_exps
                    assert (
                        gpu_pack.block_escape_offsets.cpu().numpy().astype("<u4").tobytes()
                        == expected_bo
                    )
                    unp = unpack_bitmap_bf16_from_gpu(gpu_pack).cpu()
                    assert torch.equal(unp.view(torch.int16), w_cpu.view(torch.int16))

    # Single-path WxA16 contract: must reject INT8 activations
    w_small = torch.randn((32, 256), device="cuda:0", dtype=torch.bfloat16)
    pk_small = pack_bitmap_bf16_for_gpu(w_small)
    rejected = False
    try:
        bitmap_bf16_gemm(
            torch.randint(-5, 5, (2, 256), device="cuda:0", dtype=torch.int8), pk_small
        )
    except TypeError:
        rejected = True
    assert rejected, "bitmap_bf16_gemm must reject INT8 activations"


@_SKIP_GPU
def test_bitmap_bf16_gemm_numerical_accuracy_and_extreme_escape_rates() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import pack_bitmap_bf16_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import bitmap_bf16_gemm  # noqa: PLC0415

    torch.manual_seed(2026)
    n_rows, k_cols = 256, 1024

    # 1. Realistic heavy-tail BF16 weight matrix
    w_normal = torch.randn((n_rows, k_cols), device="cuda:0", dtype=torch.bfloat16) * 0.02

    # 2. 0% escape matrix (every weight uses only 3 exponents: 120, 121, 122)
    exps_zero_esc = torch.randint(120, 123, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    mants = torch.randint(0, 128, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    signs = torch.randint(0, 2, (n_rows, k_cols), device="cuda:0", dtype=torch.int32) << 15
    w_zero_esc = (signs | (exps_zero_esc << 7) | mants).to(torch.int16).view(torch.bfloat16)

    # 3. High escape matrix (~96% escape rate + rows with 100% block escapes under global dict)
    exps_high = torch.randint(100, 127, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    exps_high[:220] = torch.randint(120, 123, (220, k_cols), device="cuda:0", dtype=torch.int32)
    exps_high[220:] = 115  # 100% (256/256) escape blocks when per_row_dict=False!
    w_100blk = (signs | (exps_high << 7) | mants).to(torch.int16).view(torch.bfloat16)

    for tag, w_mat, per_row in (
        ("normal_per_row", w_normal, True),
        ("normal_global", w_normal, False),
        ("zero_esc", w_zero_esc, True),
        ("full_256_blk_esc", w_100blk, False),
    ):
        pk = pack_bitmap_bf16_for_gpu(w_mat, k_group=256, per_row_dict=per_row)
        if tag == "zero_esc":
            assert pk.num_escapes == 0
        for m in (1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 64, 96):
            x = torch.randn((m, k_cols), device="cuda:0", dtype=torch.bfloat16) * 0.5
            y = bitmap_bf16_gemm(x, pk)
            _assert_bf16_gemm_close(y, x, w_mat, label=f"{tag}_M{m}")

    # 4. 3D activations, uint16 exp_bitmap view, k_group=128, and unaligned shapes
    pk_normal = pack_bitmap_bf16_for_gpu(w_normal, k_group=256, per_row_dict=True)
    x3d = torch.randn((2, 5, k_cols), device="cuda:0", dtype=torch.bfloat16)
    y3d = bitmap_bf16_gemm(x3d, pk_normal)
    _assert_bf16_gemm_close(
        y3d.reshape(10, n_rows), x3d.reshape(10, k_cols), w_normal, label="3d_input"
    )

    bm_u16 = pk_normal.exp_bitmap.view(torch.uint16)
    x_u16_test = torch.randn((8, k_cols), device="cuda:0", dtype=torch.bfloat16)
    y_u16 = bitmap_bf16_gemm(
        x_u16_test,
        pk_normal.sign_mant,
        bm_u16,
        pk_normal.exp_dict,
        pk_normal.escape_exps,
        pk_normal.block_escape_offsets,
    )
    assert torch.equal(y_u16, bitmap_bf16_gemm(x_u16_test, pk_normal))

    for shape, kg in (((33, 517), 256), ((19, 259), 128), ((64, 384), 128)):
        w_un = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16) * 0.05
        pk_un = pack_bitmap_bf16_for_gpu(w_un, k_group=kg, per_row_dict=True)
        for m in (1, 8, 19):
            x_un = torch.randn((m, shape[1]), device="cuda:0", dtype=torch.bfloat16)
            y_un = bitmap_bf16_gemm(x_un, pk_un)
            _assert_bf16_gemm_close(y_un, x_un, w_un, label=f"unaligned_{shape}_kg{kg}_M{m}")


@_SKIP_GPU
def test_bitmap_bf16_gemm_cuda_graph_fake_tensor_and_safetensors(
    tmp_path: Path | None = None,
) -> None:
    import tempfile  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        BitmapBf16GpuWeight,
        pack_bitmap_bf16_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_bf16_gemm,
        ensure_bitmap_bf16_ops_registered,
    )
    from bitloom_packer.safetensors_io import write_safetensors_file  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_bitmap_bf16_ops_registered()
    torch.manual_seed(77)

    # 1. CUDA Graph capture & replay across Decode (M=1), Small-Batch TC (M=8), Split-K (M=32), 3D
    n_out, k_in = 1024, 8192
    w = torch.randn((n_out, k_in), device="cuda:0", dtype=torch.bfloat16) * (k_in**-0.5)
    pk = pack_bitmap_bf16_for_gpu(w, k_group=256, per_row_dict=True)

    for shape in ((1, k_in), (8, k_in), (32, k_in), (2, 4, k_in)):
        static_x = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16)
        _ = bitmap_bf16_gemm(static_x, pk)
        torch.cuda.synchronize("cuda:0")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_y = bitmap_bf16_gemm(static_x, pk)

        for step in range(3):
            new_x = torch.randn(shape, device="cuda:0", dtype=torch.bfloat16) * (1.0 + 0.3 * step)
            static_x.copy_(new_x)
            graph.replay()
            torch.cuda.synchronize("cuda:0")
            eager_y = bitmap_bf16_gemm(new_x, pk)
            assert torch.equal(static_y, eager_y), f"CUDA Graph mismatch for shape={shape}"

    # Verify K=14336 (num_k_blocks=56 -> SPLIT_K=8 small-M TC & WARPS=7 GEMV) numerical accuracy
    w_k14k = torch.randn((128, 14336), device="cuda:0", dtype=torch.bfloat16) * (14336**-0.5)
    pk_k14k = pack_bitmap_bf16_for_gpu(w_k14k, k_group=256, per_row_dict=True)
    for m_k14k in (1, 8):
        x_k14k = torch.randn((m_k14k, 14336), device="cuda:0", dtype=torch.bfloat16)
        _assert_bf16_gemm_close(
            bitmap_bf16_gemm(x_k14k, pk_k14k), x_k14k, w_k14k, label=f"k14336_M{m_k14k}"
        )

    # 2. FakeTensorMode meta verification
    with FakeTensorMode() as fake_mode:
        fx = fake_mode.from_tensor(torch.empty((5, k_in), device="cuda:0", dtype=torch.bfloat16))
        fsm = fake_mode.from_tensor(pk.sign_mant)
        fbm = fake_mode.from_tensor(pk.exp_bitmap)
        fed = fake_mode.from_tensor(pk.exp_dict)
        fee = fake_mode.from_tensor(pk.escape_exps)
        fbo = fake_mode.from_tensor(pk.block_escape_offsets)
        fy = torch.ops.bitloom.bitmap_bf16_gemm(fx, fsm, fbm, fed, fee, fbo)
        assert fy.shape == (5, n_out)
        assert fy.dtype == torch.bfloat16
        assert fy.device == fx.device

    # 3. Zero-conversion safetensors round-trip
    def _run_st(work_dir: Path) -> None:
        w_np = (w[:64, :512].cpu().view(torch.int16).numpy()).view("<u2")
        enc = encode_bitmap_bf16(w_np, k_group=256, per_row_dict=True)
        st_path = work_dir / "bitmap_layer.safetensors"
        write_safetensors_file(st_path, enc.to_tensors(prefix="lm_head"))
        loaded_gpu = BitmapBf16GpuWeight.from_safetensors(
            st_path, "lm_head", in_features=512, device="cuda:0"
        )
        x_st = torch.randn((4, 512), device="cuda:0", dtype=torch.bfloat16)
        assert torch.equal(
            bitmap_bf16_gemm(x_st, loaded_gpu),
            bitmap_bf16_gemm(x_st, pack_bitmap_bf16_for_gpu(w[:64, :512])),
        )

    if tmp_path is not None:
        _run_st(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run_st(Path(td))


@_SKIP_GPU
def test_real_weights_qwen35_and_dflash2_0bit_and_gemm_parity() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        pack_bitmap_bf16_for_gpu,
        unpack_bitmap_bf16_from_gpu,
    )
    from bitloom_kernels.ops import bitmap_bf16_gemm  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    torch.manual_seed(99)

    if _QWEN35_DIR.is_dir():
        shards = sorted(_QWEN35_DIR.glob("*.safetensors"))
        if shards:
            with safe_open(str(shards[0]), framework="pt", device="cpu") as fh:
                # Slice 8192 vocab rows of embed_tokens [248320, 1024] for fast <1s gate check
                w_emb = fh.get_tensor("model.language_model.embed_tokens.weight")[:8192].to(
                    device="cuda:0", dtype=torch.bfloat16
                )
            pk_emb = pack_bitmap_bf16_for_gpu(w_emb, k_group=256, per_row_dict=True)
            assert pk_emb.effective_bpw() < 12.6
            assert torch.equal(
                unpack_bitmap_bf16_from_gpu(pk_emb).view(torch.int16),
                w_emb.view(torch.int16),
            )
            for m in (1, 8):
                x = torch.randn((m, int(w_emb.shape[1])), device="cuda:0", dtype=torch.bfloat16)
                y = bitmap_bf16_gemm(x, pk_emb)
                _assert_bf16_gemm_close(y, x, w_emb, label=f"qwen35_embed_M{m}")

    if _DFLASH2_DIR.is_dir():
        st_file = _DFLASH2_DIR / "model.safetensors"
        if st_file.is_file():
            with safe_open(str(st_file), framework="pt", device="cpu") as fh:
                for tname in (
                    "fc.weight",
                    "layers.0.mlp.gate_proj.weight",
                    "layers.0.attention_conv.kernel_projection.weight",
                ):
                    w_df = fh.get_tensor(tname).to(device="cuda:0", dtype=torch.bfloat16)
                    pk_df = pack_bitmap_bf16_for_gpu(w_df, k_group=256, per_row_dict=True)
                    assert pk_df.effective_bpw() < 12.8
                    assert torch.equal(
                        unpack_bitmap_bf16_from_gpu(pk_df).view(torch.int16),
                        w_df.view(torch.int16),
                    )
                    for m in (1, 8):
                        x = torch.randn(
                            (m, int(w_df.shape[1])), device="cuda:0", dtype=torch.bfloat16
                        )
                        y = bitmap_bf16_gemm(x, pk_df)
                        _assert_bf16_gemm_close(y, x, w_df, label=f"dflash2_{tname}_M{m}")


@_SKIP_GPU
def test_bitmap_bf16_embedding_and_cudagraph_first_capture_pool_safety() -> None:
    """Verify 0-ULP `bitmap_bf16_embedding` and CUDAGraph first-capture shared-pool safety."""
    import torch  # noqa: PLC0415
    from bitloom_core.schema import FormatPrimitive, LayerFormatSpec  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import pack_bitmap_bf16_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_bf16_embedding,
        ensure_bitmap_bf16_ops_registered,
    )
    from bitloom_vllm.linear import BitLoomEmbeddingMethod  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_bitmap_bf16_ops_registered()
    dev = torch.device("cuda:0")
    torch.manual_seed(20261211)

    for k_group in (128, 256):
        for per_row in (True, False):
            for k_dim in (2816, 263):
                w = torch.randn((320, k_dim), device=dev, dtype=torch.bfloat16) * 0.08
                pk = pack_bitmap_bf16_for_gpu(w, k_group=k_group, per_row_dict=per_row)
                for dtype in (torch.int64, torch.int32):
                    ids = torch.tensor([[0, 17, 319], [-1, 128, 320]], device=dev, dtype=dtype)
                    out = bitmap_bf16_embedding(
                        ids,
                        pk.sign_mant,
                        pk.exp_bitmap,
                        pk.exp_dict,
                        pk.escape_exps,
                        pk.block_escape_offsets,
                        k_dim,
                    )
                    assert out.shape == (2, 3, k_dim)
                    assert torch.equal(out[0].view(torch.int16), w[ids[0].long()].view(torch.int16))
                    assert torch.all(out[1, 0] == 0) and torch.all(out[1, 2] == 0)
                    assert torch.equal(out[1, 1].view(torch.int16), w[128].view(torch.int16))

    pk_m = pack_bitmap_bf16_for_gpu(
        torch.randn((64, 512), device=dev, dtype=torch.bfloat16), k_group=256
    )
    with FakeTensorMode() as fake_mode:
        f_ids = fake_mode.from_tensor(torch.zeros((3,), device=dev, dtype=torch.int64))
        f_out = torch.ops.bitloom.bitmap_bf16_embedding(
            f_ids,
            fake_mode.from_tensor(pk_m.sign_mant),
            fake_mode.from_tensor(pk_m.exp_bitmap),
            fake_mode.from_tensor(pk_m.exp_dict),
            fake_mode.from_tensor(pk_m.escape_exps),
            fake_mode.from_tensor(pk_m.block_escape_offsets),
            512,
        )
        assert f_out.shape == (3, 512) and f_out.dtype == torch.bfloat16

    # Regression test for Gemma4MTP Speculator: FIRST-EVER call to BitLoomEmbeddingMethod.embedding
    # happens inside CUDAGraph capture #1 sharing a memory pool with CUDAGraph capture #2!
    spec = LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16, k_group=256)
    method = BitLoomEmbeddingMethod(None, spec, prefix="embed_tokens", online_packing=True)
    layer = torch.nn.Module()
    w_ref = torch.randn((512, 2816), device=dev, dtype=torch.bfloat16) * 0.05
    layer.weight = torch.nn.Parameter(w_ref.clone(), requires_grad=False)
    method.process_weights_after_loading(layer)

    shared_pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())

    g1_ids = torch.tensor([1, 2, 3], device=dev, dtype=torch.long)
    g2_ids = torch.tensor([10], device=dev, dtype=torch.long)
    g1 = torch.cuda.CUDAGraph()
    g2 = torch.cuda.CUDAGraph()

    # Deliberately do NOT warm up `method.embedding(layer, ...)` before capturing g1!
    with torch.cuda.graph(g1, pool=shared_pool, stream=side):
        scratch1 = torch.full((65536,), 123456789, device=dev, dtype=torch.long)
        g1_out = method.embedding(layer, g1_ids) + scratch1[:2816].to(torch.bfloat16) * 0.0

    with torch.cuda.graph(g2, pool=shared_pool, stream=side):
        scratch2 = torch.full((65536,), 987654321, device=dev, dtype=torch.long)
        scratch2.mul_(3)
        g2_out = method.embedding(layer, g2_ids)

    torch.cuda.current_stream().wait_stream(side)
    g2_ids.fill_(277)
    g2.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(g2_out.view(torch.int16), w_ref[[277]].view(torch.int16))

    g1_ids.copy_(torch.tensor([42, 199, 511], device=dev, dtype=torch.long))
    g1.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(g1_out.view(torch.int16), w_ref[[42, 199, 511]].view(torch.int16))
    eager_after = method.embedding(layer, torch.tensor([0, 277, 511], device=dev))
    assert torch.equal(eager_after.view(torch.int16), w_ref[[0, 277, 511]].view(torch.int16))


if __name__ == "__main__":
    test_bitmap_csrc_sources_and_lazy_torch_import()
    test_pure_python_bf16_special_values_and_exhaustive_0bit_roundtrip()
    test_numpy_encoder_exhaustive_65536_patterns_and_core_byte_parity()
    if _HAS_CUDA_SM80:
        test_gpu_pack_unpack_matches_core_oracle_and_coexists_with_escape_int6()
        test_bitmap_bf16_gemm_numerical_accuracy_and_extreme_escape_rates()
        test_bitmap_bf16_gemm_cuda_graph_fake_tensor_and_safetensors()
        test_real_weights_qwen35_and_dflash2_0bit_and_gemm_parity()
        test_bitmap_bf16_embedding_and_cudagraph_first_capture_pool_safety()
        print("ALL BITMAP_BF16 CPU + CUDA SM86 + REAL WEIGHT TESTS PASSED!")
    else:
        print("ALL BITMAP_BF16 CPU 0-BIT TESTS PASSED (CUDA SM>=80 not available).")
