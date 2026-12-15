"""Tests for single-pass ``bitmap_fp8`` physical format, packers, SM86 CUDA kernels, and plugin.

Runs pure-Python & vectorized NumPy 0-ULP ``FP8 E4M3`` verification in the CPU-only ``.venv`` fast
gate without importing ``torch``, and executes full SM86 CUDA numerical parity (``max_ulp <= 2``,
``cosine_similarity > 0.99999``), non-256-aligned ``K=352/1056``, ``torch.cuda.CUDAGraph``
capture/replay (``torch.equal``), ``FakeTensorMode``, ``.safetensors`` & single-tensor flat arena
async offload, real ``Qwen3.5-4B`` attention weights (``SQNR >= 31.5 dB``), and single-model
3-primitive coexistence (``escape_int7`` + ``bitmap_fp8`` + ``bitmap_bf16``) on SM>=80 GPUs.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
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

from bitloom_core.bitmap import BITMAP_ESCAPE_CODE  # noqa: E402
from bitloom_core.bitmap_fp8 import (  # noqa: E402
    BitmapFp8BlockPack,
    float_to_fp8_e4m3_u8,
    fp8_e4m3_u8_to_bf16_u16,
    fp8_e4m3_u8_to_float,
    pack_bitmap_fp8_codes,
    pack_bitmap_fp8_matrix,
    reconstruct_fp8_e4m3_u8,
    slice_bitmap_fp8_blocks_k,
    slice_bitmap_fp8_blocks_n,
    split_fp8_e4m3_u8,
    unpack_bitmap_fp8_codes,
    unpack_bitmap_fp8_matrix,
)
from bitloom_core.schema import (  # noqa: E402
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
)
from bitloom_kernels.bitmap_fp8 import csrc_bitmap_fp8_dir  # noqa: E402
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_packer.encoders.bitmap_fp8 import (  # noqa: E402
    decode_bitmap_fp8,
    encode_bitmap_fp8,
    float32_to_fp8_e4m3_u8_numpy,
    pack_bitmap_fp8_numpy,
    quantize_fp8_e4m3_group_numpy,
    unpack_bitmap_fp8_codes_numpy,
    unpack_bitmap_fp8_numpy,
)

_QWEN35_4B_DIR = Path(os.environ.get("BITLOOM_MODEL_DIR", "/models")) / "Qwen" / "Qwen3.5-4B"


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
# Pure-CPU 0-ULP FP8 E4M3 Tests (always executed in `.venv` fast gate)
# ---------------------------------------------------------------------------


def test_bitmap_fp8_csrc_sources_and_lazy_torch_import() -> None:
    src_dir = csrc_bitmap_fp8_dir()
    if src_dir.is_dir():
        from bitloom_kernels.jit import get_kernel_extension_spec

        for fname in get_kernel_extension_spec("bitmap_fp8").required_files:
            assert (src_dir / fname).is_file(), f"Missing {fname}"
    else:
        assert not src_dir.exists()

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
        decision = select_backend(
            LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=8,
                scale_granularity=ScaleGranularity.GROUP_128,
            ),
            activation=ActivationDtype.BF16,
            sm=86,
        )
        assert decision.backend.name == "bitloom_reference_cpu"
        assert decision.fallback_reason is not None


def test_pure_python_fp8_e4m3_exhaustive_256_patterns_and_0bit_roundtrip() -> None:
    # 1. Exhaustive check across ALL 256 8-bit `float8_e4m3fn` patterns (0x00..0xFF)
    for u8 in range(256):
        sm4, exp4 = split_fp8_e4m3_u8(u8)
        assert reconstruct_fp8_e4m3_u8(sm4, exp4) == u8
        bf16_u16 = fp8_e4m3_u8_to_bf16_u16(u8)
        fval = fp8_e4m3_u8_to_float(u8)
        if (u8 & 0x7F) == 0x7F:
            assert bf16_u16 == 0x7FC0
            assert math.isnan(fval)
        else:
            assert float_to_fp8_e4m3_u8(fval) == u8

    # Signed zero, saturation (+-448.0 / +-Inf -> 0x7E / 0xFE), and min subnormal (2^-9)
    assert float_to_fp8_e4m3_u8(0.0) == 0x00
    assert float_to_fp8_e4m3_u8(-0.0) == 0x80
    assert math.copysign(1.0, fp8_e4m3_u8_to_float(0x80)) == -1.0
    assert fp8_e4m3_u8_to_float(0x01) == 2.0**-9
    assert fp8_e4m3_u8_to_float(0x7E) == 448.0
    assert fp8_e4m3_u8_to_float(0xFE) == -448.0
    assert float_to_fp8_e4m3_u8(1000.0) == 0x7E
    assert float_to_fp8_e4m3_u8(-float("inf")) == 0xFE

    # 2. Matrix packing across all 256 codewords, heavy-tail row, 0% escape row, 100% block escape,
    #    and odd escape-count slicing (`slice_bitmap_fp8_blocks_n` / `slice_bitmap_fp8_blocks_k`)
    k_odd = 263
    row0 = [i & 0xFF for i in range(k_odd)]
    heavy_exps = [7] * 112 + [6] * 60 + [8] * 38 + [(i % 16) for i in range(k_odd - 210)]
    row1 = [(((i & 1) << 7) | (heavy_exps[i] << 3) | (i & 0x7)) for i in range(k_odd)]
    row2 = [((7 << 3) | (i & 0x7)) if (i % 2) else ((6 << 3) | (i & 0x7)) for i in range(k_odd)]
    row3 = [((2 << 3) | (i & 0x7)) for i in range(k_odd)]  # 100% escapes under global dict
    codes_mat = [row0, row1, row2, row3]
    num_groups = (k_odd + 127) // 128
    scales_u16 = [[0x3C00 + r * 0x10 + g for g in range(num_groups)] for r in range(4)]

    for k_group in (128, 256):
        for per_row in (True, False):
            pack = pack_bitmap_fp8_codes(
                codes_mat, scales_u16, k_group=k_group, per_row_dict=per_row
            )
            unp_codes, unp_scales = unpack_bitmap_fp8_codes(pack)
            assert unp_codes == codes_mat
            assert unp_scales == scales_u16

            sub_n = slice_bitmap_fp8_blocks_n(pack, 1, 3)
            sub_n_codes, sub_n_scales = unpack_bitmap_fp8_codes(sub_n)
            assert sub_n_codes == codes_mat[1:3]
            assert sub_n_scales == scales_u16[1:3]

            sub_k = slice_bitmap_fp8_blocks_k(pack, k_group, k_odd)
            sub_k_codes, _ = unpack_bitmap_fp8_codes(sub_k)
            assert sub_k_codes == [r[k_group:k_odd] for r in codes_mat]

    # End-to-end pure-Python float quantization + unpack check
    float_mat = [[math.sin(r * 17 + c * 0.13) * 0.05 for c in range(256)] for r in range(3)]
    f_pack = pack_bitmap_fp8_matrix(float_mat, k_group=128, per_row_dict=True)
    f_restored = unpack_bitmap_fp8_matrix(f_pack)
    assert len(f_restored) == 3 and len(f_restored[0]) == 256
    assert 6.5 < f_pack.effective_bpw() < 8.0

    # Empty matrix edge cases
    assert unpack_bitmap_fp8_codes(pack_bitmap_fp8_codes([], [], k_group=256)) == ([], [])
    assert unpack_bitmap_fp8_codes(pack_bitmap_fp8_codes([[], []], [[], []], k_group=256)) == (
        [[], []],
        [[], []],
    )


def test_numpy_encoder_core_byte_parity_and_checkpoint_roundtrip() -> None:
    import numpy as np  # noqa: PLC0415
    from bitloom_packer.encoders.checkpoint import dequantize_packed_tensors  # noqa: PLC0415
    from bitloom_packer.safetensors_io import (  # noqa: PLC0415
        read_safetensors_header,
        write_safetensors_file,
    )

    # 1. Exhaustive 256-codeword 0-bit identity in NumPy
    all_u8 = np.arange(256, dtype=np.uint8).reshape(16, 16)
    sc_u16 = np.full((16, 1), 0x3F80, dtype=np.uint16)
    p256 = pack_bitmap_fp8_numpy(all_u8, group_scales=sc_u16, k_group=128, per_row_dict=True)
    unp256, unpsc256 = unpack_bitmap_fp8_codes_numpy(p256)
    assert np.array_equal(unp256, all_u8)
    assert np.array_equal(unpsc256, sc_u16)

    # Verify float32_to_fp8_e4m3_u8_numpy handles NaN/Inf/-0.0 cleanly with zero warnings
    specials_f32 = np.array(
        [[0.0, -0.0, 2.0**-9, 448.0, -448.0, 1e6, -np.inf, np.nan]], dtype=np.float32
    )
    specials_u8 = float32_to_fp8_e4m3_u8_numpy(specials_f32)
    expected_u8 = np.array(
        [[float_to_fp8_e4m3_u8(float(v)) for v in specials_f32[0]]], dtype=np.uint8
    )
    assert np.array_equal(specials_u8[:, :7], expected_u8[:, :7])
    assert (int(specials_u8[0, 7]) & 0x7F) == 0x7F

    # 2. Realistic Gaussian weight matrix compression & SQNR check (including non-256 K=352)
    rng = np.random.default_rng(20261211)
    w_aligned = (rng.standard_normal((32, 512)) * 0.02).astype(np.float32)
    enc = encode_bitmap_fp8(w_aligned, k_group=256, per_row_dict=True, device="cpu")
    assert enc.top3_coverage > 0.68
    assert 7.1 < enc.effective_bpw < 7.6
    assert enc.sqnr_db >= 31.3

    # 3. Byte-for-byte parity between pure-Python oracle and vectorized NumPy encoder on K=352 & 269
    for shape in ((11, 352), (9, 269)):
        w_f32 = (rng.standard_normal(shape) * 0.03).astype(np.float32)
        fp8_u8, gs_u16 = quantize_fp8_e4m3_group_numpy(w_f32, group_size=128)
        fp8_u8[0, 0] = np.uint8(0x80)  # -0.0
        fp8_u8[0, 1] = np.uint8(0x01)  # +min subnormal
        fp8_u8[0, 2] = np.uint8(0x7F)  # +NaN
        for k_group in (128, 256):
            for per_row in (True, False):
                core_pack = pack_bitmap_fp8_codes(
                    fp8_u8.tolist(),
                    gs_u16.tolist(),
                    k_group=k_group,
                    per_row_dict=per_row,
                )
                np_pack = pack_bitmap_fp8_numpy(
                    fp8_u8, group_scales=gs_u16, k_group=k_group, per_row_dict=per_row
                )
                assert np_pack == core_pack
                unp_np, unp_gs = unpack_bitmap_fp8_codes_numpy(np_pack)
                assert np.array_equal(unp_np, fp8_u8)
                assert np.array_equal(unp_gs, gs_u16)

    # 4. Safetensors + checkpoint dequantize round-trip
    enc_352 = encode_bitmap_fp8(
        (rng.standard_normal((16, 352)) * 0.02).astype(np.float32),
        k_group=256,
        per_row_dict=True,
        device="cpu",
    )
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "layer_fp8.safetensors"
        write_safetensors_file(
            st_path,
            enc_352.to_tensors(prefix="attn.q_proj"),
            bf16_keys=enc_352.bf16_tensor_keys(prefix="attn.q_proj"),
        )
        data_start, entries = read_safetensors_header(st_path)
        assert entries["attn.q_proj.group_scales"].dtype == "BF16"
        assert len(entries) == 6
        raw_bytes = st_path.read_bytes()
        loaded_tensors: dict[str, np.ndarray] = {}
        dtype_map = {"U8": "<u1", "U16": "<u2", "BF16": "<u2", "U32": "<u4", "F32": "<f4"}
        for key, ent in entries.items():
            b0, b1 = ent.data_offsets
            arr = np.frombuffer(
                raw_bytes[data_start + b0 : data_start + b1], dtype=dtype_map[ent.dtype]
            ).reshape(ent.shape)
            if ent.dtype == "BF16":
                arr = (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
            loaded_tensors[key] = arr.copy()
        deq_st = dequantize_packed_tensors(
            "attn.q_proj",
            loaded_tensors,
            rows=16,
            cols=352,
            k_group=256,
            logical_bits=8,
        )
        assert np.array_equal(deq_st, decode_bitmap_fp8(enc_352))
        assert np.array_equal(unpack_bitmap_fp8_numpy(enc_352.pack), deq_st)

    # 5. Corrupt stream rejection
    bad_pack = BitmapFp8BlockPack(
        rows=enc_352.pack.rows,
        cols=enc_352.pack.cols,
        k_group=enc_352.pack.k_group,
        group_size=enc_352.pack.group_size,
        per_row_dict=enc_352.pack.per_row_dict,
        sign_mant=enc_352.pack.sign_mant,
        exp_bitmap=enc_352.pack.exp_bitmap,
        exp_dict=enc_352.pack.exp_dict,
        escape_exps=enc_352.pack.escape_exps[:-1],
        block_escape_offsets=enc_352.pack.block_escape_offsets,
        group_scales=enc_352.pack.group_scales,
    )
    raised = False
    try:
        unpack_bitmap_fp8_codes(bad_pack)
    except ValueError:
        raised = True
    assert raised
    assert BITMAP_ESCAPE_CODE == 3


# ---------------------------------------------------------------------------
# SM86 CUDA Kernel & vLLM Plugin Verification Tests (`CUDA_VISIBLE_DEVICES=1`)
# ---------------------------------------------------------------------------


def _compute_sqnr_db_torch(ref, approx) -> float:
    import torch  # noqa: PLC0415

    r = ref.detach().to(torch.float32)
    a = approx.detach().to(torch.float32)
    sig = float(torch.sum(r * r).item())
    err = float(torch.sum((r - a) ** 2).item())
    if err == 0.0:
        return float("inf")
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


def _assert_bitmap_fp8_gemm_close(y_bf16, x_bf16, packed_weight, *, label: str = "") -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import unpack_bitmap_fp8_from_gpu  # noqa: PLC0415

    w_deq_f32 = unpack_bitmap_fp8_from_gpu(packed_weight, dequantize=True, out_dtype=torch.float32)
    ref_f32 = x_bf16.to(torch.float32) @ w_deq_f32.T
    ref_rn_bf16 = ref_f32.to(torch.bfloat16)

    y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
    r_bits = ref_rn_bf16.contiguous().view(torch.int16).to(torch.int32)

    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)

    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    sig = ref_f32.abs() > (1e-3 * rms)
    max_ulp = int((y_ord - r_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0

    cos = float(
        F.cosine_similarity(
            y_bf16.reshape(-1, y_bf16.shape[-1]).float(),
            ref_f32.reshape(-1, ref_f32.shape[-1]),
            dim=-1,
        )
        .min()
        .item()
    )
    assert max_ulp <= 2, f"[{label}] max_ulp={max_ulp} > 2 (cos={cos:.8f})"
    assert cos > 0.99999, f"[{label}] cosine_similarity={cos:.8f} <= 0.99999"


@_SKIP_GPU
def test_gpu_0ulp_fp8_e4m3fn_parity_and_library_fragment_coexistence() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import (  # noqa: PLC0415
        pack_bitmap_fp8_for_gpu,
        unpack_bitmap_fp8_from_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_fp8_gemm,
        ensure_bitmap_bf16_ops_registered,
        ensure_bitmap_fp8_ops_registered,
        ensure_escape_int6_ops_registered,
        ensure_qat_mxfp4_ops_registered,
    )

    # 1. Verify all 4 TORCH_LIBRARY / TORCH_LIBRARY_FRAGMENT extensions coexist in one process
    ensure_escape_int6_ops_registered()
    ensure_bitmap_bf16_ops_registered()
    ensure_qat_mxfp4_ops_registered()
    ensure_bitmap_fp8_ops_registered()

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.BITMAP_BF16_FP8,
        logical_bits=8,
        scale_granularity=ScaleGranularity.GROUP_128,
    )
    decision = select_backend(spec, activation=ActivationDtype.BF16, sm=86)
    assert decision.backend.name == "bitloom_bitmap_fp_wxa16"
    assert decision.backend.implemented is True
    assert decision.backend.fused_register_decode is True
    assert decision.fallback_reason is None

    # 2. Exhaustive 0-bit / 0-ULP round-trip on ALL 256 `torch.float8_e4m3fn` codewords
    all_u8 = torch.arange(256, device="cuda:0", dtype=torch.uint8).reshape(16, 16)
    all_fp8 = all_u8.view(torch.float8_e4m3fn)
    ones_sc = torch.ones((16, 1), device="cuda:0", dtype=torch.bfloat16)
    pk_all = pack_bitmap_fp8_for_gpu(all_fp8, group_scales=ones_sc, k_group=128, per_row_dict=True)
    restored_u8 = unpack_bitmap_fp8_from_gpu(pk_all, dequantize=False, as_u8=True)
    assert torch.equal(restored_u8, all_u8)

    restored_fp8 = unpack_bitmap_fp8_from_gpu(pk_all, dequantize=False)
    assert restored_fp8.dtype == torch.float8_e4m3fn
    assert torch.equal(restored_fp8.view(torch.uint8), all_u8)

    # Verify `fp8_e4m3_u8_to_bf16_u16` matches `torch.float8_e4m3fn -> torch.bfloat16` on 0..255
    torch_bf16_u16 = all_fp8.to(torch.bfloat16).cpu().view(torch.int16).to(torch.int32) & 0xFFFF
    for b in range(256):
        r, c = divmod(b, 16)
        got_u16 = fp8_e4m3_u8_to_bf16_u16(b)
        ref_u16 = int(torch_bf16_u16[r, c].item())
        if (b & 0x7F) == 0x7F:
            assert (got_u16 & 0x7FC0) == 0x7FC0 and (ref_u16 & 0x7F80) == 0x7F80
        else:
            assert got_u16 == ref_u16, f"u8={b:#x}: got={got_u16:#x} vs torch={ref_u16:#x}"

    # 3. Byte-for-byte parity between CPU/GPU `pack_bitmap_fp8_for_gpu`, NumPy, and `bitloom_core`
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for k_group in (128, 256):
        for per_row in (True, False):
            for n_rows, k_cols in ((16, 256), (13, 352), (7, 1056)):
                w_cpu = (
                    torch.randn((n_rows, k_cols), generator=gen, dtype=torch.float32) * 0.04
                ).to(torch.bfloat16)
                w_np = w_cpu.to(torch.float32).numpy()
                core_pack = pack_bitmap_fp8_matrix(
                    w_np.tolist(), k_group=k_group, per_row_dict=per_row
                )
                np_enc = encode_bitmap_fp8(
                    w_np, k_group=k_group, per_row_dict=per_row, device="cpu"
                )
                assert np_enc.pack == core_pack
                expected_bo = struct.pack(
                    f"<{len(core_pack.block_escape_offsets)}I", *core_pack.block_escape_offsets
                )

                for dev in ("cpu", "cuda:0"):
                    gpu_pk = pack_bitmap_fp8_for_gpu(
                        w_cpu.to(dev), k_group=k_group, per_row_dict=per_row
                    )
                    assert gpu_pk.num_escapes == core_pack.num_escapes
                    assert gpu_pk.sign_mant.cpu().numpy().tobytes() == core_pack.sign_mant
                    assert (
                        gpu_pk.exp_bitmap.cpu().numpy().astype("<u4").tobytes()
                        == core_pack.exp_bitmap
                    )
                    assert gpu_pk.exp_dict.cpu().numpy().tobytes() == core_pack.exp_dict
                    assert gpu_pk.escape_exps.cpu().numpy().tobytes() == core_pack.escape_exps
                    assert (
                        gpu_pk.block_escape_offsets.cpu().numpy().astype("<u4").tobytes()
                        == expected_bo
                    )
                    gs_bytes = (
                        gpu_pk.group_scales.cpu().view(torch.uint16).numpy().astype("<u2").tobytes()
                    )
                    assert gs_bytes == core_pack.group_scales
                    # 0-ULP FP8 reconstruction matches quantized float8_e4m3fn bit-for-bit
                    fp8_np, _ = quantize_fp8_e4m3_group_numpy(w_np, group_size=128)
                    unp_u8 = (
                        unpack_bitmap_fp8_from_gpu(gpu_pk, dequantize=False, as_u8=True)
                        .cpu()
                        .numpy()
                    )
                    assert np.array_equal(unp_u8, fp8_np)

    # 4. Single-path WxA16 contract: reject INT8 activations
    w_small = torch.randn((32, 256), device="cuda:0", dtype=torch.bfloat16)
    pk_small = pack_bitmap_fp8_for_gpu(w_small)
    rejected = False
    try:
        bitmap_fp8_gemm(torch.randint(-5, 5, (2, 256), device="cuda:0", dtype=torch.int8), pk_small)
    except TypeError:
        rejected = True
    assert rejected, "bitmap_fp8_gemm must reject INT8 activations"


@_SKIP_GPU
def test_bitmap_fp8_gemm_numerical_accuracy_and_non256_k352_k1056() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import bitmap_fp8_gemm  # noqa: PLC0415

    torch.manual_seed(20261211)
    n_rows, k_cols = 256, 1024

    # 1. Realistic Gaussian weight matrix
    w_normal = torch.randn((n_rows, k_cols), device="cuda:0", dtype=torch.bfloat16) * 0.025
    pk_normal_row = pack_bitmap_fp8_for_gpu(w_normal, k_group=256, per_row_dict=True)
    pk_normal_glb = pack_bitmap_fp8_for_gpu(w_normal, k_group=256, per_row_dict=False)

    # 2. 0% escape FP8 matrix (only 3 exponents: 6, 7, 8)
    signs = torch.randint(0, 2, (n_rows, k_cols), device="cuda:0", dtype=torch.int32) << 7
    mants = torch.randint(0, 8, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    exps_zero = torch.randint(6, 9, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    sc_ones = torch.ones((n_rows, k_cols // 128), device="cuda:0", dtype=torch.bfloat16) * 0.02
    pk_zero = pack_bitmap_fp8_for_gpu(
        (signs | (exps_zero << 3) | mants).to(torch.uint8).view(torch.float8_e4m3fn),
        group_scales=sc_ones,
        k_group=256,
        per_row_dict=True,
    )
    assert pk_zero.num_escapes == 0

    # 3. 100% block escape matrix under global dict (rows 220..255 use exponent 2 exclusively)
    exps_full = torch.randint(6, 9, (n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    exps_full[220:] = 2
    pk_full_esc = pack_bitmap_fp8_for_gpu(
        (signs | (exps_full << 3) | mants).to(torch.uint8).view(torch.float8_e4m3fn),
        group_scales=sc_ones,
        k_group=256,
        per_row_dict=False,
    )

    # 4. Subnormal + zero FP8 matrix (exp4 == 0 across all mant3 in 0..7)
    exps_sub = torch.zeros((n_rows, k_cols), device="cuda:0", dtype=torch.int32)
    exps_sub[:, ::4] = 5
    pk_sub = pack_bitmap_fp8_for_gpu(
        (signs | (exps_sub << 3) | mants).to(torch.uint8).view(torch.float8_e4m3fn),
        group_scales=sc_ones * 25.0,
        k_group=256,
        per_row_dict=True,
    )

    for tag, pk in (
        ("normal_per_row", pk_normal_row),
        ("normal_global", pk_normal_glb),
        ("zero_esc", pk_zero),
        ("full_256_blk_esc", pk_full_esc),
        ("subnormal_zero", pk_sub),
    ):
        for m in (1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 64, 256):
            x = torch.randn((m, k_cols), device="cuda:0", dtype=torch.bfloat16) * 0.5
            y = bitmap_fp8_gemm(x, pk)
            _assert_bitmap_fp8_gemm_close(y, x, pk, label=f"{tag}_M{m}")

    # 5. Non-256-aligned `K = 352` and `K = 1056` (K % 32 == 0 fast path) + odd `K = 263` + kg=128
    for (n_sh, k_sh), kg in (
        ((192, 352), 256),
        ((192, 1056), 256),
        ((65, 352), 128),
        ((33, 263), 256),
    ):
        w_tail = torch.randn((n_sh, k_sh), device="cuda:0", dtype=torch.bfloat16) * 0.04
        pk_tail = pack_bitmap_fp8_for_gpu(w_tail, k_group=kg, per_row_dict=True)
        for m in (1, 3, 8, 16, 33, 64, 256):
            x_t = torch.randn((m, k_sh), device="cuda:0", dtype=torch.bfloat16)
            y_t = bitmap_fp8_gemm(x_t, pk_tail)
            _assert_bitmap_fp8_gemm_close(
                y_t, x_t, pk_tail, label=f"tail_{n_sh}x{k_sh}_kg{kg}_M{m}"
            )

    # 6. 3D activations & uint16 exp_bitmap view
    x3d = torch.randn((2, 5, k_cols), device="cuda:0", dtype=torch.bfloat16)
    y3d = bitmap_fp8_gemm(x3d, pk_normal_row)
    _assert_bitmap_fp8_gemm_close(
        y3d.reshape(10, n_rows), x3d.reshape(10, k_cols), pk_normal_row, label="3d_input"
    )
    bm_u16 = pk_normal_row.exp_bitmap.view(torch.uint16)
    x_u16 = torch.randn((8, k_cols), device="cuda:0", dtype=torch.bfloat16)
    y_u16 = bitmap_fp8_gemm(
        x_u16,
        pk_normal_row.sign_mant,
        bm_u16,
        pk_normal_row.exp_dict,
        pk_normal_row.escape_exps,
        pk_normal_row.block_escape_offsets,
        pk_normal_row.group_scales,
    )
    assert torch.equal(y_u16, bitmap_fp8_gemm(x_u16, pk_normal_row))


@_SKIP_GPU
def test_bitmap_fp8_cuda_graph_fake_tensor_safetensors_and_flat_arena_offload() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import (  # noqa: PLC0415
        BitmapFp8GpuWeight,
        pack_bitmap_fp8_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bitmap_fp8_gemm,
        ensure_bitmap_fp8_ops_registered,
    )
    from bitloom_packer.safetensors_io import write_safetensors_file  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_bitmap_fp8_ops_registered()
    torch.manual_seed(88)
    dev = torch.device("cuda:0")

    # 1. Cold first-capture CUDAGraph (including M=128 > 96 high-SMEM path!) + replay (`equal`)
    n_out, k_in = 1024, 4096
    w = torch.randn((n_out, k_in), device=dev, dtype=torch.bfloat16) * (k_in**-0.5)
    pk = pack_bitmap_fp8_for_gpu(w, k_group=256, per_row_dict=True)

    for idx_shape, shape in enumerate(
        ((128, k_in), (1, k_in), (8, k_in), (32, k_in), (64, k_in), (2, 4, k_in))
    ):
        static_x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        if idx_shape > 1:
            _ = bitmap_fp8_gemm(static_x, pk)
        torch.cuda.synchronize(dev)

        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            static_y = bitmap_fp8_gemm(static_x, pk)
        torch.cuda.current_stream(dev).wait_stream(side)

        for step in range(3):
            new_x = torch.randn(shape, device=dev, dtype=torch.bfloat16) * (1.0 + 0.35 * step)
            static_x.copy_(new_x)
            graph.replay()
            torch.cuda.synchronize(dev)
            eager_y = bitmap_fp8_gemm(new_x, pk)
            assert torch.equal(static_y, eager_y), f"CUDAGraph mismatch for shape={shape}"

    # 2. FakeTensorMode meta verification
    with FakeTensorMode() as fake_mode:
        fx = fake_mode.from_tensor(torch.empty((7, k_in), device=dev, dtype=torch.bfloat16))
        fy = torch.ops.bitloom.bitmap_fp8_gemm(
            fx,
            fake_mode.from_tensor(pk.sign_mant),
            fake_mode.from_tensor(pk.exp_bitmap),
            fake_mode.from_tensor(pk.exp_dict),
            fake_mode.from_tensor(pk.escape_exps),
            fake_mode.from_tensor(pk.block_escape_offsets),
            fake_mode.from_tensor(pk.group_scales),
        )
        assert fy.shape == (7, n_out)
        assert fy.dtype == torch.bfloat16
        assert fy.device == fx.device

    # 3. Video-shard-studio single flat arena `pin_memory` + `to(device, non_blocking=True)` offload
    w_dit = torch.randn((256, 1056), device=dev, dtype=torch.bfloat16) * 0.03
    enc_dit = encode_bitmap_fp8(w_dit, k_group=256, per_row_dict=True)
    arena_cpu, arena_meta = enc_dit.to_flat_arena()
    assert arena_cpu.dtype == torch.uint8 and arena_cpu.is_contiguous()
    pinned_arena = arena_cpu.pin_memory()
    copy_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(copy_stream):
        arena_gpu = pinned_arena.to(dev, non_blocking=True)
        pk_offload = BitmapFp8GpuWeight.from_flat_arena(arena_gpu, arena_meta)
    torch.cuda.current_stream(dev).wait_stream(copy_stream)
    x_dit = torch.randn((16, 1056), device=dev, dtype=torch.bfloat16)
    assert torch.equal(
        bitmap_fp8_gemm(x_dit, pk_offload),
        bitmap_fp8_gemm(x_dit, pack_bitmap_fp8_for_gpu(w_dit)),
    )

    # 4. Safetensors zero-conversion round-trip
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "dit_block0.safetensors"
        write_safetensors_file(
            st_path,
            enc_dit.to_tensors(prefix="blocks.0.attn.qkv"),
            bf16_keys=enc_dit.bf16_tensor_keys(prefix="blocks.0.attn.qkv"),
        )
        loaded_st = BitmapFp8GpuWeight.from_safetensors(
            st_path, "blocks.0.attn.qkv", in_features=1056, device=dev
        )
        assert torch.equal(
            bitmap_fp8_gemm(x_dit, loaded_st),
            bitmap_fp8_gemm(x_dit, pk_offload),
        )


@_SKIP_GPU
def test_real_qwen35_4b_attention_weights_sqnr_and_three_primitive_coexistence() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_fp8 import (  # noqa: PLC0415
        pack_bitmap_fp8_for_gpu,
        unpack_bitmap_fp8_from_gpu,
    )
    from bitloom_kernels.ops import bitmap_fp8_gemm  # noqa: PLC0415
    from bitloom_vllm import BitLoomLinear  # noqa: PLC0415
    from bitloom_vllm.config import replace_linear_modules_with_bitloom  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    torch.manual_seed(20261211)
    dev = torch.device("cuda:0")

    # 1. Real Qwen3.5-4B `full_attention` projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
    index_json = _QWEN35_4B_DIR / "model.safetensors.index.json"
    if index_json.is_file():
        weight_map = json.loads(index_json.read_text(encoding="utf-8"))["weight_map"]
        proj_names = [
            f"model.language_model.layers.3.self_attn.{p}.weight"
            for p in ("q_proj", "k_proj", "v_proj", "o_proj")
        ]
        by_shard: dict[str, list[str]] = {}
        for tname in proj_names:
            by_shard.setdefault(weight_map[tname], []).append(tname)

        for shard_rel, names in by_shard.items():
            with safe_open(str(_QWEN35_4B_DIR / shard_rel), framework="pt", device="cpu") as fh:
                for tname in names:
                    w_real = fh.get_tensor(tname).to(device=dev, dtype=torch.bfloat16)
                    pk_real = pack_bitmap_fp8_for_gpu(w_real, k_group=256, per_row_dict=True)
                    bpw = pk_real.effective_bpw()
                    assert 7.10 <= bpw <= 7.55, f"{tname}: unexpected bpw={bpw:.3f}"

                    w_deq = unpack_bitmap_fp8_from_gpu(
                        pk_real, dequantize=True, out_dtype=torch.float32
                    )
                    sqnr = _compute_sqnr_db_torch(w_real, w_deq)
                    assert sqnr >= 31.5, f"{tname}: SQNR={sqnr:.2f} dB < 31.5 dB"

                    for m in (1, 8, 64):
                        x = torch.randn((m, int(w_real.shape[1])), device=dev, dtype=torch.bfloat16)
                        y = bitmap_fp8_gemm(x, pk_real)
                        _assert_bitmap_fp8_gemm_close(y, x, pk_real, label=f"{tname}_M{m}")

    # 2. Single-model 3-primitive coexistence (`escape_int7` + `bitmap_fp8` + `bitmap_bf16`)
    class _ThreePrimitiveBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn_qkv = torch.nn.Linear(512, 512, bias=False)
            self.mlp_proj = torch.nn.Linear(512, 512, bias=True)
            self.draft_head = torch.nn.Linear(512, 256, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.nn.functional.silu(self.self_attn_qkv(x))
            h = self.mlp_proj(h)
            return self.draft_head(h)

    mod = _ThreePrimitiveBlock().to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim == 2:
                p.copy_(torch.randn_like(p) * (p.shape[1] ** -0.5))
    x_in = torch.randn((4, 512), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_attn = mod.self_attn_qkv(x_in)
        ref_out = mod(x_in)

    cfg = BitLoomConfig(
        activation_dtype=ActivationDtype.BF16,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256
        ),
        layer_overrides={
            "self_attn_qkv": LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=8,
                k_group=256,
                scale_granularity=ScaleGranularity.GROUP_128,
            ),
            "draft_head": LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                k_group=256,
            ),
        },
    )
    rep = replace_linear_modules_with_bitloom(mod, config=cfg, skip_patterns=())
    assert set(rep.replaced_layers) == {"self_attn_qkv", "mlp_proj", "draft_head"}
    assert isinstance(mod.self_attn_qkv, BitLoomLinear)
    assert isinstance(mod.mlp_proj, BitLoomLinear)
    assert isinstance(mod.draft_head, BitLoomLinear)
    assert mod.self_attn_qkv.bitloom_execution_mode == "bitmap_fp8_fused"
    assert mod.mlp_proj.bitloom_execution_mode == "escape_int6_fused"
    assert mod.draft_head.bitloom_execution_mode == "bitmap_bf16_fused"

    with torch.no_grad():
        y_attn = mod.self_attn_qkv(x_in)
        y_gpu = mod(x_in)
    assert _compute_sqnr_db_torch(ref_attn, y_attn) >= 31.0
    assert _compute_sqnr_db_torch(ref_out, y_gpu) >= 24.5
    cos_3p = float(
        torch.nn.functional.cosine_similarity(ref_out.float(), y_gpu.float(), dim=-1).mean().item()
    )
    assert cos_3p > 0.998

    # Verify CPU reference fallback parity on all 3 primitives
    mod_cpu = mod.to("cpu")
    with torch.no_grad():
        y_cpu = mod_cpu(x_in.cpu())
    assert _compute_sqnr_db_torch(y_gpu.cpu(), y_cpu) > 38.0


if __name__ == "__main__":
    test_bitmap_fp8_csrc_sources_and_lazy_torch_import()
    test_pure_python_fp8_e4m3_exhaustive_256_patterns_and_0bit_roundtrip()
    test_numpy_encoder_core_byte_parity_and_checkpoint_roundtrip()
    if _HAS_CUDA_SM80:
        test_gpu_0ulp_fp8_e4m3fn_parity_and_library_fragment_coexistence()
        test_bitmap_fp8_gemm_numerical_accuracy_and_non256_k352_k1056()
        test_bitmap_fp8_cuda_graph_fake_tensor_safetensors_and_flat_arena_offload()
        test_real_qwen35_4b_attention_weights_sqnr_and_three_primitive_coexistence()
        print("ALL BITMAP_FP8 CPU + CUDA SM86 + REAL QWEN3.5-4B TESTS PASSED!")
    else:
        print("ALL BITMAP_FP8 CPU 0-ULP TESTS PASSED (CUDA SM>=80 not available).")
