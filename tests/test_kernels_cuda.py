"""Tests for BitLoom SM86 fused `escape_int6/7 -> BF16` CUDA kernels and JIT toolchain.

Runs pure-Python logic tests in CPU-only `.venv` without importing `torch`, and runs full
CUDA numerical, CUDA Graph, FakeTensor, and dispatcher verification when a SM>=80 GPU is present.
"""

from __future__ import annotations

import importlib.util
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

from bitloom_core.bitpack import pack_escape_int6_matrix, unpack_escape_int6_matrix  # noqa: E402
from bitloom_core.schema import ActivationDtype, FormatPrimitive, LayerFormatSpec  # noqa: E402
from bitloom_kernels.dispatcher import select_backend  # noqa: E402
from bitloom_kernels.jit import (  # noqa: E402
    _prepare_cudart_ldflags,
    csrc_escape_int6_dir,
    detect_nvidia_cuda_home,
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
# Pure-Python tests (always executed in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_csrc_sources_present() -> None:
    src_dir = csrc_escape_int6_dir()
    if src_dir.is_dir():
        assert (src_dir / "bindings.cpp").is_file()
        assert (src_dir / "escape_int6_cuda.cu").is_file()
        assert (src_dir / "escape_int6_kernels.cuh").is_file()
    else:
        # Open-Core stripped distribution: proprietary CUDA sources are omitted.
        assert not src_dir.exists()


def test_detect_nvidia_cuda_home_discovery(tmp_path: Path) -> None:
    cu12 = tmp_path / "nvidia" / "cu12"
    (cu12 / "bin").mkdir(parents=True)
    (cu12 / "include").mkdir(parents=True)
    (cu12 / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (cu12 / "include" / "cuda_bf16.h").write_text("// header\n")

    cu13 = tmp_path / "nvidia" / "cu13"
    (cu13 / "bin").mkdir(parents=True)
    (cu13 / "include").mkdir(parents=True)
    (cu13 / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (cu13 / "include" / "cuda_bf16.h").write_text("// header\n")

    found_13 = detect_nvidia_cuda_home("13.2", search_roots=[tmp_path])
    assert found_13 == cu13.resolve()

    found_12 = detect_nvidia_cuda_home("12.4", search_roots=[tmp_path])
    assert found_12 == cu12.resolve()

    # Unknown version picks highest cu*
    found_any = detect_nvidia_cuda_home(None, search_roots=[tmp_path])
    assert found_any == cu13.resolve()


def test_prepare_cudart_ldflags_creates_shim(tmp_path: Path) -> None:
    fake_cuda = tmp_path / "cu13"
    lib_dir = fake_cuda / "lib"
    lib_dir.mkdir(parents=True)
    so13 = lib_dir / "libcudart.so.13"
    so13.write_bytes(b"ELF")

    build_dir = tmp_path / "build"
    build_dir.mkdir()
    flags = _prepare_cudart_ldflags(fake_cuda, build_dir)

    shim = build_dir / "lib_shims" / "libcudart.so"
    assert shim.is_symlink()
    assert shim.resolve() == so13.resolve()
    assert f"-L{build_dir / 'lib_shims'}" in flags
    assert f"-Wl,-rpath,{lib_dir}" in flags


def test_lazy_torch_import_in_cpu_venv() -> None:
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
        decision = select_backend(
            LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6),
            activation=ActivationDtype.BF16,
            sm=86,
        )
        assert decision.backend.name == "bitloom_reference_cpu"
        assert decision.fallback_reason is not None


def test_gemma4_non256_k32_tail_zero_pad_contract() -> None:
    import struct  # noqa: PLC0415

    from bitloom_core.bitpack import ESCAPE_INT7_LUT6, ESCAPE_SENTINEL_NIBBLE  # noqa: PLC0415

    lut6 = ESCAPE_INT7_LUT6
    lut8 = tuple(range(-63, -7)) + tuple(range(8, 64))
    for k_cols in (352, 704, 1056):
        num_kb = (k_cols + 255) // 256
        n_rows = 4
        for ev_bits in (8, 6):
            esc_pool = lut6 if ev_bits == 6 else lut8
            matrix: list[list[int]] = []
            expected_escapes = 0
            for r in range(n_rows):
                row: list[int] = []
                for c in range(k_cols):
                    if (r * 13 + c) % 5 == 0:
                        v = esc_pool[(r * 7 + c) % len(esc_pool)]
                        expected_escapes += 1
                    else:
                        v = ((r + c) % 15) - 7
                    row.append(v)
                matrix.append(row)

            pack = pack_escape_int6_matrix(
                matrix,
                k_group=256,
                logical_bits=7,
                escape_value_bits=ev_bits,
            )
            assert len(pack.block_escape_offsets) == n_rows * num_kb + 1
            assert pack.block_escape_offsets[-1] == expected_escapes
            assert unpack_escape_int6_matrix(pack) == matrix

            # Verify padded tail words [k_cols .. num_kb * 256) are strictly 0 (never 0x8 sentinel)
            rem_words = (k_cols % 256) // 8
            for r in range(n_rows):
                tail_blk = r * num_kb + (num_kb - 1)
                for w_idx in range(rem_words, 32):
                    byte_off = (tail_blk * 32 + w_idx) * 4
                    (word,) = struct.unpack_from("<I", pack.main_plane, byte_off)
                    assert word == 0, (
                        f"Non-zero padded tail word {word:#x} at K={k_cols}, w={w_idx}"
                    )
                    for j in range(8):
                        assert ((word >> (4 * j)) & 0xF) != ESCAPE_SENTINEL_NIBBLE


def test_esc6_ieee754_direct_bit_construction_all_64_codes_cpu() -> None:
    """Verify 0-ULP bit-exactness of closed-form IEEE-754 esc6 & 4-bit nibble decoding."""
    import struct  # noqa: PLC0415

    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415

    assert len(ESCAPE_INT7_LUT6) == 64

    # 1. All 64 esc6 LUT7 codewords (c = 0..63 -> [-120..-8, +8..+120]): 0-ULP FP32 & BF16
    for c in range(64):
        expected = float(ESCAPE_INT7_LUT6[c])
        (expected_f32_bits,) = struct.unpack("<I", struct.pack("<f", expected))
        expected_bf16_bits = expected_f32_bits >> 16
        assert (expected_f32_bits & 0xFFFF) == 0, f"Code {c} ({expected}) must be exact BF16"

        # Closed-form C++ kernel formula: esc6_lut7_f32_bits(code6)
        d = c - 32
        m = -1 if d < 0 else 0
        m_u32 = m & 0xFFFFFFFF
        u = (d & 0xFFFFFFFF) ^ m_u32
        f32_bits = ((m_u32 & 0x80000000) | (0x41000000 + (u << 20))) & 0xFFFFFFFF
        bf16_lo = ((m_u32 & 0x8000) | (0x4100 + (u << 4))) & 0xFFFF
        bf16_hi = f32_bits & 0xFFFF0000

        assert f32_bits == expected_f32_bits, (
            f"FP32 bit mismatch at code {c}: got {f32_bits:#010x} vs {expected_f32_bits:#010x}"
        )
        assert bf16_lo == expected_bf16_bits, (
            f"BF16 lo mismatch at code {c}: got {bf16_lo:#06x} vs {expected_bf16_bits:#06x}"
        )
        assert (bf16_hi >> 16) == expected_bf16_bits

    # 2. All 64 legacy signed-6bit codewords (c = 0..63 -> [-32..+31]): 0-ULP magic bias
    for c in range(64):
        s6 = c - 64 if c >= 32 else c
        expected = float(s6)
        (expected_f32_bits,) = struct.unpack("<I", struct.pack("<f", expected))
        raw_bits = 0x4B000000 | (c ^ 0x20)
        (val_f32,) = struct.unpack("<f", struct.pack("<I", raw_bits))
        got_f32 = val_f32 - 8388640.0
        (got_bits,) = struct.unpack("<I", struct.pack("<f", got_f32))
        assert got_bits == expected_f32_bits, f"Signed 6-bit mismatch at c={c} ({s6})"

    # 3. All 16 4-bit two's-complement nibbles (0..15 -> [-8..+7]): 0-ULP FP32 magic bias
    for nib in range(16):
        signed_nib = nib - 16 if nib >= 8 else nib
        (expected_f32_bits,) = struct.unpack("<I", struct.pack("<f", float(signed_nib)))
        raw_bits = 0x4B000000 | (nib ^ 0x8)
        (val_f32,) = struct.unpack("<f", struct.pack("<I", raw_bits))
        got_f32 = val_f32 - 8388616.0
        (got_bits,) = struct.unpack("<I", struct.pack("<f", got_f32))
        assert got_bits == expected_f32_bits, f"4-bit nibble mismatch at nib={nib}"


# ---------------------------------------------------------------------------
# GPU helpers & tests (executed on RTX 3080 SM86)
# ---------------------------------------------------------------------------


def _make_quantized_matrix(
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    logical_bits: int,
    seed: int,
    device: str = "cuda",
):
    import torch  # noqa: PLC0415

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_max = (1 << (logical_bits - 1)) - 1  # 31 for INT6, 63 for INT7

    # Normal values in [-7, +7]
    normal = torch.randint(-7, 8, (n_rows, k_cols), generator=gen, dtype=torch.int8)

    # Escape values strictly outside [-7, +7], in [-q_max, -8] U [8, q_max]
    mag = torch.randint(8, q_max + 1, (n_rows, k_cols), generator=gen, dtype=torch.int8)
    sign = torch.where(
        torch.randint(0, 2, (n_rows, k_cols), generator=gen, dtype=torch.int8) == 0,
        torch.tensor(-1, dtype=torch.int8),
        torch.tensor(1, dtype=torch.int8),
    )
    esc_vals = (mag * sign).to(torch.int8)

    if escape_rate <= 0.0:
        q = normal
    elif escape_rate >= 1.0:
        q = esc_vals
    else:
        mask = torch.rand((n_rows, k_cols), generator=gen) < escape_rate
        q = torch.where(mask, esc_vals, normal)

    scales = (torch.rand((n_rows,), generator=gen, dtype=torch.float32) * 0.04 + 0.01).contiguous()
    return q.to(device=device), scales.to(device=device)


def _assert_bf16_close_to_fp32_ref(y_bf16, ref_f32, *, label: str = "") -> None:
    import torch  # noqa: PLC0415

    ref_bf16 = ref_f32.to(torch.bfloat16)
    y_f32 = y_bf16.to(torch.float32)
    ref_bf16_f32 = ref_bf16.to(torch.float32)

    # BF16 ULP check via int16 bit representation (ignoring signed zero)
    y_bits = y_bf16.view(torch.int16).to(torch.int32)
    r_bits = ref_bf16.view(torch.int16).to(torch.int32)
    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)
    ulp_diff = (y_ord - r_ord).abs()
    # Treat near-zero outputs (<= 1e-4 * rms) separately since subnormal/zero ULPs are meaningless
    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    significant = ref_f32.abs() > (1e-3 * rms)
    max_ulp = int(ulp_diff[significant].max().item()) if bool(significant.any().item()) else 0

    rel_l2 = float((y_f32 - ref_f32).norm().item() / (ref_f32.norm().item() + 1e-8))
    max_abs = float((y_f32 - ref_bf16_f32).abs().max().item())

    assert rel_l2 < 6e-3, f"[{label}] rel_l2={rel_l2:.6f}, max_abs={max_abs:.6f}, max_ulp={max_ulp}"
    assert max_ulp <= 2, f"[{label}] max_ulp={max_ulp} > 2 (rel_l2={rel_l2:.6f})"


@_SKIP_GPU
def test_pack_unpack_matches_core_bitpack_oracle() -> None:
    import struct  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        pack_escape_int6_for_gpu,
        unpack_escape_int6_from_gpu,
    )

    for logical_bits in (6, 7):
        for k_group in (128, 256):
            for n_rows, k_cols in ((16, 256), (19, 259), (7, 13)):
                q_cpu, scales_cpu = _make_quantized_matrix(
                    n_rows,
                    k_cols,
                    escape_rate=0.22,
                    logical_bits=logical_bits,
                    seed=100 + logical_bits * 10 + k_cols,
                    device="cpu",
                )
                # Oracle from bitloom_core.bitpack
                core_pack = pack_escape_int6_matrix(
                    q_cpu.tolist(),
                    k_group=k_group,
                    logical_bits=logical_bits,
                )
                core_unpacked = torch.tensor(unpack_escape_int6_matrix(core_pack), dtype=torch.int8)
                expected_bo_bytes = struct.pack(
                    f"<{len(core_pack.block_escape_offsets)}I", *core_pack.block_escape_offsets
                )

                # CPU GPU-layout pack/unpack — assert strict byte-for-byte identity with core!
                gpu_pack_cpu = pack_escape_int6_for_gpu(
                    q_cpu, scales_cpu, logical_bits=logical_bits, k_group=k_group
                )
                assert gpu_pack_cpu.num_escapes == core_pack.num_escapes
                assert gpu_pack_cpu.main_plane.numpy().astype("<u4").tobytes() == (
                    core_pack.main_plane
                )
                assert gpu_pack_cpu.escape_values.numpy().tobytes() == core_pack.escape_values
                assert (
                    tuple(int(x) for x in gpu_pack_cpu.block_escape_offsets.tolist())
                    == core_pack.block_escape_offsets
                )
                assert (
                    gpu_pack_cpu.block_escape_offsets.numpy().astype("<u4").tobytes()
                    == expected_bo_bytes
                )
                assert torch.equal(unpack_escape_int6_from_gpu(gpu_pack_cpu), core_unpacked)

                # CUDA GPU-layout pack/unpack — also assert strict byte-for-byte identity!
                gpu_pack_cuda = pack_escape_int6_for_gpu(
                    q_cpu.cuda(), scales_cpu.cuda(), logical_bits=logical_bits, k_group=k_group
                )
                assert gpu_pack_cuda.num_escapes == core_pack.num_escapes
                assert (
                    gpu_pack_cuda.main_plane.cpu().numpy().astype("<u4").tobytes()
                    == core_pack.main_plane
                )
                assert (
                    gpu_pack_cuda.escape_values.cpu().numpy().tobytes() == core_pack.escape_values
                )
                assert (
                    gpu_pack_cuda.block_escape_offsets.cpu().numpy().astype("<u4").tobytes()
                    == expected_bo_bytes
                )
                assert torch.equal(unpack_escape_int6_from_gpu(gpu_pack_cuda).cpu(), core_unpacked)

                # Dequantize check (both row_scale and transitional row_scales property)
                assert torch.equal(gpu_pack_cuda.row_scale, gpu_pack_cuda.row_scales)
                deq = unpack_escape_int6_from_gpu(gpu_pack_cuda, dequantize=True).cpu()
                expected_deq = q_cpu.to(torch.float32) * scales_cpu.unsqueeze(1)
                assert torch.allclose(deq, expected_deq, atol=1e-6, rtol=1e-6)


@_SKIP_GPU
def test_dispatcher_selects_fused_sm86_kernel_on_gpu() -> None:
    esc_spec = LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6)
    d = select_backend(esc_spec, activation=ActivationDtype.BF16, sm=86)
    assert d.backend.name == "bitloom_escape_int6_wxa16"
    assert d.backend.implemented is True
    assert d.backend.fused_register_decode is True
    assert d.fallback_reason is None

    # Old SM75 must not select SM80+ BF16 kernel
    d_old = select_backend(esc_spec, activation=ActivationDtype.BF16, sm=75)
    assert d_old.backend.name == "bitloom_reference_cpu"
    assert d_old.activation is ActivationDtype.FP16


@_SKIP_GPU
def test_escape_int6_gemm_numerical_accuracy_grid() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    n_rows, k_cols = 256, 1024
    m_values = (1, 2, 4, 8, 16, 32, 64, 128)
    escape_rates = (0.0, 0.15, 0.18, 0.22, 1.0)

    for logical_bits in (6, 7):
        for er in escape_rates:
            q, scales = _make_quantized_matrix(
                n_rows,
                k_cols,
                escape_rate=er,
                logical_bits=logical_bits,
                seed=int(er * 1000) + logical_bits * 17,
                device="cuda",
            )
            packed = pack_escape_int6_for_gpu(q, scales, logical_bits=logical_bits, k_group=256)
            w_f32 = q.to(torch.float32) * scales.unsqueeze(1)

            for m in m_values:
                gen = torch.Generator(device="cuda").manual_seed(m * 31 + logical_bits)
                x = torch.randn((m, k_cols), generator=gen, device="cuda", dtype=torch.bfloat16)
                y = escape_int6_gemm(x, packed)
                assert y.shape == (m, n_rows)
                assert y.dtype == torch.bfloat16

                ref_f32 = x.to(torch.float32) @ w_f32.T
                _assert_bf16_close_to_fp32_ref(
                    y, ref_f32, label=f"int{logical_bits}_er{er:.2f}_M{m}"
                )


@_SKIP_GPU
def test_escape_int6_gemm_real_llm_shapes() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    for n_rows, k_cols in ((2560, 9216), (4096, 4096), (4096, 14336), (14336, 4096)):
        q, scales = _make_quantized_matrix(
            n_rows,
            k_cols,
            escape_rate=0.18,
            logical_bits=7,
            seed=n_rows + k_cols,
            device="cuda",
        )
        packed = pack_escape_int6_for_gpu(q, scales, logical_bits=7, k_group=256)
        w_f32 = q.to(torch.float32) * scales.unsqueeze(1)

        for m in (1, 8, 64):
            x = torch.randn((m, k_cols), device="cuda", dtype=torch.bfloat16)
            y = escape_int6_gemm(x, packed)
            ref_f32 = x.to(torch.float32) @ w_f32.T
            _assert_bf16_close_to_fp32_ref(y, ref_f32, label=f"llm_{n_rows}x{k_cols}_M{m}")


@_SKIP_GPU
def test_escape_int6_gemm_unaligned_and_edge_shapes() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    edge_cases = [
        # (M, N, K, k_group, logical_bits, escape_rate)
        (1, 19, 13, 256, 7, 0.20),
        (3, 19, 13, 256, 6, 0.20),
        (8, 37, 259, 256, 7, 0.18),
        (12, 33, 512, 256, 7, 0.18),
        (17, 37, 259, 256, 7, 0.22),
        (33, 65, 520, 256, 6, 0.15),
        (65, 97, 1032, 256, 7, 0.18),
        (1, 64, 512, 128, 7, 0.20),
        (32, 64, 512, 128, 7, 0.20),
    ]
    for m, n_rows, k_cols, k_group, bits, er in edge_cases:
        q, scales = _make_quantized_matrix(
            n_rows, k_cols, escape_rate=er, logical_bits=bits, seed=m * 7 + n_rows + k_cols
        )
        packed = pack_escape_int6_for_gpu(q, scales, logical_bits=bits, k_group=k_group)
        x = torch.randn((m, k_cols), device="cuda", dtype=torch.bfloat16)
        y = escape_int6_gemm(x, packed)
        ref_f32 = x.to(torch.float32) @ (q.to(torch.float32) * scales.unsqueeze(1)).T
        _assert_bf16_close_to_fp32_ref(
            y, ref_f32, label=f"edge_M{m}_N{n_rows}_K{k_cols}_kg{k_group}"
        )

    # 3D activation support [batch, seq, K]
    q, scales = _make_quantized_matrix(64, 512, escape_rate=0.18, logical_bits=7, seed=42)
    packed = pack_escape_int6_for_gpu(q, scales, logical_bits=7)
    x3 = torch.randn((2, 4, 512), device="cuda", dtype=torch.bfloat16)
    y3 = escape_int6_gemm(x3, packed)
    assert y3.shape == (2, 4, 64)
    ref3 = x3.reshape(-1, 512).to(torch.float32) @ (q.to(torch.float32) * scales.unsqueeze(1)).T
    _assert_bf16_close_to_fp32_ref(y3.reshape(-1, 64), ref3, label="3d_input")

    # Empty M=0
    x0 = torch.empty((0, 512), device="cuda", dtype=torch.bfloat16)
    y0 = escape_int6_gemm(x0, packed)
    assert y0.shape == (0, 64)


@_SKIP_GPU
def test_escape_int6_gemm_cuda_graph_capture_and_replay() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_escape_int6_ops_registered,
        escape_int6_gemm,
    )

    ensure_escape_int6_ops_registered()
    n_rows, k_cols = 1024, 2048
    q, scales = _make_quantized_matrix(n_rows, k_cols, escape_rate=0.18, logical_bits=7, seed=77)
    packed = pack_escape_int6_for_gpu(q, scales, logical_bits=7)

    for batch_size in (1, 4, 8, 16, 32, 64):
        static_x = torch.randn((batch_size, k_cols), device="cuda", dtype=torch.bfloat16)
        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = escape_int6_gemm(static_x, packed)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = escape_int6_gemm(static_x, packed)

        # Replay twice with distinct inputs
        for step in range(2):
            new_x = torch.randn((batch_size, k_cols), device="cuda", dtype=torch.bfloat16) * (
                step + 1.5
            )
            static_x.copy_(new_x)
            g.replay()
            torch.cuda.synchronize()
            eager_y = escape_int6_gemm(new_x, packed)
            assert torch.equal(static_y, eager_y), (
                f"CUDA Graph mismatch at B={batch_size}, step={step}"
            )


@_SKIP_GPU
def test_escape_int6_gemm_fake_tensor_meta() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import ensure_escape_int6_ops_registered  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_escape_int6_ops_registered()
    with FakeTensorMode():
        x = torch.empty((16, 1024), dtype=torch.bfloat16, device="cuda")
        main_plane = torch.empty((256, 4, 32), dtype=torch.uint32, device="cuda")
        escape_values = torch.empty((1000,), dtype=torch.int8, device="cuda")
        block_offsets = torch.empty((256 * 4 + 1,), dtype=torch.uint32, device="cuda")
        row_scale = torch.empty((256,), dtype=torch.float32, device="cuda")
        input_scale = torch.empty((1024,), dtype=torch.bfloat16, device="cuda")

        # 5-arg backward-compatible invocation
        y5 = torch.ops.bitloom.escape_int6_gemm(
            x, main_plane, escape_values, block_offsets, row_scale
        )
        assert y5.shape == (16, 256)
        assert y5.dtype == torch.bfloat16

        # 6-arg invocation with explicit None and with BF16 [K] input_scale
        y6_none = torch.ops.bitloom.escape_int6_gemm(
            x, main_plane, escape_values, block_offsets, row_scale, None
        )
        assert y6_none.shape == (16, 256)
        assert y6_none.dtype == torch.bfloat16

        y6 = torch.ops.bitloom.escape_int6_gemm(
            x, main_plane, escape_values, block_offsets, row_scale, input_scale
        )
        assert y6.shape == (16, 256)
        assert y6.dtype == torch.bfloat16

        # MoE custom ops FakeTensor meta verification
        slot_ids = torch.empty((32,), dtype=torch.int32, device="cuda")
        moe_mp = torch.empty((14, 256, 4, 32), dtype=torch.uint32, device="cuda")
        moe_bo = torch.empty((14 * 256 * 4 + 1,), dtype=torch.uint32, device="cuda")
        moe_rs = torch.empty((14, 256), dtype=torch.float32, device="cuda")
        moe_is = torch.empty((14, 1024), dtype=torch.bfloat16, device="cuda")
        y_moe = torch.ops.bitloom.escape_int6_moe_gemm(
            x, slot_ids, moe_mp, escape_values, moe_bo, moe_rs, moe_is, None, 2
        )
        assert y_moe.shape == (32, 256) and y_moe.dtype == torch.bfloat16

        super_w = torch.empty((2, 256, 1024), dtype=torch.bfloat16, device="cuda")
        hit_cnt = torch.empty((1,), dtype=torch.int32, device="cuda")
        y_sup = torch.ops.bitloom.bf16_indexed_moe_gemm(x, slot_ids, super_w, None, 2, hit_cnt)
        assert y_sup.shape == (32, 256) and y_sup.dtype == torch.bfloat16


@_SKIP_GPU
def test_escape_int6_gemm_fused_input_scale_numerical_accuracy() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    # 1. Aligned fast-path sweep across Decode (M=1..3), Small-M TC (M=4..16), Prefill TC (M=32,64)
    #    and across all escape-rate tiers (ER=0% ZERO_ESC, 18% s28/s36, 30% s36, 100% s68).
    n_rows, k_cols = 256, 2048
    m_values = (1, 2, 3, 4, 8, 16, 32, 64)
    for logical_bits in (6, 7):
        for er in (0.0, 0.18, 0.30, 1.0):
            q, scales = _make_quantized_matrix(
                n_rows,
                k_cols,
                escape_rate=er,
                logical_bits=logical_bits,
                seed=700 + int(er * 100) + logical_bits * 13,
                device="cuda",
            )
            gen_is = torch.Generator(device="cuda").manual_seed(900 + int(er * 100) + logical_bits)
            is_bf16 = (
                torch.rand((k_cols,), generator=gen_is, device="cuda", dtype=torch.bfloat16) * 1.25
                + 0.35
            ).contiguous()

            packed_no_is = pack_escape_int6_for_gpu(
                q, scales, logical_bits=logical_bits, k_group=256
            )
            packed_fused = pack_escape_int6_for_gpu(
                q, scales, logical_bits=logical_bits, k_group=256, input_scale=is_bf16
            )
            w_f32 = q.to(torch.float32) * scales.unsqueeze(1)

            for m in m_values:
                gen_x = torch.Generator(device="cuda").manual_seed(m * 43 + logical_bits)
                x = torch.randn((m, k_cols), generator=gen_x, device="cuda", dtype=torch.bfloat16)
                y_fused = escape_int6_gemm(x, packed_fused)
                y_unfused = escape_int6_gemm(x * is_bf16, packed_no_is)
                assert torch.equal(y_fused, y_unfused), (
                    f"Fused vs unfused bitwise mismatch at bits={logical_bits}, er={er}, M={m}"
                )

                ref_f32 = (x * is_bf16).to(torch.float32) @ w_f32.T
                _assert_bf16_close_to_fp32_ref(
                    y_fused,
                    ref_f32,
                    label=f"fused_is_int{logical_bits}_er{er:.2f}_M{m}",
                )

    # 2. Unaligned M/N/K shapes, k_group=128 fallback, 3D activations, raw 6-arg call,
    #    and odd-offset sliced input_scale (verifying 16B alignment safety).
    edge_cases = [
        (1, 19, 13, 256, 7, 0.20),
        (4, 29, 259, 256, 6, 0.18),
        (8, 37, 259, 256, 7, 0.18),
        (16, 33, 520, 256, 7, 0.22),
        (64, 65, 1032, 256, 7, 0.18),
        (1, 64, 512, 128, 7, 0.20),
        (8, 64, 512, 128, 7, 0.20),
        (64, 64, 512, 128, 6, 0.18),
    ]
    for m, n_r, k_c, k_group, bits, er in edge_cases:
        q, scales = _make_quantized_matrix(
            n_r, k_c, escape_rate=er, logical_bits=bits, seed=1300 + m + n_r + k_c
        )
        raw_is_buf = (
            torch.rand((k_c + 5,), device="cuda", dtype=torch.bfloat16) * 0.8 + 0.5
        ).contiguous()
        # Slice at odd offset 1 so data_ptr() % 16 == 2
        sliced_is = raw_is_buf[1 : 1 + k_c]
        packed_no_is = pack_escape_int6_for_gpu(q, scales, logical_bits=bits, k_group=k_group)
        packed_fused = pack_escape_int6_for_gpu(
            q, scales, logical_bits=bits, k_group=k_group, input_scale=sliced_is
        )
        x = torch.randn((m, k_c), device="cuda", dtype=torch.bfloat16)
        y_fused = escape_int6_gemm(x, packed_fused)
        y_raw6 = escape_int6_gemm(
            x,
            packed_no_is.main_plane,
            packed_no_is.escape_values,
            packed_no_is.block_escape_offsets,
            packed_no_is.row_scale,
            sliced_is,
        )
        assert torch.equal(y_fused, y_raw6)

        ref_f32 = (x * sliced_is).to(torch.float32) @ (q.to(torch.float32) * scales.unsqueeze(1)).T
        _assert_bf16_close_to_fp32_ref(
            y_fused, ref_f32, label=f"fused_edge_M{m}_N{n_r}_K{k_c}_kg{k_group}"
        )

    # 3D activation + raw C++ op with odd-offset slice on fast_k256
    q3, sc3 = _make_quantized_matrix(128, 512, escape_rate=0.18, logical_bits=7, seed=88)
    is_buf3 = (torch.rand((515,), device="cuda", dtype=torch.bfloat16) * 0.7 + 0.6).contiguous()
    is_unaligned = is_buf3[1:513]
    p3 = pack_escape_int6_for_gpu(q3, sc3, logical_bits=7, k_group=256)
    x3 = torch.randn((2, 4, 512), device="cuda", dtype=torch.bfloat16)
    y3 = escape_int6_gemm(x3, p3, input_scale=is_unaligned)
    y3_cpp = torch.ops.bitloom.escape_int6_gemm(
        x3.reshape(-1, 512),
        p3.main_plane,
        p3.escape_values,
        p3.block_escape_offsets,
        p3.row_scale,
        is_unaligned,
    ).reshape(2, 4, 128)
    assert torch.equal(y3, y3_cpp)
    ref3 = (x3.reshape(-1, 512) * is_unaligned).float() @ (q3.float() * sc3.unsqueeze(1)).T
    _assert_bf16_close_to_fp32_ref(y3.reshape(-1, 128), ref3, label="fused_3d_unaligned_ptr")


@_SKIP_GPU
def test_escape_int6_gemm_dual_gpu_and_cuda_graph() -> None:
    import threading  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_escape_int6_ops_registered,
        escape_int6_gemm,
    )

    if torch.cuda.device_count() < 2:
        if pytest is not None:
            pytest.skip("Requires >= 2 CUDA GPUs for dual-GPU verification")
        return

    ensure_escape_int6_ops_registered()
    n_rows, k_cols = 1024, 2048

    # Exercise ALL SMEM carveout & >48KB dynamic SMEM paths (M=1, 8, 16, 64, 128; ER=0.18 & ER=1.0)
    # sequentially on cuda:0 then cuda:1 to verify per-device configured_dev_mask bitmasks.
    for er in (0.18, 1.0):
        q_cpu, sc_cpu = _make_quantized_matrix(
            n_rows, k_cols, escape_rate=er, logical_bits=7, seed=404 + int(er * 100), device="cpu"
        )
        gen_is = torch.Generator(device="cpu").manual_seed(505 + int(er * 100))
        is_cpu = torch.rand((k_cols,), generator=gen_is, dtype=torch.bfloat16) * 0.8 + 0.6

        p0 = pack_escape_int6_for_gpu(
            q_cpu.to("cuda:0"), sc_cpu.to("cuda:0"), logical_bits=7, input_scale=is_cpu.to("cuda:0")
        )
        p1 = p0.to("cuda:1")
        p0_nois = pack_escape_int6_for_gpu(q_cpu.to("cuda:0"), sc_cpu.to("cuda:0"), logical_bits=7)
        p1_nois = p0_nois.to("cuda:1")
        w_f32_cpu = q_cpu.to(torch.float32) * sc_cpu.unsqueeze(1)

        for m in (1, 4, 8, 16, 64, 128):
            gen_x = torch.Generator(device="cpu").manual_seed(600 + m)
            x_cpu = torch.randn((m, k_cols), generator=gen_x, dtype=torch.bfloat16)
            x0 = x_cpu.to("cuda:0")
            x1 = x_cpu.to("cuda:1")

            # Without input_scale: cuda:0 -> cuda:1 -> cuda:0
            y0_a = escape_int6_gemm(x0, p0_nois)
            y1_a = escape_int6_gemm(x1, p1_nois)
            y0_b = escape_int6_gemm(x0, p0_nois)
            assert y0_a.device == torch.device("cuda", 0)
            assert y1_a.device == torch.device("cuda", 1)
            assert torch.equal(y0_a.cpu(), y1_a.cpu())
            assert torch.equal(y0_a, y0_b)

            # With fused input_scale: cuda:0 -> cuda:1
            y0_is = escape_int6_gemm(x0, p0)
            y1_is = escape_int6_gemm(x1, p1)
            assert torch.equal(y0_is.cpu(), y1_is.cpu())
            ref_f32 = (x_cpu * is_cpu).to(torch.float32) @ w_f32_cpu.T
            _assert_bf16_close_to_fp32_ref(y1_is.cpu(), ref_f32, label=f"dual_gpu1_er{er:.2f}_M{m}")

    # Concurrent multi-thread execution across cuda:0 and cuda:1 (TP=2 workload simulation)
    q_cpu, sc_cpu = _make_quantized_matrix(
        n_rows, k_cols, escape_rate=0.18, logical_bits=7, seed=777, device="cpu"
    )
    is_cpu = torch.linspace(0.5, 1.5, k_cols, dtype=torch.bfloat16)
    packs = [
        pack_escape_int6_for_gpu(
            q_cpu.to(f"cuda:{dev}"),
            sc_cpu.to(f"cuda:{dev}"),
            logical_bits=7,
            input_scale=is_cpu.to(f"cuda:{dev}"),
        )
        for dev in (0, 1)
    ]
    xs_cpu = {m: torch.randn((m, k_cols), dtype=torch.bfloat16) for m in (1, 8, 64, 128)}
    results: dict[tuple[int, int], torch.Tensor] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def _worker(dev: int) -> None:
        try:
            torch.cuda.set_device(dev)
            stream = torch.cuda.Stream(device=dev)
            local_xs = {m: t.to(f"cuda:{dev}") for m, t in xs_cpu.items()}
            barrier.wait(timeout=30.0)
            with torch.cuda.stream(stream):
                for _ in range(10):
                    for m, xm in local_xs.items():
                        results[(dev, m)] = escape_int6_gemm(xm, packs[dev])
            stream.synchronize()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(d,)) for d in (0, 1)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=60.0)
    assert not errors, f"Concurrent dual-GPU worker failed: {errors[0]}"
    for m in (1, 8, 64, 128):
        assert torch.equal(results[(0, m)].cpu(), results[(1, m)].cpu()), (
            f"Concurrent cuda:0 vs cuda:1 mismatch at M={m}"
        )

    # Dual-GPU CUDA Graph capture & replay on BOTH cuda:0 and cuda:1 (with fused input_scale)
    for m in (1, 8, 64):
        graphs: list[torch.cuda.CUDAGraph] = []
        static_xs: list[torch.Tensor] = []
        static_ys: list[torch.Tensor] = []

        for dev in (0, 1):
            with torch.cuda.device(dev):
                sx = xs_cpu[m].to(f"cuda:{dev}").clone()
                side = torch.cuda.Stream(device=dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(3):
                        _ = escape_int6_gemm(sx, packs[dev])
                torch.cuda.current_stream(dev).wait_stream(side)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=side):
                    sy = escape_int6_gemm(sx, packs[dev])
                graphs.append(g)
                static_xs.append(sx)
                static_ys.append(sy)

        for step in range(2):
            new_x_cpu = torch.randn((m, k_cols), dtype=torch.bfloat16) * (1.25 + 0.5 * step)
            for dev in (0, 1):
                with torch.cuda.device(dev):
                    static_xs[dev].copy_(new_x_cpu.to(f"cuda:{dev}"))
                    graphs[dev].replay()
            torch.cuda.synchronize("cuda:0")
            torch.cuda.synchronize("cuda:1")

            for dev in (0, 1):
                with torch.cuda.device(dev):
                    eager_y = escape_int6_gemm(new_x_cpu.to(f"cuda:{dev}"), packs[dev])
                    assert torch.equal(static_ys[dev], eager_y), (
                        f"Dual-GPU CUDA Graph mismatch on cuda:{dev}, M={m}, step={step}"
                    )
            assert torch.equal(static_ys[0].cpu(), static_ys[1].cpu())


@_SKIP_GPU
def test_zero_conversion_safetensors_load_into_escape_int6_gpu_weight(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import EscapeInt6GpuWeight  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415
    from bitloom_packer.encoders.checkpoint import pack_model_dir  # noqa: PLC0415
    from bitloom_packer.safetensors_io import write_safetensors_file  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    rng = np.random.default_rng(12345)
    src_dir = tmp_path / "src_model"
    w_q = (rng.laplace(0.0, 0.3, (256, 512)) * rng.lognormal(0.0, 0.4, (1, 512))).astype(np.float32)
    w_o = (rng.laplace(0.0, 0.3, (512, 512)) * rng.lognormal(0.0, 0.4, (1, 512))).astype(np.float32)
    norm_w = rng.uniform(0.5, 1.5, (512,)).astype(np.float32)

    raw_tensors = {
        "model.layers.0.input_layernorm.weight": norm_w,
        "model.layers.0.self_attn.q_proj.weight": w_q,
        "model.layers.0.self_attn.o_proj.weight": w_o,
    }
    write_safetensors_file(
        src_dir / "model.safetensors",
        raw_tensors,
        bf16_keys=set(raw_tensors.keys()),
    )

    out_dir = tmp_path / "packed_model"
    manifest = pack_model_dir(src_dir, out_dir, output_format="safetensors")
    assert manifest["summary"]["absorbed_layers"] == 1
    assert manifest["summary"]["unabsorbed_layers"] == 1

    st_file = out_dir / "model.bitloom.safetensors"
    with safe_open(str(st_file), framework="pt", device="cuda") as fh:
        norm_abs_cuda = fh.get_tensor("model.layers.0.input_layernorm.weight")
    with safe_open(str(src_dir / "model.safetensors"), framework="pt", device="cuda") as fh:
        norm_orig_cuda = fh.get_tensor("model.layers.0.input_layernorm.weight")
        wq_orig_cuda = fh.get_tensor("model.layers.0.self_attn.q_proj.weight")
        wo_orig_cuda = fh.get_tensor("model.layers.0.self_attn.o_proj.weight")

    q_gpu = EscapeInt6GpuWeight.from_safetensors(
        st_file, "model.layers.0.self_attn.q_proj", in_features=512, device="cuda"
    )
    o_gpu = EscapeInt6GpuWeight.from_safetensors(
        st_file, "model.layers.0.self_attn.o_proj", in_features=512, device="cuda"
    )
    assert q_gpu.input_scale is None
    assert o_gpu.input_scale is not None and o_gpu.input_scale.dtype == torch.bfloat16

    by_prefix = {rec["prefix"]: rec for rec in manifest["layers"]}
    x = torch.randn((32, 512), device="cuda", dtype=torch.bfloat16)
    rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    y_q_orig = ((x.float() * rms * norm_orig_cuda.float()).to(torch.bfloat16)) @ wq_orig_cuda.T
    y_q_bl = escape_int6_gemm((x.float() * rms * norm_abs_cuda.float()).to(torch.bfloat16), q_gpu)
    err_q = (y_q_orig.float() - y_q_bl.float()).pow(2).mean().item()
    sig_q = y_q_orig.float().pow(2).mean().item()
    sqnr_q = float(10.0 * np.log10(sig_q / err_q))
    assert sqnr_q > 25.5
    assert abs(sqnr_q - float(by_prefix["model.layers.0.self_attn.q_proj"]["sqnr_db"])) < 1.5

    y_o_orig = x @ wo_orig_cuda.T
    y_o_bl = escape_int6_gemm(x, o_gpu)
    err_o = (y_o_orig.float() - y_o_bl.float()).pow(2).mean().item()
    sig_o = y_o_orig.float().pow(2).mean().item()
    sqnr_o = float(10.0 * np.log10(sig_o / err_o))
    assert sqnr_o > 25.5
    assert abs(sqnr_o - float(by_prefix["model.layers.0.self_attn.o_proj"]["sqnr_db"])) < 1.5


def _make_quantized_esc6_matrix(
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    logical_bits: int,
    seed: int,
    device: str = "cuda",
):
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415

    gen = torch.Generator(device="cpu").manual_seed(seed)
    normal = torch.randint(-7, 8, (n_rows, k_cols), generator=gen, dtype=torch.int8)

    if logical_bits == 6:
        lut = torch.tensor(
            list(range(-32, -7)) + list(range(8, 32)),
            dtype=torch.int8,
        )
    else:
        lut = torch.tensor(ESCAPE_INT7_LUT6, dtype=torch.int8)

    esc_idx = torch.randint(0, int(lut.numel()), (n_rows, k_cols), generator=gen)
    esc_vals = lut[esc_idx]

    if escape_rate <= 0.0:
        q = normal
    elif escape_rate >= 1.0:
        q = esc_vals
    else:
        mask = torch.rand((n_rows, k_cols), generator=gen) < escape_rate
        q = torch.where(mask, esc_vals, normal)

    scales = (torch.rand((n_rows,), generator=gen, dtype=torch.float32) * 0.04 + 0.01).contiguous()
    return q.to(device=device), scales.to(device=device)


def _assert_esc6_ulp_and_cos(y_bf16, ref_f32, *, label: str = "") -> None:
    import torch  # noqa: PLC0415

    _assert_bf16_close_to_fp32_ref(y_bf16, ref_f32, label=label)
    cos = float(
        torch.nn.functional.cosine_similarity(
            y_bf16.to(torch.float32).flatten(),
            ref_f32.flatten(),
            dim=0,
        ).item()
    )
    assert cos > 0.99999, f"[{label}] cos={cos:.8f} <= 0.99999"


@_SKIP_GPU
def test_pack_unpack_esc6_matches_core_and_numpy_oracle() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import expected_esc6_bytes  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        pack_escape_int6_for_gpu,
        unpack_escape_int6_from_gpu,
    )
    from bitloom_packer.encoders.checkpoint import (  # noqa: PLC0415
        pack_escape_int6_numpy,
        unpack_escape_int6_numpy,
    )

    for logical_bits in (6, 7):
        for k_group in (128, 256):
            for er in (0.0, 0.22, 1.0):
                for n_rows, k_cols in ((16, 256), (19, 259), (7, 13)):
                    q_cpu, scales_cpu = _make_quantized_esc6_matrix(
                        n_rows,
                        k_cols,
                        escape_rate=er,
                        logical_bits=logical_bits,
                        seed=2100 + logical_bits * 31 + k_cols + int(er * 100),
                        device="cpu",
                    )
                    core_pack = pack_escape_int6_matrix(
                        q_cpu.tolist(),
                        k_group=k_group,
                        logical_bits=logical_bits,
                        escape_value_bits=6,
                    )
                    np_pack = pack_escape_int6_numpy(
                        q_cpu.numpy(),
                        k_group=k_group,
                        logical_bits=logical_bits,
                        escape_value_bits=6,
                    )
                    assert np_pack == core_pack
                    assert len(core_pack.escape_values) == expected_esc6_bytes(
                        core_pack.num_escapes
                    )
                    assert np.array_equal(unpack_escape_int6_numpy(np_pack), q_cpu.numpy())

                    gpu_cpu = pack_escape_int6_for_gpu(
                        q_cpu,
                        scales_cpu,
                        logical_bits=logical_bits,
                        k_group=k_group,
                        escape_value_bits=6,
                    )
                    assert gpu_cpu.escape_value_bits == 6
                    assert gpu_cpu.escape_values.dtype == torch.uint8
                    assert gpu_cpu.num_escapes == core_pack.num_escapes
                    assert gpu_cpu.escape_values.numpy().tobytes() == core_pack.escape_values
                    assert torch.equal(unpack_escape_int6_from_gpu(gpu_cpu), q_cpu)

                    gpu_cuda = pack_escape_int6_for_gpu(
                        q_cpu.cuda(),
                        scales_cpu.cuda(),
                        logical_bits=logical_bits,
                        k_group=k_group,
                        escape_value_bits=6,
                    )
                    assert gpu_cuda.escape_value_bits == 6
                    assert gpu_cuda.escape_values.dtype == torch.uint8
                    assert gpu_cuda.num_escapes == core_pack.num_escapes
                    assert gpu_cuda.escape_values.cpu().numpy().tobytes() == core_pack.escape_values
                    assert torch.equal(unpack_escape_int6_from_gpu(gpu_cuda).cpu(), q_cpu)


@_SKIP_GPU
def test_escape_int6_esc6_gemm_numerical_accuracy_and_ulp() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        pack_escape_int6_for_gpu,
        unpack_escape_int6_from_gpu,
    )
    from bitloom_kernels.ops import escape_int6_esc6_gemm, escape_int6_gemm  # noqa: PLC0415
    from bitloom_kernels.quantize import online_pack_escape_int6  # noqa: PLC0415

    # 1. Full M & ER sweep across logical_bits in (6, 7), with and without fused input_scale
    n_rows, k_cols = 256, 2048
    m_values = (1, 2, 3, 4, 8, 16, 32, 64, 128)
    for logical_bits in (6, 7):
        for er in (0.0, 0.18, 0.30, 1.0):
            q, scales = _make_quantized_esc6_matrix(
                n_rows,
                k_cols,
                escape_rate=er,
                logical_bits=logical_bits,
                seed=3100 + int(er * 100) + logical_bits * 19,
                device="cuda",
            )
            gen_is = torch.Generator(device="cuda").manual_seed(3500 + int(er * 100) + logical_bits)
            is_bf16 = (
                torch.rand((k_cols,), generator=gen_is, device="cuda", dtype=torch.bfloat16) * 1.2
                + 0.4
            ).contiguous()

            packed = pack_escape_int6_for_gpu(
                q, scales, logical_bits=logical_bits, k_group=256, escape_value_bits=6
            )
            packed_is = pack_escape_int6_for_gpu(
                q,
                scales,
                logical_bits=logical_bits,
                k_group=256,
                input_scale=is_bf16,
                escape_value_bits=6,
            )
            w_f32 = unpack_escape_int6_from_gpu(packed, dequantize=True)
            assert torch.allclose(w_f32, q.float() * scales.unsqueeze(1), atol=1e-6, rtol=1e-6)

            for m in m_values:
                gen_x = torch.Generator(device="cuda").manual_seed(4000 + m * 29 + logical_bits)
                x = torch.randn((m, k_cols), generator=gen_x, device="cuda", dtype=torch.bfloat16)

                y = escape_int6_gemm(x, packed)
                ref_f32 = x.to(torch.float32) @ w_f32.T
                _assert_esc6_ulp_and_cos(
                    y, ref_f32, label=f"esc6_int{logical_bits}_er{er:.2f}_M{m}"
                )

                y_fused = escape_int6_gemm(x, packed_is)
                y_unfused = escape_int6_gemm(x * is_bf16, packed)
                assert torch.equal(y_fused, y_unfused)
                ref_is_f32 = (x * is_bf16).to(torch.float32) @ w_f32.T
                _assert_esc6_ulp_and_cos(
                    y_fused, ref_is_f32, label=f"esc6_is_int{logical_bits}_er{er:.2f}_M{m}"
                )

    # 2. K=14336 (num_k_blocks=56 -> WARPS_PER_RP=7 fast path on B=1) & N>=12288 (8x8 prefill TC)
    q_56, sc_56 = _make_quantized_esc6_matrix(
        128, 14336, escape_rate=0.18, logical_bits=7, seed=5600
    )
    p_56 = pack_escape_int6_for_gpu(q_56, sc_56, logical_bits=7, k_group=256, escape_value_bits=6)
    w_56_f32 = q_56.float() * sc_56.unsqueeze(1)
    for m in (1, 8, 32):
        x_56 = torch.randn((m, 14336), device="cuda", dtype=torch.bfloat16)
        y_56 = escape_int6_gemm(x_56, p_56)
        _assert_esc6_ulp_and_cos(y_56, x_56.float() @ w_56_f32.T, label=f"esc6_k14336_M{m}")

    q_big, sc_big = _make_quantized_esc6_matrix(
        12288, 512, escape_rate=0.18, logical_bits=7, seed=5601
    )
    p_big = pack_escape_int6_for_gpu(
        q_big, sc_big, logical_bits=7, k_group=256, escape_value_bits=6
    )
    x_big = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
    y_big = escape_int6_gemm(x_big, p_big)
    _assert_esc6_ulp_and_cos(
        y_big, x_big.float() @ (q_big.float() * sc_big.unsqueeze(1)).T, label="esc6_8x8_prefill"
    )

    # 3. Unaligned shapes, k_group=128 fallback, raw helper, 3D input, and online_pack_escape_int6
    for m, n_r, k_c, k_group, bits in (
        (1, 29, 259, 256, 7),
        (8, 37, 259, 256, 6),
        (1, 64, 512, 128, 7),
        (32, 65, 512, 128, 6),
    ):
        q_u, sc_u = _make_quantized_esc6_matrix(
            n_r, k_c, escape_rate=0.20, logical_bits=bits, seed=5700 + m + n_r
        )
        p_u = pack_escape_int6_for_gpu(
            q_u, sc_u, logical_bits=bits, k_group=k_group, escape_value_bits=6
        )
        x_u = torch.randn((m, k_c), device="cuda", dtype=torch.bfloat16)
        y_u = escape_int6_esc6_gemm(x_u, p_u)
        _assert_esc6_ulp_and_cos(
            y_u,
            x_u.float() @ (q_u.float() * sc_u.unsqueeze(1)).T,
            label=f"esc6_edge_M{m}_N{n_r}_K{k_c}_kg{k_group}_b{bits}",
        )

    w_online = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16) * 0.3
    p_online, is_online = online_pack_escape_int6(
        w_online, logical_bits=7, escape_target=0.18, use_sinq=True, escape_value_bits=6
    )
    assert p_online.escape_value_bits == 6
    x_3d = torch.randn((2, 4, 512), device="cuda", dtype=torch.bfloat16)
    y_3d = escape_int6_gemm(x_3d, p_online, input_scale=is_online)
    w_online_deq = unpack_escape_int6_from_gpu(p_online, dequantize=True)
    x_2d = x_3d.reshape(-1, 512)
    if is_online is not None:
        x_2d = x_2d * is_online
    ref_3d = x_2d.float() @ w_online_deq.T
    _assert_esc6_ulp_and_cos(y_3d.reshape(-1, 128), ref_3d, label="esc6_online_pack_3d")


@_SKIP_GPU
def test_escape_int6_esc6_cuda_graph_fake_tensor_and_safetensors(tmp_path: Path) -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        EscapeInt6GpuWeight,
        pack_escape_int6_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_escape_int6_ops_registered,
        escape_int6_gemm,
    )
    from bitloom_packer.encoders.checkpoint import pack_model_dir  # noqa: PLC0415
    from bitloom_packer.safetensors_io import write_safetensors_file  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_escape_int6_ops_registered()

    # 1. FakeTensorMode meta verification for bitloom::escape_int6_esc6_gemm
    with FakeTensorMode():
        x_f = torch.empty((16, 1024), dtype=torch.bfloat16, device="cuda")
        mp_f = torch.empty((256, 4, 32), dtype=torch.uint32, device="cuda")
        esc_f = torch.empty((46080,), dtype=torch.uint8, device="cuda")
        bo_f = torch.empty((256 * 4 + 1,), dtype=torch.uint32, device="cuda")
        rs_f = torch.empty((256,), dtype=torch.float32, device="cuda")
        is_f = torch.empty((1024,), dtype=torch.bfloat16, device="cuda")
        y_f0 = torch.ops.bitloom.escape_int6_esc6_gemm(x_f, mp_f, esc_f, bo_f, rs_f, None, 7)
        y_f1 = torch.ops.bitloom.escape_int6_esc6_gemm(x_f, mp_f, esc_f, bo_f, rs_f, is_f, 6)
        assert y_f0.shape == (16, 256) and y_f0.dtype == torch.bfloat16
        assert y_f1.shape == (16, 256) and y_f1.dtype == torch.bfloat16

    # 2. CUDA Graph capture & replay across Decode / Small-M TC / Prefill TC
    q_g, sc_g = _make_quantized_esc6_matrix(
        512, 2048, escape_rate=0.18, logical_bits=7, seed=6100, device="cuda"
    )
    is_g = (torch.rand((2048,), device="cuda", dtype=torch.bfloat16) * 0.8 + 0.6).contiguous()
    p_g = pack_escape_int6_for_gpu(
        q_g, sc_g, logical_bits=7, k_group=256, input_scale=is_g, escape_value_bits=6
    )
    for m in (1, 4, 8, 16, 32, 64):
        static_x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                _ = escape_int6_gemm(static_x, p_g)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            static_y = escape_int6_gemm(static_x, p_g)

        for step in range(2):
            new_x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16) * (1.1 + 0.4 * step)
            static_x.copy_(new_x)
            graph.replay()
            torch.cuda.current_stream().wait_stream(side)
            eager_y = escape_int6_gemm(new_x, p_g)
            assert torch.equal(static_y, eager_y), f"esc6 CUDAGraph mismatch at M={m}, step={step}"

    # 3. Zero-conversion safetensors uint8 load -> EscapeInt6GpuWeight -> escape_int6_gemm
    rng = np.random.default_rng(6200)
    src_dir = tmp_path / "src_esc6"
    w_o = (rng.laplace(0.0, 0.3, (256, 512)) * rng.lognormal(0.0, 0.4, (1, 512))).astype(np.float32)
    write_safetensors_file(
        src_dir / "model.safetensors",
        {"model.layers.0.self_attn.o_proj.weight": w_o},
        bf16_keys={"model.layers.0.self_attn.o_proj.weight"},
    )
    out_dir = tmp_path / "packed_esc6"
    manifest = pack_model_dir(
        src_dir, out_dir, logical_bits=7, escape_value_bits=6, output_format="safetensors"
    )
    assert manifest["escape_value_bits"] == 6
    st_file = out_dir / "model.bitloom.safetensors"
    o_gpu = EscapeInt6GpuWeight.from_safetensors(
        st_file, "model.layers.0.self_attn.o_proj", in_features=512, device="cuda"
    )
    assert o_gpu.escape_value_bits == 6
    assert o_gpu.escape_values.dtype == torch.uint8
    with safe_open(str(src_dir / "model.safetensors"), framework="pt", device="cuda") as fh:
        wo_orig = fh.get_tensor("model.layers.0.self_attn.o_proj.weight")
    x_st = torch.randn((16, 512), device="cuda", dtype=torch.bfloat16)
    y_orig = x_st @ wo_orig.T
    y_bl = escape_int6_gemm(x_st, o_gpu)
    sqnr = float(
        10.0
        * np.log10(
            y_orig.float().pow(2).mean().item()
            / (y_orig.float() - y_bl.float()).pow(2).mean().item()
        )
    )
    assert sqnr > 25.0


@_SKIP_GPU
def test_gemma4_k32_tail_vectorized_linear_and_moe_parity() -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        _pack_codes_6bit_torch,
        _unpack_codes_6bit_torch,
        pack_escape_int6_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        ensure_escape_int6_ops_registered,
        escape_int6_esc6_moe_gemm,
        escape_int6_gemm,
        escape_int6_moe_gemm,
    )
    from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC0415

    ensure_escape_int6_ops_registered()

    # FakeTensor meta check for bitloom::escape_int6_esc6_moe_gemm on K=352
    with FakeTensorMode():
        xf = torch.empty((4, 352), dtype=torch.bfloat16, device="cuda")
        sf = torch.empty((16,), dtype=torch.int32, device="cuda")
        mpf = torch.empty((8, 128, 2, 32), dtype=torch.uint32, device="cuda")
        evf = torch.empty((3072,), dtype=torch.uint8, device="cuda")
        bof = torch.empty((8 * 128 * 2 + 1,), dtype=torch.uint32, device="cuda")
        rsf = torch.empty((8, 128), dtype=torch.float32, device="cuda")
        isf = torch.empty((8, 352), dtype=torch.bfloat16, device="cuda")
        yf = torch.ops.bitloom.escape_int6_esc6_moe_gemm(
            xf, sf, mpf, evf, bof, rsf, isf, None, 4, 7
        )
        assert yf.shape == (16, 128) and yf.dtype == torch.bfloat16

    def _poisoned_bf16(shape: tuple[int, ...], seed: int) -> torch.Tensor:
        numel = 1
        for dim in shape:
            numel *= dim
        buf = torch.full((numel + 512,), float("nan"), device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        buf[:numel].copy_(torch.randn((numel,), generator=gen, device="cuda", dtype=torch.bfloat16))
        return buf[:numel].view(shape)

    # 1. Linear K=352 / 704 / 1056 (esc8 & esc6 + fused input_scale + NaN tail guard + CUDAGraph)
    n_rows = 257
    for k_cols in (352, 704, 1056):
        is_buf = torch.full((k_cols + 512,), float("nan"), device="cuda", dtype=torch.bfloat16)
        gen_is = torch.Generator(device="cuda").manual_seed(7000 + k_cols)
        is_buf[:k_cols].copy_(
            torch.rand((k_cols,), generator=gen_is, device="cuda", dtype=torch.bfloat16) * 0.9 + 0.4
        )
        is_bf16 = is_buf[:k_cols]

        for ev_bits in (8, 6):
            if ev_bits == 8:
                q, sc = _make_quantized_matrix(
                    n_rows, k_cols, escape_rate=0.18, logical_bits=7, seed=7100 + k_cols
                )
            else:
                q, sc = _make_quantized_esc6_matrix(
                    n_rows, k_cols, escape_rate=0.18, logical_bits=7, seed=7200 + k_cols
                )
            p_no = pack_escape_int6_for_gpu(
                q, sc, logical_bits=7, k_group=256, escape_value_bits=ev_bits
            )
            p_is = pack_escape_int6_for_gpu(
                q,
                sc,
                logical_bits=7,
                k_group=256,
                input_scale=is_bf16,
                escape_value_bits=ev_bits,
            )
            w_f32 = q.float() * sc.unsqueeze(1)

            for m in (1, 2, 3, 4, 8, 16, 32, 64):
                x = _poisoned_bf16((m, k_cols), seed=7300 + k_cols + m * 13 + ev_bits)
                y0 = escape_int6_gemm(x, p_no)
                assert not torch.isnan(y0).any()
                _assert_bf16_close_to_fp32_ref(
                    y0,
                    x.float() @ w_f32.T,
                    label=f"gemma4_lin_esc{ev_bits}_K{k_cols}_M{m}",
                )

                y_is = escape_int6_gemm(x, p_is)
                assert not torch.isnan(y_is).any()
                assert torch.equal(y_is, escape_int6_gemm(x * is_bf16, p_no))
                _assert_bf16_close_to_fp32_ref(
                    y_is,
                    (x * is_bf16).float() @ w_f32.T,
                    label=f"gemma4_lin_is_esc{ev_bits}_K{k_cols}_M{m}",
                )

            # CUDAGraph capture & replay across Decode (M=1), Small-M TC (M=8), Prefill TC (M=32)
            for m_g in (1, 8, 32):
                sx = torch.randn((m_g, k_cols), device="cuda", dtype=torch.bfloat16)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        _ = escape_int6_gemm(sx, p_is)
                torch.cuda.current_stream().wait_stream(side)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    sy = escape_int6_gemm(sx, p_is)
                nx = torch.randn((m_g, k_cols), device="cuda", dtype=torch.bfloat16) * 1.3
                sx.copy_(nx)
                graph.replay()
                torch.cuda.current_stream().wait_stream(side)
                assert torch.equal(sy, escape_int6_gemm(nx, p_is))

    # 2. MoE K=352 / 704 / 1056 (esc8 & esc6 + input_scale + NaN tail guard + CUDAGraph)
    e_b, n_moe, top_k = 6, 129, 4
    for k_cols in (352, 704, 1056):
        is_moe = _poisoned_bf16((e_b, k_cols), seed=8000 + k_cols).abs() + 0.35
        for ev_bits in (8, 6):
            mps, evs, codes6, bos, rss, w_refs = [], [], [], [], [], []
            cur = 0
            for eid in range(e_b):
                if ev_bits == 8:
                    q, sc = _make_quantized_matrix(
                        n_moe,
                        k_cols,
                        escape_rate=0.18,
                        logical_bits=7,
                        seed=8100 + k_cols + eid * 11,
                    )
                else:
                    q, sc = _make_quantized_esc6_matrix(
                        n_moe,
                        k_cols,
                        escape_rate=0.18,
                        logical_bits=7,
                        seed=8200 + k_cols + eid * 11,
                    )
                pe = pack_escape_int6_for_gpu(
                    q, sc, logical_bits=7, k_group=256, escape_value_bits=ev_bits
                )
                mps.append(pe.main_plane)
                ne = pe.num_escapes
                if ev_bits == 6:
                    if ne > 0:
                        codes6.append(_unpack_codes_6bit_torch(pe.escape_values, ne))
                else:
                    evs.append(pe.escape_values)
                bos.append(pe.block_escape_offsets[:-1].long() + cur)
                cur += ne
                rss.append(pe.row_scale)
                w_refs.append(q.float() * sc.unsqueeze(1))

            mp = torch.stack(mps, dim=0).contiguous()
            ev = (
                _pack_codes_6bit_torch(torch.cat(codes6, dim=0).to(torch.int32))
                if ev_bits == 6
                else torch.cat(evs, dim=0).contiguous()
            )
            bo = (
                torch.cat([*bos, torch.tensor([cur], device="cuda")], dim=0)
                .to(torch.uint32)
                .contiguous()
            )
            rs = torch.stack(rss, dim=0).contiguous()

            m_in = 4
            p_slots = m_in * top_k
            x_m = _poisoned_bf16((m_in, k_cols), seed=8300 + k_cols + ev_bits)
            slots = torch.tensor(
                [0, -1, 2, 5, 1, 3, -1, 4, 5, 0, 2, 1, -1, -1, 3, 4],
                device="cuda",
                dtype=torch.int32,
            )
            y_m = escape_int6_moe_gemm(
                x_m, slots, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k, logical_bits=7
            )
            if ev_bits == 6:
                y_m_explicit = escape_int6_esc6_moe_gemm(
                    x_m, slots, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k, logical_bits=7
                )
                assert torch.equal(y_m, y_m_explicit)

            assert not torch.isnan(y_m).any()
            for idx in range(p_slots):
                sl = int(slots[idx].item())
                if sl < 0:
                    assert torch.all(y_m[idx] == 0)
                else:
                    tok = idx // top_k
                    ref_row = (x_m[tok] * is_moe[sl]).float() @ w_refs[sl].T
                    _assert_bf16_close_to_fp32_ref(
                        y_m[idx],
                        ref_row,
                        label=f"gemma4_moe_esc{ev_bits}_K{k_cols}_p{idx}",
                    )

            # CUDAGraph capture & replay on MoE K=352 / 704 / 1056
            sx_m = torch.randn((m_in, k_cols), device="cuda", dtype=torch.bfloat16)
            ss_m = slots.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    _ = escape_int6_moe_gemm(
                        sx_m, ss_m, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k
                    )
            torch.cuda.current_stream().wait_stream(side)

            g_m = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_m, stream=side):
                sy_m = escape_int6_moe_gemm(
                    sx_m, ss_m, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k
                )
            nx_m = torch.randn((m_in, k_cols), device="cuda", dtype=torch.bfloat16)
            ns_m = torch.tensor(
                [5, 4, -1, 0, 2, -1, 1, 3, -1, -1, 4, 2, 1, 0, 5, 3],
                device="cuda",
                dtype=torch.int32,
            )
            sx_m.copy_(nx_m)
            ss_m.copy_(ns_m)
            g_m.replay()
            torch.cuda.current_stream().wait_stream(side)
            eager_m = escape_int6_moe_gemm(
                nx_m, ns_m, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k
            )
            assert torch.equal(sy_m, eager_m)


@_SKIP_GPU
def test_esc6_all_64_codewords_zero_ulp_gpu() -> None:
    """End-to-end GPU 0-ULP bit-exactness across all 64 esc6 codewords on Linear & MoE."""
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        _pack_codes_6bit_torch,
        _unpack_codes_6bit_torch,
        pack_escape_int6_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        escape_int6_esc6_moe_gemm,
        escape_int6_gemm,
    )

    lut = torch.tensor(ESCAPE_INT7_LUT6, device="cuda", dtype=torch.int8)
    assert lut.numel() == 64

    # Construct [64, 256] where row c exercises codeword c in single-escape and 100%-escape modes:
    # Mode A (sparse 1 escape/row at col = c, rest 0 -> exact single codeword isolation!)
    q_single = torch.zeros((64, 256), device="cuda", dtype=torch.int8)
    for c in range(64):
        q_single[c, c * 3 + 1] = lut[c]
    sc_ones = torch.ones((64,), device="cuda", dtype=torch.float32)
    p_single = pack_escape_int6_for_gpu(
        q_single, sc_ones, logical_bits=7, k_group=256, escape_value_bits=6
    )

    x_ones = torch.ones((24, 256), device="cuda", dtype=torch.bfloat16)
    expected_row = lut.to(torch.bfloat16)
    for m in (1, 2, 3, 8, 16, 24):
        y = escape_int6_gemm(x_ones[:m], p_single)
        expected = expected_row.unsqueeze(0).expand(m, 64)
        assert torch.equal(y, expected), f"Non-zero ULP on single-codeword Linear M={m}"

    # Mode B (dense mixed 18% and 100% ER with exact 1/32 power-of-2 activation -> 0-ULP sum!)
    q_all = lut.unsqueeze(1).expand(64, 256).contiguous()
    p_all = pack_escape_int6_for_gpu(
        q_all, sc_ones, logical_bits=7, k_group=256, escape_value_bits=6
    )
    x_pow2 = torch.full((64, 256), 1.0 / 256.0, device="cuda", dtype=torch.bfloat16)
    for m in (1, 3, 8, 16, 24, 64):
        y_all = escape_int6_gemm(x_pow2[:m], p_all)
        exp_all = expected_row.unsqueeze(0).expand(m, 64)
        assert torch.equal(y_all, exp_all), f"Non-zero ULP on 100%-ER all-codewords Linear M={m}"

    # Mode C: MoE grouped_cp16_2row (P=8, 24) and grouped_tc_k256 (P=48) across all 64 codewords
    ne = p_single.num_escapes
    ev_moe = _pack_codes_6bit_torch(_unpack_codes_6bit_torch(p_single.escape_values, ne).int())
    mp_moe = p_single.main_plane.unsqueeze(0).contiguous()
    bo_moe = p_single.block_escape_offsets.contiguous()
    rs_moe = sc_ones.unsqueeze(0).contiguous()
    for p_cnt in (8, 24, 48):
        slots = torch.zeros((p_cnt,), device="cuda", dtype=torch.int32)
        y_moe = escape_int6_esc6_moe_gemm(
            x_ones[:1].expand(p_cnt, 256).contiguous(),
            slots,
            mp_moe,
            ev_moe,
            bo_moe,
            rs_moe,
            top_k=1,
            logical_bits=7,
        )
        assert torch.equal(y_moe, expected_row.unsqueeze(0).expand(p_cnt, 64)), (
            f"Non-zero ULP on MoE all-64-codewords P={p_cnt}"
        )


@_SKIP_GPU
def test_gemma4_sm86_gold_moe_and_super_expert_parity() -> None:
    """Verify tuned SM86 MoE (KB2_PACK4, 2-stage cp.async, 16-tok TC) & fused Super Expert."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        _pack_codes_6bit_torch,
        _unpack_codes_6bit_torch,
        pack_escape_int6_for_gpu,
    )
    from bitloom_kernels.ops import (  # noqa: PLC0415
        bf16_indexed_moe_gemm,
        escape_int6_esc6_moe_gemm,
    )

    # 1. Realistic Gemma 4 MoE shapes: TP=2 w2 (K=352, kb=2), EP=2 w2 (K=704, kb=3),
    #    w13 (N=704, K=2816, kb=11), including hot expert (>8 tokens -> dynamic has_mt1)
    for n_moe, k_cols in ((2816, 352), (704, 704), (704, 2816)):
        e_b = 8
        gen_is = torch.Generator(device="cuda").manual_seed(9100 + n_moe + k_cols)
        is_moe = (
            torch.rand((e_b, k_cols), generator=gen_is, device="cuda", dtype=torch.bfloat16) * 0.7
            + 0.5
        ).contiguous()
        mps, codes6, bos, rss, w_refs = [], [], [], [], []
        cur = 0
        for eid in range(e_b):
            q, sc = _make_quantized_esc6_matrix(
                n_moe, k_cols, escape_rate=0.18, logical_bits=7, seed=9200 + k_cols + eid * 19
            )
            pe = pack_escape_int6_for_gpu(q, sc, logical_bits=7, k_group=256, escape_value_bits=6)
            mps.append(pe.main_plane)
            ne = pe.num_escapes
            if ne > 0:
                codes6.append(_unpack_codes_6bit_torch(pe.escape_values, ne))
            bos.append(pe.block_escape_offsets[:-1].long() + cur)
            cur += ne
            rss.append(pe.row_scale)
            w_refs.append(q.float() * sc.unsqueeze(1))

        mp = torch.stack(mps, dim=0).contiguous()
        ev = _pack_codes_6bit_torch(torch.cat(codes6, dim=0).int()).contiguous()
        bo = torch.cat([*bos, torch.tensor([cur], device="cuda")], dim=0).to(torch.uint32)
        rs = torch.stack(rss, dim=0).contiguous()

        for m_in in (1, 3, 12):
            top_k = 8
            p_tot = m_in * top_k
            gen_x = torch.Generator(device="cuda").manual_seed(9400 + k_cols + m_in)
            x_m = torch.randn((m_in, k_cols), generator=gen_x, device="cuda", dtype=torch.bfloat16)
            # Route >= 11 tokens to expert 2 when m_in == 12 to exercise dynamic 16-token TC pass
            slot_list = [
                (-1 if i % 7 == 0 else (2 if (m_in == 12 and i % 3 != 0) else (i % e_b)))
                for i in range(p_tot)
            ]
            slots = torch.tensor(slot_list, device="cuda", dtype=torch.int32)
            y_m = escape_int6_esc6_moe_gemm(
                x_m, slots, mp, ev, bo, rs, input_scale=is_moe, top_k=top_k, logical_bits=7
            )
            assert not torch.isnan(y_m).any()
            for idx, sl in enumerate(slot_list):
                if sl < 0:
                    assert torch.all(y_m[idx] == 0)
                else:
                    tok = idx // top_k
                    ref_row = (x_m[tok] * is_moe[sl]).float() @ w_refs[sl].T
                    _assert_bf16_close_to_fp32_ref(
                        y_m[idx], ref_row, label=f"gold_moe_N{n_moe}_K{k_cols}_M{m_in}_p{idx}"
                    )

    # 2. Fused Single-Launch BF16 Super Expert (N=704 2-warp & N=1408 4-warp + uniq_s=0 + CUDAGraph)
    for n_sup, k_sup in ((704, 2816), (1408, 704)):
        e_s = 4
        gen_w = torch.Generator(device="cuda").manual_seed(9600 + n_sup)
        w_sup = (
            torch.randn((e_s, n_sup, k_sup), generator=gen_w, device="cuda", dtype=torch.bfloat16)
            * 0.05
        ).contiguous()
        x_sup = torch.randn((24, k_sup), generator=gen_w, device="cuda", dtype=torch.bfloat16)
        hit_cnt = torch.zeros((1,), device="cuda", dtype=torch.int32)

        # Case A: uniq_s == 0 (all -1 -> zero output, hit_counter unchanged)
        slots_zero = torch.full((24,), -1, device="cuda", dtype=torch.int32)
        y_zero = bf16_indexed_moe_gemm(x_sup[:3], slots_zero, w_sup, top_k=8, hit_counter=hit_cnt)
        assert torch.all(y_zero == 0)
        assert int(hit_cnt.item()) == 0

        # Case B: mixed hits with 1, 2, and 15 tokens hitting super experts (chunk_m=1, 2, >12)
        p_sup = 48
        slot_vals = [-1] * p_sup
        slot_vals[1] = 0  # 1 hit on expert 0 -> chunk_m == 1
        slot_vals[5] = 1
        slot_vals[11] = 1  # 2 hits on expert 1 -> chunk_m == 2
        for j in range(15):
            slot_vals[14 + j * 2] = 3  # 15 hits on expert 3 -> chunk_m == 12 then chunk_m == 3
        slots_mix = torch.tensor(slot_vals, device="cuda", dtype=torch.int32)
        tok_idx = torch.arange(p_sup, device="cuda", dtype=torch.int32) % 24

        y_mix = bf16_indexed_moe_gemm(
            x_sup, slots_mix, w_sup, token_indices=tok_idx, top_k=2, hit_counter=hit_cnt
        )
        assert int(hit_cnt.item()) == 18
        for idx, sl in enumerate(slot_vals):
            if sl < 0:
                assert torch.all(y_mix[idx] == 0)
            else:
                ref = x_sup[int(tok_idx[idx].item())].float() @ w_sup[sl].float().T
                _assert_bf16_close_to_fp32_ref(
                    y_mix[idx], ref, label=f"fused_super_N{n_sup}_p{idx}"
                )

        # Case C: CUDAGraph capture & replay parity
        sx = x_sup.clone()
        ss = slots_mix.clone()
        hc_g = torch.zeros((1,), device="cuda", dtype=torch.int32)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                _ = bf16_indexed_moe_gemm(
                    sx, ss, w_sup, token_indices=tok_idx, top_k=2, hit_counter=hc_g
                )
        torch.cuda.current_stream().wait_stream(side)
        hc_g.zero_()
        g_s = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_s, stream=side):
            sy = bf16_indexed_moe_gemm(
                sx, ss, w_sup, token_indices=tok_idx, top_k=2, hit_counter=hc_g
            )
        nx = torch.randn_like(sx)
        sx.copy_(nx)
        hc_g.zero_()
        g_s.replay()
        torch.cuda.current_stream().wait_stream(side)
        assert int(hc_g.item()) == 18
        eager_s = bf16_indexed_moe_gemm(nx, ss, w_sup, token_indices=tok_idx, top_k=2)
        assert torch.equal(sy, eager_s)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        test_csrc_sources_present()
        test_detect_nvidia_cuda_home_discovery(Path(td) / "a")
        test_prepare_cudart_ldflags_creates_shim(Path(td) / "b")
        test_lazy_torch_import_in_cpu_venv()
        test_gemma4_non256_k32_tail_zero_pad_contract()
        test_esc6_ieee754_direct_bit_construction_all_64_codes_cpu()
    if _HAS_CUDA_SM80:
        test_pack_unpack_matches_core_bitpack_oracle()
        test_dispatcher_selects_fused_sm86_kernel_on_gpu()
        test_escape_int6_gemm_numerical_accuracy_grid()
        test_escape_int6_gemm_real_llm_shapes()
        test_escape_int6_gemm_unaligned_and_edge_shapes()
        test_escape_int6_gemm_cuda_graph_capture_and_replay()
        test_escape_int6_gemm_fake_tensor_meta()
        test_escape_int6_gemm_fused_input_scale_numerical_accuracy()
        test_escape_int6_gemm_dual_gpu_and_cuda_graph()
        test_pack_unpack_esc6_matches_core_and_numpy_oracle()
        test_escape_int6_esc6_gemm_numerical_accuracy_and_ulp()
        test_gemma4_k32_tail_vectorized_linear_and_moe_parity()
        test_esc6_all_64_codewords_zero_ulp_gpu()
        test_gemma4_sm86_gold_moe_and_super_expert_parity()
        with tempfile.TemporaryDirectory() as td_gpu:
            test_zero_conversion_safetensors_load_into_escape_int6_gpu_weight(Path(td_gpu) / "esc8")
            test_escape_int6_esc6_cuda_graph_fake_tensor_and_safetensors(Path(td_gpu) / "esc6")
        print("ALL CPU + CUDA SM86 TESTS PASSED!")
    else:
        print("ALL CPU TESTS PASSED (CUDA SM>=80 not available).")
