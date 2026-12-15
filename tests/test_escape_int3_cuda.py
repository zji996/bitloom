"""Unit, codec, ptxas 0-spill, and CUDA numerical parity tests for BitLoom Bronze (`escape_int3`).

Runs pure-CPU + NumPy codec, ALU isomorphism, TP=2/4 slicing, and source layout checks in
the CPU-only `.venv` (`uv run --no-sync pytest tests/test_escape_int3_cuda.py`), and executes
full SM80+ CUDA numerical parity (`M in {1..256}`, `K in {256, 704, 2560, 4096, 9216}`,
`k_group in {64, 256}`, 0%/100% ER, SINQ `input_scale`, FP8 register unpack, and multi-SM
`ptxas -v` 0B/0B spill verification) whenever PyTorch + CUDA GPU are available.
"""

from __future__ import annotations

import importlib.util
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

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
if str(_REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "bench"))

from bitloom_core.bitmap_fp8 import float_to_fp8_e4m3_u8, fp8_e4m3_u8_to_float  # noqa: E402
from bitloom_kernels.escape_int3 import (  # noqa: E402
    ESCAPE_INT3_B1_TAIL_POS_LUT32,
    ESCAPE_INT3_EXTENSION_SPEC,
    ESCAPE_INT3_PAGE_BLOCKS,
    b1_code_to_f32_bits,
    b1_code_to_fp8_e4m3_u8,
    csrc_escape_int3_dir,
    escape_int3_dequant_fp8,
    escape_int3_gemm,
    pack_escape_int3_for_gpu,
    pack_escape_int3_numpy,
    slice_escape_int3_k_numpy,
    slice_escape_int3_n_numpy,
    unpack_escape_int3_from_gpu,
    unpack_escape_int3_numpy,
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


def _sample_bronze_b1_grid(
    rows: int,
    cols: int,
    *,
    seed: int,
    er: float = 0.16,
    k_group: int = 256,
) -> np.ndarray:
    """Sample a realistic int32 matrix on the exact Bronze B1 grid `{-3..+3} U +-LUT32`."""
    rng = np.random.default_rng(seed)
    q = rng.integers(-3, 4, size=(rows, cols), dtype=np.int32)
    if er <= 0.0:
        return q

    lut = np.asarray(ESCAPE_INT3_B1_TAIL_POS_LUT32, dtype=np.int32)
    pools = (
        np.concatenate([-lut[:4], lut[:4]]),  # mode 0 (3-bit: +-4..7)
        np.concatenate([-lut[:8], lut[:8]]),  # mode 1 (4-bit: +-4..11)
        np.concatenate([-lut[:16], lut[:16]]),  # mode 2 (5-bit: +-4..22)
        np.concatenate([-lut[:32], lut[:32]]),  # mode 3 (6-bit: +-4..88)
    )
    num_kb = (cols + k_group - 1) // k_group
    for r in range(rows):
        for kb in range(num_kb):
            c0 = kb * k_group
            c1 = min(c0 + k_group, cols)
            mask = rng.random(c1 - c0) < er
            n_esc = int(mask.sum())
            if n_esc == 0:
                continue
            mod = (r * num_kb + kb) % 10
            # Realistic Bronze mix: 3-bit ~35%, 4-bit ~35%, 5-bit ~20%, 6-bit ~10%
            pool = (
                pools[0]
                if mod < 4
                else (pools[1] if mod < 7 else (pools[2] if mod < 9 else pools[3]))
            )
            q[r, c0:c1][mask] = rng.choice(pool, size=n_esc)
    return q


def _bf16_ulp_diff(a: object, b: object) -> int:
    import torch  # noqa: PLC0415

    au = a.contiguous().view(torch.uint16).to(torch.int32)
    bu = b.contiguous().view(torch.uint16).to(torch.int32)
    ao = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return int((ao - bo).abs().max().item())


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


# ---------------------------------------------------------------------------
# 1. Pure-CPU tests (always executed in `.venv`)
# ---------------------------------------------------------------------------


def test_escape_int3_csrc_files_and_contract() -> None:
    src_dir = csrc_escape_int3_dir()
    if not src_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")
    for fname in ESCAPE_INT3_EXTENSION_SPEC.required_files:
        assert (src_dir / fname).is_file(), f"Missing {fname}"
    binding_txt = (src_dir / "escape_int3_binding.cpp").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY_FRAGMENT(bitloom" in binding_txt
    assert "escape_int3_gemm" in binding_txt
    assert "escape_int3_dequant_fp8" in binding_txt
    kernels_txt = "\n".join(p.read_text(encoding="utf-8") for p in sorted(src_dir.glob("*.cuh")))
    assert "0xc0800000" in kernels_txt
    assert "BITLOOM_PATCH_ESC3_B1" in kernels_txt


def test_b1_alu_isomorphism_exhaustive_fp8_and_f32_bf16() -> None:
    """Verify 2-inst ALU isomorphism for all 64 B1 escape codes in FP8-E4M3, FP32, and BF16."""
    for code in range(64):
        j = code >> 1
        neg = code & 1
        expected = float(
            -ESCAPE_INT3_B1_TAIL_POS_LUT32[j] if neg else ESCAPE_INT3_B1_TAIL_POS_LUT32[j]
        )

        fp8_u8 = b1_code_to_fp8_e4m3_u8(code)
        assert fp8_u8 == float_to_fp8_e4m3_u8(expected)
        assert fp8_e4m3_u8_to_float(fp8_u8) == expected

        f32_bits = b1_code_to_f32_bits(code)
        assert (f32_bits & 0xFFFFF) == 0, f"Lower 20 bits not zero for code={code}: {f32_bits:#x}"
        val = struct.unpack("<f", struct.pack("<I", f32_bits))[0]
        assert val == expected


def test_scheme_a_bit_exact_vs_ablate_bronze_algebraic() -> None:
    """Verify Scheme A 3-Word SWAR main plane matches ablate_bronze_algebraic bit-for-bit."""
    import ablate_bronze_algebraic as alg  # noqa: PLC0415

    rng = np.random.default_rng(2026)
    q = _sample_bronze_b1_grid(8, 256, seed=77, er=0.22, k_group=256)
    pack_fast = pack_escape_int3_numpy(q, k_group=256)
    pack_ref = alg.pack_astra_3bit_matrix(q, scheme="A", k_group=256)

    assert pack_fast.main_plane.tobytes() == pack_ref.main_plane
    assert np.array_equal(unpack_escape_int3_numpy(pack_fast), q)
    assert np.array_equal(alg.unpack_astra_3bit_matrix(pack_ref), q)

    # Direct single-32-weight randomized stress check
    for _ in range(16):
        vals32 = rng.integers(-4, 4, size=(1, 32), dtype=np.int32)
        ref_w0, ref_w1, ref_w2 = alg.astra_a_pack_32(vals32[0].tolist())
        # Map sentinel -4 to escape value 4 to check main_plane sentinel bits
        q32 = np.where(vals32 == -4, 4, vals32)
        p32 = pack_escape_int3_numpy(q32, k_group=32)
        assert tuple(int(x) for x in p32.main_plane[0, 0]) == (ref_w0, ref_w1, ref_w2)


def test_numpy_pack_unpack_roundtrip_and_tp_slicing() -> None:
    """Bit-exact pack/unpack across k_group={64,128,256}, 64-block pages, ER={0,0.2,1.0}, TP=2/4."""
    cases = [
        (70, 256, 256, 0.18),  # 70 blocks -> crosses 64-block page boundary
        (16, 704, 256, 0.22),  # K % 256 != 0
        (16, 704, 64, 0.22),  # Compact k_group=64 for K=704 (11 blocks/row, 176 blocks = 3 pages)
        (12, 300, 128, 0.25),  # Non-multiple-of-32 K + k_group=128
        (16, 256, 256, 0.0),  # 0% escape rate
        (8, 256, 256, 1.0),  # 100% escape rate (max 192 B/block)
        (8, 256, 64, 1.0),  # 100% escape rate on k_group=64
    ]
    for idx, (rows, cols, kg, er) in enumerate(cases):
        q = _sample_bronze_b1_grid(rows, cols, seed=300 + idx, er=er, k_group=kg)
        pack = pack_escape_int3_numpy(q, k_group=kg)
        assert pack.escape_values.size >= 4
        assert pack.escape_values.size % 4 == 0
        assert pack.offset_page_bases.size == (pack.num_blocks // ESCAPE_INT3_PAGE_BLOCKS) + 1
        assert pack.offset_local_u16.size == pack.num_blocks + 1
        rec = unpack_escape_int3_numpy(pack)
        assert np.array_equal(rec, q), f"Roundtrip mismatch on {(rows, cols, kg, er)}"

    # Zero-unpack TP=2 / TP=4 N-slice and K-slice check
    q_tp = _sample_bronze_b1_grid(32, 1024, seed=909, er=0.20, k_group=256)
    pack_tp = pack_escape_int3_numpy(q_tp, k_group=256)
    for tp in (2, 4):
        step_n = 32 // tp
        step_k = 1024 // tp
        for rank in range(tp):
            sn = slice_escape_int3_n_numpy(pack_tp, rank * step_n, (rank + 1) * step_n)
            assert np.array_equal(
                unpack_escape_int3_numpy(sn), q_tp[rank * step_n : (rank + 1) * step_n, :]
            )
            sk = slice_escape_int3_k_numpy(pack_tp, rank * step_k, (rank + 1) * step_k)
            assert np.array_equal(
                unpack_escape_int3_numpy(sk), q_tp[:, rank * step_k : (rank + 1) * step_k]
            )

    # Compact k_group=64 saves physical bytes vs k_group=256 on K=704
    q704 = _sample_bronze_b1_grid(64, 704, seed=704, er=0.14, k_group=64)
    p256 = pack_escape_int3_numpy(q704, k_group=256)
    p64 = pack_escape_int3_numpy(q704, k_group=64)
    assert np.array_equal(unpack_escape_int3_numpy(p256), q704)
    assert np.array_equal(unpack_escape_int3_numpy(p64), q704)
    assert p64.total_bytes < p256.total_bytes


# ---------------------------------------------------------------------------
# 2. GPU CUDA numerical parity & ptxas 0B/0B spill tests
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_escape_int3_gpu_pack_unpack_and_fp8_register_decode() -> None:
    import torch  # noqa: PLC0415

    device = torch.device("cuda:0")
    for kg, cols in ((256, 704), (64, 704), (256, 512)):
        q_np = _sample_bronze_b1_grid(32, cols, seed=400 + kg, er=0.25, k_group=kg)
        rs = torch.ones(32, dtype=torch.float32, device=device)
        w = pack_escape_int3_for_gpu(q_np, rs, k_group=kg, device=device)
        q_back = unpack_escape_int3_from_gpu(w).cpu().numpy()
        assert np.array_equal(q_back, q_np)

        # Verify CUDA FP8-E4M3 prmt.b32 + 2-inst B1 ALU register unpack is bit-exact!
        fp8_gpu = escape_int3_dequant_fp8(w).cpu().numpy()
        flat_ref = np.fromiter(
            (float_to_fp8_e4m3_u8(float(v)) for v in q_np.ravel()),
            dtype=np.uint8,
            count=q_np.size,
        ).reshape(q_np.shape)
        assert np.array_equal(fp8_gpu, flat_ref), f"FP8 unpack mismatch for kg={kg}, cols={cols}"


@_SKIP_GPU
def test_escape_int3_cuda_gemm_numerical_parity_matrix() -> None:
    """Verify fused CUDA GEMM vs FP32 ref across M={1..256}, K={256..9216}, ER={0..1}, SINQ."""
    import torch  # noqa: PLC0415

    device = torch.device("cuda:0")
    torch.manual_seed(1234)

    # Required M sweep on K=256 (plus page-boundary N=70)
    for m in (1, 2, 3, 8, 16, 24, 32, 64, 128, 256):
        q_np = _sample_bronze_b1_grid(70, 256, seed=1000 + m, er=0.18, k_group=256)
        rs = (torch.rand(70, dtype=torch.float32, device=device) * 0.02 + 0.005).contiguous()
        inp_scale = (
            (torch.rand(256, dtype=torch.bfloat16, device=device) * 0.5 + 0.75)
            if (m % 2 == 1)
            else None
        )
        w = pack_escape_int3_for_gpu(q_np, rs, k_group=256, input_scale=inp_scale, device=device)
        x = (torch.randn(m, 256, dtype=torch.bfloat16, device=device) * 0.5).contiguous()

        q_ref = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
        x_eff = (x * inp_scale.unsqueeze(0)).float() if inp_scale is not None else x.float()
        y_ref = (x_eff @ (q_ref * rs.unsqueeze(1)).T).to(torch.bfloat16)
        y_gpu = escape_int3_gemm(x, w)

        cos = _cosine_sim(y_gpu, y_ref)
        ulp = _bf16_ulp_diff(y_gpu, y_ref)
        assert cos >= 0.99999, f"M={m} K=256 cos={cos}"
        assert ulp <= 2, f"M={m} K=256 max_ulp={ulp}"

    # Required K sweep + k_group=64 + boundary conditions (0% ER, 100% ER, odd K/N, split-K)
    shape_cases = [
        # (M, N, K, k_group, er, use_input_scale)
        (1, 64, 704, 256, 0.16, False),
        (8, 128, 704, 256, 0.16, True),
        (1, 64, 704, 64, 0.16, False),
        (8, 128, 704, 64, 0.16, True),
        (24, 130, 704, 64, 0.20, True),
        (64, 96, 704, 64, 0.16, False),
        (128, 64, 704, 64, 0.16, True),
        (1, 64, 2560, 256, 0.16, False),
        (24, 64, 2560, 256, 0.16, True),
        (1, 64, 4096, 256, 0.16, True),
        (8, 64, 4096, 256, 0.16, False),  # exercises Split-K=4
        (64, 64, 4096, 256, 0.16, True),  # exercises M_TILES=8
        (1, 32, 9216, 256, 0.15, True),
        (16, 32, 9216, 256, 0.15, False),  # exercises Split-K=4
        (128, 32, 9216, 256, 0.15, True),
        (1, 64, 256, 256, 0.0, False),  # 0% ER
        (16, 64, 256, 256, 0.0, True),  # 0% ER TC
        (1, 32, 256, 256, 1.0, False),  # 100% ER high_er decode
        (8, 32, 256, 256, 1.0, True),  # 100% ER high_er TC
        (64, 32, 256, 256, 1.0, False),  # 100% ER high_er M_TILES=8
        (1, 32, 256, 64, 1.0, True),  # 100% ER k_group=64
        (2, 37, 300, 256, 0.22, True),  # general fallback (K % 32 != 0, odd N)
        (3, 48, 256, 128, 0.20, False),  # general fallback (k_group=128)
    ]
    for idx, (m, n, k, kg, er, use_is) in enumerate(shape_cases):
        q_np = _sample_bronze_b1_grid(n, k, seed=2000 + idx, er=er, k_group=kg)
        rs = (torch.rand(n, dtype=torch.float32, device=device) * 0.02 + 0.005).contiguous()
        inp_scale = (
            (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
        )
        w = pack_escape_int3_for_gpu(q_np, rs, k_group=kg, input_scale=inp_scale, device=device)
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()

        q_ref = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
        x_eff = (x * inp_scale.unsqueeze(0)).float() if inp_scale is not None else x.float()
        y_ref = (x_eff @ (q_ref * rs.unsqueeze(1)).T).to(torch.bfloat16)
        y_gpu = escape_int3_gemm(x, w)

        cos = _cosine_sim(y_gpu, y_ref)
        ulp = _bf16_ulp_diff(y_gpu, y_ref)
        assert cos >= 0.99998, f"Case {(m, n, k, kg, er, use_is)}: cos={cos}"
        assert ulp <= 3, f"Case {(m, n, k, kg, er, use_is)}: max_ulp={ulp}"


@_SKIP_GPU
def test_escape_int3_ptxas_zero_spill_audit() -> None:
    """Static `ptxas -v` verification: 0B spill stores / 0B spill loads across supported SMs."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.jit import detect_nvidia_cuda_home  # noqa: PLC0415

    cuda_home = detect_nvidia_cuda_home(getattr(torch.version, "cuda", None))
    assert cuda_home is not None, "CUDA toolkit required for ptxas zero-spill audit"
    nvcc = cuda_home / "bin" / "nvcc"
    assert nvcc.is_file()
    ver_out = subprocess.check_output([str(nvcc), "--version"], text=True)
    m_ver = re.search(r"release\s+(\d+)\.(\d+)", ver_out)
    cuda_major = int(m_ver.group(1)) if m_ver else 12
    archs = (
        ("sm_80", "sm_86", "sm_89", "sm_120") if cuda_major >= 13 else ("sm_80", "sm_86", "sm_89")
    )

    torch_inc = Path(torch.__file__).resolve().parent / "include"
    csrc = csrc_escape_int3_dir()

    for sm in archs:
        arch_num = sm.removeprefix("sm_")
        with tempfile.TemporaryDirectory() as td:
            out_o = Path(td) / f"escape_int3_{sm}.o"
            cmd = [
                str(nvcc),
                "-c",
                str(csrc / "escape_int3_cuda.cu"),
                "-o",
                str(out_o),
                "-O3",
                "-std=c++20",
                f"-gencode=arch=compute_{arch_num},code={sm}",
                "--expt-relaxed-constexpr",
                "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                "-Xptxas=-v",
                f"-I{csrc}",
                f"-I{cuda_home / 'include'}",
                f"-I{torch_inc}",
                f"-I{torch_inc / 'torch' / 'csrc' / 'api' / 'include'}",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"[{sm}] nvcc failed:\n{res.stderr}"
            combined = res.stderr + res.stdout
            spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", combined)
            assert spills, f"[{sm}] expected ptxas spill report lines"
            nonzero = [(int(s), int(ld)) for s, ld in spills if int(s) > 0 or int(ld) > 0]
            assert not nonzero, f"[{sm}] non-zero register spills detected: {nonzero}\n{combined}"
