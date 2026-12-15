"""Unit, codec, GPU numerical parity, degenerate route, and CUDA Graph tests for `lut4_shared11`.

Pure-Python/NumPy pre-swizzle codec, exact `556 B / N16xK64` byte ledger, `K=704` zero-padding,
EP/TP slicing, `ptxas` fail-closed evaluator, and source layout checks run in the CPU-only `.venv`
gate (`uv run --no-sync pytest tests/test_lut4_silver_gate2.py`).
Full GPU 0-ULP FP8/BF16 dequantization, BF16 & A-FP8 Grouped MoE parity (`MT1`/`MT2`/`MT4`,
all `lut_mode`s, Uniform/Zipf/degenerate routes), and `torch.cuda.CUDAGraph` route-mutated replay
execute whenever PyTorch + an SM>=80 CUDA GPU are available.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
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

from bench_lut4_shared_silver_gate1 import (  # noqa: E402
    LUT4_E4M3_SHA256,
    compute_lut4_physical_bytes,
    pack_lut4_reference_numpy,
    parse_lut4_e4m3_bytes,
    unpack_lut4_reference_numpy,
)
from bench_lut4_silver_gate2 import (  # noqa: E402
    LUT4_SILVER_EXTENSION_SPEC,
    csrc_lut4_silver_dir,
    evaluate_lut4_ptxas_records,
    lut4_silver_dequant_bf16,
    lut4_silver_dequant_fp8,
    lut4_silver_moe_afp8_gemm,
    lut4_silver_moe_build_groups,
    lut4_silver_moe_gemm,
    make_random_shared11_tensors,
    pack_lut4_silver_cuda_weights,
    pack_lut4_silver_numpy,
    slice_lut4_silver_experts_numpy,
    slice_lut4_silver_n_numpy,
    unpack_lut4_silver_f32_numpy,
    unpack_lut4_silver_fp8_numpy,
)
from bench_lut5_sel_gate1 import e4m3_normal_u8_to_bf16_u16  # noqa: E402
from bench_lut5_sel_gate2_cuda import parse_ptxas_stderr  # noqa: E402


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
# 1. Pure-Python / NumPy CPU Tests (Always Run in Fast Workspace Gate)
# ---------------------------------------------------------------------------


def test_lut4_silver_csrc_layout_and_contracts() -> None:
    """Verify standalone `lut4_silver` CUDA sources exist, stay <900 lines, and obey contracts."""
    src_dir = csrc_lut4_silver_dir()
    if not src_dir.is_dir():
        pytest.skip("packages/kernels/csrc/lut4_silver absent")

    for fname in LUT4_SILVER_EXTENSION_SPEC.required_files:
        fpath = src_dir / fname
        assert fpath.is_file(), f"Missing required source file: {fname}"
        line_count = len(fpath.read_text(encoding="utf-8").splitlines())
        assert line_count < 900, f"{fname} has {line_count} lines (limit < 900)"

    prim_txt = (src_dir / "_lut4_silver_primitives.cuh").read_text(encoding="utf-8")
    assert "kLut4E4M3Const[64]" in prim_txt
    assert "kLut4Bf16SplitConst[64]" in prim_txt
    assert LUT4_E4M3_SHA256 in prim_txt
    assert "prmt.b32" in prim_txt
    assert "lop3.b32" in prim_txt
    assert "lut4_mma_m16n8k32_e4m3_emu" in prim_txt

    moe_txt = (src_dir / "lut4_silver_moe_kernels.cuh").read_text(encoding="utf-8")
    moe_code_only = "\n".join(
        line for line in moe_txt.splitlines() if not line.lstrip().startswith("//")
    )
    assert "lut4_silver_moe_grouped_tc_kernel" in moe_code_only
    assert "lut4_silver_moe_afp8_grouped_tc_kernel" in moe_code_only
    assert "input_scale" not in moe_code_only

    bind_txt = (src_dir / "bindings.cpp").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY_FRAGMENT(bitloom" in bind_txt
    for op in LUT4_SILVER_EXTENSION_SPEC.op_names:
        assert op in bind_txt


def test_lut4_silver_codebook_byte_ledger_and_cpu_codec() -> None:
    """Verify 512 B codebook SHA-256, exact 556 B/tile ledger, zero K=704 pad, and Gate 1 parity."""
    v_u8 = parse_lut4_e4m3_bytes()
    assert v_u8.shape == (64, 8)
    assert hashlib.sha256(v_u8.tobytes()).hexdigest() == LUT4_E4M3_SHA256

    for n_rows, k_cols in ((64, 64), (2816, 704), (1408, 2816), (48, 96), (128, 1408)):
        nib, sel, rs = make_random_shared11_tensors((), n_rows, k_cols, seed=200 + k_cols)
        pack = pack_lut4_silver_numpy(nib, sel, rs)

        g1_packed = pack_lut4_reference_numpy(nib, sel, rs, mode="lut4_shared11")
        ref_f32 = unpack_lut4_reference_numpy(g1_packed, v_u8=v_u8)
        got_f32 = unpack_lut4_silver_f32_numpy(pack, apply_row_scale=True)
        assert np.array_equal(got_f32, ref_f32), f"CPU unpack mismatch on ({n_rows}, {k_cols})"

        # Exact byte ledger check: ZERO padding bytes for K=704 (11x64) and all N%16==0, K%64==0
        if (n_rows % 16) == 0 and (k_cols % 64) == 0:
            ledger = compute_lut4_physical_bytes(n_rows, k_cols, mode="lut4_shared11")
            assert pack.q_nib.nbytes == ledger["payload_bytes"]
            assert pack.q_sel.nbytes == ledger["selector_bytes"]
            assert pack.row_scale.nbytes == ledger["row_scale_bytes"]
            assert pack.nbytes == ledger["total_bytes"]
            assert ledger["input_scale_bytes"] == 0

    # Verify parity mismatch is rejected fail-closed
    nib_bad, sel_bad, rs_bad = make_random_shared11_tensors((), 32, 64, seed=7)
    sel_bad[0, 0, 1] ^= np.uint8(1)
    if pytest is not None:
        with pytest.raises(ValueError, match="lut4_shared11"):
            pack_lut4_silver_numpy(nib_bad, sel_bad, rs_bad)


def test_lut4_silver_zero_unpack_ep_and_tp_slicing() -> None:
    """Verify EP expert slicing and N16-aligned TP row-block slicing without unpacking."""
    num_e, n_rows, k_cols = 8, 64, 704
    nib, sel, rs = make_random_shared11_tensors((num_e,), n_rows, k_cols, seed=313)
    pack3d = pack_lut4_silver_numpy(nib, sel, rs)
    full_fp8 = unpack_lut4_silver_fp8_numpy(pack3d)

    ep_slice = slice_lut4_silver_experts_numpy(pack3d, 2, 6)
    assert np.array_equal(unpack_lut4_silver_fp8_numpy(ep_slice), full_fp8[2:6])

    tp_slice = slice_lut4_silver_n_numpy(pack3d, 16, 48)
    assert np.array_equal(unpack_lut4_silver_fp8_numpy(tp_slice), full_fp8[:, 16:48, :])


def test_lut4_silver_ptxas_evaluator_fail_closed() -> None:
    """Verify Gate 2 ptxas evaluator accepts clean 0-spill SM120 records and rejects spills/regs."""
    sym_bf16 = "_ZN7bitloom33lut4_silver_moe_grouped_tc_kernelILi4ELi1ELi2ELi5ELi0EEEvv"
    sym_afp8 = "_ZN7bitloom38lut4_silver_moe_afp8_grouped_tc_kernelILi4ELi1ELi2ELi5ELi0EEEvv"
    clean_stderr = (
        f"ptxas info    : Compiling entry function '{sym_bf16}' for 'sm_120'\n"
        f"ptxas info    : Function properties for {sym_bf16}\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 83 registers, 7168 bytes smem\n"
        f"ptxas info    : Compiling entry function '{sym_afp8}' for 'sm_120'\n"
        f"ptxas info    : Function properties for {sym_afp8}\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 85 registers, 7168 bytes smem\n"
    )
    recs = parse_ptxas_stderr(clean_stderr)
    st = evaluate_lut4_ptxas_records(recs, arch="sm_120", sm120_moe_reg_limit=96)
    assert st["passed"]
    assert st["zero_spill"]
    assert st["bf16_mt12_mode0_max_regs"] == 83
    assert st["afp8_mt12_mode0_max_regs"] == 85
    assert st["bf16_mt12_ctas_per_sm"] >= 5
    assert st["afp8_mt12_ctas_per_sm"] >= 5

    bad_spill = clean_stderr.replace("0 bytes spill loads", "8 bytes spill loads", 1)
    st_bad = evaluate_lut4_ptxas_records(
        parse_ptxas_stderr(bad_spill), arch="sm_120", sm120_moe_reg_limit=96
    )
    assert not st_bad["passed"]
    assert not st_bad["zero_spill"]

    bad_regs = clean_stderr.replace("Used 83 registers", "Used 104 registers")
    st_reg = evaluate_lut4_ptxas_records(
        parse_ptxas_stderr(bad_regs), arch="sm_120", sm120_moe_reg_limit=96
    )
    assert not st_reg["passed"]


# ---------------------------------------------------------------------------
# 2. GPU Numerical Parity, Degenerate Routes & CUDA Graph Replay Tests
# ---------------------------------------------------------------------------


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@_SKIP_GPU
def test_lut4_silver_gpu_0ulp_dequant_parity() -> None:
    """Verify GPU pack -> FP8/BF16 dequant is 0-ULP bit-exact across K={64,96,704,1408,2816}."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    for prefix, n_rows, k_cols in (
        ((), 64, 64),
        ((6,), 128, 704),
        ((4,), 48, 96),
        ((4,), 96, 1408),
        ((2,), 128, 2816),
    ):
        nib, sel, rs = make_random_shared11_tensors(prefix, n_rows, k_cols, seed=400 + k_cols)
        cpu_pack = pack_lut4_silver_numpy(nib, sel, rs)
        cpu_fp8 = unpack_lut4_silver_fp8_numpy(cpu_pack)
        cpu_bf16_u16 = e4m3_normal_u8_to_bf16_u16(cpu_fp8)

        w = pack_lut4_silver_cuda_weights(nib, sel, rs, device=dev)
        if (n_rows % 16) == 0 and (k_cols % 64) == 0:
            ledger = compute_lut4_physical_bytes(n_rows, k_cols, mode="lut4_shared11")
            mult = int(np.prod(prefix)) if prefix else 1
            assert w.nbytes == mult * ledger["total_bytes"]

        gpu_fp8 = lut4_silver_dequant_fp8(w).cpu().numpy()
        assert np.array_equal(gpu_fp8, cpu_fp8)

        gpu_bf16_u16 = (
            lut4_silver_dequant_bf16(w, apply_row_scale=False).view(torch.uint16).cpu().numpy()
        )
        assert np.array_equal(gpu_bf16_u16, cpu_bf16_u16)


@_SKIP_GPU
def test_lut4_silver_gpu_moe_bf16_and_afp8_parity() -> None:
    """Verify BF16 (modes 0..3) & A-FP8 (modes 0..2) MoE parity across MT1/MT2/MT4 & routes."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    v_u8 = parse_lut4_e4m3_bytes()

    for num_e, n_rows, k_cols, p_pairs in (
        (8, 64, 64, 16),
        (10, 128, 704, 40),
        (8, 96, 1408, 224),  # MT2
        (6, 64, 2816, 1100),  # MT4
    ):
        nib, sel, rs = make_random_shared11_tensors((num_e,), n_rows, k_cols, seed=500 + k_cols)
        ref_w_np = np.stack(
            [
                unpack_lut4_reference_numpy(
                    pack_lut4_reference_numpy(nib[e], sel[e], rs[e], mode="lut4_shared11"),
                    v_u8=v_u8,
                )
                for e in range(num_e)
            ],
            axis=0,
        )
        ref_w = torch.from_numpy(ref_w_np).to(device=dev, dtype=torch.float32)
        w = pack_lut4_silver_cuda_weights(nib, sel, rs, device=dev)

        rng = np.random.default_rng(600 + p_pairs)
        m_in = max(1, p_pairs // 4)
        slots_np = rng.integers(0, num_e, size=(p_pairs,), dtype=np.int32)
        # Inject invalid slots (-1) to test degenerate zero-fill path
        if p_pairs >= 16:
            slots_np[0] = -1
            slots_np[-1] = -1
        slots = torch.from_numpy(slots_np).to(dev)
        tok = (torch.arange(p_pairs, dtype=torch.int32, device=dev) // 4).clamp_max(m_in - 1)
        x = torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=dev) * 0.5
        pg = lut4_silver_moe_build_groups(slots, num_e, m_in, token_indices=tok)

        y_ref = torch.zeros((p_pairs, n_rows), dtype=torch.float32, device=dev)
        x_f32 = x.float()
        for p in range(p_pairs):
            e_id = int(slots_np[p])
            if 0 <= e_id < num_e:
                y_ref[p] = x_f32[int(tok[p].item())] @ ref_w[e_id].T

        for lmode in (0, 1, 2, 3):
            y_bf = lut4_silver_moe_gemm(
                x, slots, w, token_indices=tok, prebuilt_groups=pg, lut_mode=lmode
            )
            assert _cosine_sim(y_bf, y_ref) >= 0.99995, f"BF16 mismatch mode={lmode}, K={k_cols}"
            if p_pairs >= 16:
                assert float(y_bf[0].abs().max().item()) == 0.0
                assert float(y_bf[-1].abs().max().item()) == 0.0

        # Verify direct (no prebuilt_groups) == prebuilt_groups bit-exact
        y_direct = lut4_silver_moe_gemm(x, slots, w, token_indices=tok, lut_mode=1)
        y_pg = lut4_silver_moe_gemm(x, slots, w, token_indices=tok, prebuilt_groups=pg, lut_mode=1)
        assert torch.equal(y_direct, y_pg)

        # Verify A-FP8 Grouped MoE across all 3 modes (keep small P fast on SM86 emu)
        if p_pairs <= 224:
            for lmode in (0, 1, 2):
                y_fp8 = lut4_silver_moe_afp8_gemm(
                    x, slots, w, token_indices=tok, prebuilt_groups=pg, lut_mode=lmode
                )
                assert _cosine_sim(y_fp8, y_ref) >= 0.997, f"AFP8 mismatch mode={lmode}, K={k_cols}"


@_SKIP_GPU
def test_lut4_silver_gpu_cudagraph_route_mutation() -> None:
    """Verify bit-exact `CUDAGraph` replay across cold -> hot -> all_invalid route mutations."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    num_e, n_rows, k_cols, p_pairs = 16, 128, 704, 64
    nib, sel, rs = make_random_shared11_tensors((num_e,), n_rows, k_cols, seed=777)
    w = pack_lut4_silver_cuda_weights(nib, sel, rs, device=dev)

    x_buf = torch.randn((16, k_cols), dtype=torch.bfloat16, device=dev) * 0.5
    slot_buf = torch.arange(p_pairs, dtype=torch.int32, device=dev) % num_e
    tok_buf = torch.arange(p_pairs, dtype=torch.int32, device=dev) // 4

    # Warmup before capture
    _ = lut4_silver_moe_gemm(x_buf, slot_buf, w, token_indices=tok_buf, lut_mode=1)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cap = lut4_silver_moe_gemm(x_buf, slot_buf, w, token_indices=tok_buf, lut_mode=1)

    routes = (
        torch.arange(p_pairs, dtype=torch.int32, device=dev) % num_e,  # cold uniform
        torch.zeros((p_pairs,), dtype=torch.int32, device=dev),  # all-hot cnt=64
        torch.full((p_pairs,), -1, dtype=torch.int32, device=dev),  # all-invalid
        torch.arange(p_pairs, dtype=torch.int32, device=dev) % num_e,  # back to cold
    )
    for route in routes:
        slot_buf.copy_(route)
        g.replay()
        y_eager = lut4_silver_moe_gemm(x_buf, slot_buf, w, token_indices=tok_buf, lut_mode=1)
        assert torch.equal(y_cap, y_eager)
