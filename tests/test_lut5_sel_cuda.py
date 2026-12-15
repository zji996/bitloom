"""Unit, codec, GPU parity, degenerate route, and CUDA Graph tests for Selectable E4M3 LUT5.

Pure-Python/NumPy codec, EP/TP slicing, `K=704` zero-padding, `ptxas` parser, and Open-Core-guarded
source layout checks run in the CPU-only `.venv` gate (`./scripts/verify.sh`).
Full GPU 0-ULP dequantization, Dense BF16 & A-FP8 GEMM parity, Grouped MoE parity (uniform, Zipf,
and degenerate routes), and `torch.cuda.CUDAGraph` route-mutated bit-exact replay execute whenever
PyTorch + an SM>=80 CUDA GPU are available.
"""

from __future__ import annotations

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

from bench_lut5_sel_gate1 import (  # noqa: E402
    LUT5_E4M3_HEX as GATE1_LUT5_HEX,
)
from bench_lut5_sel_gate1 import (  # noqa: E402
    compute_tensor_physical_bytes,
    decode_e4m3fn_u8_to_f32,
    e4m3_normal_u8_to_bf16_u16,
)
from bench_lut5_sel_gate2_cuda import (  # noqa: E402
    evaluate_lut5_ptxas_records,
    parse_ptxas_stderr,
)
from bitloom_kernels.lut5_sel import (  # noqa: E402
    LUT5_E4M3_HEX,
    LUT5_SEL_EXTENSION_SPEC,
    csrc_lut5_sel_dir,
    lut5_sel_afp8_gemm,
    lut5_sel_dequant_bf16,
    lut5_sel_dequant_fp8,
    lut5_sel_gemm,
    lut5_sel_moe_build_groups,
    lut5_sel_moe_gemm,
    pack_lut5_sel_moe_weights,
    pack_lut5_sel_numpy,
    pack_lut5_sel_weight,
    parse_lut5_e4m3_bytes,
    slice_lut5_sel_experts_numpy,
    slice_lut5_sel_n_numpy,
    unpack_lut5_sel_f32_numpy,
    unpack_lut5_sel_fp8_numpy,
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
# 1. Pure-Python / NumPy CPU Tests (Open-Core Safe, Always Run in verify.sh)
# ---------------------------------------------------------------------------


def test_lut5_sel_csrc_layout_and_contracts() -> None:
    """Verify standalone `lut5_sel` CUDA source files exist and stay modular (<900 lines)."""
    src_dir = csrc_lut5_sel_dir()
    if not src_dir.is_dir():
        pytest.skip("packages/kernels/csrc/lut5_sel absent in Open-Core export")

    for fname in LUT5_SEL_EXTENSION_SPEC.required_files:
        fpath = src_dir / fname
        assert fpath.is_file(), f"Missing required source file: {fname}"
        line_count = len(fpath.read_text(encoding="utf-8").splitlines())
        assert line_count < 900, f"{fname} has {line_count} lines (limit < 900)"

    prim_txt = (src_dir / "_lut5_sel_primitives.cuh").read_text(encoding="utf-8")
    assert "kLut5E4M3Const[16]" in prim_txt
    assert "lop3.b32" in prim_txt
    assert "prmt.b32" in prim_txt
    assert "lut5_mma_m16n8k32_e4m3_emu" in prim_txt

    moe_txt = (src_dir / "lut5_sel_moe_kernels.cuh").read_text(encoding="utf-8")
    moe_code_only = "\n".join(
        line for line in moe_txt.splitlines() if not line.lstrip().startswith("//")
    )
    assert "lut5_sel_moe_grouped_tc_kernel" in moe_code_only
    assert "input_scale" not in moe_code_only

    bind_txt = (src_dir / "bindings.cpp").read_text(encoding="utf-8")
    for op in LUT5_SEL_EXTENSION_SPEC.op_names:
        assert op in bind_txt


def test_lut5_sel_codebook_and_cpu_preswizzle_codec_exactness() -> None:
    """Verify exact codebook match with Gate 1, 0-ULP FP8/BF16 round-trip, and 0 K=704 pad."""
    assert bytes.fromhex(LUT5_E4M3_HEX) == bytes.fromhex(GATE1_LUT5_HEX)
    v_u8 = parse_lut5_e4m3_bytes()
    assert v_u8.shape == (16, 16)

    for g, (n_rows, k_cols) in (
        (32, (64, 128)),
        (64, (2816, 704)),
        (32, (48, 96)),
        (64, (32, 704)),
    ):
        rng = np.random.default_rng(1000 + g + k_cols)
        num_g = (k_cols + g - 1) // g
        mag = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(n_rows, k_cols), dtype=np.uint8)
        sel = rng.integers(0, 16, size=(n_rows, num_g), dtype=np.uint8)
        rs = rng.uniform(0.01, 0.25, size=(n_rows,)).astype(np.float32)

        pack = pack_lut5_sel_numpy(mag, sgn, sel, rs, group_size=g)
        u_exp = np.repeat(sel, g, axis=1)[:, :k_cols]
        ref_fp8 = v_u8[u_exp, mag] | (sgn << np.uint8(7))
        assert np.array_equal(unpack_lut5_sel_fp8_numpy(pack), ref_fp8)

        ref_f32 = decode_e4m3fn_u8_to_f32(ref_fp8) * rs[:, None]
        assert np.array_equal(unpack_lut5_sel_f32_numpy(pack, apply_row_scale=True), ref_f32)

        # Verify ZERO padding bytes for K = 704 (11 x 64) and all K % 64 == 0, N % 16 == 0!
        if (k_cols % 64) == 0 and (n_rows % 16) == 0:
            ledger = compute_tensor_physical_bytes(
                n_rows,
                k_cols,
                variant="lut5_sel",
                group_size=g,
                has_input_scale=False,
            )
            assert pack.nbytes == ledger["total_bytes"]


def test_lut5_sel_zero_unpack_ep_and_tp_slicing() -> None:
    """Verify row-block TP slicing and expert EP slicing without unpacking."""
    rng = np.random.default_rng(77)
    num_e, n_rows, k_cols, g = 8, 64, 704, 64
    mag = rng.integers(0, 16, size=(num_e, n_rows, k_cols), dtype=np.uint8)
    sgn = rng.integers(0, 2, size=(num_e, n_rows, k_cols), dtype=np.uint8)
    sel = rng.integers(0, 16, size=(num_e, n_rows, k_cols // g), dtype=np.uint8)
    rs = rng.uniform(0.01, 0.2, size=(num_e, n_rows)).astype(np.float32)

    pack3d = pack_lut5_sel_numpy(mag, sgn, sel, rs, group_size=g)
    full_fp8 = unpack_lut5_sel_fp8_numpy(pack3d)

    ep_slice = slice_lut5_sel_experts_numpy(pack3d, 2, 6)
    assert np.array_equal(unpack_lut5_sel_fp8_numpy(ep_slice), full_fp8[2:6])

    tp_slice = slice_lut5_sel_n_numpy(pack3d, 16, 48)
    assert np.array_equal(unpack_lut5_sel_fp8_numpy(tp_slice), full_fp8[:, 16:48, :])


def test_lut5_ptxas_parser_fail_closed() -> None:
    """Verify Gate 2 ptxas evaluator passes clean records and fails closed on spills/regs."""
    sym = "_ZN7bitloom30lut5_sel_moe_grouped_tc_kernelILi4ELi1ELi64ELi2ELi5ELb1EEEvv"
    clean_stderr = (
        f"ptxas info    : Compiling entry function '{sym}' for 'sm_120'\n"
        f"ptxas info    : Function properties for {sym}\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 91 registers, 256 bytes smem\n"
    )
    recs = parse_ptxas_stderr(clean_stderr)
    st = evaluate_lut5_ptxas_records(recs, arch="sm_120", sm120_moe_reg_limit=104)
    assert st["passed"]
    assert st["zero_spill"]
    assert st["moe_mt12_max_regs"] == 91
    assert st["moe_mt12_ctas_per_sm"] >= 5

    bad_stderr = clean_stderr.replace("0 bytes spill stores", "16 bytes spill stores")
    st_bad = evaluate_lut5_ptxas_records(
        parse_ptxas_stderr(bad_stderr), arch="sm_120", sm120_moe_reg_limit=104
    )
    assert not st_bad["passed"]
    assert not st_bad["zero_spill"]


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
def test_lut5_sel_gpu_0ulp_dequant_parity() -> None:
    """Verify GPU pack -> dequant FP8 and BF16 are bit-exact (0-ULP) vs Gate 1 reference."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    v_u8 = parse_lut5_e4m3_bytes()

    for g, (n_rows, k_cols) in (
        (32, (256, 256)),
        (64, (2816, 704)),
        (32, (80, 96)),
        (32, (512, 2560)),
    ):
        rng = np.random.default_rng(500 + g + k_cols)
        num_g = (k_cols + g - 1) // g
        mag = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(n_rows, k_cols), dtype=np.uint8)
        sel = rng.integers(0, 16, size=(n_rows, num_g), dtype=np.uint8)
        rs = rng.uniform(0.01, 0.2, size=(n_rows,)).astype(np.float32)

        u_exp = np.repeat(sel, g, axis=1)[:, :k_cols]
        ref_fp8 = v_u8[u_exp, mag] | (sgn << np.uint8(7))
        ref_bf16_u16 = e4m3_normal_u8_to_bf16_u16(ref_fp8)

        w = pack_lut5_sel_weight(mag, sgn, sel, rs, group_size=g, device=dev)
        assert np.array_equal(lut5_sel_dequant_fp8(w).cpu().numpy(), ref_fp8)
        bf_u16 = lut5_sel_dequant_bf16(w, apply_row_scale=False).view(torch.uint16).cpu().numpy()
        assert np.array_equal(bf_u16, ref_bf16_u16)


@_SKIP_GPU
def test_lut5_sel_gpu_dense_gemm_bf16_and_afp8_parity() -> None:
    """Verify Dense BF16 & A-FP8 GEMM parity across M={1..256} and Qwen3.5/Gemma4 shapes."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    shapes = (
        (256, 704, 64),
        (256, 2560, 32),
        (256, 2816, 32),
        (256, 4096, 32),
        (128, 9216, 32),
        (80, 96, 32),
    )
    m_list = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256)

    for s_idx, (n_rows, k_cols, g) in enumerate(shapes):
        rng = np.random.default_rng(600 + s_idx)
        num_g = (k_cols + g - 1) // g
        mag = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(n_rows, k_cols), dtype=np.uint8)
        sel = rng.integers(0, 16, size=(n_rows, num_g), dtype=np.uint8)
        rs = rng.uniform(0.01, 0.2, size=(n_rows,)).astype(np.float32)

        w = pack_lut5_sel_weight(mag, sgn, sel, rs, group_size=g, device=dev)
        w_f32 = lut5_sel_dequant_bf16(w, apply_row_scale=False).float() * w.row_scale[:, None]

        for m_val in m_list:
            x = torch.randn((m_val, k_cols), dtype=torch.bfloat16, device=dev) * 0.5
            y_ref = F.linear(x.float(), w_f32).to(torch.bfloat16)
            for lm in (0, 1):
                y_gpu = lut5_sel_gemm(x, w, lut_mode=lm)
                assert y_gpu.shape == (m_val, n_rows)
                assert _cosine_sim(y_gpu, y_ref) >= 0.9999, (
                    f"BF16 parity failed shape={(n_rows, k_cols)} g={g} M={m_val} lm={lm}"
                )
            if m_val in (32, 48, 64, 128, 256):
                y_fp8 = lut5_sel_afp8_gemm(x, w)
                assert y_fp8.shape == (m_val, n_rows)
                assert _cosine_sim(y_fp8, y_ref) >= 0.997, (
                    f"AFP8 parity failed shape={(n_rows, k_cols)} g={g} M={m_val}"
                )


@_SKIP_GPU
def test_lut5_sel_gpu_moe_parity_and_degenerate_routes() -> None:
    """Verify Grouped MoE parity across P={1..1024}, uniform/Zipf/degenerate routes, W13 & W2."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(777)

    for shape_tag, num_e, n_rows, k_cols in (
        ("W2_K704", 16, 256, 704),
        ("W13_K2816", 16, 128, 2816),
    ):
        rng = np.random.default_rng(800 + k_cols)
        mag = rng.integers(0, 16, size=(num_e, n_rows, k_cols), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(num_e, n_rows, k_cols), dtype=np.uint8)
        sel = rng.integers(0, 16, size=(num_e, n_rows, k_cols // 64), dtype=np.uint8)
        rs = rng.uniform(0.01, 0.2, size=(num_e, n_rows)).astype(np.float32)

        mw = pack_lut5_sel_moe_weights(mag, sgn, sel, rs, group_size=64, device=dev)
        w_f32 = lut5_sel_dequant_bf16(mw, apply_row_scale=False).float() * mw.row_scales.unsqueeze(
            -1
        )

        def _ref_moe(
            x_t: torch.Tensor,
            slots_t: torch.Tensor,
            toks_t: torch.Tensor,
            *,
            n_out: int = n_rows,
            e_cnt: int = num_e,
            w_ref: torch.Tensor = w_f32,
        ) -> torch.Tensor:
            p_n = int(slots_t.numel())
            out = torch.zeros((p_n, n_out), dtype=torch.float32, device=dev)
            slots_cpu = slots_t.cpu().tolist()
            toks_cpu = toks_t.cpu().tolist()
            for p_i, (s_i, t_i) in enumerate(zip(slots_cpu, toks_cpu, strict=True)):
                if 0 <= s_i < e_cnt and 0 <= t_i < int(x_t.shape[0]):
                    out[p_i] = x_t[t_i].float() @ w_ref[s_i].T
            return out.to(torch.bfloat16)

        for p_val in (1, 8, 24, 96, 192, 384, 768, 1024):
            m_in = max(1, p_val // 4)
            x = torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=dev) * 0.5
            tok = (torch.arange(p_val, dtype=torch.int32, device=dev) // 4).clamp_max(m_in - 1)

            # Uniform + Zipf skewed
            ranks = np.arange(1, num_e + 1, dtype=np.float64)
            probs = 1.0 / (ranks**1.15)
            probs /= probs.sum()
            routes = [
                (
                    "unif",
                    torch.from_numpy(rng.integers(0, num_e, size=(p_val,), dtype=np.int32)).to(dev),
                ),
                (
                    "zipf",
                    torch.from_numpy(rng.choice(num_e, size=(p_val,), p=probs).astype(np.int32)).to(
                        dev
                    ),
                ),
            ]
            if p_val in (24, 192):
                all_one = torch.full((p_val,), 3, dtype=torch.int32, device=dev)
                all_inv = torch.full((p_val,), -1, dtype=torch.int32, device=dev)
                mixed = all_one.clone()
                mixed[::3] = -1
                routes.extend(
                    [("all_one", all_one), ("all_invalid", all_inv), ("mixed_invalid_hot", mixed)]
                )

            for r_name, slots in routes:
                y_ref = _ref_moe(x, slots, tok)
                # Direct (no prebuilt)
                y_dir = lut5_sel_moe_gemm(x, slots, mw, token_indices=tok)
                assert _cosine_sim(y_dir, y_ref) >= 0.9999, f"{shape_tag} P={p_val} {r_name} direct"

                # With 5-tensor prebuilt groups
                pg = lut5_sel_moe_build_groups(slots, num_e, m_in, token_indices=tok)
                y_pre = lut5_sel_moe_gemm(x, slots, mw, token_indices=tok, prebuilt_groups=pg)
                assert torch.equal(y_pre, y_dir), f"{shape_tag} P={p_val} {r_name} prebuilt!=direct"


@_SKIP_GPU
def test_lut5_sel_gpu_moe_cudagraph_route_mutated_replay() -> None:
    """Verify bit-exact CUDA Graph replay across cold -> hot(cnt=64) -> all-invalid -> cold."""
    import torch  # noqa: PLC0415

    dev = torch.device("cuda:0")
    torch.manual_seed(999)
    num_e, p_val, m_in = 16, 192, 24

    for n_rows, k_cols in ((128, 2816), (256, 704)):
        rng = np.random.default_rng(900 + k_cols)
        mw = pack_lut5_sel_moe_weights(
            rng.integers(0, 16, size=(num_e, n_rows, k_cols), dtype=np.uint8),
            rng.integers(0, 2, size=(num_e, n_rows, k_cols), dtype=np.uint8),
            rng.integers(0, 16, size=(num_e, n_rows, k_cols // 64), dtype=np.uint8),
            rng.uniform(0.01, 0.2, size=(num_e, n_rows)).astype(np.float32),
            group_size=64,
            device=dev,
        )

        x_buf = torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=dev) * 0.5
        slots_buf = torch.arange(p_val, dtype=torch.int32, device=dev) % num_e
        tok_buf = (torch.arange(p_val, dtype=torch.int32, device=dev) // 8).clamp_max(m_in - 1)

        # Warmup eager before graph capture
        _ = lut5_sel_moe_gemm(x_buf, slots_buf, mw, token_indices=tok_buf)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            pg = lut5_sel_moe_build_groups(slots_buf, num_e, m_in, token_indices=tok_buf)
            y_graph = lut5_sel_moe_gemm(
                x_buf, slots_buf, mw, token_indices=tok_buf, prebuilt_groups=pg
            )
        torch.cuda.synchronize()

        # Sequence of mutated routing states: cold -> hot(cnt=64) -> all-invalid -> cold
        hot_slots = torch.full((p_val,), 5, dtype=torch.int32, device=dev)
        hot_slots[:64] = 2
        hot_slots[64:128] = 7
        hot_slots[128:160] = -1
        all_inv_slots = torch.full((p_val,), -1, dtype=torch.int32, device=dev)
        cold_slots = torch.arange(p_val, dtype=torch.int32, device=dev) % num_e

        for stage_name, new_slots in (
            ("cold_init", cold_slots),
            ("hot_cnt64", hot_slots),
            ("all_invalid", all_inv_slots),
            ("cold_return", cold_slots),
        ):
            slots_buf.copy_(new_slots)
            g.replay()
            torch.cuda.synchronize()
            y_eager = lut5_sel_moe_gemm(x_buf, slots_buf, mw, token_indices=tok_buf)
            assert torch.equal(y_graph, y_eager), (
                f"CUDA Graph mismatch at {stage_name} for ({n_rows}, {k_cols})"
            )
