"""Unit & GPU parity tests for W074: Grouped A-FP8 pre-quantization, w2 single-warp, and Split-K."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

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
# Pure-CPU tests (run under `uv run --no-sync pytest tests/test_afp8*.py`)
# ---------------------------------------------------------------------------


def _choose_split_k_model(
    grid_m: int, grid_n: int, num_kb: int, m_tok: int, n_out: int, sm_count: int
) -> int:
    """Reference mirror of `choose_split_k` in `afp8_prefill_cuda.cu`."""
    base_ctas = grid_m * grid_n
    target_ctas = sm_count * 2
    min_kb_per_split = 3
    sk = 1
    if num_kb >= 8 * min_kb_per_split and base_ctas * 4 <= target_ctas:
        sk = 8
    elif num_kb >= 4 * min_kb_per_split and base_ctas * 2 <= target_ctas:
        sk = 4
    elif num_kb >= 2 * min_kb_per_split and base_ctas <= target_ctas:
        sk = 2
    if sk > 1:
        max_ws_bytes = 12 * 1024 * 1024
        per_split_bytes = m_tok * n_out * 4
        while sk > 1 and sk * per_split_bytes > max_ws_bytes:
            sk >>= 1
    return sk


def test_afp8_zero_top_level_torch_import() -> None:
    import bitloom_kernels.afp8  # noqa: F401

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def test_choose_split_k_cost_model_invariants_cpu() -> None:
    """Verify balanced >=3 kb/split and unified <=12 MiB workspace cap across SM86/SM89/SM120."""
    max_ws_bytes = 12 * 1024 * 1024

    # Gemma 4 Dense N=2816, K=2816 (num_kb=11) on RTX 5090 (170 SM) & RTX 3080 (68 SM):
    # Previously M=256..768 hit S=8/4 (22-33 MiB workspace, 1.4-2.75 kb/split).
    for sm_count in (68, 128, 170):
        for m_tok, bm in (
            (48, 64),
            (128, 128),
            (256, 256),
            (512, 256),
            (768, 256),
            (1024, 256),
        ):
            grid_m = (m_tok + bm - 1) // bm
            grid_n = (2816 + 63) // 64
            sk = _choose_split_k_model(grid_m, grid_n, 11, m_tok, 2816, sm_count)
            ws_bytes = 0 if sk == 1 else sk * m_tok * 2816 * 4
            assert ws_bytes <= max_ws_bytes, (
                f"Workspace exceeded 12 MiB for sm={sm_count}, M={m_tok}: {ws_bytes}"
            )
            if sk > 1:
                assert 11 // sk >= 3, f"Imbalanced split-k={sk} for num_kb=11"

        # M=768 must never spill into S=4 (33 MiB) or S=2 (16.5 MiB)
        assert _choose_split_k_model(3, 44, 11, 768, 2816, sm_count) == 1
        # M=256 must never spill into S=8 (22 MiB)
        assert _choose_split_k_model(1, 44, 11, 256, 2816, sm_count) == 2

    # Large-K (K=8192, num_kb=32) at small M=48 on 170-SM still activates S=8 (4 kb/split)
    assert _choose_split_k_model(1, 44, 32, 48, 2816, 170) == 8
    # Large-K (K=4096, num_kb=16) at M=128 on 170-SM activates S=4 (4 kb/split, 8 MiB <= 12 MiB)
    assert _choose_split_k_model(1, 64, 16, 128, 4096, 170) == 4
    # Large-K (K=4096, num_kb=16) at M=256 on 170-SM caps to S=2 (8 MiB <= 12 MiB)
    assert _choose_split_k_model(1, 64, 16, 256, 4096, 170) == 2
    # Small-K (K=1024, num_kb=4) never splits into <3 kb/split
    assert _choose_split_k_model(1, 8, 4, 48, 512, 170) == 1


def test_afp8_cuda_source_contracts_cpu() -> None:
    """Static source-level contract checks for W074 kernel structures."""
    csrc_dir = _REPO_ROOT / "packages" / "kernels" / "csrc" / "afp8_prefill"
    if not (csrc_dir / "afp8_prefill_kernels.cuh").exists():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")
    kernels_cuh = "\n".join(p.read_text(encoding="utf-8") for p in sorted(csrc_dir.glob("*.cuh")))
    cuda_cu = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted([*csrc_dir.glob("*.cu"), csrc_dir / "_afp8_cuda_common.cuh"])
    )

    # 1. Pre-quantizer kernel exists and grouped MMA kernel no longer calls quant64
    assert "afp8_moe_quantize_routed_act_kernel" in kernels_cuh
    grouped_start = kernels_cuh.index("afp8_esc6_moe_grouped_kernel(")
    assert "afp8_quant64_bf16_to_e4m3x4" not in kernels_cuh[grouped_start:]

    # 2. w2 single-warp no-reduction dispatch (<1, 4, 28, ..., true, 1/2/4>) exists
    assert "afp8_esc6_moe_grouped_kernel<1, 4, 28, 4, true, 1>" in cuda_cu
    assert "afp8_esc6_moe_grouped_kernel<1, 4, 28, 3, true, 2>" in cuda_cu
    assert "afp8_esc6_moe_grouped_kernel<1, 4, 28, 3, true, 4>" in cuda_cu

    # 3. Dense Split-K unified 12 MiB cap & min K-blocks/split + single-pass quantizer
    assert "kMinKbPerSplit = 3" in cuda_cu
    assert "kMaxSplitKWorkspaceBytes = 12LL * 1024 * 1024" in cuda_cu
    assert "afp8_quantize_act_per_token_kernel<1>" in cuda_cu
    assert "afp8_quantize_act_per_token_kernel<2>" in cuda_cu


# ---------------------------------------------------------------------------
# GPU tests (SM86 RTX 3080 via CUDA_VISIBLE_DEVICES=1, or SM89/SM120)
# ---------------------------------------------------------------------------


def _cosine_sim(a, b) -> float:
    import torch

    return float(
        torch.nn.functional.cosine_similarity(
            a.reshape(-1).float().unsqueeze(0),
            b.reshape(-1).float().unsqueeze(0),
            dim=-1,
        ).item()
    )


def _reference_per_token_fp8_linear(x_bf16, w_deq_f32, input_scale=None):
    """Exact software oracle for Dense per-token FP8 quantization + FP32 accumulation."""
    import torch

    x_f32 = x_bf16.float()
    if input_scale is not None:
        x_f32 = x_f32 * input_scale.float().unsqueeze(0)
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 448.0, torch.ones_like(amax))
    inv_scale = torch.where(amax > 1e-12, 448.0 / amax, torch.zeros_like(amax))
    x_q = (x_f32 * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return (x_q @ w_deq_f32.T).to(torch.bfloat16)


def _reference_grouped_moe_interleaved_quant64(
    x_bf16,
    slot_ids,
    w_deq_f32,  # [E_b, N, K]
    input_scale=None,  # [E_b, K] bf16 or None
    token_indices=None,
    top_k: int = 1,
):
    """Exact software oracle replicating interleaved 4-lane quant64 semantics."""
    import torch

    p_len = slot_ids.shape[0]
    m_in, k_dim = x_bf16.shape
    e_b, n_out, _ = w_deq_f32.shape
    y_ref = torch.zeros((p_len, n_out), dtype=torch.bfloat16, device=x_bf16.device)

    k_u4 = k_dim // 8
    num_kb = (k_dim + 255) // 256
    # Precompute interleaved K element index masks for each (kb, qgrp)
    qgrp_indices: list[torch.Tensor] = []
    for kb in range(num_kb):
        for half_off in (0, 16):
            if kb * 32 + half_off >= k_u4:
                continue
            for pair_off in (0, 2):
                cols: list[int] = []
                for t in range(4):
                    xb = kb * 32 + half_off + t * 4 + pair_off
                    if xb < k_u4:
                        cols.extend(range(xb * 8, (xb + 2) * 8))
                if cols:
                    qgrp_indices.append(torch.tensor(cols, dtype=torch.long, device=x_bf16.device))

    slots_cpu = slot_ids.tolist()
    toks_cpu = (
        token_indices.tolist() if token_indices is not None else [p // top_k for p in range(p_len)]
    )

    for e in range(e_b):
        pair_list = [
            (p, tok)
            for p, (sl, tok) in enumerate(zip(slots_cpu, toks_cpu, strict=True))
            if sl == e and 0 <= tok < m_in
        ]
        if not pair_list:
            continue
        p_idx = torch.tensor([pt[0] for pt in pair_list], dtype=torch.long, device=x_bf16.device)
        t_idx = torch.tensor([pt[1] for pt in pair_list], dtype=torch.long, device=x_bf16.device)
        x_sel = x_bf16[t_idx]  # [cnt, K] bf16
        if input_scale is not None:
            # Matches afp8_mul_bf16x8_rn (__hmul2_rn BF16 round-to-nearest)
            x_sel = (x_sel * input_scale[e].unsqueeze(0)).to(torch.bfloat16)

        x_f32 = x_sel.float()
        x_q_all = torch.zeros_like(x_f32)
        for idx_t in qgrp_indices:
            sub = x_f32[:, idx_t]
            amax = sub.abs().amax(dim=-1, keepdim=True)
            nz = (amax > 1e-12) & torch.isfinite(amax)
            sc = torch.where(nz, amax * (1.0 / 448.0), torch.zeros_like(amax))
            inv_s = torch.where(nz, 448.0 / amax, torch.zeros_like(amax))
            q_fp8 = (sub * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            x_q_all[:, idx_t] = q_fp8 * sc

        y_e = (x_q_all @ w_deq_f32[e].T).to(torch.bfloat16)
        y_ref[p_idx] = y_e

    return y_ref


def _make_packed_esc6_moe(e_b: int, n_out: int, k_in: int, *, er: float = 0.18, seed: int = 123):
    import torch
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu, unpack_escape_int6_from_gpu

    gen = torch.Generator(device="cuda").manual_seed(seed)
    valid_vals = torch.tensor(
        sorted(set(range(-7, 8)) | set(ESCAPE_INT7_LUT6)),
        dtype=torch.int8,
        device="cuda",
    )
    is_esc = torch.rand((e_b * n_out, k_in), generator=gen, device="cuda") < er
    inner = torch.randint(
        -7, 8, (e_b * n_out, k_in), generator=gen, dtype=torch.int8, device="cuda"
    )
    esc_idx = torch.randint(0, len(valid_vals), (e_b * n_out, k_in), generator=gen, device="cuda")
    q_int = torch.where(is_esc, valid_vals[esc_idx], inner)
    rs = (torch.rand((e_b * n_out,), generator=gen, device="cuda") * 0.03) + 0.005
    packed = pack_escape_int6_for_gpu(q_int, rs, logical_bits=7, k_group=256, escape_value_bits=6)
    num_kb = packed.main_plane.shape[1]
    mp = packed.main_plane.view(e_b, n_out, num_kb, 32).contiguous()
    row_scale = rs.view(e_b, n_out).contiguous()
    in_scale = (
        (torch.rand((e_b, k_in), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5) + 0.75
    ).contiguous()
    w_deq = unpack_escape_int6_from_gpu(packed, dequantize=True).view(e_b, n_out, k_in).contiguous()
    return (
        mp,
        packed.escape_values,
        packed.block_escape_offsets,
        row_scale,
        in_scale,
        w_deq,
    )


@_SKIP_GPU
def test_afp8_grouped_moe_prequant_and_w2_single_warp_parity() -> None:
    """Strict parity against exact interleaved quant64 oracle across w13, w2, TP2 w2, and edges."""
    import torch
    from bitloom_kernels.afp8 import (
        ensure_afp8_prefill_ops_registered,
        escape_int6_esc6_afp8_moe_gemm,
    )

    ensure_afp8_prefill_ops_registered()

    # Covers Gemma 4 w13 (K=2816,N=1408,num_kb=11), w2 (K=704,N=2816,num_kb=3 single-warp),
    # TP2 w2 (K=352,N=2816,num_kb=2 single-warp), small-CTA fallback (kb=3 & kb=2), and high_er.
    shape_specs = [
        ("w13", 16, 1408, 2816, 8, 0.18, (24, 48, 192, 384, 1024)),
        ("w2", 16, 2816, 704, 1, 0.18, (24, 48, 192, 384, 1024)),
        ("tp2_w2", 16, 2816, 352, 1, 0.18, (24, 48, 192, 384, 1024)),
        ("small_cta_kb3", 2, 64, 704, 1, 0.18, (24, 300)),
        ("small_cta_kb2", 2, 64, 352, 1, 0.18, (24, 300)),
        ("high_er", 4, 256, 512, 2, 0.45, (48,)),
    ]

    for tag, e_b, n_out, k_in, top_k, er, p_list in shape_specs:
        mp, esc, bo, rs, isc, w_deq = _make_packed_esc6_moe(
            e_b, n_out, k_in, er=er, seed=1000 + k_in + n_out
        )
        for p_len in p_list:
            m_in = p_len // top_k
            gen = torch.Generator(device="cuda").manual_seed(2000 + p_len + k_in)
            x = torch.randn((m_in, k_in), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5
            slots = torch.randint(0, e_b, (p_len,), generator=gen, dtype=torch.int32, device="cuda")
            # Mask ~12% of slots to -1 to exercise invalid-slot zeroing & partial-warp quantizer
            mask = torch.rand((p_len,), generator=gen, device="cuda") < 0.12
            slots = torch.where(mask, torch.full_like(slots, -1), slots)

            for use_is in (True, False):
                sc_arg = isc if use_is else None
                y_gpu = escape_int6_esc6_afp8_moe_gemm(
                    x, slots, mp, esc, bo, rs, input_scale=sc_arg, top_k=top_k
                )
                # Verify invalid -1 slots are exact zero
                if mask.any():
                    assert float(y_gpu[mask].abs().max().item()) == 0.0

                # Exact software oracle check (skip only P=1024 on giant shapes to keep test fast,
                # still validate P=1024 on w2 & tp2_w2 and against finite/non-zero invariants)
                if p_len <= 384 or tag in ("w2", "tp2_w2"):
                    y_ref = _reference_grouped_moe_interleaved_quant64(
                        x, slots, w_deq, input_scale=sc_arg, top_k=top_k
                    )
                    cos = _cosine_sim(y_gpu, y_ref)
                    diff = (y_gpu.float() - y_ref.float()).abs()
                    rel_l2 = float(diff.norm().item() / (y_ref.float().norm().item() + 1e-8))
                    assert cos > 0.9999, (
                        f"{tag} P={p_len} is={use_is}: cos={cos:.8f}, rel_l2={rel_l2:.6g}"
                    )
                    assert rel_l2 < 1e-2, (
                        f"{tag} P={p_len} is={use_is}: rel_l2={rel_l2:.6g} too high"
                    )
                else:
                    assert torch.isfinite(y_gpu).all()

    # Bit-exact SINQ input_scale fusion check: fused input_scale == pre-multiplied BF16 input
    mp_s, esc_s, bo_s, rs_s, isc_s, _ = _make_packed_esc6_moe(4, 256, 704, seed=555)
    x_s = torch.randn((8, 704), dtype=torch.bfloat16, device="cuda") * 0.5
    slot_s = torch.full((8,), 2, dtype=torch.int32, device="cuda")
    y_fused = escape_int6_esc6_afp8_moe_gemm(
        x_s, slot_s, mp_s, esc_s, bo_s, rs_s, input_scale=isc_s, top_k=1
    )
    x_premul = (x_s * isc_s[2:3]).to(torch.bfloat16)
    y_premul = escape_int6_esc6_afp8_moe_gemm(
        x_premul, slot_s, mp_s, esc_s, bo_s, rs_s, input_scale=None, top_k=1
    )
    assert torch.equal(y_fused, y_premul), "Fused SINQ input_scale must be bit-exact with premul"

    # Edge cases: explicit token_indices + all -1 masked slots
    mp, esc, bo, rs, isc, w_deq = _make_packed_esc6_moe(8, 256, 704, seed=404)
    x = torch.randn((12, 704), dtype=torch.bfloat16, device="cuda") * 0.5
    slots_all_masked = torch.full((24,), -1, dtype=torch.int32, device="cuda")
    y_zero = escape_int6_esc6_afp8_moe_gemm(
        x, slots_all_masked, mp, esc, bo, rs, input_scale=isc, top_k=2
    )
    assert float(y_zero.abs().max().item()) == 0.0

    tok_idx = torch.randint(0, 12, (24,), dtype=torch.int32, device="cuda")
    slots_tok = torch.randint(0, 8, (24,), dtype=torch.int32, device="cuda")
    slots_tok[0] = -1
    slots_tok[23] = -1
    y_tok = escape_int6_esc6_afp8_moe_gemm(
        x, slots_tok, mp, esc, bo, rs, input_scale=isc, token_indices=tok_idx
    )
    y_tok_ref = _reference_grouped_moe_interleaved_quant64(
        x, slots_tok, w_deq, input_scale=isc, token_indices=tok_idx
    )
    assert _cosine_sim(y_tok, y_tok_ref) > 0.99999
    assert float(y_tok[0].abs().max().item()) == 0.0
    assert float(y_tok[23].abs().max().item()) == 0.0


@_SKIP_GPU
def test_afp8_dense_splitk_cost_model_single_pass_quant_and_workspace_cap() -> None:
    """Verify Dense esc6 & bitmap_fp8 parity, K reg-cache paths, and <=12 MiB workspace cap."""
    import torch
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6
    from bitloom_kernels.afp8 import (
        bitmap_fp8_afp8_prefill_gemm,
        ensure_afp8_prefill_ops_registered,
        escape_int6_esc6_afp8_prefill_gemm,
    )
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu, unpack_bitmap_fp8_from_gpu
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu, unpack_escape_int6_from_gpu

    ensure_afp8_prefill_ops_registered()
    gen = torch.Generator(device="cuda").manual_seed(3030)
    valid_vals = torch.tensor(
        sorted(set(range(-7, 8)) | set(ESCAPE_INT7_LUT6)),
        dtype=torch.int8,
        device="cuda",
    )

    # 1. Gemma 4 Dense N=2816, K=2816 (REG_VECS=2 single-pass) across M=24..1024 + workspace cap
    n_out, k_in = 2816, 2816
    is_esc = torch.rand((n_out, k_in), generator=gen, device="cuda") < 0.18
    inner = torch.randint(-7, 8, (n_out, k_in), generator=gen, dtype=torch.int8, device="cuda")
    esc_idx = torch.randint(0, len(valid_vals), (n_out, k_in), generator=gen, device="cuda")
    q_int = torch.where(is_esc, valid_vals[esc_idx], inner)
    rs = (torch.rand((n_out,), generator=gen, device="cuda") * 0.03) + 0.005
    isc = (torch.rand((k_in,), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5) + 0.75
    packed = pack_escape_int6_for_gpu(
        q_int, rs, logical_bits=7, k_group=256, input_scale=isc, escape_value_bits=6
    )
    w_deq = unpack_escape_int6_from_gpu(packed, dequantize=True)

    for m_tok in (24, 48, 128, 256, 512, 768, 1024):
        x = torch.randn((m_tok, k_in), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5
        # Warmup once before peak memory measurement
        _ = escape_int6_esc6_afp8_prefill_gemm(x, packed)
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y_gpu = escape_int6_esc6_afp8_prefill_gemm(x, packed)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_mem

        # Expected non-workspace transient memory: y (2*M*N) + x_fp8 (M*K_pad) + x_scale (4*M)
        non_ws = m_tok * n_out * 2 + m_tok * 2816 + m_tok * 4
        # Workspace must stay strictly <= 12 MiB (plus minor allocator rounding <= 1 MiB)
        assert peak_delta - non_ws <= 13 * 1024 * 1024, (
            f"M={m_tok}: peak_delta={peak_delta / (1024**2):.2f} MiB exceeds 12 MiB ws cap"
        )
        if m_tok >= 768:
            # M=768 and M=1024 must have 0 MiB Split-K workspace
            assert peak_delta - non_ws <= 1 * 1024 * 1024, (
                f"M={m_tok}: expected 0 MiB workspace, got {(peak_delta - non_ws) / (1024**2):.2f}"
            )

        y_ref = _reference_per_token_fp8_linear(x, w_deq, input_scale=isc)
        cos = _cosine_sim(y_gpu, y_ref)
        assert cos > 0.99999, f"Dense esc6 M={m_tok}: cos={cos:.8f}"

    # 2. All Dense activation quantizer branches:
    #    REG_VECS=1 (K=1024, K=1536), REG_VECS=2 (K=4096), REG_VECS=0 (K=4608, non-mult K=300)
    for k_test, k_grp, use_sc in (
        (1024, 256, True),
        (1536, 256, False),
        (4096, 256, True),
        (4608, 256, True),
        (300, 128, True),
    ):
        n_t, m_t = 256, 64
        q_t = torch.randint(-7, 8, (n_t, k_test), generator=gen, dtype=torch.int8, device="cuda")
        rs_t = torch.ones((n_t,), dtype=torch.float32, device="cuda") * 0.02
        sc_t = (
            (
                (torch.rand((k_test,), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5)
                + 0.5
            )
            if use_sc
            else None
        )
        p_t = pack_escape_int6_for_gpu(
            q_t, rs_t, logical_bits=7, k_group=k_grp, input_scale=sc_t, escape_value_bits=6
        )
        w_t = unpack_escape_int6_from_gpu(p_t, dequantize=True)
        x_t = torch.randn((m_t, k_test), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5
        y_t = escape_int6_esc6_afp8_prefill_gemm(x_t, p_t)
        y_t_ref = _reference_per_token_fp8_linear(x_t, w_t, input_scale=sc_t)
        assert _cosine_sim(y_t, y_t_ref) > 0.99999, f"Quantizer branch K={k_test} failed"

    # 3. bitmap_fp8 Dense path (shares choose_split_k & single-pass quantizer)
    w_bf = torch.randn((512, 2816), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.02
    bm_packed = pack_bitmap_fp8_for_gpu(w_bf, k_group=256, per_row_dict=True)
    bm_deq = unpack_bitmap_fp8_from_gpu(bm_packed, dequantize=True, out_dtype=torch.float32)
    for m_tok in (48, 256, 512, 768):
        x_bm = torch.randn((m_tok, 2816), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.5
        y_bm = bitmap_fp8_afp8_prefill_gemm(x_bm, bm_packed)
        y_bm_ref = _reference_per_token_fp8_linear(x_bm, bm_deq)
        assert _cosine_sim(y_bm, y_bm_ref) > 0.9999, f"bitmap_fp8 M={m_tok} mismatch"


@_SKIP_GPU
def test_afp8_grouped_and_dense_cudagraph_static_buffer_replay() -> None:
    """Verify zero host sync & exact CUDA Graph capture/replay for Grouped MoE and Dense."""
    import torch
    from bitloom_kernels.afp8 import (
        ensure_afp8_prefill_ops_registered,
        escape_int6_esc6_afp8_moe_gemm,
        escape_int6_esc6_afp8_prefill_gemm,
    )
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu

    ensure_afp8_prefill_ops_registered()

    # 1. Grouped MoE CUDA Graph capture/replay across w13, w2 (single-warp), and tp2_w2
    for e_b, n_out, k_in, p_len, top_k in (
        (16, 1408, 2816, 192, 8),
        (16, 2816, 704, 192, 1),
        (16, 2816, 352, 192, 1),
    ):
        mp, esc, bo, rs, isc, _ = _make_packed_esc6_moe(e_b, n_out, k_in, seed=700 + k_in)
        m_in = p_len // top_k
        static_x = torch.randn((m_in, k_in), dtype=torch.bfloat16, device="cuda") * 0.5
        static_slots = torch.randint(0, e_b, (p_len,), dtype=torch.int32, device="cuda")
        static_slots[::9] = -1

        # Warmup
        _ = escape_int6_esc6_afp8_moe_gemm(
            static_x, static_slots, mp, esc, bo, rs, input_scale=isc, top_k=top_k
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = escape_int6_esc6_afp8_moe_gemm(
                static_x, static_slots, mp, esc, bo, rs, input_scale=isc, top_k=top_k
            )

        # Replay with completely new activations & routing (including different masked -1 slots)
        new_x = torch.randn((m_in, k_in), dtype=torch.bfloat16, device="cuda") * 0.5
        new_slots = torch.randint(0, e_b, (p_len,), dtype=torch.int32, device="cuda")
        new_slots[::5] = -1
        static_x.copy_(new_x)
        static_slots.copy_(new_slots)
        g.replay()
        torch.cuda.synchronize()

        eager_y = escape_int6_esc6_afp8_moe_gemm(
            new_x, new_slots, mp, esc, bo, rs, input_scale=isc, top_k=top_k
        )
        assert torch.equal(static_y, eager_y), f"CUDAGraph mismatch for MoE (N={n_out}, K={k_in})"

    # 2. Dense CUDA Graph capture/replay (M=256 S=2 and M=768 S=1)
    q_int = torch.randint(-7, 8, (512, 2816), dtype=torch.int8, device="cuda")
    rs_d = torch.ones((512,), dtype=torch.float32, device="cuda") * 0.02
    isc_d = torch.ones((2816,), dtype=torch.bfloat16, device="cuda") * 0.9
    packed_d = pack_escape_int6_for_gpu(
        q_int, rs_d, logical_bits=7, k_group=256, input_scale=isc_d, escape_value_bits=6
    )
    for m_tok in (256, 768):
        sx = torch.randn((m_tok, 2816), dtype=torch.bfloat16, device="cuda") * 0.5
        _ = escape_int6_esc6_afp8_prefill_gemm(sx, packed_d)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sy = escape_int6_esc6_afp8_prefill_gemm(sx, packed_d)
        nx = torch.randn((m_tok, 2816), dtype=torch.bfloat16, device="cuda") * 0.5
        sx.copy_(nx)
        g.replay()
        torch.cuda.synchronize()
        ey = escape_int6_esc6_afp8_prefill_gemm(nx, packed_d)
        assert torch.equal(sy, ey), f"CUDAGraph mismatch for Dense M={m_tok}"
