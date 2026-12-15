"""Comprehensive CUDA parity & edge-case tests for W104 Wave 1A Gold v2 kernel upgrades.

Covers:
- Width-dependent escape window capacity (15 / 12 / 10) across modes 0/1/2 and defensive mode 3
- 3-warp M=1 DB (kb % 12 == 0, e.g. K=9216), 4-row M=1 (kb == 16, N >= 8192), wordwise M=2..3
- Spill-free 8-warp / 4-warp TC small-M and direct-register BF16 prefill TC (BM=32/64/128, BN=64)
- Compact single-register SMEM stage descriptor across dense TC and MoE P32/Grouped TC
- Fused `w2_input_scale` in `moe_gated_act` (0-ULP bit-exact vs unfused, Super Expert safe)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_kernels.jit import csrc_escape_int6_dir  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")


# ---------------------------------------------------------------------------
# Pure-Python structural checks (run in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_w104_kernel_symbols_present() -> None:
    esc_dir = csrc_escape_int6_dir()
    if not esc_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")
    v2_hdr = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(esc_dir.glob("*.cuh"))
        if p.name == "escape_int7_v2_kernels.cuh" or p.name.startswith("_v2_")
    )
    moe_hdr = (esc_dir / "escape_int7_v2_moe_kernels.cuh").read_text(encoding="utf-8")
    cu_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(esc_dir.glob("*.cu*")))
    bindings = (esc_dir / "bindings.cpp").read_text(encoding="utf-8")

    assert "esc_window_capacity" in v2_hdr
    assert "broadcast_esc_v2_16row_stage_meta" in v2_hdr
    assert "decode_escape_int7_v2_cp16_4row_m1_kernel" in v2_hdr
    assert "prefill_escape_int7_v2_direct_tc_kernel" in v2_hdr
    assert "v2_moe_tc_min_blocks" in moe_hdr
    assert "launch_v2_prefill_direct_tc" in cu_src
    assert "Tensor? w2_input_scale=None" in bindings
    assert "Tensor? backbone_slots=None" in bindings


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _sample_v2_grid(
    rows: int,
    cols: int,
    *,
    seed: int,
    er: float = 0.18,
    mode_policy: str = "mixed",
) -> object:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    q = rng.integers(-7, 8, size=(rows, cols), dtype=np.int32)
    if er <= 0.0:
        return torch.from_numpy(q)

    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    num_kb = (cols + 255) // 256

    if mode_policy == "mode0":
        blk_modes = np.zeros((rows, num_kb), dtype=np.int32)
    elif mode_policy == "mode1":
        blk_modes = np.ones((rows, num_kb), dtype=np.int32)
    elif mode_policy == "mode2":
        blk_modes = np.full((rows, num_kb), 2, dtype=np.int32)
    else:
        blk_modes = rng.choice([0, 1, 2], size=(rows, num_kb), p=[0.35, 0.55, 0.10])

    mask = rng.random((rows, cols)) < er
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        m_blk = np.repeat(blk_modes == mode_id, 256, axis=1)[:, :cols]
        sel = mask & m_blk
        cnt = int(sel.sum())
        if cnt > 0:
            q[sel] = rng.choice(pool, size=cnt)
    return torch.from_numpy(q)


# ---------------------------------------------------------------------------
# 1. Width-dependent window capacity (15/12/10) + Mode 0/1/2 & defensive Mode 3
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w104_window_capacity_boundaries_and_defensive_mode3() -> None:
    """Stress exact escape counts 10..16 per 16/32 weights in modes 0/1/2 + defensive mode 3."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )

    device = torch.device("cuda:0")
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    rng = np.random.default_rng(20261214)

    # Craft rows with exact per-16-weight and per-32-weight escape counts spanning 9..16
    # to hit every boundary of cap=15 (mode0), cap=12 (mode1), cap=10 (mode2).
    n_rows, k_cols = 64, 512
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        q = rng.integers(-7, 8, size=(n_rows, k_cols), dtype=np.int32)
        for r in range(n_rows):
            # Vary target escape count per 16 weights from 8 to 16 (and up to 30 per 32 weights)
            target_16 = 8 + (r % 9)  # 8, 9, 10, 11, 12, 13, 14, 15, 16
            for g16 in range(k_cols // 16):
                c0 = g16 * 16
                pos = rng.choice(16, size=min(target_16, 16), replace=False)
                q[r, c0 + pos] = rng.choice(pool, size=len(pos))
        q_t = torch.from_numpy(q)
        rs = (torch.rand(n_rows, dtype=torch.float32) * 0.02 + 0.005).to(device)
        w = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, force_mode=mode_id, device=device)

        q_f = q_t.to(device=device, dtype=torch.float32)
        for m in (1, 3, 8, 24, 32, 64, 128):
            x = (torch.randn(m, k_cols, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            y_ref = (x.float() @ (q_f * rs.unsqueeze(1)).T).to(torch.bfloat16)
            y_e3 = escape_int7_v2_gemm(x, w, variant=3)
            y_e2 = escape_int7_v2_gemm(x, w, variant=2)
            assert torch.equal(y_e2, y_e3), f"E2 != E3 mode={mode_id} M={m}"
            assert _cosine_sim(y_e3, y_ref) >= 0.99999, f"cos fail mode={mode_id} M={m}"
            max_abs = float((y_e3.float() - y_ref.float()).abs().max().item())
            assert max_abs <= 5e-2, f"max_abs={max_abs} fail mode={mode_id} M={m}"
            torch.testing.assert_close(y_e3.float(), y_ref.float(), rtol=2e-2, atol=2e-3)

    # Defensive mode==3 test: pack with mode=2 (6-bit) and flip upper 2 bits of local_u16 to 3
    q_m2 = _sample_v2_grid(64, 256, seed=333, er=0.25, mode_policy="mode2")
    rs = (torch.rand(64, dtype=torch.float32) * 0.02 + 0.005).to(device)
    w_m2 = pack_escape_int7_v2_for_gpu(q_m2, rs, k_group=256, force_mode=2, device=device)
    loc_m3 = w_m2.offset_local_u16.clone()
    # Set mode bits (15:14) to 3 on all data blocks (keep sentinel unchanged)
    loc_m3[:-1] = ((loc_m3[:-1].to(torch.int32) & 0x3FFF) | (3 << 14)).to(torch.uint16)
    for m in (1, 8, 32, 128):
        x = (torch.randn(m, 256, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_m2 = escape_int7_v2_gemm(x, w_m2, variant=3)
        y_m3 = escape_int7_v2_gemm(
            x,
            w_m2.main_plane,
            w_m2.escape_values,
            w_m2.offset_page_bases,
            loc_m3,
            w_m2.row_scale,
            variant=3,
        )
        assert torch.equal(y_m3, y_m2), f"Defensive mode=3 != mode=2 at M={m}"


# ---------------------------------------------------------------------------
# 2. Dense matrix: M=1..512, K=352..9216, explicit vs absorbed SINQ, 4-row & 3-warp DB
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n", "k", "m_list", "use_is"),
    [
        # K tails (352, 704, 2112) covering M=1..512 including 24->25, 32->33, 96->97
        (128, 352, [1, 2, 3, 4, 8, 12, 16, 17, 24, 25, 32, 48, 64, 96, 128, 256], False),
        (130, 704, [1, 2, 3, 8, 16, 24, 25, 32, 64, 128, 256, 512], True),
        (128, 2112, [1, 3, 8, 24, 25, 32, 96, 128], False),
        # kb=10, kb=11, kb=12, kb=16, kb=36 (3-warp DB kb%12==0!)
        (128, 2560, [1, 3, 8, 24, 25, 32, 64, 128], True),
        (128, 2816, [1, 2, 3, 8, 17, 24, 25, 32, 64, 128, 256], False),
        (128, 3072, [1, 3, 8, 32, 128], False),  # kb=12 (3-warp single-buf M=1)
        (128, 4096, [1, 8, 24, 25, 32, 128], True),  # kb=16
        (128, 9216, [1, 3, 8, 24, 25, 32, 64, 128, 256], False),  # kb=36 (3-warp DB M=1!)
        (128, 9216, [1, 24, 32, 128], True),  # kb=36 with explicit SINQ
    ],
)
def test_w104_dense_shapes_and_m_sweep(n: int, k: int, m_list: list[int], use_is: bool) -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(100 + n + k + int(use_is))

    q_t = _sample_v2_grid(n, k, seed=700 + n + k, er=0.18)
    rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
    inp_scale = (
        (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
    )
    w = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, input_scale=inp_scale, device=device)
    q_f = q_t.to(device=device, dtype=torch.float32)
    w_eff = (q_f * rs.unsqueeze(1)).T.contiguous()

    for m in m_list:
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        x_eff = (x * inp_scale.unsqueeze(0)).float() if inp_scale is not None else x.float()
        y_ref = (x_eff @ w_eff).to(torch.bfloat16)
        y = escape_int7_v2_gemm(x, w, variant=3)
        cos = _cosine_sim(y, y_ref)
        assert cos >= 0.99998, f"cos={cos} on N={n} K={k} M={m} use_is={use_is}"
        torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=2e-3)


@_SKIP_GPU
def test_w104_dense_4row_m1_and_high_er_prefill() -> None:
    """Exercise 4-row M=1 (N>=8192, kb=16) and high-ER (cold gmem fallback) direct prefill."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(909)

    # 1. N=8192, K=4096 (kb=16), M=1 -> hits decode_escape_int7_v2_cp16_4row_m1_kernel!
    for use_is in (False, True):
        n, k = 8192, 4096
        q_small = _sample_v2_grid(64, k, seed=910 + int(use_is), er=0.18)
        q_t = q_small.repeat(n // 64, 1).contiguous()
        rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
        inp_scale = (
            (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
        )
        w = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, input_scale=inp_scale, device=device)
        x = (torch.randn(1, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        x_eff = (x * inp_scale.unsqueeze(0)).float() if inp_scale is not None else x.float()
        y_ref = (x_eff @ (q_t.to(device=device, dtype=torch.float32) * rs.unsqueeze(1)).T).to(
            torch.bfloat16
        )
        y_e3 = escape_int7_v2_gemm(x, w, variant=3)
        y_e2 = escape_int7_v2_gemm(x, w, variant=2)
        assert torch.equal(y_e2, y_e3)
        assert _cosine_sim(y_e3, y_ref) >= 0.99999
        torch.testing.assert_close(y_e3.float(), y_ref.float(), rtol=2e-2, atol=2e-3)

    # 2. High-ER (100% escapes -> high_er=true + cold gmem fallback) in BM=32/64/128 prefill!
    n, k = 128, 512
    q_hi = _sample_v2_grid(n, k, seed=920, er=1.0, mode_policy="mode2")
    rs_hi = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_hi = (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75).contiguous()
    w_hi = pack_escape_int7_v2_for_gpu(q_hi, rs_hi, k_group=256, input_scale=is_hi, device=device)
    q_hi_f = q_hi.to(device=device, dtype=torch.float32)
    for m in (25, 32, 64, 128, 256):
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_ref = ((x * is_hi.unsqueeze(0)).float() @ (q_hi_f * rs_hi.unsqueeze(1)).T).to(
            torch.bfloat16
        )
        y = escape_int7_v2_gemm(x, w_hi, variant=3)
        assert _cosine_sim(y, y_ref) >= 0.99998, f"High-ER prefill cos fail at M={m}"
        torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=2e-3)

    # 3. Direct-register prefill v2 vs v1 strict 0-ULP bit-exact parity (BM=32/64/128)
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    q_be = _sample_v2_grid(130, 704, seed=930, er=0.18)
    rs_be = (torch.rand(130, dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_be = (torch.rand(704, dtype=torch.bfloat16, device=device) * 0.5 + 0.75).contiguous()
    w_v2_be = pack_escape_int7_v2_for_gpu(
        q_be, rs_be, k_group=256, input_scale=is_be, device=device
    )
    w_v1_be = pack_escape_int6_for_gpu(
        q_be, rs_be, logical_bits=7, k_group=256, input_scale=is_be, escape_value_bits=6
    ).to(device)
    for m in (32, 64, 128):
        x = (torch.randn(m, 704, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        assert torch.equal(escape_int7_v2_gemm(x, w_v2_be, variant=3), escape_int6_gemm(x, w_v1_be))


# ---------------------------------------------------------------------------
# 3. MoE v2 parity across P=8..1025 + fused w2_input_scale in moe_gated_act
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w104_moe_v2_p_sweep_and_fused_w2_scale() -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )
    from bitloom_kernels.ops import moe_gated_act  # noqa: PLC0415

    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    # Part A: Fused w2_input_scale bit-exactness across all 3 activations & inter%8==0 / !=0
    e_b = 12
    for inter in (704, 706, 16, 13):
        p_test = 64
        gu = (
            torch.randn(p_test, 2 * inter, dtype=torch.bfloat16, device=device) * 0.7
        ).contiguous()
        w2_is = (
            torch.rand(e_b, inter, dtype=torch.bfloat16, device=device) * 0.6 + 0.7
        ).contiguous()
        # Mix valid backbone slots, Super Expert (-1), and out-of-range (>= E_b)
        slots_np = rng.integers(-2, e_b + 2, size=(p_test,), dtype=np.int32)
        slots_np[0] = -1
        slots_np[1] = 0
        slots_np[2] = e_b - 1
        slots_np[3] = e_b
        slots = torch.from_numpy(slots_np).to(device)

        for act_name in ("silu", "gelu_tanh", "gelu"):
            act_plain = moe_gated_act(gu, act_name)
            act_fused = moe_gated_act(gu, act_name, w2_input_scale=w2_is, backbone_slots=slots)
            # Reference: exact BF16RN(act_plain * w2_is[slot]) for valid slots, unchanged otherwise
            valid = (slots >= 0) & (slots < e_b)
            safe_slots = slots.clamp(0, e_b - 1)
            scaled_ref = torch.where(
                valid.unsqueeze(1),
                (act_plain * w2_is[safe_slots]).to(torch.bfloat16),
                act_plain,
            )
            assert torch.equal(act_fused, scaled_ref), (
                f"Fused w2_input_scale not 0-ULP bit-exact for act={act_name}, inter={inter}"
            )

    # Part B: MoE v2 P-sweep across P = 8, 16, 24, 32, 33, 48, 96, 192, 256, 1024, 1025
    # covering P32 cp16, P32 TC (unscaled & scaled), Grouped TC MAX_M_TILES=1 & MAX_M_TILES=4!
    e_b_moe = 16
    top_k = 8
    for n, k in ((128, 704), (128, 2816)):
        q_3d = _sample_v2_grid(e_b_moe * n, k, seed=2000 + n + k, er=0.18).view(e_b_moe, n, k)
        rs_2d = (torch.rand(e_b_moe, n, dtype=torch.float32) * 0.02 + 0.005).to(device)
        is_2d = (
            torch.rand(e_b_moe, k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75
        ).contiguous()
        mp, ev, pb, loc, rs, is_t = pack_escape_int7_v2_moe_for_gpu(
            q_3d, rs_2d, input_scale_2d=is_2d, k_group=256, device=device
        )
        q_3d_f = q_3d.to(device=device, dtype=torch.float32)

        for p in (8, 16, 24, 32, 33, 48, 96, 192, 256, 1024, 1025):
            m_in = max(1, (p + top_k - 1) // top_k)
            x = (torch.randn(m_in, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            slots_np = rng.integers(-1, e_b_moe, size=(p,), dtype=np.int32)
            # Ensure some repeated experts and some invalid (-1) slots
            slots_np[0] = -1
            if p >= 4:
                slots_np[1] = 2
                slots_np[2] = 2
            slots = torch.from_numpy(slots_np).to(device)
            tok_idx = torch.arange(p, dtype=torch.int32, device=device) // top_k

            for use_is in (False, True):
                y = escape_int7_v2_moe_gemm(
                    x,
                    slots,
                    mp,
                    ev,
                    pb,
                    loc,
                    rs,
                    input_scale=is_t if use_is else None,
                    token_indices=tok_idx,
                    top_k=top_k,
                )
                # Reference check on sampled rows (fast even at P=1025)
                check_rows = sorted({0, 1, 2, p // 2, p - 1})
                for r_p in check_rows:
                    sl = int(slots_np[r_p])
                    if sl < 0 or sl >= e_b_moe:
                        assert torch.all(y[r_p] == 0), f"Invalid slot row not zeroed at P={p}"
                    else:
                        xr = x[int(tok_idx[r_p].item())]
                        if use_is:
                            xr = (xr * is_2d[sl]).to(torch.bfloat16)
                        ref_row = (xr.float() @ (q_3d_f[sl] * rs_2d[sl].unsqueeze(1)).T).to(
                            torch.bfloat16
                        )
                        assert _cosine_sim(y[r_p], ref_row) >= 0.99998, (
                            f"MoE cos fail N={n} K={k} P={p} use_is={use_is}"
                        )
                        torch.testing.assert_close(
                            y[r_p].float(), ref_row.float(), rtol=2e-2, atol=2e-3
                        )

        # End-to-end fused act+W2 == unfused act + scaled W2 (0-ULP bit-exact!)
        if k == 704:
            for p in (24, 32, 192):
                gu = (torch.randn(p, 2 * k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
                slots = torch.from_numpy(rng.integers(-1, e_b_moe, size=(p,), dtype=np.int32)).to(
                    device
                )
                tok_idx = torch.arange(p, dtype=torch.int32, device=device)
                y_unfused = escape_int7_v2_moe_gemm(
                    moe_gated_act(gu, "gelu_tanh"),
                    slots,
                    mp,
                    ev,
                    pb,
                    loc,
                    rs,
                    input_scale=is_t,
                    token_indices=tok_idx,
                    top_k=top_k,
                )
                y_fused = escape_int7_v2_moe_gemm(
                    moe_gated_act(gu, "gelu_tanh", w2_input_scale=is_t, backbone_slots=slots),
                    slots,
                    mp,
                    ev,
                    pb,
                    loc,
                    rs,
                    input_scale=None,
                    token_indices=tok_idx,
                    top_k=top_k,
                )
                assert torch.equal(y_fused, y_unfused), (
                    f"Fused moe_gated_act + unscaled W2 != unfused scaled W2 at P={p}"
                )
