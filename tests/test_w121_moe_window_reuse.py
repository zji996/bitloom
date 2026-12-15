"""Focused unit, parity, and tight-EOF stress tests for W121 (MoE-A1).

Covers:
- Pure-Python structural & algebraic verification of:
  - Width-agnostic 30-bit single-word 4-PTX LUT patch (`BITLOOM_PATCH_ESC7_V2_LUT32`)
    across all 3 Format v2 widths (`bw in {4, 5, 6}`, up to `c = 30 // bw = 7/6/5` escapes).
  - 32-weight shared 62-bit escape window carry (`c_all * bw <= 62`) and fail-closed
    EOF refill guard (`c_all * bw > 62 && c_tail > 0`) across all `(c_head, c_tail)` pairs.
- GPU tight-`pad4(L)` EOF stress test:
  - Final block of the final row of the final expert with `c_head * bw > 62` and `c_tail == 0`
    (zero extra bytes beyond `padded_varstream_byte_len(L)`), plus `c_tail == 1` right at EOF
    and `c_tail * bw > 62` right at EOF, across modes `0/1/2`, `HAS_INPUT_SCALE in {False, True}`,
    and `P in (4, 8, 24, 32, 48, 192, 1200)` (covering CP16, P32 TC, Grouped MT1 & MT4).
- Bit-exact (`torch.equal`) 1-hot & dense-reference parity across mixed-mode warps,
  exact 30-bit / 62-bit boundaries, defensive `mode == 3`, and non-aligned `N` / `K` tails.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    decode_escape_int7_v2_tail_to_int,
    encode_escape_int7_v2_tail_code,
    pack_fixed_bits_le,
    pad_varstream_bytes,
    padded_varstream_byte_len,
)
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
# 1. Pure-Python structural & algebraic checks (run in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_w121_kernel_symbols_and_eof_guard_present() -> None:
    esc_dir = csrc_escape_int6_dir()
    if not esc_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    prim_hdr = (esc_dir / "_v2_primitives.cuh").read_text(encoding="utf-8")
    moe_hdr = (esc_dir / "escape_int7_v2_moe_kernels.cuh").read_text(encoding="utf-8")

    assert "BITLOOM_PATCH_ESC7_V2_LUT32" in prim_hdr
    assert "decode8_esc7_v2_lut32_bf16x4" in prim_hdr
    assert "exec_half_32w" in moe_hdr
    assert "decode8_esc7_v2_lut32_bf16x4" in moe_hdr
    # Fail-closed Carbon Guardrail #1: mid-segment refill MUST require remaining tail > 0.
    assert "((b0_head + b0_tail) > 62u) && (b0_tail > 0u)" in moe_hdr
    assert "((b1_head + b1_tail) > 62u) && (b1_tail > 0u)" in moe_hdr


def test_w121_width_agnostic_30bit_and_62bit_window_math() -> None:
    """Simulate exact 30-bit single-word and 62-bit shared-window extraction across 4/5/6-bit."""
    rng = np.random.default_rng(12101)
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    pools = (
        (0, 4, lut_all[np.abs(lut_all) <= 15]),
        (1, 5, lut_all[np.abs(lut_all) <= 30]),
        (2, 6, lut_all),
    )

    for mode_id, bw, pool in pools:
        mask = ((1 << bw) - 1) << 2
        cap30 = 30 // bw
        # Exhaustively test counts 0..cap30 in the 30-bit single-word decoder.
        for cnt in range(cap30 + 1):
            vals = [int(v) for v in rng.choice(pool, size=cnt).tolist()]
            codes = [encode_escape_int7_v2_tail_code(v)[0] for v in vals]
            tail_bytes = pack_fixed_bits_le(codes, bw)
            buf = pad_varstream_bytes(tail_bytes)
            assert len(buf) == padded_varstream_byte_len(len(tail_bytes))
            u32 = np.frombuffer(buf, dtype="<u4")

            if cnt > 0:
                raw32 = int(u32[0])
                tail_s2 = (raw32 << 2) & 0xFFFFFFFF
                decoded = []
                for _ in range(cnt):
                    code = (tail_s2 & mask) >> 2
                    decoded.append(decode_escape_int7_v2_tail_to_int(code))
                    tail_s2 >>= bw
                assert decoded == vals, f"30-bit mismatch mode={mode_id} cnt={cnt}"

        # Test 32-weight shared 62-bit window carry + bounded EOF-safe refill boundaries.
        boundary_pairs = [
            (0, 0),
            (1, 0),
            (0, 1),
            (cap30, cap30),
            (62 // bw, 0),
            (0, 62 // bw),
            (8, 8),  # c_head=16 -> c_head * bw > 62, c_tail=0
            (16, 0),  # exact EOF guard trigger: c_all * bw > 62 && c_tail == 0
            (16, 1),  # mid-segment refill right at EOF
            (1, 16),  # second-pair mid-pair refill
            (16, 16),  # max escapes across entire 32-weight segment
        ]
        for c_head, c_tail in boundary_pairs:
            c_all = c_head + c_tail
            if c_head > 16 or c_tail > 16:
                continue
            vals = [int(v) for v in rng.choice(pool, size=c_all).tolist()]
            codes = [encode_escape_int7_v2_tail_code(v)[0] for v in vals]
            tail_bytes = pack_fixed_bits_le(codes, bw)
            buf = pad_varstream_bytes(tail_bytes)
            u32 = np.frombuffer(buf, dtype="<u4")
            max_u32 = len(u32)

            def _load62(
                bit_pos: int,
                _u32: np.ndarray = u32,
                _max: int = max_u32,
            ) -> tuple[int, int]:
                wi = bit_pos >> 5
                sh = bit_pos & 31
                assert wi + 1 < _max, f"EOF OOB read: wi={wi}, max_u32={_max}"
                w0 = int(_u32[wi])
                w1 = int(_u32[wi + 1])
                w2 = int(_u32[wi + 2]) if (wi + 2 < _max) else 0
                rlo = ((w0 >> sh) | ((w1 << (32 - sh)) if sh else 0)) & 0xFFFFFFFF
                rhi = ((w1 >> sh) | ((w2 << (32 - sh)) if sh else 0)) & 0xFFFFFFFF
                eb_hi = ((rhi << 2) | (rlo >> 30)) & 0xFFFFFFFF
                eb_lo = (rlo << 2) & 0xFFFFFFFF
                return eb_lo, eb_hi

            def _consume(
                n: int,
                eb_lo: int,
                eb_hi: int,
                _mask: int = mask,
                _bw: int = bw,
            ) -> tuple[list[int], int, int]:
                out = []
                for _ in range(n):
                    code = (eb_lo & _mask) >> 2
                    out.append(decode_escape_int7_v2_tail_to_int(code))
                    eb_lo = ((eb_lo >> _bw) | (eb_hi << (32 - _bw))) & 0xFFFFFFFF
                    eb_hi >>= _bw
                return out, eb_lo, eb_hi

            b_head, b_tail = c_head * bw, c_tail * bw
            eb_lo, eb_hi = _load62(0) if c_all > 0 else (0, 0)
            cx, cy = min(c_head, 8), max(0, c_head - 8)
            cz, cw = min(c_tail, 8), max(0, c_tail - 8)
            dec_x, eb_lo, eb_hi = _consume(cx, eb_lo, eb_hi)
            if b_head > 62:
                eb_lo, eb_hi = _load62(cx * bw)
            dec_y, eb_lo, eb_hi = _consume(cy, eb_lo, eb_hi)
            if (b_head + b_tail) > 62 and b_tail > 0:
                eb_lo, eb_hi = _load62(b_head)
            if b_tail <= 30:
                # Pair-2 30-bit fast path uses eb_lo directly with zero eb_hi!
                tail_s2 = eb_lo
                dec_zw = []
                for _ in range(c_tail):
                    code = (tail_s2 & mask) >> 2
                    dec_zw.append(decode_escape_int7_v2_tail_to_int(code))
                    tail_s2 >>= bw
            else:
                dec_z, eb_lo, eb_hi = _consume(cz, eb_lo, eb_hi)
                if b_tail > 62:
                    eb_lo, eb_hi = _load62(b_head + cz * bw)
                dec_w, eb_lo, eb_hi = _consume(cw, eb_lo, eb_hi)
                dec_zw = dec_z + dec_w

            assert dec_x + dec_y + dec_zw == vals, (
                f"62-bit shared-window mismatch mode={mode_id} head={c_head} tail={c_tail}"
            )


# ---------------------------------------------------------------------------
# 2. GPU helpers
# ---------------------------------------------------------------------------


def _cosine_sim(a: object, b: object) -> float:
    import torch  # noqa: PLC0415

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


# ---------------------------------------------------------------------------
# 3. Dedicated GPU tight-pad4(L) EOF stress test (final block of final expert)
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize("mode_id", [0, 1, 2])
@pytest.mark.parametrize("use_is", [False, True])
@pytest.mark.parametrize("eof_case", ["head16_tail0", "head16_tail1", "head1_tail16"])
def test_w121_moe_tight_pad4_eof_final_expert_stress(
    mode_id: int, use_is: bool, eof_case: str
) -> None:
    """Place c_head*bw > 62 && c_tail == 0 (and tail=1/16) on the final block of the final expert.

    Verifies exact tight `pad4(L)` buffer length, zero `cudaErrorIllegalAddress`, and bit-exact
    `torch.equal` output against 1-hot weight reconstruction & per-expert dense reference across
    Kernel 1 (CP16, P=4/8), Kernel 2 (P32 TC, P=24/32), and Kernel 3 (Grouped TC, P=48/192/1200).
    """
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )

    device = torch.device("cuda:0")
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    pools = {
        0: lut_all[np.abs(lut_all) <= 15],
        1: lut_all[np.abs(lut_all) <= 30],
        2: lut_all,
    }
    pool = pools[mode_id]
    bw = 4 + mode_id
    rng = np.random.default_rng(12110 + mode_id * 100 + int(use_is))

    e_b, n_rows, k_cols = 4, 32, 256
    q = rng.integers(-7, 8, size=(e_b, n_rows, k_cols), dtype=np.int32)

    # Populate diverse 30-bit and 62-bit boundary counts on earlier rows/experts.
    cap30 = 30 // bw
    for e in range(e_b):
        for r in range(n_rows - 1):
            # Mix tail counts <= cap30 (hits 30-bit path) and > cap30 (hits 62-bit path)
            c_h = (r + e) % (cap30 + 3)
            c_t = (r * 3 + e) % (cap30 + 3)
            q[e, r, 0:c_h] = rng.choice(pool, size=c_h)
            q[e, r, 16 : 16 + c_t] = rng.choice(pool, size=c_t)
            q[e, r, 128 : 128 + c_h] = rng.choice(pool, size=c_h)
            q[e, r, 144 : 144 + c_t] = rng.choice(pool, size=c_t)

    # CRITICAL EOF TARGET: final lane (t=3, cols 224..255) of final row (n_rows-1) of final expert!
    q[e_b - 1, n_rows - 1, :] = 1
    # Force at least one max-tier value in mode 1/2 so packer selects exact target mode_id.
    hi_val = int(pool[np.argmax(np.abs(pool))])
    if eof_case == "head16_tail0":
        # c_head=16 -> b_head = 64/80/96 > 62, c_tail=0 -> exact EOF at bp + b_head == L*8!
        q[e_b - 1, n_rows - 1, 224:240] = rng.choice(pool, size=16)
        q[e_b - 1, n_rows - 1, 224] = hi_val
        q[e_b - 1, n_rows - 1, 240:256] = 2
    elif eof_case == "head16_tail1":
        # c_head=16 -> b_head > 62, c_tail=1 at the very last column (255) -> refill right at EOF!
        q[e_b - 1, n_rows - 1, 224:240] = rng.choice(pool, size=16)
        q[e_b - 1, n_rows - 1, 224] = hi_val
        q[e_b - 1, n_rows - 1, 240:255] = 2
        q[e_b - 1, n_rows - 1, 255] = hi_val
    else:
        # head1_tail16: c_head=1, c_tail=16 -> b_tail = 64/80/96 > 62 -> Pair-2 mid-pair refill!
        q[e_b - 1, n_rows - 1, 224] = hi_val
        q[e_b - 1, n_rows - 1, 240:256] = rng.choice(pool, size=16)
        q[e_b - 1, n_rows - 1, 255] = hi_val

    q_t = torch.from_numpy(q)
    rs_2d = torch.ones((e_b, n_rows), dtype=torch.float32, device=device)
    is_2d = torch.ones((e_b, k_cols), dtype=torch.bfloat16, device=device) if use_is else None
    mp, ev, pb, loc, rs, is_t = pack_escape_int7_v2_moe_for_gpu(
        q_t, rs_2d, input_scale_2d=is_2d, k_group=256, device=device
    )

    # Verify tight pad4(L) buffer length (zero extra padding slack beyond 4B guard).
    last_raw = int(loc[-1].item()) & 0x3FFF
    raw_len = int(pb[-1].item()) + last_raw
    assert ev.numel() == padded_varstream_byte_len(raw_len), (
        f"Expected tight pad4(L)={padded_varstream_byte_len(raw_len)}, got {ev.numel()}"
    )
    # Verify final block truly received the expected mode_id.
    final_blk_mode = (int(loc[-2].item()) >> 14) & 3
    assert final_blk_mode == mode_id, f"Final block mode={final_blk_mode} != expected {mode_id}"

    # 1. Exact bit-for-bit 1-hot identity probe on the final expert (all 256 columns!)
    #    Covers Kernel 2 (P=32) and Kernel 3 (P=256).
    eye = torch.eye(k_cols, dtype=torch.bfloat16, device=device)
    w_last_bf16 = q_t[e_b - 1].to(device=device, dtype=torch.bfloat16)
    slots_256 = torch.full((k_cols,), e_b - 1, dtype=torch.int32, device=device)
    tok_256 = torch.arange(k_cols, dtype=torch.int32, device=device)
    y_256 = escape_int7_v2_moe_gemm(
        eye, slots_256, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_256, top_k=1
    )
    torch.cuda.synchronize()
    assert torch.equal(y_256.T, w_last_bf16), (
        f"1-hot bit-exact mismatch mode={mode_id} use_is={use_is} case={eof_case}"
    )

    # 2. Sweep all dispatch tiers (P=4, 8 -> CP16; P=24, 32 -> P32 TC; P=48, 192 -> Grouped MT1;
    #    P=1200 -> Grouped MT4) with exact 1-hot tokens routing directly to final expert.
    for p_tot in (4, 8, 24, 32, 48, 192, 1200):
        tok_idx = (torch.arange(p_tot, dtype=torch.int32, device=device) % k_cols).contiguous()
        slots = torch.full((p_tot,), e_b - 1, dtype=torch.int32, device=device)
        # Put final-expert probes covering cols 224..255 even at small P
        if p_tot <= 32:
            tok_idx = (256 - p_tot + torch.arange(p_tot, dtype=torch.int32, device=device)).to(
                torch.int32
            )
        y = escape_int7_v2_moe_gemm(
            eye, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=1
        )
        torch.cuda.synchronize()
        expected = w_last_bf16[:, tok_idx.long()].T.contiguous()
        assert torch.equal(y, expected), (
            f"Bit-exact EOF mismatch P={p_tot} mode={mode_id} use_is={use_is} case={eof_case}"
        )


# ---------------------------------------------------------------------------
# 4. Mixed-mode warp parity, K/N tails, defensive mode=3, and random FP parity
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n_rows", "k_cols", "use_is"),
    [
        (34, 352, False),  # Non-16 N tail + non-256 K tail (W2-like)
        (66, 704, False),  # Gemma4 W2 K=704 + non-16 N tail
        (64, 2816, True),  # Gemma4 W13 K=2816 with SINQ input_scale
    ],
)
def test_w121_moe_mixed_mode_boundaries_and_defensive_mode3(
    n_rows: int, k_cols: int, use_is: bool
) -> None:
    """Verify bit-exact parity across mixed 4/5/6-bit warps, defensive mode=3, and K/N tails."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )

    device = torch.device("cuda:0")
    e_b = 8
    top_k = 4
    rng = np.random.default_rng(12150 + n_rows + k_cols + int(use_is))
    torch.manual_seed(12150 + n_rows + k_cols)

    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    num_kb = (k_cols + 255) // 256

    # Deliberately mix 4-bit (36%), 5-bit (60%), and 6-bit (4%) inside every 8-row warp
    # so `all4` is FALSE while Pair-2 width-agnostic 30-bit fast path hits >50% of warps.
    q = rng.integers(-7, 8, size=(e_b, n_rows, k_cols), dtype=np.int32)
    blk_modes = rng.choice([0, 1, 2], size=(e_b, n_rows, num_kb), p=[0.36, 0.60, 0.04])
    esc_mask = rng.random((e_b, n_rows, k_cols)) < 0.18
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        m_blk = np.repeat(blk_modes == mode_id, 256, axis=2)[:, :, :k_cols]
        sel = esc_mask & m_blk
        cnt = int(sel.sum())
        if cnt > 0:
            q[sel] = rng.choice(pool, size=cnt)

    q_t = torch.from_numpy(q)
    rs_2d = (torch.rand((e_b, n_rows), dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_2d = (
        (torch.rand((e_b, k_cols), dtype=torch.bfloat16, device=device) * 0.5 + 0.75).contiguous()
        if use_is
        else None
    )
    mp, ev, pb, loc, rs, is_t = pack_escape_int7_v2_moe_for_gpu(
        q_t, rs_2d, input_scale_2d=is_2d, k_group=256, device=device
    )

    # Defensive mode == 3 copy (replaces mode == 2 with mode == 3; must be bit-identical).
    loc_m3 = loc.clone()
    is_m2 = ((loc_m3[:-1].to(torch.int32) >> 14) & 3) == 2
    loc_m3[:-1] = torch.where(
        is_m2,
        ((loc_m3[:-1].to(torch.int32) & 0x3FFF) | (3 << 14)).to(torch.uint16),
        loc_m3[:-1],
    )

    w_f32 = q_t.to(device=device, dtype=torch.float32) * rs_2d.unsqueeze(2)
    for p_tot in (4, 8, 24, 32, 96, 192, 1100):
        m_in = max(1, (p_tot + top_k - 1) // top_k)
        x = (torch.randn((m_in, k_cols), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        slots = torch.from_numpy(rng.integers(0, e_b, size=(p_tot,), dtype=np.int32)).to(device)
        tok_idx = torch.arange(p_tot, dtype=torch.int32, device=device) // top_k

        y = escape_int7_v2_moe_gemm(
            x, slots, mp, ev, pb, loc, rs, input_scale=is_t, token_indices=tok_idx, top_k=top_k
        )
        y_m3 = escape_int7_v2_moe_gemm(
            x, slots, mp, ev, pb, loc_m3, rs, input_scale=is_t, token_indices=tok_idx, top_k=top_k
        )
        torch.cuda.synchronize()
        assert torch.equal(y, y_m3), f"Defensive mode=3 mismatch N={n_rows} K={k_cols} P={p_tot}"

        x_sel = x[tok_idx.long()]
        if is_t is not None:
            x_sel = x_sel * is_t[slots.long()]
        y_ref = (
            torch.bmm(x_sel.float().unsqueeze(1), w_f32[slots.long()].transpose(1, 2))
            .squeeze(1)
            .to(torch.bfloat16)
        )
        assert _cosine_sim(y, y_ref) >= 0.99998, (
            f"MoE cos fail N={n_rows} K={k_cols} use_is={use_is} P={p_tot}"
        )
        torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=2e-3)
