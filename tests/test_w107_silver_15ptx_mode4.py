"""Comprehensive parity, edge-case, and bit-exact tests for W107 Wave 2 upgrades.

Covers:
- 15-PTX packed BF16x2 main-plane unpack (`lop3.b32(..., 0x6a)` + `fma.rn.bf16x2`)
  verified exhaustively across all 16 4-bit nibbles (`0x0..0xF`).
- 2-PTX ALU escape mapping (`((code * 0x80080000) + 0x41000000) & 0xfff00000`)
  verified exhaustively across all 64 escape codes (`0..63`) against `ESCAPE_INT7_LUT6`.
- Warp-uniform `mode == 0` 4-bit tail fast path (`all4` LUT32) and Format v2 P0-A
  branchless direct `__ldg` escape reads across dense M=1..256 and MoE W13/W2.
- Edge cases: `er=0.0` (zero escapes), exact `c=7/8/15/16` boundaries, final-block
  `pad4` EOF boundary (`c0xy=16, c0zw=0`), 16B/32-bit/64-block page crossings,
  defensive `mode == 3`, K tails (`352, 704, 2112`) and production K (`2560..9216`),
  and explicit vs absorbed SINQ (`input_scale`).
"""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_core.format_v2 import (  # noqa: E402
    decode_escape_int7_v2_tail_to_bf16_u16,
    decode_escape_int7_v2_tail_to_int,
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
# Pure-Python structural & algebraic checks (run in CPU `.venv` gate)
# ---------------------------------------------------------------------------


def test_w107_kernel_symbols_present() -> None:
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

    assert "esc7_v2_f32_bits_alu" in v2_hdr
    assert "esc7_v2_bf16_lo_bits_alu" in v2_hdr
    assert "unpack_pair_bf16_v2" in v2_hdr
    assert "read_tail32_ldg_v2" in v2_hdr
    assert "load_eb64_shl2_ldg_v2" in v2_hdr
    assert "prefetch_esc_v2_4blk_coop" in v2_hdr
    assert "BITLOOM_PATCH_ESC7_V2_MODE4_LUT32" in v2_hdr
    assert "dot8_esc7_v2_mode4_lut32_f32" in v2_hdr
    assert "decode8_esc7_v2_mode4_lut32_bf16x4" in v2_hdr
    assert "read_tail32_ldg_v2" in moe_hdr
    assert "decode8_esc7_v2_mode4_lut32_bf16x4" in moe_hdr
    assert "dispatch_v2_tc_smallm_by_is" in cu_src


def test_w107_15ptx_and_2ptx_alu_bit_exact_math() -> None:
    """Verify 15-PTX nibble decode (0x0..0xF) and 2-PTX ALU escape decode (0..63) bit-for-bit."""
    # 1. 15-PTX packed BF16x2 main-plane arithmetic:
    #    u = (q & 0x000f000f) ^ 0x43084308  (lop3 imm 0x6a = (a & b) ^ c)
    #    out = bf16(u) * 1.0 + (-136.0)
    for lo_nib in range(16):
        for hi_nib in range(16):
            q = lo_nib | (hi_nib << 16)
            u = ((q & 0x000F000F) ^ 0x43084308) & 0xFFFFFFFF
            for shift, nib in ((0, lo_nib), (16, hi_nib)):
                u16 = (u >> shift) & 0xFFFF
                f_u = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
                val = f_u - 136.0
                expected = nib if nib < 8 else nib - 16  # 0x8 -> -8 sentinel
                assert val == float(expected), f"nib={nib:#x}: got {val}, expected {expected}"
                if nib == 8:
                    bits = struct.unpack("<I", struct.pack("<f", val))[0]
                    assert bits == 0xC1000000, f"sentinel bits {bits:#x} != 0xC1000000"

    # 2. 2-PTX ALU escape mapping for all 64 escape codes 0..63:
    #    bits = ((code * 0x80080000) + 0x41000000) & 0xFFF00000
    assert len(ESCAPE_INT7_LUT6) == 64
    seen_vals: set[int] = set()
    for code in range(64):
        alu_bits = (((code * 0x80080000) + 0x41000000) & 0xFFF00000) & 0xFFFFFFFF
        ref_bf16_u16 = decode_escape_int7_v2_tail_to_bf16_u16(code)
        assert alu_bits == (ref_bf16_u16 << 16), (
            f"code={code}: ALU={alu_bits:#x} != ref={(ref_bf16_u16 << 16):#x}"
        )
        f_val = struct.unpack("<f", struct.pack("<I", alu_bits))[0]
        expected = decode_escape_int7_v2_tail_to_int(code)
        assert f_val == float(expected), f"code={code}: ALU={f_val} != {expected}"
        seen_vals.add(int(f_val))
    assert seen_vals == set(ESCAPE_INT7_LUT6)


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
    er: float,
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
    elif mode_policy == "silver":
        blk_modes = rng.choice([0, 1, 2], size=(rows, num_kb), p=[0.913, 0.085, 0.002])
    elif mode_policy == "mode1":
        blk_modes = np.ones((rows, num_kb), dtype=np.int32)
    elif mode_policy == "mode2":
        blk_modes = np.full((rows, num_kb), 2, dtype=np.int32)
    else:
        blk_modes = rng.choice([0, 1, 2], size=(rows, num_kb), p=[0.37, 0.62, 0.01])

    mask = rng.random((rows, cols)) < er
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        m_blk = np.repeat(blk_modes == mode_id, 256, axis=1)[:, :cols]
        sel = mask & m_blk
        cnt = int(sel.sum())
        if cnt > 0:
            q[sel] = rng.choice(pool, size=cnt)
    return torch.from_numpy(q)


# ---------------------------------------------------------------------------
# 1. Exhaustive CUDA verification: all 16 nibbles + all 64 escape codes
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w107_exhaustive_16_nibbles_and_64_escape_codes() -> None:
    """Probe every nibble (-7..+7) and every escape code (0..63) via 1-hot identity X."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
        unpack_escape_int7_v2_from_gpu,
    )

    device = torch.device("cuda:0")
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    n_rows, k_cols = 64, 256
    rs = torch.ones(n_rows, dtype=torch.float32, device=device)

    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        q = np.zeros((n_rows, k_cols), dtype=np.int32)
        for r in range(n_rows):
            # Place all 15 main-plane values (-7..+7) at every bit position in a 32-bit word
            for c in range(120):
                q[r, c] = ((c + r) % 15) - 7
            # Place all escape codes in `pool` across positions 120..120+len(pool)
            # Keep total escapes per 32-weight lane <= 7 on even rows (hits mode-4 fast path)
            # and > 7 on odd rows (hits general path).
            if r % 2 == 0:
                for idx, val in enumerate(pool):
                    col = (idx * 7 + (r % 5)) % k_cols
                    q[r, col] = int(val)
            else:
                for idx, val in enumerate(pool):
                    q[r, 128 + idx] = int(val)

        q_t = torch.from_numpy(q)
        w = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, force_mode=mode_id, device=device)
        w_unpacked = unpack_escape_int7_v2_from_gpu(w).to(torch.bfloat16)
        assert torch.equal(w_unpacked, q_t.to(device=device, dtype=torch.bfloat16))

        eye = torch.eye(k_cols, dtype=torch.bfloat16, device=device)
        # Batched identity probes hitting Prefill (M=256), TC (M=24, M=8), and M=1
        y_256 = escape_int7_v2_gemm(eye, w, variant=3)
        assert torch.equal(y_256.T, w_unpacked), f"M=256 identity mismatch mode={mode_id}"

        for chunk_m in (1, 3, 8, 24, 32):
            for start in range(0, k_cols, chunk_m):
                end = min(start + chunk_m, k_cols)
                x_sl = eye[start:end].contiguous()
                y_e3 = escape_int7_v2_gemm(x_sl, w, variant=3)
                y_e2 = escape_int7_v2_gemm(x_sl, w, variant=2)
                assert torch.equal(y_e3, y_e2), f"E3!=E2 mode={mode_id} M={end - start} s={start}"
                assert torch.equal(y_e3.T, w_unpacked[:, start:end]), (
                    f"1-hot bit-exact mismatch mode={mode_id} M={end - start} s={start}"
                )


# ---------------------------------------------------------------------------
# 2. Mode-4 boundaries, all-zero escapes, final-block pad4 EOF, page crossings
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_w107_mode4_boundaries_zero_escape_and_pad4_eof_stress() -> None:
    """Stress er=0, exact c=7/8/15/16 boundaries, final-block pad4 EOF, and 64-block pages."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
        unpack_escape_int7_v2_from_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(20261214)

    # A. All-zero escapes (er=0.0): minimal pad4 buffer across M=1..256 with/without input_scale
    for use_is in (False, True):
        q0 = _sample_v2_grid(64, 512, seed=10 + int(use_is), er=0.0, mode_policy="mode0")
        rs = (torch.rand(64, dtype=torch.float32) * 0.02 + 0.005).to(device)
        is_t = (
            (torch.rand(512, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
        )
        w0 = pack_escape_int7_v2_for_gpu(q0, rs, k_group=256, input_scale=is_t, device=device)
        w0_ref = (unpack_escape_int7_v2_from_gpu(w0).float() * rs.unsqueeze(1)).T.contiguous()
        for m in (1, 2, 3, 4, 8, 12, 16, 24, 25, 32, 64, 128, 256):
            x = (torch.randn(m, 512, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            y_e3 = escape_int7_v2_gemm(x, w0, variant=3)
            y_e2 = escape_int7_v2_gemm(x, w0, variant=2)
            assert torch.equal(y_e3, y_e2), f"er=0 E3!=E2 M={m} use_is={use_is}"
            x_eff = (x * is_t.unsqueeze(0)).float() if is_t is not None else x.float()
            y_ref = (x_eff @ w0_ref).to(torch.bfloat16)
            assert _cosine_sim(y_e3, y_ref) >= 0.99999

    # B. Final-block pad4 EOF stress:
    # Last block has c0xy=16 (triggers c0*bw0 > 62) and c0zw=0 (reaches exact EOF byte L).
    # Must NEVER read past pad4 or fail cudaDeviceSynchronize across mode 0/1/2.
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    rng = np.random.default_rng(777)
    for mode_id, pool in ((0, lut4), (1, lut5), (2, lut_all)):
        q = rng.integers(-7, 8, size=(32, 256), dtype=np.int32)
        # Put 7 escapes on rows 0..15 (exact mode-4 cap), 8 on rows 16..23 (spills mode-4),
        # and on the very last row (31), place 16 escapes in [224..239] (w0.x, w0.y of lane 7)
        # and 0 escapes in [240..255] (w0.z, w0.w of lane 7) so bp0 + c0xy*bw0 == L*8!
        for r in range(16):
            q[r, 0:7] = rng.choice(pool, size=7)
            q[r, 32:40] = rng.choice(pool, size=8) if r == 15 else rng.integers(-7, 8, size=8)
        for r in range(16, 31):
            q[r, 0:8] = rng.choice(pool, size=8)
            q[r, 64:79] = rng.choice(pool, size=15)
        q[31, 224:240] = rng.choice(pool, size=16)
        q[31, 240:256] = 1
        rs = (torch.rand(32, dtype=torch.float32) * 0.02 + 0.005).to(device)
        w = pack_escape_int7_v2_for_gpu(
            torch.from_numpy(q), rs, k_group=256, force_mode=mode_id, device=device
        )
        for m in (1, 2, 3, 8, 24, 32, 64):
            x = (torch.randn(m, 256, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            y_e3 = escape_int7_v2_gemm(x, w, variant=3)
            y_e2 = escape_int7_v2_gemm(x, w, variant=2)
            torch.cuda.synchronize()
            assert torch.equal(y_e3, y_e2), f"EOF stress E3!=E2 mode={mode_id} M={m}"

    # C. 64-block page crossings (96 rows * 10 kb = 960 blocks = 15 pages) + mixed modes + mode 3
    q_pg = _sample_v2_grid(96, 2560, seed=909, er=0.14, mode_policy="mixed")
    rs_pg = (torch.rand(96, dtype=torch.float32) * 0.02 + 0.005).to(device)
    w_pg = pack_escape_int7_v2_for_gpu(q_pg, rs_pg, k_group=256, device=device)
    loc_m3 = w_pg.offset_local_u16.clone()
    is_m2 = ((loc_m3[:-1].to(torch.int32) >> 14) & 3) == 2
    loc_m3[:-1] = torch.where(
        is_m2,
        ((loc_m3[:-1].to(torch.int32) & 0x3FFF) | (3 << 14)).to(torch.uint16),
        loc_m3[:-1],
    )
    for m in (1, 3, 8, 24, 32, 128):
        x = (torch.randn(m, 2560, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_e3 = escape_int7_v2_gemm(x, w_pg, variant=3)
        y_e2 = escape_int7_v2_gemm(x, w_pg, variant=2)
        y_m3 = escape_int7_v2_gemm(
            x,
            w_pg.main_plane,
            w_pg.escape_values,
            w_pg.offset_page_bases,
            loc_m3,
            w_pg.row_scale,
            variant=3,
        )
        assert torch.equal(y_e3, y_e2), f"Page-crossing E3!=E2 M={m}"
        assert torch.equal(y_e3, y_m3), f"Defensive mode=3 mismatch M={m}"


# ---------------------------------------------------------------------------
# 3. Dense K & M sweep on Silver (mode0 dominant) and Gold (mixed), +/- SINQ
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("n", "k", "policy", "er", "use_is"),
    [
        (128, 352, "silver", 0.08, False),
        (130, 704, "silver", 0.08, True),
        (128, 2112, "mode0", 0.12, False),
        (128, 2560, "silver", 0.08, True),
        (128, 2816, "mixed", 0.18, False),
        (128, 4096, "silver", 0.08, True),
        (128, 9216, "silver", 0.08, False),
        (128, 9216, "mixed", 0.18, True),
    ],
)
def test_w107_dense_shapes_silver_and_gold_parity(
    n: int, k: int, policy: str, er: float, use_is: bool
) -> None:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
        unpack_escape_int7_v2_from_gpu,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(300 + n + k + int(use_is))
    q_t = _sample_v2_grid(n, k, seed=500 + k + int(use_is), er=er, mode_policy=policy)
    rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_t = (torch.rand(k, dtype=torch.bfloat16, device=device) * 0.5 + 0.75) if use_is else None
    w = pack_escape_int7_v2_for_gpu(q_t, rs, k_group=256, input_scale=is_t, device=device)
    w_ref = (unpack_escape_int7_v2_from_gpu(w).float() * rs.unsqueeze(1)).T.contiguous()

    for m in (1, 2, 3, 4, 8, 12, 16, 24, 25, 32, 64, 128, 256):
        x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_e3 = escape_int7_v2_gemm(x, w, variant=3)
        if m in (1, 3, 8, 24, 32, 128):
            y_e2 = escape_int7_v2_gemm(x, w, variant=2)
            assert torch.equal(y_e3, y_e2), (
                f"E3!=E2 N={n} K={k} M={m} policy={policy} use_is={use_is}"
            )
        x_eff = (x * is_t.unsqueeze(0)).float() if is_t is not None else x.float()
        y_ref = (x_eff @ w_ref).to(torch.bfloat16)
        assert _cosine_sim(y_e3, y_ref) >= 0.99998, (
            f"cos fail N={n} K={k} M={m} policy={policy} use_is={use_is}"
        )
        torch.testing.assert_close(y_e3.float(), y_ref.float(), rtol=2e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 4. MoE W13 / W2 parity across Silver mode-0, Gold mixed, er=0.0, high-ER
# ---------------------------------------------------------------------------


@_SKIP_GPU
@pytest.mark.parametrize(
    ("tag", "n", "k", "use_is", "policy", "er"),
    [
        ("W13_zero", 128, 2816, True, "mode0", 0.0),
        ("W13_silver", 256, 2816, True, "silver", 0.08),
        ("W13_gold", 256, 2816, True, "mixed", 0.18),
        ("W2_silver", 256, 704, False, "silver", 0.08),
        ("W2_gold", 256, 704, False, "mixed", 0.18),
        ("W2_high_er", 128, 704, False, "mode2", 0.85),
    ],
)
def test_w107_moe_silver_mode4_and_gold_parity(
    tag: str, n: int, k: int, use_is: bool, policy: str, er: float
) -> None:
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )

    device = torch.device("cuda:0")
    e_b = 16
    top_k = 4
    rng = np.random.default_rng(1070 + n + k + int(er * 100))
    torch.manual_seed(1070 + n + k)

    q_3d = _sample_v2_grid(e_b * n, k, seed=888 + k, er=er, mode_policy=policy).view(e_b, n, k)
    rs_2d = (torch.rand((e_b, n), dtype=torch.float32) * 0.02 + 0.005).to(device)
    is_2d = (
        (torch.rand((e_b, k), dtype=torch.bfloat16, device=device) * 0.5 + 0.75).contiguous()
        if use_is
        else None
    )
    mp, ev, pb, loc, rs, is_t = pack_escape_int7_v2_moe_for_gpu(
        q_3d, rs_2d, input_scale_2d=is_2d, k_group=256, device=device
    )
    w_f32 = q_3d.to(device=device, dtype=torch.float32) * rs_2d.unsqueeze(2)

    for p in (4, 8, 24, 32, 33, 192):
        m_in = max(1, (p + top_k - 1) // top_k)
        x = (torch.randn((m_in, k), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        slots = torch.from_numpy(rng.integers(0, e_b, size=(p,), dtype=np.int32)).to(device)
        tok_idx = torch.arange(p, dtype=torch.int32, device=device) // top_k

        y = escape_int7_v2_moe_gemm(
            x,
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
        # Exact reference
        x_sel = x[tok_idx.long()]
        if is_t is not None:
            x_sel = x_sel * is_t[slots.long()]
        y_ref = torch.bmm(x_sel.float().unsqueeze(1), w_f32[slots.long()].transpose(1, 2)).squeeze(
            1
        )
        y_ref = y_ref.to(torch.bfloat16)
        assert _cosine_sim(y, y_ref) >= 0.99998, f"MoE cos fail {tag} P={p}"
        torch.testing.assert_close(y.float(), y_ref.float(), rtol=2e-2, atol=2e-3)
