"""Tests for W064 zero-format-change wins: C-convex RD water-filling, s_i*, and LUT-free esc6."""

from __future__ import annotations

import heapq
import importlib.util
import math
import struct
from pathlib import Path

import numpy as np
import pytest
from bitloom_core.bitpack import (
    ESCAPE_INT7_LUT6,
    encode_escape_int7_lut6_index,
    unpack_escape_int6_matrix,
)
from bitloom_packer.analyzers.entropy import compute_sqnr_db
from bitloom_packer.encoders.checkpoint import (
    dequantize_packed_tensors,
    export_packed_layer,
    pack_model_dir,
)
from bitloom_packer.encoders.escape_int6 import (
    dequantize_escape_int6,
    quantize_escape_int6,
    quantize_to_escape_grid_numpy,
)
from bitloom_packer.encoders.moe_checkpoint import export_packed_moe_layer
from bitloom_packer.encoders.rd_waterfill import (
    WATERFILL_ER_GRID,
    WATERFILL_GLOBAL_MULTS,
    _solve_convex_waterfill_numpy,
    closed_form_row_scales_numpy,
    quantize_escape_rd_waterfill_numpy,
)
from bitloom_packer.safetensors_io import write_safetensors_file

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_heterogeneous_weight(seed: int, shape: tuple[int, int]) -> np.ndarray:
    """Create a realistic heavy-tail matrix with strong cross-row and cross-col variance."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    row_mult = rng.lognormal(mean=0.0, sigma=0.75, size=(rows, 1))
    col_mult = rng.lognormal(mean=0.0, sigma=0.45, size=(1, cols))
    # Mix some heavy-tail rows (student-t / Laplace with spikes) and smoother rows.
    base = rng.laplace(scale=0.3, size=shape)
    spike_rows = rng.choice(rows, size=max(1, rows // 8), replace=False)
    for r in spike_rows:
        spike_cols = rng.choice(cols, size=max(1, cols // 64), replace=False)
        base[r, spike_cols] *= 6.0
    return (base * row_mult * col_mult).astype(np.float32)


def _reference_lower_convex_hull(
    points: list[tuple[int, float, int]],
) -> list[tuple[int, float, int]]:
    best_by_e: dict[int, tuple[float, int]] = {}
    for e_cnt, dist, idx in points:
        if e_cnt not in best_by_e or dist < best_by_e[e_cnt][0]:
            best_by_e[e_cnt] = (dist, idx)
    ordered = [(e, d, idx) for e, (d, idx) in sorted(best_by_e.items())]
    monotone = [ordered[0]]
    for pt in ordered[1:]:
        if pt[1] < monotone[-1][1]:
            monotone.append(pt)
    hull: list[tuple[int, float, int]] = []
    for pt in monotone:
        while len(hull) >= 2:
            e1, d1, _ = hull[-2]
            e2, d2, _ = hull[-1]
            e3, d3, _ = pt
            if (d1 - d2) * (e3 - e2) <= (d2 - d3) * (e2 - e1):
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def _reference_heap_waterfill(e_mat: np.ndarray, d_mat: np.ndarray, e_budget: int) -> np.ndarray:
    n_rows, m_cands = e_mat.shape
    hulls = []
    chosen_pos = [0] * n_rows
    cur_e = 0
    heap: list[tuple[float, int, int, int]] = []
    for i in range(n_rows):
        h = _reference_lower_convex_hull(
            [(int(e_mat[i, m]), float(d_mat[i, m]), m) for m in range(m_cands)]
        )
        hulls.append(h)
        cur_e += h[0][0]
        if len(h) > 1:
            de = h[1][0] - h[0][0]
            dd = h[0][1] - h[1][1]
            heapq.heappush(heap, (-(dd / de), i, 1, de))
    while heap:
        _, i, next_k, de = heapq.heappop(heap)
        if cur_e + de <= e_budget:
            chosen_pos[i] = next_k
            cur_e += de
            h = hulls[i]
            if next_k + 1 < len(h):
                de2 = h[next_k + 1][0] - h[next_k][0]
                dd2 = h[next_k][1] - h[next_k + 1][1]
                heapq.heappush(heap, (-(dd2 / de2), i, next_k + 1, de2))
    return np.array([hulls[i][chosen_pos[i]][2] for i in range(n_rows)], dtype=np.int64)


# ---------------------------------------------------------------------------
# Deliverable 1: Closed-form s_i* & C-convex Water-filling (CPU NumPy)
# ---------------------------------------------------------------------------


def test_closed_form_row_scales_strictly_non_inferior_every_row() -> None:
    w = _make_heterogeneous_weight(seed=101, shape=(128, 256))
    # Include degenerate rows: all-zero row, tiny-norm row, single-spike row.
    w[0, :] = 0.0
    w[1, :] = 1e-18
    w[2, :] = 0.0
    w[2, 17] = 3.5

    cs = np.linspace(0.5, 2.0, 256, dtype=np.float32)
    u = w / cs[None, :]
    row_max = np.max(np.abs(u), axis=1)
    min_step = np.where(row_max > 0.0, row_max / 120.0, 1.0).astype(np.float32)
    q_val = np.quantile(np.abs(u), 0.82, axis=1).astype(np.float32)
    s0 = np.maximum(np.where(q_val > 0.0, q_val / 7.5, min_step), min_step).astype(np.float32)
    q = quantize_to_escape_grid_numpy(u / s0[:, None], logical_bits=7, escape_value_bits=6)

    s_opt, min_red = closed_form_row_scales_numpy(w, q, cs, s0)
    assert min_red >= 0.0
    assert np.all(np.isfinite(s_opt))
    assert np.all(s_opt > 0.0)
    assert s_opt[0] == s0[0]  # all-zero row preserves fallback

    w64 = w.astype(np.float64)
    cq64 = q.astype(np.float64) * cs.astype(np.float64)[None, :]
    d0 = np.sum((w64 - s0.astype(np.float64)[:, None] * cq64) ** 2, axis=1)
    d1 = np.sum((w64 - s_opt.astype(np.float64)[:, None] * cq64) ** 2, axis=1)
    assert np.all(d1 <= d0)
    assert float(np.sum(d1)) < float(np.sum(d0))


def test_convex_waterfill_solver_matches_reference_hull_heap() -> None:
    rng = np.random.default_rng(2026)
    n_rows, m_cands = 128, 17
    e_mat = np.sort(rng.integers(0, 120, size=(n_rows, m_cands), dtype=np.int64), axis=1)
    # Monotonically decreasing noisy convex distortion curves per row
    slopes = np.sort(rng.uniform(0.05, 5.0, size=(n_rows, m_cands)), axis=1)[:, ::-1]
    d_mat = np.zeros((n_rows, m_cands), dtype=np.float64)
    d_mat[:, 0] = rng.uniform(500.0, 1200.0, size=n_rows)
    for m in range(1, m_cands):
        de = (e_mat[:, m] - e_mat[:, m - 1]).astype(np.float64)
        d_mat[:, m] = np.maximum(1.0, d_mat[:, m - 1] - slopes[:, m] * de)
    # Inject a few non-convex interior bumps to ensure lower convex hull filtering works
    d_mat[:, 5] += 25.0

    e_budget = int(np.mean(e_mat) * n_rows)
    sel_fast = _solve_convex_waterfill_numpy(e_mat, d_mat, e_budget)
    sel_ref = _reference_heap_waterfill(e_mat, d_mat, e_budget)

    rows = np.arange(n_rows)
    tot_e_fast = int(e_mat[rows, sel_fast].sum())
    tot_d_fast = float(d_mat[rows, sel_fast].sum())
    tot_d_ref = float(d_mat[rows, sel_ref].sum())

    assert tot_e_fast <= e_budget
    assert abs(tot_d_fast - tot_d_ref) / max(tot_d_ref, 1e-12) < 1e-3


@pytest.mark.parametrize("escape_target", [0.0, 0.005, 0.12, 0.18])
@pytest.mark.parametrize(
    ("logical_bits", "escape_value_bits"),
    [(7, 6), (7, 8), (6, 8)],
)
def test_rd_waterfill_respects_budget_zero_clipping_and_v1_roundtrip(
    escape_target: float,
    logical_bits: int,
    escape_value_bits: int,
) -> None:
    w = _make_heterogeneous_weight(seed=77, shape=(96, 256))
    w[5, :] = 0.0  # degenerate zero row

    enc_rd = quantize_escape_int6(
        w,
        logical_bits=logical_bits,
        escape_target=escape_target,
        use_sinq=True,
        escape_value_bits=escape_value_bits,
        rd_waterfill=True,
    )
    e_budget = int(math.floor(escape_target * w.size))
    assert enc_rd.pack.num_escapes <= e_budget

    # Bit-exact v1 bitstream unpack roundtrip
    q_unpacked = np.asarray(unpack_escape_int6_matrix(enc_rd.pack), dtype=np.int32)
    q_max = (
        120 if (logical_bits == 7 and escape_value_bits == 6) else ((1 << (logical_bits - 1)) - 1)
    )
    assert int(np.max(np.abs(q_unpacked))) <= q_max
    if escape_target == 0.0:
        assert enc_rd.pack.num_escapes == 0
        assert int(np.max(np.abs(q_unpacked))) <= 7

    recon = dequantize_escape_int6(enc_rd)
    assert compute_sqnr_db(w, recon) == pytest.approx(enc_rd.sqnr_db, rel=1e-6)
    np.testing.assert_array_equal(recon[5, :], np.zeros(256, dtype=np.float32))


def test_rd_waterfill_beats_legacy_uniform_quantile_at_matched_or_lower_bpw() -> None:
    w = _make_heterogeneous_weight(seed=31415, shape=(256, 512))
    enc_old = quantize_escape_int6(
        w,
        logical_bits=7,
        escape_target=0.18,
        use_sinq=True,
        escape_value_bits=6,
        rd_waterfill=False,
    )
    enc_new = quantize_escape_int6(
        w, logical_bits=7, escape_target=0.18, use_sinq=True, escape_value_bits=6, rd_waterfill=True
    )

    assert len(WATERFILL_ER_GRID) + 1 + len(WATERFILL_GLOBAL_MULTS) == 17
    assert enc_new.pack.num_escapes <= int(math.floor(0.18 * w.size))
    assert abs(enc_new.effective_bpw_esc6 - enc_old.effective_bpw_esc6) < 0.01
    assert enc_new.sqnr_db >= enc_old.sqnr_db + 0.15


def test_checkpoint_and_moe_default_rd_waterfill_and_ablation_switch(tmp_path: Path) -> None:
    w = _make_heterogeneous_weight(seed=888, shape=(128, 256))
    exp_default = export_packed_layer(
        "model.layers.0.self_attn.o_proj.weight",
        w,
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
        device="cpu",
    )
    exp_legacy = export_packed_layer(
        "model.layers.0.self_attn.o_proj.weight",
        w,
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
        device="cpu",
        rd_waterfill=False,
    )
    assert exp_default.num_escapes <= int(math.floor(0.18 * w.size))
    assert exp_default.sqnr_db > exp_legacy.sqnr_db
    recon = dequantize_packed_tensors(
        exp_default.prefix,
        exp_default.tensors,
        rows=exp_default.rows,
        cols=exp_default.cols,
        k_group=256,
        escape_value_bits=6,
    )
    assert compute_sqnr_db(w, recon) == pytest.approx(exp_default.sqnr_db, rel=1e-5)

    # Verify pack_model_dir passes rd_waterfill cleanly
    st_in = tmp_path / "src.safetensors"
    write_safetensors_file(st_in, {"model.layers.0.self_attn.o_proj.weight": w})
    m_rd = pack_model_dir(
        st_in,
        tmp_path / "out_rd",
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
        output_format="safetensors",
        device="cpu",
    )
    m_leg = pack_model_dir(
        st_in,
        tmp_path / "out_leg",
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
        output_format="safetensors",
        device="cpu",
        rd_waterfill=False,
    )
    assert m_rd["layers"][0]["sqnr_db"] > m_leg["layers"][0]["sqnr_db"]

    # Verify MoE export default & toggle on CPU
    w13 = np.stack([_make_heterogeneous_weight(900 + e, (64, 128)) for e in range(4)], axis=0)
    w2 = np.stack([_make_heterogeneous_weight(950 + e, (128, 32)) for e in range(4)], axis=0)
    moe_rd = export_packed_moe_layer(
        "layers.0.mlp",
        w13,
        w2,
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
        k_group=128,
        device="cpu",
    )
    assert moe_rd.w13_num_escapes <= 4 * int(math.floor(0.18 * 64 * 128))
    assert moe_rd.w2_num_escapes <= 4 * int(math.floor(0.18 * 128 * 32))


# ---------------------------------------------------------------------------
# Deliverable 2: 64/64 esc6 LUT-free bit isomorphism + static CUDA source audit
# ---------------------------------------------------------------------------


def _fp8_e4m3_to_float(bits: int) -> float:
    sign = -1.0 if (bits & 0x80) else 1.0
    exp = (bits >> 3) & 0x0F
    mant = bits & 0x07
    assert exp != 0 and not (exp == 15 and mant == 7)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def test_esc6_lutfree_64_of_64_bit_isomorphism_and_ptx_formula() -> None:
    assert len(ESCAPE_INT7_LUT6) == 64
    for u in range(64):
        expected_val = float(ESCAPE_INT7_LUT6[u])
        assert encode_escape_int7_lut6_index(int(expected_val)) == u

        # 1. Brief formula: FP8-E4M3 and BF16 exact bit construction
        neg = (u >> 5) ^ 1
        j = (u & 31) ^ ((0 - neg) & 31)
        fp8_bits = (neg << 7) | (0x50 + j)
        bf16_bits = (neg << 15) | (0x4100 + (j << 4))

        assert _fp8_e4m3_to_float(fp8_bits) == expected_val
        bf16_as_f32 = struct.unpack("<f", struct.pack("<I", bf16_bits << 16))[0]
        assert bf16_as_f32 == expected_val

        # 2. PTX 2-op mod-2^32 FP32/BF16 formula used in escape_int6_kernels.cuh
        fb = (0x3F000000 + (u << 20)) & 0xFFFFFFFF
        if fb < 0x41000000:
            fb = (0x01F00000 - fb) & 0xFFFFFFFF
        assert (fb & 0x000FFFFF) == 0
        assert (fb >> 16) == bf16_bits
        assert struct.unpack("<f", struct.pack("<I", fb))[0] == expected_val


def test_cuda_csrc_has_zero_constant_lut_and_retains_alu_helpers() -> None:
    esc6_dir = REPO_ROOT / "packages" / "kernels" / "csrc" / "escape_int6"
    afp8_dir = REPO_ROOT / "packages" / "kernels" / "csrc" / "afp8_prefill"
    if not esc6_dir.is_dir() or not afp8_dir.is_dir():
        pytest.skip("packages/kernels/csrc/ absent in Open-Core public export")

    esc6_files = sorted([*esc6_dir.glob("*.cuh"), *esc6_dir.glob("*.cu")])
    afp8_files = sorted([*afp8_dir.glob("*.cuh"), *afp8_dir.glob("*.cu")])
    assert esc6_files
    assert afp8_files
    for path in (*esc6_files, *afp8_files):
        src = path.read_text(encoding="utf-8")
        assert "kEsc6Lut" not in src, f"Constant-memory LUT `kEsc6Lut` found in {path.name}"
        assert "__constant__" not in src, f"Unexpected __constant__ table found in {path.name}"

    # afp8_prefill stays pure ALU; escape_int6 retains pure-ALU cold helper + 256B SMEM s_lut64
    # (W064 Gate 2 ruling: SM86 s_lut64 offloads decode to the LSU pipe, beating ALU by 10-23%).
    afp8_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(afp8_dir.glob("*.cuh")))
    assert "afp8_esc6_lut7_code_to_e4m3_alu" in afp8_src
    esc6_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(esc6_dir.glob("*.cuh")))
    assert "esc6_lut7_f32_bits" in esc6_src
    assert "s_lut64" in esc6_src


# ---------------------------------------------------------------------------
# Optional PyTorch / CUDA Parity Tests (run when torch + CUDA are installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
def test_rd_waterfill_torch_matches_numpy_and_strict_non_inferior() -> None:
    import torch  # type: ignore[import-not-found]
    from bitloom_packer.encoders.rd_waterfill import (
        closed_form_row_scales_torch,
        quantize_escape_rd_waterfill_torch,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    w_np = _make_heterogeneous_weight(seed=4242, shape=(128, 256))
    cs_np = np.linspace(0.6, 1.8, 256, dtype=np.float32)

    q_np, s_np = quantize_escape_rd_waterfill_numpy(
        w_np, cs_np, logical_bits=7, escape_target=0.18, escape_value_bits=6
    )
    q_t, s_t = quantize_escape_rd_waterfill_torch(
        torch.from_numpy(w_np).to(device),
        torch.from_numpy(cs_np).to(device),
        logical_bits=7,
        escape_target=0.18,
        escape_value_bits=6,
    )
    q_t_np = q_t.cpu().numpy().astype(np.int32)
    s_t_np = s_t.cpu().numpy().astype(np.float32)

    e_budget = int(math.floor(0.18 * w_np.size))
    assert int(np.sum(np.abs(q_t_np) >= 8)) <= e_budget
    sqnr_np = compute_sqnr_db(w_np, (q_np.astype(np.float32) * s_np[:, None]) * cs_np[None, :])
    sqnr_t = compute_sqnr_db(w_np, (q_t_np.astype(np.float32) * s_t_np[:, None]) * cs_np[None, :])
    assert abs(sqnr_t - sqnr_np) < 0.05

    # Closed-form s_i* torch vs numpy parity
    s0_t = torch.from_numpy(s_np * 1.07).to(device)
    s_cf_t = (
        closed_form_row_scales_torch(
            torch.from_numpy(w_np).to(device),
            torch.from_numpy(q_np.astype(np.float32)).to(device),
            torch.from_numpy(cs_np).to(device),
            s0_t,
        )
        .cpu()
        .numpy()
    )
    s_cf_np, min_red = closed_form_row_scales_numpy(w_np, q_np, cs_np, s_np * 1.07)
    assert min_red >= 0.0
    np.testing.assert_allclose(s_cf_t, s_cf_np, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in lightweight CPU .venv")
def test_cuda_lutfree_esc6_exhaustive_64_codes_0ulp() -> None:
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu
    from bitloom_kernels.ops import ensure_escape_int6_ops_registered, escape_int6_gemm

    device = torch.device("cuda:0")
    ensure_escape_int6_ops_registered()

    # Construct a [64, 256] weight matrix containing every single one of the 64 esc6 LUT7 codes
    # plus all 15 normal [-7..7] values, with unit row_scale=1.0, and probe with an identity basis
    # of BF16 one-hot activations across M=1, 4, 8, 16, 64!
    lut = torch.tensor(ESCAPE_INT7_LUT6, dtype=torch.int8, device=device)
    q = torch.zeros((64, 256), dtype=torch.int8, device=device)
    for r in range(64):
        # Place all 64 LUT codes in cols [0..63] rotated by r, normal values in [64..78]
        q[r, :64] = torch.roll(lut, shifts=r)
        q[r, 64:79] = torch.arange(-7, 8, dtype=torch.int8, device=device)
    scales = torch.ones((64,), dtype=torch.float32, device=device)
    packed = pack_escape_int6_for_gpu(q, scales, logical_bits=7, k_group=256, escape_value_bits=6)
    w_bf16 = q.to(torch.bfloat16)

    # Probe exact decoded weights column-by-column via one-hot activations (exact sums -> 0-ULP!).
    eye_k = torch.zeros((80, 256), dtype=torch.bfloat16, device=device)
    eye_k[torch.arange(80, device=device), torch.arange(80, device=device)] = 1.0
    for m in (1, 4, 8, 16, 64):
        x = eye_k[:m].contiguous()
        y_gpu = escape_int6_gemm(x, packed)
        y_ref = (x.float() @ w_bf16.float().T).to(torch.bfloat16)
        assert torch.equal(y_gpu, y_ref), (
            f"0-ULP mismatch at M={m}: max_diff={(y_gpu - y_ref).abs().max()}"
        )
