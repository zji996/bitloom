"""Pure-CPU unit tests for W101 BitLoom Bronze algebraic ablations & Astra 3-Word SWAR."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

_BENCH_DIR = str(_REPO_ROOT / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import ablate_bronze_algebraic as bronze  # noqa: E402
from bitloom_core.bitmap import float_to_bf16_u16  # noqa: E402
from bitloom_core.bitmap_fp8 import float_to_fp8_e4m3_u8, fp8_e4m3_u8_to_float  # noqa: E402
from bitloom_core.format_v2 import padded_varstream_byte_len  # noqa: E402
from bitloom_packer.transforms.sinq import sinq_normalize  # noqa: E402

# ---------------------------------------------------------------------------
# Candidate 1: Base-6, 2w7b, FP8-E4M3 nested tail LUTs & physical bpw tests
# ---------------------------------------------------------------------------


def test_base6_triples_bit_exact_roundtrip_and_bounds() -> None:
    rng = np.random.default_rng(101)
    for count in (0, 1, 2, 3, 7, 240, 252, 704, 2560):
        states = rng.integers(0, 6, size=count, dtype=np.int32)
        packed = bronze.pack_base6_triples(states)
        assert len(packed) == (count + 2) // 3
        if packed:
            raw = np.frombuffer(packed, dtype=np.uint8)
            assert int(np.max(raw)) <= 215
        recovered = bronze.unpack_base6_triples(packed, count)
        np.testing.assert_array_equal(recovered, states)

    # Extremes: all 0 and all 5 (ESC)
    for fill in (0, 5):
        arr = np.full(240, fill, dtype=np.int32)
        packed = bronze.pack_base6_triples(arr)
        assert len(packed) == 80
        np.testing.assert_array_equal(bronze.unpack_base6_triples(packed, 240), arr)


def test_2w7b_pairs_bit_exact_roundtrip_all_codeword_classes() -> None:
    # Construct vector explicitly hitting all 6 branching classes:
    # 0..120 (both inner), 121..123 (left esc + right in {-1,0,1}),
    # 124..126 (right esc + left in {-1,0,1}), 127 subtag 0/1/2.
    crafted = np.array(
        [
            -5,
            5,
            0,
            0,
            -3,
            4,  # 0..120
            20,
            -1,
            -40,
            0,
            88,
            1,  # 121..123
            -1,
            -18,
            0,
            12,
            1,
            -64,  # 124..126
            36,
            -5,
            -72,
            4,  # 127 subtag 0 (q0 esc, |q1|>=2)
            -4,
            52,
            5,
            -28,  # 127 subtag 1 (q1 esc, |q0|>=2)
            104,
            -104,
            -6,
            6,  # 127 subtag 2 (both esc)
            7,  # odd trailing element
        ],
        dtype=np.int32,
    )
    main_b, esc_v, aux = bronze.pack_2w7b_pairs_stream(crafted)
    rec = bronze.unpack_2w7b_pairs_stream(main_b, len(crafted), esc_v, aux)
    np.testing.assert_array_equal(rec, crafted)

    # Randomized stress test
    rng = np.random.default_rng(202)
    lut = np.concatenate(
        [np.arange(-5, 6), bronze.build_fp8_tail_lut(5), -bronze.build_fp8_tail_lut(5)]
    )
    rand_row = rng.choice(lut, size=256).astype(np.int32)
    main_b2, esc_v2, aux2 = bronze.pack_2w7b_pairs_stream(rand_row)
    assert len(main_b2) == 112  # 128 pairs * 7 / 8 = 112B (exact 16B aligned)
    rec2 = bronze.unpack_2w7b_pairs_stream(main_b2, 256, esc_v2, aux2)
    np.testing.assert_array_equal(rec2, rand_row)


def test_fp8_e4m3_nested_tail_luts_exact_zero_ulp() -> None:
    for m_in in (2, 3, 5):
        lut = bronze.build_fp8_tail_lut(m_in)
        assert len(lut) == 32
        assert int(lut[0]) == m_in + 1
        assert np.all(np.diff(lut) > 0)
        for v in lut.tolist():
            fp8 = float_to_fp8_e4m3_u8(float(v))
            assert fp8_e4m3_u8_to_float(fp8) == float(v)


def test_candidate1_physical_bpw_includes_k_tail_padding() -> None:
    rng = np.random.default_rng(7)
    # K=704 (Gemma-4 MoE down_proj width): 704 % 240 = 224 -> 3 blocks = 240B -> 2.727 bpw main
    w = rng.laplace(0.0, 0.04, size=(64, 704)).astype(np.float32)
    sinq_res = sinq_normalize(w, num_iters=4)
    res_b6 = bronze.eval_escape_scheme_at_er(w, sinq_res, "base6_b240", er=0.08)
    res_3b = bronze.eval_escape_scheme_at_er(w, sinq_res, "3bit_b256", er=0.04)
    assert res_b6["k_pad_bpw"] > 0.05
    assert res_3b["k_pad_bpw"] > 0.25  # 3*96*8/704 = 3.273 vs 3.000
    assert res_b6["physical_bpw"] > res_b6["main_bpw"]
    assert res_b6["sqnr_db"] > 12.0


# ---------------------------------------------------------------------------
# Candidate 2: H2 / H4 micro-orthogonal transforms & Lloyd-Max
# ---------------------------------------------------------------------------


def test_h2_h4_orthogonality_self_inverse_and_kurtosis_reduction() -> None:
    rng = np.random.default_rng(42)
    # Heavy-tailed Laplace weights (excess kurtosis ~3)
    w = rng.laplace(0.0, 0.05, size=(64, 512)).astype(np.float32)

    w_h2 = bronze.apply_h2_k(w)
    w_h4 = bronze.apply_h4_k(w)
    np.testing.assert_allclose(bronze.apply_h2_k(w_h2), w, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(bronze.apply_h4_k(w_h4), w, rtol=1e-5, atol=1e-6)
    # Parseval energy conservation
    assert np.isclose(
        np.sum(w.astype(np.float64) ** 2), np.sum(w_h2.astype(np.float64) ** 2), rtol=1e-5
    )
    assert np.isclose(
        np.sum(w.astype(np.float64) ** 2), np.sum(w_h4.astype(np.float64) ** 2), rtol=1e-5
    )
    # Central limit smoothing reduces heavy-tail excess kurtosis: k(raw) > k(H2) > k(H4)
    k0 = bronze.excess_kurtosis(w)
    k2 = bronze.excess_kurtosis(w_h2)
    k4 = bronze.excess_kurtosis(w_h4)
    assert k0 > k2 > k4 > 0.0

    # Full micro-rotation suite smoke test
    sinq_res = sinq_normalize(w, num_iters=4)
    suite = bronze.eval_micro_rotation_suite(w, sinq_res, target_bpws=(3.25, 3.40))
    assert suite["h4_lm3"]["sqnr_db"] > 12.0
    assert suite["h4_lm35"]["sqnr_db"] > suite["h4_lm3"]["sqnr_db"]


# ---------------------------------------------------------------------------
# Candidate 3: D4 Checkerboard Lattice nearest-point optimality & shell bounds
# ---------------------------------------------------------------------------


def test_d4_fast_matches_bruteforce_nearest_even_lattice_point() -> None:
    rng = np.random.default_rng(314)
    # Mix random continuous 4D points and tricky half-integer tie-adjacent points
    x_rand = rng.uniform(-6.0, 6.0, size=(500, 4)).astype(np.float32)
    x_edge = np.array(
        [
            [0.5, 0.5, 0.0, 0.0],
            [0.49, 0.51, 0.48, -0.52],
            [1.49, 0.0, 0.0, 0.0],
            [-2.51, 1.49, -0.51, 0.49],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    pts = np.vstack([x_rand, x_edge])
    z_fast = bronze.quantize_d4_fast(pts)

    # Every output must have strictly even coordinate sum
    assert np.all((np.sum(z_fast, axis=1) & 1) == 0)

    # Brute-force verify exact optimality over all Z^4 neighbors within [-2, +2]^4 around floor(x)
    offs = np.array(
        [
            [a, b, c, d]
            for a in (-1, 0, 1, 2)
            for b in (-1, 0, 1, 2)
            for c in (-1, 0, 1, 2)
            for d in (-1, 0, 1, 2)
        ],
        dtype=np.int32,
    )
    for i in range(pts.shape[0]):
        x = pts[i]
        base = np.floor(x).astype(np.int32)
        cands = base[None, :] + offs
        cands = cands[((np.sum(cands, axis=1) & 1) == 0)]
        d_min = float(
            np.min(np.sum((cands.astype(np.float64) - x.astype(np.float64)) ** 2, axis=1))
        )
        d_fast = float(np.sum((z_fast[i].astype(np.float64) - x.astype(np.float64)) ** 2))
        assert d_fast <= d_min + 1e-5


def test_d4_shell_projection_and_suite() -> None:
    rng = np.random.default_rng(99)
    x4 = rng.normal(0.0, 4.0, size=(64, 64, 4)).astype(np.float32)
    for b_vec, (e_max, _pts) in bronze.D4_SHELL_SPECS.items():
        z = bronze._project_d4_to_shell(x4, e_max=e_max)
        assert np.all((np.sum(z, axis=-1) & 1) == 0), f"odd parity for b_vec={b_vec}"
        assert int(np.max(np.sum(z * z, axis=-1))) <= e_max, f"shell overflow for b_vec={b_vec}"

    w = rng.laplace(0.0, 0.04, size=(32, 512)).astype(np.float32)
    sinq_res = sinq_normalize(w, num_iters=4)
    res = bronze.eval_d4_lattice_suite(w, sinq_res, target_bpws=(3.25, 3.60))
    assert res["fixed_shells"]["3.50"]["sqnr_db"] > res["fixed_shells"]["3.00"]["sqnr_db"]
    assert res["d4_12b_escape"]["3.60"]["feasible"] is True
    assert res["d4_12b_escape"]["3.60"]["sqnr_db"] > res["d4_12b_escape"]["3.25"]["sqnr_db"]


# ---------------------------------------------------------------------------
# Candidate 4: Astra 3-Word SWAR 3-bit main-plane bit-exactness & TP slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_astra_3word_32weight_extremes_and_swar_escape_mask(scheme: str) -> None:
    pack_fn = bronze.astra_a_pack_32 if scheme == "A" else bronze.astra_b_pack_32
    unpack_fn = (
        bronze.astra_a_unpack_32_to_4xnib8 if scheme == "A" else bronze.astra_b_unpack_32_to_4xnib8
    )
    mask_fn = (
        bronze.astra_a_swar_escape_mask_nib8
        if scheme == "A"
        else bronze.astra_b_swar_escape_mask_nib8
    )
    dec_fn = bronze._decode_3bit_twos if scheme == "A" else bronze._decode_3bit_signmag

    rng = np.random.default_rng(404)
    cases: list[list[int]] = [
        [0] * 32,  # all zero (zero escape)
        [-4] * 32,  # all escape
        [3] * 32,  # all +3
        [-3] * 32,  # all -3
        [(-4 if i % 2 == 0 else (i % 7) - 3) for i in range(32)],  # alternating escape
        [(-4 if i in (0, 7, 8, 15, 16, 23, 24, 31) else 0) for i in range(32)],  # word boundaries
    ]
    for _ in range(100):
        cases.append(rng.integers(-4, 4, size=32).tolist())

    for vals32 in cases:
        w0, w1, w2 = pack_fn(vals32)
        if all(v == 0 for v in vals32):
            # Critical K-tail zero-padding contract: all-zero logical block packs to (0, 0, 0)
            assert (w0, w1, w2) == (0, 0, 0)
        nibs = unpack_fn(w0, w1, w2)
        reconstructed: list[int] = []
        for g_idx, nib_word in enumerate(nibs):
            em = mask_fn(nib_word)
            for lane in range(8):
                u = (nib_word >> (4 * lane)) & 0xF
                assert u <= 7, f"bit 3 must be 0 in 3-bit nibble, got {u:#x}"
                v_dec = dec_fn(u)
                reconstructed.append(v_dec)
                expected_esc = 1 if vals32[g_idx * 8 + lane] == bronze.ASTRA_3BIT_SENTINEL else 0
                assert ((em >> (4 * lane)) & 1) == expected_esc
                # Non-flag bits in nibble must be 0
                assert ((em >> (4 * lane)) & 0xE) == 0
        assert reconstructed == vals32


def test_astra_gpu_register_bf16_and_fp8_decode_zero_ulp() -> None:
    rng = np.random.default_rng(808)
    # Test exhaustive all-8 values in every lane + random batches
    test_vectors = [[(i + shift) % 8 - 4 for i in range(32)] for shift in range(8)]
    for _ in range(25):
        test_vectors.append(rng.integers(-4, 4, size=32).tolist())

    for vals32 in test_vectors:
        # Scheme A: fused biased unpack -> magic-bias BF16x4 (0-ULP exact incl. +0.0)
        w0, w1, w2 = bronze.astra_a_pack_32(vals32)
        biased_nibs = bronze.astra_a_unpack_32_to_4xnib8_biased(w0, w1, w2)
        raw_nibs = bronze.astra_a_unpack_32_to_4xnib8(w0, w1, w2)
        for g in range(4):
            bf_pair_words = bronze.astra_a_decode8_magic_bf16x4(biased_nibs[g])
            fp8_lo, fp8_hi = bronze.astra_a_decode8_prmt_fp8x4(raw_nibs[g])
            fp8_bytes = [(fp8_lo >> (8 * k)) & 0xFF for k in range(4)] + [
                (fp8_hi >> (8 * k)) & 0xFF for k in range(4)
            ]
            for lane in range(8):
                v = vals32[g * 8 + lane]
                bf_u16 = (bf_pair_words[lane // 2] >> (16 * (lane % 2))) & 0xFFFF
                assert bf_u16 == float_to_bf16_u16(float(v))
                assert fp8_bytes[lane] == float_to_fp8_e4m3_u8(float(v))

        # Scheme B: prmt FP8x4 0-ULP check
        b0, b1, b2 = bronze.astra_b_pack_32(vals32)
        b_nibs = bronze.astra_b_unpack_32_to_4xnib8(b0, b1, b2)
        for g in range(4):
            fp8_lo, fp8_hi = bronze.astra_b_decode8_prmt_fp8x4(b_nibs[g])
            fp8_bytes = [(fp8_lo >> (8 * k)) & 0xFF for k in range(4)] + [
                (fp8_hi >> (8 * k)) & 0xFF for k in range(4)
            ]
            for lane in range(8):
                v = vals32[g * 8 + lane]
                assert fp8_bytes[lane] == float_to_fp8_e4m3_u8(float(v))


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_astra_matrix_roundtrip_all_escape_zero_escape_mixed_and_unaligned_k(scheme: str) -> None:
    rng = np.random.default_rng(909)
    tail_pos = list(bronze.ASTRA_3BIT_TAIL_LUT32)
    tail_all = tail_pos + [-v for v in tail_pos]
    inner_all = list(range(-3, 4))

    # Build matrix with:
    # row 0: zero escapes
    # row 1: 100% escapes (all 5 tail widths triggered across K-blocks: 2/3/4/5/6-bit)
    # rows 2..7: random mix with non-multiple-of-256 K=704 (Gemma-4 MoE down_proj)
    cols = 704
    mat = np.zeros((8, cols), dtype=np.int32)
    mat[0, :] = rng.choice(inner_all, size=cols)
    # Row 1: kb0 uses 2-bit tail (±4,±5), kb1 uses 4-bit (±11), kb2 uses 6-bit (±88)
    mat[1, :256] = rng.choice([-5, -4, 4, 5], size=256)
    mat[1, 256:512] = rng.choice([-11, -8, 9, 11], size=256)
    mat[1, 512:] = rng.choice([-88, -64, 72, 88], size=cols - 512)
    # Rows 2..7: mixed realistic ~15% escapes
    for r in range(2, 8):
        vals = rng.choice(inner_all, size=cols)
        esc_mask = rng.random(cols) < 0.15
        vals[esc_mask] = rng.choice(tail_all, size=int(np.sum(esc_mask)))
        mat[r, :] = vals

    pack = bronze.pack_astra_3bit_matrix(mat, scheme=scheme, k_group=256)
    assert len(pack.main_plane) == 8 * 3 * 96  # 8 rows * 3 k-blocks * 96B
    assert len(pack.escape_stream) == padded_varstream_byte_len(pack.escape_logical_bytes)
    # Guard word tail strictly zero
    assert all(b == 0 for b in pack.escape_stream[pack.escape_logical_bytes :])
    # Verify adaptive modes actually selected 2-bit (0), 4-bit (2), 6-bit (4) on row 1
    assert pack.block_mode(3) == 0  # kb0 of row 1 -> 2-bit
    assert pack.block_mode(4) == 2  # kb1 of row 1 -> 4-bit
    assert pack.block_mode(5) == 4  # kb2 of row 1 -> 6-bit

    rec = bronze.unpack_astra_3bit_matrix(pack)
    np.testing.assert_array_equal(rec, mat)


@pytest.mark.parametrize("scheme", ["A", "B"])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_astra_zero_unpack_tp_slicing_along_n_and_k(scheme: str, tp_size: int) -> None:
    """Strictly verify zero-unpack TP=2 / TP=4 slicing along N (rows) and K (cols)."""
    rng = np.random.default_rng(1000 + tp_size)
    rows = 16  # divisible by 2 and 4
    cols = 1024  # 4 k-blocks of 256 -> divisible by 2*256 and 4*256
    tail_vals = list(bronze.ASTRA_3BIT_TAIL_LUT32) + [-v for v in bronze.ASTRA_3BIT_TAIL_LUT32]
    mat = rng.integers(-3, 4, size=(rows, cols), dtype=np.int32)
    esc_mask = rng.random((rows, cols)) < 0.12
    mat[esc_mask] = rng.choice(tail_vals, size=int(np.sum(esc_mask)))
    # Force one full-escape row and one zero-escape row to stress TP shard boundaries
    mat[0, :] = 0
    mat[rows - 1, :] = rng.choice([-88, -12, 4, 36, 88], size=cols)

    pack = bronze.pack_astra_3bit_matrix(mat, scheme=scheme, k_group=256)

    # Column-Parallel TP along N (row shards)
    n_chunk = rows // tp_size
    for rank in range(tp_size):
        r0 = rank * n_chunk
        r1 = (rank + 1) * n_chunk
        shard = bronze.slice_astra_3bit_n(pack, r0, r1)
        # Verify zero-unpack direct main_plane byte identity
        row_bytes = pack.num_k_blocks * pack.bytes_per_block
        assert shard.main_plane == pack.main_plane[r0 * row_bytes : r1 * row_bytes]
        assert len(shard.escape_stream) == padded_varstream_byte_len(shard.escape_logical_bytes)
        np.testing.assert_array_equal(bronze.unpack_astra_3bit_matrix(shard), mat[r0:r1, :])

    # Row-Parallel TP along K (k_group-aligned column shards)
    k_chunk = cols // tp_size
    for rank in range(tp_size):
        c0 = rank * k_chunk
        c1 = (rank + 1) * k_chunk
        shard = bronze.slice_astra_3bit_k(pack, c0, c1)
        assert shard.rows == rows
        assert shard.cols == k_chunk
        assert len(shard.escape_stream) == padded_varstream_byte_len(shard.escape_logical_bytes)
        np.testing.assert_array_equal(bronze.unpack_astra_3bit_matrix(shard), mat[:, c0:c1])


def test_gpu_instruction_comparison_budget_sanity() -> None:
    gpu = bronze.gpu_instruction_comparison()
    for key in (
        "baseline_4bit_nibble",
        "astra_3bit_scheme_a_interleaved_twos",
        "astra_3bit_scheme_b_linear_signmag",
        "base6_radix_3in1B",
        "joint_2w7b_11x11",
        "d4_lattice_12bit_shell",
    ):
        assert key in gpu
    # Scheme A must strictly beat Scheme B on both BF16 & FP8 decode PTX
    a = gpu["astra_3bit_scheme_a_interleaved_twos"]
    b = gpu["astra_3bit_scheme_b_linear_signmag"]
    base = gpu["baseline_4bit_nibble"]
    assert a["decode_bf16x4_noesc_ptx"] < b["decode_bf16x4_noesc_ptx"]
    assert a["decode_fp8x4_noesc_ptx"] < b["decode_fp8x4_noesc_ptx"]
    # Scheme A FP8 decode via single 8-byte prmt.b32 is faster than 4-bit baseline
    assert a["decode_fp8x4_noesc_ptx"] < base["decode_fp8x4_noesc_ptx"]
    # BF16 delta overhead over 4-bit baseline is tiny (+2.25 PTX / 8w)
    assert abs((a["decode_bf16x4_noesc_ptx"] - base["decode_bf16x4_noesc_ptx"]) - 2.25) < 1e-6
