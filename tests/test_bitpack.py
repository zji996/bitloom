"""Bit-exact roundtrip and block-slicing tests for bitloom_core.bitpack (1D GPU block oracle)."""

from __future__ import annotations

import random

import pytest
from bitloom_core.bitpack import (
    ESCAPE_INT7_LUT6,
    ESCAPE_INT7_POS_LUT32,
    EscapeInt6BlockPack,
    expected_esc6_bytes,
    pack_escape_int6_matrix,
    slice_escape_int6_blocks_k,
    slice_escape_int6_blocks_n,
    unpack_escape_int6_matrix,
)


@pytest.mark.parametrize(
    ("rows", "cols", "k_group", "logical_bits"),
    [
        (4, 128, 128, 6),
        (7, 13, 128, 6),  # non-divisible K tail & odd element count
        (16, 256, 256, 7),
        (19, 259, 256, 7),  # multi-block K tail padding
        (33, 512, 256, 6),
    ],
)
def test_escape_int6_bit_exact_roundtrip_and_layout(
    rows: int, cols: int, k_group: int, logical_bits: int
) -> None:
    rng = random.Random(rows * 1000 + cols * 7 + k_group + logical_bits)
    q_max = (1 << (logical_bits - 1)) - 1
    matrix = [
        [
            rng.randint(-q_max, q_max) if rng.random() < 0.18 else rng.randint(-7, 7)
            for _ in range(cols)
        ]
        for _ in range(rows)
    ]
    pack = pack_escape_int6_matrix(matrix, k_group=k_group, logical_bits=logical_bits)
    assert isinstance(pack, EscapeInt6BlockPack)
    num_kb = (cols + k_group - 1) // k_group
    assert len(pack.main_plane) == rows * num_kb * (k_group // 2)
    assert len(pack.block_escape_offsets) == rows * num_kb + 1
    assert pack.block_escape_offsets[0] == 0
    assert pack.block_escape_offsets[-1] == len(pack.escape_values)

    recovered = unpack_escape_int6_matrix(pack)
    assert recovered == matrix


def test_escape_int6_extremes_empty_zero_and_all_escape() -> None:
    empty_pack = pack_escape_int6_matrix([], k_group=256, logical_bits=7)
    assert empty_pack.main_plane == b""
    assert empty_pack.escape_values == b""
    assert empty_pack.block_escape_offsets == (0,)
    assert unpack_escape_int6_matrix(empty_pack) == []

    all_normal = [[(r + c) % 15 - 7 for c in range(260)] for r in range(8)]
    p_norm = pack_escape_int6_matrix(all_normal, k_group=128)
    assert p_norm.num_escapes == 0
    assert p_norm.escape_rate == 0.0
    assert len(p_norm.block_escape_offsets) == 8 * 3 + 1
    assert unpack_escape_int6_matrix(p_norm) == all_normal

    all_escaped = [[31 if (r + c) % 2 == 0 else -31 for c in range(135)] for r in range(6)]
    p_esc = pack_escape_int6_matrix(all_escaped, k_group=128)
    assert p_esc.num_escapes == 6 * 135
    assert p_esc.escape_rate == 1.0
    assert p_esc.block_escape_offsets[-1] == 6 * 135
    assert unpack_escape_int6_matrix(p_esc) == all_escaped


def test_escape_int6_rejects_out_of_range_and_bad_k_group() -> None:
    with pytest.raises(ValueError, match="exceeds logical INT6"):
        pack_escape_int6_matrix([[32, 0], [0, -1]], logical_bits=6)

    with pytest.raises(ValueError, match="k_group"):
        pack_escape_int6_matrix([[1, 0], [0, -1]], k_group=64)

    # Logical INT7 allows [-63, 63]
    p7 = pack_escape_int6_matrix([[63, -63], [8, -8]], k_group=256, logical_bits=7)
    assert unpack_escape_int6_matrix(p7) == [[63, -63], [8, -8]]


def test_slice_escape_int6_blocks_n_and_k_zero_unpack() -> None:
    rng = random.Random(20261210)
    rows, cols, k_group = 14, 650, 256  # 3 K-blocks: [0..256), [256..512), [512..650)
    matrix = [
        [rng.randint(-63, 63) if rng.random() < 0.2 else rng.randint(-7, 7) for _ in range(cols)]
        for _ in range(rows)
    ]
    full_pack = pack_escape_int6_matrix(matrix, k_group=k_group, logical_bits=7)

    # Column-Parallel (N-axis) TP=2 slicing matches repacking each row shard byte-for-byte
    top_half = slice_escape_int6_blocks_n(full_pack, 0, 7)
    bot_half = slice_escape_int6_blocks_n(full_pack, 7, 14)
    assert top_half == pack_escape_int6_matrix(matrix[:7], k_group=k_group, logical_bits=7)
    assert bot_half == pack_escape_int6_matrix(matrix[7:], k_group=k_group, logical_bits=7)
    assert unpack_escape_int6_matrix(top_half) == matrix[:7]
    assert unpack_escape_int6_matrix(bot_half) == matrix[7:]

    # Row-Parallel (K-block-aligned) slicing matches repacking each column shard byte-for-byte
    left_k = slice_escape_int6_blocks_k(full_pack, 0, 256)
    mid_k = slice_escape_int6_blocks_k(full_pack, 256, 512)
    tail_k = slice_escape_int6_blocks_k(full_pack, 512, 650)
    assert left_k == pack_escape_int6_matrix(
        [r[:256] for r in matrix], k_group=k_group, logical_bits=7
    )
    assert mid_k == pack_escape_int6_matrix(
        [r[256:512] for r in matrix], k_group=k_group, logical_bits=7
    )
    assert tail_k == pack_escape_int6_matrix(
        [r[512:650] for r in matrix], k_group=k_group, logical_bits=7
    )

    with pytest.raises(ValueError, match="divisible by k_group"):
        slice_escape_int6_blocks_k(full_pack, 64, 256)


def _is_exact_fp8_e4m3_integer(val: int) -> bool:
    """Return True iff integer ``val`` is 0-ULP representable in OCP FP8 E4M3 (bias=7)."""
    if val == 0:
        return True
    mag = abs(val)
    # Remove trailing powers of two; odd significand must fit in 1 + 3 mantissa bits (<= 15)
    shift = (mag & -mag).bit_length() - 1
    odd = mag >> shift
    exp_unbiased = mag.bit_length() - 1
    # Biased exponent in [1..15] (max finite E4M3 integer is 448 = 1.75 * 2^8 -> unbiased exp 8)
    return odd <= 15 and -6 <= exp_unbiased <= 8


def test_escape_int7_lut6_fp8_e4m3_exact_grid_invariants() -> None:
    expected_pos = (
        tuple(range(8, 16, 1))
        + tuple(range(16, 32, 2))
        + tuple(range(32, 64, 4))
        + tuple(range(64, 128, 8))
    )
    assert ESCAPE_INT7_POS_LUT32 == expected_pos
    assert len(ESCAPE_INT7_LUT6) == 64
    for i in range(64):
        v = ESCAPE_INT7_LUT6[i]
        assert -120 <= v <= 120
        assert abs(v) >= 8
        assert ESCAPE_INT7_LUT6[63 - i] == -v
        if i + 1 < 64:
            assert v < ESCAPE_INT7_LUT6[i + 1]

    # Every inner [-7..7] + outer 64-entry LUT codeword is 100% int8 AND 0-ULP FP8 E4M3!
    for v in (*range(-7, 8), *ESCAPE_INT7_LUT6):
        assert -128 <= v <= 127
        assert _is_exact_fp8_e4m3_integer(v), f"{v} is not exact in FP8 E4M3"


@pytest.mark.parametrize("logical_bits", [6, 7])
@pytest.mark.parametrize("k_group", [128, 256])
@pytest.mark.parametrize(("rows", "cols"), [(4, 128), (7, 13), (19, 259), (33, 512)])
def test_escape_int6_esc6_bit_exact_roundtrip_and_4b_alignment(
    rows: int,
    cols: int,
    k_group: int,
    logical_bits: int,
) -> None:
    rng = random.Random(9000 + rows * 100 + cols * 7 + k_group + logical_bits)
    esc_pool = (
        tuple(range(-32, -7)) + tuple(range(8, 32)) if logical_bits == 6 else ESCAPE_INT7_LUT6
    )
    matrix = [
        [rng.choice(esc_pool) if rng.random() < 0.22 else rng.randint(-7, 7) for _ in range(cols)]
        for _ in range(rows)
    ]
    pack = pack_escape_int6_matrix(
        matrix,
        k_group=k_group,
        logical_bits=logical_bits,
        escape_value_bits=6,
    )
    assert pack.escape_value_bits == 6
    assert len(pack.escape_values) == expected_esc6_bytes(pack.num_escapes)
    assert len(pack.escape_values) % 4 == 0
    assert pack.block_escape_offsets[-1] == pack.num_escapes
    assert unpack_escape_int6_matrix(pack) == matrix
    if pack.num_escapes > 0:
        assert pack.effective_bpw() < pack.effective_bpw(escape_value_bits=8)


def test_escape_int6_esc6_all_tail_remainders_and_lut_snapping() -> None:
    # Exercise escape counts E in 0..33 (covering 3B/4B/16B boundaries E=0,1,4,5,6,10,11,16,21,22)
    for num_esc in range(34):
        row = [ESCAPE_INT7_LUT6[(i * 7) % 64] for i in range(num_esc)] + [
            (i % 15) - 7 for i in range(40 - num_esc)
        ]
        pack7 = pack_escape_int6_matrix([row], k_group=128, logical_bits=7, escape_value_bits=6)
        assert pack7.num_escapes == num_esc
        assert len(pack7.escape_values) == expected_esc6_bytes(num_esc)
        assert unpack_escape_int6_matrix(pack7) == [row]

        row6 = [(-32 if i % 2 == 0 else 31) for i in range(num_esc)] + [0] * (40 - num_esc)
        pack6 = pack_escape_int6_matrix([row6], k_group=128, logical_bits=6, escape_value_bits=6)
        assert pack6.num_escapes == num_esc
        assert unpack_escape_int6_matrix(pack6) == [row6]

    # Off-LUT integers in [-120, 120] snap deterministically to nearest LUT entry
    off_lut = [[17, -17, 63, -63, 119, -119, 0, 7, -7]]
    p_snap = pack_escape_int6_matrix(off_lut, k_group=128, logical_bits=7, escape_value_bits=6)
    snapped = unpack_escape_int6_matrix(p_snap)
    assert snapped == [[18, -18, 64, -64, 120, -120, 0, 7, -7]]
    assert (
        pack_escape_int6_matrix(snapped, k_group=128, logical_bits=7, escape_value_bits=6) == p_snap
    )

    with pytest.raises(ValueError, match="exceeds logical INT7"):
        pack_escape_int6_matrix([[121, 0]], logical_bits=7, escape_value_bits=6)
    with pytest.raises(ValueError, match="exceeds logical INT6"):
        pack_escape_int6_matrix([[-33, 0]], logical_bits=6, escape_value_bits=6)


@pytest.mark.parametrize("logical_bits", [6, 7])
def test_slice_escape_int6_blocks_n_and_k_esc6(logical_bits: int) -> None:
    rng = random.Random(20261211 + logical_bits)
    rows, cols, k_group = 14, 650, 256
    esc_pool = (
        tuple(range(-32, -7)) + tuple(range(8, 32)) if logical_bits == 6 else ESCAPE_INT7_LUT6
    )
    matrix = [
        [rng.choice(esc_pool) if rng.random() < 0.2 else rng.randint(-7, 7) for _ in range(cols)]
        for _ in range(rows)
    ]
    full_pack = pack_escape_int6_matrix(
        matrix, k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )

    top_half = slice_escape_int6_blocks_n(full_pack, 0, 7)
    bot_half = slice_escape_int6_blocks_n(full_pack, 7, 14)
    assert top_half == pack_escape_int6_matrix(
        matrix[:7], k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )
    assert bot_half == pack_escape_int6_matrix(
        matrix[7:], k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )

    left_k = slice_escape_int6_blocks_k(full_pack, 0, 256)
    mid_k = slice_escape_int6_blocks_k(full_pack, 256, 512)
    tail_k = slice_escape_int6_blocks_k(full_pack, 512, 650)
    assert left_k == pack_escape_int6_matrix(
        [r[:256] for r in matrix], k_group=k_group, logical_bits=logical_bits, escape_value_bits=6
    )
    assert mid_k == pack_escape_int6_matrix(
        [r[256:512] for r in matrix],
        k_group=k_group,
        logical_bits=logical_bits,
        escape_value_bits=6,
    )
    assert tail_k == pack_escape_int6_matrix(
        [r[512:650] for r in matrix],
        k_group=k_group,
        logical_bits=logical_bits,
        escape_value_bits=6,
    )
