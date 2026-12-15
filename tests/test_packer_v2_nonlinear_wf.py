"""Pure-CPU tests for W077: Format v2 nonlinear Water-filling, outlier guard & v2 export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bitloom_core.format_v2 import (
    BITMAP_V2_TOTAL_DICT_SIZE,
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_MODE_SHIFT,
    ESCAPE_V2_PAGE_BLOCKS,
    HIERARCHICAL_PAGE_BLOCKS,
    TAIL_MODE_4BIT,
    TAIL_MODE_6BIT,
    UE8M0_V2_DICT_SIZE,
    BitmapBf16V2BlockPack,
    EscapeInt7V2BlockPack,
    QatMxfp4V2MatrixPack,
    pack_bitmap_bf16_v2_matrix,
    pack_escape_int7_v2_matrix,
    pack_qat_mxfp4_v2_matrix,
    padded_varstream_byte_len,
    unpack_bitmap_bf16_v2_matrix,
    unpack_escape_int7_v2_matrix,
    unpack_qat_mxfp4_v2_matrix,
)
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_L2_EXP_INDICES,
    TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_L3_ESCAPE_EXPS,
    TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    BitLoomConfig,
)
from bitloom_packer.analyzers.entropy import compute_sqnr_db
from bitloom_packer.encoders._format_v2_np import (
    build_hierarchical_offsets_numpy,
    pack_varwidth_blocks_le_numpy,
)
from bitloom_packer.encoders.bitmap_bf16 import (
    decode_bitmap_bf16,
    encode_bitmap_bf16,
    pack_bitmap_bf16_v2_numpy,
    unpack_bitmap_bf16_v2_numpy,
)
from bitloom_packer.encoders.checkpoint import (
    dequantize_packed_tensors,
    export_packed_layer,
    pack_escape_int7_v2_numpy,
    pack_model_dir,
    unpack_escape_int7_v2_numpy,
)
from bitloom_packer.encoders.qat_mxfp4 import (
    dequantize_qat_mxfp4,
    dequantize_qat_mxfp4_v2_bf16_bits,
    pack_qat_mxfp4_v2_numpy,
    quantize_qat_mxfp4,
    transcode_qat_mxfp4,
    unpack_qat_mxfp4_v2_numpy,
)
from bitloom_packer.encoders.rd_waterfill import (
    DEFAULT_OUTLIER_GUARD_RATIO,
    allocate_escape_v2_nonlinear,
    allocate_escape_v2_nonlinear_numpy,
    compute_escape_v2_physical_stats_numpy,
    quantize_escape_rd_waterfill_numpy,
)
from bitloom_packer.safetensors_io import write_safetensors_file
from bitloom_packer.transforms.sinq import sinq_normalize


def _make_realistic_weight(seed: int, shape: tuple[int, int]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows, cols = shape
    row_mult = rng.lognormal(0.0, 0.60, size=(rows, 1))
    col_mult = rng.lognormal(0.0, 0.35, size=(1, cols))
    base = rng.laplace(0.0, 0.25, size=shape)
    return (base * row_mult * col_mult).astype(np.float32)


def _make_down_proj_outlier_weight(seed: int, shape: tuple[int, int]) -> np.ndarray:
    """Create a down_proj-like matrix with isolated high-energy outliers in calm blocks."""
    rng = np.random.default_rng(seed)
    rows, cols = shape
    w = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
    # Inject 1-2 isolated high-energy outliers per row (20x-35x sigma) that would tempt
    # unguarded nonlinear WF to clip from 5b/6b down to 4b (max code 15).
    for r in range(rows):
        if r % 2 == 0:
            c_idx = int(rng.integers(0, cols))
            sign = 1.0 if (r % 4 == 0) else -1.0
            w[r, c_idx] = np.float32(sign * rng.uniform(0.85, 1.45))
    return w


# ---------------------------------------------------------------------------
# 1. Nonlinear block-byte Water-filling + Outlier Saturation Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_group", [128, 256])
@pytest.mark.parametrize("shape", [(64, 512), (48, 300)])
def test_nonlinear_v2_waterfill_beats_c_convex_at_matched_v2_bpw(
    k_group: int, shape: tuple[int, int]
) -> None:
    w = _make_realistic_weight(seed=100 + k_group + shape[1], shape=shape)
    w[0, :] = 0.0  # degenerate zero row must stay exact zero

    sinq = sinq_normalize(w, num_iters=8)
    cs = sinq.col_scales

    q_cc, s_cc = quantize_escape_rd_waterfill_numpy(
        w, cs, logical_bits=7, escape_target=0.18, escape_value_bits=6
    )
    recon_cc = (q_cc.astype(np.float32) * s_cc[:, None]) * cs[None, :]
    sqnr_cc = compute_sqnr_db(w, recon_cc)
    stats_cc = compute_escape_v2_physical_stats_numpy(q_cc, k_group=k_group)

    q_nl, s_nl = allocate_escape_v2_nonlinear(
        w,
        cs,
        k_group=k_group,
        escape_target=0.18,
        outlier_guard_ratio=DEFAULT_OUTLIER_GUARD_RATIO,
    )
    recon_nl = (q_nl.astype(np.float32) * s_nl[:, None]) * cs[None, :]
    sqnr_nl = compute_sqnr_db(w, recon_nl)
    stats_nl = compute_escape_v2_physical_stats_numpy(q_nl, k_group=k_group)

    assert stats_nl["logical_escape_bytes"] <= stats_cc["logical_escape_bytes"]
    assert stats_nl["physical_bpw"] <= stats_cc["physical_bpw"] + 1e-6
    assert sqnr_nl > sqnr_cc + 0.05
    np.testing.assert_array_equal(recon_nl[0, :], np.zeros(shape[1], dtype=np.float32))
    assert np.all(np.isfinite(s_nl)) and np.all(s_nl > 0.0)


def test_nonlinear_v2_waterfill_explicit_byte_bpw_and_zero_budgets() -> None:
    w = _make_realistic_weight(seed=42, shape=(64, 512))
    cs = np.ones((512,), dtype=np.float32)

    # Zero escape target -> pure main plane [-7..7]
    q0, s0 = allocate_escape_v2_nonlinear_numpy(w, cs, k_group=256, escape_target=0.0)
    assert int(np.max(np.abs(q0))) <= 7
    assert compute_escape_v2_physical_stats_numpy(q0, k_group=256)["num_escapes"] == 0
    assert np.all(np.isfinite(s0)) and np.all(s0 > 0.0)

    # Explicit logical escape byte cap
    cap_bytes = 2500
    q_cap, _ = allocate_escape_v2_nonlinear_numpy(
        w,
        cs,
        k_group=256,
        target_escape_bytes=cap_bytes,
        outlier_guard_ratio=None,
    )
    stats_cap = compute_escape_v2_physical_stats_numpy(q_cap, k_group=256)
    assert stats_cap["logical_escape_bytes"] <= cap_bytes

    # Explicit target physical bpw
    target_bpw = 5.05
    q_bpw, _ = allocate_escape_v2_nonlinear_numpy(
        w,
        cs,
        k_group=256,
        target_bpw=target_bpw,
        outlier_guard_ratio=1.5,
    )
    stats_bpw = compute_escape_v2_physical_stats_numpy(q_bpw, k_group=256)
    assert stats_bpw["physical_bpw"] <= target_bpw + 1e-3


def test_outlier_saturation_guard_bounds_max_error_on_down_proj_spikes() -> None:
    w = _make_down_proj_outlier_weight(seed=2026, shape=(64, 512))
    cs = np.ones((512,), dtype=np.float32)

    q_cc, s_cc = quantize_escape_rd_waterfill_numpy(
        w, cs, logical_bits=7, escape_target=0.18, escape_value_bits=6
    )
    recon_cc = q_cc.astype(np.float32) * s_cc[:, None]
    sqnr_cc = compute_sqnr_db(w, recon_cc)
    max_err_cc = float(np.max(np.abs(w - recon_cc)))
    stats_cc = compute_escape_v2_physical_stats_numpy(q_cc, k_group=256)

    q_unguarded, s_ung = allocate_escape_v2_nonlinear_numpy(
        w, cs, k_group=256, escape_target=0.18, outlier_guard_ratio=None
    )
    recon_ung = q_unguarded.astype(np.float32) * s_ung[:, None]
    max_err_ung = float(np.max(np.abs(w - recon_ung)))

    q_guarded, s_grd = allocate_escape_v2_nonlinear_numpy(
        w, cs, k_group=256, escape_target=0.18, outlier_guard_ratio=1.25
    )
    recon_grd = q_guarded.astype(np.float32) * s_grd[:, None]
    sqnr_grd = compute_sqnr_db(w, recon_grd)
    max_err_grd = float(np.max(np.abs(w - recon_grd)))
    stats_grd = compute_escape_v2_physical_stats_numpy(q_guarded, k_group=256)

    # Guard must substantially curb outlier clipping compared to unguarded, stay close to
    # non-clipping C-convex max error, respect the v2 byte budget, and still improve SQNR.
    assert max_err_grd <= max_err_ung * 0.75
    assert max_err_grd <= max_err_cc * 1.5
    assert stats_grd["logical_escape_bytes"] <= stats_cc["logical_escape_bytes"]
    assert sqnr_grd > sqnr_cc


# ---------------------------------------------------------------------------
# 2. Format v2 escape_int7_v2 Codec Parity, P0-B Guard & Checkpoint Export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_group", [128, 256])
@pytest.mark.parametrize("shape", [(0, 256), (16, 0), (1, 128), (70, 300), (32, 512)])
def test_pack_escape_int7_v2_numpy_matches_core_reference_byte_for_byte(
    k_group: int, shape: tuple[int, int]
) -> None:
    rows, cols = shape
    rng = np.random.default_rng(700 + k_group + rows * 7 + cols)
    legal_vals = np.array(
        [
            -120,
            -64,
            -32,
            -30,
            -20,
            -16,
            -15,
            -10,
            -8,
            -7,
            -3,
            0,
            1,
            5,
            7,
            8,
            12,
            15,
            16,
            28,
            30,
            48,
            120,
        ],
        dtype=np.int32,
    )
    if rows == 0 or cols == 0:
        q = np.empty((rows, cols), dtype=np.int32)
    else:
        q = rng.choice(legal_vals, size=(rows, cols), p=None).astype(np.int32)
        # Force specific rows to exercise pure 4b, pure 5b, pure 6b, and 0-escape blocks.
        if rows >= 4:
            q[0, :] = 0  # 0 escapes -> mode 0
            q[1, :] = np.clip(q[1, :], -15, 15)  # 4-bit mode
            q[2, :] = np.clip(q[2, :], -30, 30)
            q[2, 0] = 28  # 5-bit mode
            q[3, 0] = -120  # 6-bit mode

    pk_np = pack_escape_int7_v2_numpy(q, k_group=k_group)
    pk_ref = pack_escape_int7_v2_matrix(q.tolist(), k_group=k_group)

    assert isinstance(pk_np, EscapeInt7V2BlockPack)
    if rows == 0:
        # Python list `[]` has no column dimension (`cols == 0`); compare all payload fields.
        assert pk_np.rows == 0 and pk_np.cols == cols
        assert pk_np.main_plane == b"" and pk_np.escape_values == b""
        assert pk_np.block_offsets == pk_ref.block_offsets
    else:
        assert pk_np == pk_ref
    assert pk_np.block_offsets.page_blocks == ESCAPE_V2_PAGE_BLOCKS
    assert pk_np.block_offsets.local_offset_mask == ESCAPE_V2_LOCAL_MASK
    # Tail sentinel mode MUST be forced to 0
    assert (pk_np.block_offsets.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0
    if rows > 0 and cols > 0:
        assert len(pk_np.escape_values) == padded_varstream_byte_len(
            pk_np.block_offsets.total_count
        )
        assert all(b == 0 for b in pk_np.escape_values[pk_np.block_offsets.total_count :])

    # Cross-unpack both ways: core unpacker on numpy pack, numpy unpacker on core pack
    np.testing.assert_array_equal(
        np.asarray(unpack_escape_int7_v2_matrix(pk_np), dtype=np.int32).reshape(rows, cols), q
    )
    if rows > 0:
        np.testing.assert_array_equal(unpack_escape_int7_v2_numpy(pk_ref), q)
    else:
        np.testing.assert_array_equal(unpack_escape_int7_v2_numpy(pk_np), q)

    if rows >= 4 and cols >= 1:
        c4, c5, c6 = pk_np.mode_histogram()
        assert c4 >= 1 and c5 >= 1 and c6 >= 1
        assert pk_np.block_offsets.mode_at(0) == TAIL_MODE_4BIT


def test_p0b_4gib_varstream_guard_raises() -> None:
    # P0-B hard cap: cumulative byte offset > 0xFFFFFFFF must fail loudly.
    with pytest.raises(ValueError, match="4 GiB"):
        build_hierarchical_offsets_numpy(
            np.array([0xFFFF_FFFF, 1], dtype=np.int64),
            page_blocks=ESCAPE_V2_PAGE_BLOCKS,
            blk_modes=np.array([TAIL_MODE_6BIT, TAIL_MODE_4BIT], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="4 GiB"):
        pack_varwidth_blocks_le_numpy(
            np.empty((0,), dtype=np.uint8),
            np.array([0x1_6000_0000], dtype=np.int64),
            np.array([6], dtype=np.int64),
        )


def test_export_packed_layer_v1_compat_and_v2_roundtrip() -> None:
    w = _make_realistic_weight(seed=555, shape=(64, 512))

    # v1 default behavior strictly unchanged
    exp_v1 = export_packed_layer("model.layers.0.self_attn.o_proj.weight", w, device="cpu")
    assert exp_v1.format_version == FORMAT_VERSION
    assert f"{exp_v1.prefix}.{TENSOR_SUFFIX_BLOCK_OFFSETS}" in exp_v1.tensors
    assert f"{exp_v1.prefix}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" not in exp_v1.tensors
    assert f"{exp_v1.prefix}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" not in exp_v1.tensors

    # v2 rejects escape_value_bits=8
    with pytest.raises(ValueError, match="escape_value_bits=6"):
        export_packed_layer(
            "model.layers.0.self_attn.o_proj.weight",
            w,
            format_version=FORMAT_VERSION_V2,
            escape_value_bits=8,
            device="cpu",
        )

    # v2 export: fused 64-block/page offsets, zero block_escape_offsets / block_tail_modes
    exp_v2 = export_packed_layer(
        "model.layers.0.self_attn.o_proj.weight",
        w,
        format_version=FORMAT_VERSION_V2,
        device="cpu",
    )
    assert exp_v2.format_version == FORMAT_VERSION_V2
    assert isinstance(exp_v2.pack, EscapeInt7V2BlockPack)
    p = exp_v2.prefix
    assert f"{p}.{TENSOR_SUFFIX_MAIN_PLANE}" in exp_v2.tensors
    assert f"{p}.{TENSOR_SUFFIX_ESCAPE_VALUES}" in exp_v2.tensors
    assert f"{p}.{TENSOR_SUFFIX_OFFSET_PAGE_BASES}" in exp_v2.tensors
    assert f"{p}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}" in exp_v2.tensors
    assert f"{p}.{TENSOR_SUFFIX_ROW_SCALE}" in exp_v2.tensors
    assert f"{p}.{TENSOR_SUFFIX_BLOCK_OFFSETS}" not in exp_v2.tensors
    assert f"{p}.block_tail_modes" not in exp_v2.tensors

    loc_u16 = exp_v2.tensors[f"{p}.{TENSOR_SUFFIX_OFFSET_LOCAL_U16}"]
    assert loc_u16.dtype == np.uint16
    assert int(loc_u16[-1]) >> ESCAPE_V2_MODE_SHIFT == 0

    deq_v2 = dequantize_packed_tensors(
        p, exp_v2.tensors, rows=64, cols=512, k_group=256, logical_bits=7
    )
    assert compute_sqnr_db(w, deq_v2) == pytest.approx(exp_v2.sqnr_db, rel=1e-5)


def test_pack_model_dir_format_v2_end_to_end(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_model"
    out_dir = tmp_path / "out_v2"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 256}), encoding="utf-8"
    )

    rng = np.random.default_rng(999)
    tensors = {
        "model.layers.0.input_layernorm.weight": np.ones((256,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.laplace(0.0, 0.2, size=(64, 256)).astype(
            np.float32
        ),
        "model.layers.0.self_attn.o_proj.weight": rng.laplace(0.0, 0.2, size=(64, 256)).astype(
            np.float32
        ),
        "model.embed_tokens.weight": rng.normal(0.0, 0.05, size=(64, 256)).astype(np.float32),
    }
    write_safetensors_file(src_dir / "model.safetensors", tensors)

    manifest = pack_model_dir(
        src_dir,
        out_dir,
        format_version=FORMAT_VERSION_V2,
        output_format="npz",
        device="cpu",
    )
    assert manifest["format_version"] == FORMAT_VERSION_V2
    assert manifest["escape_value_bits"] == 6

    cfg = BitLoomConfig.from_dict(
        json.loads((out_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    )
    cfg.ensure_version(FORMAT_VERSION_V2)
    hf_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert hf_cfg["quantization_config"]["format_version"] == FORMAT_VERSION_V2

    npz = np.load(out_dir / "weights.npz")
    assert "model.layers.0.self_attn.o_proj.offset_page_bases" in npz
    assert "model.layers.0.self_attn.o_proj.offset_local_u16" in npz
    assert "model.layers.0.self_attn.o_proj.block_escape_offsets" not in npz

    deq_o = dequantize_packed_tensors(
        "model.layers.0.self_attn.o_proj",
        {k: npz[k] for k in npz.files},
        rows=64,
        cols=256,
        k_group=256,
    )
    assert compute_sqnr_db(tensors["model.layers.0.self_attn.o_proj.weight"], deq_o) > 23.0


# ---------------------------------------------------------------------------
# 3. Format v2 bitmap_bf16_v2 Vectorized Packer & 0-ULP Export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 256), (8, 0), (32, 128), (140, 300), (64, 512)])
def test_bitmap_bf16_v2_numpy_parity_and_0ulp_export(shape: tuple[int, int]) -> None:
    rows, cols = shape
    rng = np.random.default_rng(1200 + rows * 13 + cols)
    if rows == 0 or cols == 0:
        u16 = np.empty((rows, cols), dtype=np.uint16)
    else:
        w = rng.normal(0.0, 0.08, size=(rows, cols)).astype(np.float32)
        u16 = (w.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        # Inject special IEEE-754 BF16 patterns: +-0, subnormals, +-Inf, qNaN
        specials = np.array(
            [0x0000, 0x8000, 0x0001, 0x807F, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0],
            dtype=np.uint16,
        )
        n_sp = min(cols, specials.size)
        u16[0, :n_sp] = specials[:n_sp]

    pk_np = pack_bitmap_bf16_v2_numpy(u16, k_group=256)
    pk_ref = pack_bitmap_bf16_v2_matrix(u16.tolist(), k_group=256)

    assert isinstance(pk_np, BitmapBf16V2BlockPack)
    if rows == 0:
        assert pk_np.rows == 0 and pk_np.cols == cols
        assert pk_np.sign_mant == b"" and pk_np.exp_bitmap == b""
        assert pk_np.l2_exp_indices == b"" and pk_np.l3_escape_exps == b""
        assert pk_np.l2_offsets == pk_ref.l2_offsets and pk_np.l3_offsets == pk_ref.l3_offsets
    else:
        assert pk_np == pk_ref
    assert pk_np.per_row_dict == (cols > 256)
    assert pk_np.l2_offsets.page_blocks == HIERARCHICAL_PAGE_BLOCKS
    assert pk_np.l3_offsets.page_blocks == HIERARCHICAL_PAGE_BLOCKS

    # Exact 0-ULP roundtrip both ways
    np.testing.assert_array_equal(unpack_bitmap_bf16_v2_numpy(pk_np), u16)
    if rows > 0:
        np.testing.assert_array_equal(unpack_bitmap_bf16_v2_numpy(pk_ref), u16)
        np.testing.assert_array_equal(
            np.asarray(unpack_bitmap_bf16_v2_matrix(pk_np), dtype=np.uint16), u16
        )

    enc = encode_bitmap_bf16(u16, k_group=256, format_version=FORMAT_VERSION_V2)
    assert enc.format_version == FORMAT_VERSION_V2
    np.testing.assert_array_equal(decode_bitmap_bf16(enc, as_u16=True), u16)

    tensors = enc.to_tensors(prefix="embed_tokens")
    expected_keys = {
        f"embed_tokens.{TENSOR_SUFFIX_SIGN_MANT}",
        f"embed_tokens.{TENSOR_SUFFIX_EXP_BITMAP}",
        f"embed_tokens.{TENSOR_SUFFIX_EXP_DICT}",
        f"embed_tokens.{TENSOR_SUFFIX_L2_EXP_INDICES}",
        f"embed_tokens.{TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES}",
        f"embed_tokens.{TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16}",
        f"embed_tokens.{TENSOR_SUFFIX_L3_ESCAPE_EXPS}",
        f"embed_tokens.{TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES}",
        f"embed_tokens.{TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16}",
    }
    assert set(tensors.keys()) == expected_keys
    if cols > 256:
        assert tensors[f"embed_tokens.{TENSOR_SUFFIX_EXP_DICT}"].shape == (
            rows,
            BITMAP_V2_TOTAL_DICT_SIZE,
        )
    else:
        assert tensors[f"embed_tokens.{TENSOR_SUFFIX_EXP_DICT}"].shape == (
            BITMAP_V2_TOTAL_DICT_SIZE,
        )

    if rows > 0 and cols > 0:
        # Verify dequantize_packed_tensors roundtrips finite weights 0-ULP
        u16_fin = np.where((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80), np.uint16(0x3F80), u16)
        enc_fin = encode_bitmap_bf16(u16_fin, k_group=256, format_version=FORMAT_VERSION_V2)
        f32_ref = (u16_fin.astype(np.uint32) << np.uint32(16)).view(np.float32)
        f32_deq = dequantize_packed_tensors(
            "lm_head", enc_fin.to_tensors("lm_head"), rows=rows, cols=cols, k_group=256
        )
        np.testing.assert_array_equal(f32_deq.view(np.uint32), f32_ref.view(np.uint32))


# ---------------------------------------------------------------------------
# 4. Format v2 qat_mxfp4_v2 Vectorized Packer & 0-ULP Export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_unique_scales", [5, 7, 14])
@pytest.mark.parametrize("shape", [(0, 64), (16, 96), (32, 256)])
def test_qat_mxfp4_v2_numpy_parity_and_0ulp_export(
    num_unique_scales: int, shape: tuple[int, int]
) -> None:
    rows, cols = shape
    groups = cols // 32
    rng = np.random.default_rng(2400 + num_unique_scales * 17 + rows + cols)

    if rows == 0 or cols == 0:
        nibs = np.empty((rows, cols), dtype=np.uint8)
        scales = np.empty((rows, groups), dtype=np.uint8)
    else:
        # Include all 16 E2M1 codes including -0.0 (0x8) to verify lossless 16-symbol preservation.
        nibs = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        palette = np.arange(118, 118 + num_unique_scales, dtype=np.uint8)
        scales = rng.choice(palette, size=(rows, groups)).astype(np.uint8)
        if num_unique_scales > UE8M0_V2_DICT_SIZE and rows * groups >= num_unique_scales:
            # Guarantee every scale value appears so >7 unique scales actually produce escapes.
            scales.ravel()[:num_unique_scales] = palette

    pk_np = pack_qat_mxfp4_v2_numpy(nibs, scales)
    pk_ref = pack_qat_mxfp4_v2_matrix(nibs.tolist(), scales.tolist())

    assert isinstance(pk_np, QatMxfp4V2MatrixPack)
    if rows == 0:
        assert pk_np.rows == 0 and pk_np.cols == cols
        assert pk_np.qweight == b"" and pk_np.ue8m0_scale_indices == b""
        assert pk_np.ue8m0_scale_escapes == b"" and pk_np.ue8m0_scale_escape_offsets == ()
    else:
        assert pk_np == pk_ref
    if num_unique_scales <= UE8M0_V2_DICT_SIZE:
        assert pk_np.ue8m0_scale_escapes == b""
        assert pk_np.ue8m0_scale_escape_offsets == ()
        if rows > 0 and cols >= 256:
            assert pk_np.effective_bpw() < 4.11  # ~4.0938 bpw vs 4.25 bpw in v1

    nibs_out, scales_out = unpack_qat_mxfp4_v2_numpy(pk_np)
    np.testing.assert_array_equal(nibs_out, nibs)
    np.testing.assert_array_equal(scales_out, scales)
    if rows > 0:
        nibs_ref_np, scales_ref_np = unpack_qat_mxfp4_v2_numpy(pk_ref)
        np.testing.assert_array_equal(nibs_ref_np, nibs)
        np.testing.assert_array_equal(scales_ref_np, scales)
        ref_nibs, ref_scales = unpack_qat_mxfp4_v2_matrix(pk_np)
        np.testing.assert_array_equal(np.asarray(ref_nibs, dtype=np.uint8), nibs)
        np.testing.assert_array_equal(np.asarray(ref_scales, dtype=np.uint8), scales)

    # Transcode & quantize Format v2 0-ULP roundtrip
    enc_v1 = transcode_qat_mxfp4(nibs, scales, format_version=FORMAT_VERSION)
    enc_v2 = transcode_qat_mxfp4(nibs, scales, format_version=FORMAT_VERSION_V2)
    assert enc_v2.format_version == FORMAT_VERSION_V2
    assert isinstance(enc_v2.to_core_pack(), QatMxfp4V2MatrixPack)

    np.testing.assert_array_equal(
        dequantize_qat_mxfp4(enc_v2).view(np.uint32),
        dequantize_qat_mxfp4(enc_v1).view(np.uint32),
    )

    tensors_v2 = enc_v2.to_tensors(prefix="moe.w13")
    expected_keys = {
        f"moe.w13.{TENSOR_SUFFIX_QWEIGHT}",
        f"moe.w13.{TENSOR_SUFFIX_UE8M0_SCALE_DICT}",
        f"moe.w13.{TENSOR_SUFFIX_UE8M0_SCALE_INDICES}",
        f"moe.w13.{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES}",
        f"moe.w13.{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS}",
    }
    assert set(tensors_v2.keys()) == expected_keys
    assert tensors_v2[f"moe.w13.{TENSOR_SUFFIX_UE8M0_SCALE_DICT}"].shape == (UE8M0_V2_DICT_SIZE,)

    if rows > 0 and cols > 0:
        deq_from_t = dequantize_packed_tensors("moe.w13", tensors_v2, rows=rows, cols=cols)
        np.testing.assert_array_equal(
            deq_from_t.view(np.uint32), dequantize_qat_mxfp4(enc_v1).view(np.uint32)
        )
        # Also verify quantize_qat_mxfp4(..., format_version="0.2") matches v1 0-ULP
        w_f32 = rng.normal(0.0, 0.1, size=(rows, cols)).astype(np.float32)
        q_v1 = quantize_qat_mxfp4(w_f32, format_version=FORMAT_VERSION)
        q_v2 = quantize_qat_mxfp4(w_f32, format_version=FORMAT_VERSION_V2)
        assert q_v2.format_version == FORMAT_VERSION_V2
        assert q_v2.effective_bpw < q_v1.effective_bpw
        bf16_v2 = dequantize_qat_mxfp4_v2_bf16_bits(q_v2.to_core_pack())  # type: ignore[arg-type]
        np.testing.assert_array_equal(
            (bf16_v2.astype(np.uint32) << np.uint32(16)),
            dequantize_qat_mxfp4(q_v1).view(np.uint32),
        )
