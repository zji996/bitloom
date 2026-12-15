"""Pure-CPU unit tests for BitLoom Format v2 ("0.2") schema, bit-layout, and reference codecs."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitmap import (  # noqa: E402
    bf16_u16_to_float,
    float_to_bf16_u16,
    pack_bitmap_bf16_matrix,
)
from bitloom_core.bitmap_fp8 import (  # noqa: E402
    float_to_fp8_e4m3_u8,
    fp8_e4m3_u8_to_bf16_u16,
    fp8_e4m3_u8_to_float,
    pack_bitmap_fp8_codes,
    unpack_bitmap_fp8_codes,
)
from bitloom_core.bitpack import (  # noqa: E402
    ESCAPE_INT7_LUT6,
    ESCAPE_INT7_POS_LUT32,
    pack_escape_int6_matrix,
    unpack_escape_int6_matrix,
)
from bitloom_core.format_v2 import (  # noqa: E402
    BITMAP_V2_TOTAL_DICT_SIZE,
    ESCAPE_V2_LOCAL_MASK,
    ESCAPE_V2_MODE_SHIFT,
    ESCAPE_V2_PAGE_BLOCKS,
    HIERARCHICAL_LOCAL_MAX,
    HIERARCHICAL_PAGE_BLOCKS,
    TAIL_MODE_4BIT,
    TAIL_MODE_5BIT,
    TAIL_MODE_6BIT,
    VARSTREAM_MAX_LOGICAL_BYTES,
    BitmapBf16V2BlockPack,
    BitmapFp8V2BlockPack,
    EscapeInt7V2BlockPack,
    HierarchicalOffsets,
    QatMxfp4V2MatrixPack,
    decode_escape_int7_v2_tail_to_bf16_u16,
    decode_escape_int7_v2_tail_to_fp8_u8,
    decode_escape_int7_v2_tail_to_int,
    decode_v1_esc6_to_bf16_u16,
    decode_v1_esc6_to_fp8_u8,
    dequantize_qat_mxfp4_v2_to_bf16_bits,
    encode_escape_int7_v2_tail_code,
    pack_bitmap_bf16_v2_matrix,
    pack_bitmap_fp8_v2_blocks,
    pack_escape_int7_v2_matrix,
    pack_fixed_bits_le,
    pack_qat_mxfp4_v2_matrix,
    pad_varstream_bytes,
    padded_varstream_byte_len,
    slice_bitmap_bf16_v2_blocks_k,
    slice_bitmap_bf16_v2_blocks_n,
    slice_bitmap_fp8_v2_blocks_k,
    slice_bitmap_fp8_v2_blocks_n,
    slice_escape_int7_v2_blocks_k,
    slice_escape_int7_v2_blocks_n,
    slice_qat_mxfp4_v2_k,
    slice_qat_mxfp4_v2_n,
    unpack_bitmap_bf16_v2_matrix,
    unpack_bitmap_fp8_v2_blocks,
    unpack_escape_int7_v2_matrix,
    unpack_fixed_bits_le,
    unpack_qat_mxfp4_v2_matrix,
    v1_esc6_code_to_v2_tail_code,
    v2_tail_code_to_v1_esc6_code,
)
from bitloom_core.mxfp4 import (  # noqa: E402
    MXFP4_GROUP_SIZE,
    MXFP4_PHYSICAL_BPW,
    dequantize_mxfp4_to_bf16_bits,
    pack_mxfp4_matrix,
)
from bitloom_core.schema import (  # noqa: E402
    ESCAPE_V2_LOCAL_OFFSET_MASK,
    ESCAPE_V2_OFFSET_PAGE_BLOCKS,
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    HIERARCHICAL_OFFSET_PAGE_BLOCKS,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_L2_EXP_INDICES,
    TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_L3_ESCAPE_EXPS,
    TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_OFFSET_LOCAL_U16,
    TENSOR_SUFFIX_OFFSET_PAGE_BASES,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
)


def test_core_format_v2_zero_heavy_dependencies() -> None:
    """bitloom_core.format_v2 must remain strictly zero-dependency pure Python stdlib."""
    core_file = _REPO_ROOT / "packages" / "core" / "src" / "bitloom_core" / "format_v2.py"
    tree = ast.parse(core_file.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"numpy", "torch", "safetensors", "vllm", "triton"}
    assert imported_roots.isdisjoint(forbidden), f"Forbidden imports in format_v2: {imported_roots}"


def test_schema_v1_backward_compat_and_v2_constants() -> None:
    """Format v2 schema additions must accept '0.1' and '0.2' without altering v1 defaults."""
    assert FORMAT_VERSION == "0.1"
    assert FORMAT_VERSION_V2 == "0.2"
    assert SUPPORTED_FORMAT_VERSIONS == ("0.1", "0.2", "0.3")
    assert HIERARCHICAL_OFFSET_PAGE_BLOCKS == HIERARCHICAL_PAGE_BLOCKS == 256
    assert ESCAPE_V2_OFFSET_PAGE_BLOCKS == ESCAPE_V2_PAGE_BLOCKS == 64
    assert ESCAPE_V2_LOCAL_OFFSET_MASK == ESCAPE_V2_LOCAL_MASK == 0x3FFF

    assert TENSOR_SUFFIX_OFFSET_PAGE_BASES == "offset_page_bases"
    assert TENSOR_SUFFIX_OFFSET_LOCAL_U16 == "offset_local_u16"
    assert TENSOR_SUFFIX_L2_EXP_INDICES == "l2_exp_indices"
    assert TENSOR_SUFFIX_L2_OFFSET_PAGE_BASES == "l2_offset_page_bases"
    assert TENSOR_SUFFIX_L2_OFFSET_LOCAL_U16 == "l2_offset_local_u16"
    assert TENSOR_SUFFIX_L3_ESCAPE_EXPS == "l3_escape_exps"
    assert TENSOR_SUFFIX_L3_OFFSET_PAGE_BASES == "l3_offset_page_bases"
    assert TENSOR_SUFFIX_L3_OFFSET_LOCAL_U16 == "l3_offset_local_u16"
    assert TENSOR_SUFFIX_UE8M0_SCALE_DICT == "ue8m0_scale_dict"
    assert TENSOR_SUFFIX_UE8M0_SCALE_INDICES == "ue8m0_scale_indices"
    assert TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES == "ue8m0_scale_escapes"
    assert TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS == "ue8m0_scale_escape_offsets"

    # Default config stays v1 ("0.1") and accepts all v1 escape_int6 bit combinations
    for lb, eb in ((6, 8), (6, 6), (7, 8), (7, 6)):
        cfg_v1 = BitLoomConfig(
            default_layer_spec=LayerFormatSpec(
                primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=lb, escape_value_bits=eb
            )
        )
        assert cfg_v1.format_version == "0.1"
        cfg_v1.ensure_version(FORMAT_VERSION)
        cfg_v1.ensure_version(SUPPORTED_FORMAT_VERSIONS)
        assert BitLoomConfig.from_json(cfg_v1.to_json()) == cfg_v1

    # v2 ("0.2") config round-trips cleanly across all 4 primitives
    cfg_v2 = BitLoomConfig(
        format_version=FORMAT_VERSION_V2,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, escape_value_bits=6
        ),
        layer_overrides={
            "lm_head": LayerFormatSpec(primitive=FormatPrimitive.BITMAP_BF16_FP8, logical_bits=16),
            "model.layers.0.self_attn.q_proj": LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=8,
                scale_granularity=ScaleGranularity.GROUP_128,
            ),
            "model.layers.0.mlp.experts": LayerFormatSpec(
                primitive=FormatPrimitive.QAT_MXFP4,
                logical_bits=4,
                scale_granularity=ScaleGranularity.GROUP_32,
            ),
        },
    )
    reloaded_v2 = BitLoomConfig.from_json(cfg_v2.to_json())
    assert reloaded_v2 == cfg_v2
    assert reloaded_v2.format_version == "0.2"

    # ensure_version() contract
    cfg_v2.ensure_version(FORMAT_VERSION_V2)
    cfg_v2.ensure_version((FORMAT_VERSION, FORMAT_VERSION_V2))
    with pytest.raises(ValueError, match="format_version mismatch"):
        cfg_v2.ensure_version(FORMAT_VERSION)
    with pytest.raises(ValueError, match="format_version mismatch"):
        cfg_v1.ensure_version(FORMAT_VERSION_V2)
    with pytest.raises(ValueError, match="unknown expected format_version"):
        cfg_v2.ensure_version("0.9")
    with pytest.raises(ValueError, match="non-empty"):
        cfg_v2.ensure_version(())

    # v2 strictly rejects non-(7, 6) escape_int6 layers in both default_layer_spec & layer_overrides
    for lb, eb in ((6, 8), (6, 6), (7, 8)):
        with pytest.raises(ValueError, match="logical_bits=7 and escape_value_bits=6"):
            BitLoomConfig(
                format_version=FORMAT_VERSION_V2,
                default_layer_spec=LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=lb, escape_value_bits=eb
                ),
            )
        with pytest.raises(ValueError, match="layer_overrides"):
            BitLoomConfig(
                format_version=FORMAT_VERSION_V2,
                default_layer_spec=LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, escape_value_bits=6
                ),
                layer_overrides={
                    "bad_layer": LayerFormatSpec(
                        primitive=FormatPrimitive.ESCAPE_INT6,
                        logical_bits=lb,
                        escape_value_bits=eb,
                    )
                },
            )

    # Unsupported versions still rejected
    for bad_ver in ("", "0.0", "0.4", "2.0"):
        with pytest.raises(ValueError, match="format_version"):
            BitLoomConfig(
                format_version=bad_ver,
                default_layer_spec=LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6),
            )


def test_hierarchical_offsets_overflow_safety_and_tp_rebasing() -> None:
    """256-block/page uint16 offsets must be overflow-free at 100% escape & rebase cleanly."""
    # Worst case: 600 blocks (3 pages), every block has max 256 escapes!
    counts_max = [256] * 600
    ho_max = HierarchicalOffsets.from_block_counts(counts_max)
    assert ho_max.num_blocks == 600
    assert ho_max.num_pages == (600 // 256) + 1 == 3
    assert max(ho_max.local_offsets) == 255 * 256 == 65280 <= HIERARCHICAL_LOCAL_MAX
    assert ho_max.total_count == 600 * 256

    # Check exact branchless lookup across all 601 entries including page boundaries
    for i in (0, 1, 255, 256, 257, 511, 512, 599, 600):
        assert ho_max.offset_at(i) == i * 256
    assert ho_max.to_flat_offsets() == tuple(i * 256 for i in range(601))

    # Verify byte serialization, symmetric from_bytes() round-trip & near-2x compression
    assert len(ho_max.page_bases_bytes()) == 3 * 4
    assert len(ho_max.local_offsets_bytes()) == 601 * 2
    assert ho_max.total_bytes == 3 * 4 + 601 * 2
    assert ho_max.total_bytes < (601 * 4) * 0.51
    assert (
        HierarchicalOffsets.from_bytes(ho_max.page_bases_bytes(), ho_max.local_offsets_bytes())
        == ho_max
    )

    # Boundary block counts: 0, 1, 255, 256, 257 (including from_bytes round-trip)
    for n_blk in (0, 1, 255, 256, 257):
        cnts = [(b * 37) % 257 for b in range(n_blk)]
        ho = HierarchicalOffsets.from_block_counts(cnts)
        flat = [0]
        for c in cnts:
            flat.append(flat[-1] + c)
        assert ho.to_flat_offsets() == tuple(flat)
        assert HierarchicalOffsets.from_flat_offsets(flat) == ho
        assert HierarchicalOffsets.from_bytes(ho.page_bases_bytes(), ho.local_offsets_bytes()) == ho

    # Malformed from_bytes rejection
    with pytest.raises(ValueError, match="multiple of 4"):
        HierarchicalOffsets.from_bytes(b"\x00\x00", b"\x00\x00")
    with pytest.raises(ValueError, match="multiple of 2"):
        HierarchicalOffsets.from_bytes(b"\x00\x00\x00\x00", b"")
    with pytest.raises(ValueError, match="page_bases length"):
        HierarchicalOffsets.from_bytes(b"\x00\x00\x00\x00" * 2, b"\x00\x00")

    # Contiguous slicing (Column-Parallel TP): both page-aligned fast path & unaligned general path
    rng = np.random.default_rng(20261213)
    rand_counts = rng.integers(0, 193, size=768).tolist()
    ho_rand = HierarchicalOffsets.from_block_counts(rand_counts)
    flat_rand = ho_rand.to_flat_offsets()

    # Aligned fast path: b0 % 256 == 0 -> local_offsets sliced verbatim!
    for b0, b1 in ((0, 256), (256, 512), (256, 613), (512, 768)):
        sub, p_s, p_e = ho_rand.slice_contiguous(b0, b1)
        assert p_s == flat_rand[b0]
        assert p_e == flat_rand[b1]
        assert sub.local_offsets == ho_rand.local_offsets[b0 : b1 + 1]
        expected_flat = tuple(v - p_s for v in flat_rand[b0 : b1 + 1])
        assert sub.to_flat_offsets() == expected_flat

    # Unaligned general path: b0 % 256 != 0
    for b0, b1 in ((7, 290), (255, 513), (100, 100)):
        sub, p_s, p_e = ho_rand.slice_contiguous(b0, b1)
        assert p_s == flat_rand[b0]
        assert p_e == flat_rand[b1]
        expected_flat = tuple(v - p_s for v in flat_rand[b0 : b1 + 1])
        assert sub.to_flat_offsets() == expected_flat

    # Strided K-block slicing (Row-Parallel TP)
    rows, kb = 96, 8  # 768 blocks
    sub_k, ranges = ho_rand.slice_strided_k(rows, kb, 2, 6)
    assert len(ranges) == rows
    expected_k_counts: list[int] = []
    for r in range(rows):
        b0 = r * kb + 2
        b1 = r * kb + 6
        assert ranges[r] == (flat_rand[b0], flat_rand[b1])
        expected_k_counts.extend(rand_counts[b0:b1])
    assert sub_k == HierarchicalOffsets.from_block_counts(expected_k_counts)

    # Overflow rejection when per-block count > 256 exceeds uint16 local max
    with pytest.raises(ValueError, match="local max"):
        HierarchicalOffsets.from_block_counts([500] * 200)

    # P0-B hard cap: cumulative offset >= 2^32 bytes (4 GiB) rejected with shard hint
    with pytest.raises(ValueError, match="4 GiB"):
        HierarchicalOffsets(
            num_blocks=256,
            page_bases=(0, 1 << 32),
            local_offsets=(0,) * 257,
        )
    with pytest.raises(ValueError, match="4 GiB"):
        HierarchicalOffsets(
            num_blocks=257,
            page_bases=(0, 0xFFFF_FFFF),
            local_offsets=(0,) * 257 + (1,),
        )

    # Fused 64-block/page + 14-bit local offset + high 2-bit mode (escape_int7_v2)
    counts_esc_max = [192] * 200  # worst case: 63 * 192 = 12,096 < 16,384 (2^14)
    modes_esc = [i % 3 for i in range(200)]
    ho_esc = HierarchicalOffsets.from_block_counts(
        counts_esc_max,
        page_blocks=ESCAPE_V2_PAGE_BLOCKS,
        block_modes=modes_esc,
    )
    assert ho_esc.has_embedded_modes is True
    assert ho_esc.num_pages == (200 // 64) + 1 == 4
    assert max(v & ESCAPE_V2_LOCAL_MASK for v in ho_esc.local_offsets) == 63 * 192 == 12096
    assert (ho_esc.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0  # tail sentinel mode forced 0
    assert ho_esc.block_modes() == tuple(modes_esc)
    assert ho_esc.to_flat_offsets() == tuple(i * 192 for i in range(201))
    assert (
        HierarchicalOffsets.from_bytes(
            ho_esc.page_bases_bytes(),
            ho_esc.local_offsets_bytes(),
            page_blocks=ESCAPE_V2_PAGE_BLOCKS,
            local_offset_mask=ESCAPE_V2_LOCAL_MASK,
        )
        == ho_esc
    )

    # Page-aligned 64-block slice reuses local_offsets verbatim AND masks new sentinel mode to 0!
    sub_esc, ps_e, pe_e = ho_esc.slice_contiguous(64, 130)
    assert (ps_e, pe_e) == (64 * 192, 130 * 192)
    assert sub_esc.local_offsets[:-1] == ho_esc.local_offsets[64:130]
    assert (sub_esc.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0
    assert sub_esc.local_offsets[-1] == (ho_esc.local_offsets[130] & ESCAPE_V2_LOCAL_MASK)
    assert sub_esc.block_modes() == tuple(modes_esc[64:130])
    assert sub_esc.to_flat_offsets() == tuple((i - 64) * 192 for i in range(64, 131))

    # Reject reserved mode 3 and non-zero tail sentinel mode
    bad_reserved = list(ho_esc.local_offsets)
    bad_reserved[5] = (3 << ESCAPE_V2_MODE_SHIFT) | (bad_reserved[5] & ESCAPE_V2_LOCAL_MASK)
    with pytest.raises(ValueError, match="reserved tail mode 3"):
        HierarchicalOffsets(
            num_blocks=ho_esc.num_blocks,
            page_bases=ho_esc.page_bases,
            local_offsets=tuple(bad_reserved),
            page_blocks=ESCAPE_V2_PAGE_BLOCKS,
            local_offset_mask=ESCAPE_V2_LOCAL_MASK,
        )

    bad_sentinel = list(ho_esc.local_offsets)
    bad_sentinel[-1] |= 1 << ESCAPE_V2_MODE_SHIFT
    with pytest.raises(ValueError, match="tail sentinel"):
        HierarchicalOffsets(
            num_blocks=ho_esc.num_blocks,
            page_bases=ho_esc.page_bases,
            local_offsets=tuple(bad_sentinel),
            page_blocks=ESCAPE_V2_PAGE_BLOCKS,
            local_offset_mask=ESCAPE_V2_LOCAL_MASK,
        )


def test_bitmap_bf16_v2_exhaustive_65536_patterns_0ulp() -> None:
    """bitmap_bf16_v2 must be strictly 0-ULP / 0-bit lossless across ALL 65,536 BF16 patterns."""
    all_u16 = [[r * 256 + c for c in range(256)] for r in range(256)]
    for k_group in (128, 256):
        for per_row in (True, False):
            pack = pack_bitmap_bf16_v2_matrix(all_u16, k_group=k_group, per_row_dict=per_row)
            restored = unpack_bitmap_bf16_v2_matrix(pack)
            assert restored == all_u16

    # Explicit special values + unaligned K + zero-escape & 100%-escape rows
    specials = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # +min subnormal
        0x007F,  # +max subnormal
        0x8001,  # -min subnormal
        0x807F,  # -max subnormal
        0x0080,  # +min normal
        0x7F7F,  # +max normal
        0x8080,  # -min normal
        0xFF7F,  # -max normal
        0x7F80,  # +Inf
        0xFF80,  # -Inf
        0x7FC0,  # +qNaN
        0xFFC0,  # -qNaN
        0x7F81,  # +sNaN
        0xFF81,  # -sNaN
        0x7FFF,  # max NaN payload
        0xFFFF,  # max neg NaN payload
    ]
    row0 = [specials[i % len(specials)] for i in range(269)]
    row1 = [((121 << 7) | (i & 0x7F)) for i in range(269)]  # 1 exponent -> 0 L2/L3 escapes
    row2 = [(((115 + (i % 10)) << 7) | (i & 0x7F)) for i in range(269)]  # 10 exps -> 0 L3 escapes
    row3 = [(((40 + (i % 30)) << 7) | (i & 0x7F)) for i in range(269)]  # hits L1, L2, and L3
    mat = [row0, row1, row2, row3]

    for k_group in (128, 256):
        for per_row in (True, False):
            pack = pack_bitmap_bf16_v2_matrix(mat, k_group=k_group, per_row_dict=per_row)
            assert unpack_bitmap_bf16_v2_matrix(pack) == mat
            # Row & K-block slicing 0-bit identity
            sub_n = slice_bitmap_bf16_v2_blocks_n(pack, 1, 3)
            assert unpack_bitmap_bf16_v2_matrix(sub_n) == mat[1:3]
            sub_k = slice_bitmap_bf16_v2_blocks_k(pack, k_group, 269)
            assert unpack_bitmap_bf16_v2_matrix(sub_k) == [r[k_group:269] for r in mat]

    # Empty edge cases
    assert unpack_bitmap_bf16_v2_matrix(pack_bitmap_bf16_v2_matrix([])) == []
    assert unpack_bitmap_bf16_v2_matrix(pack_bitmap_bf16_v2_matrix([[], []])) == [[], []]


def test_bitmap_bf16_v2_bpw_savings_narrow_dict_and_tp_slicing() -> None:
    """Verify real-distribution >=1.1 bpw reduction, narrow per_matrix_dict, and TP slicing."""
    rng = np.random.default_rng(777)

    # 1. Wide LLM-like BF16 matrix (N=96, K=1024; 384 blocks -> exercises b0=256 fast path!)
    w_f32 = (rng.standard_normal((96, 1024)) * 0.025).astype(np.float32)
    u16_wide = (w_f32.view(np.uint32) >> 16).astype(np.uint16).tolist()

    v1_pack = pack_bitmap_bf16_matrix(u16_wide, k_group=256, per_row_dict=True)
    v2_pack = pack_bitmap_bf16_v2_matrix(u16_wide, k_group=256)  # auto -> per_row_dict=True
    assert v2_pack.per_row_dict is True
    assert v2_pack.num_blocks == 384
    assert len(v2_pack.exp_dict) == 96 * BITMAP_V2_TOTAL_DICT_SIZE
    assert len(v2_pack.l2_exp_indices) == padded_varstream_byte_len(v2_pack.l2_offsets.total_count)
    assert all(b == 0 for b in v2_pack.l2_exp_indices[v2_pack.l2_offsets.total_count :])
    assert unpack_bitmap_bf16_v2_matrix(v2_pack) == u16_wide

    delta_bpw = v2_pack.effective_bpw() - v1_pack.effective_bpw()
    assert delta_bpw < -1.10, (
        f"Expected >= 1.10 bpw savings vs v1, got delta={delta_bpw:.4f} "
        f"(v1={v1_pack.effective_bpw():.4f}, v2={v2_pack.effective_bpw():.4f})"
    )
    assert v2_pack.effective_bpw() < 11.2

    # TP N-slice: b0=256 page-aligned fast path (row_start=64 -> b0=256) & unaligned (13..77)
    sub_aligned = slice_bitmap_bf16_v2_blocks_n(v2_pack, 64, 96)
    assert sub_aligned.l2_offsets.local_offsets == v2_pack.l2_offsets.local_offsets[256 : 384 + 1]
    assert sub_aligned.l3_offsets.local_offsets == v2_pack.l3_offsets.local_offsets[256 : 384 + 1]
    assert len(sub_aligned.l2_exp_indices) == padded_varstream_byte_len(
        sub_aligned.l2_offsets.total_count
    )
    assert unpack_bitmap_bf16_v2_matrix(sub_aligned) == u16_wide[64:96]

    for r0, r1 in ((0, 64), (13, 77)):
        sub_n = slice_bitmap_bf16_v2_blocks_n(v2_pack, r0, r1)
        assert len(sub_n.l2_exp_indices) == padded_varstream_byte_len(sub_n.l2_offsets.total_count)
        assert unpack_bitmap_bf16_v2_matrix(sub_n) == u16_wide[r0:r1]
    sub_k = slice_bitmap_bf16_v2_blocks_k(v2_pack, 256, 768)
    assert len(sub_k.l2_exp_indices) == padded_varstream_byte_len(sub_k.l2_offsets.total_count)
    assert unpack_bitmap_bf16_v2_matrix(sub_k) == [r[256:768] for r in u16_wide]

    # 2. Narrow matrix (K=128, like ple_ngram) auto-selects per_matrix_dict (10 bytes total!)
    w_narrow = (rng.standard_normal((128, 128)) * 0.025).astype(np.float32)
    u16_narrow = (w_narrow.view(np.uint32) >> 16).astype(np.uint16).tolist()

    v2_auto = pack_bitmap_bf16_v2_matrix(u16_narrow, k_group=128)
    v2_per_row = pack_bitmap_bf16_v2_matrix(u16_narrow, k_group=128, per_row_dict=True)
    assert v2_auto.per_row_dict is False
    assert len(v2_auto.exp_dict) == BITMAP_V2_TOTAL_DICT_SIZE
    assert unpack_bitmap_bf16_v2_matrix(v2_auto) == u16_narrow
    assert v2_auto.effective_bpw() < v2_per_row.effective_bpw() - 0.50

    # 3. Continuous 256 blocks 100% L3 escape extreme stress test (worst-case uint16 local=65280)
    # Rows 0..99 populate Top-10 exps {10..19} (2560 each); rows 100..355 (256 consecutive blocks)
    # cycle 32 disjoint exps {50..81} (2048 each < 2560) -> 100% L1+L2 miss = 100% L3 escape!
    rows_top10 = [[((10 + (r % 10)) << 7) | (c & 0x7F) for c in range(256)] for r in range(100)]
    rows_l3_100pct = [
        [((50 + (c % 32)) << 7) | ((r + c) & 0x7F) for c in range(256)] for r in range(256)
    ]
    stress_pack = pack_bitmap_bf16_v2_matrix(
        rows_top10 + rows_l3_100pct, k_group=256, per_row_dict=False
    )
    assert unpack_bitmap_bf16_v2_matrix(stress_pack) == rows_top10 + rows_l3_100pct
    sub_stress = slice_bitmap_bf16_v2_blocks_n(stress_pack, 100, 356)
    assert sub_stress.num_blocks == 256
    assert sub_stress.num_l3_escapes == 256 * 256
    assert max(sub_stress.l3_offsets.local_offsets) == 255 * 256 == 65280 <= HIERARCHICAL_LOCAL_MAX
    assert max(sub_stress.l2_offsets.local_offsets) == 255 * 96 == 24480 <= HIERARCHICAL_LOCAL_MAX
    assert unpack_bitmap_bf16_v2_matrix(sub_stress) == rows_l3_100pct

    # 4. Negative tests: corrupt L3 len, truncated L2, corrupt 4B L2 guard byte, K-tail corruption
    bad_l3 = BitmapBf16V2BlockPack(
        rows=v2_auto.rows,
        cols=v2_auto.cols,
        k_group=v2_auto.k_group,
        per_row_dict=v2_auto.per_row_dict,
        sign_mant=v2_auto.sign_mant,
        exp_bitmap=v2_auto.exp_bitmap,
        exp_dict=v2_auto.exp_dict,
        l2_exp_indices=v2_auto.l2_exp_indices,
        l2_offsets=v2_auto.l2_offsets,
        l3_escape_exps=v2_auto.l3_escape_exps + b"\x00",
        l3_offsets=v2_auto.l3_offsets,
    )
    with pytest.raises(ValueError, match="l3_offsets"):
        unpack_bitmap_bf16_v2_matrix(bad_l3)

    # P0-A strict physical length: unpadded, truncated, over-padded, or non-zero guard rejected
    l2_logical = v2_auto.l2_offsets.total_count
    assert l2_logical > 0
    unpadded_l2 = BitmapBf16V2BlockPack(
        rows=v2_auto.rows,
        cols=v2_auto.cols,
        k_group=v2_auto.k_group,
        per_row_dict=v2_auto.per_row_dict,
        sign_mant=v2_auto.sign_mant,
        exp_bitmap=v2_auto.exp_bitmap,
        exp_dict=v2_auto.exp_dict,
        l2_exp_indices=v2_auto.l2_exp_indices[:l2_logical],
        l2_offsets=v2_auto.l2_offsets,
        l3_escape_exps=v2_auto.l3_escape_exps,
        l3_offsets=v2_auto.l3_offsets,
    )
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_bitmap_bf16_v2_matrix(unpadded_l2)

    trunc_l2 = BitmapBf16V2BlockPack(
        rows=v2_auto.rows,
        cols=v2_auto.cols,
        k_group=v2_auto.k_group,
        per_row_dict=v2_auto.per_row_dict,
        sign_mant=v2_auto.sign_mant,
        exp_bitmap=v2_auto.exp_bitmap,
        exp_dict=v2_auto.exp_dict,
        l2_exp_indices=v2_auto.l2_exp_indices[: l2_logical - 1],
        l2_offsets=v2_auto.l2_offsets,
        l3_escape_exps=v2_auto.l3_escape_exps,
        l3_offsets=v2_auto.l3_offsets,
    )
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_bitmap_bf16_v2_matrix(trunc_l2)

    bad_guard_l2 = bytearray(v2_auto.l2_exp_indices)
    bad_guard_l2[-1] = 0x01
    corrupt_guard_l2 = BitmapBf16V2BlockPack(
        rows=v2_auto.rows,
        cols=v2_auto.cols,
        k_group=v2_auto.k_group,
        per_row_dict=v2_auto.per_row_dict,
        sign_mant=v2_auto.sign_mant,
        exp_bitmap=v2_auto.exp_bitmap,
        exp_dict=v2_auto.exp_dict,
        l2_exp_indices=bytes(bad_guard_l2),
        l2_offsets=v2_auto.l2_offsets,
        l3_escape_exps=v2_auto.l3_escape_exps,
        l3_offsets=v2_auto.l3_offsets,
    )
    with pytest.raises(ValueError, match="non-zero trailing guard"):
        unpack_bitmap_bf16_v2_matrix(corrupt_guard_l2)

    # K-tail non-zero corruption on unaligned K=269
    unaligned_bf16 = pack_bitmap_bf16_v2_matrix(
        [[((120 + (c % 15)) << 7) | (c & 0x7F) for c in range(269)]], k_group=256
    )
    bad_sm = bytearray(unaligned_bf16.sign_mant)
    bad_sm[269] = 0x01
    with pytest.raises(ValueError, match="non-zero K-tail"):
        unpack_bitmap_bf16_v2_matrix(
            BitmapBf16V2BlockPack(
                rows=unaligned_bf16.rows,
                cols=unaligned_bf16.cols,
                k_group=unaligned_bf16.k_group,
                per_row_dict=unaligned_bf16.per_row_dict,
                sign_mant=bytes(bad_sm),
                exp_bitmap=unaligned_bf16.exp_bitmap,
                exp_dict=unaligned_bf16.exp_dict,
                l2_exp_indices=unaligned_bf16.l2_exp_indices,
                l2_offsets=unaligned_bf16.l2_offsets,
                l3_escape_exps=unaligned_bf16.l3_escape_exps,
                l3_offsets=unaligned_bf16.l3_offsets,
            )
        )


def test_bitmap_fp8_v2_exhaustive_256_codes_bpw_tp_slicing_and_guards() -> None:
    """bitmap_fp8_v2 must be 0-ULP over all 256 FP8 codes, save bpw vs v1, and zero-unpack TP."""
    # 1. Exhaustive 256 OCP float8_e4m3fn codewords (+-0.0, subnormals, normals, 0x7F/0xFF NaN)
    all_fp8 = [[(r * 17 + c) & 0xFF for c in range(256)] for r in range(8)]
    scales_all = [[0x3F80 + r * 3 + g for g in range(2)] for r in range(8)]
    for k_group in (128, 256):
        for per_row in (True, False):
            v1_p = pack_bitmap_fp8_codes(all_fp8, scales_all, k_group=k_group, per_row_dict=per_row)
            v2_p = pack_bitmap_fp8_v2_blocks(
                all_fp8, scales_all, k_group=k_group, per_row_dict=per_row
            )
            assert v2_p.sign_mant == v1_p.sign_mant
            assert v2_p.exp_bitmap == v1_p.exp_bitmap
            assert v2_p.exp_dict == v1_p.exp_dict
            assert v2_p.group_scales == v1_p.group_scales
            assert v2_p.num_escapes == v1_p.num_escapes
            assert len(v2_p.escape_exps) == padded_varstream_byte_len(
                v2_p.block_offsets.total_count
            )
            assert all(b == 0 for b in v2_p.escape_exps[v2_p.block_offsets.total_count :])
            assert unpack_bitmap_fp8_v2_blocks(v2_p) == (all_fp8, scales_all)
            assert unpack_bitmap_fp8_codes(v1_p) == (all_fp8, scales_all)

    # Unaligned K=269 + 0-escape row + default scales + empty matrices
    fp8_unaligned = [
        [((7 << 3) | (c & 0x7)) for c in range(269)],  # 0 escapes!
        [c & 0xFF for c in range(269)],  # all 16 exponents
    ]
    for k_group in (128, 256):
        p_un = pack_bitmap_fp8_v2_blocks(fp8_unaligned, k_group=k_group)
        got_u8, got_sc = unpack_bitmap_fp8_v2_blocks(p_un)
        assert got_u8 == fp8_unaligned
        assert all(s == 0x3F80 for row in got_sc for s in row)
        sub_n = slice_bitmap_fp8_v2_blocks_n(p_un, 0, 1)  # 0-escape slice -> 4 zero guard bytes
        assert sub_n.block_offsets.total_count == 0
        assert sub_n.escape_exps == b"\x00\x00\x00\x00"
        assert unpack_bitmap_fp8_v2_blocks(sub_n) == (fp8_unaligned[:1], got_sc[:1])
        sub_k = slice_bitmap_fp8_v2_blocks_k(p_un, k_group, 269)
        assert unpack_bitmap_fp8_v2_blocks(sub_k) == (
            [r[k_group:269] for r in fp8_unaligned],
            [r[k_group // 128 :] for r in got_sc],
        )

    assert unpack_bitmap_fp8_v2_blocks(pack_bitmap_fp8_v2_blocks([])) == ([], [])
    assert unpack_bitmap_fp8_v2_blocks(pack_bitmap_fp8_v2_blocks([[], []])) == ([[], []], [[], []])

    # 2. Wide LLM-like FP8 matrix (N=96, K=1024 -> 384 blocks, exercises b0=256 fast path)
    rng = np.random.default_rng(202604)
    exp_choices = [4, 5, 6, 7, 3, 2, 1, 0, 8]
    exp_probs = [0.22, 0.36, 0.25, 0.08, 0.04, 0.02, 0.015, 0.01, 0.005]
    exps = rng.choice(exp_choices, size=(96, 1024), p=exp_probs)
    signs = rng.integers(0, 2, size=(96, 1024))
    mants = rng.integers(0, 8, size=(96, 1024))
    fp8_wide = ((signs << 7) | (exps << 3) | mants).astype(np.uint8).tolist()
    scales_wide = rng.integers(0x3C00, 0x4100, size=(96, 8), dtype=np.uint16).tolist()

    v1_w = pack_bitmap_fp8_codes(fp8_wide, scales_wide, k_group=256, per_row_dict=True)
    v2_w = pack_bitmap_fp8_v2_blocks(fp8_wide, scales_wide, k_group=256, per_row_dict=True)
    assert v2_w.num_blocks == 384
    assert unpack_bitmap_fp8_v2_blocks(v2_w) == (fp8_wide, scales_wide)
    assert v2_w.effective_bpw() < v1_w.effective_bpw() - 0.03

    # TP N-slice: b0=256 page-aligned fast path (row_start=64 -> b0=256) & unaligned
    sub_w_aligned = slice_bitmap_fp8_v2_blocks_n(v2_w, 64, 96)
    assert sub_w_aligned.block_offsets.local_offsets == v2_w.block_offsets.local_offsets[256:385]
    assert len(sub_w_aligned.escape_exps) == padded_varstream_byte_len(
        sub_w_aligned.block_offsets.total_count
    )
    assert unpack_bitmap_fp8_v2_blocks(sub_w_aligned) == (fp8_wide[64:96], scales_wide[64:96])

    sub_w_unaligned = slice_bitmap_fp8_v2_blocks_n(v2_w, 17, 73)
    assert len(sub_w_unaligned.escape_exps) == padded_varstream_byte_len(
        sub_w_unaligned.block_offsets.total_count
    )
    assert unpack_bitmap_fp8_v2_blocks(sub_w_unaligned) == (fp8_wide[17:73], scales_wide[17:73])

    sub_w_k = slice_bitmap_fp8_v2_blocks_k(v2_w, 256, 768)
    assert len(sub_w_k.escape_exps) == padded_varstream_byte_len(sub_w_k.block_offsets.total_count)
    assert unpack_bitmap_fp8_v2_blocks(sub_w_k) == (
        [r[256:768] for r in fp8_wide],
        [r[2:6] for r in scales_wide],
    )

    # 3. Negative tests (P0-A strict physical length): unpadded/truncated/guard-corrupt rejected
    esc_logical = v2_w.block_offsets.total_count
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_bitmap_fp8_v2_blocks(
            BitmapFp8V2BlockPack(
                rows=v2_w.rows,
                cols=v2_w.cols,
                k_group=v2_w.k_group,
                group_size=v2_w.group_size,
                per_row_dict=v2_w.per_row_dict,
                sign_mant=v2_w.sign_mant,
                exp_bitmap=v2_w.exp_bitmap,
                exp_dict=v2_w.exp_dict,
                escape_exps=v2_w.escape_exps[:esc_logical],
                block_offsets=v2_w.block_offsets,
                group_scales=v2_w.group_scales,
            )
        )

    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_bitmap_fp8_v2_blocks(
            BitmapFp8V2BlockPack(
                rows=v2_w.rows,
                cols=v2_w.cols,
                k_group=v2_w.k_group,
                group_size=v2_w.group_size,
                per_row_dict=v2_w.per_row_dict,
                sign_mant=v2_w.sign_mant,
                exp_bitmap=v2_w.exp_bitmap,
                exp_dict=v2_w.exp_dict,
                escape_exps=v2_w.escape_exps[: esc_logical - 1],
                block_offsets=v2_w.block_offsets,
                group_scales=v2_w.group_scales,
            )
        )

    bad_fp8_guard = bytearray(v2_w.escape_exps)
    bad_fp8_guard[esc_logical] = 0x80
    with pytest.raises(ValueError, match="non-zero trailing guard"):
        unpack_bitmap_fp8_v2_blocks(
            BitmapFp8V2BlockPack(
                rows=v2_w.rows,
                cols=v2_w.cols,
                k_group=v2_w.k_group,
                group_size=v2_w.group_size,
                per_row_dict=v2_w.per_row_dict,
                sign_mant=v2_w.sign_mant,
                exp_bitmap=v2_w.exp_bitmap,
                exp_dict=v2_w.exp_dict,
                escape_exps=bytes(bad_fp8_guard),
                block_offsets=v2_w.block_offsets,
                group_scales=v2_w.group_scales,
            )
        )

    p_kt = pack_bitmap_fp8_v2_blocks(fp8_unaligned, k_group=256)
    bad_kt_sm = bytearray(p_kt.sign_mant)
    bad_kt_sm[269 >> 1] |= 0xF0
    with pytest.raises(ValueError, match="non-zero K-tail"):
        unpack_bitmap_fp8_v2_blocks(
            BitmapFp8V2BlockPack(
                rows=p_kt.rows,
                cols=p_kt.cols,
                k_group=p_kt.k_group,
                group_size=p_kt.group_size,
                per_row_dict=p_kt.per_row_dict,
                sign_mant=bytes(bad_kt_sm),
                exp_bitmap=p_kt.exp_bitmap,
                exp_dict=p_kt.exp_dict,
                escape_exps=p_kt.escape_exps,
                block_offsets=p_kt.block_offsets,
                group_scales=p_kt.group_scales,
            )
        )

    with pytest.raises(ValueError, match="exceeds 4-bit"):
        unpack_bitmap_fp8_v2_blocks(
            BitmapFp8V2BlockPack(
                rows=p_kt.rows,
                cols=p_kt.cols,
                k_group=p_kt.k_group,
                group_size=p_kt.group_size,
                per_row_dict=p_kt.per_row_dict,
                sign_mant=p_kt.sign_mant,
                exp_bitmap=p_kt.exp_bitmap,
                exp_dict=bytes([16] * len(p_kt.exp_dict)),
                escape_exps=p_kt.escape_exps,
                block_offsets=p_kt.block_offsets,
                group_scales=p_kt.group_scales,
            )
        )


def test_escape_int7_v2_lut_free_isomorphism_4_5_6bit_exhaustive() -> None:
    """All 64 codes (4b/5b/6b subsets) must decode 0-ULP identically to BF16, FP8-E4M3 & v1 LUT."""
    # Verify 4-bit (c in 0..15), 5-bit (c in 0..31), and 6-bit (c in 0..63) domains
    for c in range(64):
        neg = c & 1
        j = c >> 1
        expected_int = -ESCAPE_INT7_POS_LUT32[j] if neg else ESCAPE_INT7_POS_LUT32[j]

        got_int = decode_escape_int7_v2_tail_to_int(c)
        got_bf16 = decode_escape_int7_v2_tail_to_bf16_u16(c)
        got_fp8 = decode_escape_int7_v2_tail_to_fp8_u8(c)

        assert got_int == expected_int
        assert got_bf16 == float_to_bf16_u16(float(expected_int))
        assert bf16_u16_to_float(got_bf16) == float(expected_int)
        assert got_fp8 == float_to_fp8_e4m3_u8(float(expected_int))
        assert fp8_e4m3_u8_to_float(got_fp8) == float(expected_int)
        assert fp8_e4m3_u8_to_bf16_u16(got_fp8) == got_bf16

        # Mode range invariants
        enc_c, min_mode = encode_escape_int7_v2_tail_code(expected_int)
        assert enc_c == c
        if c < 16:
            assert min_mode == TAIL_MODE_4BIT and 8 <= abs(expected_int) <= 15
        elif c < 32:
            assert min_mode == TAIL_MODE_5BIT and 16 <= abs(expected_int) <= 30
        else:
            assert min_mode == TAIL_MODE_6BIT and 32 <= abs(expected_int) <= 120

        # Bijective equivalence with v1 6-bit esc6 LUT & W064 LUT-free decoders
        u_v1 = v2_tail_code_to_v1_esc6_code(c)
        assert v1_esc6_code_to_v2_tail_code(u_v1) == c
        assert ESCAPE_INT7_LUT6[u_v1] == expected_int
        assert decode_v1_esc6_to_bf16_u16(u_v1) == got_bf16
        assert decode_v1_esc6_to_fp8_u8(u_v1) == got_fp8


def test_escape_int7_v2_adaptive_modes_bpw_and_tp_slicing() -> None:
    """Verify adaptive 4/5/6-bit packing, exact v1 value parity, bpw savings, and TP slicing."""
    # 1. Deterministic mixed-mode matrix covering 0-esc, 4b, 5b, 6b blocks & unaligned K=267
    row_zero_esc = [((c % 15) - 7) for c in range(267)]
    row_4bit = [12 if (c % 5 == 0) else (-15 if c % 7 == 0 else (c % 15) - 7) for c in range(267)]
    row_5bit = [24 if (c % 6 == 0) else (-30 if c % 11 == 0 else (c % 15) - 7) for c in range(267)]
    row_6bit = [96 if (c % 9 == 0) else (-120 if c % 13 == 0 else (c % 15) - 7) for c in range(267)]
    mat = [row_zero_esc, row_4bit, row_5bit, row_6bit]

    for k_group in (128, 256):
        v1_pack = pack_escape_int6_matrix(mat, k_group=k_group, logical_bits=7, escape_value_bits=6)
        v2_pack = pack_escape_int7_v2_matrix(mat, k_group=k_group)
        assert v2_pack.main_plane == v1_pack.main_plane
        assert v2_pack.num_escapes == v1_pack.num_escapes
        assert unpack_escape_int7_v2_matrix(v2_pack) == unpack_escape_int6_matrix(v1_pack)

        c4, c5, c6 = v2_pack.mode_histogram()
        assert c4 > 0 and c5 > 0 and c6 > 0 and (c4 + c5 + c6 == v2_pack.num_blocks)

        # TP N-slice & K-slice exact parity
        expected = unpack_escape_int7_v2_matrix(v2_pack)
        sub_n = slice_escape_int7_v2_blocks_n(v2_pack, 1, 3)
        assert unpack_escape_int7_v2_matrix(sub_n) == expected[1:3]
        sub_k = slice_escape_int7_v2_blocks_k(v2_pack, k_group, 267)
        assert unpack_escape_int7_v2_matrix(sub_k) == [r[k_group:267] for r in expected]

    # 2. Realistic SINQ-equalized LLM-like matrix (N=96, K=1024 -> 384 blocks across 2 offset pages)
    # Gaussian core (sigma=5.6 -> ER ≈ 18%, ~24% 4-bit blocks, ~75% 5-bit blocks) + sparse outliers
    rng = np.random.default_rng(20261213)
    raw = np.rint(rng.normal(0.0, 5.6, size=(96, 1024))).astype(np.int64)
    # Inject ~2% blocks with rare 6-bit heavy-tail outliers (matching G1-D real LLM distribution)
    raw[0, 10] = 64
    raw[15, 300] = -80
    raw[50, 700] = 48
    raw[80, 900] = -112
    raw = np.clip(raw, -120, 120)
    mat_llm = raw.tolist()

    v1_llm = pack_escape_int6_matrix(mat_llm, k_group=256, logical_bits=7, escape_value_bits=6)
    v2_llm = pack_escape_int7_v2_matrix(mat_llm, k_group=256)
    expected_llm = unpack_escape_int6_matrix(v1_llm)
    assert unpack_escape_int7_v2_matrix(v2_llm) == expected_llm
    assert v2_llm.num_escapes == v1_llm.num_escapes
    assert 0.15 <= v2_llm.escape_rate <= 0.21
    c4_l, c5_l, c6_l = v2_llm.mode_histogram()
    assert c4_l > 0 and c5_l > 0 and c6_l >= 4

    delta_bpw = v2_llm.effective_bpw() - v1_llm.effective_bpw()
    assert delta_bpw < -0.23, (
        f"Expected >= 0.23 bpw savings vs v1 esc6, got delta={delta_bpw:.4f} "
        f"(v1={v1_llm.effective_bpw():.4f}, v2={v2_llm.effective_bpw():.4f})"
    )
    assert v2_llm.effective_bpw() < 5.02

    # TP N-slice: aligned on 64-block page boundaries (row_start=16 -> b0=64, row_start=64 -> 256)
    # AND unaligned (17..79, 4..19); verify fused 64-block/page metadata & zero-mode sentinel!
    assert v2_llm.block_offsets.page_blocks == ESCAPE_V2_PAGE_BLOCKS == 64
    assert v2_llm.block_offsets.local_offset_mask == ESCAPE_V2_LOCAL_MASK == 0x3FFF
    assert (v2_llm.block_offsets.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0
    assert len(v2_llm.escape_values) == padded_varstream_byte_len(v2_llm.block_offsets.total_count)
    assert all(b == 0 for b in v2_llm.escape_values[v2_llm.block_offsets.total_count :])
    for r0, r1 in ((0, 64), (16, 48), (16, 53), (64, 96), (17, 79), (4, 19)):
        sub_n = slice_escape_int7_v2_blocks_n(v2_llm, r0, r1)
        assert len(sub_n.escape_values) == padded_varstream_byte_len(
            sub_n.block_offsets.total_count
        )
        assert all(b == 0 for b in sub_n.escape_values[sub_n.block_offsets.total_count :])
        assert (sub_n.block_offsets.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0
        b0, b1 = r0 * 4, r1 * 4
        if b0 % 64 == 0:
            # Zero-recompute fast path: local_offsets[:-1] copied verbatim, sentinel mode zeroed
            assert (
                sub_n.block_offsets.local_offsets[:-1] == v2_llm.block_offsets.local_offsets[b0:b1]
            )
            assert sub_n.block_offsets.local_offsets[-1] == (
                v2_llm.block_offsets.local_offsets[b1] & ESCAPE_V2_LOCAL_MASK
            )
        assert unpack_escape_int7_v2_matrix(sub_n) == expected_llm[r0:r1]

    # TP K-slice across multiple k_blocks + 1-row 64-block page-aligned K-slice fast path
    for c0, c1 in ((0, 512), (256, 768), (512, 1024)):
        sub_k = slice_escape_int7_v2_blocks_k(v2_llm, c0, c1)
        assert len(sub_k.escape_values) == padded_varstream_byte_len(
            sub_k.block_offsets.total_count
        )
        assert unpack_escape_int7_v2_matrix(sub_k) == [r[c0:c1] for r in expected_llm]

    # Single-row wide matrix (1 x 32768 -> 128 blocks) exercises K-slice 64-block page fast path
    row_wide_raw = np.clip(
        np.rint(rng.normal(0.0, 5.6, size=(1, 32768))).astype(np.int64), -120, 120
    )
    row_wide_raw[0, 100] = 64
    row_wide_raw[0, 17000] = -96
    p_wide1 = pack_escape_int7_v2_matrix(row_wide_raw.tolist(), k_group=256)
    exp_wide1 = unpack_escape_int7_v2_matrix(p_wide1)
    sub_k_aligned = slice_escape_int7_v2_blocks_k(p_wide1, 64 * 256, 100 * 256)
    assert (
        sub_k_aligned.block_offsets.local_offsets[:-1]
        == p_wide1.block_offsets.local_offsets[64:100]
    )
    assert (sub_k_aligned.block_offsets.local_offsets[-1] >> ESCAPE_V2_MODE_SHIFT) == 0
    assert unpack_escape_int7_v2_matrix(sub_k_aligned) == [exp_wide1[0][64 * 256 : 100 * 256]]

    # 0-escape non-empty matrix still receives 4B zero guard word
    zero_esc_pack = pack_escape_int7_v2_matrix([row_zero_esc], k_group=256)
    assert zero_esc_pack.block_offsets.total_count == 0
    assert zero_esc_pack.escape_values == b"\x00\x00\x00\x00"
    assert unpack_escape_int7_v2_matrix(zero_esc_pack) == [row_zero_esc]

    # Empty matrix edge cases
    assert unpack_escape_int7_v2_matrix(pack_escape_int7_v2_matrix([])) == []
    assert unpack_escape_int7_v2_matrix(pack_escape_int7_v2_matrix([[], []])) == [[], []]

    # Reject wrong offset layout (256-block / 0xFFFF) on escape_int7_v2
    wrong_off = HierarchicalOffsets.from_block_counts(
        [v2_llm.block_offsets.block_count(b) for b in range(v2_llm.num_blocks)]
    )
    with pytest.raises(ValueError, match="page_blocks=64"):
        unpack_escape_int7_v2_matrix(
            EscapeInt7V2BlockPack(
                rows=v2_llm.rows,
                cols=v2_llm.cols,
                k_group=v2_llm.k_group,
                main_plane=v2_llm.main_plane,
                escape_values=v2_llm.escape_values,
                block_offsets=wrong_off,
            )
        )

    # Non-zero trailing padding bit rejection in bit-stream
    with pytest.raises(ValueError, match="non-zero trailing"):
        unpack_fixed_bits_le(bytes([0xFF]), 1, 5)
    # P0-A strict physical length: unpadded, truncated, over-padded & corrupted 4B guard rejected
    esc_logical = v2_llm.block_offsets.total_count
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_escape_int7_v2_matrix(
            EscapeInt7V2BlockPack(
                rows=v2_llm.rows,
                cols=v2_llm.cols,
                k_group=v2_llm.k_group,
                main_plane=v2_llm.main_plane,
                escape_values=v2_llm.escape_values[:esc_logical],
                block_offsets=v2_llm.block_offsets,
            )
        )
    bad_esc = EscapeInt7V2BlockPack(
        rows=v2_llm.rows,
        cols=v2_llm.cols,
        k_group=v2_llm.k_group,
        main_plane=v2_llm.main_plane,
        escape_values=v2_llm.escape_values[: esc_logical - 1],
        block_offsets=v2_llm.block_offsets,
    )
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_escape_int7_v2_matrix(bad_esc)

    over_esc = EscapeInt7V2BlockPack(
        rows=v2_llm.rows,
        cols=v2_llm.cols,
        k_group=v2_llm.k_group,
        main_plane=v2_llm.main_plane,
        escape_values=v2_llm.escape_values + b"\x00\x00\x00\x00",
        block_offsets=v2_llm.block_offsets,
    )
    with pytest.raises(ValueError, match="padded_varstream_byte_len"):
        unpack_escape_int7_v2_matrix(over_esc)

    bad_guard_esc = bytearray(v2_llm.escape_values)
    bad_guard_esc[-1] = 0x5A
    with pytest.raises(ValueError, match="non-zero trailing guard"):
        unpack_escape_int7_v2_matrix(
            EscapeInt7V2BlockPack(
                rows=v2_llm.rows,
                cols=v2_llm.cols,
                k_group=v2_llm.k_group,
                main_plane=v2_llm.main_plane,
                escape_values=bytes(bad_guard_esc),
                block_offsets=v2_llm.block_offsets,
            )
        )

    # K-tail non-zero nibble corruption negative test on unaligned K=267
    p_un_e = pack_escape_int7_v2_matrix(mat, k_group=256)
    bad_mp = bytearray(p_un_e.main_plane)
    bad_mp[2 * 128 - 1] = 0x10  # corrupt K-tail nibble in row 0, block 1
    with pytest.raises(ValueError, match="non-zero K-tail"):
        unpack_escape_int7_v2_matrix(
            EscapeInt7V2BlockPack(
                rows=p_un_e.rows,
                cols=p_un_e.cols,
                k_group=p_un_e.k_group,
                main_plane=bytes(bad_mp),
                escape_values=p_un_e.escape_values,
                block_offsets=p_un_e.block_offsets,
            )
        )


def test_qat_mxfp4_v2_exhaustive_4096_pairs_bpw_and_tp_slicing() -> None:
    """qat_mxfp4_v2 keeps E2M1 identical to v1, hits ~4.0938 bpw at 0 esc, and 0-ULP roundtrips."""
    # 1. Exhaustive 4,096 (nibble, ue8m0) pairs: all 16 E2M1 nibbles (+0.0 & -0.0) x 256 UE8M0
    nibbles_all = [[c & 0xF for c in range(MXFP4_GROUP_SIZE)] for _ in range(256)]
    scales_all = [[e] for e in range(256)]

    v1_all = pack_mxfp4_matrix(nibbles_all, scales_all)
    v2_all = pack_qat_mxfp4_v2_matrix(nibbles_all, scales_all)
    assert v2_all.qweight == v1_all.qweight  # Fixed 4-bit E2M1 100% untouched!

    unp_nib, unp_sc = unpack_qat_mxfp4_v2_matrix(v2_all)
    assert unp_nib == nibbles_all  # Preserves +0.0 (0x0) and -0.0 (0x8) distinctly!
    assert unp_sc == scales_all  # Preserves all 256 UE8M0 bytes including 255 (NaN)!
    assert dequantize_qat_mxfp4_v2_to_bf16_bits(v2_all) == dequantize_mxfp4_to_bf16_bits(v1_all)

    # 2. Qwen4-like Top-7 100%-coverage matrix (0 scale escapes -> ~4.0938 bpw vs 4.2500 bpw)
    rng = np.random.default_rng(2026)
    n_rows, k_cols = 64, 2048
    nibs_q4 = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8).tolist()
    top7_vals = [119, 120, 121, 122, 123, 124, 125]
    probs = [0.02, 0.15, 0.45, 0.25, 0.08, 0.03, 0.02]
    scales_q4 = rng.choice(top7_vals, size=(n_rows, k_cols // 32), p=probs).tolist()

    v1_q4 = pack_mxfp4_matrix(nibs_q4, scales_q4)
    v2_q4 = pack_qat_mxfp4_v2_matrix(nibs_q4, scales_q4)
    assert v2_q4.qweight == v1_q4.qweight
    assert v2_q4.num_scale_escapes == 0
    assert v2_q4.ue8m0_scale_escapes == b""
    assert v2_q4.ue8m0_scale_escape_offsets == ()
    assert v2_q4.top7_scale_coverage == 1.0
    assert v1_q4.effective_bpw() == MXFP4_PHYSICAL_BPW == 4.25
    assert 4.0937 <= v2_q4.effective_bpw() <= 4.0950
    assert v2_q4.effective_bpw() - v1_q4.effective_bpw() < -0.155
    assert unpack_qat_mxfp4_v2_matrix(v2_q4) == (nibs_q4, scales_q4)

    # Fast zero-unpack TP N-slice & 256-aligned K-slice + 32-aligned K-slice
    sub_n_q4 = slice_qat_mxfp4_v2_n(v2_q4, 10, 42)
    assert unpack_qat_mxfp4_v2_matrix(sub_n_q4) == (nibs_q4[10:42], scales_q4[10:42])
    for c0, c1 in ((0, 1024), (256, 768), (32, 160)):
        sub_k_q4 = slice_qat_mxfp4_v2_k(v2_q4, c0, c1)
        assert unpack_qat_mxfp4_v2_matrix(sub_k_q4) == (
            [r[c0:c1] for r in nibs_q4],
            [r[c0 // 32 : c1 // 32] for r in scales_q4],
        )

    # 3. Mixed-escape matrix (some rows 0 escapes, some rows have rare Raw8 escapes incl. 255 NaN)
    scales_mix = [list(row) for row in scales_q4[:24]]
    scales_mix[2][0] = 90
    scales_mix[2][17] = 255  # OCP NaN scale escape!
    scales_mix[15][63] = 200
    nibs_mix = nibs_q4[:24]

    v2_mix = pack_qat_mxfp4_v2_matrix(nibs_mix, scales_mix)
    assert v2_mix.num_scale_escapes == 3
    assert len(v2_mix.ue8m0_scale_escape_offsets) == 25
    assert unpack_qat_mxfp4_v2_matrix(v2_mix) == (nibs_mix, scales_mix)

    # Slicing to escape-free rows collapses offsets to ()!
    sub_clean = slice_qat_mxfp4_v2_n(v2_mix, 4, 12)
    assert sub_clean.num_scale_escapes == 0
    assert sub_clean.ue8m0_scale_escape_offsets == ()
    assert unpack_qat_mxfp4_v2_matrix(sub_clean) == (nibs_mix[4:12], scales_mix[4:12])

    # Slicing across escape rows preserves exact escapes
    sub_esc_n = slice_qat_mxfp4_v2_n(v2_mix, 1, 18)
    assert sub_esc_n.num_scale_escapes == 3
    assert unpack_qat_mxfp4_v2_matrix(sub_esc_n) == (nibs_mix[1:18], scales_mix[1:18])

    for c0, c1 in ((0, 256), (256, 768), (512, 2048), (32, 608)):
        sub_esc_k = slice_qat_mxfp4_v2_k(v2_mix, c0, c1)
        assert unpack_qat_mxfp4_v2_matrix(sub_esc_k) == (
            [r[c0:c1] for r in nibs_mix],
            [r[c0 // 32 : c1 // 32] for r in scales_mix],
        )

    # Escape-free K-slice collapses ue8m0_scale_escape_offsets to ()!
    # Escapes in v2_mix are at groups 0, 17, 63 -> cols [640, 1984) (groups 20..62) have 0 escapes
    sub_clean_k = slice_qat_mxfp4_v2_k(v2_mix, 640, 1984)
    assert sub_clean_k.num_scale_escapes == 0
    assert sub_clean_k.ue8m0_scale_escape_offsets == ()
    assert unpack_qat_mxfp4_v2_matrix(sub_clean_k) == (
        [r[640:1984] for r in nibs_mix],
        [r[20:62] for r in scales_mix],
    )

    # 4. G % 8 != 0 tests (e.g. G=5 -> K=160 and G=13 -> K=416; both 0-escape and with-escape)
    for g_odd in (5, 13):
        k_odd = g_odd * MXFP4_GROUP_SIZE
        nibs_odd = rng.integers(0, 16, size=(12, k_odd), dtype=np.uint8).tolist()
        sc_odd_clean = [[top7_vals[(r * g_odd + g) % 7] for g in range(g_odd)] for r in range(12)]
        p_odd_clean = pack_qat_mxfp4_v2_matrix(nibs_odd, sc_odd_clean)
        assert p_odd_clean.num_scale_escapes == 0
        assert p_odd_clean.ue8m0_scale_escape_offsets == ()
        assert unpack_qat_mxfp4_v2_matrix(p_odd_clean) == (nibs_odd, sc_odd_clean)
        assert unpack_qat_mxfp4_v2_matrix(slice_qat_mxfp4_v2_n(p_odd_clean, 2, 9)) == (
            nibs_odd[2:9],
            sc_odd_clean[2:9],
        )
        assert unpack_qat_mxfp4_v2_matrix(slice_qat_mxfp4_v2_k(p_odd_clean, 32, k_odd - 32)) == (
            [r[32 : k_odd - 32] for r in nibs_odd],
            [r[1 : g_odd - 1] for r in sc_odd_clean],
        )

        sc_odd_esc = [list(r) for r in sc_odd_clean]
        sc_odd_esc[3][0] = 250
        sc_odd_esc[7][g_odd - 1] = 88
        p_odd_esc = pack_qat_mxfp4_v2_matrix(nibs_odd, sc_odd_esc)
        assert p_odd_esc.num_scale_escapes == 2
        assert unpack_qat_mxfp4_v2_matrix(p_odd_esc) == (nibs_odd, sc_odd_esc)
        sub_odd_k = slice_qat_mxfp4_v2_k(p_odd_esc, 32, k_odd - 32)
        assert sub_odd_k.num_scale_escapes == 0
        assert sub_odd_k.ue8m0_scale_escape_offsets == ()
        assert unpack_qat_mxfp4_v2_matrix(sub_odd_k) == (
            [r[32 : k_odd - 32] for r in nibs_odd],
            [r[1 : g_odd - 1] for r in sc_odd_esc],
        )

    # Empty & corrupt validation (incl. non-monotonic & out-of-bounds per-row escape offsets)
    empty_q = pack_qat_mxfp4_v2_matrix([], [])
    assert unpack_qat_mxfp4_v2_matrix(empty_q) == ([], [])
    bad_q = QatMxfp4V2MatrixPack(
        rows=v2_q4.rows,
        cols=v2_q4.cols,
        qweight=v2_q4.qweight,
        ue8m0_scale_dict=v2_q4.ue8m0_scale_dict,
        ue8m0_scale_indices=v2_q4.ue8m0_scale_indices,
        ue8m0_scale_escapes=b"",
        ue8m0_scale_escape_offsets=(0,) * (v2_q4.rows + 1),
    )
    with pytest.raises(ValueError, match="must be empty"):
        unpack_qat_mxfp4_v2_matrix(bad_q)

    bad_non_mono_off = list(v2_mix.ue8m0_scale_escape_offsets)
    bad_non_mono_off[5] = 3
    bad_non_mono_off[6] = 2  # non-monotonic!
    bad_non_mono = QatMxfp4V2MatrixPack(
        rows=v2_mix.rows,
        cols=v2_mix.cols,
        qweight=v2_mix.qweight,
        ue8m0_scale_dict=v2_mix.ue8m0_scale_dict,
        ue8m0_scale_indices=v2_mix.ue8m0_scale_indices,
        ue8m0_scale_escapes=v2_mix.ue8m0_scale_escapes,
        ue8m0_scale_escape_offsets=tuple(bad_non_mono_off),
    )
    with pytest.raises(ValueError, match="non-monotonic"):
        unpack_qat_mxfp4_v2_matrix(bad_non_mono)
    with pytest.raises(ValueError, match="non-monotonic"):
        slice_qat_mxfp4_v2_n(bad_non_mono, 0, 10)
    with pytest.raises(ValueError, match="non-monotonic"):
        slice_qat_mxfp4_v2_k(bad_non_mono, 0, 256)

    bad_oob_off = list(v2_mix.ue8m0_scale_escape_offsets)
    bad_oob_off[5] = 99  # exceeds len(escapes)=3
    bad_oob = QatMxfp4V2MatrixPack(
        rows=v2_mix.rows,
        cols=v2_mix.cols,
        qweight=v2_mix.qweight,
        ue8m0_scale_dict=v2_mix.ue8m0_scale_dict,
        ue8m0_scale_indices=v2_mix.ue8m0_scale_indices,
        ue8m0_scale_escapes=v2_mix.ue8m0_scale_escapes,
        ue8m0_scale_escape_offsets=tuple(bad_oob_off),
    )
    with pytest.raises(ValueError, match="invalid/non-monotonic"):
        unpack_qat_mxfp4_v2_matrix(bad_oob)


def test_fixed_bits_and_varstream_limits_edge_cases() -> None:
    """Smoke check LSB-first fixed-bit packing, 4B varstream guard padding, and P0-B 4 GiB cap."""
    for logical in range(17):
        expected_pad = ((logical + 3) // 4 + 1) * 4
        assert padded_varstream_byte_len(logical) == expected_pad
        assert 4 <= expected_pad - logical <= 7
        raw = bytes([(i * 19 + 1) & 0xFF for i in range(logical)])
        padded = pad_varstream_bytes(raw)
        assert len(padded) == expected_pad
        assert padded[:logical] == raw
        assert padded[logical:] == b"\x00" * (expected_pad - logical)

    # P0-B: hard cap < 2^32 bytes (4 GiB)
    assert padded_varstream_byte_len(VARSTREAM_MAX_LOGICAL_BYTES) == (1 << 32) + 4
    with pytest.raises(ValueError, match="4 GiB"):
        padded_varstream_byte_len(VARSTREAM_MAX_LOGICAL_BYTES + 1)

    for width in (3, 4, 5, 6):
        max_v = (1 << width) - 1
        for count in (0, 1, 2, 7, 8, 9, 16, 33):
            codes = [(i * 13 + width) % (max_v + 1) for i in range(count)]
            packed = pack_fixed_bits_le(codes, width)
            assert unpack_fixed_bits_le(packed, count, width) == codes
