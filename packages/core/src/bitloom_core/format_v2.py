"""Bit-exact zero-dependency pure-Python reference codec for BitLoom Format v2 (``"0.2"``).

Implements the three Gate 1 GO format-level upgrades (see ADR-0005 and ``format-spec.md``)
using strictly Python standard library (zero ``numpy`` / ``torch`` imports):

1. ``HierarchicalOffsets`` (G1-E GO): two-level ``uint32`` page bases + ``uint16`` local offsets
   (256 blocks/page ``0xFFFF`` mask for BF16/FP8; 64 blocks/page ``0x3FFF`` mask with embedded
   high 2-bit tail mode for ``escape_int7_v2``; strictly overflow-free for ``k_group <= 256``,
   branchless O(1) lookup, O(N) TP rebase, P0-B ``< 2^32`` byte stream hard limit).
2. ``bitmap_bf16_v2`` (G1-C GO + G1-E GO): 2-bit L1 Top-3 bitmap + per-block byte-aligned 3-bit L2
   indices (``0..6 -> dict[3..9]``, ``7 -> Raw8`` L3 escape, 4B aligned + 4B zero guard word) +
   ``per_matrix_dict`` auto-selection for narrow matrices (``K <= 256``), strictly 0-ULP over all
   65,536 BF16 codes.
3. ``bitmap_fp8_v2`` (G1-E GO): 2-bit L1 Top-3 bitmap + per-block byte-aligned 4-bit LSB-first
   ``escape_exps`` (4B aligned + 4B zero guard word) + ``HierarchicalOffsets`` (zero-unpack TP).
4. ``escape_int7_v2`` (G1-D GO + G1-E GO): 4-bit main plane + per-block adaptive 4/5/6-bit tail
   stream (byte-aligned per block, 4B zero guard word, LSB-sign ``c = (j << 1) | neg``) + LUT-free
   arithmetic BF16/FP8 isomorphism + fused 64 blocks/page ``HierarchicalOffsets`` embedding 2-bit
   tail mode in bits ``[15:14]`` of ``offset_local_u16`` (no separate ``block_tail_modes`` tensor).
5. ``qat_mxfp4_v2`` (G1-F scale-only GO): untouched fixed 4-bit E2M1 ``qweight`` (strictly 16-symbol
   lossless, preserving ``+0.0`` vs ``-0.0``) + matrix-level UE8M0 Top-7 3-bit scale dictionary with
   ``111 -> Raw8`` escape (zero escape-offset bytes when 0 escapes -> ``~4.0938 bpw``).
"""

from __future__ import annotations

from bitloom_core._format_v2_bitmap import (
    BitmapBf16V2BlockPack as BitmapBf16V2BlockPack,
)
from bitloom_core._format_v2_bitmap import (
    BitmapFp8V2BlockPack as BitmapFp8V2BlockPack,
)
from bitloom_core._format_v2_bitmap import (
    pack_bitmap_bf16_v2_matrix as pack_bitmap_bf16_v2_matrix,
)
from bitloom_core._format_v2_bitmap import (
    pack_bitmap_fp8_v2_blocks as pack_bitmap_fp8_v2_blocks,
)
from bitloom_core._format_v2_bitmap import (
    slice_bitmap_bf16_v2_blocks_k as slice_bitmap_bf16_v2_blocks_k,
)
from bitloom_core._format_v2_bitmap import (
    slice_bitmap_bf16_v2_blocks_n as slice_bitmap_bf16_v2_blocks_n,
)
from bitloom_core._format_v2_bitmap import (
    slice_bitmap_fp8_v2_blocks_k as slice_bitmap_fp8_v2_blocks_k,
)
from bitloom_core._format_v2_bitmap import (
    slice_bitmap_fp8_v2_blocks_n as slice_bitmap_fp8_v2_blocks_n,
)
from bitloom_core._format_v2_bitmap import (
    top10_exponents_from_counts as top10_exponents_from_counts,
)
from bitloom_core._format_v2_bitmap import (
    unpack_bitmap_bf16_v2_matrix as unpack_bitmap_bf16_v2_matrix,
)
from bitloom_core._format_v2_bitmap import (
    unpack_bitmap_fp8_v2_blocks as unpack_bitmap_fp8_v2_blocks,
)
from bitloom_core._format_v2_common import (
    BITMAP_V2_L1_DICT_SIZE as BITMAP_V2_L1_DICT_SIZE,
)
from bitloom_core._format_v2_common import (
    BITMAP_V2_L2_DICT_SIZE as BITMAP_V2_L2_DICT_SIZE,
)
from bitloom_core._format_v2_common import (
    BITMAP_V2_L2_ESCAPE_CODE as BITMAP_V2_L2_ESCAPE_CODE,
)
from bitloom_core._format_v2_common import (
    BITMAP_V2_PER_MATRIX_DICT_MAX_COLS as BITMAP_V2_PER_MATRIX_DICT_MAX_COLS,
)
from bitloom_core._format_v2_common import (
    BITMAP_V2_TOTAL_DICT_SIZE as BITMAP_V2_TOTAL_DICT_SIZE,
)
from bitloom_core._format_v2_common import (
    ESCAPE_V2_LOCAL_MASK as ESCAPE_V2_LOCAL_MASK,
)
from bitloom_core._format_v2_common import (
    ESCAPE_V2_MODE_SHIFT as ESCAPE_V2_MODE_SHIFT,
)
from bitloom_core._format_v2_common import (
    ESCAPE_V2_PAGE_BLOCKS as ESCAPE_V2_PAGE_BLOCKS,
)
from bitloom_core._format_v2_common import (
    HIERARCHICAL_LOCAL_MAX as HIERARCHICAL_LOCAL_MAX,
)
from bitloom_core._format_v2_common import (
    HIERARCHICAL_PAGE_BLOCKS as HIERARCHICAL_PAGE_BLOCKS,
)
from bitloom_core._format_v2_common import (
    TAIL_MODE_4BIT as TAIL_MODE_4BIT,
)
from bitloom_core._format_v2_common import (
    TAIL_MODE_5BIT as TAIL_MODE_5BIT,
)
from bitloom_core._format_v2_common import (
    TAIL_MODE_6BIT as TAIL_MODE_6BIT,
)
from bitloom_core._format_v2_common import (
    TAIL_MODE_RESERVED as TAIL_MODE_RESERVED,
)
from bitloom_core._format_v2_common import (
    TAIL_MODE_TO_BITS as TAIL_MODE_TO_BITS,
)
from bitloom_core._format_v2_common import (
    UE8M0_V2_DICT_SIZE as UE8M0_V2_DICT_SIZE,
)
from bitloom_core._format_v2_common import (
    UE8M0_V2_ESCAPE_CODE as UE8M0_V2_ESCAPE_CODE,
)
from bitloom_core._format_v2_common import (
    UINT32_MAX as UINT32_MAX,
)
from bitloom_core._format_v2_common import (
    VARSTREAM_MAX_LOGICAL_BYTES as VARSTREAM_MAX_LOGICAL_BYTES,
)
from bitloom_core._format_v2_common import (
    HierarchicalOffsets as HierarchicalOffsets,
)
from bitloom_core._format_v2_common import (
    _count_bitmap_escapes as _count_bitmap_escapes,
)
from bitloom_core._format_v2_common import (
    _validate_varstream_buffer as _validate_varstream_buffer,
)
from bitloom_core._format_v2_common import (
    pack_fixed_bits_le as pack_fixed_bits_le,
)
from bitloom_core._format_v2_common import (
    packed_bits_byte_len as packed_bits_byte_len,
)
from bitloom_core._format_v2_common import (
    pad_varstream_bytes as pad_varstream_bytes,
)
from bitloom_core._format_v2_common import (
    padded_varstream_byte_len as padded_varstream_byte_len,
)
from bitloom_core._format_v2_common import (
    unpack_fixed_bits_le as unpack_fixed_bits_le,
)
from bitloom_core._format_v2_escape import (
    EscapeInt7V2BlockPack as EscapeInt7V2BlockPack,
)
from bitloom_core._format_v2_escape import (
    _count_main_plane_escapes as _count_main_plane_escapes,
)
from bitloom_core._format_v2_escape import (
    _validate_escape_v2_offsets as _validate_escape_v2_offsets,
)
from bitloom_core._format_v2_escape import (
    decode_escape_int7_v2_tail_to_bf16_u16 as decode_escape_int7_v2_tail_to_bf16_u16,
)
from bitloom_core._format_v2_escape import (
    decode_escape_int7_v2_tail_to_fp8_u8 as decode_escape_int7_v2_tail_to_fp8_u8,
)
from bitloom_core._format_v2_escape import (
    decode_escape_int7_v2_tail_to_int as decode_escape_int7_v2_tail_to_int,
)
from bitloom_core._format_v2_escape import (
    decode_v1_esc6_to_bf16_u16 as decode_v1_esc6_to_bf16_u16,
)
from bitloom_core._format_v2_escape import (
    decode_v1_esc6_to_fp8_u8 as decode_v1_esc6_to_fp8_u8,
)
from bitloom_core._format_v2_escape import (
    encode_escape_int7_v2_tail_code as encode_escape_int7_v2_tail_code,
)
from bitloom_core._format_v2_escape import (
    pack_escape_int7_v2_matrix as pack_escape_int7_v2_matrix,
)
from bitloom_core._format_v2_escape import (
    slice_escape_int7_v2_blocks_k as slice_escape_int7_v2_blocks_k,
)
from bitloom_core._format_v2_escape import (
    slice_escape_int7_v2_blocks_n as slice_escape_int7_v2_blocks_n,
)
from bitloom_core._format_v2_escape import (
    unpack_escape_int7_v2_matrix as unpack_escape_int7_v2_matrix,
)
from bitloom_core._format_v2_escape import (
    v1_esc6_code_to_v2_tail_code as v1_esc6_code_to_v2_tail_code,
)
from bitloom_core._format_v2_escape import (
    v2_tail_code_to_v1_esc6_code as v2_tail_code_to_v1_esc6_code,
)
from bitloom_core._format_v2_qat import (
    QatMxfp4V2MatrixPack as QatMxfp4V2MatrixPack,
)
from bitloom_core._format_v2_qat import (
    _validate_qat_mxfp4_v2_escape_offsets as _validate_qat_mxfp4_v2_escape_offsets,
)
from bitloom_core._format_v2_qat import (
    dequantize_qat_mxfp4_v2_to_bf16_bits as dequantize_qat_mxfp4_v2_to_bf16_bits,
)
from bitloom_core._format_v2_qat import (
    pack_qat_mxfp4_v2_matrix as pack_qat_mxfp4_v2_matrix,
)
from bitloom_core._format_v2_qat import (
    slice_qat_mxfp4_v2_k as slice_qat_mxfp4_v2_k,
)
from bitloom_core._format_v2_qat import (
    slice_qat_mxfp4_v2_n as slice_qat_mxfp4_v2_n,
)
from bitloom_core._format_v2_qat import (
    top7_ue8m0_from_counts as top7_ue8m0_from_counts,
)
from bitloom_core._format_v2_qat import (
    unpack_qat_mxfp4_v2_matrix as unpack_qat_mxfp4_v2_matrix,
)
