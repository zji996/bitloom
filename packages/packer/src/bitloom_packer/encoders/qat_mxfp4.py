"""Fast vectorized OCP MXFP4 (E2M1 + group_32 UE8M0) quantizer & lossless QAT transcoder.

Supports two bit-exact entry paths targeting ``FormatPrimitive.QAT_MXFP4``:
1. ``quantize_qat_mxfp4``: Quantizes raw BF16/FP32 weight matrices ``[N, K]`` (``K % 32 == 0``)
   into OCP MXFP4 ``qweight: uint32 [N, K // 8]`` + ``ue8m0_scales: uint8 [N, K // 32]`` using
   OCP MX v1.0 round-to-nearest-even rules (100% lossless ``0 ULP`` on fake-quantized QAT BF16
   checkpoints whose weights already lie on the E2M1×UE8M0 grid).
2. ``transcode_qat_mxfp4``: Zero-loss transcoding from native discrete QAT checkpoints stored
   as unpacked ``uint8 [N, K]`` nibbles, packed ``uint8 [N, K // 2]`` (``float4_e2m1fn_x2``),
   or ``uint32 [N, K // 8]`` words paired with ``uint8 [N, K // 32]`` UE8M0 shared exponents.

Dequantization (``dequantize_qat_mxfp4_bf16_bits`` / ``dequantize_qat_mxfp4``) strictly uses
integer LUT lookup + BF16 exponent integer addition + branchless bitmasks (zero FP multiply),
matching ``bitloom_core.mxfp4.e2m1_ue8m0_to_bf16_bits`` and the SM86 CUDA kernel bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bitloom_core.format_v2 import (
    UE8M0_V2_DICT_SIZE,
    UE8M0_V2_ESCAPE_CODE,
    QatMxfp4V2MatrixPack,
    packed_bits_byte_len,
    top7_ue8m0_from_counts,
)
from bitloom_core.mxfp4 import (
    BF16_MAX_FINITE_MAG_BITS,
    BF16_QUIET_NAN_BITS,
    E2M1_BASE_BF16_LUT,
    E2M1_BASE_EXP_LUT,
    MXFP4_GROUP_SIZE,
    UE8M0_BIAS,
    UE8M0_NAN,
    Mxfp4MatrixPack,
)
from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    SUPPORTED_FORMAT_VERSIONS,
    TENSOR_SUFFIX_QWEIGHT,
    TENSOR_SUFFIX_UE8M0_SCALE_DICT,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS,
    TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES,
    TENSOR_SUFFIX_UE8M0_SCALE_INDICES,
    TENSOR_SUFFIX_UE8M0_SCALES,
)

from bitloom_packer.encoders._format_v2_np import (
    pack_fixed_3bit_rows_le_numpy,
    unpack_fixed_3bit_rows_le_numpy,
)

_BASE_BF16_LUT_NP = np.array(E2M1_BASE_BF16_LUT, dtype=np.int32)
_BASE_EXP_LUT_NP = np.array(E2M1_BASE_EXP_LUT, dtype=np.int32)
_WORD_SHIFTS_U32 = (np.arange(8, dtype=np.uint32) * np.uint32(4)).reshape(1, 1, 8)


@dataclass(frozen=True)
class QatMxfp4Encoded:
    """Packed SM86-aligned OCP MXFP4 weight matrix (4.25 bpw in v1; ~4.0938 bpw in v2)."""

    qweight: np.ndarray  # uint32 [N, K // 8], little-endian 8 nibbles/word
    ue8m0_scales: np.ndarray  # uint8 [N, K // 32], 1 UE8M0 byte per group_32
    rows: int
    cols: int
    sqnr_db: float
    effective_bpw: float
    format_version: str = FORMAT_VERSION
    v2_pack: QatMxfp4V2MatrixPack | None = None

    def to_core_pack(self) -> Mxfp4MatrixPack | QatMxfp4V2MatrixPack:
        """Convert to zero-dependency ``bitloom_core`` pack (v1 or v2)."""
        if self.format_version == FORMAT_VERSION_V2:
            if self.v2_pack is not None:
                return self.v2_pack
            return _build_qat_mxfp4_v2_from_packed(self.qweight, self.ue8m0_scales)
        qw_le = np.ascontiguousarray(self.qweight, dtype="<u4")
        sc_u8 = np.ascontiguousarray(self.ue8m0_scales, dtype=np.uint8)
        return Mxfp4MatrixPack(
            rows=self.rows,
            cols=self.cols,
            qweight=qw_le.tobytes(),
            ue8m0_scales=sc_u8.tobytes(),
        )

    def to_tensors(self, *, prefix: str = "") -> dict[str, np.ndarray]:
        """Export packed arrays keyed by canonical BitLoom tensor suffixes."""
        p = f"{prefix}." if prefix else ""
        if self.format_version == FORMAT_VERSION_V2:
            pk = (
                self.v2_pack
                if self.v2_pack is not None
                else _build_qat_mxfp4_v2_from_packed(self.qweight, self.ue8m0_scales)
            )
            groups_per_row = self.cols // MXFP4_GROUP_SIZE if self.cols > 0 else 0
            row_idx_bytes = packed_bits_byte_len(groups_per_row, 3)
            if self.rows == 0 or self.cols == 0:
                idx_arr = np.empty((self.rows, row_idx_bytes), dtype=np.uint8)
            else:
                idx_arr = (
                    np.frombuffer(pk.ue8m0_scale_indices, dtype=np.uint8)
                    .copy()
                    .reshape(self.rows, row_idx_bytes)
                )
            return {
                f"{p}{TENSOR_SUFFIX_QWEIGHT}": np.ascontiguousarray(self.qweight, dtype=np.uint32),
                f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_DICT}": np.frombuffer(
                    pk.ue8m0_scale_dict, dtype=np.uint8
                ).copy(),
                f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_INDICES}": idx_arr,
                f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPES}": np.frombuffer(
                    pk.ue8m0_scale_escapes, dtype=np.uint8
                ).copy(),
                f"{p}{TENSOR_SUFFIX_UE8M0_SCALE_ESCAPE_OFFSETS}": np.asarray(
                    pk.ue8m0_scale_escape_offsets, dtype=np.uint32
                ),
            }
        return {
            f"{p}{TENSOR_SUFFIX_QWEIGHT}": np.ascontiguousarray(self.qweight, dtype=np.uint32),
            f"{p}{TENSOR_SUFFIX_UE8M0_SCALES}": np.ascontiguousarray(
                self.ue8m0_scales, dtype=np.uint8
            ),
        }


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = np.asarray(ref, dtype=np.float64)
    app64 = np.asarray(approx, dtype=np.float64)
    if np.isnan(ref64).any() or np.isnan(app64).any():
        return float("nan")
    sig = float(np.mean(ref64 * ref64))
    err = float(np.mean((ref64 - app64) ** 2))
    if err <= 0.0:
        return float("inf")
    if sig <= 0.0:
        return 0.0
    return 10.0 * float(np.log10(sig / err))


def _fp32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE 754 BF16 uint16 bits (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    nan_bits = np.uint32(BF16_QUIET_NAN_BITS)
    return np.where(is_nan, nan_bits, rounded).astype(np.uint16)


def bf16_bits_to_fp32_numpy(bf16_bits: np.ndarray) -> np.ndarray:
    """Zero-loss widening of ``uint16`` BF16 bits to ``float32``."""
    u16 = np.ascontiguousarray(bf16_bits, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def pack_qat_mxfp4_numpy(
    nibbles: np.ndarray,
    ue8m0_scales: np.ndarray,
    *,
    canonicalize_neg_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy packer matching ``bitloom_core.mxfp4.pack_mxfp4_matrix`` byte-for-byte."""
    nib = np.asarray(nibbles)
    sc = np.asarray(ue8m0_scales)
    if nib.ndim != 2:
        raise ValueError(f"nibbles must be 2D [N, K], got shape {nib.shape}")
    if sc.ndim != 2:
        raise ValueError(f"ue8m0_scales must be 2D [N, K // 32], got shape {sc.shape}")
    if not np.issubdtype(nib.dtype, np.integer):
        raise TypeError(f"nibbles must have integer dtype, got {nib.dtype}")
    if not np.issubdtype(sc.dtype, np.integer):
        raise TypeError(f"ue8m0_scales must have integer dtype, got {sc.dtype}")

    rows, cols = int(nib.shape[0]), int(nib.shape[1])
    if cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires K % {MXFP4_GROUP_SIZE} == 0, got K={cols}")
    groups_per_row = cols // MXFP4_GROUP_SIZE
    if sc.shape != (rows, groups_per_row):
        raise ValueError(f"ue8m0_scales shape {sc.shape} != expected ({rows}, {groups_per_row})")

    if nib.size > 0 and (int(nib.min()) < 0 or int(nib.max()) > 0xF):
        raise ValueError("E2M1 nibbles must be in [0, 15]")
    if sc.size > 0 and (int(sc.min()) < 0 or int(sc.max()) > 0xFF):
        raise ValueError("UE8M0 scales must be in [0, 255]")

    if rows == 0 or cols == 0:
        return (
            np.empty((rows, cols // 8), dtype=np.uint32),
            np.empty((rows, groups_per_row), dtype=np.uint8),
        )

    nib_u32 = nib.astype(np.uint32, copy=False)
    if canonicalize_neg_zero:
        nib_u32 = np.where(nib_u32 == np.uint32(0x8), np.uint32(0x0), nib_u32)

    words = nib_u32.reshape(rows, cols // 8, 8)
    qweight = np.bitwise_or.reduce(words << _WORD_SHIFTS_U32, axis=-1).astype(np.uint32)
    return np.ascontiguousarray(qweight), np.ascontiguousarray(sc.astype(np.uint8))


def unpack_qat_mxfp4_numpy(
    qweight: np.ndarray,
    ue8m0_scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy unpacker returning ``(nibbles: uint8 [N, K], scales: uint8 [N, K//32])``."""
    qw = np.asarray(qweight)
    sc = np.asarray(ue8m0_scales)
    if qw.ndim != 2 or qw.dtype != np.uint32:
        raise ValueError(f"qweight must be uint32 2D [N, K // 8], got {qw.dtype} {qw.shape}")
    if sc.ndim != 2 or sc.dtype != np.uint8:
        raise ValueError(f"ue8m0_scales must be uint8 2D [N, K // 32], got {sc.dtype} {sc.shape}")

    rows, words_per_row = int(qw.shape[0]), int(qw.shape[1])
    cols = words_per_row * 8
    if cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"qweight implies K={cols} which is not divisible by {MXFP4_GROUP_SIZE}")
    expected_sc_shape = (rows, cols // MXFP4_GROUP_SIZE)
    if sc.shape != expected_sc_shape:
        raise ValueError(f"ue8m0_scales shape {sc.shape} != expected {expected_sc_shape}")

    if rows == 0 or cols == 0:
        return (
            np.empty((rows, cols), dtype=np.uint8),
            np.empty(expected_sc_shape, dtype=np.uint8),
        )

    nibbles = ((qw[:, :, None] >> _WORD_SHIFTS_U32) & np.uint32(0xF)).astype(np.uint8)
    return np.ascontiguousarray(nibbles.reshape(rows, cols)), np.ascontiguousarray(sc)


def dequantize_qat_mxfp4_bf16_bits(
    qweight: np.ndarray,
    ue8m0_scales: np.ndarray,
) -> np.ndarray:
    """Decode ``qweight`` + ``ue8m0_scales`` to exact ``uint16 [N, K]`` BF16 bits.

    Strictly uses integer table lookup, BF16 exponent integer addition, and branchless
    integer masking — zero floating-point multiplication or ``pow(2, ...)``.
    """
    nibbles, sc_u8 = unpack_qat_mxfp4_numpy(qweight, ue8m0_scales)
    rows, cols = nibbles.shape
    if rows == 0 or cols == 0:
        return np.empty((rows, cols), dtype=np.uint16)

    nib_i32 = nibbles.astype(np.int32)
    mag = nib_i32 & 0x7
    sign_bit = (nib_i32 & 0x8) << 12

    sc_i32 = np.repeat(sc_u8.astype(np.int32), MXFP4_GROUP_SIZE, axis=1)
    exp_delta = sc_i32 - UE8M0_BIAS
    exp_out = _BASE_EXP_LUT_NP[mag] + exp_delta

    normal_bits = (_BASE_BF16_LUT_NP[nib_i32] + (exp_delta << 7)) & 0xFFFF
    clamped_ovf = sign_bit | BF16_MAX_FINITE_MAG_BITS

    res = np.where(exp_out >= 255, clamped_ovf, normal_bits)
    res = np.where((mag == 0) | (exp_out <= 0), 0, res)
    res = np.where(sc_i32 == UE8M0_NAN, BF16_QUIET_NAN_BITS, res)
    return np.ascontiguousarray(res.astype(np.uint16))


def _build_qat_mxfp4_v2_from_packed(
    qweight: np.ndarray,
    ue8m0_scales: np.ndarray,
) -> QatMxfp4V2MatrixPack:
    """Build ``QatMxfp4V2MatrixPack`` from already-packed ``qweight`` and ``ue8m0_scales``."""
    qw_le = np.ascontiguousarray(qweight, dtype="<u4")
    sc = np.ascontiguousarray(ue8m0_scales, dtype=np.uint8)
    rows = int(sc.shape[0])
    groups_per_row = int(sc.shape[1])
    cols = groups_per_row * MXFP4_GROUP_SIZE

    if rows == 0 or cols == 0:
        return QatMxfp4V2MatrixPack(
            rows=rows,
            cols=cols,
            qweight=b"",
            ue8m0_scale_dict=bytes(range(UE8M0_V2_DICT_SIZE)),
            ue8m0_scale_indices=b"",
            ue8m0_scale_escapes=b"",
            ue8m0_scale_escape_offsets=(),
        )

    counts = np.bincount(sc.ravel(), minlength=256)
    scale_dict = top7_ue8m0_from_counts(counts.tolist())
    lut = np.full(256, UE8M0_V2_ESCAPE_CODE, dtype=np.uint8)
    for idx, val in enumerate(scale_dict):
        lut[val] = np.uint8(idx)

    codes_2d = lut[sc]
    indices_2d = pack_fixed_3bit_rows_le_numpy(codes_2d)

    is_esc = codes_2d == np.uint8(UE8M0_V2_ESCAPE_CODE)
    if bool(np.any(is_esc)):
        escapes_u8 = np.compress(is_esc.ravel(), sc.ravel())
        row_esc_counts = np.count_nonzero(is_esc, axis=1).astype(np.int64)
        offsets_i64 = np.empty(rows + 1, dtype=np.int64)
        offsets_i64[0] = 0
        np.cumsum(row_esc_counts, out=offsets_i64[1:])
        esc_bytes = escapes_u8.tobytes()
        esc_offsets = tuple(int(x) for x in offsets_i64.tolist())
    else:
        esc_bytes = b""
        esc_offsets = ()

    return QatMxfp4V2MatrixPack(
        rows=rows,
        cols=cols,
        qweight=qw_le.tobytes(),
        ue8m0_scale_dict=bytes(scale_dict),
        ue8m0_scale_indices=indices_2d.tobytes(),
        ue8m0_scale_escapes=esc_bytes,
        ue8m0_scale_escape_offsets=esc_offsets,
    )


def pack_qat_mxfp4_v2_numpy(
    nibbles: np.ndarray,
    ue8m0_scales: np.ndarray,
    *,
    canonicalize_neg_zero: bool = False,
) -> QatMxfp4V2MatrixPack:
    """Vectorized NumPy Format v2 MXFP4 packer byte-exact with ``bitloom_core.format_v2``."""
    qw, sc = pack_qat_mxfp4_numpy(
        nibbles,
        ue8m0_scales,
        canonicalize_neg_zero=canonicalize_neg_zero,
    )
    return _build_qat_mxfp4_v2_from_packed(qw, sc)


def unpack_qat_mxfp4_v2_numpy(
    pack: QatMxfp4V2MatrixPack,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy Format v2 MXFP4 unpacker returning ``(nibbles_u8, scales_u8)`` (0-ULP)."""
    if pack.cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires cols % {MXFP4_GROUP_SIZE} == 0, got {pack.cols}")
    if len(pack.ue8m0_scale_dict) != UE8M0_V2_DICT_SIZE:
        raise ValueError(
            f"ue8m0_scale_dict length mismatch: expected {UE8M0_V2_DICT_SIZE}, "
            f"got {len(pack.ue8m0_scale_dict)}"
        )

    rows, cols = pack.rows, pack.cols
    groups_per_row = cols // MXFP4_GROUP_SIZE
    if rows == 0 or cols == 0:
        if (
            pack.qweight != b""
            or pack.ue8m0_scale_indices != b""
            or pack.ue8m0_scale_escapes != b""
            or pack.ue8m0_scale_escape_offsets != ()
        ):
            raise ValueError("empty QatMxfp4V2MatrixPack must have empty payload/escape buffers")
        return (
            np.empty((rows, cols), dtype=np.uint8),
            np.empty((rows, groups_per_row), dtype=np.uint8),
        )

    words_per_row = cols // 8
    row_idx_bytes = packed_bits_byte_len(groups_per_row, 3)
    if len(pack.qweight) != rows * words_per_row * 4:
        raise ValueError("qweight byte length mismatch")
    if len(pack.ue8m0_scale_indices) != rows * row_idx_bytes:
        raise ValueError("ue8m0_scale_indices byte length mismatch")

    qw = (
        np.frombuffer(pack.qweight, dtype="<u4")
        .astype(np.uint32, copy=False)
        .reshape(rows, words_per_row)
    )
    nibbles = ((qw[:, :, None] >> _WORD_SHIFTS_U32) & np.uint32(0xF)).astype(np.uint8)

    idx_2d = np.frombuffer(pack.ue8m0_scale_indices, dtype=np.uint8).reshape(rows, row_idx_bytes)
    codes_2d = unpack_fixed_3bit_rows_le_numpy(idx_2d, groups_per_row)

    scale_dict = np.frombuffer(pack.ue8m0_scale_dict, dtype=np.uint8)
    safe_codes = np.minimum(codes_2d, np.uint8(UE8M0_V2_DICT_SIZE - 1))
    scales = scale_dict[safe_codes].copy()

    is_esc = codes_2d == np.uint8(UE8M0_V2_ESCAPE_CODE)
    num_esc = int(np.count_nonzero(is_esc))
    esc_arr = np.frombuffer(pack.ue8m0_scale_escapes, dtype=np.uint8)
    if num_esc != int(esc_arr.size):
        raise ValueError(
            f"ue8m0_scale_escapes length mismatch: indices mark {num_esc} escapes, "
            f"got {esc_arr.size}"
        )
    if num_esc == 0:
        if pack.ue8m0_scale_escape_offsets != ():
            raise ValueError(
                "ue8m0_scale_escape_offsets must be empty () when ue8m0_scale_escapes is empty"
            )
    else:
        expected_off = np.empty(rows + 1, dtype=np.int64)
        expected_off[0] = 0
        np.cumsum(np.count_nonzero(is_esc, axis=1), out=expected_off[1:])
        if tuple(int(x) for x in expected_off.tolist()) != tuple(pack.ue8m0_scale_escape_offsets):
            raise ValueError(
                "ue8m0_scale_escape_offsets do not match per-row escape counts in scale indices"
            )
        scales.ravel()[is_esc.ravel()] = esc_arr

    return np.ascontiguousarray(nibbles.reshape(rows, cols)), np.ascontiguousarray(scales)


def dequantize_qat_mxfp4_v2_bf16_bits(pack: QatMxfp4V2MatrixPack) -> np.ndarray:
    """Decode ``QatMxfp4V2MatrixPack`` to exact ``uint16 [N, K]`` BF16 bits (0-ULP vs v1)."""
    nibbles, scales = unpack_qat_mxfp4_v2_numpy(pack)
    qw, sc = pack_qat_mxfp4_numpy(nibbles, scales)
    return dequantize_qat_mxfp4_bf16_bits(qw, sc)


def dequantize_qat_mxfp4(encoded: QatMxfp4Encoded) -> np.ndarray:
    """Dequantize ``QatMxfp4Encoded`` via exact BF16 bits to ``float32 [N, K]``."""
    if encoded.format_version == FORMAT_VERSION_V2 and encoded.v2_pack is not None:
        bf16_u16 = dequantize_qat_mxfp4_v2_bf16_bits(encoded.v2_pack)
    else:
        bf16_u16 = dequantize_qat_mxfp4_bf16_bits(encoded.qweight, encoded.ue8m0_scales)
    return bf16_bits_to_fp32_numpy(bf16_u16)


def transcode_qat_mxfp4(
    e2m1_weights: np.ndarray,
    ue8m0_scales: np.ndarray,
    *,
    canonicalize_neg_zero: bool = False,
    format_version: str = FORMAT_VERSION,
) -> QatMxfp4Encoded:
    """Zero-loss transcoding from an existing discrete QAT E2M1 + UE8M0 checkpoint.

    Accepts ``e2m1_weights`` in any of the three standard physical layouts:
    - Unpacked 4-bit codes: ``uint8 [N, K]`` (each value in ``[0, 15]``)
    - Packed byte pairs (``float4_e2m1fn_x2``): ``uint8 [N, K // 2]`` (low nibble = even col)
    - Packed 32-bit words: ``uint32 [N, K // 8]`` (low nibble = col ``8*w``)
    """
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    sc = np.ascontiguousarray(np.asarray(ue8m0_scales, dtype=np.uint8))
    if sc.ndim != 2:
        raise ValueError(f"ue8m0_scales must be 2D [N, K // 32], got shape {sc.shape}")
    rows, groups_per_row = int(sc.shape[0]), int(sc.shape[1])
    cols = groups_per_row * MXFP4_GROUP_SIZE

    w_arr = np.asarray(e2m1_weights)
    if w_arr.ndim != 2 or int(w_arr.shape[0]) != rows:
        raise ValueError(
            f"e2m1_weights must be 2D with {rows} rows matching ue8m0_scales, got {w_arr.shape}"
        )

    if w_arr.dtype == np.uint32 and int(w_arr.shape[1]) == cols // 8:
        qweight = np.ascontiguousarray(w_arr)
        if canonicalize_neg_zero and qweight.size > 0:
            nibs, _ = unpack_qat_mxfp4_numpy(qweight, sc)
            qweight, sc = pack_qat_mxfp4_numpy(nibs, sc, canonicalize_neg_zero=True)
    elif w_arr.dtype == np.uint8 and int(w_arr.shape[1]) == cols // 2:
        raw_bytes = np.ascontiguousarray(w_arr)
        qweight = np.ascontiguousarray(raw_bytes.view("<u4").astype(np.uint32, copy=False))
        if canonicalize_neg_zero and qweight.size > 0:
            nibs, _ = unpack_qat_mxfp4_numpy(qweight, sc)
            qweight, sc = pack_qat_mxfp4_numpy(nibs, sc, canonicalize_neg_zero=True)
    elif np.issubdtype(w_arr.dtype, np.integer) and int(w_arr.shape[1]) == cols:
        qweight, sc = pack_qat_mxfp4_numpy(w_arr, sc, canonicalize_neg_zero=canonicalize_neg_zero)
    else:
        raise ValueError(
            f"Unsupported e2m1_weights layout {w_arr.dtype} {w_arr.shape} for K={cols}; expected "
            f"uint8 ({rows}, {cols}), uint8 ({rows}, {cols // 2}), or uint32 ({rows}, {cols // 8})"
        )

    if format_version == FORMAT_VERSION_V2:
        v2_pk = _build_qat_mxfp4_v2_from_packed(qweight, sc)
        return QatMxfp4Encoded(
            qweight=qweight,
            ue8m0_scales=sc,
            rows=rows,
            cols=cols,
            sqnr_db=float("inf"),
            effective_bpw=v2_pk.effective_bpw(),
            format_version=FORMAT_VERSION_V2,
            v2_pack=v2_pk,
        )

    bpw = (
        ((qweight.nbytes + sc.nbytes) * 8.0) / float(rows * cols)
        if (rows > 0 and cols > 0)
        else 0.0
    )
    return QatMxfp4Encoded(
        qweight=qweight,
        ue8m0_scales=sc,
        rows=rows,
        cols=cols,
        sqnr_db=float("inf"),
        effective_bpw=bpw,
        format_version=FORMAT_VERSION,
        v2_pack=None,
    )


def quantize_qat_mxfp4(
    weight: np.ndarray,
    *,
    round_input_to_bf16: bool = True,
    format_version: str = FORMAT_VERSION,
) -> QatMxfp4Encoded:
    """Quantize a raw BF16 (``uint16`` bits) or FP32/FP64 weight matrix ``[N, K]`` to OCP MXFP4.

    Follows OCP Microscaling Formats (MX) v1.0 ``float4_e2m1fn`` + ``e8m0`` ``group_32`` rules
    with IEEE round-to-nearest-even tie breaking. On fake-quantized QAT BF16 checkpoints whose
    values already lie on the E2M1×UE8M0 grid, reconstruction is 100% bit-exact (``0 ULP``).
    """
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported format_version {format_version!r}; "
            f"expected one of {SUPPORTED_FORMAT_VERSIONS!r}"
        )
    arr = np.asarray(weight)
    if arr.ndim != 2:
        raise ValueError(f"quantize_qat_mxfp4 expects a 2D [N, K] matrix, got shape {arr.shape}")
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    if cols % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires K % {MXFP4_GROUP_SIZE} == 0, got K={cols}")

    groups_per_row = cols // MXFP4_GROUP_SIZE
    if rows == 0 or cols == 0:
        empty_qw = np.empty((rows, cols // 8), dtype=np.uint32)
        empty_sc = np.empty((rows, groups_per_row), dtype=np.uint8)
        v2_pk = (
            _build_qat_mxfp4_v2_from_packed(empty_qw, empty_sc)
            if format_version == FORMAT_VERSION_V2
            else None
        )
        return QatMxfp4Encoded(
            qweight=empty_qw,
            ue8m0_scales=empty_sc,
            rows=rows,
            cols=cols,
            sqnr_db=float("inf"),
            effective_bpw=0.0,
            format_version=format_version,
            v2_pack=v2_pk,
        )

    if arr.dtype == np.uint16:
        bf16_u16 = np.ascontiguousarray(arr)
        ref_f32 = bf16_bits_to_fp32_numpy(bf16_u16)
    elif np.issubdtype(arr.dtype, np.floating):
        raw_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16_u16 = _fp32_to_bf16_bits(raw_f32)
        ref_f32 = bf16_bits_to_fp32_numpy(bf16_u16) if round_input_to_bf16 else raw_f32
    else:
        raise TypeError(
            f"quantize_qat_mxfp4 expects float or uint16 (BF16 bits) array, got {arr.dtype}"
        )

    bf16_grp = bf16_u16.reshape(rows, groups_per_row, MXFP4_GROUP_SIZE)
    abs_bits = (bf16_grp & np.uint16(0x7FFF)).astype(np.int32)
    has_nan = np.any(abs_bits > 0x7F80, axis=-1)
    amax_bits = np.max(abs_bits, axis=-1)

    amax_exp = amax_bits >> 7
    amax_mant = amax_bits & 0x7F
    # OCP MX v1.0 shared E8M0 scale: max_biased_exp - emax_e2m1 (2), bumping by +1 when
    # amax significand >= 1.75 (mant7 >= 0x60, i.e., |x| >= 7.0 * 2^k, closer to 8.0 than 6.0).
    bump = (amax_exp > 0) & (amax_mant >= 0x60)
    shared_exp = np.clip(amax_exp - 2 + bump.astype(np.int32), 0, 254)
    shared_exp = np.where(amax_bits == 0, 0, shared_exp)
    shared_exp = np.where(has_nan, UE8M0_NAN, shared_exp)
    ue8m0_scales = np.ascontiguousarray(shared_exp.astype(np.uint8))

    # Scale in float64 via exact exponent shift ldexp(val, 127 - shared_exp) so extreme
    # exponents (0 or 254) never overflow or lose precision.
    vals_f64 = (
        bf16_bits_to_fp32_numpy(bf16_u16)
        if round_input_to_bf16
        else np.asarray(arr, dtype=np.float64)
    )
    vals_grp = vals_f64.astype(np.float64, copy=False).reshape(
        rows, groups_per_row, MXFP4_GROUP_SIZE
    )
    safe_shift = UE8M0_BIAS - np.where(has_nan, UE8M0_BIAS, shared_exp)
    scaled = np.ldexp(np.abs(vals_grp), safe_shift[:, :, None])

    # IEEE 754 round-to-nearest-even across the 8 E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6]:
    # Even mantissa codes {0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0)} win exact midpoint ties.
    mag = (
        (scaled > 0.25).astype(np.uint8)
        + (scaled >= 0.75).astype(np.uint8)
        + (scaled > 1.25).astype(np.uint8)
        + (scaled >= 1.75).astype(np.uint8)
        + (scaled > 2.50).astype(np.uint8)
        + (scaled >= 3.50).astype(np.uint8)
        + (scaled > 5.00).astype(np.uint8)
    )
    sign_nib = (((bf16_grp >> np.uint16(15)) & np.uint16(1)).astype(np.uint8)) << np.uint8(3)
    # Canonicalize -0.0 (mag == 0) to +0.0 (0x0) and zero out nibbles in NaN-scale blocks.
    nibbles = np.where((mag == 0) | has_nan[:, :, None], np.uint8(0), mag | sign_nib)

    qweight, ue8m0_scales = pack_qat_mxfp4_numpy(
        nibbles.reshape(rows, cols),
        ue8m0_scales,
    )
    recon_f32 = bf16_bits_to_fp32_numpy(dequantize_qat_mxfp4_bf16_bits(qweight, ue8m0_scales))
    sqnr = _sqnr_db(ref_f32, recon_f32)
    if format_version == FORMAT_VERSION_V2:
        v2_pk = _build_qat_mxfp4_v2_from_packed(qweight, ue8m0_scales)
        return QatMxfp4Encoded(
            qweight=qweight,
            ue8m0_scales=ue8m0_scales,
            rows=rows,
            cols=cols,
            sqnr_db=sqnr,
            effective_bpw=v2_pk.effective_bpw(),
            format_version=FORMAT_VERSION_V2,
            v2_pack=v2_pk,
        )

    bpw = ((qweight.nbytes + ue8m0_scales.nbytes) * 8.0) / float(rows * cols)
    return QatMxfp4Encoded(
        qweight=qweight,
        ue8m0_scales=ue8m0_scales,
        rows=rows,
        cols=cols,
        sqnr_db=sqnr,
        effective_bpw=bpw,
        format_version=FORMAT_VERSION,
        v2_pack=None,
    )
