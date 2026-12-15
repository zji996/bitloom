"""BitLoom Bronze (`escape_int3`) Scheme A 3-Word SWAR packer, unpacker, and CUDA GEMM wrapper.

Frozen Gate-1 / Gate-2 physical format:
- Main plane: Scheme A 3-Word SWAR 3-bit two's-complement (`32 weights = 3 x uint32 = 3.00 bpw`).
  Inner values `{-3, -2, -1, 0, +1, +2, +3}`, sentinel `-4` (`0b100`).
  Supports `k_group = 256` (`24 uint32 / block`) and `k_group = 64` (`6 uint32 / block`), as well as
  general multiples of 32 (`k_group <= 1024`).
- Tail stream: Per-block byte-aligned LSB-sign B1 FP8-E4M3 stream (`code = (j << 1) | neg`),
  4 nested modes `w = mode + 3` in `{3, 4, 5, 6}` with 2-instruction LUT-free ALU isomorphism
  `fp8 = (neg << 7) | (0x48 + j + min(j, 4))`, plus `pad4(L)` 4-byte zero guard.
- Hierarchical offsets: Format v2 64-block/page `uint32 page_bases` + `uint16 (mode << 14) | local`.

This module avoids top-level `torch` imports so CPU-only workspace tests run without PyTorch.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from bitloom_core.format_v2 import padded_varstream_byte_len

from bitloom_kernels.jit import (
    KernelExtensionSpec,
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    load_prebuilt_extension_so,
)

if TYPE_CHECKING:
    import torch

ESCAPE_INT3_SENTINEL: int = -4
ESCAPE_INT3_MIN_INNER: int = -3
ESCAPE_INT3_MAX_INNER: int = 3

# B1 32-entry positive FP8-E4M3 integer tail codebook (strictly nested across w in {3, 4, 5, 6}):
#   mode=0 (w=3): j in [0..3]   -> {4, 5, 6, 7}
#   mode=1 (w=4): j in [0..7]   -> {4..11}
#   mode=2 (w=5): j in [0..15]  -> {4..15, 16, 18, 20, 22}
#   mode=3 (w=6): j in [0..31]  -> {4..15, 16..30(step 2), 32..60(step 4), 64..88(step 8)}
ESCAPE_INT3_B1_TAIL_POS_LUT32: tuple[int, ...] = (
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    72,
    80,
    88,
)
ESCAPE_INT3_TAIL_WIDTHS: tuple[int, ...] = (3, 4, 5, 6)
ESCAPE_INT3_TAIL_CAP_COUNT: tuple[int, ...] = (4, 8, 16, 32)
ESCAPE_INT3_PAGE_BLOCKS: int = 64
ESCAPE_INT3_LOCAL_MASK: int = 0x3FFF
ESCAPE_INT3_MODE_SHIFT: int = 14

_B1_TAIL_POS_NP = np.asarray(ESCAPE_INT3_B1_TAIL_POS_LUT32, dtype=np.int32)
_B1_MAG_TO_J = np.full((89,), -1, dtype=np.int32)
for _j, _mag in enumerate(ESCAPE_INT3_B1_TAIL_POS_LUT32):
    _B1_MAG_TO_J[_mag] = _j

ESCAPE_INT3_EXTENSION_SPEC = KernelExtensionSpec(
    name="escape_int3",
    csrc_subdir="escape_int3",
    source_files=("escape_int3_binding.cpp", "escape_int3_cuda.cu"),
    required_files=(
        "escape_int3_binding.cpp",
        "escape_int3_cuda.cu",
        "escape_int3_kernels.cuh",
        "_int3_primitives.cuh",
        "_int3_kernels_impl.cuh",
    ),
    op_names=("escape_int3_gemm", "escape_int3_dequant_fp8"),
    min_runtime_sm=80,
)

_LOADED_ESCAPE_INT3_SO_PATH: Path | None = None


def csrc_escape_int3_dir() -> Path:
    """Return the directory containing `escape_int3` CUDA/C++ extension sources."""
    return csrc_dir_for("escape_int3")


def is_escape_int3_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        import shutil  # noqa: PLC0415

        import torch  # noqa: PLC0415

        from bitloom_kernels.jit import detect_nvidia_cuda_home  # noqa: PLC0415

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability()
        if major * 10 + minor < min_sm:
            return False
        if _LOADED_ESCAPE_INT3_SO_PATH is not None:
            return True
        src_dir = csrc_escape_int3_dir()
        torch_cuda = getattr(torch.version, "cuda", None)
        if (
            find_prebuilt_extension_so(
                ESCAPE_INT3_EXTENSION_SPEC.name,
                target_arch=f"sm_{major}{minor}",
                source_dir=src_dir,
                torch_version=torch.__version__,
                cuda_version=torch_cuda,
            )
            is not None
        ):
            return True
        if not all(
            (src_dir / fname).is_file() for fname in ESCAPE_INT3_EXTENSION_SPEC.required_files
        ):
            return False
        if detect_nvidia_cuda_home(torch_cuda) is not None:
            return True
        return shutil.which("nvcc") is not None
    except Exception:
        return False


def load_escape_int3_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled `bitloom::escape_int3_gemm` CUDA library."""
    global _LOADED_ESCAPE_INT3_SO_PATH
    if _LOADED_ESCAPE_INT3_SO_PATH is not None and not force_rebuild:
        return _LOADED_ESCAPE_INT3_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom escape_int3 kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom escape_int3 CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            ESCAPE_INT3_EXTENSION_SPEC.name,
            target_arch=arch,
            source_dir=csrc_escape_int3_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_ESCAPE_INT3_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        ESCAPE_INT3_EXTENSION_SPEC,
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_ESCAPE_INT3_SO_PATH = so_path
    return so_path


def b1_code_to_fp8_e4m3_u8(code: int) -> int:
    """Exact 2-instruction LUT-free ALU mapping for B1 code `(j << 1) | neg` -> FP8-E4M3 byte."""
    c = int(code) & 0x3F
    j = c >> 1
    neg = c & 1
    return (neg << 7) | (0x48 + j + min(j, 4))


def b1_code_to_f32_bits(code: int) -> int:
    """Exact 0-ULP IEEE-754 FP32 bit pattern for B1 code `(j << 1) | neg` (lower 20 bits == 0)."""
    c = int(code) & 0x3F
    j = c >> 1
    neg = c & 1
    fp8_mag = 0x48 + j + min(j, 4)
    return (neg << 31) | (0x3C000000 + (fp8_mag << 20))


def _build_hierarchical_offsets_np(
    blk_byte_counts: np.ndarray,
    blk_modes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Format v2 64-block/page hierarchical offsets (vectorized NumPy)."""
    num_blocks = int(blk_byte_counts.shape[0])
    cum = np.empty((num_blocks + 1,), dtype=np.uint64)
    cum[0] = 0
    if num_blocks > 0:
        np.cumsum(blk_byte_counts.astype(np.uint64), out=cum[1:])

    page_idx = np.arange(num_blocks + 1, dtype=np.int64) // ESCAPE_INT3_PAGE_BLOCKS
    num_pages = (num_blocks // ESCAPE_INT3_PAGE_BLOCKS) + 1
    page_starts = np.arange(num_pages, dtype=np.int64) * ESCAPE_INT3_PAGE_BLOCKS
    page_bases_u64 = cum[page_starts]
    if page_bases_u64.size > 0 and int(page_bases_u64[-1]) > 0xFFFFFFFF:
        raise ValueError(f"escape_values byte length exceeds uint32 max: {int(page_bases_u64[-1])}")
    local = cum - page_bases_u64[page_idx]
    if local.size > 0 and int(np.max(local)) > ESCAPE_INT3_LOCAL_MASK:
        raise ValueError(f"local byte offset overflow: max={int(np.max(local))} > 16383")

    modes_ext = np.zeros((num_blocks + 1,), dtype=np.uint16)
    if num_blocks > 0:
        modes_ext[:num_blocks] = blk_modes.astype(np.uint16) & np.uint16(0x3)
    local_u16 = (modes_ext << np.uint16(ESCAPE_INT3_MODE_SHIFT)) | local.astype(np.uint16)
    return page_bases_u64.astype(np.uint32), local_u16.astype(np.uint16)


@dataclass(frozen=True)
class EscapeInt3Pack:
    """Pure-NumPy packed representation of a 2D matrix in BitLoom Bronze (`escape_int3`)."""

    main_plane: np.ndarray  # uint32 [N, num_k_blocks, (k_group // 32) * 3]
    escape_values: np.ndarray  # uint8 [pad4(L)]
    offset_page_bases: np.ndarray  # uint32 [(B // 64) + 1]
    offset_local_u16: np.ndarray  # uint16 [B + 1]
    rows: int
    cols: int
    k_group: int = 256
    escape_logical_bytes: int = 0

    @property
    def num_k_blocks(self) -> int:
        if self.rows == 0 or self.cols == 0:
            return 0
        return int(self.main_plane.shape[1])

    @property
    def num_blocks(self) -> int:
        return self.rows * self.num_k_blocks

    @property
    def total_bytes(self) -> int:
        return (
            int(self.main_plane.nbytes)
            + int(self.escape_values.nbytes)
            + int(self.offset_page_bases.nbytes)
            + int(self.offset_local_u16.nbytes)
        )

    def block_offset(self, idx: int) -> int:
        return int(self.offset_page_bases[idx // ESCAPE_INT3_PAGE_BLOCKS]) + (
            int(self.offset_local_u16[idx]) & ESCAPE_INT3_LOCAL_MASK
        )

    def block_mode(self, blk_idx: int) -> int:
        return int(self.offset_local_u16[blk_idx]) >> ESCAPE_INT3_MODE_SHIFT


def pack_escape_int3_numpy(
    q_matrix: np.ndarray,
    *,
    k_group: int = 256,
    force_mode: int | None = None,
) -> EscapeInt3Pack:
    """Vectorized Scheme A + B1 3/4/5/6-bit encoder for `escape_int3` (pure NumPy)."""
    if k_group <= 0 or k_group % 32 != 0 or k_group > 1024:
        raise ValueError(f"k_group must be a multiple of 32 in [32..1024], got {k_group}")
    if force_mode is not None and force_mode not in (0, 1, 2, 3):
        raise ValueError(f"force_mode must be None or in {{0, 1, 2, 3}}, got {force_mode!r}")

    q = np.asarray(q_matrix, dtype=np.int32)
    if q.ndim != 2:
        raise ValueError(f"q_matrix must be 2D [N, K], got shape {q.shape}")
    rows, cols = int(q.shape[0]), int(q.shape[1])
    groups_per_block = k_group // 32
    words_per_block = groups_per_block * 3

    if rows == 0 or cols == 0:
        return EscapeInt3Pack(
            main_plane=np.empty((rows, 0, words_per_block), dtype=np.uint32),
            escape_values=np.zeros((padded_varstream_byte_len(0),), dtype=np.uint8),
            offset_page_bases=np.zeros((1,), dtype=np.uint32),
            offset_local_u16=np.zeros((1,), dtype=np.uint16),
            rows=rows,
            cols=cols,
            k_group=k_group,
            escape_logical_bytes=0,
        )

    num_kb = (cols + k_group - 1) // k_group
    cols_pad = num_kb * k_group
    if cols_pad > cols:
        q_pad = np.pad(q, ((0, 0), (0, cols_pad - cols)), mode="constant", constant_values=0)
    else:
        q_pad = np.ascontiguousarray(q)

    abs_q = np.abs(q_pad)
    is_esc = abs_q > ESCAPE_INT3_MAX_INNER
    if np.any(is_esc):
        esc_mags = abs_q[is_esc]
        if int(np.max(esc_mags)) > 88:
            raise ValueError(f"Value magnitude {int(np.max(esc_mags))} exceeds B1 max (88)")
        esc_j_check = _B1_MAG_TO_J[esc_mags]
        if np.any(esc_j_check < 0):
            bad = int(esc_mags[esc_j_check < 0][0])
            raise ValueError(f"Value magnitude {bad} is not on the exact B1 FP8-E4M3 grid")

    # 1. Pack Scheme A 3-Word SWAR main plane
    main_vals = np.where(is_esc, np.int32(ESCAPE_INT3_SENTINEL), q_pad)
    u3 = (main_vals & np.int32(0x7)).astype(np.uint32).reshape(rows, num_kb, groups_per_block, 4, 8)
    u0 = u3[..., 0, :]
    u1 = u3[..., 1, :]
    u2 = u3[..., 2, :]
    u3g = u3[..., 3, :]
    sh = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, None, :]

    w0 = np.bitwise_or.reduce(
        ((u0 & np.uint32(3)) << sh) | ((u1 & np.uint32(3)) << (sh + np.uint32(2))),
        axis=-1,
    )
    w1 = np.bitwise_or.reduce(
        ((u2 & np.uint32(3)) << sh) | ((u3g & np.uint32(3)) << (sh + np.uint32(2))),
        axis=-1,
    )
    w2 = np.bitwise_or.reduce(
        (((u0 >> np.uint32(2)) & np.uint32(1)) << (sh + np.uint32(2)))
        | (((u1 >> np.uint32(2)) & np.uint32(1)) << (sh + np.uint32(3)))
        | (((u2 >> np.uint32(2)) & np.uint32(1)) << sh)
        | (((u3g >> np.uint32(2)) & np.uint32(1)) << (sh + np.uint32(1))),
        axis=-1,
    )
    main_plane = np.stack([w0, w1, w2], axis=-1).reshape(rows, num_kb, words_per_block)
    main_plane = np.ascontiguousarray(main_plane, dtype=np.uint32)

    # 2. Compute per-block escape modes and byte counts
    num_blocks = rows * num_kb
    is_esc_blk = is_esc.reshape(num_blocks, k_group)
    q_blk = q_pad.reshape(num_blocks, k_group)
    esc_counts = np.sum(is_esc_blk, axis=1, dtype=np.int32)

    if force_mode is not None:
        blk_modes = np.full((num_blocks,), int(force_mode), dtype=np.int32)
        if np.any(is_esc):
            max_j_allowed = ESCAPE_INT3_TAIL_CAP_COUNT[force_mode] - 1
            blk_mags = np.where(is_esc_blk, np.abs(q_blk), 0)
            max_mag_needed = int(np.max(blk_mags))
            if max_mag_needed > ESCAPE_INT3_B1_TAIL_POS_LUT32[max_j_allowed]:
                raise ValueError(
                    f"force_mode={force_mode} (max={ESCAPE_INT3_B1_TAIL_POS_LUT32[max_j_allowed]}) "
                    f"cannot represent magnitude {max_mag_needed}"
                )
    else:
        blk_max_mag = np.max(np.where(is_esc_blk, np.abs(q_blk), 0), axis=1)
        blk_modes = np.zeros((num_blocks,), dtype=np.int32)
        blk_modes = np.where(blk_max_mag > 7, 1, blk_modes)
        blk_modes = np.where(blk_max_mag > 11, 2, blk_modes)
        blk_modes = np.where(blk_max_mag > 22, 3, blk_modes)

    blk_widths = blk_modes + 3
    blk_byte_counts = np.where(esc_counts > 0, (esc_counts * blk_widths + 7) // 8, 0).astype(
        np.int32
    )
    blk_byte_starts = np.empty((num_blocks + 1,), dtype=np.int64)
    blk_byte_starts[0] = 0
    np.cumsum(blk_byte_counts, dtype=np.int64, out=blk_byte_starts[1:])
    logical_len = int(blk_byte_starts[-1])
    padded_len = padded_varstream_byte_len(logical_len)

    # 3. Vectorized LSB-first per-block variable-width bit packing
    esc_buf = np.zeros((padded_len,), dtype=np.uint8)
    total_esc = int(np.sum(esc_counts, dtype=np.int64))
    if total_esc > 0:
        nz_blk, nz_pos = np.nonzero(is_esc_blk)
        esc_vals = q_blk[nz_blk, nz_pos]
        j_idx = _B1_MAG_TO_J[np.abs(esc_vals)].astype(np.uint16)
        neg_bit = (esc_vals < 0).astype(np.uint16)
        codes = (j_idx << np.uint16(1)) | neg_bit

        # Local rank within each block: index - block_esc_start[nz_blk]
        blk_esc_starts = np.empty((num_blocks,), dtype=np.int64)
        blk_esc_starts[0] = 0
        if num_blocks > 1:
            np.cumsum(esc_counts[:-1], dtype=np.int64, out=blk_esc_starts[1:])
        ranks = np.arange(total_esc, dtype=np.int64) - blk_esc_starts[nz_blk]
        widths_per_esc = blk_widths[nz_blk].astype(np.int64)
        bit_pos = ranks * widths_per_esc
        byte_pos = blk_byte_starts[nz_blk] + (bit_pos >> 3)
        bit_off = (bit_pos & 7).astype(np.uint16)

        shifted = codes << bit_off
        lo_bytes = (shifted & np.uint16(0xFF)).astype(np.uint8)
        np.bitwise_or.at(esc_buf, byte_pos, lo_bytes)

        spill = (bit_off + widths_per_esc) > 8
        if np.any(spill):
            hi_bytes = ((shifted[spill] >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
            np.bitwise_or.at(esc_buf, byte_pos[spill] + 1, hi_bytes)

    page_bases, local_u16 = _build_hierarchical_offsets_np(blk_byte_counts, blk_modes)
    return EscapeInt3Pack(
        main_plane=main_plane,
        escape_values=esc_buf,
        offset_page_bases=page_bases,
        offset_local_u16=local_u16,
        rows=rows,
        cols=cols,
        k_group=k_group,
        escape_logical_bytes=logical_len,
    )


def unpack_escape_int3_numpy(pack: EscapeInt3Pack) -> np.ndarray:
    """Vectorized bit-exact decoder for `EscapeInt3Pack` (pure NumPy)."""
    rows, cols, k_group = pack.rows, pack.cols, pack.k_group
    if rows == 0 or cols == 0:
        return np.zeros((rows, cols), dtype=np.int32)

    num_kb = pack.num_k_blocks
    groups_per_block = k_group // 32
    mp = pack.main_plane.reshape(rows, num_kb, groups_per_block, 3)
    w0 = mp[..., 0]
    w1 = mp[..., 1]
    w2 = mp[..., 2]

    m_lo = np.uint32(0x33333333)
    m_hi = np.uint32(0x44444444)
    n0 = (w0 & m_lo) | (w2 & m_hi)
    n1 = ((w0 >> np.uint32(2)) & m_lo) | ((w2 >> np.uint32(1)) & m_hi)
    n2 = (w1 & m_lo) | ((w2 << np.uint32(2)) & m_hi)
    n3 = ((w1 >> np.uint32(2)) & m_lo) | ((w2 << np.uint32(1)) & m_hi)

    nibs4 = np.stack([n0, n1, n2, n3], axis=-1)  # [N, num_kb, g, 4]
    sh = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, None, None, :]
    u3 = ((nibs4[..., None] >> sh) & np.uint32(0x7)).astype(np.int32)
    signed = np.where(u3 >= 4, u3 - 8, u3).reshape(rows * num_kb, k_group)

    is_esc_blk = signed == ESCAPE_INT3_SENTINEL
    esc_counts = np.sum(is_esc_blk, axis=1, dtype=np.int32)
    total_esc = int(np.sum(esc_counts, dtype=np.int64))
    if total_esc > 0:
        num_blocks = rows * num_kb
        blk_ids = np.arange(num_blocks, dtype=np.int64)
        blk_starts = pack.offset_page_bases[blk_ids // ESCAPE_INT3_PAGE_BLOCKS].astype(np.int64) + (
            pack.offset_local_u16[:num_blocks].astype(np.int64) & ESCAPE_INT3_LOCAL_MASK
        )
        blk_widths = (
            pack.offset_local_u16[:num_blocks].astype(np.int64) >> ESCAPE_INT3_MODE_SHIFT
        ) + 3

        blk_esc_starts = np.empty((num_blocks,), dtype=np.int64)
        blk_esc_starts[0] = 0
        if num_blocks > 1:
            np.cumsum(esc_counts[:-1], dtype=np.int64, out=blk_esc_starts[1:])

        nz_blk, nz_pos = np.nonzero(is_esc_blk)
        ranks = np.arange(total_esc, dtype=np.int64) - blk_esc_starts[nz_blk]
        w_per = blk_widths[nz_blk]
        bit_pos = ranks * w_per
        byte_pos = blk_starts[nz_blk] + (bit_pos >> 3)
        bit_off = (bit_pos & 7).astype(np.uint16)

        esc_u8 = pack.escape_values
        u16 = esc_u8[byte_pos].astype(np.uint16) | (
            esc_u8[byte_pos + 1].astype(np.uint16) << np.uint16(8)
        )
        masks = ((np.uint16(1) << w_per.astype(np.uint16)) - np.uint16(1)).astype(np.uint16)
        codes = (u16 >> bit_off) & masks
        j_idx = (codes >> np.uint16(1)).astype(np.intp)
        neg = (codes & np.uint16(1)) != 0
        mags = _B1_TAIL_POS_NP[j_idx]
        signed[nz_blk, nz_pos] = np.where(neg, -mags, mags)

    return np.ascontiguousarray(signed.reshape(rows, num_kb * k_group)[:, :cols], dtype=np.int32)


def slice_escape_int3_n_numpy(
    pack: EscapeInt3Pack,
    row_start: int,
    row_end: int,
) -> EscapeInt3Pack:
    """Zero-unpack Column-Parallel TP row slice `[row_start, row_end)`."""
    if not (0 <= row_start <= row_end <= pack.rows):
        raise ValueError(f"invalid row slice [{row_start}, {row_end}) for {pack.rows} rows")
    new_rows = row_end - row_start
    num_kb = pack.num_k_blocks
    b0 = row_start * num_kb
    b1 = row_end * num_kb
    mp_slice = np.ascontiguousarray(pack.main_plane[row_start:row_end])

    if b0 == b1:
        return EscapeInt3Pack(
            main_plane=mp_slice,
            escape_values=np.zeros((padded_varstream_byte_len(0),), dtype=np.uint8),
            offset_page_bases=np.zeros((1,), dtype=np.uint32),
            offset_local_u16=np.zeros((1,), dtype=np.uint16),
            rows=new_rows,
            cols=pack.cols,
            k_group=pack.k_group,
            escape_logical_bytes=0,
        )

    esc_start = pack.block_offset(b0)
    esc_end = pack.block_offset(b1)
    logical_len = esc_end - esc_start
    padded_len = padded_varstream_byte_len(logical_len)
    esc_slice = np.zeros((padded_len,), dtype=np.uint8)
    if logical_len > 0:
        esc_slice[:logical_len] = pack.escape_values[esc_start:esc_end]

    blk_ids = np.arange(b0, b1 + 1, dtype=np.int64)
    offs = pack.offset_page_bases[blk_ids // ESCAPE_INT3_PAGE_BLOCKS].astype(np.int64) + (
        pack.offset_local_u16[blk_ids].astype(np.int64) & ESCAPE_INT3_LOCAL_MASK
    )
    counts = np.diff(offs).astype(np.int32)
    modes = (pack.offset_local_u16[b0:b1].astype(np.int32) >> ESCAPE_INT3_MODE_SHIFT) & 0x3
    pb, loc = _build_hierarchical_offsets_np(counts, modes)
    return EscapeInt3Pack(
        main_plane=mp_slice,
        escape_values=esc_slice,
        offset_page_bases=pb,
        offset_local_u16=loc,
        rows=new_rows,
        cols=pack.cols,
        k_group=pack.k_group,
        escape_logical_bytes=logical_len,
    )


def slice_escape_int3_k_numpy(
    pack: EscapeInt3Pack,
    col_start: int,
    col_end: int,
) -> EscapeInt3Pack:
    """Zero-unpack Row-Parallel TP K-block aligned column slice `[col_start, col_end)`."""
    if not (0 <= col_start <= col_end <= pack.cols):
        raise ValueError(f"invalid col slice [{col_start}, {col_end}) for {pack.cols} cols")
    if col_start % pack.k_group != 0:
        raise ValueError(f"col_start ({col_start}) must be divisible by k_group={pack.k_group}")
    if col_end != pack.cols and col_end % pack.k_group != 0:
        raise ValueError(
            f"col_end ({col_end}) must equal cols ({pack.cols}) or be divisible by {pack.k_group}"
        )
    new_cols = col_end - col_start
    num_kb = pack.num_k_blocks
    kb0 = col_start // pack.k_group
    kb1 = (col_end + pack.k_group - 1) // pack.k_group
    mp_slice = np.ascontiguousarray(pack.main_plane[:, kb0:kb1, :])

    if pack.rows == 0 or kb0 == kb1:
        return EscapeInt3Pack(
            main_plane=mp_slice,
            escape_values=np.zeros((padded_varstream_byte_len(0),), dtype=np.uint8),
            offset_page_bases=np.zeros((1,), dtype=np.uint32),
            offset_local_u16=np.zeros((1,), dtype=np.uint16),
            rows=pack.rows,
            cols=new_cols,
            k_group=pack.k_group,
            escape_logical_bytes=0,
        )

    esc_chunks: list[np.ndarray] = []
    counts_list: list[np.ndarray] = []
    modes_list: list[np.ndarray] = []
    for r in range(pack.rows):
        b0 = r * num_kb + kb0
        b1 = r * num_kb + kb1
        row_s = pack.block_offset(b0)
        row_e = pack.block_offset(b1)
        if row_e > row_s:
            esc_chunks.append(pack.escape_values[row_s:row_e])
        blk_ids = np.arange(b0, b1 + 1, dtype=np.int64)
        offs = pack.offset_page_bases[blk_ids // ESCAPE_INT3_PAGE_BLOCKS].astype(np.int64) + (
            pack.offset_local_u16[blk_ids].astype(np.int64) & ESCAPE_INT3_LOCAL_MASK
        )
        counts_list.append(np.diff(offs).astype(np.int32))
        modes_list.append(
            (pack.offset_local_u16[b0:b1].astype(np.int32) >> ESCAPE_INT3_MODE_SHIFT) & 0x3
        )

    logical_len = sum(int(c.size) for c in esc_chunks)
    padded_len = padded_varstream_byte_len(logical_len)
    esc_buf = np.zeros((padded_len,), dtype=np.uint8)
    if logical_len > 0:
        esc_buf[:logical_len] = np.concatenate(esc_chunks)

    counts = np.concatenate(counts_list)
    modes = np.concatenate(modes_list)
    pb, loc = _build_hierarchical_offsets_np(counts, modes)
    return EscapeInt3Pack(
        main_plane=mp_slice,
        escape_values=esc_buf,
        offset_page_bases=pb,
        offset_local_u16=loc,
        rows=pack.rows,
        cols=new_cols,
        k_group=pack.k_group,
        escape_logical_bytes=logical_len,
    )


@dataclass(frozen=True)
class EscapeInt3GpuWeight:
    """Packed GPU weight representation for BitLoom Bronze (`escape_int3`) fused CUDA GEMM."""

    main_plane: Any  # torch.Tensor [N, num_k_blocks, (k_group // 32) * 3], uint32
    escape_values: Any  # torch.Tensor [pad4(L)], uint8
    offset_page_bases: Any  # torch.Tensor [(B // 64) + 1], uint32
    offset_local_u16: Any  # torch.Tensor [B + 1], uint16
    row_scale: Any  # torch.Tensor [N], float32
    out_features: int
    in_features: int
    k_group: int = 256
    input_scale: Any | None = None  # optional torch.Tensor [K], bfloat16

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def total_bytes(self) -> int:
        extra = (
            int(self.input_scale.numel() * self.input_scale.element_size())
            if self.input_scale is not None
            else 0
        )
        return (
            int(self.main_plane.numel() * self.main_plane.element_size())
            + int(self.escape_values.numel() * self.escape_values.element_size())
            + int(self.offset_page_bases.numel() * self.offset_page_bases.element_size())
            + int(self.offset_local_u16.numel() * self.offset_local_u16.element_size())
            + int(self.row_scale.numel() * self.row_scale.element_size())
            + extra
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def to(self, device: Any) -> EscapeInt3GpuWeight:
        """Move all packed tensors to `device`."""
        return EscapeInt3GpuWeight(
            main_plane=self.main_plane.to(device=device).contiguous(),
            escape_values=self.escape_values.to(device=device).contiguous(),
            offset_page_bases=self.offset_page_bases.to(device=device).contiguous(),
            offset_local_u16=self.offset_local_u16.to(device=device).contiguous(),
            row_scale=self.row_scale.to(device=device).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
            input_scale=(
                self.input_scale.to(device=device).contiguous()
                if self.input_scale is not None
                else None
            ),
        )

    @classmethod
    def from_pack(
        cls,
        pack: EscapeInt3Pack,
        row_scale: Any,
        *,
        input_scale: Any | None = None,
        device: Any = "cpu",
    ) -> EscapeInt3GpuWeight:
        """Materialize a GPU/CPU `EscapeInt3GpuWeight` directly from an `EscapeInt3Pack`."""
        import torch  # noqa: PLC0415

        mp_t = torch.from_numpy(np.ascontiguousarray(pack.main_plane)).to(device=device)
        ev_t = torch.from_numpy(np.ascontiguousarray(pack.escape_values)).to(device=device)
        pb_t = torch.from_numpy(np.ascontiguousarray(pack.offset_page_bases)).to(device=device)
        loc_t = torch.from_numpy(np.ascontiguousarray(pack.offset_local_u16)).to(device=device)
        rs_t = torch.as_tensor(row_scale, dtype=torch.float32, device=device).contiguous()
        is_t = (
            torch.as_tensor(input_scale, dtype=torch.bfloat16, device=device).contiguous()
            if input_scale is not None
            else None
        )
        return cls(
            main_plane=mp_t.contiguous(),
            escape_values=ev_t.contiguous(),
            offset_page_bases=pb_t.contiguous(),
            offset_local_u16=loc_t.contiguous(),
            row_scale=rs_t,
            out_features=pack.rows,
            in_features=pack.cols,
            k_group=pack.k_group,
            input_scale=is_t,
        )


def pack_escape_int3_for_gpu(
    q_matrix: Any,
    row_scale: Any,
    *,
    k_group: int = 256,
    input_scale: Any | None = None,
    force_mode: int | None = None,
    device: Any = None,
) -> EscapeInt3GpuWeight:
    """Pack a 2D integer matrix (`np.ndarray` or `torch.Tensor`) for `escape_int3` GEMM."""
    import torch  # noqa: PLC0415

    if isinstance(q_matrix, torch.Tensor):
        q_np = q_matrix.detach().to(device="cpu", dtype=torch.int32).numpy()
        default_dev = q_matrix.device
    else:
        q_np = np.asarray(q_matrix, dtype=np.int32)
        default_dev = "cpu"

    target_dev = default_dev if device is None else device
    pack = pack_escape_int3_numpy(q_np, k_group=k_group, force_mode=force_mode)
    return EscapeInt3GpuWeight.from_pack(
        pack, row_scale, input_scale=input_scale, device=target_dev
    )


def unpack_escape_int3_from_gpu(weight: EscapeInt3GpuWeight | EscapeInt3Pack) -> Any:
    """Bit-exact unpack of `EscapeInt3GpuWeight` (returns `torch.Tensor`) or `EscapeInt3Pack`."""
    if isinstance(weight, EscapeInt3Pack):
        return unpack_escape_int3_numpy(weight)

    import torch  # noqa: PLC0415

    pack = EscapeInt3Pack(
        main_plane=weight.main_plane.detach().cpu().numpy(),
        escape_values=weight.escape_values.detach().cpu().numpy(),
        offset_page_bases=weight.offset_page_bases.detach().cpu().numpy(),
        offset_local_u16=weight.offset_local_u16.detach().cpu().numpy(),
        rows=weight.out_features,
        cols=weight.in_features,
        k_group=weight.k_group,
    )
    arr = unpack_escape_int3_numpy(pack)
    return torch.from_numpy(arr).to(device=weight.main_plane.device)


def escape_int3_gemm(
    x: torch.Tensor,
    weight: EscapeInt3GpuWeight,
) -> torch.Tensor:
    """Execute fused WxA16 `escape_int3` GEMM (`Y = (X * input_scale) @ W^T`, BF16 out)."""
    import torch  # noqa: PLC0415

    load_escape_int3_extension()
    if x.ndim < 2:
        raise ValueError(f"x must have >= 2 dims [..., K], got shape {tuple(x.shape)}")
    orig_shape = x.shape[:-1]
    k_dim = int(x.shape[-1])
    if k_dim != weight.in_features:
        raise ValueError(f"x last dim {k_dim} != weight.in_features {weight.in_features}")
    x_2d = x.reshape(-1, k_dim).contiguous()
    out_2d = torch.ops.bitloom.escape_int3_gemm(
        x_2d,
        weight.main_plane,
        weight.escape_values,
        weight.offset_page_bases,
        weight.offset_local_u16,
        weight.row_scale,
        weight.input_scale,
    )
    return out_2d.reshape(*orig_shape, weight.out_features)


def escape_int3_dequant_fp8(weight: EscapeInt3GpuWeight) -> torch.Tensor:
    """Unpack `escape_int3` packed weight directly to raw FP8-E4M3 bytes (`uint8 [N, K]`)."""
    import torch  # noqa: PLC0415

    load_escape_int3_extension()
    return torch.ops.bitloom.escape_int3_dequant_fp8(
        weight.main_plane,
        weight.escape_values,
        weight.offset_page_bases,
        weight.offset_local_u16,
        weight.in_features,
    )
