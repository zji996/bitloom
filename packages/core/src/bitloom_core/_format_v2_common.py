"""Shared constants, varstream helpers, and HierarchicalOffsets for BitLoom Format v2."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from bitloom_core.schema import (
    ESCAPE_V2_LOCAL_OFFSET_MASK,
    ESCAPE_V2_OFFSET_PAGE_BLOCKS,
    HIERARCHICAL_OFFSET_PAGE_BLOCKS,
)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

HIERARCHICAL_PAGE_BLOCKS = HIERARCHICAL_OFFSET_PAGE_BLOCKS
HIERARCHICAL_LOCAL_MAX = 0xFFFF
ESCAPE_V2_PAGE_BLOCKS = ESCAPE_V2_OFFSET_PAGE_BLOCKS
ESCAPE_V2_LOCAL_MASK = ESCAPE_V2_LOCAL_OFFSET_MASK
ESCAPE_V2_MODE_SHIFT = 14
UINT32_MAX = 0xFFFFFFFF
VARSTREAM_MAX_LOGICAL_BYTES = UINT32_MAX  # P0-B hard cap: logical length < 2^32 bytes (4 GiB)

BITMAP_V2_L1_DICT_SIZE = 3
BITMAP_V2_L2_DICT_SIZE = 7
BITMAP_V2_TOTAL_DICT_SIZE = BITMAP_V2_L1_DICT_SIZE + BITMAP_V2_L2_DICT_SIZE  # 10
BITMAP_V2_L2_ESCAPE_CODE = 7
BITMAP_V2_PER_MATRIX_DICT_MAX_COLS = 256

TAIL_MODE_4BIT = 0
TAIL_MODE_5BIT = 1
TAIL_MODE_6BIT = 2
TAIL_MODE_RESERVED = 3
TAIL_MODE_TO_BITS: tuple[int, ...] = (4, 5, 6)

UE8M0_V2_DICT_SIZE = 7
UE8M0_V2_ESCAPE_CODE = 7


# ---------------------------------------------------------------------------
# Generic little-endian per-block bit-stream helpers (3 / 4 / 5 / 6 bits)
# ---------------------------------------------------------------------------


def packed_bits_byte_len(count: int, bit_width: int) -> int:
    """Return byte length for ``count`` tightly packed ``bit_width``-bit unsigned codes."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if bit_width not in (3, 4, 5, 6):
        raise ValueError(f"bit_width must be in (3, 4, 5, 6), got {bit_width}")
    return (count * bit_width + 7) // 8


def padded_varstream_byte_len(total_count: int) -> int:
    """Return 4B-aligned byte length plus a 4B zero guard word for 1D variable-width streams.

    Computes ``((total_count + 3) // 4 + 1) * 4`` (adds 4..7 trailing zero bytes).

    Safety contract (P0-A / P0-B):
    - **P0-A**: Guarantees branchless 32-bit double-word funnel-shift loads ``u32[wi]`` /
      ``u32[wi + 1]`` at any valid block start, NOT unbounded 16B ``cp.async`` transfers past the
      buffer tail. CUDA kernels MUST use bounded tail copies / safe fallback for the final block
      and keep SMEM window guard padding.
    - **P0-B**: Single variable-width stream logical length is hard-capped at ``< 2^32`` bytes
      (4 GiB, i.e. ``total_count <= 0xFFFFFFFF``); larger tensors (e.g. giant 3D MoE experts) MUST
      be sharded along N or E.
    """
    if total_count < 0:
        raise ValueError(f"total_count must be non-negative, got {total_count}")
    if total_count > VARSTREAM_MAX_LOGICAL_BYTES:
        raise ValueError(
            f"variable-width stream logical length {total_count} exceeds hard limit "
            f"< 2^32 bytes (4 GiB / {VARSTREAM_MAX_LOGICAL_BYTES}); shard tensor along N or E"
        )
    return ((total_count + 3) // 4 + 1) * 4


def pad_varstream_bytes(data: bytes | bytearray) -> bytes:
    """Zero-pad a 1D variable-width byte stream to ``((len(data) + 3) // 4 + 1) * 4`` bytes."""
    logical_len = len(data)
    padded_len = padded_varstream_byte_len(logical_len)
    return bytes(data) + b"\x00" * (padded_len - logical_len)


def _validate_varstream_buffer(buf: bytes, logical_len: int, *, name: str) -> None:
    """Strictly validate ``len(buf) == padded_varstream_byte_len(logical_len)`` & zero guard."""
    expected_len = padded_varstream_byte_len(logical_len)
    if len(buf) != expected_len:
        raise ValueError(
            f"{name} physical byte length ({len(buf)}) != "
            f"padded_varstream_byte_len(total_count={logical_len}) ({expected_len})"
        )
    if any(buf[logical_len:]):
        raise ValueError(
            f"non-zero trailing guard bytes in {name} past logical length {logical_len}"
        )


def _count_bitmap_escapes(exp_bitmap: bytes) -> int:
    """Count exact 2-bit ``0b11`` escape codes in a packed LE ``uint32`` exp_bitmap via SWAR."""
    total = 0
    for (w,) in struct.iter_unpack("<I", exp_bitmap):
        total += ((w & (w >> 1)) & 0x55555555).bit_count()
    return total


def pack_fixed_bits_le(codes: Sequence[int], bit_width: int) -> bytes:
    """Pack ``count`` unsigned ``bit_width``-bit codes LSB-first into ``ceil(n*w/8)`` bytes."""
    if bit_width not in (3, 4, 5, 6):
        raise ValueError(f"bit_width must be in (3, 4, 5, 6), got {bit_width}")
    count = len(codes)
    if count == 0:
        return b""
    max_code = (1 << bit_width) - 1
    out = bytearray(packed_bits_byte_len(count, bit_width))
    acc = 0
    acc_bits = 0
    out_idx = 0
    for code in codes:
        c = int(code)
        if not (0 <= c <= max_code):
            raise ValueError(f"{bit_width}-bit code out of range [0, {max_code}]: {c}")
        acc |= c << acc_bits
        acc_bits += bit_width
        while acc_bits >= 8:
            out[out_idx] = acc & 0xFF
            out_idx += 1
            acc >>= 8
            acc_bits -= 8
    if acc_bits > 0:
        out[out_idx] = acc & 0xFF
    return bytes(out)


def unpack_fixed_bits_le(data: bytes, count: int, bit_width: int) -> list[int]:
    """Unpack ``count`` unsigned ``bit_width``-bit codes from LSB-first bytes (strict zero pad)."""
    expected_len = packed_bits_byte_len(count, bit_width)
    if len(data) != expected_len:
        raise ValueError(
            f"{bit_width}-bit packed stream byte length mismatch for count={count}: "
            f"expected {expected_len}, got {len(data)}"
        )
    if count == 0:
        return []
    mask = (1 << bit_width) - 1
    out: list[int] = []
    acc = 0
    acc_bits = 0
    in_idx = 0
    data_len = len(data)
    for _ in range(count):
        while acc_bits < bit_width:
            acc |= data[in_idx] << acc_bits
            in_idx += 1
            acc_bits += 8
        out.append(acc & mask)
        acc >>= bit_width
        acc_bits -= bit_width
    if acc != 0 or in_idx != data_len:
        raise ValueError(f"non-zero trailing padding bits in {bit_width}-bit stream (rem={acc:#x})")
    return out


# ---------------------------------------------------------------------------
# 1. Shared Hierarchical Offsets (G1-E GO: 256 blocks/page uint32 + uint16)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HierarchicalOffsets:
    """Two-level monotonic block offsets: ``uint32`` page bases + ``uint16`` local offsets.

    For ``B = num_blocks`` blocks (``B + 1`` cumulative entries ``i in 0..B``):
    - ``page_bases`` has length ``(B // page_blocks) + 1``, storing ``offset[p * page_blocks]``.
    - ``local_offsets`` has length ``B + 1``.
      - Standard mode (``local_offset_mask = 0xFFFF``, ``page_blocks = 256`` for BF16/FP8):
        stores raw 16-bit local offset ``offset[i] - page_bases[i // page_blocks]`` (max
        ``255 * 256 = 65,280 <= 65,535``).
      - Fused escape mode (``local_offset_mask = 0x3FFF``, ``page_blocks = 64`` for
        ``escape_int7_v2``): stores ``(mode << 14) | local_byte_offset`` where ``mode in {0, 1, 2}``
        for ``i < B`` (``mode = 0`` forced on tail sentinel ``i == B``, ``mode = 3`` forbidden) and
        ``local_byte_offset <= 63 * 192 = 12,096 < 16,384 (2^14)``.
    - Branchless lookup for every ``i in 0..B`` (including page boundaries and sentinel ``B``):
      ``offset(i) = page_bases[i // page_blocks] + (local_offsets[i] & local_offset_mask)``.
    - P0-B hard cap: cumulative offset ``< 2^32`` bytes (4 GiB); larger tensors must be sharded.
    """

    num_blocks: int
    page_bases: tuple[int, ...]
    local_offsets: tuple[int, ...]
    page_blocks: int = HIERARCHICAL_PAGE_BLOCKS
    local_offset_mask: int = HIERARCHICAL_LOCAL_MAX

    @property
    def has_embedded_modes(self) -> bool:
        return self.local_offset_mask == ESCAPE_V2_LOCAL_MASK

    def __post_init__(self) -> None:
        if self.num_blocks < 0:
            raise ValueError(f"num_blocks must be non-negative, got {self.num_blocks}")
        if self.page_blocks <= 0:
            raise ValueError(f"page_blocks must be positive, got {self.page_blocks}")
        if self.local_offset_mask not in (HIERARCHICAL_LOCAL_MAX, ESCAPE_V2_LOCAL_MASK):
            raise ValueError(
                f"local_offset_mask must be {HIERARCHICAL_LOCAL_MAX:#x} or "
                f"{ESCAPE_V2_LOCAL_MASK:#x}, got {self.local_offset_mask:#x}"
            )
        expected_locals = self.num_blocks + 1
        expected_pages = (self.num_blocks // self.page_blocks) + 1
        if len(self.local_offsets) != expected_locals:
            raise ValueError(
                f"local_offsets length mismatch: expected {expected_locals}, "
                f"got {len(self.local_offsets)}"
            )
        if len(self.page_bases) != expected_pages:
            raise ValueError(
                f"page_bases length mismatch: expected {expected_pages}, got {len(self.page_bases)}"
            )
        mask = self.local_offset_mask
        embedded = self.has_embedded_modes
        if self.page_bases[0] != 0 or (self.local_offsets[0] & mask) != 0:
            raise ValueError("HierarchicalOffsets must start at 0")
        prev_base = 0
        for p, base in enumerate(self.page_bases):
            if not (0 <= base <= UINT32_MAX):
                raise ValueError(
                    f"page_bases[{p}] out of uint32 range (< 2^32 bytes / 4 GiB limit; "
                    f"shard tensor along N or E): {base}"
                )
            if base < prev_base:
                raise ValueError(f"page_bases not monotonic at page {p}: {base} < {prev_base}")
            boundary_loc = self.local_offsets[p * self.page_blocks] & mask
            if boundary_loc != 0:
                raise ValueError(
                    f"local_offsets[{p * self.page_blocks}] & {mask:#x} at page boundary must be "
                    f"0, got {boundary_loc}"
                )
            prev_base = base
        prev_abs = 0
        for i, raw_loc in enumerate(self.local_offsets):
            if not (0 <= raw_loc <= HIERARCHICAL_LOCAL_MAX):
                raise ValueError(f"local_offsets[{i}] out of uint16 range: {raw_loc}")
            if embedded:
                mode = raw_loc >> ESCAPE_V2_MODE_SHIFT
                if i == self.num_blocks:
                    if mode != 0:
                        raise ValueError(
                            f"tail sentinel local_offsets[{i}] must have embedded mode 0, "
                            f"got {mode}"
                        )
                elif mode == TAIL_MODE_RESERVED:
                    raise ValueError(f"reserved tail mode 3 encountered at block {i}")
            loc = raw_loc & mask
            abs_off = self.page_bases[i // self.page_blocks] + loc
            if abs_off > UINT32_MAX:
                raise ValueError(
                    f"absolute offset at {i} exceeds uint32 hard limit < 2^32 bytes (4 GiB; "
                    f"shard tensor along N or E): {abs_off}"
                )
            if abs_off < prev_abs:
                raise ValueError(f"offsets not monotonic at {i}: {abs_off} < {prev_abs}")
            prev_abs = abs_off

    @classmethod
    def empty(
        cls,
        *,
        page_blocks: int = HIERARCHICAL_PAGE_BLOCKS,
        local_offset_mask: int = HIERARCHICAL_LOCAL_MAX,
    ) -> HierarchicalOffsets:
        return cls(
            num_blocks=0,
            page_bases=(0,),
            local_offsets=(0,),
            page_blocks=page_blocks,
            local_offset_mask=local_offset_mask,
        )

    @classmethod
    def from_block_counts(
        cls,
        counts: Sequence[int],
        *,
        page_blocks: int = HIERARCHICAL_PAGE_BLOCKS,
        block_modes: Sequence[int] | None = None,
    ) -> HierarchicalOffsets:
        """Build ``HierarchicalOffsets`` from ``B`` non-negative per-block counts.

        When ``block_modes`` is provided, embeds 2-bit tail modes (``0=4b, 1=5b, 2=6b``) in bits
        ``[15:14]`` of ``local_offsets[0..B-1]`` with ``local_offset_mask = 0x3FFF`` and forces
        ``mode = 0`` on the tail sentinel ``local_offsets[B]``.
        """
        if page_blocks <= 0:
            raise ValueError(f"page_blocks must be positive, got {page_blocks}")
        num_blocks = len(counts)
        if block_modes is not None:
            if len(block_modes) != num_blocks:
                raise ValueError(
                    f"block_modes length ({len(block_modes)}) != counts length ({num_blocks})"
                )
            modes_int: list[int] | None = []
            for idx, raw_m in enumerate(block_modes):
                m = int(raw_m)
                if m not in (TAIL_MODE_4BIT, TAIL_MODE_5BIT, TAIL_MODE_6BIT):
                    raise ValueError(
                        f"invalid block tail mode {m} at block {idx}; expected 0, 1, or 2"
                    )
                modes_int.append(m)
            local_mask = ESCAPE_V2_LOCAL_MASK
            first_raw = (modes_int[0] << ESCAPE_V2_MODE_SHIFT) if num_blocks > 0 else 0
        else:
            modes_int = None
            local_mask = HIERARCHICAL_LOCAL_MAX
            first_raw = 0

        page_bases: list[int] = [0]
        local_offsets: list[int] = [first_raw]
        running = 0
        cur_base = 0
        for idx, raw_c in enumerate(counts):
            c = int(raw_c)
            if c < 0:
                raise ValueError(f"block count at {idx} must be non-negative, got {c}")
            running += c
            if running > UINT32_MAX:
                raise ValueError(
                    f"cumulative offset {running} exceeds uint32 hard limit < 2^32 bytes "
                    f"(4 GiB); shard tensor along N or E"
                )
            entry_idx = idx + 1
            if entry_idx % page_blocks == 0:
                cur_base = running
                page_bases.append(cur_base)
                local = 0
            else:
                local = running - cur_base
                if local > local_mask:
                    raise ValueError(
                        f"local offset {local} at entry {entry_idx} exceeds local max "
                        f"{local_mask} ({local_mask:#x})"
                    )
            if modes_int is not None:
                entry_mode = modes_int[entry_idx] if entry_idx < num_blocks else 0
                local_offsets.append((entry_mode << ESCAPE_V2_MODE_SHIFT) | local)
            else:
                local_offsets.append(local)
        return cls(
            num_blocks=num_blocks,
            page_bases=tuple(page_bases),
            local_offsets=tuple(local_offsets),
            page_blocks=page_blocks,
            local_offset_mask=local_mask,
        )

    @classmethod
    def from_flat_offsets(
        cls,
        offsets: Sequence[int],
        *,
        page_blocks: int = HIERARCHICAL_PAGE_BLOCKS,
        block_modes: Sequence[int] | None = None,
    ) -> HierarchicalOffsets:
        """Convert monotonic flat cumulative offsets (length ``B + 1``, starting at 0)."""
        if not offsets or int(offsets[0]) != 0:
            raise ValueError("flat offsets must be non-empty and start at 0")
        counts = [int(offsets[i + 1]) - int(offsets[i]) for i in range(len(offsets) - 1)]
        return cls.from_block_counts(counts, page_blocks=page_blocks, block_modes=block_modes)

    def offset_at(self, index: int) -> int:
        """Return exact cumulative offset at entry ``index in [0, num_blocks]``."""
        if not (0 <= index <= self.num_blocks):
            raise IndexError(f"offset index {index} out of range [0, {self.num_blocks}]")
        return self.page_bases[index // self.page_blocks] + (
            self.local_offsets[index] & self.local_offset_mask
        )

    def mode_at(self, block_idx: int) -> int:
        """Return embedded 2-bit tail mode for ``block_idx in [0, num_blocks)``."""
        if not self.has_embedded_modes:
            raise ValueError("HierarchicalOffsets does not embed block tail modes")
        if not (0 <= block_idx < self.num_blocks):
            raise IndexError(f"block_idx {block_idx} out of range [0, {self.num_blocks})")
        return self.local_offsets[block_idx] >> ESCAPE_V2_MODE_SHIFT

    def block_modes(self) -> tuple[int, ...]:
        """Return tuple of all embedded 2-bit tail modes for ``block_idx in [0, num_blocks)``."""
        if not self.has_embedded_modes:
            raise ValueError("HierarchicalOffsets does not embed block tail modes")
        return tuple(self.local_offsets[b] >> ESCAPE_V2_MODE_SHIFT for b in range(self.num_blocks))

    def block_range(self, block_idx: int) -> tuple[int, int]:
        """Return ``(start, end)`` cumulative offsets for ``block_idx in [0, num_blocks)``."""
        if not (0 <= block_idx < self.num_blocks):
            raise IndexError(f"block_idx {block_idx} out of range [0, {self.num_blocks})")
        return self.offset_at(block_idx), self.offset_at(block_idx + 1)

    def block_count(self, block_idx: int) -> int:
        start, end = self.block_range(block_idx)
        return end - start

    @property
    def total_count(self) -> int:
        return self.offset_at(self.num_blocks)

    @property
    def num_pages(self) -> int:
        return len(self.page_bases)

    @property
    def total_bytes(self) -> int:
        return len(self.page_bases) * 4 + len(self.local_offsets) * 2

    def page_bases_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.page_bases)}I", *self.page_bases)

    def local_offsets_bytes(self) -> bytes:
        return struct.pack(f"<{len(self.local_offsets)}H", *self.local_offsets)

    @classmethod
    def from_bytes(
        cls,
        page_bases_bytes: bytes,
        local_offsets_bytes: bytes,
        *,
        page_blocks: int = HIERARCHICAL_PAGE_BLOCKS,
        local_offset_mask: int = HIERARCHICAL_LOCAL_MAX,
    ) -> HierarchicalOffsets:
        """Deserialize ``HierarchicalOffsets`` from little-endian ``uint32`` + ``uint16`` bytes."""
        if len(page_bases_bytes) % 4 != 0:
            raise ValueError(
                f"page_bases_bytes length must be a multiple of 4, got {len(page_bases_bytes)}"
            )
        if len(local_offsets_bytes) % 2 != 0 or len(local_offsets_bytes) < 2:
            raise ValueError(
                f"local_offsets_bytes length must be a non-empty multiple of 2, "
                f"got {len(local_offsets_bytes)}"
            )
        num_pages = len(page_bases_bytes) // 4
        num_locals = len(local_offsets_bytes) // 2
        page_bases = struct.unpack(f"<{num_pages}I", page_bases_bytes)
        local_offsets = struct.unpack(f"<{num_locals}H", local_offsets_bytes)
        return cls(
            num_blocks=num_locals - 1,
            page_bases=page_bases,
            local_offsets=local_offsets,
            page_blocks=page_blocks,
            local_offset_mask=local_offset_mask,
        )

    def to_flat_offsets(self) -> tuple[int, ...]:
        return tuple(self.offset_at(i) for i in range(self.num_blocks + 1))

    def slice_contiguous(
        self,
        block_start: int,
        block_end: int,
    ) -> tuple[HierarchicalOffsets, int, int]:
        """Rebase contiguous block slice ``[block_start, block_end)`` (Column-Parallel TP).

        Returns ``(rebased_offsets, payload_start, payload_end)``.
        When ``block_start % page_blocks == 0``, ``local_offsets[block_start:block_end]`` is
        reused verbatim with zero per-block arithmetic (only masking the new tail sentinel's high
        2 mode bits to 0 when ``has_embedded_modes``) and ``O(num_pages)`` scalar subtractions on
        ``page_bases``.
        """
        if not (0 <= block_start <= block_end <= self.num_blocks):
            raise ValueError(
                f"invalid block slice [{block_start}, {block_end}) for {self.num_blocks} blocks"
            )
        payload_start = self.offset_at(block_start)
        payload_end = self.offset_at(block_end)
        new_num_blocks = block_end - block_start
        if new_num_blocks == 0:
            return (
                HierarchicalOffsets.empty(
                    page_blocks=self.page_blocks,
                    local_offset_mask=self.local_offset_mask,
                ),
                payload_start,
                payload_end,
            )

        if block_start % self.page_blocks == 0:
            p0 = block_start // self.page_blocks
            p1 = block_end // self.page_blocks
            base_shift = self.page_bases[p0]
            new_page_bases = tuple(pb - base_shift for pb in self.page_bases[p0 : p1 + 1])
            if self.has_embedded_modes:
                sentinel_local = self.local_offsets[block_end] & self.local_offset_mask
                new_local_offsets = self.local_offsets[block_start:block_end] + (sentinel_local,)
            else:
                new_local_offsets = self.local_offsets[block_start : block_end + 1]
            return (
                HierarchicalOffsets(
                    num_blocks=new_num_blocks,
                    page_bases=new_page_bases,
                    local_offsets=new_local_offsets,
                    page_blocks=self.page_blocks,
                    local_offset_mask=self.local_offset_mask,
                ),
                payload_start,
                payload_end,
            )

        # Unaligned general path: O(new_num_blocks) pure integer rebasing, zero payload decode.
        counts = [self.offset_at(b + 1) - self.offset_at(b) for b in range(block_start, block_end)]
        modes = (
            [self.local_offsets[b] >> ESCAPE_V2_MODE_SHIFT for b in range(block_start, block_end)]
            if self.has_embedded_modes
            else None
        )
        return (
            HierarchicalOffsets.from_block_counts(
                counts, page_blocks=self.page_blocks, block_modes=modes
            ),
            payload_start,
            payload_end,
        )

    def slice_strided_k(
        self,
        rows: int,
        num_k_blocks: int,
        kb_start: int,
        kb_end: int,
    ) -> tuple[HierarchicalOffsets, list[tuple[int, int]]]:
        """Rebase strided K-block slice ``[kb_start, kb_end)`` across all rows (Row-Parallel TP).

        Returns ``(rebased_offsets, row_payload_ranges)`` where ``row_payload_ranges[r]`` is the
        contiguous ``(start, end)`` payload range to copy for row ``r``.
        Fast zero-recompute paths apply when ``rows == 1`` with ``kb_start % page_blocks == 0``
        or when selecting the full K range ``[0, num_k_blocks)``.
        """
        if rows * num_k_blocks != self.num_blocks:
            raise ValueError(
                f"rows * num_k_blocks ({rows * num_k_blocks}) != num_blocks ({self.num_blocks})"
            )
        if not (0 <= kb_start <= kb_end <= num_k_blocks):
            raise ValueError(
                f"invalid k_block slice [{kb_start}, {kb_end}) for num_k_blocks={num_k_blocks}"
            )
        slice_kb = kb_end - kb_start
        if rows == 0 or slice_kb == 0:
            return (
                HierarchicalOffsets.empty(
                    page_blocks=self.page_blocks,
                    local_offset_mask=self.local_offset_mask,
                ),
                [],
            )

        if kb_start == 0 and kb_end == num_k_blocks:
            row_ranges = [
                (self.offset_at(r * num_k_blocks), self.offset_at((r + 1) * num_k_blocks))
                for r in range(rows)
            ]
            return self, row_ranges

        if rows == 1:
            sub_off, r_start, r_end = self.slice_contiguous(kb_start, kb_end)
            return sub_off, [(r_start, r_end)]

        counts: list[int] = []
        modes: list[int] | None = [] if self.has_embedded_modes else None
        row_ranges = []
        for r in range(rows):
            b0 = r * num_k_blocks + kb_start
            b1 = r * num_k_blocks + kb_end
            row_start = self.offset_at(b0)
            row_end = self.offset_at(b1)
            row_ranges.append((row_start, row_end))
            prev = row_start
            for b in range(b0, b1):
                cur = self.offset_at(b + 1)
                counts.append(cur - prev)
                if modes is not None:
                    modes.append(self.local_offsets[b] >> ESCAPE_V2_MODE_SHIFT)
                prev = cur
        return (
            HierarchicalOffsets.from_block_counts(
                counts, page_blocks=self.page_blocks, block_modes=modes
            ),
            row_ranges,
        )
