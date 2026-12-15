"""Zipfian hot-row cache, 0-ULP bitmap_bf16 codec, and Optane mmap backing table.

Internal module split out of :mod:`bitloom_vllm.engram_tier` to keep every
file compact and modular. Public and backward-compatible imports are
re-exported from :mod:`bitloom_vllm.engram_tier`.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import threading
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._engram_config import (
    _FALLOCATE_FALLBACK_ERRNOS,
    _MADV_HUGEPAGE,
    _MADV_WILLNEED,
    _PAGE_ALIGN,
    validate_optane_storage_path,
)

logger = logging.getLogger("bitloom_vllm.engram_tier")

# ---------------------------------------------------------------------------
# Zipfian Hot-Row Cache (S3-FIFO for heavy-tailed N-gram distributions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HotRowCacheStats:
    """Runtime statistics for :class:`ZipfianHotRowCache`."""

    capacity: int
    size: int
    small_size: int
    main_size: int
    ghost_size: int
    hits: int
    misses: int
    evictions: int
    promotions: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class _S3Entry:
    __slots__ = ("key", "value", "freq", "in_main")

    def __init__(self, key: int, value: Any, *, in_main: bool) -> None:
        self.key = key
        self.value = value
        self.freq = 0
        self.in_main = in_main


class ZipfianHotRowCache:
    """Scan-resistant S3-FIFO / segmented hot-row cache with O(1) row lookup.

    Uses a 10% Small FIFO queue + 90% Main clock/FIFO queue + Ghost queue so
    one-hit cold N-gram scans do not evict high-frequency Zipfian hot rows.
    Falls back cleanly to pure LRU when ``capacity < 4``.
    """

    def __init__(self, capacity: int, *, small_ratio: float = 0.10) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {capacity}")
        if not (0.0 < small_ratio < 0.5):
            raise ValueError(f"small_ratio must be in (0, 0.5), got {small_ratio}")
        self._capacity = int(capacity)
        self._use_s3fifo = self._capacity >= 4
        self._small_cap = (
            max(1, int(round(self._capacity * small_ratio))) if self._use_s3fifo else 0
        )
        self._main_cap = max(1, self._capacity - self._small_cap) if self._use_s3fifo else 0
        self._ghost_cap = self._capacity if self._use_s3fifo else 0

        self._lock = threading.RLock()
        self._table: dict[int, _S3Entry] = {}
        self._small: deque[int] = deque()
        self._main: deque[int] = deque()
        self._ghost: dict[int, None] = {}
        self._lru: OrderedDict[int, Any] = OrderedDict()

        self._small_live = 0
        self._main_live = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._promotions = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        with self._lock:
            return len(self._table) if self._use_s3fifo else len(self._lru)

    def __contains__(self, row_id: int) -> bool:
        with self._lock:
            return row_id in (self._table if self._use_s3fifo else self._lru)

    def get(self, row_id: int) -> Any | None:
        """O(1) lookup by ``row_id``; returns ``None`` on miss."""
        if self._capacity == 0:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            if not self._use_s3fifo:
                val = self._lru.get(row_id)
                if val is None:
                    self._misses += 1
                    return None
                self._lru.move_to_end(row_id)
                self._hits += 1
                return val

            entry = self._table.get(row_id)
            if entry is None:
                self._misses += 1
                return None
            if entry.freq < 3:
                entry.freq += 1
            self._hits += 1
            return entry.value

    def get_many(self, row_ids: Sequence[int]) -> tuple[dict[int, Any], list[int]]:
        """Batch lookup returning ``(hits_by_id, missing_ids)`` under one lock."""
        hits: dict[int, Any] = {}
        misses: list[int] = []
        if self._capacity == 0:
            with self._lock:
                self._misses += len(row_ids)
            return hits, list(row_ids)

        with self._lock:
            if not self._use_s3fifo:
                for rid in row_ids:
                    val = self._lru.get(rid)
                    if val is None:
                        self._misses += 1
                        misses.append(rid)
                    else:
                        self._lru.move_to_end(rid)
                        self._hits += 1
                        hits[rid] = val
                return hits, misses

            for rid in row_ids:
                entry = self._table.get(rid)
                if entry is None:
                    self._misses += 1
                    misses.append(rid)
                else:
                    if entry.freq < 3:
                        entry.freq += 1
                    self._hits += 1
                    hits[rid] = entry.value
            return hits, misses

    def put(self, row_id: int, value: Any) -> None:
        """Insert or update ``row_id`` using S3-FIFO admission & eviction."""
        if self._capacity == 0:
            return
        with self._lock:
            self._put_locked(row_id, value)

    def put_many(self, items: Sequence[tuple[int, Any]]) -> None:
        """Batch insert ``(row_id, value)`` pairs under one lock."""
        if self._capacity == 0 or not items:
            return
        with self._lock:
            for row_id, value in items:
                self._put_locked(row_id, value)

    def _put_locked(self, row_id: int, value: Any) -> None:
        if not self._use_s3fifo:
            if row_id in self._lru:
                self._lru[row_id] = value
                self._lru.move_to_end(row_id)
                return
            if len(self._lru) >= self._capacity:
                self._lru.popitem(last=False)
                self._evictions += 1
            self._lru[row_id] = value
            return

        existing = self._table.get(row_id)
        if existing is not None:
            existing.value = value
            if existing.freq < 3:
                existing.freq += 1
            return

        in_ghost = row_id in self._ghost
        if in_ghost:
            del self._ghost[row_id]
            while len(self._table) >= self._capacity:
                self._evict_locked()
            entry = _S3Entry(row_id, value, in_main=True)
            self._table[row_id] = entry
            self._main_live += 1
            self._main.append(row_id)
            self._promotions += 1
            return

        while len(self._table) >= self._capacity:
            self._evict_locked()
        entry = _S3Entry(row_id, value, in_main=False)
        self._table[row_id] = entry
        self._small_live += 1
        self._small.append(row_id)

    def _record_ghost_locked(self, key: int) -> None:
        if self._ghost_cap <= 0:
            return
        if key in self._ghost:
            del self._ghost[key]
            self._ghost[key] = None
            return
        while len(self._ghost) >= self._ghost_cap:
            del self._ghost[next(iter(self._ghost))]
        self._ghost[key] = None

    def peek(self, row_id: int) -> Any | None:
        """Check current cached value without updating hit/miss counters or frequency."""
        if self._capacity == 0:
            return None
        with self._lock:
            if not self._use_s3fifo:
                return self._lru.get(row_id)
            entry = self._table.get(row_id)
            return None if entry is None else entry.value

    def evict_one(self) -> tuple[int, Any] | None:
        """Evict one entry per S3-FIFO/LRU policy and return ``(row_id, value)``."""
        if self._capacity == 0:
            return None
        with self._lock:
            if not self._use_s3fifo:
                if not self._lru:
                    return None
                key, val = self._lru.popitem(last=False)
                self._evictions += 1
                return key, val
            if not self._table:
                return None
            return self._evict_locked()

    def _evict_from_small_locked(self) -> tuple[int, Any] | None:
        while self._small:
            key = self._small.popleft()
            entry = self._table.get(key)
            if entry is None or entry.in_main:
                continue
            if entry.freq > 0:
                entry.in_main = True
                entry.freq = 0
                self._small_live -= 1
                self._main_live += 1
                self._main.append(key)
                self._promotions += 1
                if len(self._main) > self._main_cap:
                    evicted = self._evict_from_main_locked()
                    if evicted is not None:
                        return evicted
            else:
                del self._table[key]
                self._small_live -= 1
                self._record_ghost_locked(key)
                self._evictions += 1
                return key, entry.value
        return None

    def _evict_from_main_locked(self) -> tuple[int, Any] | None:
        while self._main:
            key = self._main.popleft()
            entry = self._table.get(key)
            if entry is None or not entry.in_main:
                continue
            if entry.freq > 0:
                entry.freq -= 1
                self._main.append(key)
            else:
                del self._table[key]
                self._main_live -= 1
                self._evictions += 1
                return key, entry.value
        return None

    def _evict_locked(self) -> tuple[int, Any] | None:
        if len(self._small) >= self._small_cap:
            evicted = self._evict_from_small_locked()
            if evicted is not None:
                return evicted
        evicted = self._evict_from_main_locked()
        if evicted is not None:
            return evicted
        return self._evict_from_small_locked()

    def clear(self) -> None:
        with self._lock:
            self._table.clear()
            self._small.clear()
            self._main.clear()
            self._ghost.clear()
            self._lru.clear()
            self._small_live = 0
            self._main_live = 0

    def stats(self) -> HotRowCacheStats:
        with self._lock:
            if not self._use_s3fifo:
                return HotRowCacheStats(
                    capacity=self._capacity,
                    size=len(self._lru),
                    small_size=0,
                    main_size=len(self._lru),
                    ghost_size=0,
                    hits=self._hits,
                    misses=self._misses,
                    evictions=self._evictions,
                    promotions=self._promotions,
                )
            return HotRowCacheStats(
                capacity=self._capacity,
                size=len(self._table),
                small_size=self._small_live,
                main_size=self._main_live,
                ghost_size=len(self._ghost),
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                promotions=self._promotions,
            )


# ---------------------------------------------------------------------------
# 0-ULP Row-Level bitmap_bf16 Compression (Top-3 Exponent Palette + 2-bit Map)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BitmapBF16Row:
    """Bit-exact (0-ULP) compressed representation of one BF16 embedding row."""

    num_elements: int
    palette: bytes  # 3 bytes: top-3 most frequent exponents
    bitmap: bytes  # ceil(num_elements / 4) bytes, 2 bits/element
    sign_mantissa: bytes  # num_elements bytes: (sign << 7) | mant7
    escapes: bytes  # 1 byte per element whose bitmap code == 3

    @property
    def nbytes(self) -> int:
        return len(self.palette) + len(self.bitmap) + len(self.sign_mantissa) + len(self.escapes)


def compress_bf16_row(raw_row: np.ndarray | bytes | bytearray | memoryview) -> BitmapBF16Row:
    """Losslessly compress one BF16 row (raw little-endian uint16 bytes) at 0-ULP."""
    if isinstance(raw_row, np.ndarray):
        raw_u8 = np.ascontiguousarray(raw_row).view(np.uint8).reshape(-1)
    else:
        raw_u8 = np.ascontiguousarray(np.frombuffer(raw_row, dtype=np.uint8))
    if raw_u8.size % 2 != 0:
        raise ValueError(f"BF16 row byte length must be even, got {raw_u8.size}")
    u16 = raw_u8.view(np.dtype("<u2"))
    n = int(u16.size)
    if n == 0:
        return BitmapBF16Row(0, b"\x00\x00\x00", b"", b"", b"")

    exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
    sign_mant = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype(np.uint8)

    counts = np.bincount(exp, minlength=256)
    top3 = np.argsort(-counts, kind="stable")[:3].astype(np.uint8)
    p0, p1, p2 = int(top3[0]), int(top3[1]), int(top3[2])

    codes = np.full(n, 3, dtype=np.uint8)
    codes[exp == p0] = 0
    codes[exp == p1] = 1
    codes[exp == p2] = 2

    escapes = exp[codes == 3]
    pad = (-n) % 4
    if pad:
        padded_codes = np.pad(codes, (0, pad), mode="constant", constant_values=0)
    else:
        padded_codes = codes
    grouped = padded_codes.reshape(-1, 4)
    packed_bitmap = (
        grouped[:, 0] | (grouped[:, 1] << 2) | (grouped[:, 2] << 4) | (grouped[:, 3] << 6)
    ).astype(np.uint8)

    return BitmapBF16Row(
        num_elements=n,
        palette=bytes((p0, p1, p2)),
        bitmap=packed_bitmap.tobytes(),
        sign_mantissa=sign_mant.tobytes(),
        escapes=escapes.tobytes(),
    )


def decompress_bf16_row(compressed: BitmapBF16Row) -> np.ndarray:
    """Reconstruct exact raw little-endian BF16 ``uint8`` bytes (0-ULP)."""
    n = compressed.num_elements
    if n == 0:
        return np.empty(0, dtype=np.uint8)

    packed = np.frombuffer(compressed.bitmap, dtype=np.uint8)
    c0 = packed & 0x03
    c1 = (packed >> 2) & 0x03
    c2 = (packed >> 4) & 0x03
    c3 = (packed >> 6) & 0x03
    codes = np.stack((c0, c1, c2, c3), axis=1).reshape(-1)[:n]

    palette = np.frombuffer(compressed.palette, dtype=np.uint8)
    exp = np.empty(n, dtype=np.uint8)
    non_esc = codes < 3
    exp[non_esc] = palette[codes[non_esc]]
    if not bool(np.all(non_esc)):
        exp[~non_esc] = np.frombuffer(compressed.escapes, dtype=np.uint8)

    sm = np.frombuffer(compressed.sign_mantissa, dtype=np.uint8).astype(np.uint16)
    u16 = (((sm & 0x80) << 8) | (exp.astype(np.uint16) << 7) | (sm & 0x7F)).astype(
        np.dtype("<u2"), copy=False
    )
    return np.ascontiguousarray(u16).view(np.uint8)


# ---------------------------------------------------------------------------
# Tier 1: Optane / DAX Single-File Mapped Multi-Plane Table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaneSpec:
    """Layout specification for one embedding plane (e.g. weight or scale)."""

    name: str
    row_bytes: int
    dtype_name: str = "uint8"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PlaneSpec.name must be non-empty")
        if self.row_bytes <= 0:
            raise ValueError(f"PlaneSpec.row_bytes must be > 0, got {self.row_bytes}")


def _align_up(value: int, alignment: int = _PAGE_ALIGN) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _best_effort_thp_buffer(num_bytes: int) -> tuple[mmap.mmap | None, np.ndarray]:
    """Allocate a RAM byte array with best-effort Linux ``MADV_HUGEPAGE``."""
    if num_bytes <= 0:
        return None, np.empty(0, dtype=np.uint8)
    if sys.platform == "linux":
        try:
            mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                mapping.madvise(_MADV_HUGEPAGE)
            except OSError:
                pass
            return mapping, np.frombuffer(mapping, dtype=np.uint8)
        except OSError:
            pass
    return None, np.zeros(num_bytes, dtype=np.uint8)


def _madvise_willneed(mm: mmap.mmap, offset: int, length: int) -> None:
    if length <= 0 or sys.platform != "linux":
        return
    try:
        mm.madvise(_MADV_WILLNEED, offset, length)
    except (AttributeError, OSError, ValueError):
        pass


class OptaneMappedTable:
    """Pre-allocated 4K-aligned multi-plane Optane/DAX table backed by read-only ``mmap``.

    Eliminates per-shard / per-block metadata storms and validates the target
    filesystem via :func:`validate_optane_storage_path` before opening any file.
    """

    def __init__(
        self,
        base_dir: str | os.PathLike[str],
        table_id: str,
        num_rows: int,
        planes: Sequence[PlaneSpec],
        *,
        allow_ssd: bool = False,
        env: Mapping[str, str] | None = None,
        sys_block_root: str | os.PathLike[str] = "/sys/block",
        proc_mounts: str | os.PathLike[str] = "/proc/mounts",
        create: bool = True,
    ) -> None:
        if num_rows <= 0:
            raise ValueError(f"num_rows must be > 0, got {num_rows}")
        if not planes:
            raise ValueError("planes must be non-empty")
        if len({p.name for p in planes}) != len(planes):
            raise ValueError("duplicate plane names are not allowed")

        self.base_dir = Path(base_dir)
        self.classification = validate_optane_storage_path(
            self.base_dir,
            allow_ssd=allow_ssd,
            env=env,
            sys_block_root=sys_block_root,
            proc_mounts=proc_mounts,
            purpose="Engram Tier-1 table",
        )
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in table_id) or "engram"
        self.table_id = safe_id
        self.num_rows = int(num_rows)
        self.planes: dict[str, PlaneSpec] = {p.name: p for p in planes}
        self.plane_offsets: dict[str, int] = {}

        offset = 0
        for plane in planes:
            self.plane_offsets[plane.name] = offset
            offset = _align_up(offset + self.num_rows * plane.row_bytes, _PAGE_ALIGN)
        self.total_bytes = max(offset, _PAGE_ALIGN)

        self.file_path = self.base_dir / f"{safe_id}.engram.bin"
        self._fd: int | None = None
        self._mmap: mmap.mmap | None = None
        self._plane_views: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._active_readers = 0
        self._closing = False

        if create:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.file_path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(fd, 0, self.total_bytes)
                    except OSError as exc:
                        if exc.errno not in _FALLOCATE_FALLBACK_ERRNOS:
                            raise
                        logger.warning(
                            "posix_fallocate unsupported on %s (errno=%s: %s); "
                            "falling back to ftruncate",
                            self.file_path,
                            exc.errno,
                            exc.strerror,
                        )
                        os.ftruncate(fd, self.total_bytes)
                else:
                    os.ftruncate(fd, self.total_bytes)
            except BaseException:
                os.close(fd)
                raise
            self._fd = fd
        else:
            fd = os.open(self.file_path, os.O_RDONLY)
            self._fd = fd
            try:
                self._open_readonly_mmap()
            except BaseException:
                self.close()
                raise

    def allocated_disk_bytes(self) -> int:
        """Return actual filesystem allocated byte footprint (``st_blocks * 512``)."""
        with self._lock:
            fd = self._fd
            if fd is not None:
                try:
                    st = os.fstat(fd)
                    blocks = getattr(st, "st_blocks", None)
                    if blocks is not None and blocks > 0:
                        return int(blocks) * 512
                except OSError:
                    pass
        return self.total_bytes

    def write_rows(
        self,
        plane_name: str,
        start_row: int,
        data: np.ndarray | bytes | bytearray | memoryview,
    ) -> None:
        """Write contiguous rows for ``plane_name`` starting at ``start_row``."""
        spec = self.planes[plane_name]
        raw = np.frombuffer(data, dtype=np.uint8)
        if raw.size % spec.row_bytes != 0:
            raise ValueError(
                f"Plane {plane_name!r} data size {raw.size} is not a multiple of "
                f"row_bytes={spec.row_bytes}"
            )
        count = raw.size // spec.row_bytes
        if start_row < 0 or start_row + count > self.num_rows:
            raise IndexError(
                f"Row write [{start_row}, {start_row + count}) out of bounds for "
                f"num_rows={self.num_rows}"
            )
        with self._lock:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneMappedTable is closed")
            while self._active_readers > 0:
                self._cond.wait()
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneMappedTable is closed")
            if self._mmap is not None:
                self._close_mmap()
            file_offset = self.plane_offsets[plane_name] + start_row * spec.row_bytes
            payload = memoryview(raw)
            written = 0
            while written < len(payload):
                n = os.pwrite(self._fd, payload[written:], file_offset + written)
                if n <= 0:
                    raise OSError(f"Short pwrite to {self.file_path} at offset {file_offset}")
                written += n

    def finalize_writes(self) -> None:
        """Flush writes and switch the table to read-only ``mmap`` views."""
        with self._lock:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneMappedTable is closed")
            os.fsync(self._fd)
            self._open_readonly_mmap()

    def _open_readonly_mmap(self) -> None:
        if self._mmap is not None:
            return
        if self._fd is None or self._closing:
            raise RuntimeError("OptaneMappedTable is closed")
        mm = mmap.mmap(self._fd, self.total_bytes, access=mmap.ACCESS_READ)
        self._mmap = mm
        self._plane_views = {}
        for name, spec in self.planes.items():
            base = self.plane_offsets[name]
            nbytes = self.num_rows * spec.row_bytes
            buf = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=base)
            view = buf.reshape(self.num_rows, spec.row_bytes)
            view.flags.writeable = False
            self._plane_views[name] = view

    def _close_mmap(self) -> None:
        self._plane_views.clear()
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None

    def _advise_mmap_rows(
        self,
        mm: mmap.mmap,
        arr: np.ndarray,
        selected: tuple[str, ...],
        *,
        already_unique: bool = False,
    ) -> None:
        if arr.size == 0:
            return
        unique_sorted = arr if already_unique else np.unique(arr)
        page = mmap.PAGESIZE
        for name in selected:
            spec = self.planes[name]
            base = self.plane_offsets[name]
            starts = base + unique_sorted * spec.row_bytes
            first_pages = starts // page
            last_pages = (starts + spec.row_bytes - 1) // page
            run_lo = int(first_pages[0])
            run_hi = int(last_pages[0])
            for lo, hi in zip(first_pages[1:].tolist(), last_pages[1:].tolist(), strict=True):
                if lo <= run_hi + 1:
                    if hi > run_hi:
                        run_hi = hi
                else:
                    _madvise_willneed(mm, run_lo * page, (run_hi - run_lo + 1) * page)
                    run_lo, run_hi = lo, hi
            _madvise_willneed(mm, run_lo * page, (run_hi - run_lo + 1) * page)

    def advise_rows(
        self,
        row_ids: Sequence[int] | np.ndarray,
        plane_names: Sequence[str] | None = None,
        *,
        already_unique: bool = False,
    ) -> None:
        """Issue coalesced ``MADV_WILLNEED`` hints for ``row_ids`` outside the table lock."""
        arr = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            return
        selected = tuple(plane_names) if plane_names is not None else tuple(self.planes)
        for name in selected:
            _ = self.planes[name]
        with self._lock:
            if self._mmap is None or self._closing:
                return
            mm = self._mmap
            self._active_readers += 1
        try:
            self._advise_mmap_rows(mm, arr, selected, already_unique=already_unique)
        finally:
            with self._lock:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._cond.notify_all()

    def read_rows(
        self,
        row_ids: Sequence[int] | np.ndarray,
        plane_names: Sequence[str] | None = None,
        *,
        already_unique: bool = False,
    ) -> dict[str, np.ndarray]:
        """Gather rows for ``row_ids`` across ``plane_names`` concurrently outside table lock."""
        idx = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self.num_rows):
            raise IndexError(
                f"Row index out of bounds [0, {self.num_rows}): "
                f"min={int(idx.min())}, max={int(idx.max())}"
            )
        selected = tuple(plane_names) if plane_names is not None else tuple(self.planes)
        for name in selected:
            _ = self.planes[name]
        with self._lock:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneMappedTable is closed")
            if self._mmap is None:
                self._open_readonly_mmap()
            if idx.size == 0:
                return {
                    name: np.empty((0, self.planes[name].row_bytes), dtype=np.uint8)
                    for name in selected
                }
            mm = self._mmap
            assert mm is not None
            views = {name: self._plane_views[name] for name in selected}
            self._active_readers += 1
        try:
            self._advise_mmap_rows(mm, idx, selected, already_unique=already_unique)
            return {name: np.ascontiguousarray(views[name][idx]) for name in selected}
        finally:
            with self._lock:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._cond.notify_all()

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._cond.notify_all()
            while self._active_readers > 0:
                self._cond.wait()
            self._close_mmap()
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self._cond.notify_all()

    def __enter__(self) -> OptaneMappedTable:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _try_madvise_collapse(addr: int, num_bytes: int) -> bool:
    """Best-effort Linux ``MADV_COLLAPSE`` (25) helper for THP-backed host slabs."""
    if sys.platform != "linux" or num_bytes <= 0:
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        return libc.madvise(addr, num_bytes, 25) == 0
    except OSError:
        return False
