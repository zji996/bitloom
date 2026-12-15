"""Low-level Intel Optane / DAX slot-pool I/O and priority executor for KV tiering.

Internal module split out of :mod:`bitloom_vllm.optane_kv_tier` to keep every
file compact and modular. Public and backward-compatible imports are
re-exported from :mod:`bitloom_vllm.optane_kv_tier`.
"""

from __future__ import annotations

import concurrent.futures
import errno
import heapq
import itertools
import logging
import math
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from bitloom_vllm.engram_tier import (
    StorageClassification,
    validate_optane_storage_path,
)

logger = logging.getLogger("bitloom_vllm.optane_kv_tier")

_PAGE_ALIGN = 4096
_DEFAULT_POOL_FILENAME = "bitloom_kv_slots.bin"
_DEFAULT_PREFIX_LEASE_SECONDS = 5.0
_DEFAULT_MAX_LEASE_RATIO = 0.5
_DEFAULT_MAX_MERGE_READ_BYTES = 4 * 1024 * 1024
_MAX_IOV = 1024

DEFAULT_RESTORE_BLOCK_BYTES = 256 * 1024
DEFAULT_PCIE_H2D_BW_BYTES_PER_SEC = 24.0 * (1 << 30)

# Scheduling priority tiers (lower numeric value = higher priority).
IO_PRIORITY_ENGRAM_DECODE = 0  # P0: Decode cold-row read
IO_PRIORITY_KV_LOAD = 1  # P1: Agent KV prefix restoration
IO_PRIORITY_PREFETCH = 2  # P2: Ahead-of-time prefill prefetch
IO_PRIORITY_KV_STORE = 3  # P3: High-reuse KV write-back
IO_PRIORITY_KV_STORE_LOW = 4  # P4: Low-value historical KV write-back

_FALLOCATE_FALLBACK_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EOPNOTSUPP,
        errno.ENOTSUP,
        errno.EINVAL,
        errno.ENOSYS,
    }
)


@dataclass(frozen=True)
class _MergedReadRun:
    """Contiguous physical slot span read in a single ``os.preadv`` scatter call."""

    base_offset: int
    views: list[memoryview]
    num_blocks: int


class _PriorityIOExecutor:
    """Read-prioritized I/O thread pool with reserved read concurrency quota.

    - Read tasks (``priority <= IO_PRIORITY_PREFETCH``, i.e. P0..P2) enter ``_read_queue``.
    - Write-back tasks (``priority >= IO_PRIORITY_KV_STORE``, i.e. P3..P4) enter ``_write_queue``.
    - ``reserved_read_workers`` threads serve **only** ``_read_queue`` so bursty prefill write-backs
      never saturate all workers or stall Agent KV restoration.
    - General workers always drain ``_read_queue`` before pulling from ``_write_queue``, allowing a
      single large prefix load job to burst across **all** ``max_workers`` threads when idle.
    """

    def __init__(
        self,
        *,
        max_workers: int,
        reserved_read_workers: int = 0,
        thread_name_prefix: str = "bitloom_optane_io",
    ) -> None:
        if max_workers <= 0:
            raise ValueError(f"max_workers must be > 0, got {max_workers}")
        if reserved_read_workers < 0 or reserved_read_workers >= max_workers:
            if max_workers == 1 and reserved_read_workers == 0:
                pass
            elif reserved_read_workers < 0:
                raise ValueError(f"reserved_read_workers must be >= 0, got {reserved_read_workers}")
            else:
                reserved_read_workers = max(0, max_workers - 1)

        self._max_workers = int(max_workers)
        self._reserved_read_workers = int(reserved_read_workers)
        self._general_workers = self._max_workers - self._reserved_read_workers
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._seq = itertools.count()
        self._read_queue: list[
            tuple[
                int,
                int,
                concurrent.futures.Future[Any],
                Callable[..., Any],
                tuple[Any, ...],
                dict[str, Any],
            ]
        ] = []
        self._write_queue: list[
            tuple[
                int,
                int,
                concurrent.futures.Future[Any],
                Callable[..., Any],
                tuple[Any, ...],
                dict[str, Any],
            ]
        ] = []
        self._shutdown = False
        self._threads: list[threading.Thread] = []

        for idx in range(self._max_workers):
            read_only = idx >= self._general_workers
            role = "ro" if read_only else "rw"
            t = threading.Thread(
                target=self._worker_loop,
                args=(read_only,),
                name=f"{thread_name_prefix}_{role}_{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def reserved_read_workers(self) -> int:
        return self._reserved_read_workers

    def _worker_loop(self, read_only: bool) -> None:
        while True:
            with self._cv:
                while True:
                    if self._read_queue:
                        _prio, _seq, fut, fn, args, kwargs = heapq.heappop(self._read_queue)
                        break
                    if not read_only and self._write_queue:
                        _prio, _seq, fut, fn, args, kwargs = heapq.heappop(self._write_queue)
                        break
                    if self._shutdown:
                        return
                    self._cv.wait()

            if not fut.set_running_or_notify_cancel():
                continue
            try:
                res = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(res)

    def submit(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> concurrent.futures.Future[Any]:
        prio = int(getattr(fn, "_io_priority", IO_PRIORITY_KV_STORE))
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        with self._cv:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            entry = (prio, next(self._seq), fut, fn, args, kwargs)
            if prio <= IO_PRIORITY_PREFETCH:
                heapq.heappush(self._read_queue, entry)
                self._cv.notify_all()
            else:
                heapq.heappush(self._write_queue, entry)
                self._cv.notify_all()
        return fut

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        cancelled: list[concurrent.futures.Future[Any]] = []
        with self._cv:
            self._shutdown = True
            if cancel_futures:
                while self._read_queue:
                    cancelled.append(heapq.heappop(self._read_queue)[2])
                while self._write_queue:
                    cancelled.append(heapq.heappop(self._write_queue)[2])
            self._cv.notify_all()
        for fut in cancelled:
            fut.cancel()
        if wait:
            cur = threading.current_thread()
            for t in self._threads:
                if t is not cur:
                    t.join()


def _preallocate_file(fd: int, size_bytes: int, file_path: Path) -> None:
    """Pre-allocate ``size_bytes`` via ``posix_fallocate``, propagating ``ENOSPC``/``EDQUOT``."""
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(fd, 0, size_bytes)
            return
        except OSError as exc:
            if exc.errno not in _FALLOCATE_FALLBACK_ERRNOS:
                raise
            logger.warning(
                "posix_fallocate unsupported on %s (errno=%s: %s); falling back to ftruncate",
                file_path,
                exc.errno,
                exc.strerror,
            )
    os.ftruncate(fd, size_bytes)


def _align_up(value: int, alignment: int = _PAGE_ALIGN) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _normalize_key(key: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    return bytes(key)


@dataclass(frozen=True)
class OptaneKVPoolStats:
    """Runtime statistics for :class:`OptaneKVSlotPool`."""

    pool_file: str
    media_class: str
    num_slots: int
    used_slots: int
    free_slots: int
    block_size_bytes: int
    slot_stride_bytes: int
    capacity_bytes: int
    stores: int
    overwrites: int
    loads: int
    hits: int
    misses: int
    evictions: int
    bytes_written: int
    bytes_read: int
    preadv_calls: int = 0
    merged_read_blocks: int = 0
    active_leases: int = 0
    lease_grants: int = 0
    lease_expirations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class OptaneKVSlotPool:
    """Single pre-allocated fixed-slot binary file pool for L3 KV blocks on Optane/DAX.

    Each KV block occupies one 4K-aligned fixed slot inside a single backing file
    (zero per-block ``open``/``rename``/``unlink`` metadata operations). When full,
    slots are reclaimed via O(1) LRU eviction while respecting short-lived prefix leases.
    """

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        *,
        block_size_bytes: int,
        num_slots: int,
        pool_filename: str = _DEFAULT_POOL_FILENAME,
        allow_ssd: bool = False,
        default_lease_seconds: float = _DEFAULT_PREFIX_LEASE_SECONDS,
        max_lease_ratio: float = _DEFAULT_MAX_LEASE_RATIO,
        max_lease_slots: int | None = None,
        max_merge_read_bytes: int = _DEFAULT_MAX_MERGE_READ_BYTES,
        clock_fn: Callable[[], float] = time.monotonic,
        env: Mapping[str, str] | None = None,
        sys_block_root: str | os.PathLike[str] = "/sys/block",
        proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    ) -> None:
        if block_size_bytes <= 0:
            raise ValueError(f"block_size_bytes must be > 0, got {block_size_bytes}")
        if num_slots <= 0:
            raise ValueError(f"num_slots must be > 0, got {num_slots}")
        if default_lease_seconds < 0 or not math.isfinite(default_lease_seconds):
            raise ValueError(
                f"default_lease_seconds must be finite and >= 0, got {default_lease_seconds}"
            )
        if not (0.0 <= max_lease_ratio <= 1.0):
            raise ValueError(f"max_lease_ratio must be in [0.0, 1.0], got {max_lease_ratio}")
        if max_merge_read_bytes <= 0:
            raise ValueError(f"max_merge_read_bytes must be > 0, got {max_merge_read_bytes}")

        self.root_dir = Path(root_dir)
        self.classification: StorageClassification = validate_optane_storage_path(
            self.root_dir,
            allow_ssd=allow_ssd,
            env=env,
            sys_block_root=sys_block_root,
            proc_mounts=proc_mounts,
            purpose="Optane KV secondary tier",
        )
        self.block_size_bytes = int(block_size_bytes)
        self.slot_stride_bytes = _align_up(self.block_size_bytes, _PAGE_ALIGN)
        self.num_slots = int(num_slots)
        self.capacity_bytes = self.num_slots * self.slot_stride_bytes
        self.default_lease_seconds = float(default_lease_seconds)
        self.max_merge_read_bytes = int(max_merge_read_bytes)
        self._clock = clock_fn

        if max_lease_slots is not None:
            if max_lease_slots < 0 or max_lease_slots > self.num_slots:
                raise ValueError(
                    f"max_lease_slots must be in [0, {self.num_slots}], got {max_lease_slots}"
                )
            self.max_lease_slots = int(max_lease_slots)
        elif max_lease_ratio <= 0.0:
            self.max_lease_slots = 0
        elif self.num_slots == 1:
            self.max_lease_slots = 1 if max_lease_ratio >= 1.0 else 0
        else:
            cap = max(1, int(self.num_slots * max_lease_ratio))
            if max_lease_ratio < 1.0:
                cap = min(cap, self.num_slots - 1)
            self.max_lease_slots = min(cap, self.num_slots)

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.pool_file = self.root_dir / pool_filename
        fd = os.open(self.pool_file, os.O_CREAT | os.O_RDWR, 0o644)
        locked = False
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                except BlockingIOError as exc:
                    raise RuntimeError(
                        f"OptaneKVSlotPool file {self.pool_file!r} is already exclusively "
                        "locked by another process or pool instance. Configure distinct "
                        "engine_id / pool_filename per worker."
                    ) from exc
            _preallocate_file(fd, self.capacity_bytes, self.pool_file)
        except BaseException:
            if locked and fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)
            raise

        self._fd: int | None = fd
        self._closing = False
        self._active_io = 0
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        # key -> slot_idx in LRU order (oldest first, newest last); only committed ready keys
        self._key_to_slot: OrderedDict[bytes, int] = OrderedDict()
        # Pop from end so low slot indices are used first
        self._free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))
        # Per-slot state for lock-free concurrent pread/pwrite without eviction races
        self._slot_generations: list[int] = [0] * self.num_slots
        self._slot_pin_count: list[int] = [0] * self.num_slots
        self._slot_ready: list[bool] = [False] * self.num_slots
        self._slot_retire_on_unpin: list[bool] = [False] * self.num_slots
        self._slot_lease_until: list[float] = [0.0] * self.num_slots
        self._leased_slots: set[int] = set()

        self._stores = 0
        self._overwrites = 0
        self._loads = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_written = 0
        self._bytes_read = 0
        self._preadv_calls = 0
        self._merged_read_blocks = 0
        self._lease_grants = 0
        self._lease_expirations = 0

    def _pwrite_all(self, fd: int, payload: memoryview, offset: int) -> None:
        written = 0
        total = len(payload)
        while written < total:
            n = os.pwrite(fd, payload[written:], offset + written)
            if n <= 0:
                raise OSError(f"Short pwrite to {self.pool_file} at offset {offset + written}")
            written += n

    def _pread_all(self, fd: int, length: int, offset: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        pos = offset
        while remaining > 0:
            chunk = os.pread(fd, remaining, pos)
            if not chunk:
                raise OSError(f"Unexpected EOF reading {self.pool_file} at offset {pos}")
            chunks.append(chunk)
            remaining -= len(chunk)
            pos += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _preadv_into(self, fd: int, views: Sequence[memoryview], offset: int) -> int:
        """Zero-copy scatter read into ``views`` with full short-read & fallback handling."""
        cur_views = [v.cast("B") for v in views if len(v) > 0]
        if not cur_views:
            return 0

        if hasattr(os, "preadv"):
            idx = 0
            head_off = 0
            pos = offset
            total_read = 0
            num_views = len(cur_views)
            while idx < num_views:
                end_idx = min(num_views, idx + _MAX_IOV)
                if head_off == 0:
                    active_iov = cur_views[idx:end_idx]
                else:
                    active_iov = [cur_views[idx][head_off:], *cur_views[idx + 1 : end_idx]]
                n = os.preadv(fd, active_iov, pos)
                if n <= 0:
                    raise OSError(f"Unexpected EOF reading {self.pool_file} at offset {pos}")
                pos += n
                total_read += n
                rem = n
                while rem > 0 and idx < num_views:
                    avail = len(cur_views[idx]) - head_off
                    if rem < avail:
                        head_off += rem
                        rem = 0
                    else:
                        rem -= avail
                        idx += 1
                        head_off = 0
            return total_read

        # Safe fallback on platforms without os.preadv
        pos = offset
        total_read = 0
        for mv in cur_views:
            nbytes = len(mv)
            raw = self._pread_all(fd, nbytes, pos)
            mv[:] = raw
            pos += nbytes
            total_read += nbytes
        return total_read

    def _prune_expired_leases_locked(self, now: float) -> int:
        if not self._leased_slots:
            return 0
        expired = 0
        for slot in list(self._leased_slots):
            if self._slot_lease_until[slot] <= now:
                self._slot_lease_until[slot] = 0.0
                self._leased_slots.discard(slot)
                expired += 1
        if expired:
            self._lease_expirations += expired
        return expired

    def _clear_slot_lease_locked(self, slot: int) -> None:
        if slot in self._leased_slots:
            self._slot_lease_until[slot] = 0.0
            self._leased_slots.discard(slot)

    def _grant_slot_lease_locked(self, slot: int, lease_seconds: float, now: float) -> bool:
        if lease_seconds <= 0.0 or self.max_lease_slots <= 0:
            return False
        self._prune_expired_leases_locked(now)
        if slot not in self._leased_slots and len(self._leased_slots) >= self.max_lease_slots:
            return False
        deadline = now + lease_seconds
        if deadline > self._slot_lease_until[slot]:
            self._slot_lease_until[slot] = deadline
        self._leased_slots.add(slot)
        self._lease_grants += 1
        return True

    def _acquire_write_slot_locked(self, key: bytes) -> tuple[int, bool]:
        """Select & pin a writable slot under ``self._lock`` (skipping pinned & leased slots)."""
        while True:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneKVSlotPool is closed")
            if self._free_slots:
                slot = self._free_slots.pop()
                self._clear_slot_lease_locked(slot)
                self._slot_pin_count[slot] = 1
                self._slot_ready[slot] = False
                self._slot_retire_on_unpin[slot] = False
                return slot, False

            now = self._clock()
            self._prune_expired_leases_locked(now)

            existing = self._key_to_slot.get(key)
            if (
                existing is not None
                and self._slot_pin_count[existing] == 0
                and self._slot_lease_until[existing] <= now
            ):
                del self._key_to_slot[key]
                self._clear_slot_lease_locked(existing)
                self._slot_pin_count[existing] = 1
                self._slot_ready[existing] = False
                self._slot_retire_on_unpin[existing] = False
                return existing, True

            victim_key: bytes | None = None
            victim_slot: int | None = None
            earliest_lease_expiry: float | None = None
            for cand_key, cand_slot in self._key_to_slot.items():
                if self._slot_pin_count[cand_slot] != 0:
                    continue
                lease_until = self._slot_lease_until[cand_slot]
                if lease_until <= now:
                    victim_key = cand_key
                    victim_slot = cand_slot
                    break
                if earliest_lease_expiry is None or lease_until < earliest_lease_expiry:
                    earliest_lease_expiry = lease_until

            if victim_key is not None and victim_slot is not None:
                del self._key_to_slot[victim_key]
                self._clear_slot_lease_locked(victim_slot)
                self._slot_generations[victim_slot] += 1
                self._slot_pin_count[victim_slot] = 1
                self._slot_ready[victim_slot] = False
                self._slot_retire_on_unpin[victim_slot] = False
                self._evictions += 1
                return victim_slot, False

            # All slots currently pinned by concurrent I/O or leased; wait with timeout if leased.
            if earliest_lease_expiry is not None:
                wait_sec = max(0.001, earliest_lease_expiry - now)
                self._cond.wait(timeout=wait_sec)
            else:
                self._cond.wait()

    def contains(self, key: bytes | bytearray | memoryview | str) -> bool:
        k = _normalize_key(key)
        with self._lock:
            slot = self._key_to_slot.get(k)
            return slot is not None and self._slot_ready[slot]

    def lease_block(
        self,
        key: bytes | bytearray | memoryview | str,
        *,
        lease_seconds: float | None = None,
    ) -> bool:
        """Check if ``key`` is resident and attach/renew a bounded short-term prefix lease."""
        k = _normalize_key(key)
        dur = self.default_lease_seconds if lease_seconds is None else float(lease_seconds)
        with self._lock:
            if self._fd is None or self._closing:
                return False
            slot = self._key_to_slot.get(k)
            if slot is None or not self._slot_ready[slot]:
                return False
            now = self._clock()
            self._grant_slot_lease_locked(slot, dur, now)
            return True

    def pin_prefix(
        self,
        keys: Iterable[bytes | bytearray | memoryview | str],
        *,
        lease_seconds: float | None = None,
    ) -> int:
        """Lease the longest contiguous resident prefix of ``keys`` and return its block count."""
        dur = self.default_lease_seconds if lease_seconds is None else float(lease_seconds)
        prefix_blocks = 0
        with self._lock:
            if self._fd is None or self._closing:
                return 0
            now = self._clock()
            self._prune_expired_leases_locked(now)
            for raw_key in keys:
                k = _normalize_key(raw_key)
                slot = self._key_to_slot.get(k)
                if slot is None or not self._slot_ready[slot]:
                    break
                self._grant_slot_lease_locked(slot, dur, now)
                prefix_blocks += 1
        return prefix_blocks

    def release_lease(self, key: bytes | bytearray | memoryview | str) -> bool:
        """Explicitly release any active prefix lease on ``key``."""
        k = _normalize_key(key)
        with self._lock:
            slot = self._key_to_slot.get(k)
            if slot is None or slot not in self._leased_slots:
                return False
            self._clear_slot_lease_locked(slot)
            self._cond.notify_all()
            return True

    def store_block(
        self,
        key: bytes | bytearray | memoryview | str,
        data: bytes | bytearray | memoryview,
    ) -> int:
        """Write one KV block into a pre-allocated slot with lock-free ``os.pwrite``."""
        k = _normalize_key(key)
        mv = memoryview(data).cast("B")
        if len(mv) != self.block_size_bytes:
            raise ValueError(
                f"KV block payload size {len(mv)} != configured block_size_bytes="
                f"{self.block_size_bytes}"
            )

        with self._lock:
            slot, reused_existing = self._acquire_write_slot_locked(k)
            fd = self._fd
            assert fd is not None
            self._active_io += 1
            offset = slot * self.slot_stride_bytes

        write_ok = False
        try:
            # Perform positional write outside self._lock for concurrent I/O scaling.
            self._pwrite_all(fd, mv, offset)
            write_ok = True
        finally:
            with self._lock:
                self._active_io -= 1
                self._slot_pin_count[slot] -= 1
                if write_ok and not self._closing and self._fd is not None:
                    prev_slot = self._key_to_slot.get(k)
                    is_overwrite = reused_existing
                    if prev_slot is not None and prev_slot != slot:
                        is_overwrite = True
                        self._clear_slot_lease_locked(prev_slot)
                        self._slot_ready[prev_slot] = False
                        self._slot_generations[prev_slot] += 1
                        if self._slot_pin_count[prev_slot] == 0:
                            self._free_slots.append(prev_slot)
                        else:
                            self._slot_retire_on_unpin[prev_slot] = True
                    self._slot_generations[slot] += 1
                    self._slot_ready[slot] = True
                    self._key_to_slot[k] = slot
                    self._key_to_slot.move_to_end(k)
                    self._stores += 1
                    self._bytes_written += self.block_size_bytes
                    if is_overwrite:
                        self._overwrites += 1
                else:
                    self._slot_ready[slot] = False
                    self._slot_retire_on_unpin[slot] = False
                    self._free_slots.append(slot)
                self._cond.notify_all()
        return slot

    def load_block(
        self,
        key: bytes | bytearray | memoryview | str,
        dst: bytearray | memoryview | None = None,
    ) -> bytes | memoryview | None:
        """Read one KV block by key via zero-copy ``os.preadv`` when ``dst`` is given."""
        dst_view: memoryview | None = None
        if dst is not None:
            dst_view = memoryview(dst).cast("B")
            if len(dst_view) != self.block_size_bytes:
                raise ValueError(
                    f"Destination buffer size {len(dst_view)} != block_size_bytes="
                    f"{self.block_size_bytes}"
                )

        k = _normalize_key(key)
        with self._lock:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneKVSlotPool is closed")
            slot = self._key_to_slot.get(k)
            if slot is None or not self._slot_ready[slot]:
                self._misses += 1
                return None
            self._key_to_slot.move_to_end(k)
            self._clear_slot_lease_locked(slot)
            self._slot_pin_count[slot] += 1
            self._active_io += 1
            fd = self._fd
            offset = slot * self.slot_stride_bytes

        read_ok = False
        raw: bytes = b""
        try:
            # Perform positional read outside self._lock; slot is pinned against eviction.
            if dst_view is not None:
                self._preadv_into(fd, [dst_view], offset)
            else:
                raw = self._pread_all(fd, self.block_size_bytes, offset)
            read_ok = True
        finally:
            with self._lock:
                self._active_io -= 1
                self._slot_pin_count[slot] -= 1
                if self._slot_pin_count[slot] == 0 and self._slot_retire_on_unpin[slot]:
                    self._slot_retire_on_unpin[slot] = False
                    self._slot_ready[slot] = False
                    self._free_slots.append(slot)
                if read_ok:
                    self._loads += 1
                    self._hits += 1
                    self._bytes_read += self.block_size_bytes
                    if dst_view is not None:
                        self._preadv_calls += 1
                self._cond.notify_all()

        if dst is not None:
            return dst
        return raw

    def _build_merged_read_runs(
        self,
        pinned_items: list[tuple[int, int, memoryview]],
        max_merge_bytes: int,
    ) -> list[_MergedReadRun]:
        """Sort pinned ``(orig_idx, slot, dst_view)`` by physical slot & coalesce adjacent runs."""
        sorted_items = sorted(pinned_items, key=lambda item: item[1])
        pad_bytes = self.slot_stride_bytes - self.block_size_bytes
        runs: list[_MergedReadRun] = []

        cur_base_offset = 0
        cur_views: list[memoryview] = []
        cur_blocks = 0
        cur_span_bytes = 0
        prev_slot = -2

        for _orig_idx, slot, dst_view in sorted_items:
            extra_iov = 1 if pad_bytes == 0 else 2
            can_append = (
                cur_blocks > 0
                and slot == prev_slot + 1
                and (cur_span_bytes + self.slot_stride_bytes) <= max_merge_bytes
                and (len(cur_views) + extra_iov) <= _MAX_IOV
            )
            if can_append:
                if pad_bytes > 0:
                    cur_views.append(memoryview(bytearray(pad_bytes)))
                cur_views.append(dst_view)
                cur_blocks += 1
                cur_span_bytes += self.slot_stride_bytes
                prev_slot = slot
            else:
                if cur_blocks > 0:
                    runs.append(
                        _MergedReadRun(
                            base_offset=cur_base_offset,
                            views=cur_views,
                            num_blocks=cur_blocks,
                        )
                    )
                cur_base_offset = slot * self.slot_stride_bytes
                cur_views = [dst_view]
                cur_blocks = 1
                cur_span_bytes = self.block_size_bytes
                prev_slot = slot

        if cur_blocks > 0:
            runs.append(
                _MergedReadRun(
                    base_offset=cur_base_offset,
                    views=cur_views,
                    num_blocks=cur_blocks,
                )
            )
        return runs

    def load_blocks(
        self,
        keys: Sequence[bytes | bytearray | memoryview | str],
        dsts: Sequence[bytearray | memoryview],
        *,
        stop_on_miss: bool = True,
        max_merge_bytes: int | None = None,
        executor: Any | None = None,
        max_workers: int = 1,
    ) -> list[bool]:
        """Batch zero-copy prefix restoration with physical-offset coalesced ``os.preadv``."""
        if len(keys) != len(dsts):
            raise ValueError(f"load_blocks keys/dsts length mismatch: {len(keys)} != {len(dsts)}")
        n_total = len(keys)
        if n_total == 0:
            return []

        merge_cap = self.max_merge_read_bytes if max_merge_bytes is None else int(max_merge_bytes)
        if merge_cap <= 0:
            raise ValueError(f"max_merge_bytes must be > 0, got {merge_cap}")

        dst_views: list[memoryview] = []
        for dst in dsts:
            mv = memoryview(dst).cast("B")
            if len(mv) != self.block_size_bytes:
                raise ValueError(
                    f"Destination buffer size {len(mv)} != block_size_bytes={self.block_size_bytes}"
                )
            dst_views.append(mv)

        hit_flags = [False] * n_total
        pinned_items: list[tuple[int, int, memoryview]] = []

        with self._lock:
            if self._fd is None or self._closing:
                raise RuntimeError("OptaneKVSlotPool is closed")
            fd = self._fd
            for idx, raw_key in enumerate(keys):
                k = _normalize_key(raw_key)
                slot = self._key_to_slot.get(k)
                if slot is None or not self._slot_ready[slot]:
                    self._misses += 1
                    if stop_on_miss:
                        break
                    continue
                hit_flags[idx] = True
                self._key_to_slot.move_to_end(k)
                self._clear_slot_lease_locked(slot)
                self._slot_pin_count[slot] += 1
                pinned_items.append((idx, slot, dst_views[idx]))

            if not pinned_items:
                return hit_flags
            self._active_io += 1

        runs = self._build_merged_read_runs(pinned_items, merge_cap)
        read_ok = False
        try:
            if len(runs) <= 1 or executor is None or max_workers <= 1:
                for run in runs:
                    self._preadv_into(fd, run.views, run.base_offset)
            else:
                run_queue: queue.SimpleQueue[_MergedReadRun] = queue.SimpleQueue()
                for run in runs:
                    run_queue.put(run)
                errors: list[BaseException] = []
                err_lock = threading.Lock()

                def _drain_runs() -> None:
                    while True:
                        with err_lock:
                            if errors:
                                return
                        try:
                            next_run = run_queue.get_nowait()
                        except queue.Empty:
                            return
                        try:
                            self._preadv_into(fd, next_run.views, next_run.base_offset)
                        except BaseException as exc:
                            with err_lock:
                                errors.append(exc)
                            return

                _drain_runs._io_priority = IO_PRIORITY_KV_LOAD  # type: ignore[attr-defined]
                helper_count = min(len(runs) - 1, max(0, int(max_workers) - 1))
                helper_futs: list[concurrent.futures.Future[Any]] = []
                try:
                    for _ in range(helper_count):
                        try:
                            helper_futs.append(executor.submit(_drain_runs))
                        except RuntimeError:
                            break
                    # Coordinator participates directly so full thread pools can NEVER deadlock.
                    _drain_runs()
                finally:
                    for hfut in helper_futs:
                        if not hfut.cancel():
                            try:
                                hfut.result()
                            except BaseException as exc:
                                with err_lock:
                                    errors.append(exc)
                if errors:
                    raise errors[0]
            read_ok = True
        finally:
            with self._lock:
                self._active_io -= 1
                for _orig_idx, slot, _view in pinned_items:
                    self._slot_pin_count[slot] -= 1
                    if self._slot_pin_count[slot] == 0 and self._slot_retire_on_unpin[slot]:
                        self._slot_retire_on_unpin[slot] = False
                        self._slot_ready[slot] = False
                        self._free_slots.append(slot)
                if read_ok:
                    n_hit_blocks = len(pinned_items)
                    self._loads += n_hit_blocks
                    self._hits += n_hit_blocks
                    self._bytes_read += n_hit_blocks * self.block_size_bytes
                    self._preadv_calls += len(runs)
                    self._merged_read_blocks += sum(r.num_blocks for r in runs if r.num_blocks > 1)
                self._cond.notify_all()
        return hit_flags

    def evict_block(self, key: bytes | bytearray | memoryview | str) -> bool:
        """Explicitly evict ``key`` and retire its slot once unpinned."""
        k = _normalize_key(key)
        with self._lock:
            slot = self._key_to_slot.pop(k, None)
            if slot is None:
                return False
            self._clear_slot_lease_locked(slot)
            self._slot_generations[slot] += 1
            self._slot_ready[slot] = False
            if self._slot_pin_count[slot] == 0:
                self._free_slots.append(slot)
            else:
                self._slot_retire_on_unpin[slot] = True
            self._evictions += 1
            self._cond.notify_all()
            return True

    def stats(self) -> OptaneKVPoolStats:
        with self._lock:
            self._prune_expired_leases_locked(self._clock())
            used = len(self._key_to_slot)
            return OptaneKVPoolStats(
                pool_file=str(self.pool_file),
                media_class=self.classification.media_class.value,
                num_slots=self.num_slots,
                used_slots=used,
                free_slots=len(self._free_slots),
                block_size_bytes=self.block_size_bytes,
                slot_stride_bytes=self.slot_stride_bytes,
                capacity_bytes=self.capacity_bytes,
                stores=self._stores,
                overwrites=self._overwrites,
                loads=self._loads,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                bytes_written=self._bytes_written,
                bytes_read=self._bytes_read,
                preadv_calls=self._preadv_calls,
                merged_read_blocks=self._merged_read_blocks,
                active_leases=len(self._leased_slots),
                lease_grants=self._lease_grants,
                lease_expirations=self._lease_expirations,
            )

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._cond.notify_all()
            while self._active_io > 0:
                self._cond.wait()
            if self._fd is not None:
                fd = self._fd
                self._fd = None
                if fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)
            self._cond.notify_all()

    def __enter__(self) -> OptaneKVSlotPool:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
