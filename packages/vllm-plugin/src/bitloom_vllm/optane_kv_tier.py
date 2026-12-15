"""Out-of-Tree Intel Optane / DAX Secondary KV Cache Tier for vLLM 0.34.0.

Plugs into ``vllm.v1.kv_offload.tiering.factory.SecondaryTierFactory`` via
``module_path="bitloom_vllm.optane_kv_tier"`` and
``type="OptaneSecondaryTierManager"`` with **zero lines of vLLM fork changes**.

Replaces upstream ``FileSystemTierManager``'s one-file-per-block + ``.tmp`` +
``os.replace`` metadata storm with a **single pre-allocated fixed-slot binary
file** (:class:`OptaneKVSlotPool`) using stateless positional ``os.pread`` /
``os.pwrite`` and enforces the BitLoom Optane/DAX storage guardrail by default
(fail-closed on ordinary NAND SSDs / NFS unless explicitly opted in).

Can be imported and unit-tested in pure Python without ``vllm`` installed.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import os
import queue
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, ClassVar

from bitloom_vllm.compat.kv_tiering import (
    JobResult,
    Locality,
    LookupResult,
    Medium,
    RequestOffloadingContext,
    SecondaryTierManager,
    TransferJob,
)
from bitloom_vllm.engram_tier import (
    StorageClassification as StorageClassification,
)
from bitloom_vllm.engram_tier import (
    validate_optane_storage_path as validate_optane_storage_path,
)

from ._optane_kv_io import (
    _DEFAULT_MAX_LEASE_RATIO,
    _DEFAULT_PREFIX_LEASE_SECONDS,
    DEFAULT_PCIE_H2D_BW_BYTES_PER_SEC,
    DEFAULT_RESTORE_BLOCK_BYTES,
    IO_PRIORITY_ENGRAM_DECODE,
    IO_PRIORITY_KV_LOAD,
    IO_PRIORITY_KV_STORE,
    IO_PRIORITY_KV_STORE_LOW,
    IO_PRIORITY_PREFETCH,
    OptaneKVPoolStats,
    OptaneKVSlotPool,
    _normalize_key,
    _PriorityIOExecutor,
)
from ._optane_kv_io import (
    _DEFAULT_MAX_MERGE_READ_BYTES as _DEFAULT_MAX_MERGE_READ_BYTES,
)
from ._optane_kv_io import (
    _DEFAULT_POOL_FILENAME as _DEFAULT_POOL_FILENAME,
)
from ._optane_kv_io import (
    _FALLOCATE_FALLBACK_ERRNOS as _FALLOCATE_FALLBACK_ERRNOS,
)
from ._optane_kv_io import (
    _MAX_IOV as _MAX_IOV,
)
from ._optane_kv_io import (
    _PAGE_ALIGN as _PAGE_ALIGN,
)
from ._optane_kv_io import (
    _align_up as _align_up,
)
from ._optane_kv_io import (
    _MergedReadRun as _MergedReadRun,
)
from ._optane_kv_io import (
    _preallocate_file as _preallocate_file,
)
from ._optane_kv_io import (
    fcntl as fcntl,
)

logger = logging.getLogger(__name__)


def should_restore_prefix(
    num_blocks: int,
    est_read_bw_bytes_per_sec: float,
    est_recompute_sec: float,
    *,
    block_size_bytes: int = DEFAULT_RESTORE_BLOCK_BYTES,
    est_h2d_bw_bytes_per_sec: float | None = DEFAULT_PCIE_H2D_BW_BYTES_PER_SEC,
    overhead_sec: float = 0.0,
    safety_margin: float = 1.0,
) -> bool:
    """Return ``True`` when ``T_overhead + T_read + T_h2d < T_recompute * safety_margin``."""
    if block_size_bytes <= 0:
        raise ValueError(f"block_size_bytes must be > 0, got {block_size_bytes}")
    if safety_margin <= 0 or not math.isfinite(safety_margin):
        raise ValueError(f"safety_margin must be finite and > 0, got {safety_margin}")
    if num_blocks <= 0 or est_recompute_sec <= 0 or not math.isfinite(est_recompute_sec):
        return False
    if est_read_bw_bytes_per_sec <= 0 or not math.isfinite(est_read_bw_bytes_per_sec):
        return False

    total_bytes = int(num_blocks) * int(block_size_bytes)
    t_read = total_bytes / float(est_read_bw_bytes_per_sec)
    if est_h2d_bw_bytes_per_sec is None or math.isinf(est_h2d_bw_bytes_per_sec):
        t_h2d = 0.0
    elif est_h2d_bw_bytes_per_sec <= 0 or not math.isfinite(est_h2d_bw_bytes_per_sec):
        return False
    else:
        t_h2d = total_bytes / float(est_h2d_bw_bytes_per_sec)
    t_restore = max(0.0, float(overhead_sec)) + t_read + t_h2d
    return bool(t_restore < float(est_recompute_sec) * float(safety_margin))


class OptaneSecondaryTierManager(SecondaryTierManager):
    """Out-of-Tree vLLM ``SecondaryTierManager`` backed by :class:`OptaneKVSlotPool`.

    Can be loaded directly by vLLM 0.34.0 ``SecondaryTierFactory`` without any
    fork changes::

        {
            "type": "OptaneSecondaryTierManager",
            "module_path": "bitloom_vllm.optane_kv_tier",
            "root_dir": "<OPTANE_MOUNT>/kv-cache",
            "capacity_bytes": 68719476736
        }
    """

    medium: ClassVar[Any] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: Any,
        primary_kv_view: memoryview,
        tier_type: str = "optane",
        *,
        root_dir: str | os.PathLike[str],
        num_slots: int | None = None,
        capacity_bytes: int | None = None,
        allow_ssd: bool = False,
        n_io_workers: int = 8,
        reserved_read_workers: int | None = None,
        max_write_bytes_per_sec: float | None = None,
        write_burst_bytes: int | None = None,
        prefix_lease_seconds: float = _DEFAULT_PREFIX_LEASE_SECONDS,
        max_lease_ratio: float = _DEFAULT_MAX_LEASE_RATIO,
        max_lease_slots: int | None = None,
        max_merge_read_bytes: int = _DEFAULT_MAX_MERGE_READ_BYTES,
        skip_stale_swa_writes: bool = True,
        clock_fn: Callable[[], float] = time.monotonic,
        locality: str | None = None,
        backpressure_detector: Any = None,
        pool_filename: str | None = None,
        env: Mapping[str, str] | None = None,
        sys_block_root: str | os.PathLike[str] = "/sys/block",
        proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    ) -> None:
        super().__init__(
            offloading_spec=offloading_spec,
            primary_kv_view=primary_kv_view,
            tier_type=tier_type,
            backpressure_detector=backpressure_detector,
        )
        if locality is not None:
            self.locality = Locality(locality)
        if n_io_workers <= 0:
            raise ValueError(f"n_io_workers must be > 0, got {n_io_workers}")
        if max_write_bytes_per_sec is not None and (
            not math.isfinite(max_write_bytes_per_sec) or max_write_bytes_per_sec <= 0
        ):
            raise ValueError(
                f"max_write_bytes_per_sec must be finite and > 0, got {max_write_bytes_per_sec}"
            )
        if write_burst_bytes is not None and write_burst_bytes <= 0:
            raise ValueError(f"write_burst_bytes must be > 0, got {write_burst_bytes}")

        self._n_io_workers = int(n_io_workers)
        if reserved_read_workers is None:
            resolved_reserved_reads = (
                max(1, self._n_io_workers // 4) if self._n_io_workers >= 2 else 0
            )
        else:
            if reserved_read_workers < 0 or (
                self._n_io_workers > 1 and reserved_read_workers >= self._n_io_workers
            ):
                raise ValueError(
                    f"reserved_read_workers must be in [0, {max(0, self._n_io_workers - 1)}], "
                    f"got {reserved_read_workers}"
                )
            resolved_reserved_reads = 0 if self._n_io_workers == 1 else int(reserved_read_workers)

        block_bytes = self._block_size_bytes
        stride = _align_up(block_bytes, _PAGE_ALIGN)
        if num_slots is None:
            if capacity_bytes is None:
                raise ValueError("Either num_slots or capacity_bytes must be provided")
            if int(capacity_bytes) < stride:
                raise ValueError(
                    f"OptaneSecondaryTierManager capacity_bytes ({int(capacity_bytes)} B) is "
                    f"smaller than one 4K-aligned KV slot ({stride} B for "
                    f"block_size_bytes={block_bytes})"
                )
            num_slots = int(capacity_bytes) // stride
        elif capacity_bytes is not None and int(num_slots) * stride > int(capacity_bytes):
            raise ValueError(
                f"OptaneSecondaryTierManager num_slots={num_slots} requires "
                f"{int(num_slots) * stride} B (slot_stride={stride} B), exceeding "
                f"capacity_bytes={int(capacity_bytes)} B"
            )

        resolved_filename = pool_filename
        if resolved_filename is None:
            engine_id = getattr(getattr(offloading_spec, "config", None), "engine_id", None)
            if engine_id:
                safe_eid = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(engine_id))
                resolved_filename = f"bitloom_kv_slots_{safe_eid}.bin"
            else:
                resolved_filename = _DEFAULT_POOL_FILENAME

        self._clock = clock_fn
        self._prefix_lease_seconds = float(prefix_lease_seconds)
        self._max_merge_read_bytes = int(max_merge_read_bytes)
        self._skip_stale_swa_writes = bool(skip_stale_swa_writes)

        self.pool = OptaneKVSlotPool(
            root_dir=root_dir,
            block_size_bytes=block_bytes,
            num_slots=num_slots,
            pool_filename=resolved_filename,
            allow_ssd=allow_ssd,
            default_lease_seconds=self._prefix_lease_seconds,
            max_lease_ratio=max_lease_ratio,
            max_lease_slots=max_lease_slots,
            max_merge_read_bytes=self._max_merge_read_bytes,
            clock_fn=clock_fn,
            env=env,
            sys_block_root=sys_block_root,
            proc_mounts=proc_mounts,
        )
        self._flat_primary: memoryview | None = None
        try:
            self._flat_primary = memoryview(primary_kv_view).cast("B")
            self._executor: Any = _PriorityIOExecutor(
                max_workers=self._n_io_workers,
                reserved_read_workers=resolved_reserved_reads,
                thread_name_prefix=f"bitloom_optane_kv_{tier_type}",
            )
        except BaseException:
            if self._flat_primary is not None:
                try:
                    self._flat_primary.release()
                except Exception:
                    pass
                self._flat_primary = None
            self.pool.close()
            raise
        self._state_lock = threading.RLock()
        self._in_flight: dict[int, concurrent.futures.Future[None]] = {}
        self._storing_keys: Counter[bytes] = Counter()
        self._writing_keys: dict[bytes, threading.Event] = {}
        self._deduped_store_blocks = 0
        self._throttled_store_blocks = 0
        self._filtered_swa_blocks = 0
        self._lookup_hit_then_load_miss = 0
        self._recoverable_prefix_blocks = 0
        self._recent_lookup_hits: OrderedDict[bytes, float] = OrderedDict()
        self._recent_lookup_cap = max(4096, self.pool.num_slots * 4)
        self._closed = False
        self._finished: queue.SimpleQueue[Any] = queue.SimpleQueue()

        # Byte-level write-back token bucket (protects Decode P99 & device write endurance).
        self._max_write_bytes_per_sec: float | None = (
            None if max_write_bytes_per_sec is None else float(max_write_bytes_per_sec)
        )
        if self._max_write_bytes_per_sec is not None:
            default_burst = max(float(block_bytes), self._max_write_bytes_per_sec * 0.1)
            self._write_burst_bytes = (
                max(float(block_bytes), float(write_burst_bytes))
                if write_burst_bytes is not None
                else default_burst
            )
        else:
            self._write_burst_bytes = 0.0
        self._throttle_lock = threading.Lock()
        self._throttle_cond = threading.Condition(self._throttle_lock)
        self._write_tokens = self._write_burst_bytes
        self._last_token_refill = self._clock()

    # -- Direct synchronous helpers (convenient for testing & standalone use) --

    def store_block(
        self,
        key: bytes | bytearray | memoryview | str,
        data: bytes | bytearray | memoryview,
    ) -> int:
        return self.pool.store_block(key, data)

    def load_block(
        self,
        key: bytes | bytearray | memoryview | str,
        dst: bytearray | memoryview | None = None,
    ) -> bytes | memoryview | None:
        return self.pool.load_block(key, dst=dst)

    def load_blocks(
        self,
        keys: Sequence[bytes | bytearray | memoryview | str],
        dsts: Sequence[bytearray | memoryview],
        *,
        stop_on_miss: bool = True,
        max_merge_bytes: int | None = None,
    ) -> list[bool]:
        return self.pool.load_blocks(
            keys,
            dsts,
            stop_on_miss=stop_on_miss,
            max_merge_bytes=max_merge_bytes,
            executor=self._executor,
            max_workers=self._n_io_workers,
        )

    def evict_block(self, key: bytes | bytearray | memoryview | str) -> bool:
        return self.pool.evict_block(key)

    def stats(self) -> OptaneKVPoolStats:
        return self.pool.stats()

    def should_restore_prefix(
        self,
        num_blocks: int,
        est_read_bw_bytes_per_sec: float,
        est_recompute_sec: float,
        *,
        est_h2d_bw_bytes_per_sec: float | None = DEFAULT_PCIE_H2D_BW_BYTES_PER_SEC,
        overhead_sec: float = 0.0,
        safety_margin: float = 1.0,
    ) -> bool:
        """Manager-scoped cost check using ``self.block_size_bytes``."""
        return should_restore_prefix(
            num_blocks,
            est_read_bw_bytes_per_sec,
            est_recompute_sec,
            block_size_bytes=self._block_size_bytes,
            est_h2d_bw_bytes_per_sec=est_h2d_bw_bytes_per_sec,
            overhead_sec=overhead_sec,
            safety_margin=safety_margin,
        )

    def _record_lookup_hit_locked(self, norm_key: bytes, now: float) -> None:
        self._recent_lookup_hits[norm_key] = now
        self._recent_lookup_hits.move_to_end(norm_key)
        while len(self._recent_lookup_hits) > self._recent_lookup_cap:
            self._recent_lookup_hits.popitem(last=False)

    def pin_prefix(
        self,
        keys: Iterable[bytes | bytearray | memoryview | str],
        *,
        lease_seconds: float | None = None,
    ) -> int:
        """Lease a contiguous resident prefix of ``keys`` and record recoverable prefix count."""
        key_list = [_normalize_key(k) for k in keys]
        prefix_len = self.pool.pin_prefix(key_list, lease_seconds=lease_seconds)
        if prefix_len > 0:
            now = self._clock()
            with self._state_lock:
                self._recoverable_prefix_blocks += prefix_len
                for k in key_list[:prefix_len]:
                    self._record_lookup_hit_locked(k, now)
        return prefix_len

    # -- vLLM SecondaryTierManager async contract --

    def on_new_request(self, req_context: Any) -> Any:
        del req_context
        return RequestOffloadingContext()

    def lookup(self, key: Any, req_context: Any = None) -> Any:
        k = _normalize_key(key)
        with self._state_lock:
            if self._storing_keys.get(k, 0) > 0:
                return LookupResult.RETRY
        is_hit = (
            self.pool.lease_block(k, lease_seconds=self._prefix_lease_seconds)
            if self._prefix_lease_seconds > 0.0
            else self.pool.contains(k)
        )
        if not is_hit:
            return LookupResult.MISS

        now = self._clock()
        with self._state_lock:
            self._recoverable_prefix_blocks += 1
            self._record_lookup_hit_locked(k, now)
            if req_context is not None and hasattr(req_context, "__dict__"):
                prev = int(getattr(req_context, "recoverable_prefix_blocks", 0))
                req_context.recoverable_prefix_blocks = prev + 1
        return LookupResult.HIT

    def _primary_slice(self, chunk_id: int) -> memoryview:
        if self._flat_primary is None:
            raise RuntimeError("OptaneSecondaryTierManager has been shut down")
        start = int(chunk_id) * self._block_size_bytes
        end = start + self._block_size_bytes
        if start < 0 or end > len(self._flat_primary):
            raise IndexError(
                f"Primary KV chunk_id={chunk_id} out of range for view size "
                f"{len(self._flat_primary)} (block_size={self._block_size_bytes})"
            )
        return self._flat_primary[start:end]

    @property
    def deduped_store_blocks(self) -> int:
        """Total store block writes skipped due to single-flight / already-stored deduplication."""
        with self._state_lock:
            return self._deduped_store_blocks

    @property
    def throttled_store_blocks(self) -> int:
        """Total store block writes throttled by ``max_write_bytes_per_sec`` token bucket."""
        with self._state_lock:
            return self._throttled_store_blocks

    @property
    def logical_bytes_written(self) -> int:
        """Total logical KV block payload bytes physically committed to the Optane slot pool."""
        return self.pool.stats().bytes_written

    @property
    def physical_bytes_written(self) -> int:
        """Total 4K-aligned slot bytes written to the Optane backing file."""
        st = self.pool.stats()
        return st.stores * st.slot_stride_bytes

    @property
    def filtered_swa_blocks(self) -> int:
        """Total stale SWA / ephemeral draft KV blocks skipped at admission before disk write."""
        with self._state_lock:
            return self._filtered_swa_blocks

    @property
    def lookup_hit_then_load_miss(self) -> int:
        """Blocks that returned ``LookupResult.HIT`` during lookup/pin then missed on load."""
        with self._state_lock:
            return self._lookup_hit_then_load_miss

    @property
    def recoverable_prefix_blocks(self) -> int:
        """Cumulative recoverable prefix blocks identified by ``lookup()`` and ``pin_prefix()``."""
        with self._state_lock:
            return self._recoverable_prefix_blocks

    def admit_block(
        self,
        key: bytes | bytearray | memoryview | str | None = None,
        *,
        attention_kind: str | None = None,
        is_within_swa_window: bool = True,
        is_checkpoint_anchor: bool = True,
        skip_stale_swa_writes: bool | None = None,
    ) -> bool:
        """Hybrid-attention admission filter (skips out-of-window SWA & ephemeral draft blocks)."""
        del key
        enabled = (
            self._skip_stale_swa_writes
            if skip_stale_swa_writes is None
            else bool(skip_stale_swa_writes)
        )
        if not enabled or attention_kind is None:
            return True
        kind = str(attention_kind).strip().lower()
        if not kind or kind in ("full", "global", "mla"):
            return True
        if kind in ("swa", "sliding_window"):
            return bool(is_within_swa_window)
        if kind in ("draft", "speculative", "candidate"):
            return False
        if kind in ("mamba", "ssm", "linear_attention"):
            return bool(is_checkpoint_anchor)
        return True

    def _acquire_write_bandwidth_tokens(self, nbytes: int) -> None:
        rate = self._max_write_bytes_per_sec
        if rate is None or nbytes <= 0:
            return
        needed = float(nbytes)
        throttled = False
        with self._throttle_cond:
            burst = max(needed, self._write_burst_bytes)
            while True:
                if self._closed:
                    return
                now = self._clock()
                elapsed = max(0.0, now - self._last_token_refill)
                if elapsed > 0.0:
                    self._write_tokens = min(burst, self._write_tokens + elapsed * rate)
                    self._last_token_refill = now
                if self._write_tokens >= needed:
                    self._write_tokens -= needed
                    break
                if not throttled:
                    throttled = True
                    with self._state_lock:
                        self._throttled_store_blocks += 1
                wait_sec = (needed - self._write_tokens) / rate
                # Advance synthetic non-sleeping clocks or wait on condition
                before_wait = now
                self._throttle_cond.wait(timeout=max(0.0005, min(wait_sec, 0.25)))
                after_wait = self._clock()
                if after_wait <= before_wait:
                    # Synthetic static test clock: grant deficit after recording throttle event
                    self._write_tokens = needed

    def _decrement_storing_keys_locked(self, norm_keys: list[bytes]) -> None:
        for k in norm_keys:
            rem = self._storing_keys.get(k, 0) - 1
            if rem <= 0:
                self._storing_keys.pop(k, None)
            else:
                self._storing_keys[k] = rem

    def _store_key_single_flight(self, key: bytes, chunk_id: int) -> bool:
        """Atomically deduplicate concurrent ``store_block`` writes for ``key``."""
        while True:
            with self._state_lock:
                if self.pool.contains(key):
                    self._deduped_store_blocks += 1
                    return False
                inflight_ev = self._writing_keys.get(key)
                if inflight_ev is None:
                    inflight_ev = threading.Event()
                    self._writing_keys[key] = inflight_ev
                    is_leader = True
                else:
                    is_leader = False
            if not is_leader:
                inflight_ev.wait()
                continue
            try:
                if self.pool.contains(key):
                    with self._state_lock:
                        self._deduped_store_blocks += 1
                    return False
                self._acquire_write_bandwidth_tokens(self._block_size_bytes)
                self.pool.store_block(key, self._primary_slice(chunk_id))
                return True
            finally:
                with self._state_lock:
                    if self._writing_keys.get(key) is inflight_ev:
                        self._writing_keys.pop(key, None)
                inflight_ev.set()

    def submit_store(
        self,
        job_metadata: Any,
        *,
        attention_kind: str | None = None,
        is_within_swa_window: bool | Sequence[bool] = True,
        skip_stale_swa_writes: bool | None = None,
        attention_kinds: Sequence[str | None] | None = None,
    ) -> None:
        job_id = int(job_metadata.job_id)
        keys = list(job_metadata.keys)
        norm_keys = [_normalize_key(k) for k in keys]
        chunk_ids = [int(cid) for cid in job_metadata.chunk_ids]
        if len(norm_keys) != len(chunk_ids):
            raise ValueError(
                f"TransferJob {job_id} keys/chunk_ids length mismatch: "
                f"{len(norm_keys)} != {len(chunk_ids)}"
            )

        req_ctx = getattr(job_metadata, "req_context", None)
        resolved_kind = attention_kind
        if resolved_kind is None:
            resolved_kind = getattr(job_metadata, "attention_kind", None)
        if resolved_kind is None and req_ctx is not None:
            resolved_kind = getattr(req_ctx, "attention_kind", None)

        resolved_kinds = attention_kinds
        if resolved_kinds is None:
            resolved_kinds = getattr(job_metadata, "attention_kinds", None)
        if resolved_kinds is None and req_ctx is not None:
            resolved_kinds = getattr(req_ctx, "attention_kinds", None)
        if resolved_kinds is not None and len(resolved_kinds) != len(norm_keys):
            raise ValueError(
                f"TransferJob {job_id} attention_kinds length mismatch: "
                f"{len(resolved_kinds)} != {len(norm_keys)}"
            )

        resolved_swa_win: Any = is_within_swa_window
        if resolved_swa_win is True:
            meta_win = getattr(job_metadata, "is_within_swa_window", None)
            if meta_win is None and req_ctx is not None:
                meta_win = getattr(req_ctx, "is_within_swa_window", None)
            if meta_win is not None:
                resolved_swa_win = meta_win

        if isinstance(resolved_swa_win, Sequence) and not isinstance(
            resolved_swa_win, (str, bytes)
        ):
            if len(resolved_swa_win) != len(norm_keys):
                raise ValueError(
                    f"TransferJob {job_id} is_within_swa_window length mismatch: "
                    f"{len(resolved_swa_win)} != {len(norm_keys)}"
                )
            win_flags = [bool(x) for x in resolved_swa_win]
        else:
            win_flags = [bool(resolved_swa_win)] * len(norm_keys)

        resolved_skip = skip_stale_swa_writes
        if resolved_skip is None:
            resolved_skip = getattr(job_metadata, "skip_stale_swa_writes", None)
        if resolved_skip is None and req_ctx is not None:
            resolved_skip = getattr(req_ctx, "skip_stale_swa_writes", None)

        admitted_keys: list[bytes] = []
        admitted_cids: list[int] = []
        skipped_swa = 0
        for idx, (nk, cid) in enumerate(zip(norm_keys, chunk_ids, strict=True)):
            blk_kind = resolved_kinds[idx] if resolved_kinds is not None else resolved_kind
            if self.admit_block(
                nk,
                attention_kind=blk_kind,
                is_within_swa_window=win_flags[idx],
                skip_stale_swa_writes=resolved_skip,
            ):
                admitted_keys.append(nk)
                admitted_cids.append(cid)
            else:
                skipped_swa += 1

        # Fast-path when 100% of blocks in the job are filtered out at admission:
        # zero disk writes, zero worker queue latency, clean JobResult publication.
        if norm_keys and not admitted_keys:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("OptaneSecondaryTierManager has been shut down")
                if job_id in self._in_flight:
                    raise ValueError(f"Duplicate in-flight TransferJob job_id={job_id}")
                self._filtered_swa_blocks += skipped_swa
                self._finished.put(
                    JobResult(
                        job_id=job_id,
                        success=True,
                        transfer_time=0.0,
                        transfer_bytes=0,
                    )
                )
            return

        published = False

        def _finalize_store(success: bool, elapsed: float, transfer_bytes: int) -> None:
            nonlocal published
            with self._state_lock:
                if published:
                    return
                published = True
                self._decrement_storing_keys_locked(admitted_keys)
                self._finished.put(
                    JobResult(
                        job_id=job_id,
                        success=success,
                        transfer_time=elapsed,
                        transfer_bytes=transfer_bytes,
                    )
                )
                self._in_flight.pop(job_id, None)

        def _run_store() -> None:
            t0 = time.monotonic()
            written_blocks = 0
            success = True
            try:
                for key, cid in zip(admitted_keys, admitted_cids, strict=True):
                    if self._store_key_single_flight(key, cid):
                        written_blocks += 1
            except Exception:
                logger.exception("OptaneSecondaryTierManager store job %s failed", job_id)
                success = False
            finally:
                elapsed = time.monotonic() - t0
                _finalize_store(success, elapsed, written_blocks * self._block_size_bytes)

        _run_store._io_priority = IO_PRIORITY_KV_STORE  # type: ignore[attr-defined]

        def _on_store_done(done_fut: concurrent.futures.Future[None]) -> None:
            if done_fut.cancelled() or done_fut.exception() is not None:
                _finalize_store(False, 0.0, 0)
            elif published:
                with self._state_lock:
                    self._in_flight.pop(job_id, None)

        with self._state_lock:
            if self._closed:
                raise RuntimeError("OptaneSecondaryTierManager has been shut down")
            if job_id in self._in_flight:
                raise ValueError(f"Duplicate in-flight TransferJob job_id={job_id}")
            for k in admitted_keys:
                self._storing_keys[k] += 1
            try:
                fut = self._executor.submit(_run_store)
            except BaseException:
                self._decrement_storing_keys_locked(admitted_keys)
                raise
            self._filtered_swa_blocks += skipped_swa
            self._in_flight[job_id] = fut
            fut.add_done_callback(_on_store_done)

    def submit_load(self, job_metadata: Any) -> None:
        job_id = int(job_metadata.job_id)
        keys = list(job_metadata.keys)
        chunk_ids = [int(cid) for cid in job_metadata.chunk_ids]
        if len(keys) != len(chunk_ids):
            raise ValueError(
                f"TransferJob {job_id} keys/chunk_ids length mismatch: "
                f"{len(keys)} != {len(chunk_ids)}"
            )

        published = False

        def _finalize_load(
            all_ok: bool,
            succeeded: list[Any],
            elapsed: float,
        ) -> None:
            nonlocal published
            with self._state_lock:
                if published:
                    return
                published = True
                self._finished.put(
                    JobResult(
                        job_id=job_id,
                        success=all_ok,
                        successful_keys=(None if all_ok else tuple(succeeded) or None),
                        transfer_time=elapsed,
                        transfer_bytes=len(succeeded) * self._block_size_bytes,
                    )
                )
                self._in_flight.pop(job_id, None)

        def _run_load() -> None:
            t0 = time.monotonic()
            succeeded: list[Any] = []
            all_ok = True
            try:
                if keys:
                    dsts = [self._primary_slice(cid) for cid in chunk_ids]
                    hit_flags = self.pool.load_blocks(
                        keys,
                        dsts,
                        stop_on_miss=True,
                        max_merge_bytes=self._max_merge_read_bytes,
                        executor=self._executor,
                        max_workers=self._n_io_workers,
                    )
                    with self._state_lock:
                        for orig_key, hit in zip(keys, hit_flags, strict=True):
                            nk = _normalize_key(orig_key)
                            if hit:
                                succeeded.append(orig_key)
                                self._recent_lookup_hits.pop(nk, None)
                            else:
                                all_ok = False
                                if self._recent_lookup_hits.pop(nk, None) is not None:
                                    self._lookup_hit_then_load_miss += 1
                                break
            except Exception:
                logger.exception("OptaneSecondaryTierManager load job %s failed", job_id)
                all_ok = False
            finally:
                elapsed = time.monotonic() - t0
                _finalize_load(all_ok, succeeded, elapsed)

        _run_load._io_priority = IO_PRIORITY_KV_LOAD  # type: ignore[attr-defined]

        def _on_load_done(done_fut: concurrent.futures.Future[None]) -> None:
            if done_fut.cancelled() or done_fut.exception() is not None:
                _finalize_load(False, [], 0.0)
            elif published:
                with self._state_lock:
                    self._in_flight.pop(job_id, None)

        with self._state_lock:
            if self._closed:
                raise RuntimeError("OptaneSecondaryTierManager has been shut down")
            if job_id in self._in_flight:
                raise ValueError(f"Duplicate in-flight TransferJob job_id={job_id}")
            fut = self._executor.submit(_run_load)
            self._in_flight[job_id] = fut
            fut.add_done_callback(_on_load_done)

    def get_finished_jobs(self) -> Iterable[Any]:
        results: list[Any] = []
        while True:
            try:
                results.append(self._finished.get_nowait())
            except queue.Empty:
                break
        return results

    def has_pending_work(self) -> bool:
        with self._state_lock:
            return bool(self._in_flight) or not self._finished.empty()

    def drain_jobs(self) -> None:
        while True:
            with self._state_lock:
                pending = [fut for fut in self._in_flight.values() if not fut.done()]
                if not pending:
                    for jid, fut in list(self._in_flight.items()):
                        if fut.done():
                            self._in_flight.pop(jid, None)
                    if not self._in_flight:
                        return
                    pending = list(self._in_flight.values())
            concurrent.futures.wait(pending)

    def shutdown(self) -> None:
        with self._state_lock:
            self._closed = True
        with self._throttle_cond:
            self._throttle_cond.notify_all()
        self.drain_jobs()
        self._executor.shutdown(wait=True)
        self.pool.close()
        if self._flat_primary is not None:
            try:
                self._flat_primary.release()
            except Exception:
                pass
            self._flat_primary = None


__all__ = [
    "DEFAULT_PCIE_H2D_BW_BYTES_PER_SEC",
    "DEFAULT_RESTORE_BLOCK_BYTES",
    "IO_PRIORITY_ENGRAM_DECODE",
    "IO_PRIORITY_KV_LOAD",
    "IO_PRIORITY_KV_STORE",
    "IO_PRIORITY_KV_STORE_LOW",
    "IO_PRIORITY_PREFETCH",
    "JobResult",
    "LookupResult",
    "OptaneKVPoolStats",
    "OptaneKVSlotPool",
    "OptaneSecondaryTierManager",
    "RequestOffloadingContext",
    "TransferJob",
    "should_restore_prefix",
]
