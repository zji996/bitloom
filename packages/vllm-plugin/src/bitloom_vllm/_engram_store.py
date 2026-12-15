"""TieredEngramStore: Tier-0 RAM hot-row cache + Tier-1 Optane/DAX cold backing.

Internal module split out of :mod:`bitloom_vllm.engram_tier` to keep every
file compact and modular. Public and backward-compatible imports are
re-exported from :mod:`bitloom_vllm.engram_tier`.
"""

from __future__ import annotations

import concurrent.futures
import logging
import mmap
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._engram_config import (
    _BF16_DTYPE_NAMES,
    _GIB,
    DEFAULT_HOT_SLOT_METADATA_BYTES,
    OPTANE_PATH_ENV,
    EngramTierPolicy,
)
from ._engram_storage import (
    BitmapBF16Row,
    HotRowCacheStats,
    OptaneMappedTable,
    PlaneSpec,
    ZipfianHotRowCache,
    _best_effort_thp_buffer,
    compress_bf16_row,
    decompress_bf16_row,
)

logger = logging.getLogger("bitloom_vllm.engram_tier")

# ---------------------------------------------------------------------------
# TieredEngramStore: Tier 0 RAM (ZipfianHotRowCache / THP) + Tier 1 Optane
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefetchHandle:
    """In-flight async prefetch token returned by :meth:`TieredEngramStore.start_prefetch`."""

    future: concurrent.futures.Future[dict[str, np.ndarray]]
    num_rows: int
    token_shape: tuple[int, ...] | None
    plane_names: tuple[str, ...]


@dataclass(frozen=True)
class TieredEngramStats:
    """Observable counters and separated logical/physical footprint of :class:`TieredEngramStore`.

    Capacity accounting fields:
    - ``table_total_bytes``: Logical uncompressed table size (``num_rows * row_total_bytes``).
    - ``logical_cold_bytes``: Logical table bytes exceeding Tier-0 hot-row cache capacity
      (``0`` in ``ram_resident`` mode).
    - ``backing_file_bytes``: Physical pre-allocated Optane/DAX file size (4K-page-aligned full
      table when ``mode == "ram_optane"``, ``0`` when ``mode == "ram_resident"``).
    - ``slot_metadata_bytes``: Calibrated per-slot Python/S3-FIFO metadata budget.
    - ``estimated_metadata_bytes``: Estimated live Python/S3-FIFO metadata RAM bytes.
    - ``estimated_hot_ram_bytes``: Total estimated host RAM footprint (table or pre-allocated
      slot pools + compressed BF16 payloads + S3-FIFO metadata).
    """

    mode: str  # "ram_resident" or "ram_optane"
    num_rows: int
    row_total_bytes: int
    table_total_bytes: int
    ram_budget_bytes: int | None
    optane_media_class: str | None
    use_bitmap_bf16: bool
    bitmap_bf16_plane: str | None
    hot_cache: HotRowCacheStats
    tier1_fetches: int
    tier1_rows_read: int
    prefetch_calls: int
    compressed_cache_bytes: int
    uncompressed_cache_bytes: int
    num_engram_layers: int = 1
    total_ram_budget_bytes: int | None = None
    backing_file_bytes: int = 0
    logical_cold_bytes: int = 0
    slot_metadata_bytes: int = DEFAULT_HOT_SLOT_METADATA_BYTES
    estimated_metadata_bytes: int = 0
    estimated_hot_ram_bytes: int = 0


class TieredEngramStore:
    """Unified RAM -> Optane tiered Engram / PLE embedding store.

    Supports both:
    - **Qwen4 / Qwen4Exp** (``ple_layer_ids``, single-plane BF16/FP8 or dual-plane
      NVFP4 ``weight`` + ``weight_scale``)
    - **DeepSeek-V4.1** (``engram_layer_ids``, dual-plane FP8 ``weight`` + UE8M0
      ``weight_scale_inv``)
    """

    def __init__(
        self,
        *,
        table_id: str,
        num_rows: int,
        planes: Sequence[PlaneSpec],
        policy: EngramTierPolicy | None = None,
        ram_budget_bytes: int | None = None,
        num_engram_layers: int | None = None,
        hot_slot_metadata_bytes: int | None = None,
        optane_dir: str | os.PathLike[str] | None = None,
        allow_ssd: bool | None = None,
        use_bitmap_bf16: bool | None = None,
        bitmap_bf16_plane: str = "weight",
        use_thp: bool | None = None,
        prefetch_workers: int | None = None,
        force_tiered: bool = False,
        sys_block_root: str | os.PathLike[str] = "/sys/block",
        proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    ) -> None:
        if num_rows <= 0:
            raise ValueError(f"num_rows must be > 0, got {num_rows}")
        if not planes:
            raise ValueError("planes must be non-empty")

        resolved_policy = policy or EngramTierPolicy(enabled=True)
        self.table_id = table_id
        self.num_rows = int(num_rows)
        self.planes: dict[str, PlaneSpec] = {p.name: p for p in planes}
        self.row_total_bytes = sum(p.row_bytes for p in planes)
        self.table_total_bytes = self.num_rows * self.row_total_bytes

        resolved_layers = (
            resolved_policy.num_engram_layers
            if num_engram_layers is None
            else int(num_engram_layers)
        )
        if resolved_layers <= 0:
            raise ValueError(f"num_engram_layers must be >= 1, got {resolved_layers}")
        self.num_engram_layers = resolved_layers

        resolved_slot_meta = (
            resolved_policy.hot_slot_metadata_bytes
            if hot_slot_metadata_bytes is None
            else int(hot_slot_metadata_bytes)
        )
        if resolved_slot_meta < 0:
            raise ValueError(f"hot_slot_metadata_bytes must be >= 0, got {resolved_slot_meta}")
        self.hot_slot_metadata_bytes = resolved_slot_meta

        raw_budget = (
            resolved_policy.ram_budget_bytes if ram_budget_bytes is None else int(ram_budget_bytes)
        )
        self.total_ram_budget_bytes = raw_budget
        self.ram_budget_bytes = (
            None if raw_budget is None else max(0, raw_budget // self.num_engram_layers)
        )
        self.allow_ssd = resolved_policy.allow_ssd if allow_ssd is None else bool(allow_ssd)
        self.use_bitmap_bf16 = (
            resolved_policy.use_bitmap_bf16 if use_bitmap_bf16 is None else bool(use_bitmap_bf16)
        )
        self.bitmap_bf16_plane: str | None = None
        if self.use_bitmap_bf16 and bitmap_bf16_plane in self.planes:
            candidate = self.planes[bitmap_bf16_plane]
            if candidate.dtype_name.lower() in _BF16_DTYPE_NAMES and candidate.row_bytes % 2 == 0:
                self.bitmap_bf16_plane = bitmap_bf16_plane
            else:
                logger.warning(
                    "Disabling bitmap_bf16 on plane %r (dtype=%s, row_bytes=%d): "
                    "only even-byte bfloat16 planes are supported.",
                    bitmap_bf16_plane,
                    candidate.dtype_name,
                    candidate.row_bytes,
                )
        self.use_thp = resolved_policy.use_thp if use_thp is None else bool(use_thp)
        workers = (
            resolved_policy.prefetch_workers if prefetch_workers is None else int(prefetch_workers)
        )
        if workers <= 0:
            raise ValueError(f"prefetch_workers must be > 0, got {workers}")

        resolved_optane_dir = optane_dir if optane_dir is not None else resolved_policy.optane_path
        needs_tier1 = force_tiered or (
            self.ram_budget_bytes is not None and self.table_total_bytes > self.ram_budget_bytes
        )
        if resolved_policy.tiers == ("optane",):
            needs_tier1 = True

        self._ram_mmaps: list[mmap.mmap] = []
        self._ram_planes: dict[str, np.ndarray] = {}
        self._optane_table: OptaneMappedTable | None = None
        self._slot_pools: dict[str, np.ndarray] = {}
        self._compressed_slots: list[BitmapBF16Row | None] = []
        self._slot_comp_bytes: list[int] = []
        self._slot_raw_bytes: list[int] = []
        self._free_hot_slots: list[int] = []
        self._hot_lock = threading.Lock()
        self._handle_lock = threading.Lock()

        try:
            if needs_tier1:
                if not resolved_policy.uses_optane or not resolved_optane_dir:
                    raise RuntimeError(
                        f"Engram table {table_id!r} requires "
                        f"{self.table_total_bytes / _GIB:.2f} GiB, "
                        f"exceeding per-table RAM budget "
                        f"({(self.ram_budget_bytes or 0) / _GIB:.2f} GiB), "
                        f"but no Optane/DAX tier path is configured. "
                        f"Set {OPTANE_PATH_ENV}=<OPTANE_MOUNT>."
                    )
                self.mode = "ram_optane"
                self._optane_table = OptaneMappedTable(
                    resolved_optane_dir,
                    table_id=table_id,
                    num_rows=num_rows,
                    planes=planes,
                    allow_ssd=self.allow_ssd,
                    sys_block_root=sys_block_root,
                    proc_mounts=proc_mounts,
                    create=True,
                )
                if resolved_policy.tiers == ("optane",):
                    hot_rows = 0
                elif self.ram_budget_bytes is not None:
                    # Account for bitmap_bf16 ~24.4% savings on BF16 planes PLUS per-slot
                    # S3-FIFO metadata overhead so hot cache RAM stays strictly within budget.
                    eff_row_bytes = self.row_total_bytes
                    if self.bitmap_bf16_plane is not None:
                        bf16_bytes = self.planes[self.bitmap_bf16_plane].row_bytes
                        eff_row_bytes = max(1, eff_row_bytes - int(bf16_bytes * 0.24))
                    eff_slot_bytes = eff_row_bytes + self.hot_slot_metadata_bytes
                    hot_rows = min(self.num_rows, max(0, self.ram_budget_bytes // eff_slot_bytes))
                else:
                    hot_rows = min(self.num_rows, max(1, self.num_rows // 5))
                self._hot_cache = ZipfianHotRowCache(hot_rows)
                if hot_rows > 0:
                    for spec in planes:
                        if spec.name != self.bitmap_bf16_plane:
                            self._slot_pools[spec.name] = np.empty(
                                (hot_rows, spec.row_bytes), dtype=np.uint8
                            )
                    if self.bitmap_bf16_plane is not None:
                        self._compressed_slots = [None] * hot_rows
                    self._slot_comp_bytes = [0] * hot_rows
                    self._slot_raw_bytes = [0] * hot_rows
                    self._free_hot_slots = list(range(hot_rows - 1, -1, -1))
            else:
                self.mode = "ram_resident"
                self._hot_cache = ZipfianHotRowCache(0)
                for spec in planes:
                    nbytes = self.num_rows * spec.row_bytes
                    if self.use_thp:
                        mm, flat = _best_effort_thp_buffer(nbytes)
                        if mm is not None:
                            self._ram_mmaps.append(mm)
                    else:
                        flat = np.zeros(nbytes, dtype=np.uint8)
                    self._ram_planes[spec.name] = flat.reshape(self.num_rows, spec.row_bytes)

            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix=f"bitloom_engram_{table_id[:16]}",
            )
        except BaseException:
            if self._optane_table is not None:
                self._optane_table.close()
                self._optane_table = None
            self._ram_planes.clear()
            for mm in self._ram_mmaps:
                mm.close()
            self._ram_mmaps.clear()
            raise

        self._stat_lock = threading.Lock()
        self._tier1_fetches = 0
        self._tier1_rows_read = 0
        self._prefetch_calls = 0
        self._compressed_cache_bytes = 0
        self._uncompressed_cache_bytes = 0
        self._latest_handle: PrefetchHandle | None = None

    @classmethod
    def for_qwen4_ple(
        cls,
        *,
        table_id: str,
        num_rows: int,
        weight_row_bytes: int,
        weight_scale_row_bytes: int | None = None,
        weight_dtype_name: str = "bfloat16",
        **kwargs: Any,
    ) -> TieredEngramStore:
        """Factory for Qwen4 / Qwen4Exp PLE tables (single-plane or NVFP4 dual-plane)."""
        planes = [PlaneSpec("weight", weight_row_bytes, weight_dtype_name)]
        if weight_scale_row_bytes is not None and weight_scale_row_bytes > 0:
            planes.append(PlaneSpec("weight_scale", weight_scale_row_bytes, "uint8"))
        return cls(table_id=table_id, num_rows=num_rows, planes=planes, **kwargs)

    @classmethod
    def for_deepseek_engram(
        cls,
        *,
        table_id: str,
        num_rows: int,
        dim: int,
        block_size: int = 32,
        **kwargs: Any,
    ) -> TieredEngramStore:
        """Factory for DeepSeek-V4.1 Engram tables (FP8 weight + UE8M0 scale_inv)."""
        if dim <= 0 or block_size <= 0 or dim % block_size != 0:
            raise ValueError(
                f"dim ({dim}) must be positive and divisible by block_size ({block_size})"
            )
        planes = [
            PlaneSpec("weight", dim, "float8_e4m3fn"),
            PlaneSpec("weight_scale_inv", dim // block_size, "uint8"),
        ]
        return cls(table_id=table_id, num_rows=num_rows, planes=planes, **kwargs)

    def _reset_hot_slots_locked(self) -> None:
        cap = self._hot_cache.capacity
        self._hot_cache.clear()
        if cap > 0:
            self._free_hot_slots = list(range(cap - 1, -1, -1))
            if self.bitmap_bf16_plane is not None:
                self._compressed_slots = [None] * cap
            self._slot_comp_bytes = [0] * cap
            self._slot_raw_bytes = [0] * cap
        with self._stat_lock:
            self._compressed_cache_bytes = 0
            self._uncompressed_cache_bytes = 0

    def write_rows(
        self,
        plane_name: str,
        start_row: int,
        data: np.ndarray | bytes | bytearray | memoryview,
    ) -> None:
        """Populate contiguous rows into the store (RAM or Tier-1 Optane backing file)."""
        spec = self.planes[plane_name]
        if isinstance(data, np.ndarray):
            raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        else:
            raw = np.frombuffer(data, dtype=np.uint8)
        if raw.size % spec.row_bytes != 0:
            raise ValueError(
                f"Plane {plane_name!r} payload {raw.size} is not divisible by "
                f"row_bytes={spec.row_bytes}"
            )
        count = raw.size // spec.row_bytes
        if start_row < 0 or start_row + count > self.num_rows:
            raise IndexError(f"Row range [{start_row}, {start_row + count}) out of bounds")
        if self._optane_table is not None:
            self._optane_table.write_rows(plane_name, start_row, raw)
            if self._hot_cache.capacity > 0:
                with self._hot_lock:
                    if len(self._hot_cache) > 0:
                        self._reset_hot_slots_locked()
        else:
            self._ram_planes[plane_name][start_row : start_row + count] = raw.reshape(
                count, spec.row_bytes
            )

    def finalize_writes(self) -> None:
        """Seal bulk checkpoint writes and enable read-only mmap on Tier 1."""
        if self._optane_table is not None:
            self._optane_table.finalize_writes()

    def fetch_rows(
        self,
        row_ids: Sequence[int] | np.ndarray,
        plane_names: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Synchronously gather multi-plane rows for ``row_ids`` (deduped + cached)."""
        idx = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        selected = tuple(plane_names) if plane_names is not None else tuple(self.planes)
        if idx.size == 0:
            return {
                name: np.empty((0, self.planes[name].row_bytes), dtype=np.uint8)
                for name in selected
            }
        if int(idx.min()) < 0 or int(idx.max()) >= self.num_rows:
            raise IndexError(f"Row id out of range [0, {self.num_rows})")

        if self._optane_table is None:
            return {name: np.ascontiguousarray(self._ram_planes[name][idx]) for name in selected}

        unique_ids, inverse = np.unique(idx, return_inverse=True)
        unique_list = unique_ids.tolist()
        unique_out: dict[str, np.ndarray] = {
            name: np.empty((len(unique_list), self.planes[name].row_bytes), dtype=np.uint8)
            for name in selected
        }

        bf16_plane = self.bitmap_bf16_plane
        compressed_hits: list[tuple[int, BitmapBF16Row]] = []
        miss_ids: list[int] = []
        miss_out_positions: list[int] = []

        if self._hot_cache.capacity > 0:
            with self._hot_lock:
                slot_hits, miss_ids = self._hot_cache.get_many(unique_list)
                if slot_hits:
                    hit_out_pos: list[int] = []
                    hit_slot_idx: list[int] = []
                    for out_pos, rid in enumerate(unique_list):
                        sidx = slot_hits.get(rid)
                        if sidx is not None:
                            hit_out_pos.append(out_pos)
                            hit_slot_idx.append(sidx)
                        else:
                            miss_out_positions.append(out_pos)
                    pos_arr = np.asarray(hit_out_pos, dtype=np.intp)
                    slot_arr = np.asarray(hit_slot_idx, dtype=np.intp)
                    for name in selected:
                        if name == bf16_plane:
                            for opos, sidx in zip(hit_out_pos, hit_slot_idx, strict=True):
                                comp_row = self._compressed_slots[sidx]
                                assert comp_row is not None
                                compressed_hits.append((opos, comp_row))
                        else:
                            unique_out[name][pos_arr] = self._slot_pools[name][slot_arr]
                else:
                    miss_out_positions = list(range(len(unique_list)))
        else:
            miss_ids = unique_list
            miss_out_positions = list(range(len(unique_list)))

        # Decompress immutable BitmapBF16Row hits outside the hot-cache lock.
        if compressed_hits and bf16_plane is not None:
            bf16_out = unique_out[bf16_plane]
            for opos, comp_row in compressed_hits:
                bf16_out[opos] = decompress_bf16_row(comp_row)

        if miss_ids:
            all_planes = tuple(self.planes)
            miss_arr = np.asarray(miss_ids, dtype=np.int64)
            fetched_misses = self._optane_table.read_rows(
                miss_arr,
                all_planes,
                already_unique=True,
            )
            with self._stat_lock:
                self._tier1_fetches += 1
                self._tier1_rows_read += len(miss_ids)

            miss_pos_arr = np.asarray(miss_out_positions, dtype=np.intp)
            for name in selected:
                unique_out[name][miss_pos_arr] = fetched_misses[name]

            if self._hot_cache.capacity > 0:
                compressed_misses: list[BitmapBF16Row] | None = None
                if bf16_plane is not None:
                    bf16_rows = fetched_misses[bf16_plane]
                    compressed_misses = [
                        compress_bf16_row(bf16_rows[pos]) for pos in range(len(miss_ids))
                    ]
                delta_comp = 0
                delta_raw = 0
                fixed_planes = [p for p in all_planes if p != bf16_plane]
                fixed_bytes = sum(self.planes[p].row_bytes for p in fixed_planes)
                with self._hot_lock:
                    for pos, rid in enumerate(miss_ids):
                        if self._hot_cache.peek(rid) is not None:
                            continue
                        if self._free_hot_slots:
                            slot_idx = self._free_hot_slots.pop()
                        else:
                            evicted = self._hot_cache.evict_one()
                            if evicted is None:
                                break
                            _evicted_rid, slot_idx = evicted
                            delta_comp -= self._slot_comp_bytes[slot_idx]
                            delta_raw -= self._slot_raw_bytes[slot_idx]
                            if bf16_plane is not None:
                                self._compressed_slots[slot_idx] = None
                        for p in fixed_planes:
                            self._slot_pools[p][slot_idx] = fetched_misses[p][pos]
                        if bf16_plane is not None and compressed_misses is not None:
                            comp_obj = compressed_misses[pos]
                            self._compressed_slots[slot_idx] = comp_obj
                            comp_sz = fixed_bytes + comp_obj.nbytes
                        else:
                            comp_sz = fixed_bytes
                        self._slot_comp_bytes[slot_idx] = comp_sz
                        self._slot_raw_bytes[slot_idx] = self.row_total_bytes
                        delta_comp += comp_sz
                        delta_raw += self.row_total_bytes
                        self._hot_cache.put(rid, slot_idx)
                if delta_comp != 0 or delta_raw != 0:
                    with self._stat_lock:
                        self._compressed_cache_bytes = max(
                            0, self._compressed_cache_bytes + delta_comp
                        )
                        self._uncompressed_cache_bytes = max(
                            0, self._uncompressed_cache_bytes + delta_raw
                        )

        return {name: np.ascontiguousarray(unique_out[name][inverse]) for name in selected}

    def start_prefetch(
        self,
        row_ids: Sequence[int] | np.ndarray,
        *,
        plane_names: Sequence[str] | None = None,
    ) -> PrefetchHandle:
        """Launch asynchronous Tier-0/Tier-1 gather on background thread pool."""
        arr = np.asarray(row_ids, dtype=np.int64)
        token_shape = tuple(arr.shape)
        flat = np.array(arr.reshape(-1), copy=True)
        selected = tuple(plane_names) if plane_names is not None else tuple(self.planes)
        with self._stat_lock:
            self._prefetch_calls += 1
        fut = self._executor.submit(self.fetch_rows, flat, selected)
        handle = PrefetchHandle(
            future=fut,
            num_rows=int(flat.size),
            token_shape=token_shape,
            plane_names=selected,
        )
        with self._handle_lock:
            self._latest_handle = handle
        return handle

    def finalize_prefetch(
        self,
        handle: PrefetchHandle | None = None,
        *,
        reshape_to_input: bool = False,
    ) -> dict[str, np.ndarray]:
        """Wait for an in-flight prefetch and return gathered multi-plane arrays."""
        with self._handle_lock:
            active = self._latest_handle if handle is None else handle
            if active is None:
                raise RuntimeError("finalize_prefetch() called without an active start_prefetch()")
            if handle is None or active is self._latest_handle:
                self._latest_handle = None
        try:
            result = active.future.result()
        finally:
            with self._handle_lock:
                if self._latest_handle is active:
                    self._latest_handle = None
        if reshape_to_input and active.token_shape is not None:
            return {
                name: arr.reshape(*active.token_shape, self.planes[name].row_bytes)
                for name, arr in result.items()
            }
        return result

    def stats(self) -> TieredEngramStats:
        with self._stat_lock:
            t1_fetches = self._tier1_fetches
            t1_rows = self._tier1_rows_read
            pf_calls = self._prefetch_calls
            comp_bytes = self._compressed_cache_bytes
            raw_bytes = self._uncompressed_cache_bytes
        hot_stats = self._hot_cache.stats()
        backing_bytes = self._optane_table.total_bytes if self._optane_table is not None else 0
        if self.mode == "ram_resident":
            logical_cold = 0
            est_meta = 0
            est_hot_ram = self.table_total_bytes
        else:
            logical_cold = max(0, (self.num_rows - hot_stats.capacity) * self.row_total_bytes)
            est_meta = hot_stats.size * self.hot_slot_metadata_bytes
            slot_pool_bytes = sum(int(arr.nbytes) for arr in self._slot_pools.values())
            fixed_bytes = sum(
                spec.row_bytes
                for name, spec in self.planes.items()
                if name != self.bitmap_bf16_plane
            )
            bf16_comp_payload = (
                max(0, comp_bytes - hot_stats.size * fixed_bytes)
                if self.bitmap_bf16_plane is not None
                else 0
            )
            est_hot_ram = slot_pool_bytes + bf16_comp_payload + est_meta
        return TieredEngramStats(
            mode=self.mode,
            num_rows=self.num_rows,
            row_total_bytes=self.row_total_bytes,
            table_total_bytes=self.table_total_bytes,
            ram_budget_bytes=self.ram_budget_bytes,
            optane_media_class=(
                self._optane_table.classification.media_class.value
                if self._optane_table is not None
                else None
            ),
            use_bitmap_bf16=self.use_bitmap_bf16,
            bitmap_bf16_plane=self.bitmap_bf16_plane,
            hot_cache=hot_stats,
            tier1_fetches=t1_fetches,
            tier1_rows_read=t1_rows,
            prefetch_calls=pf_calls,
            compressed_cache_bytes=comp_bytes,
            uncompressed_cache_bytes=raw_bytes,
            num_engram_layers=self.num_engram_layers,
            total_ram_budget_bytes=self.total_ram_budget_bytes,
            backing_file_bytes=backing_bytes,
            logical_cold_bytes=logical_cold,
            slot_metadata_bytes=self.hot_slot_metadata_bytes,
            estimated_metadata_bytes=est_meta,
            estimated_hot_ram_bytes=est_hot_ram,
        )

    def close(self) -> None:
        with self._handle_lock:
            self._latest_handle = None
        self._executor.shutdown(wait=True)
        if self._optane_table is not None:
            self._optane_table.close()
        self._slot_pools.clear()
        self._compressed_slots.clear()
        self._ram_planes.clear()
        for mm in self._ram_mmaps:
            mm.close()
        self._ram_mmaps.clear()

    def __enter__(self) -> TieredEngramStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
