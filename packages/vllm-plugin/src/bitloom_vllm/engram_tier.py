"""RAM -> Intel Optane/DAX tiered offload engine for N-gram / Engram tables.

Keeps heavy tiering, hardware media guardrails, Zipfian hot-row caching,
0-ULP ``bitmap_bf16`` compression, and asynchronous prefetch overlap inside
``bitloom`` so the thin ``vllm-bitloom`` fork only carries minimal hooks.

Design invariants:
- Default target hierarchy is ``RAM -> Intel Optane / DAX NVM``.
- Ordinary NAND NVMe/SATA SSDs (e.g. SKHynix, Samsung, WD, Crucial) and
  HDD / network filesystems (NFS, CIFS, etc.) are **fail-closed rejected**
  by default to prevent 4K random-read tail-latency collapse and write wear.
  Degrading to SSD requires an explicit opt-in via
  ``VLLM_BITLOOM_ENGRAM_ALLOW_SSD=1`` (or ``allow_ssd=True``) and emits a
  ``WARNING``.
- Pure-Python + NumPy at import time (zero top-level ``torch`` or ``vllm``
  imports) so fast CPU unit tests and Open-Core exports remain lightweight.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._engram_config import (
    _BF16_DTYPE_NAMES as _BF16_DTYPE_NAMES,
)
from ._engram_config import (
    _DAX_MOUNT_OPTIONS as _DAX_MOUNT_OPTIONS,
)
from ._engram_config import (
    _DISABLED_VALUES as _DISABLED_VALUES,
)
from ._engram_config import (
    _FALLOCATE_FALLBACK_ERRNOS as _FALLOCATE_FALLBACK_ERRNOS,
)
from ._engram_config import (
    _GIB as _GIB,
)
from ._engram_config import (
    _HOT_SLOT_METADATA_BYTES as _HOT_SLOT_METADATA_BYTES,
)
from ._engram_config import (
    _LOOP_PART_RE as _LOOP_PART_RE,
)
from ._engram_config import (
    _MADV_HUGEPAGE as _MADV_HUGEPAGE,
)
from ._engram_config import (
    _MADV_WILLNEED as _MADV_WILLNEED,
)
from ._engram_config import (
    _MD_PMEM_PART_RE as _MD_PMEM_PART_RE,
)
from ._engram_config import (
    _MMC_PART_RE as _MMC_PART_RE,
)
from ._engram_config import (
    _NET_FS_TYPES as _NET_FS_TYPES,
)
from ._engram_config import (
    _NVME_PART_RE as _NVME_PART_RE,
)
from ._engram_config import (
    _OPTANE_SHORT_SERIES_RE as _OPTANE_SHORT_SERIES_RE,
)
from ._engram_config import (
    _OPTANE_UNAMBIGUOUS_KEYWORDS as _OPTANE_UNAMBIGUOUS_KEYWORDS,
)
from ._engram_config import (
    _PAGE_ALIGN as _PAGE_ALIGN,
)
from ._engram_config import (
    _RAM_FS_TYPES as _RAM_FS_TYPES,
)
from ._engram_config import (
    _SORT_DISABLED_VALUES as _SORT_DISABLED_VALUES,
)
from ._engram_config import (
    _STD_PART_RE as _STD_PART_RE,
)
from ._engram_config import (
    _TRUE_VALUES as _TRUE_VALUES,
)
from ._engram_config import (
    _VALID_TIERS as _VALID_TIERS,
)
from ._engram_config import (
    DEFAULT_HOT_SLOT_METADATA_BYTES,
    DEFAULT_NUM_PREFETCH_SLOTS,
    DEFAULT_OPTANE_MOUNT,
    ENGRAM_ALLOW_SSD_ENV,
    ENGRAM_BITMAP_BF16_ENV,
    ENGRAM_NUM_LAYERS_ENV,
    ENGRAM_PREFETCH_SLOTS_ENV,
    ENGRAM_RAM_BUDGET_ENV,
    ENGRAM_SLOT_METADATA_BYTES_ENV,
    ENGRAM_SORT_THRESHOLD_ENV,
    ENGRAM_TIER_ENV,
    ENGRAM_USE_THP_ENV,
    MAX_NUM_PREFETCH_SLOTS,
    MIN_NUM_PREFETCH_SLOTS,
    OPTANE_MODEL_KEYWORDS,
    OPTANE_PATH_ENV,
    EngramTierPolicy,
    StorageClassification,
    StorageMediaClass,
    UnsupportedStorageMediaError,
    classify_storage_path,
    is_engram_tier_enabled,
    parse_sort_threshold_override,
    validate_optane_storage_path,
)
from ._engram_config import (
    _base_block_device_name as _base_block_device_name,
)
from ._engram_config import (
    _inspect_block_device as _inspect_block_device,
)
from ._engram_config import (
    _is_optane_model as _is_optane_model,
)
from ._engram_config import (
    _parse_bool_env as _parse_bool_env,
)
from ._engram_config import (
    _read_sysfs_text as _read_sysfs_text,
)
from ._engram_config import (
    _resolve_sysfs_block_devices as _resolve_sysfs_block_devices,
)
from ._engram_config import (
    _unescape_mount_field as _unescape_mount_field,
)
from ._engram_ple import (
    PLEPrefetchOverlapStats,
    PLESlotState,
    _assert_not_capturing_full_cudagraph,
    _cuda_stream_scope,
    _make_cuda_copy_stream,
    _make_cuda_event,
    _stream_wait_event,
    _validate_num_prefetch_slots,
    maybe_create_qwen4_ple_embedding,
)
from ._engram_ple import (
    _get_eager_break_decorator as _get_eager_break_decorator,
)
from ._engram_ple import (
    _PLERingSlot as _PLERingSlot,
)
from ._engram_ple import (
    _shares_tensor_storage as _shares_tensor_storage,
)
from ._engram_storage import (
    BitmapBF16Row,
    HotRowCacheStats,
    OptaneMappedTable,
    PlaneSpec,
    ZipfianHotRowCache,
    compress_bf16_row,
    decompress_bf16_row,
)
from ._engram_storage import (
    _align_up as _align_up,
)
from ._engram_storage import (
    _best_effort_thp_buffer as _best_effort_thp_buffer,
)
from ._engram_storage import (
    _madvise_willneed as _madvise_willneed,
)
from ._engram_storage import (
    _S3Entry as _S3Entry,
)
from ._engram_storage import (
    _try_madvise_collapse as _try_madvise_collapse,
)
from ._engram_store import (
    PrefetchHandle,
    TieredEngramStats,
    TieredEngramStore,
)

logger = logging.getLogger(__name__)

_DS_ENGRAM_INSTANCE_LOCK = threading.Lock()
_DS_ENGRAM_INSTANCE_COUNTER = itertools.count()


@dataclass
class _DeepSeekRingSlot:
    """Per-slot pinned CPU staging and event lifecycle state for DeepSeek Engram ring."""

    slot_index: int
    ids_d2h_event: Any = None
    h2d_done_event: Any = None
    gpu_consume_done_event: Any = None
    host_ids_buf: Any = None
    host_out_buf: Any = None
    state: PLESlotState = PLESlotState.FREE
    generation: int = 0
    epoch: int = 0
    num_tokens: int = 0
    valid_cols: int = 0
    cpu_known: bool = False
    auto_retire: bool = False
    pending_h2d_dma: bool = False
    pending_gpu_consume: bool = False
    target_out: Any = None
    future: concurrent.futures.Future[None] | None = None
    ts_token_ready_ns: int = 0
    ts_ids_d2h_done_ns: int = 0
    ts_cpu_gather_begin_ns: int = 0
    ts_cpu_gather_done_ns: int = 0
    ts_h2d_submit_ns: int = 0
    ts_data_ready_ns: int = 0


class DeepSeekTieredEngramBackend:
    """Thin adapter wiring DeepSeek-V4.1 ``ParallelEngramEmbedding`` to ``TieredEngramStore``."""

    def __init__(
        self,
        *,
        table_id: str,
        num_rows: int,
        dim: int,
        block_size: int,
        vocab_start_idx: int,
        head_start: int,
        part_n_hash_cols: int,
        policy: EngramTierPolicy,
        num_prefetch_slots: int | None = None,
        sys_block_root: str | os.PathLike[str] = "/sys/block",
        proc_mounts: str | os.PathLike[str] = "/proc/mounts",
    ) -> None:
        self.table_id = table_id
        self.vocab_start_idx = int(vocab_start_idx)
        self.head_start = int(head_start)
        self.part_n_hash_cols = int(part_n_hash_cols)
        self.dim = int(dim)
        self.block_size = int(block_size)
        self.scale_dim = self.dim // self.block_size
        self._num_prefetch_slots = _validate_num_prefetch_slots(
            policy.num_prefetch_slots if num_prefetch_slots is None else num_prefetch_slots
        )
        self.store = TieredEngramStore.for_deepseek_engram(
            table_id=table_id,
            num_rows=num_rows,
            dim=dim,
            block_size=block_size,
            policy=policy,
            sys_block_root=sys_block_root,
            proc_mounts=proc_mounts,
        )
        self._finalized_writes = False
        self._host_ids_buf: Any = None
        self._host_out_buf: Any = None
        self._ring_lock = threading.Lock()
        self._copy_lock = threading.Lock()
        self._copy_stream: Any = None
        self._copy_stream_initialized = False
        self._write_cursor = 0
        self._epoch_counter = 0
        self._inflight_slots: deque[tuple[int, int]] = deque()
        self._slots: list[_DeepSeekRingSlot] = [
            _DeepSeekRingSlot(slot_index=i) for i in range(self._num_prefetch_slots)
        ]

        # Lock-free observability metrics
        self._completed_lookups = 0
        self._cpu_known_prefetches = 0
        self._gpu_id_prefetches = 0
        self._direct_h2d_lookups = 0
        self._zero_exposed_lookups = 0
        self._last_exposed_wait_us = 0.0
        self._max_exposed_wait_us = 0.0
        self._total_exposed_wait_us = 0.0
        self._last_cpu_gather_us = 0.0
        self._last_h2d_submit_us = 0.0

        self._eager_break = _get_eager_break_decorator()
        self.lookup = self._eager_break(self._lookup_impl)  # type: ignore[method-assign]

    @property
    def num_prefetch_slots(self) -> int:
        return self._num_prefetch_slots

    @property
    def slot_states(self) -> tuple[PLESlotState, ...]:
        return tuple(s.state for s in self._slots)

    @property
    def exposed_wait_us(self) -> float:
        return self._last_exposed_wait_us

    def prefetch_overlap_stats(self) -> PLEPrefetchOverlapStats:
        completed = self._completed_lookups
        total_us = self._total_exposed_wait_us
        return PLEPrefetchOverlapStats(
            num_slots=self._num_prefetch_slots,
            completed_lookups=completed,
            cpu_known_prefetches=self._cpu_known_prefetches,
            gpu_id_prefetches=self._gpu_id_prefetches,
            direct_h2d_lookups=self._direct_h2d_lookups,
            zero_exposed_lookups=self._zero_exposed_lookups,
            last_exposed_wait_us=self._last_exposed_wait_us,
            mean_exposed_wait_us=(total_us / completed) if completed > 0 else 0.0,
            max_exposed_wait_us=self._max_exposed_wait_us,
            total_exposed_wait_us=total_us,
            last_cpu_gather_us=self._last_cpu_gather_us,
            last_h2d_submit_us=self._last_h2d_submit_us,
        )

    def init_dummy_weights(self, *, chunk_rows: int = 4096) -> None:
        """Populate FP8 1.0 (0x38) weights and UE8M0 1.0 (127) scales for dummy load."""
        total = self.store.num_rows
        step = max(1, min(chunk_rows, total))
        # OCP FP8 E4M3FN encoding of 1.0 is 0x38 (56); UE8M0 encoding of 1.0 is 127.
        w_chunk = np.full((step, self.dim), 0x38, dtype=np.uint8)
        s_chunk = np.full((step, self.scale_dim), 127, dtype=np.uint8)
        for start in range(0, total, step):
            cnt = min(step, total - start)
            self.store.write_rows("weight", start, w_chunk[:cnt])
            self.store.write_rows("weight_scale_inv", start, s_chunk[:cnt])
        self.store.finalize_writes()
        self._finalized_writes = True

    def load_weight(self, param: Any, loaded_weight: Any) -> None:
        """Ingest FP8 weight or UE8M0 scale_inv slice into ``TieredEngramStore``."""
        import torch

        plane = "weight" if loaded_weight.shape[-1] == self.dim else "weight_scale_inv"
        start = int(getattr(param, "engram_vocab_start", self.vocab_start_idx))
        sliced = loaded_weight[start : start + self.store.num_rows]
        raw = sliced.detach().to("cpu", non_blocking=False).contiguous().view(torch.uint8).numpy()
        self.store.write_rows(plane, 0, raw)

    def _ensure_slot_cuda_primitives(
        self, torch_mod: Any, slot: _DeepSeekRingSlot, device: Any
    ) -> None:
        if slot.ids_d2h_event is None:
            slot.ids_d2h_event = _make_cuda_event(torch_mod, True)
        if slot.h2d_done_event is None:
            slot.h2d_done_event = _make_cuda_event(torch_mod, True)
        if slot.gpu_consume_done_event is None:
            slot.gpu_consume_done_event = _make_cuda_event(torch_mod, True)
        if not self._copy_stream_initialized:
            with self._copy_lock:
                if not self._copy_stream_initialized:
                    self._copy_stream = _make_cuda_copy_stream(torch_mod, device, True)
                    self._copy_stream_initialized = True

    def _get_slot_pinned_ids(
        self, torch_mod: Any, slot: _DeepSeekRingSlot, shape: tuple[int, int], pin: bool
    ) -> Any:
        t, c = shape
        buf = slot.host_ids_buf
        if buf is None or buf.shape[0] < t or buf.shape[1] < c or (pin and not buf.is_pinned()):
            buf = torch_mod.empty((t, c), dtype=torch_mod.long, device="cpu", pin_memory=pin)
            slot.host_ids_buf = buf
        return buf[:t, :c]

    def _get_slot_pinned_out(
        self,
        torch_mod: Any,
        slot: _DeepSeekRingSlot,
        shape: tuple[int, int, int],
        dtype: Any,
        pin: bool,
    ) -> Any:
        t, c, d = shape
        buf = slot.host_out_buf
        if (
            buf is None
            or buf.dtype != dtype
            or buf.shape[0] < t
            or buf.shape[1] < c
            or buf.shape[2] != d
            or (pin and not buf.is_pinned())
        ):
            buf = torch_mod.empty((t, c, d), dtype=dtype, device="cpu", pin_memory=pin)
            slot.host_out_buf = buf
        return buf[:t, :c, :d]

    def _get_pinned_host_ids(self, torch_mod: Any, shape: tuple[int, int], pin: bool) -> Any:
        t, c = shape
        buf = self._host_ids_buf
        if buf is None or buf.shape[0] < t or buf.shape[1] < c or (pin and not buf.is_pinned()):
            buf = torch_mod.empty((t, c), dtype=torch_mod.long, device="cpu", pin_memory=pin)
            self._host_ids_buf = buf
        return buf[:t, :c]

    def _get_pinned_host_out(
        self, torch_mod: Any, shape: tuple[int, int, int], dtype: Any, pin: bool
    ) -> Any:
        t, c, d = shape
        buf = self._host_out_buf
        if (
            buf is None
            or buf.dtype != dtype
            or buf.shape[0] < t
            or buf.shape[1] < c
            or buf.shape[2] != d
            or (pin and not buf.is_pinned())
        ):
            buf = torch_mod.empty((t, c, d), dtype=dtype, device="cpu", pin_memory=pin)
            self._host_out_buf = buf
        return buf[:t, :c, :d]

    def _gather_and_scatter_local_tp_rows(
        self,
        torch_mod: Any,
        local_np: np.ndarray,
        out_dtype: Any,
    ) -> Any | None:
        """Filter local TP-valid indices BEFORE ``store.fetch_rows`` to avoid dummy clamping."""
        flat_local = local_np.reshape(-1)
        valid_mask = (flat_local >= 0) & (flat_local < self.store.num_rows)
        valid_positions = np.flatnonzero(valid_mask)
        if valid_positions.size == 0:
            return None

        fetched = self.store.fetch_rows(flat_local[valid_positions])
        if out_dtype == torch_mod.uint8:
            # EngramBatch PACKED layout: [T, valid_cols, dim + dim // block_size]
            packed_dim = self.dim + self.scale_dim
            packed_np = np.zeros((flat_local.size, packed_dim), dtype=np.uint8)
            packed_np[valid_positions, : self.dim] = fetched["weight"]
            packed_np[valid_positions, self.dim :] = fetched["weight_scale_inv"]
            return torch_mod.from_numpy(packed_np.reshape(*local_np.shape, packed_dim))

        # Dequantized BF16 / float layout on valid local rows ONLY; UE8M0 scale==0 -> exact 0.0f.
        fp8_raw = (
            torch_mod.from_numpy(fetched["weight"])
            .view(torch_mod.float8_e4m3fn)
            .to(torch_mod.float32)
        )
        scales_u8 = torch_mod.from_numpy(fetched["weight_scale_inv"]).to(torch_mod.int32)
        scale_f32 = (scales_u8 << 23).view(torch_mod.float32)
        valid_dequant = (
            fp8_raw.view(-1, self.scale_dim, self.block_size) * scale_f32.unsqueeze(-1)
        ).reshape(valid_positions.size, self.dim)
        dequant_np = np.zeros((flat_local.size, self.dim), dtype=np.float32)
        dequant_np[valid_positions] = valid_dequant.numpy()
        return torch_mod.from_numpy(dequant_np.reshape(*local_np.shape, self.dim))

    def _retire_oldest_auto_slot_if_full(self) -> None:
        fut_to_wait: concurrent.futures.Future[None] | None = None
        ev_to_wait: Any = None
        slot_to_retire: _DeepSeekRingSlot | None = None
        gen_to_retire = 0
        with self._ring_lock:
            if len(self._inflight_slots) < self._num_prefetch_slots:
                return
            head_idx, head_gen = self._inflight_slots[0]
            head_slot = self._slots[head_idx]
            if not head_slot.auto_retire:
                raise RuntimeError(
                    f"All {self._num_prefetch_slots} DeepSeek Engram prefetch ring slots are "
                    "in flight; call finalize_prefetch() before starting another prefetch."
                )
            self._inflight_slots.popleft()
            fut_to_wait = head_slot.future
            ev_to_wait = head_slot.h2d_done_event if head_slot.pending_h2d_dma else None
            slot_to_retire = head_slot
            gen_to_retire = head_gen

        if fut_to_wait is not None:
            fut_to_wait.result()
        if ev_to_wait is not None and hasattr(ev_to_wait, "synchronize"):
            ev_to_wait.synchronize()
        with self._ring_lock:
            if slot_to_retire is not None and slot_to_retire.generation == gen_to_retire:
                slot_to_retire.pending_h2d_dma = False
                slot_to_retire.target_out = None
                slot_to_retire.future = None
                slot_to_retire.state = PLESlotState.FREE

    def _start_ring_prefetch(
        self,
        indices: Any,
        out: Any,
        *,
        cpu_known: bool,
        auto_retire: bool,
    ) -> int:
        import torch

        _assert_not_capturing_full_cudagraph(torch)
        if not self._finalized_writes:
            self.store.finalize_writes()
            self._finalized_writes = True

        self._retire_oldest_auto_slot_if_full()

        now_ns = time.perf_counter_ns()
        with self._ring_lock:
            if len(self._inflight_slots) >= self._num_prefetch_slots:
                raise RuntimeError(
                    f"All {self._num_prefetch_slots} DeepSeek Engram prefetch ring slots are full"
                )
            slot: _DeepSeekRingSlot | None = None
            gen = 0
            for offset in range(self._num_prefetch_slots):
                cand_idx = (self._write_cursor + offset) % self._num_prefetch_slots
                cand = self._slots[cand_idx]
                if cand.state == PLESlotState.FREE:
                    self._write_cursor = (cand_idx + 1) % self._num_prefetch_slots
                    self._epoch_counter += 1
                    cand.generation += 1
                    gen = cand.generation
                    cand.epoch = self._epoch_counter
                    cand.state = PLESlotState.IDS_PENDING
                    cand.auto_retire = auto_retire
                    cand.target_out = out
                    cand.future = None
                    cand.ts_token_ready_ns = now_ns
                    cand.ts_ids_d2h_done_ns = now_ns
                    cand.ts_cpu_gather_begin_ns = 0
                    cand.ts_cpu_gather_done_ns = 0
                    cand.ts_h2d_submit_ns = 0
                    cand.ts_data_ready_ns = 0
                    slot = cand
                    break
            if slot is None:
                raise RuntimeError("No FREE DeepSeek Engram prefetch ring slot available")

        head_end = self.head_start + self.part_n_hash_cols
        if hasattr(indices, "detach"):
            sliced_ids = indices[:, self.head_start : head_end]
            is_cuda_ids = bool(getattr(sliced_ids, "is_cuda", False)) and not cpu_known
        else:
            arr_in = np.asarray(indices, dtype=np.int64)
            sliced_ids = arr_in[:, self.head_start : head_end]
            is_cuda_ids = False

        valid_cols = int(sliced_ids.shape[1])
        num_tokens = int(sliced_ids.shape[0])
        slot.num_tokens = num_tokens
        slot.valid_cols = valid_cols
        slot.cpu_known = not is_cuda_ids
        pin = bool(getattr(out, "is_cuda", False))
        if pin or is_cuda_ids:
            self._ensure_slot_cuda_primitives(torch, slot, out.device if pin else sliced_ids.device)

        cpu_local_np: np.ndarray | None = None
        if is_cuda_ids:
            self._gpu_id_prefetches += 1
            if valid_cols > 0 and num_tokens > 0:
                host_ids = self._get_slot_pinned_ids(
                    torch, slot, (num_tokens, valid_cols), pin=True
                )
                host_ids.copy_(sliced_ids.detach(), non_blocking=True)
                if slot.ids_d2h_event is not None:
                    slot.ids_d2h_event.record(torch.cuda.current_stream())
        else:
            self._cpu_known_prefetches += 1
            if hasattr(sliced_ids, "detach"):
                raw_np = sliced_ids.detach().to("cpu", dtype=torch.long, non_blocking=False).numpy()
            else:
                raw_np = np.asarray(sliced_ids, dtype=np.int64)
            cpu_local_np = np.array(raw_np, dtype=np.int64, copy=True) - self.vocab_start_idx

        def _worker() -> None:
            if is_cuda_ids and valid_cols > 0 and num_tokens > 0 and slot.ids_d2h_event is not None:
                slot.ids_d2h_event.synchronize()
            slot.ts_ids_d2h_done_ns = time.perf_counter_ns()

            if slot.pending_h2d_dma and slot.h2d_done_event is not None:
                slot.h2d_done_event.synchronize()
                slot.pending_h2d_dma = False

            slot.state = PLESlotState.CPU_GATHER
            slot.ts_cpu_gather_begin_ns = time.perf_counter_ns()

            if valid_cols == 0 or num_tokens == 0:
                slot.ts_cpu_gather_done_ns = time.perf_counter_ns()
                slot.state = PLESlotState.H2D_PENDING
                slot.ts_h2d_submit_ns = slot.ts_cpu_gather_done_ns
                with (
                    self._copy_lock,
                    _cuda_stream_scope(torch, out.device, self._copy_stream if pin else None),
                ):
                    out.zero_()
                slot.state = PLESlotState.READY
                slot.ts_data_ready_ns = time.perf_counter_ns()
                return

            if cpu_local_np is not None:
                local_np = cpu_local_np
            else:
                local_np = (
                    slot.host_ids_buf[:num_tokens, :valid_cols].numpy() - self.vocab_start_idx
                )

            gathered = self._gather_and_scatter_local_tp_rows(torch, local_np, out.dtype)
            slot.ts_cpu_gather_done_ns = time.perf_counter_ns()

            slot.state = PLESlotState.H2D_PENDING
            slot.ts_h2d_submit_ns = time.perf_counter_ns()
            if gathered is None:
                with (
                    self._copy_lock,
                    _cuda_stream_scope(torch, out.device, self._copy_stream if pin else None),
                ):
                    out.zero_()
                    if pin and self._copy_stream is not None and slot.h2d_done_event is not None:
                        slot.h2d_done_event.record(self._copy_stream)
                        slot.pending_h2d_dma = True
            elif pin:
                host_out = self._get_slot_pinned_out(
                    torch, slot, tuple(gathered.shape), out.dtype, pin=True
                )
                host_out.copy_(
                    gathered if gathered.dtype == out.dtype else gathered.to(dtype=out.dtype)
                )
                with self._copy_lock, _cuda_stream_scope(torch, out.device, self._copy_stream):
                    if slot.pending_gpu_consume and slot.gpu_consume_done_event is not None:
                        _stream_wait_event(self._copy_stream, slot.gpu_consume_done_event)
                        slot.pending_gpu_consume = False
                    out[:, :valid_cols, :].copy_(host_out, non_blocking=True)
                    if valid_cols < out.shape[1]:
                        out[:, valid_cols:, :].zero_()
                    if slot.h2d_done_event is not None:
                        target_stream = (
                            self._copy_stream
                            if self._copy_stream is not None
                            else torch.cuda.current_stream()
                        )
                        slot.h2d_done_event.record(target_stream)
                        slot.pending_h2d_dma = True
            else:
                out[:, :valid_cols, :].copy_(
                    gathered
                    if gathered.dtype == out.dtype
                    else gathered.to(device=out.device, dtype=out.dtype)
                )
                if valid_cols < out.shape[1]:
                    out[:, valid_cols:, :].zero_()

            slot.state = PLESlotState.READY
            slot.ts_data_ready_ns = time.perf_counter_ns()

        with self._ring_lock:
            try:
                fut = self.store._executor.submit(_worker)
            except BaseException:
                slot.state = PLESlotState.FREE
                slot.target_out = None
                raise
            slot.future = fut
            self._inflight_slots.append((slot.slot_index, gen))
        return slot.slot_index

    def start_prefetch(self, indices: Any, out: Any, *, cpu_known: bool = False) -> int:
        """Launch multi-slot background gather + async H2D for DeepSeek Engram."""
        return self._start_ring_prefetch(
            indices,
            out,
            cpu_known=cpu_known,
            auto_retire=False,
        )

    def start_prefetch_cpu(self, indices: Any, out: Any) -> int:
        """CPU-known / Scheduler ahead-of-time prefetch for DeepSeek Engram."""
        return self._start_ring_prefetch(
            indices,
            out,
            cpu_known=True,
            auto_retire=False,
        )

    def finalize_prefetch(self, out: Any | None = None) -> Any:
        """Consume the oldest in-flight DeepSeek background prefetch slot in FIFO order."""
        import torch

        _assert_not_capturing_full_cudagraph(torch)
        ts_consumer_ready_ns = time.perf_counter_ns()
        with self._ring_lock:
            if not self._inflight_slots:
                raise RuntimeError(
                    "DeepSeekTieredEngramBackend.finalize_prefetch() requires prior prefetch"
                )
            slot_idx, gen = self._inflight_slots.popleft()
            slot = self._slots[slot_idx]
            fut = slot.future
            target_out = slot.target_out if out is None else out

        try:
            if fut is not None:
                fut.result()
            ts_ready_ns = slot.ts_data_ready_ns or time.perf_counter_ns()
            exposed_us = max(0, ts_ready_ns - ts_consumer_ready_ns) / 1000.0
            self._last_exposed_wait_us = exposed_us
            self._total_exposed_wait_us += exposed_us
            if exposed_us > self._max_exposed_wait_us:
                self._max_exposed_wait_us = exposed_us
            if exposed_us == 0.0:
                self._zero_exposed_lookups += 1
            self._last_cpu_gather_us = (
                max(0, slot.ts_cpu_gather_done_ns - slot.ts_cpu_gather_begin_ns) / 1000.0
            )
            self._last_h2d_submit_us = max(0, ts_ready_ns - slot.ts_h2d_submit_ns) / 1000.0
            self._completed_lookups += 1

            slot.state = PLESlotState.COMPUTING
            if (
                target_out is not None
                and bool(getattr(target_out, "is_cuda", False))
                and hasattr(torch.cuda, "current_stream")
            ):
                consumer_stream = torch.cuda.current_stream()
                if slot.pending_h2d_dma and slot.h2d_done_event is not None:
                    _stream_wait_event(consumer_stream, slot.h2d_done_event)
                if slot.gpu_consume_done_event is not None:
                    slot.gpu_consume_done_event.record(consumer_stream)
                    slot.pending_gpu_consume = True
            return target_out
        finally:
            with self._ring_lock:
                if slot.generation == gen:
                    slot.target_out = None
                    slot.future = None
                    slot.state = PLESlotState.FREE

    wait_prefetch = finalize_prefetch

    def lookup(self, indices: Any, out: Any, background: bool = False) -> None:
        """Gather local head rows from RAM/Optane into ``out`` (BF16 or PACKED uint8)."""
        self._lookup_impl(indices, out, background=background)

    def _lookup_impl(self, indices: Any, out: Any, background: bool = False) -> None:
        import torch

        _assert_not_capturing_full_cudagraph(torch)
        if background:
            self._start_ring_prefetch(
                indices,
                out,
                cpu_known=not bool(getattr(indices, "is_cuda", False)),
                auto_retire=True,
            )
            return

        if not self._finalized_writes:
            self.store.finalize_writes()
            self._finalized_writes = True

        head_end = self.head_start + self.part_n_hash_cols
        sliced_ids = indices[:, self.head_start : head_end]
        valid_cols = int(sliced_ids.shape[1])
        if valid_cols == 0 or int(sliced_ids.shape[0]) == 0:
            out.zero_()
            return

        pin = bool(out.is_cuda)
        if sliced_ids.is_cuda:
            host_ids = self._get_pinned_host_ids(
                torch, (int(sliced_ids.shape[0]), valid_cols), pin=True
            )
            host_ids.copy_(sliced_ids.detach(), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            ev.synchronize()
            local_np = host_ids.numpy() - self.vocab_start_idx
        else:
            local_np = sliced_ids.detach().to(torch.long).cpu().numpy() - self.vocab_start_idx

        gathered = self._gather_and_scatter_local_tp_rows(torch, local_np, out.dtype)
        if gathered is None:
            out.zero_()
            return

        if pin:
            host_out = self._get_pinned_host_out(torch, tuple(gathered.shape), out.dtype, pin=True)
            host_out.copy_(
                gathered if gathered.dtype == out.dtype else gathered.to(dtype=out.dtype)
            )
            out[:, :valid_cols, :].copy_(host_out, non_blocking=True)
        else:
            out[:, :valid_cols, :].copy_(
                gathered
                if gathered.dtype == out.dtype
                else gathered.to(device=out.device, dtype=out.dtype)
            )

        if valid_cols < out.shape[1]:
            out[:, valid_cols:, :].zero_()

    def close(self) -> None:
        with self._ring_lock:
            inflight_futs = [
                self._slots[sidx].future
                for sidx, _gen in self._inflight_slots
                if self._slots[sidx].future is not None
            ]
            self._inflight_slots.clear()
        for fut in inflight_futs:
            if fut is not None:
                try:
                    fut.result()
                except Exception:
                    pass
        with self._ring_lock:
            for slot in self._slots:
                slot.target_out = None
                slot.future = None
                slot.state = PLESlotState.FREE
        self.store.close()


def maybe_create_deepseek_engram_backend(
    *,
    table_id: str,
    num_rows: int,
    dim: int,
    block_size: int,
    vocab_start_idx: int,
    head_start: int,
    part_n_hash_cols: int,
    env: Mapping[str, str] | None = None,
    sys_block_root: str | os.PathLike[str] = "/sys/block",
    proc_mounts: str | os.PathLike[str] = "/proc/mounts",
) -> DeepSeekTieredEngramBackend | None:
    """Create a DeepSeek-V4.1 tiered Engram backend when enabled via environment."""
    policy = EngramTierPolicy.from_env(env)
    if not policy.enabled:
        return None
    return DeepSeekTieredEngramBackend(
        table_id=table_id,
        num_rows=num_rows,
        dim=dim,
        block_size=block_size,
        vocab_start_idx=vocab_start_idx,
        head_start=head_start,
        part_n_hash_cols=part_n_hash_cols,
        policy=policy,
        sys_block_root=sys_block_root,
        proc_mounts=proc_mounts,
    )


def try_attach_deepseek_engram_backend(
    owner: Any,
    row_start: int,
    env: Mapping[str, str] | None = None,
    *,
    is_dummy: bool = False,
    sys_block_root: str | os.PathLike[str] = "/sys/block",
    proc_mounts: str | os.PathLike[str] = "/proc/mounts",
) -> DeepSeekTieredEngramBackend | None:
    """Attach a tiered Engram backend to a vLLM ``ParallelEngramEmbedding`` if enabled."""
    with _DS_ENGRAM_INSTANCE_LOCK:
        inst_id = next(_DS_ENGRAM_INSTANCE_COUNTER)
    owner_prefix = getattr(owner, "prefix", "") or f"inst{inst_id}"
    table_id = (
        f"ds_engram_{owner_prefix}_h{owner.head_start}_r{row_start}_i{inst_id}_p{os.getpid()}"
    )
    backend = maybe_create_deepseek_engram_backend(
        table_id=table_id,
        num_rows=owner.part_num_embeddings,
        dim=owner.dim,
        block_size=owner.block_size,
        vocab_start_idx=owner.vocab_start_idx,
        head_start=owner.head_start,
        part_n_hash_cols=owner.part_n_hash_cols,
        env=env,
        sys_block_root=sys_block_root,
        proc_mounts=proc_mounts,
    )
    if backend is not None:
        owner._weight_loader = backend.load_weight
        if is_dummy:
            backend.init_dummy_weights()
    return backend


__all__ = [
    "BitmapBF16Row",
    "DEFAULT_HOT_SLOT_METADATA_BYTES",
    "DEFAULT_NUM_PREFETCH_SLOTS",
    "DEFAULT_OPTANE_MOUNT",
    "DeepSeekTieredEngramBackend",
    "ENGRAM_ALLOW_SSD_ENV",
    "ENGRAM_BITMAP_BF16_ENV",
    "ENGRAM_NUM_LAYERS_ENV",
    "ENGRAM_PREFETCH_SLOTS_ENV",
    "ENGRAM_RAM_BUDGET_ENV",
    "ENGRAM_SLOT_METADATA_BYTES_ENV",
    "ENGRAM_SORT_THRESHOLD_ENV",
    "ENGRAM_TIER_ENV",
    "ENGRAM_USE_THP_ENV",
    "EngramTierPolicy",
    "HotRowCacheStats",
    "MAX_NUM_PREFETCH_SLOTS",
    "MIN_NUM_PREFETCH_SLOTS",
    "OPTANE_MODEL_KEYWORDS",
    "OPTANE_PATH_ENV",
    "OptaneMappedTable",
    "PLEPrefetchOverlapStats",
    "PLESlotState",
    "PlaneSpec",
    "PrefetchHandle",
    "StorageClassification",
    "StorageMediaClass",
    "TieredEngramStats",
    "TieredEngramStore",
    "UnsupportedStorageMediaError",
    "ZipfianHotRowCache",
    "classify_storage_path",
    "compress_bf16_row",
    "decompress_bf16_row",
    "is_engram_tier_enabled",
    "maybe_create_deepseek_engram_backend",
    "maybe_create_qwen4_ple_embedding",
    "parse_sort_threshold_override",
    "try_attach_deepseek_engram_backend",
    "validate_optane_storage_path",
]
