"""Qwen4Exp PLE multi-slot pinned prefetch ring & CUDA overlap helpers.

Internal module split out of :mod:`bitloom_vllm.engram_tier` to keep every
file compact and modular. Public and backward-compatible imports are
re-exported from :mod:`bitloom_vllm.engram_tier`.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ._engram_config import (
    MAX_NUM_PREFETCH_SLOTS,
    MIN_NUM_PREFETCH_SLOTS,
    EngramTierPolicy,
)
from ._engram_store import TieredEngramStore

logger = logging.getLogger("bitloom_vllm.engram_tier")

# ---------------------------------------------------------------------------
# Thin Runtime Adapters for vLLM Qwen4Exp PLE & DeepSeek-V4.1 Engram Hooks
# ---------------------------------------------------------------------------


def _get_eager_break_decorator() -> Callable[[Any], Any]:
    """Return vLLM's ``eager_break_during_capture`` decorator via ``compat/``."""
    from bitloom_vllm.compat.kv_tiering import get_eager_break_decorator

    return get_eager_break_decorator()


def _assert_not_capturing_full_cudagraph(torch_mod: Any) -> None:
    if torch_mod.cuda.is_available() and torch_mod.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "BitLoom tiered Engram cannot run inside FULL CUDA graph capture; "
            "use PIECEWISE (breakable) CUDA graphs by passing "
            '--compilation-config \'{"cudagraph_mode":"PIECEWISE"}\' or eager mode.'
        )


class PLESlotState(str, Enum):
    """Lifecycle state machine for each Qwen4 PLE / DeepSeek Engram pinned prefetch ring slot."""

    FREE = "FREE"
    IDS_PENDING = "IDS_PENDING"
    CPU_GATHER = "CPU_GATHER"
    H2D_PENDING = "H2D_PENDING"
    READY = "READY"
    COMPUTING = "COMPUTING"


@dataclass(frozen=True)
class PLEPrefetchOverlapStats:
    """Lock-free observability snapshot for multi-slot async PLE / Engram prefetch overlap.

    ``last_exposed_wait_us``, ``mean_exposed_wait_us``, and ``max_exposed_wait_us`` report
    ``T_exposed = max(0, T_dataReady - T_consumerReady)`` in microseconds.
    """

    num_slots: int
    completed_lookups: int
    cpu_known_prefetches: int
    gpu_id_prefetches: int
    direct_h2d_lookups: int
    zero_exposed_lookups: int
    last_exposed_wait_us: float
    mean_exposed_wait_us: float
    max_exposed_wait_us: float
    total_exposed_wait_us: float
    last_cpu_gather_us: float
    last_h2d_submit_us: float

    @property
    def zero_exposed_ratio(self) -> float:
        if self.completed_lookups <= 0:
            return 0.0
        return self.zero_exposed_lookups / self.completed_lookups


@dataclass
class _PLERingSlot:
    """Per-slot pinned CPU + GPU staging and event lifecycle state for Qwen4 PLE ring."""

    slot_index: int
    host_ids: Any
    host_weight_staging: Any
    weight_staging: Any
    host_scale_staging: Any = None
    scale_staging: Any = None
    ids_d2h_event: Any = None
    h2d_done_event: Any = None
    gpu_consume_done_event: Any = None
    state: PLESlotState = PLESlotState.FREE
    generation: int = 0
    epoch: int = 0
    request_id: str | None = None
    device: Any = None
    num_tokens: int = 0
    cpu_known: bool = False
    within_static_cap: bool = True
    pending_h2d_dma: bool = False
    pending_gpu_consume: bool = False
    direct_h2d_done: bool = False
    early_h2d_staged: bool = False
    target_output: Any = None
    overflow_planes: dict[str, np.ndarray] | None = None
    future: concurrent.futures.Future[None] | None = None
    ts_token_ready_ns: int = 0
    ts_ids_d2h_done_ns: int = 0
    ts_cpu_gather_begin_ns: int = 0
    ts_cpu_gather_done_ns: int = 0
    ts_h2d_submit_ns: int = 0
    ts_data_ready_ns: int = 0


def _validate_num_prefetch_slots(num_slots: int) -> int:
    resolved = int(num_slots)
    if not (MIN_NUM_PREFETCH_SLOTS <= resolved <= MAX_NUM_PREFETCH_SLOTS):
        raise ValueError(
            f"num_prefetch_slots must be in "
            f"[{MIN_NUM_PREFETCH_SLOTS}, {MAX_NUM_PREFETCH_SLOTS}], got {num_slots}"
        )
    return resolved


def _make_cuda_event(torch_mod: Any, enabled: bool) -> Any:
    if not enabled:
        return None
    ev_cls = getattr(getattr(torch_mod, "cuda", None), "Event", None)
    return ev_cls() if callable(ev_cls) else None


def _make_cuda_copy_stream(torch_mod: Any, device: Any, enabled: bool) -> Any:
    if not enabled:
        return None
    cuda_mod = getattr(torch_mod, "cuda", None)
    stream_cls = getattr(cuda_mod, "Stream", None)
    stream_ctx = getattr(cuda_mod, "stream", None)
    if not callable(stream_cls) or not callable(stream_ctx):
        return None
    try:
        return stream_cls(device=device)
    except TypeError:
        return stream_cls()


@contextmanager
def _cuda_stream_scope(torch_mod: Any, device: Any, stream: Any) -> Any:
    if stream is None:
        yield
        return
    cuda_mod = torch_mod.cuda
    dev_ctx_fn = getattr(cuda_mod, "device", None)
    dev_cm = dev_ctx_fn(device) if callable(dev_ctx_fn) else nullcontext()
    with dev_cm, cuda_mod.stream(stream):
        yield


def _stream_wait_event(stream: Any, event: Any) -> None:
    if event is None:
        return
    if stream is not None and hasattr(stream, "wait_event"):
        stream.wait_event(event)
    elif stream is not None and hasattr(event, "wait"):
        event.wait(stream)
    elif hasattr(event, "synchronize"):
        event.synchronize()


def _shares_tensor_storage(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    if hasattr(a, "data_ptr") and hasattr(b, "data_ptr"):
        try:
            return int(a.data_ptr()) == int(b.data_ptr())
        except Exception:
            pass
    if hasattr(a, "numpy") and hasattr(b, "numpy"):
        try:
            return int(a.numpy().ctypes.data) == int(b.numpy().ctypes.data)
        except Exception:
            pass
    return False


def maybe_create_qwen4_ple_embedding(
    *,
    base_cls: type[Any],
    num_embeddings: int,
    embedding_dim: int,
    params_dtype: Any,
    padding_size: int,
    prefix: str,
    embedding_method: Any,
    num_ngram_heads: int,
    max_total_tokens: int,
    data_parallel_rank: int = 0,
    reduce_results: bool = True,
    num_prefetch_slots: int | None = None,
    env: Mapping[str, str] | None = None,
    sys_block_root: str | os.PathLike[str] = "/sys/block",
    proc_mounts: str | os.PathLike[str] = "/proc/mounts",
) -> Any | None:
    """Create a BitLoom tiered Qwen4/Qwen4Exp PLE embedding module when enabled.

    Returns ``None`` when ``VLLM_BITLOOM_ENGRAM_TIER`` / ``VLLM_BITLOOM_OPTANE_PATH``
    are unset (or disabled) so native vLLM behavior is 100% preserved.
    """
    policy = EngramTierPolicy.from_env(env)
    if not policy.enabled:
        return None

    resolved_slots = _validate_num_prefetch_slots(
        policy.num_prefetch_slots if num_prefetch_slots is None else num_prefetch_slots
    )

    import torch

    eager_break = _get_eager_break_decorator()

    class _BitLoomQwen4TieredEmbedding(base_cls):  # type: ignore[misc,valid-type]
        supports_prefetch = True

        def __init__(self) -> None:
            super().__init__(
                num_embeddings,
                embedding_dim,
                params_dtype=params_dtype,
                padding_size=padding_size,
                prefix=prefix,
                embedding_method=embedding_method,
                data_parallel_rank=data_parallel_rank,
                reduce_results=reduce_results,
            )
            self._bitloom_policy = policy
            self._num_ngram_heads = int(num_ngram_heads)
            self._max_total_tokens = max(0, int(max_total_tokens))
            self._num_prefetch_slots = resolved_slots
            # Strictly distinguish NVFP4 (2D per-row block scale) from FP8 (1D global scale).
            weight_scale = getattr(self, "weight_scale", None)
            self._nvfp4 = (
                type(embedding_method).__name__ == "Qwen4ExpPLENvFp4EmbeddingMethod"
                and weight_scale is not None
                and weight_scale.ndim == 2
            )
            weight_row_bytes = int(self.weight.shape[1]) * int(self.weight.element_size())
            scale_row_bytes = (
                int(weight_scale.shape[1]) * int(weight_scale.element_size())
                if self._nvfp4 and weight_scale is not None
                else None
            )
            etp_rank = int(getattr(self, "tp_rank", 0))
            table_id = f"{prefix}_etp{etp_rank}_dp{int(data_parallel_rank)}_p{os.getpid()}"
            self._store = TieredEngramStore.for_qwen4_ple(
                table_id=table_id,
                num_rows=self.org_vocab_size,
                weight_row_bytes=weight_row_bytes,
                weight_scale_row_bytes=scale_row_bytes,
                weight_dtype_name=str(self.weight.dtype).removeprefix("torch."),
                policy=policy,
                sys_block_root=sys_block_root,
                proc_mounts=proc_mounts,
            )
            self._device = self.weight.device
            self._pin_memory = bool(self._device.type == "cuda")
            self._lookup_dtype = self.embedding_method.lookup_dtype(self)
            self._finalized_writes = False

            # Dedicated async H2D copy stream (when available on CUDA runtime).
            self._copy_stream = _make_cuda_copy_stream(torch, self._device, self._pin_memory)
            self._copy_lock = threading.Lock()

            # Multi-slot pinned ring state machine (2..4 slots, FIFO consumption).
            self._ring_lock = threading.Lock()
            self._handle_lock = self._ring_lock  # legacy alias
            self._write_cursor = 0
            self._epoch_counter = 0
            self._inflight_slots: deque[tuple[int, int]] = deque()

            rows = (self._max_total_tokens, self._num_ngram_heads)
            weight_cols = int(self.weight.shape[1])
            self._slots: list[_PLERingSlot] = []
            for sidx in range(self._num_prefetch_slots):
                h_ids = torch.empty(
                    rows, dtype=torch.long, device="cpu", pin_memory=self._pin_memory
                )
                h_w = torch.empty(
                    (*rows, weight_cols),
                    dtype=self.weight.dtype,
                    device="cpu",
                    pin_memory=self._pin_memory,
                )
                d_w = torch.zeros(
                    (*rows, weight_cols),
                    dtype=self.weight.dtype,
                    device=self._device,
                )
                h_s: Any = None
                d_s: Any = None
                if self._nvfp4 and weight_scale is not None:
                    scale_cols = int(weight_scale.shape[1])
                    h_s = torch.empty(
                        (*rows, scale_cols),
                        dtype=weight_scale.dtype,
                        device="cpu",
                        pin_memory=self._pin_memory,
                    )
                    d_s = torch.zeros(
                        (*rows, scale_cols),
                        dtype=weight_scale.dtype,
                        device=self._device,
                    )
                self._slots.append(
                    _PLERingSlot(
                        slot_index=sidx,
                        host_ids=h_ids,
                        host_weight_staging=h_w,
                        weight_staging=d_w,
                        host_scale_staging=h_s,
                        scale_staging=d_s,
                        ids_d2h_event=_make_cuda_event(torch, self._pin_memory),
                        h2d_done_event=_make_cuda_event(torch, self._pin_memory),
                        gpu_consume_done_event=_make_cuda_event(torch, self._pin_memory),
                        device=self._device,
                    )
                )

            self._nvfp4_decode_buf: Any = None
            self._nvfp4_row_ids: Any = None
            if self._nvfp4 and weight_scale is not None:
                self._nvfp4_decode_buf = torch.zeros(
                    (*rows, int(embedding_dim)),
                    dtype=self._lookup_dtype,
                    device=self._device,
                )
                self._nvfp4_row_ids = torch.arange(
                    rows[0] * rows[1], dtype=torch.long, device=self._device
                )
            self._output_buffer = torch.zeros(
                (self._max_total_tokens, self._num_ngram_heads * int(embedding_dim)),
                dtype=self._lookup_dtype,
                device=self._device,
            )

            # Lock-free hot-path observability counters (single-consumer updated).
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

            self.weight.weight_loader = self._make_plane_loader("weight")
            # Never overwrite FP8 global 1D weight_scale.weight_loader; only hook 2D NVFP4 scales.
            if self._nvfp4 and weight_scale is not None:
                weight_scale.weight_loader = self._make_plane_loader("weight_scale")

        # -- Backward-compatible Slot-0 properties for white-box inspection --

        @property
        def _host_ids(self) -> Any:
            return self._slots[0].host_ids

        @property
        def _host_weight_staging(self) -> Any:
            return self._slots[0].host_weight_staging

        @property
        def _weight_staging(self) -> Any:
            return self._slots[0].weight_staging

        @property
        def _host_scale_staging(self) -> Any:
            return self._slots[0].host_scale_staging

        @property
        def _scale_staging(self) -> Any:
            return self._slots[0].scale_staging

        @property
        def num_prefetch_slots(self) -> int:
            return self._num_prefetch_slots

        @property
        def slot_states(self) -> tuple[PLESlotState, ...]:
            return tuple(s.state for s in self._slots)

        @property
        def inflight_count(self) -> int:
            with self._ring_lock:
                return len(self._inflight_slots)

        @property
        def exposed_wait_us(self) -> float:
            """Latest ``T_exposed = max(0, T_dataReady - T_consumerReady)`` in microseconds."""
            return self._last_exposed_wait_us

        def prefetch_overlap_stats(self) -> PLEPrefetchOverlapStats:
            """Return lock-free snapshot of PLE prefetch overlap & exposed-wait metrics."""
            completed = self._completed_lookups
            total_us = self._total_exposed_wait_us
            mean_us = (total_us / completed) if completed > 0 else 0.0
            return PLEPrefetchOverlapStats(
                num_slots=self._num_prefetch_slots,
                completed_lookups=completed,
                cpu_known_prefetches=self._cpu_known_prefetches,
                gpu_id_prefetches=self._gpu_id_prefetches,
                direct_h2d_lookups=self._direct_h2d_lookups,
                zero_exposed_lookups=self._zero_exposed_lookups,
                last_exposed_wait_us=self._last_exposed_wait_us,
                mean_exposed_wait_us=mean_us,
                max_exposed_wait_us=self._max_exposed_wait_us,
                total_exposed_wait_us=total_us,
                last_cpu_gather_us=self._last_cpu_gather_us,
                last_h2d_submit_us=self._last_h2d_submit_us,
            )

        def allocate_embedding_weight(
            self,
            num_embeddings_: int,
            embedding_dim_: int,
            dtype: Any,
        ) -> Any:
            return torch.empty(0, embedding_dim_, dtype=dtype)

        def _make_plane_loader(self, plane_name: str) -> Any:
            def _load(param: Any, loaded_weight: Any, checkpoint_start: int = 0) -> None:
                del param
                raw = loaded_weight.detach().to("cpu", non_blocking=False).contiguous()
                self._store.write_rows(
                    plane_name,
                    int(checkpoint_start),
                    raw.view(torch.uint8).numpy(),
                )

            return _load

        def _ensure_writes_finalized(self) -> None:
            if not self._finalized_writes:
                self._store.finalize_writes()
                self._finalized_writes = True

        def _acquire_ring_slot(
            self,
            *,
            device: Any,
            cpu_known: bool,
            request_id: str | None,
            batch_epoch: int | None,
            target_output: Any,
        ) -> tuple[_PLERingSlot, int]:
            now_ns = time.perf_counter_ns()
            with self._ring_lock:
                if len(self._inflight_slots) >= self._num_prefetch_slots:
                    raise RuntimeError(
                        f"All {self._num_prefetch_slots} Qwen4 PLE prefetch ring slots are "
                        "currently in flight; call finalize_prefetch() before starting another "
                        "prefetch or increase VLLM_BITLOOM_ENGRAM_PREFETCH_SLOTS (2..4)."
                    )
                for offset in range(self._num_prefetch_slots):
                    cand_idx = (self._write_cursor + offset) % self._num_prefetch_slots
                    cand = self._slots[cand_idx]
                    if cand.state == PLESlotState.FREE:
                        self._write_cursor = (cand_idx + 1) % self._num_prefetch_slots
                        self._epoch_counter += 1
                        cand.generation += 1
                        gen = cand.generation
                        cand.epoch = (
                            self._epoch_counter if batch_epoch is None else int(batch_epoch)
                        )
                        cand.request_id = request_id
                        cand.device = device
                        cand.cpu_known = cpu_known
                        cand.state = PLESlotState.IDS_PENDING
                        cand.direct_h2d_done = False
                        cand.early_h2d_staged = False
                        cand.target_output = target_output
                        cand.overflow_planes = None
                        cand.future = None
                        cand.ts_token_ready_ns = now_ns
                        cand.ts_ids_d2h_done_ns = now_ns
                        cand.ts_cpu_gather_begin_ns = 0
                        cand.ts_cpu_gather_done_ns = 0
                        cand.ts_h2d_submit_ns = 0
                        cand.ts_data_ready_ns = 0
                        return cand, gen
                raise RuntimeError("No FREE Qwen4 PLE prefetch ring slot available")

        def _normalize_cpu_ids(
            self,
            ids_input: Any,
            ngram_fn: Callable[[np.ndarray], np.ndarray] | None,
        ) -> np.ndarray:
            if hasattr(ids_input, "detach"):
                if bool(getattr(ids_input, "is_cuda", False)):
                    raise ValueError(
                        "start_prefetch_cpu() requires CPU/NumPy IDs; got a CUDA tensor"
                    )
                arr = np.array(ids_input.detach().to(dtype=torch.long).numpy(), copy=True)
            else:
                arr = np.array(ids_input, dtype=np.int64, copy=True)

            if ngram_fn is not None:
                arr = np.asarray(ngram_fn(arr), dtype=np.int64)
            elif arr.ndim == 1:
                compute_fn = getattr(self, "compute_ngram_ids", None)
                if callable(compute_fn):
                    computed = compute_fn(arr)
                    if hasattr(computed, "numpy"):
                        arr = np.asarray(computed.numpy(), dtype=np.int64)
                    else:
                        arr = np.asarray(computed, dtype=np.int64)
                elif self._num_ngram_heads == 1:
                    arr = arr.reshape(-1, 1)
                else:
                    raise ValueError(
                        f"1D token_ids of shape {arr.shape} requires ngram_fn when "
                        f"num_ngram_heads={self._num_ngram_heads} > 1"
                    )

            if arr.ndim != 2 or int(arr.shape[1]) != self._num_ngram_heads:
                raise ValueError(
                    f"Expected 2D ngram_ids of shape (T, {self._num_ngram_heads}), got {arr.shape}"
                )
            return np.ascontiguousarray(arr, dtype=np.int64)

        def _submit_slot_worker(
            self,
            slot: _PLERingSlot,
            gen: int,
            *,
            num_tokens: int,
            within_static_cap: bool,
            needs_d2h_wait: bool,
            cpu_ids_np: np.ndarray | None,
            overflow_host_ids: Any = None,
            ngram_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        ) -> None:
            slot.num_tokens = num_tokens
            slot.within_static_cap = within_static_cap

            def _worker() -> None:
                # 1. IDS_PENDING: wait for D2H completion on background worker (never main thread!)
                if needs_d2h_wait and slot.ids_d2h_event is not None:
                    slot.ids_d2h_event.synchronize()
                slot.ts_ids_d2h_done_ns = time.perf_counter_ns()

                if cpu_ids_np is not None:
                    ids_arr = (
                        np.asarray(ngram_fn(cpu_ids_np), dtype=np.int64)
                        if ngram_fn is not None
                        else cpu_ids_np
                    )
                    if within_static_cap and num_tokens > 0:
                        slot.host_ids[:num_tokens].numpy()[...] = ids_arr
                elif overflow_host_ids is not None:
                    ids_arr = overflow_host_ids.numpy()
                else:
                    ids_arr = slot.host_ids[:num_tokens].numpy()

                # 2. Before CPU writes pinned staging buffers, guarantee prior H2D DMA finished!
                if slot.pending_h2d_dma and slot.h2d_done_event is not None:
                    slot.h2d_done_event.synchronize()
                    slot.pending_h2d_dma = False

                # 3. CPU_GATHER: fetch deduplicated rows from Tier-0 RAM / Tier-1 Optane
                slot.state = PLESlotState.CPU_GATHER
                slot.ts_cpu_gather_begin_ns = time.perf_counter_ns()
                if num_tokens == 0:
                    slot.ts_cpu_gather_done_ns = slot.ts_cpu_gather_begin_ns
                    slot.state = PLESlotState.H2D_PENDING
                    slot.ts_h2d_submit_ns = slot.ts_cpu_gather_done_ns
                    slot.state = PLESlotState.READY
                    slot.ts_data_ready_ns = slot.ts_cpu_gather_done_ns
                    return

                flat_ids = ids_arr.reshape(-1)
                planes = self._store.fetch_rows(flat_ids)
                weight_shape = (
                    num_tokens,
                    self._num_ngram_heads,
                    self._store.planes["weight"].row_bytes,
                )
                reshaped_w = planes["weight"].reshape(weight_shape)

                if within_static_cap:
                    w_cpu = torch.from_numpy(reshaped_w).view(self.weight.dtype)
                    slot.host_weight_staging[:num_tokens].copy_(w_cpu)
                    if self._nvfp4:
                        scale_shape = (
                            num_tokens,
                            self._num_ngram_heads,
                            self._store.planes["weight_scale"].row_bytes,
                        )
                        s_cpu = torch.from_numpy(planes["weight_scale"].reshape(scale_shape)).view(
                            self.weight_scale.dtype
                        )
                        slot.host_scale_staging[:num_tokens].copy_(s_cpu)
                else:
                    reshaped: dict[str, np.ndarray] = {"weight": reshaped_w}
                    if self._nvfp4 and "weight_scale" in planes:
                        reshaped["weight_scale"] = planes["weight_scale"].reshape(
                            num_tokens,
                            self._num_ngram_heads,
                            self._store.planes["weight_scale"].row_bytes,
                        )
                    slot.overflow_planes = reshaped

                slot.ts_cpu_gather_done_ns = time.perf_counter_ns()

                # 4. H2D_PENDING: ahead-of-time async DMA on dedicated copy_stream when on CUDA
                slot.state = PLESlotState.H2D_PENDING
                slot.ts_h2d_submit_ns = time.perf_counter_ns()
                if (
                    within_static_cap
                    and self._copy_stream is not None
                    and getattr(slot.device, "type", "") == "cuda"
                ):
                    with self._copy_lock, _cuda_stream_scope(torch, slot.device, self._copy_stream):
                        if slot.pending_gpu_consume and slot.gpu_consume_done_event is not None:
                            _stream_wait_event(self._copy_stream, slot.gpu_consume_done_event)
                            slot.pending_gpu_consume = False

                        host_w = slot.host_weight_staging[:num_tokens]
                        tgt = slot.target_output
                        if (
                            tgt is not None
                            and not self._nvfp4
                            and tgt.device == slot.device
                            and tgt.dtype == self.weight.dtype
                            and int(tgt.shape[0]) >= num_tokens
                        ):
                            tgt[:num_tokens].copy_(host_w.flatten(-2), non_blocking=True)
                            slot.direct_h2d_done = True
                        elif slot.weight_staging.device == slot.device:
                            slot.weight_staging[:num_tokens].copy_(host_w, non_blocking=True)
                            if self._nvfp4:
                                slot.scale_staging[:num_tokens].copy_(
                                    slot.host_scale_staging[:num_tokens],
                                    non_blocking=True,
                                )
                            slot.early_h2d_staged = True

                        if (slot.direct_h2d_done or slot.early_h2d_staged) and (
                            slot.h2d_done_event is not None
                        ):
                            slot.h2d_done_event.record(self._copy_stream)
                            slot.pending_h2d_dma = True

                # 5. READY
                slot.state = PLESlotState.READY
                slot.ts_data_ready_ns = time.perf_counter_ns()

            with self._ring_lock:
                try:
                    fut = self._store._executor.submit(_worker)
                except BaseException:
                    slot.state = PLESlotState.FREE
                    slot.target_output = None
                    raise
                slot.future = fut
                self._inflight_slots.append((slot.slot_index, gen))

        @eager_break
        def start_prefetch_cpu(
            self,
            ngram_ids: Any,
            *,
            ngram_fn: Callable[[np.ndarray], np.ndarray] | None = None,
            output: Any | None = None,
            request_id: str | None = None,
            batch_epoch: int | None = None,
        ) -> int:
            """Scheduler / CPU-known ahead-of-time prefetch (zero D2H, zero main-thread sync)."""
            _assert_not_capturing_full_cudagraph(torch)
            self._ensure_writes_finalized()
            normalized_ids = self._normalize_cpu_ids(ngram_ids, ngram_fn=ngram_fn)
            num_tokens = int(normalized_ids.shape[0])

            target_dev = output.device if output is not None else self._device
            within_cap = num_tokens <= self._max_total_tokens
            slot, gen = self._acquire_ring_slot(
                device=target_dev,
                cpu_known=True,
                request_id=request_id,
                batch_epoch=batch_epoch,
                target_output=output,
            )
            self._cpu_known_prefetches += 1
            self._submit_slot_worker(
                slot,
                gen,
                num_tokens=num_tokens,
                within_static_cap=within_cap,
                needs_d2h_wait=False,
                cpu_ids_np=normalized_ids,
            )
            return slot.slot_index

        schedule_prefetch = start_prefetch_cpu

        @eager_break
        def start_prefetch(
            self,
            ngram_ids: Any,
            *,
            output: Any | None = None,
            request_id: str | None = None,
            batch_epoch: int | None = None,
        ) -> None:
            _assert_not_capturing_full_cudagraph(torch)
            self._ensure_writes_finalized()
            if not hasattr(ngram_ids, "is_cuda") or not bool(ngram_ids.is_cuda):
                # CPU Tensor or NumPy array passed to start_prefetch -> take zero-D2H fast path!
                if hasattr(ngram_ids, "device"):
                    dev = output.device if output is not None else ngram_ids.device
                else:
                    dev = output.device if output is not None else self._device
                if hasattr(ngram_ids, "detach"):
                    arr = np.array(
                        ngram_ids.detach().to("cpu", dtype=torch.long, non_blocking=False).numpy(),
                        copy=True,
                    )
                else:
                    arr = np.array(ngram_ids, dtype=np.int64, copy=True)
                num_tokens = int(arr.shape[0])
                within_cap = (
                    arr.ndim == 2
                    and int(arr.shape[1]) == self._num_ngram_heads
                    and num_tokens <= self._max_total_tokens
                )
                slot, gen = self._acquire_ring_slot(
                    device=dev,
                    cpu_known=True,
                    request_id=request_id,
                    batch_epoch=batch_epoch,
                    target_output=output,
                )
                self._cpu_known_prefetches += 1
                self._submit_slot_worker(
                    slot,
                    gen,
                    num_tokens=num_tokens,
                    within_static_cap=within_cap,
                    needs_d2h_wait=False,
                    cpu_ids_np=arr,
                )
                return

            # GPU ngram_ids path: enqueue async D2H + record event; NEVER synchronize main thread!
            num_tokens = int(ngram_ids.shape[0])
            within_cap = (
                ngram_ids.ndim == 2
                and int(ngram_ids.shape[1]) == self._num_ngram_heads
                and num_tokens <= self._max_total_tokens
            )
            target_dev = output.device if output is not None else ngram_ids.device
            slot, gen = self._acquire_ring_slot(
                device=target_dev,
                cpu_known=False,
                request_id=request_id,
                batch_epoch=batch_epoch,
                target_output=output,
            )
            self._gpu_id_prefetches += 1
            overflow_host_ids: Any = None
            try:
                if num_tokens > 0:
                    if within_cap:
                        host_ids = slot.host_ids[:num_tokens]
                        host_ids.copy_(ngram_ids.detach(), non_blocking=self._pin_memory)
                    else:
                        overflow_host_ids = torch.empty(
                            tuple(int(d) for d in ngram_ids.shape),
                            dtype=torch.long,
                            device="cpu",
                            pin_memory=self._pin_memory,
                        )
                        overflow_host_ids.copy_(ngram_ids.detach(), non_blocking=self._pin_memory)
                    if slot.ids_d2h_event is not None:
                        slot.ids_d2h_event.record(torch.cuda.current_stream())
                self._submit_slot_worker(
                    slot,
                    gen,
                    num_tokens=num_tokens,
                    within_static_cap=within_cap,
                    needs_d2h_wait=(num_tokens > 0),
                    cpu_ids_np=None,
                    overflow_host_ids=overflow_host_ids,
                )
            except BaseException:
                with self._ring_lock:
                    if (
                        slot.generation == gen
                        and (slot.slot_index, gen) not in self._inflight_slots
                    ):
                        slot.state = PLESlotState.FREE
                        slot.target_output = None
                raise

        @eager_break
        def _finalize_prefetch(self, output: Any) -> None:
            _assert_not_capturing_full_cudagraph(torch)
            ts_consumer_ready_ns = time.perf_counter_ns()
            with self._ring_lock:
                if not self._inflight_slots:
                    raise RuntimeError(
                        "BitLoom tiered PLE finalize requires prior start_prefetch()"
                    )
                slot_idx, gen = self._inflight_slots.popleft()
                slot = self._slots[slot_idx]
                fut = slot.future

            try:
                if fut is not None:
                    fut.result()

                ts_ready_ns = slot.ts_data_ready_ns or time.perf_counter_ns()
                exposed_us = max(0, ts_ready_ns - ts_consumer_ready_ns) / 1000.0
                gather_us = (
                    max(0, slot.ts_cpu_gather_done_ns - slot.ts_cpu_gather_begin_ns) / 1000.0
                )
                h2d_sub_us = max(0, ts_ready_ns - slot.ts_h2d_submit_ns) / 1000.0
                self._last_exposed_wait_us = exposed_us
                self._total_exposed_wait_us += exposed_us
                if exposed_us > self._max_exposed_wait_us:
                    self._max_exposed_wait_us = exposed_us
                if exposed_us == 0.0:
                    self._zero_exposed_lookups += 1
                self._last_cpu_gather_us = gather_us
                self._last_h2d_submit_us = h2d_sub_us
                self._completed_lookups += 1

                slot.state = PLESlotState.COMPUTING
                total_tokens = int(output.shape[0])
                if total_tokens == 0:
                    return

                consumer_stream = (
                    torch.cuda.current_stream()
                    if bool(getattr(output, "is_cuda", False))
                    and hasattr(torch.cuda, "current_stream")
                    else None
                )

                # Fast path 1: Early H2D already wrote directly into target output view!
                if slot.direct_h2d_done and _shares_tensor_storage(output, slot.target_output):
                    if consumer_stream is not None and slot.h2d_done_event is not None:
                        _stream_wait_event(consumer_stream, slot.h2d_done_event)
                    self._direct_h2d_lookups += 1
                    return

                # Fast path 2: Non-NVFP4 same-dtype ordinary BF16 / raw FP8 direct H2D without
                # intermediate GPU staging copy when early H2D was not pre-staged.
                if (
                    slot.within_static_cap
                    and not self._nvfp4
                    and not slot.early_h2d_staged
                    and output.dtype == self.weight.dtype
                ):
                    host_w_flat = slot.host_weight_staging[:total_tokens].flatten(-2)
                    output.copy_(
                        host_w_flat,
                        non_blocking=self._pin_memory and bool(output.is_cuda),
                    )
                    if consumer_stream is not None and slot.h2d_done_event is not None:
                        slot.h2d_done_event.record(consumer_stream)
                        slot.pending_h2d_dma = True
                    self._direct_h2d_lookups += 1
                    return

                # Wait on GPU stream for ahead-of-time H2D staging completion if pre-staged.
                if slot.early_h2d_staged and consumer_stream is not None:
                    _stream_wait_event(consumer_stream, slot.h2d_done_event)

                used_gpu_staging = False
                if slot.within_static_cap and slot.weight_staging.device == output.device:
                    w_stage = slot.weight_staging[:total_tokens]
                    if not slot.early_h2d_staged:
                        host_w = slot.host_weight_staging[:total_tokens]
                        w_stage.copy_(host_w, non_blocking=self._pin_memory and w_stage.is_cuda)
                        if consumer_stream is not None and slot.h2d_done_event is not None:
                            slot.h2d_done_event.record(consumer_stream)
                            slot.pending_h2d_dma = True
                    used_gpu_staging = True
                elif slot.within_static_cap:
                    w_stage = slot.host_weight_staging[:total_tokens].to(
                        device=output.device,
                        non_blocking=self._pin_memory and output.is_cuda,
                    )
                else:
                    assert slot.overflow_planes is not None
                    w_cpu = torch.from_numpy(slot.overflow_planes["weight"][:total_tokens]).view(
                        self.weight.dtype
                    )
                    w_stage = w_cpu.to(
                        device=output.device,
                        non_blocking=self._pin_memory and output.is_cuda,
                    )

                if self._nvfp4:
                    num_rows = total_tokens * self._num_ngram_heads
                    if slot.within_static_cap and slot.scale_staging.device == output.device:
                        s_stage = slot.scale_staging[:total_tokens]
                        if not slot.early_h2d_staged:
                            host_s = slot.host_scale_staging[:total_tokens]
                            s_stage.copy_(host_s, non_blocking=self._pin_memory and s_stage.is_cuda)
                            if consumer_stream is not None and slot.h2d_done_event is not None:
                                slot.h2d_done_event.record(consumer_stream)
                                slot.pending_h2d_dma = True
                        decoded = self._nvfp4_decode_buf[:total_tokens]
                        row_ids = self._nvfp4_row_ids[:num_rows]
                        used_gpu_staging = True
                    else:
                        if slot.within_static_cap:
                            s_src = slot.host_scale_staging[:total_tokens]
                        else:
                            assert slot.overflow_planes is not None
                            s_src = torch.from_numpy(
                                slot.overflow_planes["weight_scale"][:total_tokens]
                            ).view(self.weight_scale.dtype)
                        s_stage = s_src.to(
                            device=output.device,
                            non_blocking=self._pin_memory and output.is_cuda,
                        )
                        decoded = torch.zeros(
                            (total_tokens, self._num_ngram_heads, int(embedding_dim)),
                            dtype=self._lookup_dtype,
                            device=output.device,
                        )
                        row_ids = torch.arange(num_rows, dtype=torch.long, device=output.device)
                    self.embedding_method.decode_rows(
                        w_stage,
                        s_stage,
                        self.weight_scale_2,
                        row_ids,
                        decoded,
                        0,
                        num_rows,
                    )
                    output.copy_(decoded.flatten(-2))
                else:
                    # FP8 scale contract:
                    # 1. When output.dtype == w_stage.dtype (e.g. Qwen4ExpPLEFp8EmbeddingMethod
                    #    whose lookup_dtype() is float8_e4m3fn), emit raw FP8 codewords untouched
                    #    so the outer vLLM method applies global 1D weight_scale exactly once.
                    # 2. When output.dtype != w_stage.dtype (dequantized BF16/FP16/FP32 output
                    #    from FP8 storage) and a 0D/1D weight_scale is attached, apply
                    #    weight_scale in FP32 before casting to output.dtype.
                    flat_w = w_stage.flatten(-2)
                    if flat_w.dtype != output.dtype:
                        w_scale = getattr(self, "weight_scale", None)
                        if w_scale is not None and "float8" in str(flat_w.dtype):
                            w_f32 = w_stage.to(dtype=torch.float32)
                            s_f32 = w_scale.to(device=w_stage.device, dtype=torch.float32)
                            if int(s_f32.numel()) == 1:
                                scaled = (w_f32 * s_f32.reshape(1)).flatten(-2)
                            elif s_f32.ndim == 1 and int(s_f32.shape[0]) == int(w_stage.shape[-1]):
                                scaled = (w_f32 * s_f32.view(1, 1, -1)).flatten(-2)
                            elif s_f32.ndim == 1 and int(s_f32.shape[0]) == int(flat_w.shape[-1]):
                                scaled = w_f32.flatten(-2) * s_f32.view(1, -1)
                            else:
                                scaled = (w_f32 * s_f32).flatten(-2)
                            flat_w = scaled.to(dtype=output.dtype)
                        else:
                            flat_w = flat_w.to(dtype=output.dtype)
                    if _shares_tensor_storage(output, flat_w):
                        self._direct_h2d_lookups += 1
                    else:
                        output.copy_(flat_w)

                if (
                    used_gpu_staging
                    and consumer_stream is not None
                    and slot.gpu_consume_done_event is not None
                ):
                    slot.gpu_consume_done_event.record(consumer_stream)
                    slot.pending_gpu_consume = True
            finally:
                with self._ring_lock:
                    if slot.generation == gen:
                        slot.target_output = None
                        slot.overflow_planes = None
                        slot.future = None
                        slot.state = PLESlotState.FREE

        def finalize_prefetch(
            self,
            total_tokens: int,
            *,
            output: Any | None = None,
            copy_to_static_output: bool = True,
        ) -> Any:
            with self._ring_lock:
                if not self._inflight_slots:
                    raise RuntimeError(
                        "BitLoom tiered PLE finalize requires prior start_prefetch()"
                    )
                head_idx, _head_gen = self._inflight_slots[0]
                head_slot = self._slots[head_idx]
                pending_dev = head_slot.device
                preset_out = head_slot.target_output

            if output is None:
                if preset_out is not None and int(preset_out.shape[0]) >= total_tokens:
                    output = preset_out[:total_tokens]
                elif (
                    not copy_to_static_output
                    and not self._nvfp4
                    and self._lookup_dtype == self.weight.dtype
                    and total_tokens <= head_slot.weight_staging.shape[0]
                    and head_slot.weight_staging.device == pending_dev
                ):
                    output = head_slot.weight_staging[:total_tokens].flatten(-2)
                elif (
                    total_tokens <= self._output_buffer.shape[0]
                    and self._output_buffer.device == pending_dev
                ):
                    output = self._output_buffer[:total_tokens]
                else:
                    output = torch.empty(
                        (total_tokens, self._num_ngram_heads * int(embedding_dim)),
                        dtype=self._lookup_dtype,
                        device=pending_dev,
                    )
            self._finalize_prefetch(output)
            return output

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
                    slot.target_output = None
                    slot.overflow_planes = None
                    slot.future = None
                    slot.state = PLESlotState.FREE
            self._store.close()

    return _BitLoomQwen4TieredEmbedding()
