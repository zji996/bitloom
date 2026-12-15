"""W072 regression tests for Qwen4 PLE multi-slot pinned ring & Optane KV preadv/QoS/lease/SWA.

Covers:
1. ``engram_tier.py``:
   - ``EngramTierPolicy.num_prefetch_slots`` (default 2, valid 2..4, env parsing & bounds).
   - Multi-slot pinned ring state machine (``FREE -> IDS_PENDING -> CPU_GATHER -> H2D_PENDING
     -> READY -> COMPUTING -> FREE``), FIFO consumption across 2..4 overlapping prefetches without
     slot overwrite, ring-full guard, ``h2d_done_event`` wait before pinned host reuse, and
     ``gpu_consume_done_event`` synchronization on ``copy_stream``.
   - Zero main-thread ``ev.synchronize()`` on GPU ``ngram_ids`` (D2H event waited on background
     thread) and Scheduler/CPU-known ``start_prefetch_cpu`` / ``schedule_prefetch`` skipping D2H,
     plus ordinary BF16 direct H2D to target output view / zero intermediate GPU staging copy.
   - Lock-free observability hooks ``exposed_wait_us`` and ``prefetch_overlap_stats()``
     (``T_exposed = max(0, T_dataReady - T_consumerReady)``).
   - ``DeepSeekTieredEngramBackend`` TP local index filtering before ``store.fetch_rows`` (zero
     boundary-row fetches when all indices belong to remote TP ranks, exact gather+scatter on
     mixed indices for PACKED ``uint8`` & dequantized ``float32``/``bfloat16``) and multi-slot
     ``background=True`` / ``start_prefetch`` async pipeline.
2. ``optane_kv_tier.py``:
   - ``os.preadv`` zero-copy ``load_block(..., dst=...)``, multi-step short-read loop across iovec
     boundaries, safe fallback when ``os.preadv`` is unavailable, ``load_blocks`` / ``submit_load``
     physical-slot sorting & contiguous interval coalescing (up to ``4 MiB``), unaligned block
     stride padding safety, and multi-worker parallel sharding of a single large prefix job.
   - Read-priority I/O scheduler (reserved read workers preempting concurrent ``submit_store``
     writes + queued P1 loads jumping ahead of queued P3 stores).
   - Byte-level write-back token bucket (``max_write_bytes_per_sec``, ``throttled_store_blocks``,
     ``logical_bytes_written``).
   - ``lookup() -> load()`` bounded Prefix Lease protection & expiration reclamation,
     ``pin_prefix()``, ``lookup_hit_then_load_miss``, ``recoverable_prefix_blocks``, and
     ``should_restore_prefix(num_blocks, est_read_bw_bytes_per_sec, est_recompute_sec)``.
   - Hybrid-attention SWA & ephemeral draft write-back admission filter (``admit_block``,
     ``submit_store(..., attention_kind=..., is_within_swa_window=..., skip_stale_swa_writes=...)``,
     ``filtered_swa_blocks``, clean ``JobResult`` semantics, and 100% backward compatibility).
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_vllm.engram_tier import (  # noqa: E402
    ENGRAM_PREFETCH_SLOTS_ENV,
    EngramTierPolicy,
    PLESlotState,
    maybe_create_deepseek_engram_backend,
    maybe_create_qwen4_ple_embedding,
)
from bitloom_vllm.optane_kv_tier import (  # noqa: E402
    LookupResult,
    OptaneKVSlotPool,
    OptaneSecondaryTierManager,
    TransferJob,
    should_restore_prefix,
)

KIB = 1024
MIB = 1 << 20
GIB = 1 << 30


def _make_mock_optane_env(tmp_path: Path, mount_dir: Path) -> tuple[Path, Path]:
    mount_dir.mkdir(parents=True, exist_ok=True)
    real_mount = os.path.realpath(str(mount_dir))
    sys_block = tmp_path / "mock_sys_block"
    dev_dir = sys_block / "nvme0n1"
    (dev_dir / "device").mkdir(parents=True, exist_ok=True)
    (dev_dir / "queue").mkdir(parents=True, exist_ok=True)
    (dev_dir / "device" / "model").write_text("INTEL SSDPE21K375GA\n", encoding="utf-8")
    (dev_dir / "queue" / "rotational").write_text("0\n", encoding="utf-8")
    proc_mounts = tmp_path / "mock_proc_mounts"
    proc_mounts.write_text(
        f"/dev/nvme0n1 {real_mount} ext4 rw,relatime 0 0\n",
        encoding="utf-8",
    )
    return sys_block, proc_mounts


def _build_stream_aware_fake_torch() -> Any:
    """NumPy-backed CUDA fake ``torch`` tracking streams, events, and thread IDs of sync calls."""
    tls = threading.local()

    class _DType:
        def __init__(self, name: str, np_dtype: Any, itemsize: int) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    uint8 = _DType("uint8", np.uint8, 1)
    int32 = _DType("int32", np.int32, 4)
    int64 = _DType("int64", np.int64, 8)
    float32 = _DType("float32", np.float32, 4)
    bfloat16 = _DType("bfloat16", np.uint16, 2)
    float8_e4m3fn = _DType("float8_e4m3fn", np.uint8, 1)

    def _decode_fp8_e4m3fn(u8: np.ndarray) -> np.ndarray:
        b = u8.astype(np.uint32)
        sign = np.where((b >> 7) != 0, -1.0, 1.0).astype(np.float32)
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        normal = sign * np.ldexp(1.0 + mant.astype(np.float32) / 8.0, exp.astype(np.int32) - 7)
        subnormal = sign * np.ldexp(mant.astype(np.float32) / 8.0, -6)
        out = np.where(exp == 0, subnormal, normal).astype(np.float32)
        return np.where((exp == 0x0F) & (mant == 0x07), np.float32(np.nan), out)

    def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        u32 = arr.astype(np.float32).view(np.uint32)
        bias = ((u32 >> 16) & 1) + 0x7FFF
        return ((u32 + bias) >> 16).astype(np.uint16)

    def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
        u32 = arr.astype(np.uint32) << 16
        return u32.view(np.float32)

    class _Device:
        def __init__(self, spec: Any = "cpu") -> None:
            self.type = spec.type if isinstance(spec, _Device) else str(spec).split(":")[0]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _Device) and self.type == other.type

    class _FakeStream:
        def __init__(self, name: str = "stream", device: Any = None) -> None:
            self.name = name
            self.device = device
            self.waited_events: list[_FakeEvent] = []
            self.copy_ops: list[tuple[int, int, bool]] = []

        def wait_event(self, ev: _FakeEvent) -> None:
            self.waited_events.append(ev)

    default_stream = _FakeStream("default_compute_stream")
    created_streams: list[_FakeStream] = []
    created_events: list[_FakeEvent] = []

    def _current_stream() -> _FakeStream:
        return getattr(tls, "active_stream", default_stream)

    class _FakeEvent:
        def __init__(self) -> None:
            self.record_calls: list[tuple[_FakeStream, int]] = []
            self.sync_thread_ids: list[int] = []
            self.on_synchronize: Any = None
            created_events.append(self)

        def record(self, stream: Any = None) -> None:
            st = _current_stream() if stream is None else stream
            self.record_calls.append((st, threading.get_ident()))

        def synchronize(self) -> None:
            self.sync_thread_ids.append(threading.get_ident())
            if callable(self.on_synchronize):
                self.on_synchronize()

    class _Tensor:
        def __init__(
            self,
            arr: np.ndarray,
            dtype: _DType,
            device: Any = "cpu",
            *,
            pinned: bool = False,
        ) -> None:
            self._arr = arr
            self.dtype = dtype
            self.device = device if isinstance(device, _Device) else _Device(device)
            self._pinned = bool(pinned)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        @property
        def is_cuda(self) -> bool:
            return self.device.type == "cuda"

        def is_pinned(self) -> bool:
            return self._pinned

        def data_ptr(self) -> int:
            return int(self._arr.ctypes.data)

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return self.dtype.itemsize

        def detach(self) -> _Tensor:
            return self

        def contiguous(self) -> _Tensor:
            if self._arr.flags["C_CONTIGUOUS"]:
                return self
            return _Tensor(
                np.ascontiguousarray(self._arr),
                self.dtype,
                self.device,
                pinned=self._pinned,
            )

        def cpu(self) -> _Tensor:
            return self.to("cpu")

        def numpy(self) -> np.ndarray:
            return self._arr

        def unsqueeze(self, dim: int) -> _Tensor:
            return _Tensor(
                np.expand_dims(self._arr, axis=dim),
                self.dtype,
                self.device,
                pinned=self._pinned,
            )

        def view(self, *args: Any) -> _Tensor:
            if len(args) == 1 and isinstance(args[0], _DType):
                target = args[0]
                base = np.ascontiguousarray(self._arr)
                return _Tensor(
                    base.view(target.np_dtype),
                    target,
                    self.device,
                    pinned=self._pinned,
                )
            return _Tensor(self._arr.reshape(*args), self.dtype, self.device, pinned=self._pinned)

        def reshape(self, *args: Any) -> _Tensor:
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            return _Tensor(self._arr.reshape(shape), self.dtype, self.device, pinned=self._pinned)

        def flatten(self, start_dim: int = 0) -> _Tensor:
            if start_dim < 0:
                start_dim += self.ndim
            new_shape = (*self.shape[:start_dim], -1)
            return _Tensor(
                self._arr.reshape(new_shape),
                self.dtype,
                self.device,
                pinned=self._pinned,
            )

        def to(self, *args: Any, **kwargs: Any) -> _Tensor:
            target_dev = kwargs.get("device", self.device)
            target_dtype = kwargs.get("dtype", self.dtype)
            for a in args:
                if isinstance(a, _DType):
                    target_dtype = a
                else:
                    target_dev = _Device(a)
            arr = self._arr
            if target_dtype is not self.dtype:
                if self.dtype is float8_e4m3fn and target_dtype is float32:
                    arr = _decode_fp8_e4m3fn(arr)
                elif self.dtype is float32 and target_dtype is bfloat16:
                    arr = _f32_to_bf16_u16(arr)
                elif self.dtype is bfloat16 and target_dtype is float32:
                    arr = _bf16_u16_to_f32(arr)
                elif self.dtype is int32 and target_dtype is float32:
                    arr = arr.astype(np.float32)
                else:
                    arr = arr.astype(target_dtype.np_dtype)
            return _Tensor(arr.copy(), target_dtype, target_dev)

        def copy_(self, src: _Tensor, non_blocking: bool = False) -> _Tensor:
            st = _current_stream()
            st.copy_ops.append((src.data_ptr(), self.data_ptr(), bool(non_blocking)))
            converted = src if src.dtype is self.dtype else src.to(dtype=self.dtype)
            self._arr[...] = converted._arr
            return self

        def zero_(self) -> _Tensor:
            self._arr[...] = 0
            return self

        def __getitem__(self, item: Any) -> _Tensor:
            return _Tensor(self._arr[item], self.dtype, self.device, pinned=self._pinned)

        def __sub__(self, other: Any) -> _Tensor:
            rhs = other._arr if isinstance(other, _Tensor) else other
            return _Tensor(self._arr - rhs, self.dtype, self.device)

        def __mul__(self, other: Any) -> _Tensor:
            rhs = other._arr if isinstance(other, _Tensor) else other
            return _Tensor((self._arr * rhs).astype(self._arr.dtype), self.dtype, self.device)

        def __lshift__(self, bits: int) -> _Tensor:
            return _Tensor(self._arr << bits, self.dtype, self.device)

    def _make_stream(device: Any = None) -> _FakeStream:
        s = _FakeStream(f"copy_stream_{len(created_streams)}", device=device)
        created_streams.append(s)
        return s

    @contextmanager
    def _stream_ctx(s: _FakeStream) -> Any:
        prev = getattr(tls, "active_stream", default_stream)
        tls.active_stream = s
        try:
            yield s
        finally:
            tls.active_stream = prev

    @contextmanager
    def _device_ctx(_dev: Any) -> Any:
        yield

    fake = types.ModuleType("torch")
    fake.uint8 = uint8  # type: ignore[attr-defined]
    fake.int32 = int32  # type: ignore[attr-defined]
    fake.long = int64  # type: ignore[attr-defined]
    fake.float32 = float32  # type: ignore[attr-defined]
    fake.bfloat16 = bfloat16  # type: ignore[attr-defined]
    fake.float8_e4m3fn = float8_e4m3fn  # type: ignore[attr-defined]
    fake.Tensor = _Tensor  # type: ignore[attr-defined]
    fake.device = _Device  # type: ignore[attr-defined]

    def _empty(*shape: Any, dtype: _DType = float32, device: Any = "cpu", pin_memory: bool = False):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return _Tensor(
            np.zeros(dims, dtype=dtype.np_dtype),
            dtype,
            device,
            pinned=pin_memory,
        )

    def _from_numpy(arr: np.ndarray) -> _Tensor:
        dmap = {
            np.dtype(np.uint8): uint8,
            np.dtype(np.int32): int32,
            np.dtype(np.int64): int64,
            np.dtype(np.uint16): bfloat16,
            np.dtype(np.float32): float32,
        }
        return _Tensor(arr, dmap[arr.dtype], "cpu")

    fake.empty = _empty  # type: ignore[attr-defined]
    fake.zeros = _empty  # type: ignore[attr-defined]
    fake.arange = lambda n, dtype=int64, device="cpu": _Tensor(  # type: ignore[attr-defined]
        np.arange(n, dtype=dtype.np_dtype), dtype, device
    )
    fake.from_numpy = _from_numpy  # type: ignore[attr-defined]
    fake.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_current_stream_capturing=lambda: False,
        current_stream=_current_stream,
        default_stream=default_stream,
        created_streams=created_streams,
        created_events=created_events,
        Event=_FakeEvent,
        Stream=_make_stream,
        stream=_stream_ctx,
        device=_device_ctx,
    )
    return fake


# ---------------------------------------------------------------------------
# 1. engram_tier.py — Qwen4 PLE Multi-Slot Pinned Ring & Scheduler Prefetch
# ---------------------------------------------------------------------------


def test_engram_policy_num_prefetch_slots_bounds_and_env() -> None:
    pol_default = EngramTierPolicy.from_env({"VLLM_BITLOOM_ENGRAM_TIER": "ram"})
    assert pol_default.num_prefetch_slots == 2

    for n in (2, 3, 4):
        pol = EngramTierPolicy.from_env(
            {"VLLM_BITLOOM_ENGRAM_TIER": "ram", ENGRAM_PREFETCH_SLOTS_ENV: str(n)}
        )
        assert pol.num_prefetch_slots == n

    for bad in ("0", "1", "5", "-2", "abc"):
        with pytest.raises(ValueError, match="PREFETCH_SLOTS|num_prefetch_slots"):
            EngramTierPolicy.from_env(
                {"VLLM_BITLOOM_ENGRAM_TIER": "ram", ENGRAM_PREFETCH_SLOTS_ENV: bad}
            )

    for bad_int in (1, 5):
        with pytest.raises(ValueError, match="num_prefetch_slots"):
            EngramTierPolicy(enabled=True, num_prefetch_slots=bad_int)


def test_qwen4_ple_multi_slot_ring_no_overwrite_and_zero_main_thread_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del tmp_path
    fake_torch = _build_stream_aware_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _CudaBF16BasePLE:
        def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            *,
            params_dtype: Any,
            padding_size: int,
            prefix: str,
            embedding_method: Any,
            data_parallel_rank: int = 0,
            reduce_results: bool = True,
        ) -> None:
            del padding_size, prefix, reduce_results
            self.org_vocab_size = num_embeddings
            self.embedding_dim = embedding_dim
            self.params_dtype = params_dtype
            self.embedding_method = embedding_method
            self.tp_rank = 0
            self.data_parallel_rank = data_parallel_rank
            self.weight = fake_torch.empty((0, embedding_dim), dtype=params_dtype, device="cuda")

    class _BF16Method:
        def lookup_dtype(self, layer: Any) -> Any:
            return layer.params_dtype

    env = {"VLLM_BITLOOM_ENGRAM_TIER": "ram", ENGRAM_PREFETCH_SLOTS_ENV: "3"}
    emb = maybe_create_qwen4_ple_embedding(
        base_cls=_CudaBF16BasePLE,
        num_embeddings=16,
        embedding_dim=8,
        params_dtype=fake_torch.bfloat16,
        padding_size=16,
        prefix="layers.0.ple",
        embedding_method=_BF16Method(),
        num_ngram_heads=2,
        max_total_tokens=4,
        env=env,
    )
    assert emb is not None
    main_tid = threading.get_ident()
    try:
        assert emb.num_prefetch_slots == 3
        assert emb.slot_states == (PLESlotState.FREE, PLESlotState.FREE, PLESlotState.FREE)
        assert len(fake_torch.cuda.created_streams) == 1
        copy_stream = fake_torch.cuda.created_streams[0]

        # Populate deterministic BF16 codeword rows: row r has uint16 value (1000 + r * 10 + col)
        table_u16 = (
            1000 + np.arange(16, dtype=np.uint16)[:, None] * 10 + np.arange(8, dtype=np.uint16)
        )
        emb.weight.weight_loader(emb.weight, fake_torch.from_numpy(table_u16), checkpoint_start=0)

        # Queue 3 overlapping GPU-ID prefetches BEFORE calling finalize_prefetch()!
        # Previously slot 1/2 overwrote single _pending_handle and called ev.synchronize() on main.
        ids_b0 = fake_torch.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.int64)).to("cuda")
        ids_b1 = fake_torch.from_numpy(np.array([[5, 6], [7, 8]], dtype=np.int64)).to("cuda")
        ids_b2 = fake_torch.from_numpy(np.array([[9, 10], [11, 12]], dtype=np.int64)).to("cuda")

        emb.start_prefetch(ids_b0, request_id="req-0", batch_epoch=10)
        emb.start_prefetch(ids_b1, request_id="req-1", batch_epoch=11)
        emb.start_prefetch(ids_b2, request_id="req-2", batch_epoch=12)
        assert emb.inflight_count == 3

        # 4th in-flight prefetch on a 3-slot ring MUST fail fast instead of overwriting slot 0!
        with pytest.raises(RuntimeError, match="3 Qwen4 PLE prefetch ring slots"):
            emb.start_prefetch(ids_b0)

        # Consume all 3 slots in FIFO order into distinct output tensors to verify zero overwrite
        out0 = fake_torch.empty((2, 16), dtype=fake_torch.bfloat16, device="cuda")
        out1 = fake_torch.empty((2, 16), dtype=fake_torch.bfloat16, device="cuda")
        out2 = fake_torch.empty((2, 16), dtype=fake_torch.bfloat16, device="cuda")
        emb._finalize_prefetch(out0)
        emb._finalize_prefetch(out1)
        emb._finalize_prefetch(out2)

        assert emb.inflight_count == 0
        assert emb.slot_states == (PLESlotState.FREE, PLESlotState.FREE, PLESlotState.FREE)
        assert np.array_equal(out0.numpy(), table_u16[[[1, 2], [3, 4]]].reshape(2, 16))
        assert np.array_equal(out1.numpy(), table_u16[[[5, 6], [7, 8]]].reshape(2, 16))
        assert np.array_equal(out2.numpy(), table_u16[[[9, 10], [11, 12]]].reshape(2, 16))

        # CRITICAL: Zero CUDA event.synchronize() calls ever executed on the inference main thread!
        for slot in emb._slots:
            assert main_tid not in slot.ids_d2h_event.sync_thread_ids
            assert len(slot.ids_d2h_event.sync_thread_ids) == 1  # waited on background worker!
            assert main_tid not in slot.h2d_done_event.sync_thread_ids

        # Ahead-of-time H2D executed on dedicated copy_stream, and consumer stream waited on event
        assert len(copy_stream.copy_ops) == 3
        assert len(fake_torch.cuda.default_stream.waited_events) >= 3

        # Reuse ring slots in generation 2: verifies background worker waits on prior h2d_done_event
        # before overwriting pinned host_weight_staging, and copy_stream waits on gpu_consume_done.
        ids_b3 = fake_torch.from_numpy(np.array([[13, 14], [15, 0]], dtype=np.int64)).to("cuda")
        emb.start_prefetch(ids_b3)
        out3 = emb.finalize_prefetch(2)
        assert np.array_equal(out3.numpy(), table_u16[[[13, 14], [15, 0]]].reshape(2, 16))
        assert emb._slots[0].generation == 2
        assert len(emb._slots[0].h2d_done_event.sync_thread_ids) == 1
        assert main_tid not in emb._slots[0].h2d_done_event.sync_thread_ids
        assert emb._slots[0].gpu_consume_done_event in copy_stream.waited_events
    finally:
        emb.close()


def test_qwen4_ple_scheduler_cpu_known_direct_h2d_and_overlap_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _build_stream_aware_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _CudaBF16BasePLE:
        def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            *,
            params_dtype: Any,
            padding_size: int,
            prefix: str,
            embedding_method: Any,
            data_parallel_rank: int = 0,
            reduce_results: bool = True,
        ) -> None:
            del padding_size, prefix, reduce_results
            self.org_vocab_size = num_embeddings
            self.embedding_dim = embedding_dim
            self.params_dtype = params_dtype
            self.embedding_method = embedding_method
            self.tp_rank = 0
            self.data_parallel_rank = data_parallel_rank
            self.weight = fake_torch.empty((0, embedding_dim), dtype=params_dtype, device="cuda")

    class _BF16Method:
        def lookup_dtype(self, layer: Any) -> Any:
            return layer.params_dtype

    emb = maybe_create_qwen4_ple_embedding(
        base_cls=_CudaBF16BasePLE,
        num_embeddings=16,
        embedding_dim=4,
        params_dtype=fake_torch.bfloat16,
        padding_size=16,
        prefix="layers.2.ple",
        embedding_method=_BF16Method(),
        num_ngram_heads=2,
        max_total_tokens=4,
        num_prefetch_slots=2,
        env={"VLLM_BITLOOM_ENGRAM_TIER": "ram"},
    )
    assert emb is not None
    try:
        table_u16 = (np.arange(16 * 4, dtype=np.uint16) + 500).reshape(16, 4)
        emb.weight.weight_loader(emb.weight, fake_torch.from_numpy(table_u16), checkpoint_start=0)
        copy_stream = fake_torch.cuda.created_streams[0]

        # 1) Scheduler CPU-known prefetch with 1D token IDs + ngram_fn & direct H2D target output:
        #    - Zero D2H event record or sync!
        #    - Single H2D DMA directly from pinned host_weight_staging into target_out!
        #    - Zero extra GPU staging -> output copy on default compute stream!
        target_out = fake_torch.empty((3, 8), dtype=fake_torch.bfloat16, device="cuda")
        token_ids_1d = np.array([2, 5, 9], dtype=np.int64)
        slot_idx = emb.start_prefetch_cpu(
            token_ids_1d,
            ngram_fn=lambda toks: np.stack([toks, (toks + 1) % 16], axis=1),
            output=target_out,
        )
        assert slot_idx == 0

        # Wait until background gather + early H2D reaches READY before consumer enters finalize
        deadline = time.monotonic() + 2.0
        while emb.slot_states[0] != PLESlotState.READY and time.monotonic() < deadline:
            time.sleep(0.001)
        assert emb.slot_states[0] == PLESlotState.READY

        default_copies_before = len(fake_torch.cuda.default_stream.copy_ops)
        got = emb.finalize_prefetch(3)
        assert got.data_ptr() == target_out.data_ptr()
        # Zero copy_ ops executed on default_stream during finalize!
        assert len(fake_torch.cuda.default_stream.copy_ops) == default_copies_before
        # Zero D2H events ever recorded for CPU-known prefetch!
        assert emb._slots[0].ids_d2h_event.record_calls == []
        expected_ids = np.array([[2, 3], [5, 6], [9, 10]], dtype=np.int64)
        assert np.array_equal(got.numpy(), table_u16[expected_ids].reshape(3, 8))
        # Ahead-of-time completion => T_dataReady < T_consumerReady => exposed_wait_us == 0.0!
        assert emb.exposed_wait_us == 0.0
        assert len(copy_stream.copy_ops) == 1

        # 2) Direct slot GPU view mode (copy_to_static_output=False) also avoids intermediate copy
        emb.schedule_prefetch(np.array([[1, 4], [7, 11]], dtype=np.int64))
        while emb.slot_states[1] != PLESlotState.READY and time.monotonic() < deadline:
            time.sleep(0.001)
        view_out = emb.finalize_prefetch(2, copy_to_static_output=False)
        assert np.array_equal(view_out.numpy(), table_u16[[[1, 4], [7, 11]]].reshape(2, 8))

        # 3) Slow cold gather where consumer arrives BEFORE data is ready -> exposed_wait_us > 0!
        orig_fetch = emb._store.fetch_rows
        fetch_entered = threading.Event()
        release_fetch = threading.Event()

        def _slow_fetch(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
            fetch_entered.set()
            release_fetch.wait(timeout=2.0)
            time.sleep(0.004)
            return orig_fetch(*args, **kwargs)

        emb._store.fetch_rows = _slow_fetch  # type: ignore[method-assign]
        try:
            emb.start_prefetch_cpu(np.array([[0, 15]], dtype=np.int64))
            assert fetch_entered.wait(timeout=2.0)
            # Release background gather slightly after consumer enters finalize_prefetch
            threading.Timer(0.005, release_fetch.set).start()
            out_slow = emb.finalize_prefetch(1)
            assert np.array_equal(out_slow.numpy(), table_u16[[[0, 15]]].reshape(1, 8))
        finally:
            emb._store.fetch_rows = orig_fetch  # type: ignore[method-assign]

        assert emb.exposed_wait_us > 1000.0  # >= 1 ms exposed wait accurately captured!
        ov = emb.prefetch_overlap_stats()
        assert ov.num_slots == 2
        assert ov.completed_lookups == 3
        assert ov.cpu_known_prefetches == 3
        assert ov.gpu_id_prefetches == 0
        assert ov.direct_h2d_lookups >= 2
        assert ov.zero_exposed_lookups == 2
        assert ov.max_exposed_wait_us >= emb.exposed_wait_us
    finally:
        emb.close()


def test_deepseek_tp_local_filter_and_multi_slot_background_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _build_stream_aware_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # Simulate TP rank 1 owning global vocab slice [100, 108) (num_rows=8)
    backend = maybe_create_deepseek_engram_backend(
        table_id="ds_tp_rank1",
        num_rows=8,
        dim=32,
        block_size=32,
        vocab_start_idx=100,
        head_start=1,
        part_n_hash_cols=2,
        env={"VLLM_BITLOOM_ENGRAM_TIER": "ram", ENGRAM_PREFETCH_SLOTS_ENV: "2"},
    )
    assert backend is not None
    main_tid = threading.get_ident()
    try:
        # Row 0 (global 100): weight=2.0 (0x40), scale=2.0 (128) -> dequant 4.0
        # Row 3 (global 103): weight=1.0 (0x38), scale=1.0 (127) -> dequant 1.0
        # Row 7 (global 107): weight=2.0 (0x40), scale=0 (exact 0.0f!)
        w_mat = np.full((8, 32), 0x38, dtype=np.uint8)
        w_mat[0] = 0x40
        w_mat[7] = 0x40
        s_mat = np.full((8, 1), 127, dtype=np.uint8)
        s_mat[0] = 128
        s_mat[7] = 0
        backend.store.write_rows("weight", 0, w_mat)
        backend.store.write_rows("weight_scale_inv", 0, s_mat)
        backend.store.finalize_writes()

        fetched_queries: list[list[int]] = []
        orig_fetch = backend.store.fetch_rows

        def _spy_fetch(row_ids: Any, plane_names: Any = None) -> dict[str, np.ndarray]:
            fetched_queries.append(np.asarray(row_ids, dtype=np.int64).tolist())
            return orig_fetch(row_ids, plane_names)

        backend.store.fetch_rows = _spy_fetch  # type: ignore[method-assign]

        # 1) 100% remote TP rank indices (< 100 or >= 108) -> ZERO calls to store.fetch_rows!
        remote_only = fake_torch.from_numpy(
            np.array([[0, 12, 99], [5, 108, 999]], dtype=np.int64)
        ).to("cuda")
        out_remote = fake_torch.from_numpy(np.full((2, 3, 32), 77.0, dtype=np.float32)).to("cuda")
        backend.lookup(remote_only, out_remote, background=False)
        assert fetched_queries == []  # Boundary rows 0 and 7 were NEVER spuriously fetched!
        assert np.all(out_remote.numpy() == 0.0)

        # 2) Mixed TP indices: only local row 3 (global 103) & local row 7 (global 107) fetched!
        mixed_ids = fake_torch.from_numpy(np.array([[0, 50, 103], [0, 107, 500]], dtype=np.int64))
        out_mixed = fake_torch.from_numpy(np.full((2, 3, 32), 9.0, dtype=np.float32))
        backend.lookup(mixed_ids, out_mixed, background=False)
        assert fetched_queries == [[3, 7]]
        got_f32 = out_mixed.numpy()
        assert np.all(got_f32[0, 0] == 0.0)  # global 50 -> remote rank -> 0.0
        assert np.all(got_f32[0, 1] == 1.0)  # global 103 -> local 3 -> 1.0
        assert np.all(got_f32[1, 0] == 0.0)  # global 107 -> local 7 (UE8M0 scale 0 -> 0.0f)
        assert np.all(got_f32[1, 1] == 0.0)  # global 500 -> remote rank -> 0.0
        assert np.all(got_f32[:, 2, :] == 0.0)  # trailing column zeroed

        # 3) Multi-slot background=True async pipeline on CUDA without main-thread synchronize()
        fetched_queries.clear()
        bg_ids_0 = fake_torch.from_numpy(np.array([[0, 100, 10], [0, 20, 103]], dtype=np.int64)).to(
            "cuda"
        )
        bg_ids_1 = fake_torch.from_numpy(np.array([[0, 103, 100], [0, 5, 8]], dtype=np.int64)).to(
            "cuda"
        )
        bg_out_0 = fake_torch.from_numpy(np.full((2, 2, 33), 0xFF, dtype=np.uint8)).to("cuda")
        bg_out_1 = fake_torch.from_numpy(np.full((2, 2, 33), 0xFF, dtype=np.uint8)).to("cuda")

        backend.lookup(bg_ids_0, bg_out_0, background=True)
        backend.lookup(bg_ids_1, bg_out_1, background=True)

        # Finalize both background slots FIFO
        res0 = backend.finalize_prefetch()
        res1 = backend.finalize_prefetch()
        assert res0 is bg_out_0 and res1 is bg_out_1
        assert backend.slot_states == (PLESlotState.FREE, PLESlotState.FREE)

        # Verify zero main-thread D2H event syncs on background=True
        for slot in backend._slots:
            if slot.ids_d2h_event is not None:
                assert main_tid not in slot.ids_d2h_event.sync_thread_ids

        # Verify PACKED uint8 outputs for both overlapping background slots
        p0 = bg_out_0.numpy()
        assert np.all(p0[0, 0, :32] == 0x40) and p0[0, 0, 32] == 128  # global 100 -> local 0
        assert np.all(p0[0, 1, :] == 0)  # global 10 -> remote
        assert np.all(p0[1, 0, :] == 0)  # global 20 -> remote
        assert np.all(p0[1, 1, :32] == 0x38) and p0[1, 1, 32] == 127  # global 103 -> local 3

        p1 = bg_out_1.numpy()
        assert np.all(p1[0, 0, :32] == 0x38) and p1[0, 0, 32] == 127  # global 103 -> local 3
        assert np.all(p1[0, 1, :32] == 0x40) and p1[0, 1, 32] == 128  # global 100 -> local 0
        assert np.all(p1[1, :, :] == 0)  # global 5, 8 -> remote

        # 4) Fire-and-forget lookup(..., background=True) auto-retires oldest slot on wrap-around
        for _ in range(5):
            backend.lookup(bg_ids_0, bg_out_0, background=True)
        assert backend.prefetch_overlap_stats().completed_lookups == 2
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# 2. optane_kv_tier.py — preadv Zero-Copy, Short-Read, Coalescing & Sharding
# ---------------------------------------------------------------------------


def test_optane_preadv_short_reads_fallback_and_contiguous_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_preadv"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096

    with OptaneKVSlotPool(
        optane_dir,
        block_size_bytes=block_sz,
        num_slots=8,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as pool:
        payloads = [
            bytes(((idx * 37 + byte_i) & 0xFF) for byte_i in range(block_sz)) for idx in range(6)
        ]
        # Store k0..k5 sequentially into physical slots 0..5
        for idx, data in enumerate(payloads):
            assert pool.store_block(f"k{idx}".encode(), data) == idx

        # 1) load_block(..., dst=...) MUST use os.preadv directly and NEVER call os.pread!
        def _forbid_pread(*_a: Any, **_kw: Any) -> bytes:
            raise AssertionError("load_block with dst must use os.preadv zero-copy, not os.pread")

        monkeypatch.setattr(os, "pread", _forbid_pread)
        single_dst = bytearray(block_sz)
        assert pool.load_block(b"k2", dst=single_dst) is single_dst
        assert bytes(single_dst) == payloads[2]
        monkeypatch.undo()

        # 2) Coalesced load_blocks with out-of-order logical keys [k3, k0, k2, k1] (slots 3,0,2,1)
        #    sorts by physical slot (0,1,2,3) and executes a SINGLE os.preadv scatter call, even
        #    under arbitrary multi-step short reads across buffer boundaries!
        preadv_calls: list[tuple[int, int]] = []
        real_preadv = os.preadv

        def _short_preadv(fd: int, buffers: Any, offset: int) -> int:
            preadv_calls.append((len(buffers), offset))
            # Force 1500-byte short reads to cross 4096-byte buffer boundaries mid-iovec!
            total_cap = sum(len(memoryview(b)) for b in buffers)
            capped_need = min(total_cap, 1500)
            sliced: list[memoryview] = []
            rem = capped_need
            for b in buffers:
                mv = memoryview(b).cast("B")
                if rem <= 0:
                    break
                take = min(len(mv), rem)
                sliced.append(mv[:take])
                rem -= take
            return real_preadv(fd, sliced, offset)

        monkeypatch.setattr(os, "preadv", _short_preadv)
        dsts_4 = [bytearray(block_sz) for _ in range(4)]
        hits = pool.load_blocks([b"k3", b"k0", b"k2", b"k1"], dsts_4)
        assert hits == [True, True, True, True]
        assert bytes(dsts_4[0]) == payloads[3]
        assert bytes(dsts_4[1]) == payloads[0]
        assert bytes(dsts_4[2]) == payloads[2]
        assert bytes(dsts_4[3]) == payloads[1]
        # First preadv call started at physical offset 0 with all 4 views coalesced, followed by
        # short-read continuation calls advancing offset by 1500 B each!
        assert preadv_calls[0] == (4, 0)
        assert len(preadv_calls) == 11  # ceil(16384 / 1500) == 11 short-read iterations
        assert pool.stats().merged_read_blocks == 4
        monkeypatch.undo()

        # 3) Platform fallback when os.preadv is unavailable
        monkeypatch.delattr(os, "preadv", raising=False)
        fb_dsts = [bytearray(block_sz), bytearray(block_sz)]
        assert pool.load_blocks([b"k4", b"k5"], fb_dsts) == [True, True]
        assert bytes(fb_dsts[0]) == payloads[4]
        assert bytes(fb_dsts[1]) == payloads[5]
        monkeypatch.undo()

    # 4) Unaligned block_size_bytes (1000 B < 4096 B stride) merges safely with discard pad views
    with OptaneKVSlotPool(
        optane_dir,
        block_size_bytes=1000,
        num_slots=4,
        pool_filename="unaligned.bin",
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as upool:
        u0 = b"A" * 1000
        u1 = b"B" * 1000
        upool.store_block(b"u0", u0)
        upool.store_block(b"u1", u1)
        udsts = [bytearray(1000), bytearray(1000)]
        assert upool.load_blocks([b"u1", b"u0"], udsts) == [True, True]
        assert bytes(udsts[0]) == u1 and bytes(udsts[1]) == u0


def test_optane_large_prefix_single_job_parallel_multi_worker_sharding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_sharded_load"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    n_blocks = 8
    primary_buf = np.zeros((n_blocks * 2, block_sz), dtype=np.uint8)
    for i in range(n_blocks):
        primary_buf[i] = i + 11

    # Set max_merge_read_bytes = 2 * block_sz so an 8-block contiguous prefix splits into 4 runs
    # that fan out in parallel across 4 workers inside a SINGLE submit_load TransferJob!
    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        num_slots=n_blocks,
        n_io_workers=4,
        max_merge_read_bytes=2 * block_sz,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        keys = [f"pref_{i}".encode() for i in range(n_blocks)]
        mgr.submit_store(
            TransferJob(
                job_id=1,
                keys=keys,
                chunk_ids=list(range(n_blocks)),
                is_promotion=False,
            )
        )
        mgr.drain_jobs()
        _ = list(mgr.get_finished_jobs())

        # Barrier of 4 threads inside os.preadv proves a SINGLE submit_load job utilizes 4 workers
        # concurrently (would BrokenBarrierError if single-job serial)!
        barrier = threading.Barrier(4, timeout=4.0)
        worker_tids: set[int] = set()
        tid_lock = threading.Lock()
        real_preadv = os.preadv

        def _parallel_preadv(fd: int, buffers: Any, offset: int) -> int:
            with tid_lock:
                worker_tids.add(threading.get_ident())
            barrier.wait()
            return real_preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", _parallel_preadv)
        mgr.submit_load(
            TransferJob(
                job_id=2,
                keys=keys,
                chunk_ids=list(range(n_blocks, 2 * n_blocks)),
                is_promotion=True,
            )
        )
        mgr.drain_jobs()
        res = list(mgr.get_finished_jobs())
        assert len(res) == 1 and res[0].job_id == 2 and res[0].success is True
        assert res[0].transfer_bytes == n_blocks * block_sz
        assert len(worker_tids) == 4
        assert np.array_equal(primary_buf[n_blocks:], primary_buf[:n_blocks])
    finally:
        monkeypatch.undo()
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 3. optane_kv_tier.py — Read Priority, Write Token Bucket, Lease & SWA Filter
# ---------------------------------------------------------------------------


def test_optane_read_priority_preempts_concurrent_write_flood(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_read_prio"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.arange(16 * block_sz, dtype=np.uint8).reshape(16, block_sz)

    # 4 total I/O workers with 1 reserved read worker (3 general rw workers + 1 dedicated ro worker)
    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        num_slots=16,
        n_io_workers=4,
        reserved_read_workers=1,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        # Pre-populate hot Agent prefix block before starting write flood
        mgr.store_block(b"agent_hot_prefix", bytes(primary_buf[0]))

        # Flood 8 slow write-back jobs: 3 occupy all general workers mid-pwrite, 5 sit queued
        all_general_busy = threading.Event()
        release_writes = threading.Event()
        entered_pwrite = 0
        entered_lock = threading.Lock()
        completion_order: list[int] = []
        order_lock = threading.Lock()
        real_pwrite = os.pwrite

        def _slow_pwrite(fd: int, data: Any, offset: int) -> int:
            nonlocal entered_pwrite
            with entered_lock:
                entered_pwrite += 1
                if entered_pwrite >= 3:
                    all_general_busy.set()
            assert release_writes.wait(timeout=5.0)
            return real_pwrite(fd, data, offset)

        monkeypatch.setattr(os, "pwrite", _slow_pwrite)
        for jid in range(10, 18):
            mgr.submit_store(
                TransferJob(
                    job_id=jid,
                    keys=[f"flood_store_{jid}".encode()],
                    chunk_ids=[1],
                    is_promotion=False,
                )
            )

        # Wait until all 3 general workers are actively blocked inside _slow_pwrite
        assert all_general_busy.wait(timeout=4.0)

        # Submit P1 Agent prefix load (job_id=999): MUST complete IMMEDIATELY on the reserved read
        # worker WHILE all general workers are still blocked in _slow_pwrite!
        primary_buf[15] = 0
        mgr.submit_load(
            TransferJob(
                job_id=999,
                keys=[b"agent_hot_prefix"],
                chunk_ids=[15],
                is_promotion=True,
            )
        )
        deadline = time.monotonic() + 2.0
        load_done = None
        while time.monotonic() < deadline:
            for item in mgr.get_finished_jobs():
                with order_lock:
                    completion_order.append(item.job_id)
                if item.job_id == 999:
                    load_done = item
            if load_done is not None:
                break
            time.sleep(0.002)

        assert load_done is not None and load_done.success is True
        assert completion_order == [999]  # Completed BEFORE any of the 8 blocked store jobs!
        assert np.array_equal(primary_buf[15], primary_buf[0])

        release_writes.set()
        mgr.drain_jobs()
        rest = list(mgr.get_finished_jobs())
        assert len(rest) == 8 and all(r.success for r in rest)
    finally:
        monkeypatch.undo()
        mgr.shutdown()


def test_optane_write_token_bucket_throttling_and_byte_accounting(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_throttle"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.full((6, block_sz), 0x3C, dtype=np.uint8)

    # Burst = 1 block (4 KiB), rate = 200 KiB/s (~20 ms per extra 4 KiB block)
    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        num_slots=6,
        n_io_workers=2,
        max_write_bytes_per_sec=200 * KIB,
        write_burst_bytes=block_sz,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        t0 = time.monotonic()
        mgr.submit_store(
            TransferJob(
                job_id=1,
                keys=[b"tb_0", b"tb_1", b"tb_2"],
                chunk_ids=[0, 1, 2],
                is_promotion=False,
            )
        )
        mgr.drain_jobs()
        elapsed = time.monotonic() - t0
        res = list(mgr.get_finished_jobs())
        assert len(res) == 1 and res[0].success is True
        # First block consumes 4 KiB burst; blocks 2 & 3 are throttled (~40 ms total)
        assert mgr.throttled_store_blocks == 2
        assert elapsed >= 0.025
        assert mgr.logical_bytes_written == 3 * block_sz
        assert mgr.physical_bytes_written == 3 * block_sz

        # Duplicate store of already-resident blocks is deduplicated BEFORE token bucket!
        prev_throttled = mgr.throttled_store_blocks
        mgr.submit_store(
            TransferJob(
                job_id=2,
                keys=[b"tb_0", b"tb_1"],
                chunk_ids=[0, 1],
                is_promotion=False,
            )
        )
        mgr.drain_jobs()
        _ = list(mgr.get_finished_jobs())
        assert mgr.throttled_store_blocks == prev_throttled
        assert mgr.logical_bytes_written == 3 * block_sz
    finally:
        mgr.shutdown()


def test_optane_prefix_lease_protection_expiry_and_restore_cost_helper(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_lease"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.zeros((8, block_sz), dtype=np.uint8)
    for i in range(8):
        primary_buf[i] = 0x10 + i

    now_val = [100.0]

    def _fake_clock() -> float:
        return now_val[0]

    # 4-slot pool with max_lease_ratio=0.5 -> at most 2 slots leased at once (never starves writes!)
    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        num_slots=4,
        n_io_workers=2,
        prefix_lease_seconds=5.0,
        max_lease_ratio=0.5,
        clock_fn=_fake_clock,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        # Fill all 4 slots with p0, p1, p2, p3 (p0 and p1 are oldest LRU!)
        for i in range(4):
            mgr.store_block(f"p{i}".encode(), bytes(primary_buf[i]))

        # 1) lookup(p0) & lookup(p1) grant 5.0s leases on oldest LRU slots p0 & p1
        ctx = mgr.on_new_request(None)
        assert mgr.lookup(b"p0", ctx) == LookupResult.HIT
        assert mgr.lookup(b"p1", ctx) == LookupResult.HIT
        assert mgr.recoverable_prefix_blocks == 2
        assert getattr(ctx, "recoverable_prefix_blocks", 0) == 2
        assert mgr.stats().active_leases == 2

        # 3rd lookup(p2) still returns HIT, but active_leases stays bounded at max_lease_slots == 2!
        assert mgr.lookup(b"p2", ctx) == LookupResult.HIT
        assert mgr.stats().active_leases == 2

        # Concurrent write-backs w0 & w1 arrive BEFORE submit_load([p0, p1]):
        # Because p0 & p1 hold active leases, LRU eviction skips p0 & p1 and evicts p2 & p3!
        mgr.store_block(b"w0", bytes(primary_buf[4]))
        mgr.store_block(b"w1", bytes(primary_buf[5]))
        assert mgr.pool.contains(b"p0") and mgr.pool.contains(b"p1")
        assert not mgr.pool.contains(b"p2") and not mgr.pool.contains(b"p3")

        # Now submit_load([p0, p1]) succeeds with ZERO lookup_hit_then_load_miss, and frees leases!
        primary_buf[6] = 0
        primary_buf[7] = 0
        mgr.submit_load(
            TransferJob(job_id=10, keys=[b"p0", b"p1"], chunk_ids=[6, 7], is_promotion=True)
        )
        mgr.drain_jobs()
        r10 = list(mgr.get_finished_jobs())
        assert len(r10) == 1 and r10[0].success is True
        assert np.array_equal(primary_buf[6], primary_buf[0])
        assert np.array_equal(primary_buf[7], primary_buf[1])
        assert mgr.lookup_hit_then_load_miss == 0
        assert mgr.stats().active_leases == 0

        # Meanwhile p2 WAS reported as HIT earlier (unleased due to 50% cap) and got evicted ->
        # loading p2 accurately increments lookup_hit_then_load_miss!
        mgr.submit_load(TransferJob(job_id=11, keys=[b"p2"], chunk_ids=[6], is_promotion=True))
        mgr.drain_jobs()
        r11 = list(mgr.get_finished_jobs())
        assert len(r11) == 1 and r11[0].success is False
        assert mgr.lookup_hit_then_load_miss == 1

        # 2) pin_prefix() leases contiguous prefix [p0, p1] (stops at missing p2 -> returns 2),
        #    and after > 5.0 s lease expiration, slots are automatically reclaimable!
        assert mgr.pin_prefix([b"p0", b"p1", b"p2"]) == 2
        assert mgr.stats().active_leases == 2
        now_val[0] += 5.1  # Advance past 5.0 s lease TTL
        assert mgr.stats().active_leases == 0
        assert mgr.stats().lease_expirations >= 2
        # New writes can now evict expired p0 & p1
        mgr.store_block(b"after_exp_0", bytes(primary_buf[2]))
        mgr.store_block(b"after_exp_1", bytes(primary_buf[3]))
        mgr.store_block(b"after_exp_2", bytes(primary_buf[4]))
        mgr.store_block(b"after_exp_3", bytes(primary_buf[5]))
        assert not mgr.pool.contains(b"p0")

        # 3) should_restore_prefix cost decision helper (T_read + T_h2d < T_recompute)
        #    2048 blocks * 256 KiB = 512 MiB:
        #    At 3 GiB/s Optane read (~0.167 s) + 24 GiB/s H2D (~0.021 s) = ~0.188 s:
        assert should_restore_prefix(2048, 3.0 * GIB, est_recompute_sec=0.45) is True
        assert should_restore_prefix(2048, 3.0 * GIB, est_recompute_sec=0.10) is False
        assert should_restore_prefix(0, 3.0 * GIB, est_recompute_sec=1.0) is False
        assert mgr.should_restore_prefix(16, 2.0 * GIB, est_recompute_sec=0.01) is True
    finally:
        mgr.shutdown()


def test_optane_hybrid_swa_and_draft_write_filtering_and_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_swa_filter"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.arange(8 * block_sz, dtype=np.uint8).reshape(8, block_sz)

    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        num_slots=8,
        n_io_workers=2,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        # Unit checks on admit_block()
        assert mgr.admit_block(b"k") is True  # Default no metadata -> 100% compatible!
        assert mgr.admit_block(b"k", attention_kind="full", is_within_swa_window=False) is True
        assert mgr.admit_block(b"k", attention_kind="swa", is_within_swa_window=True) is True
        assert mgr.admit_block(b"k", attention_kind="swa", is_within_swa_window=False) is False
        assert mgr.admit_block(b"k", attention_kind="draft") is False
        assert mgr.admit_block(b"k", attention_kind="mamba") is True
        assert (
            mgr.admit_block(
                b"k",
                attention_kind="swa",
                is_within_swa_window=False,
                skip_stale_swa_writes=False,
            )
            is True
        )

        pwrite_count = 0
        real_pwrite = os.pwrite

        def _count_pwrite(fd: int, data: Any, offset: int) -> int:
            nonlocal pwrite_count
            pwrite_count += 1
            return real_pwrite(fd, data, offset)

        monkeypatch.setattr(os, "pwrite", _count_pwrite)

        # 1) 100% stale SWA job skipped at admission: 0 pwrite syscalls, clean JobResult!
        mgr.submit_store(
            TransferJob(
                job_id=1,
                keys=[b"swa_old_0", b"swa_old_1", b"swa_old_2"],
                chunk_ids=[0, 1, 2],
                is_promotion=False,
            ),
            attention_kind="swa",
            is_within_swa_window=False,
        )
        # 2) Ephemeral draft job via req_context metadata also skipped cleanly
        draft_ctx = SimpleNamespace(attention_kind="draft")
        mgr.submit_store(
            TransferJob(
                job_id=2,
                keys=[b"draft_0"],
                chunk_ids=[3],
                is_promotion=False,
                req_context=draft_ctx,
            )
        )
        mgr.drain_jobs()
        res_skipped = {r.job_id: r for r in mgr.get_finished_jobs()}
        assert res_skipped[1].success is True and res_skipped[1].transfer_bytes == 0
        assert res_skipped[2].success is True and res_skipped[2].transfer_bytes == 0
        assert pwrite_count == 0
        assert mgr.filtered_swa_blocks == 4
        assert mgr.logical_bytes_written == 0

        # 3) Mixed Gemma4-style batch (1 full + 1 active-window SWA + 4 stale SWA -> 67% saved):
        mgr.submit_store(
            TransferJob(
                job_id=3,
                keys=[b"full_0", b"swa_win_0", b"swa_hist_0", b"swa_hist_1"],
                chunk_ids=[0, 1, 2, 3],
                is_promotion=False,
            ),
            attention_kinds=["full", "swa", "swa", "swa"],
            is_within_swa_window=[False, True, False, False],
        )
        # 4) Explicit skip_stale_swa_writes=False override forces write-back even for stale SWA
        mgr.submit_store(
            TransferJob(
                job_id=4,
                keys=[b"swa_forced"],
                chunk_ids=[4],
                is_promotion=False,
            ),
            attention_kind="swa",
            is_within_swa_window=False,
            skip_stale_swa_writes=False,
        )
        # 5) Unannotated legacy TransferJob remains 100% stored
        mgr.submit_store(
            TransferJob(
                job_id=5,
                keys=[b"legacy_k"],
                chunk_ids=[5],
                is_promotion=False,
            )
        )
        mgr.drain_jobs()
        res_mixed = {r.job_id: r for r in mgr.get_finished_jobs()}
        assert res_mixed[3].success is True and res_mixed[3].transfer_bytes == 2 * block_sz
        assert res_mixed[4].success is True and res_mixed[4].transfer_bytes == block_sz
        assert res_mixed[5].success is True and res_mixed[5].transfer_bytes == block_sz
        assert pwrite_count == 4
        assert mgr.filtered_swa_blocks == 6
        assert mgr.pool.contains(b"full_0") and mgr.pool.contains(b"swa_win_0")
        assert not mgr.pool.contains(b"swa_hist_0") and not mgr.pool.contains(b"swa_hist_1")
        assert mgr.pool.contains(b"swa_forced") and mgr.pool.contains(b"legacy_k")
    finally:
        monkeypatch.undo()
        mgr.shutdown()
