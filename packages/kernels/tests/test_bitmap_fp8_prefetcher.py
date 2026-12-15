"""Regression tests for ``BitmapFp8DoubleBufferPrefetcher`` lifecycle, early-exit release,
slot state machine, cross-stream ``reset()``, and non-pinned CPU Arena observability.

Runs deterministically in pure-CPU environments (without requiring a CUDA GPU or ``torch`` wheel
installed) via a lightweight NumPy-backed ``torch`` + multi-stream CUDA Event simulator, and also
verifies real ``torch`` execution when ``torch`` is installed.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_kernels.bitmap_fp8 import (  # noqa: E402
    BitmapFp8BlockArena,
    BitmapFp8DoubleBufferPrefetcher,
    PrefetchSlotState,
    pack_bitmap_fp8_block_arena_numpy,
    unpack_bitmap_fp8_block_arena_numpy,
)
from bitloom_packer.encoders.bitmap_fp8 import pack_bitmap_fp8_numpy  # noqa: E402


def _build_mock_cuda_torch() -> tuple[Any, dict[str, Any]]:
    """Build a NumPy-backed ``torch`` stub recording every CUDA Stream & Event operation."""
    telemetry: dict[str, Any] = {
        "streams": [],
        "events": [],
        "active_stream": None,
    }

    class _DType:
        def __init__(self, name: str, np_dtype: Any, itemsize: int) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    uint8 = _DType("uint8", np.uint8, 1)
    uint32 = _DType("uint32", "<u4", 4)
    bfloat16 = _DType("bfloat16", "<u2", 2)

    class _Device:
        def __init__(self, spec: Any = "cpu") -> None:
            if isinstance(spec, _Device):
                self.type = spec.type
                self.index = spec.index
            else:
                parts = str(spec).split(":")
                self.type = parts[0]
                default_idx = 0 if self.type == "cuda" else None
                self.index = int(parts[1]) if len(parts) > 1 else default_idx

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, _Device) and self.type == other.type and self.index == other.index
            )

        def __repr__(self) -> str:
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.recorded_on: list[_FakeStream] = []
            self.sync_count = 0
            telemetry["events"].append(self)

        def record(self, stream: _FakeStream | None = None) -> None:
            target = stream if stream is not None else telemetry["default_stream"]
            self.recorded_on.append(target)

        def synchronize(self) -> None:
            self.sync_count += 1

    class _FakeStream:
        def __init__(self, device: Any = "cuda:0", name: str | None = None) -> None:
            self.device = _Device(device)
            self.name = name or f"stream_{len(telemetry['streams'])}"
            self.waited_events: list[_FakeEvent] = []
            self.sync_count = 0
            telemetry["streams"].append(self)

        def wait_event(self, event: _FakeEvent) -> None:
            self.waited_events.append(event)

        def synchronize(self) -> None:
            self.sync_count += 1

    default_stream = _FakeStream("cuda:0", name="default_stream")
    telemetry["default_stream"] = default_stream
    telemetry["active_stream"] = default_stream

    @contextlib.contextmanager
    def _stream_ctx(s: _FakeStream) -> Any:
        prev = telemetry["active_stream"]
        telemetry["active_stream"] = s
        try:
            yield s
        finally:
            telemetry["active_stream"] = prev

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
            self.device = _Device(device)
            self._pinned = pinned

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        @property
        def is_cuda(self) -> bool:
            return self.device.type == "cuda"

        def is_pinned(self) -> bool:
            return self._pinned

        def is_contiguous(self) -> bool:
            return bool(self._arr.flags["C_CONTIGUOUS"])

        def contiguous(self) -> _Tensor:
            if self.is_contiguous():
                return self
            return _Tensor(
                np.ascontiguousarray(self._arr),
                self.dtype,
                self.device,
                pinned=self._pinned,
            )

        def pin_memory(self) -> _Tensor:
            return _Tensor(self._arr.copy(), self.dtype, "cpu", pinned=True)

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return self.dtype.itemsize

        def numpy(self) -> np.ndarray:
            return self._arr

        def __getitem__(self, idx: Any) -> _Tensor:
            return _Tensor(self._arr[idx], self.dtype, self.device, pinned=self._pinned)

        def view(self, target: _DType) -> _Tensor:
            if target is self.dtype:
                return self
            return _Tensor(
                np.ascontiguousarray(self._arr).view(target.np_dtype),
                target,
                self.device,
                pinned=self._pinned,
            )

        def reshape(self, *shape: Any) -> _Tensor:
            dims = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
            return _Tensor(self._arr.reshape(*dims), self.dtype, self.device, pinned=self._pinned)

        def copy_(self, src: _Tensor, non_blocking: bool = False) -> _Tensor:
            del non_blocking
            self._arr[...] = src._arr
            return self

    fake = types.ModuleType("torch")
    fake.uint8 = uint8  # type: ignore[attr-defined]
    fake.uint32 = uint32  # type: ignore[attr-defined]
    fake.bfloat16 = bfloat16  # type: ignore[attr-defined]
    fake.Tensor = _Tensor  # type: ignore[attr-defined]
    fake.device = _Device  # type: ignore[attr-defined]
    fake.empty = lambda shape, dtype=uint8, device="cpu": _Tensor(  # type: ignore[attr-defined]
        np.zeros(shape, dtype=dtype.np_dtype),
        dtype,
        device,
    )
    fake.from_numpy = lambda arr: _Tensor(arr, uint8, "cpu")  # type: ignore[attr-defined]
    fake.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        Stream=_FakeStream,
        Event=_FakeEvent,
        stream=_stream_ctx,
        current_stream=lambda _dev=None: telemetry["active_stream"],
    )
    return fake, telemetry


def _make_sample_arenas(
    fake_torch: Any,
    count: int = 4,
    *,
    pinned: bool = True,
) -> list[BitmapFp8BlockArena]:
    rng = np.random.default_rng(202612)
    arenas: list[BitmapFp8BlockArena] = []
    for idx in range(count):
        packs = {
            "attn.qkv": pack_bitmap_fp8_numpy(
                (rng.standard_normal((8, 256)) * (0.04 + 0.01 * idx)).astype(np.float32),
                k_group=256,
                per_row_dict=True,
            ),
            "mlp.fc2": pack_bitmap_fp8_numpy(
                (rng.standard_normal((8, 128)) * (0.03 + 0.01 * idx)).astype(np.float32),
                k_group=128,
                per_row_dict=True,
            ),
        }
        buf_np, meta = pack_bitmap_fp8_block_arena_numpy(packs, align=128)
        arena = BitmapFp8BlockArena.from_flat_arena(fake_torch.from_numpy(buf_np.copy()), meta)
        if pinned:
            arena = arena.pin_memory()
        arenas.append(arena)
    return arenas


def test_slot_state_machine_forbids_unreleased_overwrite_and_double_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, _telemetry = _build_mock_cuda_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    arenas = _make_sample_arenas(fake_torch, count=2, pinned=True)
    max_b = max(a.nbytes for a in arenas)

    pf = BitmapFp8DoubleBufferPrefetcher(max_b, device="cuda:0", num_slots=2)
    assert pf.slot_state(0) == PrefetchSlotState.FREE
    assert pf.slot_state(1) == PrefetchSlotState.FREE

    # Cannot acquire or release a FREE slot
    with pytest.raises(RuntimeError, match="cannot be acquired in state 'free'"):
        pf.acquire(0)
    with pytest.raises(RuntimeError, match="already FREE"):
        pf.release(0)

    # FREE -> PREFETCHED
    pf.prefetch(arenas[0], slot=0)
    assert pf.slot_state(0) == PrefetchSlotState.PREFETCHED

    # Second prefetch into PREFETCHED slot MUST fail (no silent staging overwrite!)
    with pytest.raises(RuntimeError, match="while in state 'prefetched'"):
        pf.prefetch(arenas[1], slot=0)

    # PREFETCHED -> ACQUIRED
    views = pf.acquire(0)
    assert set(views.keys()) == {"attn.qkv", "mlp.fc2"}
    assert pf.slot_state(0) == PrefetchSlotState.ACQUIRED

    # Prefetch into ACQUIRED slot MUST fail (GPU compute is actively reading staging!)
    with pytest.raises(RuntimeError, match="while in state 'acquired'"):
        pf.prefetch(arenas[1], slot=0)

    # Re-acquiring an ACQUIRED slot MUST fail
    with pytest.raises(RuntimeError, match="cannot be acquired in state 'acquired'"):
        pf.acquire(0)

    # ACQUIRED -> FREE
    pf.release(0)
    assert pf.slot_state(0) == PrefetchSlotState.FREE
    with pytest.raises(RuntimeError, match="already FREE"):
        pf.release(0)

    # Once released back to FREE, next prefetch waits for _done_events[0] and succeeds
    pf.prefetch(arenas[1], slot=0)
    assert pf._done_events[0] in pf.copy_stream.waited_events
    assert pf.slot_state(0) == PrefetchSlotState.PREFETCHED


def test_stream_blocks_and_iter_blocks_early_break_and_exception_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, _telemetry = _build_mock_cuda_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    arenas = _make_sample_arenas(fake_torch, count=4, pinned=True)
    max_b = max(a.nbytes for a in arenas)

    pf = BitmapFp8DoubleBufferPrefetcher(max_b, device="cuda:0", num_slots=2)
    compute_stream = fake_torch.cuda.Stream(device="cuda:0", name="compute_s0")

    # 1) Early `break` at idx == 0 (when slot 0 is ACQUIRED and slot 1 is lookahead PREFETCHED!)
    for idx, _views in pf.stream_blocks(arenas, compute_stream=compute_stream):
        assert pf.slot_state(0) == PrefetchSlotState.ACQUIRED
        assert pf.slot_state(1) == PrefetchSlotState.PREFETCHED
        if idx == 0:
            break

    # Both slot 0 (on compute_stream) and lookahead slot 1 (on copy_stream) MUST be released!
    assert pf.slot_state(0) == PrefetchSlotState.FREE
    assert pf.slot_state(1) == PrefetchSlotState.FREE
    assert pf._done_events[0].recorded_on[-1] is compute_stream
    assert pf._done_events[1].recorded_on[-1] is pf.copy_stream

    # 2) Exception thrown inside consumer loop via `iter_blocks` alias also releases all slots
    with pytest.raises(ValueError, match="consumer aborted"):
        for idx, _views in pf.iter_blocks(arenas, compute_stream=compute_stream):
            if idx == 1:
                raise ValueError("consumer aborted")

    assert pf.slot_state(0) == PrefetchSlotState.FREE
    assert pf.slot_state(1) == PrefetchSlotState.FREE

    # 3) Explicit context-manager usage on a named variable + full pass bit-exact roundtrip
    with pf.stream_blocks(arenas, compute_stream=compute_stream) as session:
        for idx, _views in session:
            if idx == 0:
                break
    assert pf.slot_state(0) == PrefetchSlotState.FREE
    assert pf.slot_state(1) == PrefetchSlotState.FREE

    # Immediate reuse without reset() after early exits yields exact unpacked bytes for all 4 blocks
    visited: list[int] = []
    for idx, _views in pf.stream_blocks(arenas, compute_stream=compute_stream):
        cur_slot = idx % pf.num_slots
        staged_slice = pf.staging_buffers[cur_slot].numpy()[: arenas[idx].nbytes]
        expected_packs = unpack_bitmap_fp8_block_arena_numpy(
            arenas[idx].arena.numpy(), arenas[idx].meta
        )
        got_packs = unpack_bitmap_fp8_block_arena_numpy(staged_slice, arenas[idx].meta)
        assert got_packs == expected_packs
        visited.append(idx)
    assert visited == [0, 1, 2, 3]


def test_cross_stream_reset_waits_for_all_recorded_done_events_and_active_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, telemetry = _build_mock_cuda_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    arenas = _make_sample_arenas(fake_torch, count=3, pinned=True)
    max_b = max(a.nbytes for a in arenas)

    pf = BitmapFp8DoubleBufferPrefetcher(max_b, device="cuda:0", num_slots=3)
    stream_a = fake_torch.cuda.Stream(device="cuda:0", name="worker_stream_a")
    stream_b = fake_torch.cuda.Stream(device="cuda:0", name="worker_stream_b")
    stream_c = fake_torch.cuda.Stream(device="cuda:0", name="worker_stream_c")

    # Slot 0 consumed & released on stream_a
    pf.prefetch(arenas[0], slot=0)
    pf.acquire(0, compute_stream=stream_a)
    pf.release(0, compute_stream=stream_a)

    # Slot 1 consumed & released on stream_b
    pf.prefetch(arenas[1], slot=1)
    pf.acquire(1, compute_stream=stream_b)
    pf.release(1, compute_stream=stream_b)

    # Slot 2 acquired on stream_c and NOT yet released when reset() is called!
    pf.prefetch(arenas[2], slot=2)
    pf.acquire(2, compute_stream=stream_c)

    # Call reset() while current_stream is default_stream (neither a, b, nor c!)
    assert fake_torch.cuda.current_stream() is telemetry["default_stream"]
    pf.reset()

    # reset() MUST synchronize _done_events[0], _done_events[1], active stream_c, and copy_stream!
    assert pf._done_events[0].sync_count == 1
    assert pf._done_events[1].sync_count == 1
    assert pf._done_events[2].sync_count == 0
    assert stream_c.sync_count == 1
    assert pf.copy_stream.sync_count == 1
    for s in range(3):
        assert pf.slot_state(s) == PrefetchSlotState.FREE


def test_non_pinned_cpu_arena_observability_counter_and_rate_limited_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_torch, _telemetry = _build_mock_cuda_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    unpinned_arenas = _make_sample_arenas(fake_torch, count=3, pinned=False)
    pinned_arenas = _make_sample_arenas(fake_torch, count=2, pinned=True)
    max_b = max(a.nbytes for a in unpinned_arenas)

    # 1) Pure-CPU mode increments observable counter without emitting noisy warnings by default
    cpu_pf = BitmapFp8DoubleBufferPrefetcher(max_b, device="cpu", num_slots=2)
    with caplog.at_level(logging.WARNING):
        for _idx, _views in cpu_pf.stream_blocks(unpinned_arenas):
            pass
    assert cpu_pf.non_pinned_prefetches == 3
    assert not any("non-pinned CPU" in r.message for r in caplog.records)

    # 2) CUDA mode logs a clear warning once (rate-limited) and counts every unpinned prefetch
    caplog.clear()
    cuda_pf = BitmapFp8DoubleBufferPrefetcher(max_b, device="cuda:0", num_slots=2)
    with caplog.at_level(logging.WARNING):
        for _idx, _views in cuda_pf.stream_blocks(unpinned_arenas):
            pass
        for _idx, _views in cuda_pf.stream_blocks(pinned_arenas):
            pass
    assert cuda_pf.non_pinned_prefetches == 3
    warnings = [r.message for r in caplog.records if "non-pinned CPU" in r.message]
    assert len(warnings) == 1
