"""Regression tests for BitLoom v2 system-layer P0/P1 concurrency, lifecycle, and Host RAM fixes.

Covers:
1. ``optane_kv_tier.py``: atomic Future registration vs instant worker completion, zero empty
   pending-work window, cancellation/failure/duplicate-id safety, defensive ``drain_jobs()``,
   ``posix_fallocate`` ``ENOSPC``/``EDQUOT`` propagation, ``capacity_bytes < slot_stride`` guard,
   and concurrent ``submit_store`` single-flight deduplication.
2. ``engram_tier.py``: O(1) incremental ``ZipfianHotRowCache.stats()``, lock-free concurrent
   ``OptaneMappedTable.read_rows()`` with reader-count ``close()`` protection and single
   ``np.unique()``, calibrated/parameterized ``hot_slot_metadata_bytes`` + ``backing_file_bytes``
   vs ``logical_cold_bytes``, and Qwen4 PLE FP8 1D ``weight_scale`` dequantization vs pass-through.
3. ``auto_kv.py``: 64 GiB Host RAM full-residency-first budgeter for 38.2 GiB Qwen4 PLE,
   ``VLLM_BITLOOM_GPU_LOCK_DIR`` cross-container lock directory + physical GPU UUID observability,
   and ``GpuShareLedger`` order-invariant ``share:p/q`` sizing with dead-PID cleanup.
"""

from __future__ import annotations

import concurrent.futures
import errno
import logging
import os
import sys
import threading
import types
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

from bitloom_vllm.auto_kv import (  # noqa: E402
    AutoKVConfig,
    GpuShareLedger,
    GpuStartupLock,
    compute_host_memory_budget,
    resolve_gpu_lock_dir,
    resolve_physical_gpu_id,
)
from bitloom_vllm.engram_tier import (  # noqa: E402
    DEFAULT_HOT_SLOT_METADATA_BYTES,
    EngramTierPolicy,
    OptaneMappedTable,
    PlaneSpec,
    TieredEngramStore,
    ZipfianHotRowCache,
    maybe_create_qwen4_ple_embedding,
)
from bitloom_vllm.optane_kv_tier import (  # noqa: E402
    LookupResult,
    OptaneKVSlotPool,
    OptaneSecondaryTierManager,
    TransferJob,
)

MIB = 1 << 20
GIB = 1 << 30


def _make_mock_optane_env(
    tmp_path: Path,
    mount_dir: Path,
) -> tuple[Path, Path]:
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


# ---------------------------------------------------------------------------
# 1. optane_kv_tier.py — P0 Future race, capacity guards, single-flight store
# ---------------------------------------------------------------------------


def test_optane_future_registration_race_instant_completion_and_drain(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_race"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.arange(8 * block_sz, dtype=np.uint8).reshape(8, block_sz)

    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        capacity_bytes=8 * block_sz,
        n_io_workers=4,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    real_executor = mgr._executor
    try:
        # White-box race reproduction: synchronous inline executor finishes _run_store / _run_load
        # BEFORE submit() returns to the caller! Previously `_in_flight[job_id] = fut` ran after
        # `submit()`, orphaning a completed Future in `_in_flight` and hanging `drain_jobs()`.
        class _ImmediateInlineExecutor:
            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
                fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
                try:
                    fut.set_result(fn(*args, **kwargs))
                except BaseException as exc:  # pragma: no cover
                    fut.set_exception(exc)
                return fut

            def shutdown(self, wait: bool = True) -> None:
                del wait

        mgr._executor = _ImmediateInlineExecutor()  # type: ignore[assignment]
        mgr.submit_store(
            TransferJob(
                job_id=101,
                keys=[b"k_inline_0", b"k_inline_1"],
                chunk_ids=np.array([0, 1]),
                is_promotion=False,
                req_context=None,
            )
        )
        # Worker already finished inline: _in_flight MUST be empty, _finished MUST hold JobResult
        assert mgr._in_flight == {}
        assert mgr.has_pending_work() is True
        mgr.drain_jobs()  # Must return immediately without spinning!
        res_store = list(mgr.get_finished_jobs())
        assert len(res_store) == 1 and res_store[0].job_id == 101 and res_store[0].success is True
        assert mgr.has_pending_work() is False

        mgr.submit_load(
            TransferJob(
                job_id=102,
                keys=[b"k_inline_0", b"k_inline_1"],
                chunk_ids=np.array([4, 5]),
                is_promotion=True,
                req_context=None,
            )
        )
        assert mgr._in_flight == {}
        assert mgr.has_pending_work() is True
        mgr.drain_jobs()
        res_load = list(mgr.get_finished_jobs())
        assert len(res_load) == 1 and res_load[0].job_id == 102 and res_load[0].success is True
        assert np.array_equal(primary_buf[4], primary_buf[0])
        assert np.array_equal(primary_buf[5], primary_buf[1])

        # Restore real thread pool and stress 120 micro-jobs while checking zero empty window
        mgr._executor = real_executor
        for jid in range(200, 320):
            key = f"stress_k_{jid % 6}".encode()
            mgr.submit_store(
                TransferJob(
                    job_id=jid,
                    keys=[key],
                    chunk_ids=np.array([jid % 4]),
                    is_promotion=False,
                    req_context=None,
                )
            )
            # Immediately after submit_store, work is either in _in_flight or already in _finished
            assert mgr.has_pending_work() is True
        mgr.drain_jobs()
        finished = list(mgr.get_finished_jobs())
        assert len(finished) == 120
        assert all(r.success for r in finished)
        assert mgr.has_pending_work() is False
    finally:
        mgr._executor = real_executor
        mgr.shutdown()


def test_optane_submit_failure_cancel_duplicate_id_and_defensive_drain(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_lifecycle"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.zeros((4, block_sz), dtype=np.uint8)

    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        capacity_bytes=4 * block_sz,
        n_io_workers=1,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        # 1) Defensive drain_jobs(): manually injected already-done Future must not hang!
        stale_fut: concurrent.futures.Future[None] = concurrent.futures.Future()
        stale_fut.set_result(None)
        mgr._in_flight[9999] = stale_fut
        mgr.drain_jobs()
        assert 9999 not in mgr._in_flight

        # 2) Block the single worker so a second queued job can test duplicate job_id & cancel()
        worker_entered = threading.Event()
        release_worker = threading.Event()
        orig_store_block = mgr.pool.store_block

        def _gated_store(key: Any, data: Any) -> int:
            worker_entered.set()
            assert release_worker.wait(timeout=5.0)
            return orig_store_block(key, data)

        mgr.pool.store_block = _gated_store  # type: ignore[method-assign]
        mgr.submit_store(
            TransferJob(
                job_id=1,
                keys=[b"k_active"],
                chunk_ids=np.array([0]),
                is_promotion=False,
                req_context=None,
            )
        )
        assert worker_entered.wait(timeout=5.0)

        # Duplicate in-flight job_id rejected without corrupting active job or _storing_keys
        with pytest.raises(ValueError, match="Duplicate in-flight"):
            mgr.submit_store(
                TransferJob(
                    job_id=1,
                    keys=[b"k_dup_attempt"],
                    chunk_ids=np.array([1]),
                    is_promotion=False,
                    req_context=None,
                )
            )
        assert mgr.lookup(b"k_dup_attempt") == LookupResult.MISS

        # Submit job_id=2 (queued behind single worker) and cancel its Future before execution
        mgr.submit_store(
            TransferJob(
                job_id=2,
                keys=[b"k_cancelled"],
                chunk_ids=np.array([1]),
                is_promotion=False,
                req_context=None,
            )
        )
        assert mgr.lookup(b"k_cancelled") == LookupResult.RETRY
        queued_fut = mgr._in_flight[2]
        assert queued_fut.cancel() is True
        # Cancellation callback cleans _storing_keys, removes _in_flight[2], publishes success=False
        assert mgr.lookup(b"k_cancelled") == LookupResult.MISS
        assert 2 not in mgr._in_flight

        release_worker.set()
        mgr.pool.store_block = orig_store_block  # type: ignore[method-assign]
        mgr.drain_jobs()
        by_id = {r.job_id: r for r in mgr.get_finished_jobs()}
        assert by_id[1].success is True
        assert by_id[2].success is False

        # 3) Executor submit failure rolls back _storing_keys cleanly
        real_submit = mgr._executor.submit

        def _failing_submit(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("executor rejected work")

        mgr._executor.submit = _failing_submit  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="executor rejected work"):
                mgr.submit_store(
                    TransferJob(
                        job_id=3,
                        keys=[b"k_submit_fail"],
                        chunk_ids=np.array([0]),
                        is_promotion=False,
                        req_context=None,
                    )
                )
            assert mgr.lookup(b"k_submit_fail") == LookupResult.MISS
            assert 3 not in mgr._in_flight
        finally:
            mgr._executor.submit = real_submit  # type: ignore[method-assign]
    finally:
        mgr.shutdown()

    # 4) Submitting after shutdown raises RuntimeError
    with pytest.raises(RuntimeError, match="shut down"):
        mgr.submit_load(
            TransferJob(
                job_id=4,
                keys=[b"k_active"],
                chunk_ids=np.array([0]),
                is_promotion=True,
                req_context=None,
            )
        )


def test_optane_fallocate_enospc_and_capacity_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    optane_dir = tmp_path / "optane_cap"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    primary_buf = np.zeros((2, 4096), dtype=np.uint8)

    # 1) capacity_bytes < single 4K-aligned slot MUST raise ValueError (not max(1, ...)!)
    for bad_cap in (0, 512, 4095):
        with pytest.raises(ValueError, match="smaller than one 4K-aligned KV slot"):
            OptaneSecondaryTierManager(
                offloading_spec=None,
                primary_kv_view=memoryview(primary_buf),
                root_dir=optane_dir,
                capacity_bytes=bad_cap,
                sys_block_root=sys_block,
                proc_mounts=proc_mounts,
            )

    with pytest.raises(ValueError, match="exceeding capacity_bytes"):
        OptaneSecondaryTierManager(
            offloading_spec=None,
            primary_kv_view=memoryview(primary_buf),
            root_dir=optane_dir,
            num_slots=4,
            capacity_bytes=8192,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )

    # 2) posix_fallocate ENOSPC & EDQUOT propagate directly (never swallowed into ftruncate!)
    if hasattr(os, "posix_fallocate"):
        for err_code in (errno.ENOSPC, errno.EDQUOT):

            def _raise_space(fd: int, offset: int, length: int, _code: int = err_code) -> None:
                del fd, offset, length
                raise OSError(_code, os.strerror(_code))

            monkeypatch.setattr(os, "posix_fallocate", _raise_space)
            with pytest.raises(OSError) as exc_kv:
                OptaneKVSlotPool(
                    optane_dir,
                    block_size_bytes=4096,
                    num_slots=2,
                    pool_filename=f"enospc_{err_code}.bin",
                    sys_block_root=sys_block,
                    proc_mounts=proc_mounts,
                )
            assert exc_kv.value.errno == err_code

            with pytest.raises(OSError) as exc_tbl:
                OptaneMappedTable(
                    optane_dir,
                    table_id=f"enospc_tbl_{err_code}",
                    num_rows=16,
                    planes=[PlaneSpec("weight", 64)],
                    sys_block_root=sys_block,
                    proc_mounts=proc_mounts,
                )
            assert exc_tbl.value.errno == err_code

        # 3) EOPNOTSUPP logs warning and falls back cleanly to ftruncate
        def _raise_notsupp(fd: int, offset: int, length: int) -> None:
            del fd, offset, length
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        monkeypatch.setattr(os, "posix_fallocate", _raise_notsupp)
        with caplog.at_level(logging.WARNING):
            with OptaneKVSlotPool(
                optane_dir,
                block_size_bytes=4096,
                num_slots=2,
                pool_filename="fallback_ok.bin",
                sys_block_root=sys_block,
                proc_mounts=proc_mounts,
            ) as pool:
                assert pool.pool_file.stat().st_size == 2 * 4096
        assert any("falling back to ftruncate" in rec.message for rec in caplog.records)


def test_optane_concurrent_store_single_flight_deduplication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_singleflight"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    block_sz = 4096
    primary_buf = np.full((4, block_sz), 0xAB, dtype=np.uint8)

    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(primary_buf),
        root_dir=optane_dir,
        capacity_bytes=4 * block_sz,
        n_io_workers=4,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        pwrite_started = threading.Event()
        release_pwrite = threading.Event()
        pwrite_calls = 0
        pwrite_lock = threading.Lock()
        real_pwrite = os.pwrite

        def _counted_slow_pwrite(fd: int, data: Any, offset: int) -> int:
            nonlocal pwrite_calls
            with pwrite_lock:
                pwrite_calls += 1
            pwrite_started.set()
            assert release_pwrite.wait(timeout=5.0)
            return real_pwrite(fd, data, offset)

        monkeypatch.setattr(os, "pwrite", _counted_slow_pwrite)
        shared_key = b"shared_prefix_block_0"

        mgr.submit_store(
            TransferJob(
                job_id=10,
                keys=[shared_key],
                chunk_ids=np.array([0]),
                is_promotion=False,
                req_context=None,
            )
        )
        assert pwrite_started.wait(timeout=5.0)

        # Submit 3 concurrent duplicate store jobs while job 10 is mid-pwrite
        for jid in (11, 12, 13):
            mgr.submit_store(
                TransferJob(
                    job_id=jid,
                    keys=[shared_key],
                    chunk_ids=np.array([0]),
                    is_promotion=False,
                    req_context=None,
                )
            )
        assert mgr.lookup(shared_key) == LookupResult.RETRY

        release_pwrite.set()
        mgr.drain_jobs()

        results = list(mgr.get_finished_jobs())
        assert len(results) == 4
        assert all(r.success for r in results)
        # Strictly 1 physical pwrite, 0 overwrites, 3 single-flight deduplicated skips!
        assert pwrite_calls == 1
        st = mgr.stats()
        assert st.stores == 1
        assert st.overwrites == 0
        assert mgr.deduped_store_blocks == 3
        assert mgr.lookup(shared_key) == LookupResult.HIT
    finally:
        monkeypatch.undo()
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 2. engram_tier.py — O(1) S3-FIFO stats, lock-free mmap reads, FP8 scale
# ---------------------------------------------------------------------------


def test_s3fifo_stats_o1_exact_parity_with_full_scan() -> None:
    cache = ZipfianHotRowCache(capacity=32, small_ratio=0.25)
    rng = np.random.default_rng(2026)

    def _assert_exact_counts() -> None:
        st = cache.stats()
        expected_small = sum(1 for e in cache._table.values() if not e.in_main)
        expected_main = sum(1 for e in cache._table.values() if e.in_main)
        assert st.small_size == expected_small
        assert st.main_size == expected_main
        assert st.size == expected_small + expected_main == len(cache._table)

    # Mix hot hits (promotions), cold scan evictions, ghost re-admissions, and updates
    for step in range(400):
        rid = int(rng.zipf(1.35)) if step % 3 != 0 else (1000 + step)
        if cache.get(rid) is None:
            cache.put(rid, step)
        elif step % 7 == 0:
            cache.put(rid, step)  # in-place update
        if step % 29 == 0:
            cache.evict_one()
        _assert_exact_counts()

    # Prove stats() is strictly O(1) and never calls _table.values() / iterates _table
    class _NoIterDict(dict[int, Any]):
        def values(self) -> Any:  # pragma: no cover
            raise AssertionError("stats() must be O(1) and must not iterate _table.values()")

        def items(self) -> Any:  # pragma: no cover
            raise AssertionError("stats() must be O(1) and must not iterate _table.items()")

        def __iter__(self) -> Any:  # pragma: no cover
            raise AssertionError("stats() must be O(1) and must not iterate _table")

    cache._table = _NoIterDict(cache._table)
    st_o1 = cache.stats()
    assert st_o1.small_size + st_o1.main_size == st_o1.size > 0

    cache.clear()
    st_cleared = cache.stats()
    assert st_cleared.size == 0 and st_cleared.small_size == 0 and st_cleared.main_size == 0


def test_optane_mapped_table_lock_free_concurrent_reads_and_single_unique(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optane_dir = tmp_path / "optane_concurrent_mmap"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    num_rows, row_bytes = 64, 128
    payload = np.arange(num_rows * row_bytes, dtype=np.uint8).reshape(num_rows, row_bytes)

    table = OptaneMappedTable(
        optane_dir,
        table_id="concurrent_tbl",
        num_rows=num_rows,
        planes=[PlaneSpec("weight", row_bytes)],
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    table.write_rows("weight", 0, payload)
    table.finalize_writes()
    assert table.allocated_disk_bytes() > 0

    # 1) 4-thread Barrier inside _advise_mmap_rows proves all 4 readers execute simultaneously
    #    OUTSIDE table._lock (would deadlock/BrokenBarrierError if serialized by table._lock!).
    n_readers = 4
    barrier = threading.Barrier(n_readers, timeout=4.0)
    orig_advise = table._advise_mmap_rows

    def _barrier_advise(*args: Any, **kwargs: Any) -> None:
        barrier.wait()
        orig_advise(*args, **kwargs)

    table._advise_mmap_rows = _barrier_advise  # type: ignore[method-assign]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_readers) as pool:
        futs = [pool.submit(table.read_rows, [t, t + 8, t + 16]) for t in range(n_readers)]
        for t, fut in enumerate(futs):
            got = fut.result(timeout=5.0)["weight"]
            assert np.array_equal(got, payload[[t, t + 8, t + 16]])
    table._advise_mmap_rows = orig_advise  # type: ignore[method-assign]

    # 2) close() blocks until in-flight reader finishes, preventing use-after-close mmap crash
    reader_inside = threading.Event()
    allow_reader_exit = threading.Event()
    close_finished = threading.Event()

    def _slow_advise(*args: Any, **kwargs: Any) -> None:
        reader_inside.set()
        assert allow_reader_exit.wait(timeout=5.0)
        orig_advise(*args, **kwargs)

    table._advise_mmap_rows = _slow_advise  # type: ignore[method-assign]
    t_read = threading.Thread(target=lambda: table.read_rows([1, 2, 3]))
    t_read.start()
    assert reader_inside.wait(timeout=5.0)

    t_close = threading.Thread(target=lambda: (table.close(), close_finished.set()))
    t_close.start()
    assert not close_finished.wait(timeout=0.05)  # close() must wait for active reader!
    allow_reader_exit.set()
    t_read.join(timeout=5.0)
    t_close.join(timeout=5.0)
    assert close_finished.is_set()
    with pytest.raises(RuntimeError, match="closed"):
        table.read_rows([0])

    # 3) TieredEngramStore.fetch_rows invokes np.unique strictly ONCE per cold fetch
    with TieredEngramStore(
        table_id="single_unique_tbl",
        num_rows=num_rows,
        planes=[PlaneSpec("weight", row_bytes)],
        ram_budget_bytes=4 * (row_bytes + DEFAULT_HOT_SLOT_METADATA_BYTES),
        optane_dir=optane_dir,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as store:
        store.write_rows("weight", 0, payload)
        store.finalize_writes()

        unique_calls = 0
        real_unique = np.unique

        def _spy_unique(*args: Any, **kwargs: Any) -> Any:
            nonlocal unique_calls
            unique_calls += 1
            return real_unique(*args, **kwargs)

        monkeypatch.setattr(np, "unique", _spy_unique)
        res = store.fetch_rows([7, 3, 7, 19, 3])
        assert unique_calls == 1
        assert np.array_equal(res["weight"], payload[[7, 3, 7, 19, 3]])


def test_tiered_engram_backing_file_vs_logical_cold_and_metadata_stats(tmp_path: Path) -> None:
    assert DEFAULT_HOT_SLOT_METADATA_BYTES == 320
    pol = EngramTierPolicy.from_env(
        {
            "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
            "VLLM_BITLOOM_ENGRAM_NUM_LAYERS": "4",
            "VLLM_BITLOOM_ENGRAM_SLOT_METADATA_BYTES": "384",
        },
        path_exists=lambda _p: False,
    )
    assert pol.num_engram_layers == 4
    assert pol.hot_slot_metadata_bytes == 384

    optane_dir = tmp_path / "optane_stats"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    # 100 rows x 128 B = 12,800 B logical table; per-layer budget holds 10 hot rows
    per_slot = 128 + 384
    with TieredEngramStore(
        table_id="stats_split",
        num_rows=100,
        planes=[PlaneSpec("weight", 128)],
        policy=pol,
        ram_budget_bytes=4 * (10 * per_slot),  # split across 4 layers -> 10 slots/layer
        optane_dir=optane_dir,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as store:
        data = np.ones((100, 128), dtype=np.uint8)
        store.write_rows("weight", 0, data)
        store.finalize_writes()
        store.fetch_rows(list(range(6)))

        st = store.stats()
        assert st.mode == "ram_optane"
        assert st.num_engram_layers == 4
        assert st.total_ram_budget_bytes == 4 * 10 * per_slot
        assert st.ram_budget_bytes == 10 * per_slot
        assert st.hot_cache.capacity == 10
        assert st.hot_cache.size == 6
        assert st.table_total_bytes == 100 * 128
        # Logical cold bytes (90 * 128 = 11,520 B) != physical 4K-aligned backing file (16,384 B)
        assert st.logical_cold_bytes == 90 * 128
        assert st.backing_file_bytes == 16384
        assert st.backing_file_bytes > st.logical_cold_bytes
        assert st.slot_metadata_bytes == 384
        assert st.estimated_metadata_bytes == 6 * 384
        assert st.estimated_hot_ram_bytes == 10 * 128 + 6 * 384


def _build_fp8_fake_torch() -> Any:
    """Minimal NumPy-backed torch stub with exact OCP FP8 E4M3FN -> FP32/BF16 decoding."""

    def _decode_fp8_e4m3fn(u8: np.ndarray) -> np.ndarray:
        b = u8.astype(np.uint32)
        sign = np.where((b >> 7) != 0, -1.0, 1.0).astype(np.float32)
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        normal = sign * np.ldexp(1.0 + mant.astype(np.float32) / 8.0, exp.astype(np.int32) - 7)
        subnormal = sign * np.ldexp(mant.astype(np.float32) / 8.0, -6)
        out = np.where(exp == 0, subnormal, normal).astype(np.float32)
        return np.where((exp == 0x0F) & (mant == 0x07), np.float32(np.nan), out)

    class _DType:
        def __init__(self, name: str, np_dtype: Any, itemsize: int) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    uint8 = _DType("uint8", np.uint8, 1)
    int64 = _DType("int64", np.int64, 8)
    float32 = _DType("float32", np.float32, 4)
    bfloat16 = _DType("bfloat16", np.float32, 2)  # simulated in f32 with bf16 rounding
    float8_e4m3fn = _DType("float8_e4m3fn", np.uint8, 1)

    def _round_bf16(arr: np.ndarray) -> np.ndarray:
        u32 = arr.astype(np.float32).view(np.uint32)
        rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
        bf16_u32 = ((u32 + rounding_bias) >> 16) << 16
        return bf16_u32.view(np.float32)

    class _Device:
        def __init__(self, spec: Any = "cpu") -> None:
            self.type = spec.type if isinstance(spec, _Device) else str(spec).split(":")[0]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _Device) and self.type == other.type

    class _Tensor:
        def __init__(self, arr: np.ndarray, dtype: _DType, device: Any = "cpu") -> None:
            self._arr = np.ascontiguousarray(arr)
            self.dtype = dtype
            self.device = device if isinstance(device, _Device) else _Device(device)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        @property
        def is_cuda(self) -> bool:
            return self.device.type == "cuda"

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return self.dtype.itemsize

        def detach(self) -> _Tensor:
            return self

        def contiguous(self) -> _Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def view(self, *args: Any) -> _Tensor:
            if len(args) == 1 and isinstance(args[0], _DType):
                target = args[0]
                if target is self.dtype:
                    return _Tensor(self._arr, target, self.device)
                viewed = self._arr.view(target.np_dtype)
                return _Tensor(viewed, target, self.device)
            return _Tensor(self._arr.reshape(*args), self.dtype, self.device)

        def reshape(self, *args: Any) -> _Tensor:
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            return _Tensor(self._arr.reshape(shape), self.dtype, self.device)

        def flatten(self, start_dim: int = 0) -> _Tensor:
            if start_dim < 0:
                start_dim += self.ndim
            return self.reshape(*self.shape[:start_dim], -1)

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
                elif self.dtype is float8_e4m3fn and target_dtype is bfloat16:
                    arr = _round_bf16(_decode_fp8_e4m3fn(arr))
                elif target_dtype is bfloat16:
                    arr = _round_bf16(arr.astype(np.float32))
                else:
                    arr = arr.astype(target_dtype.np_dtype)
            return _Tensor(arr.copy(), target_dtype, target_dev)

        def copy_(self, src: _Tensor, non_blocking: bool = False) -> _Tensor:
            del non_blocking
            if src.dtype is not self.dtype:
                src = src.to(dtype=self.dtype)
            self._arr[...] = src._arr
            return self

        def __getitem__(self, item: Any) -> _Tensor:
            return _Tensor(self._arr[item], self.dtype, self.device)

        def __mul__(self, other: Any) -> _Tensor:
            rhs = other._arr if isinstance(other, _Tensor) else other
            return _Tensor((self._arr * rhs).astype(self._arr.dtype), self.dtype, self.device)

    fake = types.ModuleType("torch")
    fake.uint8 = uint8  # type: ignore[attr-defined]
    fake.long = int64  # type: ignore[attr-defined]
    fake.float32 = float32  # type: ignore[attr-defined]
    fake.bfloat16 = bfloat16  # type: ignore[attr-defined]
    fake.float8_e4m3fn = float8_e4m3fn  # type: ignore[attr-defined]
    fake.device = _Device  # type: ignore[attr-defined]
    fake.empty = lambda *s, dtype=float32, device="cpu", pin_memory=False: _Tensor(  # type: ignore[attr-defined]
        np.zeros(s[0] if len(s) == 1 and isinstance(s[0], tuple) else s, dtype=dtype.np_dtype),
        dtype,
        device,
    )
    fake.zeros = fake.empty  # type: ignore[attr-defined]
    fake.arange = lambda n, dtype=int64, device="cpu": _Tensor(  # type: ignore[attr-defined]
        np.arange(n, dtype=dtype.np_dtype), dtype, device
    )

    def _from_numpy(arr: np.ndarray) -> _Tensor:
        dmap = {
            np.dtype(np.uint8): uint8,
            np.dtype(np.int64): int64,
            np.dtype(np.float32): float32,
        }
        return _Tensor(arr, dmap[arr.dtype], "cpu")

    fake.from_numpy = _from_numpy  # type: ignore[attr-defined]
    fake.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        is_current_stream_capturing=lambda: False,
    )
    return fake


def test_qwen4_ple_fp8_non_unit_scale_dequant_and_raw_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _build_fp8_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_vllm = types.ModuleType("vllm")
    fake_comp = types.ModuleType("vllm.compilation")
    fake_bcg = types.ModuleType("vllm.compilation.breakable_cudagraph")
    fake_bcg.eager_break_during_capture = lambda fn: fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.compilation", fake_comp)
    monkeypatch.setitem(sys.modules, "vllm.compilation.breakable_cudagraph", fake_bcg)

    optane_dir = tmp_path / "optane_fp8_scale"
    sys_block, proc_mounts = _make_mock_optane_env(tmp_path, optane_dir)
    env = {"VLLM_BITLOOM_ENGRAM_TIER": "ram"}

    class _BasePLE:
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
            embedding_method.create_weights(self, embedding_dim, params_dtype)

    # OCP FP8 E4M3FN encodings: 0x38 -> 1.0, 0x40 -> 2.0, 0x48 -> 4.0, 0xC0 -> -2.0
    fp8_codes = np.array(
        [
            [0x38, 0x40, 0x48, 0xC0],
            [0x40, 0x48, 0x38, 0x38],
            [0xC0, 0x38, 0x40, 0x48],
            [0x48, 0xC0, 0x40, 0x38],
        ],
        dtype=np.uint8,
    )
    decoded_vals = np.array(
        [
            [1.0, 2.0, 4.0, -2.0],
            [2.0, 4.0, 1.0, 1.0],
            [-2.0, 1.0, 2.0, 4.0],
            [4.0, -2.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    w_fp8 = fake_torch.from_numpy(fp8_codes).view(fake_torch.float8_e4m3fn)
    query_ids = fake_torch.from_numpy(np.array([[0, 2], [3, 1]], dtype=np.int64))

    # Mode A: lookup_dtype == float8_e4m3fn -> raw codewords preserved untouched for outer consumer
    class _RawFp8Method:
        def create_weights(self, layer: Any, dim: int, _params_dtype: Any) -> None:
            layer.weight = layer.allocate_embedding_weight(0, dim, fake_torch.float8_e4m3fn)
            layer.weight_scale = fake_torch.from_numpy(np.array([0.375], dtype=np.float32))

        def lookup_dtype(self, layer: Any) -> Any:
            return layer.weight.dtype

    raw_emb = maybe_create_qwen4_ple_embedding(
        base_cls=_BasePLE,
        num_embeddings=4,
        embedding_dim=4,
        params_dtype=fake_torch.bfloat16,
        padding_size=4,
        prefix="layers.0.ple",
        embedding_method=_RawFp8Method(),
        num_ngram_heads=2,
        max_total_tokens=4,
        env=env,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    assert raw_emb is not None
    try:
        raw_emb.weight.weight_loader(raw_emb.weight, w_fp8, checkpoint_start=0)
        raw_emb.start_prefetch(query_ids)
        out_raw = raw_emb.finalize_prefetch(2)
        expected_raw = fp8_codes[[[0, 2], [3, 1]]].reshape(2, 8)
        assert np.array_equal(out_raw.numpy(), expected_raw)
    finally:
        raw_emb.close()

    # Mode B: lookup_dtype == float32 / bfloat16 with non-unit global 1D weight_scale (0.375)
    # and per-channel 1D weight_scale ([0.5, 0.25, 1.5, 2.0]) -> MUST apply weight_scale!
    for scale_arr in (
        np.array([0.375], dtype=np.float32),
        np.array([0.5, 0.25, 1.5, 2.0], dtype=np.float32),
    ):

        class _DequantFp8Method:
            def create_weights(
                self, layer: Any, dim: int, _params_dtype: Any, _s: np.ndarray = scale_arr
            ) -> None:
                layer.weight = layer.allocate_embedding_weight(0, dim, fake_torch.float8_e4m3fn)
                layer.weight_scale = fake_torch.from_numpy(_s.copy())

            def lookup_dtype(self, layer: Any) -> Any:
                return layer.params_dtype

        deq_emb = maybe_create_qwen4_ple_embedding(
            base_cls=_BasePLE,
            num_embeddings=4,
            embedding_dim=4,
            params_dtype=fake_torch.bfloat16,
            padding_size=4,
            prefix="layers.1.ple",
            embedding_method=_DequantFp8Method(),
            num_ngram_heads=2,
            max_total_tokens=4,
            env=env,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )
        assert deq_emb is not None
        try:
            deq_emb.weight.weight_loader(deq_emb.weight, w_fp8, checkpoint_start=0)
            deq_emb.start_prefetch(query_ids)
            out_deq = deq_emb.finalize_prefetch(2)
            gathered = decoded_vals[[[0, 2], [3, 1]]]  # (2, 2, 4)
            expected_deq = (gathered * scale_arr).reshape(2, 8)
            np.testing.assert_allclose(out_deq.numpy(), expected_deq, rtol=1e-2, atol=1e-3)
        finally:
            deq_emb.close()


# ---------------------------------------------------------------------------
# 3. auto_kv.py — Host RAM full-residency-first, GPU lock dir, share:p/q ledger
# ---------------------------------------------------------------------------


def test_host_memory_budget_64gib_qwen4_38_2gib_ple_full_residency_first() -> None:
    ple_bytes = int(38.2 * GIB)
    kv_req_bytes = 24 * GIB

    # Default full_residency_first=True on 64 GiB host (54.4 GiB usable):
    # Keeps 100% of 38.2 GiB PLE in RAM (0 Optane spill!) and gives ~16.2 GiB to KV L2.
    b_full = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=64 * GIB,
        engram_table_bytes=ple_bytes,
        kv_l2_requested_bytes=kv_req_bytes,
    )
    assert b_full.engram_ram_bytes == ple_bytes
    assert b_full.engram_optane_spill_bytes == 0
    assert b_full.kv_l2_cpu_bytes == b_full.usable_host_ram_bytes - ple_bytes
    assert b_full.kv_l2_cpu_bytes > 16 * GIB
    assert b_full.total_allocated_bytes == b_full.usable_host_ram_bytes
    assert not b_full.oom_risk
    assert any("Full-residency-first" in note for note in b_full.notes)

    # Disabling full_residency_first restores legacy 65%/35% split (~2.84 GiB Optane spill)
    b_legacy = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=64 * GIB,
        engram_table_bytes=ple_bytes,
        kv_l2_requested_bytes=kv_req_bytes,
        full_residency_first=False,
    )
    assert b_legacy.engram_optane_spill_bytes > 2 * GIB
    assert b_legacy.kv_l2_cpu_bytes > 19 * GIB

    # Explicit high min_kv_l2_bytes (18 GiB > 16.2 GiB remainder) falls back to preserve KV L2 floor
    b_high_floor = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=64 * GIB,
        engram_table_bytes=ple_bytes,
        kv_l2_requested_bytes=kv_req_bytes,
        min_kv_l2_bytes=18 * GIB,
    )
    assert b_high_floor.kv_l2_cpu_bytes >= 18 * GIB
    assert b_high_floor.engram_optane_spill_bytes > 0

    with pytest.raises(ValueError, match="min_kv_l2_bytes"):
        compute_host_memory_budget(
            total_ram_bytes=64 * GIB,
            available_ram_bytes=64 * GIB,
            min_kv_l2_bytes=-1,
        )


def test_gpu_lock_dir_env_precedence_and_physical_uuid_resolution(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    gpu_dir = str(tmp_path / "shared_gpu_locks")
    legacy_dir = str(tmp_path / "legacy_locks")

    # VLLM_BITLOOM_GPU_LOCK_DIR overrides VLLM_BITLOOM_AUTO_KV_LOCK_DIR
    env_both = {
        "VLLM_BITLOOM_GPU_LOCK_DIR": gpu_dir,
        "VLLM_BITLOOM_AUTO_KV_LOCK_DIR": legacy_dir,
        "CUDA_VISIBLE_DEVICES": "GPU-11112222-3333-4444-5555-666677778888,GPU-aaaa-bbbb",
    }
    assert resolve_gpu_lock_dir(env=env_both) == gpu_dir
    assert resolve_gpu_lock_dir(env={"VLLM_BITLOOM_AUTO_KV_LOCK_DIR": legacy_dir}) == legacy_dir
    assert resolve_gpu_lock_dir(env={}) == "/tmp"

    # Resolve physical UUID from CUDA_VISIBLE_DEVICES when torch.cuda is unavailable
    gid, is_uuid = resolve_physical_gpu_id(SimpleNamespace(index=0), env=env_both)
    assert gid == "GPU-11112222-3333-4444-5555-666677778888"
    assert is_uuid is True

    # Direct .uuid attribute on device object also resolves as physical UUID
    gid2, is_uuid2 = resolve_physical_gpu_id(SimpleNamespace(uuid="GPU-deadbeef-0001"))
    assert gid2 == "GPU-deadbeef-0001" and is_uuid2 is True

    with caplog.at_level(logging.INFO):
        lock = GpuStartupLock.for_device(SimpleNamespace(index=0), env=env_both)
        with lock:
            info = lock.snapshot_info()
            assert info["gpu_id"] == "GPU-11112222-3333-4444-5555-666677778888"
            assert info["is_physical_uuid"] is True
            assert info["lock_dir"] == gpu_dir
            assert info["lock_path"] == str(
                Path(gpu_dir) / "bitloom-gpu-GPU-11112222-3333-4444-5555-666677778888.lock"
            )
            assert info["is_locked"] is True
    assert any("Acquired BitLoom GPU startup lock" in rec.message for rec in caplog.records)


def test_gpu_share_ledger_order_invariant_sizing_and_dead_pid_cleanup(tmp_path: Path) -> None:
    lock_dir = str(tmp_path / "ledger_locks")
    gpu_uuid = "GPU-99990000-aaaa-bbbb-cccc-ddddeeeeffff"
    alive_pids: set[int] = {1001, 1002, 1003}

    ledger = GpuShareLedger(
        gpu_uuid,
        lock_dir=lock_dir,
        pid_alive_fn=lambda pid: pid in alive_pids,
    )
    cfg_half = AutoKVConfig(mode="share", share_num=1, share_den=2, margin_bytes=512 * MIB)

    # 1) Canonical 8 GiB initial pool (8.5 GiB free - 0.5 GiB margin = 8 GiB pool):
    #    Service A (PID 1001) starts first -> gets 4 GiB KV.
    #    Service B (PID 1002) starts second after A committed 4 GiB (4.5 GiB free -> 4 GiB pool_now)
    #    -> reconstructs 8 GiB pool and ALSO gets 4 GiB KV (4:4, NOT 4:2)!
    snap_a = ledger.allocate_available_bytes(
        free_memory=8 * GIB + 512 * MIB,
        committed_bytes=0,
        transient_peak_bytes=0,
        torch_reserve_growth_bytes=0,
        config=cfg_half,
        pid=1001,
    )
    assert snap_a.allocated_kv_bytes == 4 * GIB

    snap_b = ledger.allocate_available_bytes(
        free_memory=4 * GIB + 512 * MIB,
        committed_bytes=0,
        transient_peak_bytes=0,
        torch_reserve_growth_bytes=0,
        config=cfg_half,
        pid=1002,
    )
    assert snap_b.reconstructed_pool_bytes == 8 * GIB
    assert snap_b.allocated_kv_bytes == 4 * GIB

    # 2) Dead-PID pruning: PID 1001 crashes; PID 1002 shuts down cleanly -> ledger self-cleans!
    alive_pids.remove(1001)
    active_after_crash = ledger.load_active_snapshots()
    assert [s.pid for s in active_after_crash] == [1002]
    assert ledger.remove_pid(1002) is True
    assert ledger.load_active_snapshots() == []

    # 3) Asymmetric share:1/4 + share:3/4 produces 2 GiB : 6 GiB in EITHER startup order!
    cfg_q1 = AutoKVConfig(mode="share", share_num=1, share_den=4, margin_bytes=512 * MIB)
    cfg_q3 = AutoKVConfig(mode="share", share_num=3, share_den=4, margin_bytes=512 * MIB)

    alive_pids.update({2001, 2002})
    s_34_first = ledger.allocate_available_bytes(
        free_memory=8 * GIB + 512 * MIB,
        committed_bytes=0,
        transient_peak_bytes=0,
        torch_reserve_growth_bytes=0,
        config=cfg_q3,
        pid=2001,
    )
    s_14_second = ledger.allocate_available_bytes(
        free_memory=2 * GIB + 512 * MIB,
        committed_bytes=0,
        transient_peak_bytes=0,
        torch_reserve_growth_bytes=0,
        config=cfg_q1,
        pid=2002,
    )
    assert (s_14_second.allocated_kv_bytes, s_34_first.allocated_kv_bytes) == (2 * GIB, 6 * GIB)

    # Physical VRAM safety clamp: if sibling loaded extra weights leaving only 1.5 GiB pool_now,
    # share never over-commits beyond pool_now!
    alive_pids.add(2003)
    s_clamped = ledger.allocate_available_bytes(
        free_memory=int(1.5 * GIB) + 512 * MIB,
        committed_bytes=0,
        transient_peak_bytes=0,
        torch_reserve_growth_bytes=0,
        config=cfg_half,
        pid=2003,
    )
    assert s_clamped.allocated_kv_bytes == int(1.5 * GIB)
