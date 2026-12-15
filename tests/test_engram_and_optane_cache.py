"""Pure-CPU unit tests for RAM -> Optane Engram tiering, Optane KV cache, and host RAM budgeting."""

from __future__ import annotations

import logging
import os
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bitloom_vllm.auto_kv import (
    compute_host_memory_budget,
    recommend_hybrid_cache_policy,
)
from bitloom_vllm.engram_tier import (
    DEFAULT_HOT_SLOT_METADATA_BYTES,
    DEFAULT_OPTANE_MOUNT,
    OPTANE_MODEL_KEYWORDS,
    EngramTierPolicy,
    OptaneMappedTable,
    PlaneSpec,
    StorageMediaClass,
    TieredEngramStore,
    UnsupportedStorageMediaError,
    ZipfianHotRowCache,
    _base_block_device_name,
    _is_optane_model,
    classify_storage_path,
    compress_bf16_row,
    decompress_bf16_row,
    is_engram_tier_enabled,
    maybe_create_deepseek_engram_backend,
    maybe_create_qwen4_ple_embedding,
    parse_sort_threshold_override,
    try_attach_deepseek_engram_backend,
    validate_optane_storage_path,
)
from bitloom_vllm.optane_kv_tier import (
    LookupResult,
    OptaneKVSlotPool,
    OptaneSecondaryTierManager,
    TransferJob,
)

GIB = 1 << 30
MIB = 1 << 20


def _make_mock_storage_env(
    tmp_path: Path,
    *,
    mounts: list[tuple[str, str, str, str]],
    block_devices: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    """Create mock ``/sys/block`` tree and ``/proc/mounts`` file inside ``tmp_path``."""
    sys_block = tmp_path / "sys_block"
    sys_block.mkdir(parents=True, exist_ok=True)
    for dev_name, attrs in block_devices.items():
        dev_dir = sys_block / dev_name
        (dev_dir / "device").mkdir(parents=True, exist_ok=True)
        (dev_dir / "queue").mkdir(parents=True, exist_ok=True)
        if "model" in attrs:
            (dev_dir / "device" / "model").write_text(attrs["model"] + "\n", encoding="utf-8")
        if "rotational" in attrs:
            (dev_dir / "queue" / "rotational").write_text(
                attrs["rotational"] + "\n", encoding="utf-8"
            )
        if "dax" in attrs:
            (dev_dir / "queue" / "dax").write_text(attrs["dax"] + "\n", encoding="utf-8")
        if "slaves" in attrs:
            slaves_dir = dev_dir / "slaves"
            slaves_dir.mkdir(parents=True, exist_ok=True)
            for slave in attrs["slaves"].split(","):
                if slave.strip():
                    (slaves_dir / slave.strip()).write_text("", encoding="utf-8")

    proc_mounts = tmp_path / "proc_mounts"
    lines = [f"{dev} {mp} {fs} {opts} 0 0" for dev, mp, fs, opts in mounts]
    proc_mounts.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sys_block, proc_mounts


# ---------------------------------------------------------------------------
# 1. Storage media classifier & fail-closed NAND SSD guardrail
# ---------------------------------------------------------------------------


def test_classify_optane_nand_dax_ram_and_nfs(tmp_path: Path) -> None:
    optane_mp = str(tmp_path / "optane_vol")
    nand_mp = str(tmp_path / "nand_vol")
    dax_mp = str(tmp_path / "dax_vol")
    ram_mp = str(tmp_path / "ram_vol")
    nfs_mp = str(tmp_path / "nfs_vol")
    hdd_mp = str(tmp_path / "hdd_vol")
    dm_optane_mp = str(tmp_path / "dm_optane_vol")

    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[
            ("/dev/nvme0n1p1", optane_mp, "ext4", "rw,noatime"),
            ("/dev/nvme1n1p1", nand_mp, "ext4", "rw,relatime"),
            ("/dev/pmem0", dax_mp, "ext4", "rw,dax=always"),
            ("tmpfs", ram_mp, "tmpfs", "rw,nosuid"),
            ("storage-node:/exports/models", nfs_mp, "nfs4", "rw,vers=4.2"),
            ("/dev/sda1", hdd_mp, "xfs", "rw,relatime"),
            ("/dev/dm-0", dm_optane_mp, "xfs", "rw,noatime"),
        ],
        block_devices={
            "nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"},
            "nvme1n1": {"model": "SKHynix_HFS001TD9TNI-L2B0B", "rotational": "0"},
            "sda": {"model": "WDC WD40EFAX-68JH4N0", "rotational": "1"},
            "dm-0": {"slaves": "nvme0n1p1"},
        },
    )

    optane_cls = classify_storage_path(
        Path(optane_mp) / "engram", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert optane_cls.media_class is StorageMediaClass.OPTANE_NVM
    assert optane_cls.is_low_latency_nvm
    assert optane_cls.block_device == "nvme0n1"
    assert optane_cls.model == "INTEL SSDPE21K375GA"

    # dm-0 slave resolves back to INTEL SSDPE21K375GA
    dm_cls = classify_storage_path(
        Path(dm_optane_mp) / "tbl", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert dm_cls.media_class is StorageMediaClass.OPTANE_NVM

    nand_cls = classify_storage_path(
        Path(nand_mp) / "engram", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert nand_cls.media_class is StorageMediaClass.NAND_SSD
    assert not nand_cls.is_low_latency_nvm
    assert nand_cls.model == "SKHynix_HFS001TD9TNI-L2B0B"

    dax_cls = classify_storage_path(
        Path(dax_mp) / "kv", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert dax_cls.media_class is StorageMediaClass.DAX
    assert dax_cls.is_low_latency_nvm

    ram_cls = classify_storage_path(
        Path(ram_mp) / "scratch", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert ram_cls.media_class is StorageMediaClass.RAM
    assert ram_cls.is_low_latency_nvm

    nfs_cls = classify_storage_path(
        Path(nfs_mp) / "cache", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert nfs_cls.media_class is StorageMediaClass.HDD_OR_NET
    assert not nfs_cls.is_low_latency_nvm

    hdd_cls = classify_storage_path(
        Path(hdd_mp) / "cache", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert hdd_cls.media_class is StorageMediaClass.HDD_OR_NET


@pytest.mark.parametrize("keyword", OPTANE_MODEL_KEYWORDS)
def test_all_optane_model_keywords_recognized(tmp_path: Path, keyword: str) -> None:
    mp = str(tmp_path / f"vol_{keyword}")
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", mp, "ext4", "rw")],
        block_devices={"nvme0n1": {"model": f"INTEL {keyword} SERIES", "rotational": "0"}},
    )
    cls = classify_storage_path(mp, sys_block_root=sys_block, proc_mounts=proc_mounts)
    assert cls.media_class is StorageMediaClass.OPTANE_NVM


def test_validate_storage_fail_closed_and_allow_ssd_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    optane_mp = str(tmp_path / "optane")
    nand_mp = str(tmp_path / "nand")
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[
            ("/dev/nvme0n1", optane_mp, "ext4", "rw"),
            ("/dev/nvme1n1", nand_mp, "ext4", "rw"),
        ],
        block_devices={
            "nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"},
            "nvme1n1": {"model": "Samsung SSD 990 PRO 2TB", "rotational": "0"},
        },
    )

    # Optane passes without warnings
    ok = validate_optane_storage_path(
        optane_mp, sys_block_root=sys_block, proc_mounts=proc_mounts, env={}
    )
    assert ok.media_class is StorageMediaClass.OPTANE_NVM

    # Ordinary NAND SSD fails closed by default
    with pytest.raises(UnsupportedStorageMediaError, match="VLLM_BITLOOM_ENGRAM_ALLOW_SSD=1") as ei:
        validate_optane_storage_path(
            nand_mp, sys_block_root=sys_block, proc_mounts=proc_mounts, env={}
        )
    assert ei.value.classification.media_class is StorageMediaClass.NAND_SSD

    # Explicit allow_ssd=True or env=1 downgrades with WARNING
    with caplog.at_level(logging.WARNING, logger="bitloom_vllm.engram_tier"):
        warned = validate_optane_storage_path(
            nand_mp, allow_ssd=True, sys_block_root=sys_block, proc_mounts=proc_mounts, env={}
        )
    assert warned.media_class is StorageMediaClass.NAND_SSD
    assert any("non-Optane" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="bitloom_vllm.engram_tier"):
        env_allowed = validate_optane_storage_path(
            nand_mp,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
            env={"VLLM_BITLOOM_ENGRAM_ALLOW_SSD": "1"},
        )
    assert env_allowed.media_class is StorageMediaClass.NAND_SSD
    assert any("VLLM_BITLOOM_ENGRAM_ALLOW_SSD" in rec.message for rec in caplog.records)


def test_engram_tier_policy_and_sort_threshold_parsing() -> None:
    # Unset preserves native vLLM defaults (enabled=False), while default tiers=ram,optane
    p_default = EngramTierPolicy.from_env({}, path_exists=lambda _p: False)
    assert not p_default.enabled
    assert not is_engram_tier_enabled({})
    assert p_default.tiers == ("ram", "optane")
    assert p_default.optane_path is None
    assert not p_default.allow_ssd
    assert not p_default.use_bitmap_bf16

    # Auto-probing default Optane mount when directory exists
    p_auto = EngramTierPolicy.from_env(
        {"VLLM_BITLOOM_ENGRAM_TIER": "auto"},
        path_exists=lambda p: p == DEFAULT_OPTANE_MOUNT,
    )
    assert p_auto.enabled
    assert p_auto.tiers == ("ram", "optane")
    assert p_auto.optane_path == DEFAULT_OPTANE_MOUNT

    # Explicit configuration
    p_custom = EngramTierPolicy.from_env(
        {
            "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
            "VLLM_BITLOOM_OPTANE_PATH": "/tmp/fake-optane",
            "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": "24.5",
            "VLLM_BITLOOM_ENGRAM_ALLOW_SSD": "1",
            "VLLM_BITLOOM_ENGRAM_BITMAP_BF16": "true",
        }
    )
    assert p_custom.enabled
    assert p_custom.optane_path == "/tmp/fake-optane"
    assert p_custom.ram_budget_bytes == int(round(24.5 * GIB))
    assert p_custom.allow_ssd
    assert p_custom.use_bitmap_bf16

    with pytest.raises(ValueError):
        EngramTierPolicy.from_env({"VLLM_BITLOOM_ENGRAM_TIER": "ram,hdd"})
    with pytest.raises(ValueError):
        EngramTierPolicy.from_env({"VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": "-4"})

    assert parse_sort_threshold_override({}) is None
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "8192"}) == (
        8192,
        None,
    )
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "8192,4096"}) == (
        8192,
        4096,
    )
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "none,2048"}) == (
        None,
        2048,
    )


# ---------------------------------------------------------------------------
# 2. ZipfianHotRowCache (S3-FIFO) hit rate, eviction, and thread safety
# ---------------------------------------------------------------------------


def test_zipfian_hot_row_cache_hit_rate_scan_resistance_and_concurrency() -> None:
    cache = ZipfianHotRowCache(capacity=64)
    rng = np.random.default_rng(42)

    # Heavy-tailed Zipfian workload: 16 hot keys account for 85% of accesses,
    # mixed with 15% one-hit cold scans that must not flush the hot working set.
    hot_ids = list(range(16))
    for step in range(800):
        if rng.random() < 0.85:
            rid = hot_ids[int(rng.integers(0, len(hot_ids)))]
        else:
            rid = 10_000 + step  # one-hit cold scan
        val = cache.get(rid)
        if val is None:
            cache.put(rid, bytes([rid % 251]) * 16)

    st = cache.stats()
    assert st.size <= 64
    assert st.evictions > 0
    assert st.promotions > 0
    assert st.hit_rate >= 0.78, f"Expected high Zipfian hit rate, got {st.hit_rate:.3f}"

    # Small capacity (<4) falls back cleanly to LRU
    tiny = ZipfianHotRowCache(capacity=2)
    tiny.put(1, b"a")
    tiny.put(2, b"b")
    assert tiny.get(1) == b"a"
    tiny.put(3, b"c")  # evicts 2
    assert 2 not in tiny
    assert tiny.get(1) == b"a"
    assert tiny.get(3) == b"c"
    assert tiny.stats().evictions == 1

    # Multi-threaded concurrent get/put safety
    mt_cache = ZipfianHotRowCache(capacity=32)
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(400):
                key = (i % 48) if (i % 3 != 0) else (tid * 1000 + i)
                if mt_cache.get(key) is None:
                    mt_cache.put(key, (key, tid))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert errors == []
    assert len(mt_cache) <= 32


# ---------------------------------------------------------------------------
# 3. 0-ULP bitmap_bf16 row compression & TieredEngramStore prefetch roundtrip
# ---------------------------------------------------------------------------


def test_bitmap_bf16_row_0ulp_bit_exact_and_compression() -> None:
    rng = np.random.default_rng(7)
    # Realistic BF16 distribution: exponents concentrated around 120..126 with rare outliers
    signs = rng.integers(0, 2, size=512, dtype=np.uint16)
    exps = rng.choice(
        [122, 123, 124, 121, 125, 0, 127], size=512, p=[0.35, 0.30, 0.22, 0.05, 0.05, 0.02, 0.01]
    ).astype(np.uint16)
    mants = rng.integers(0, 128, size=512, dtype=np.uint16)
    u16 = (signs << 15) | (exps << 7) | mants
    raw = u16.view(np.uint8)

    comp = compress_bf16_row(raw)
    restored = decompress_bf16_row(comp)
    assert np.array_equal(restored, raw), "bitmap_bf16 must be strictly 0-ULP bit-exact"
    effective_bpw = (comp.nbytes * 8.0) / 512
    assert effective_bpw < 13.0, f"Expected ~12.1 bpw, got {effective_bpw:.2f} bpw"


def test_tiered_engram_store_multiplane_prefetch_and_optane_roundtrip(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_engram"
    nand_dir = tmp_path / "nand_engram"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[
            ("/dev/nvme0n1p1", str(optane_dir), "ext4", "rw,noatime"),
            ("/dev/nvme1n1p1", str(nand_dir), "ext4", "rw"),
        ],
        block_devices={
            "nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"},
            "nvme1n1": {"model": "SKHynix_HFS001TD9TNI", "rotational": "0"},
        },
    )

    # 1) Fail-closed on NAND SSD without allow_ssd
    with pytest.raises(UnsupportedStorageMediaError):
        TieredEngramStore.for_qwen4_ple(
            table_id="qwen4_ple_blocked",
            num_rows=64,
            weight_row_bytes=64,
            weight_scale_row_bytes=8,
            ram_budget_bytes=512,
            optane_dir=nand_dir,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )

    # 2) Qwen4 multi-plane (weight + weight_scale) on Optane with async prefetch overlap
    rng = np.random.default_rng(123)
    num_rows = 128
    w_data = rng.integers(0, 256, size=(num_rows, 64), dtype=np.uint8)
    s_data = rng.integers(0, 256, size=(num_rows, 8), dtype=np.uint8)

    with TieredEngramStore.for_qwen4_ple(
        table_id="qwen4_layer2_ple",
        num_rows=num_rows,
        weight_row_bytes=64,
        weight_scale_row_bytes=8,
        ram_budget_bytes=8 * (64 + 8 + DEFAULT_HOT_SLOT_METADATA_BYTES),
        optane_dir=optane_dir,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as store:
        assert store.mode == "ram_optane"
        # Populate in shards
        store.write_rows("weight", 0, w_data[:64])
        store.write_rows("weight", 64, w_data[64:])
        store.write_rows("weight_scale", 0, s_data)
        store.finalize_writes()

        # First prefetch: misses Tier-0, fetches from Optane mmap, warms cache
        batch_ids = np.array([[5, 12, 5, 99], [12, 0, 127, 5]], dtype=np.int64)
        handle = store.start_prefetch(batch_ids)
        out1 = store.finalize_prefetch(handle, reshape_to_input=True)
        assert out1["weight"].shape == (2, 4, 64)
        assert out1["weight_scale"].shape == (2, 4, 8)
        assert np.array_equal(out1["weight"], w_data[batch_ids])
        assert np.array_equal(out1["weight_scale"], s_data[batch_ids])

        st1 = store.stats()
        assert st1.optane_media_class == "optane_nvm"
        assert st1.tier1_fetches == 1
        assert st1.tier1_rows_read == 5  # deduplicated unique ids: {0, 5, 12, 99, 127}

        # Second prefetch of same hot rows: 100% Tier-0 hot cache hits, 0 extra Tier-1 reads!
        store.start_prefetch(batch_ids)
        out2 = store.finalize_prefetch(reshape_to_input=True)
        assert np.array_equal(out2["weight"], w_data[batch_ids])
        assert np.array_equal(out2["weight_scale"], s_data[batch_ids])
        st2 = store.stats()
        assert st2.tier1_fetches == 1
        assert st2.hot_cache.hits >= 5

    # 3) DeepSeek-V4.1 (FP8 weight + UE8M0 weight_scale_inv) + bitmap_bf16 single-plane BF16
    ds_w = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    ds_s = rng.integers(120, 134, size=(64, 4), dtype=np.uint8)
    with TieredEngramStore.for_deepseek_engram(
        table_id="deepseek_v41_layer1",
        num_rows=64,
        dim=128,
        block_size=32,
        ram_budget_bytes=16 * 132,
        optane_dir=optane_dir,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as ds_store:
        ds_store.write_rows("weight", 0, ds_w)
        ds_store.write_rows("weight_scale_inv", 0, ds_s)
        ds_store.finalize_writes()
        q = np.array([3, 19, 63, 3], dtype=np.int64)
        got = ds_store.finalize_prefetch(ds_store.start_prefetch(q))
        assert np.array_equal(got["weight"], ds_w[q])
        assert np.array_equal(got["weight_scale_inv"], ds_s[q])

    # 4) bitmap_bf16 0-ULP mode inside TieredEngramStore
    bf16_rows = (
        (rng.integers(0, 2, size=(40, 128), dtype=np.uint16) << 15)
        | (
            rng.choice([123, 124, 125, 122], size=(40, 128), p=[0.4, 0.35, 0.2, 0.05]).astype(
                np.uint16
            )
            << 7
        )
        | rng.integers(0, 128, size=(40, 128), dtype=np.uint16)
    ).view(np.uint8)
    with TieredEngramStore(
        table_id="bf16_compressed_table",
        num_rows=40,
        planes=[PlaneSpec("weight", 256, "bfloat16")],
        ram_budget_bytes=20 * 256,
        optane_dir=optane_dir,
        use_bitmap_bf16=True,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as bf16_store:
        bf16_store.write_rows("weight", 0, bf16_rows)
        bf16_store.finalize_writes()
        ids = np.arange(10, dtype=np.int64)
        first = bf16_store.fetch_rows(ids)["weight"]
        second = bf16_store.fetch_rows(ids)["weight"]  # served from compressed hot cache!
        assert np.array_equal(first, bf16_rows[ids])
        assert np.array_equal(second, bf16_rows[ids])
        st = bf16_store.stats()
        assert st.compressed_cache_bytes < st.uncompressed_cache_bytes

    # 5) Re-open existing OptaneMappedTable read-only and verify persistence
    with OptaneMappedTable(
        optane_dir,
        table_id="qwen4_layer2_ple",
        num_rows=num_rows,
        planes=[PlaneSpec("weight", 64), PlaneSpec("weight_scale", 8)],
        create=False,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as reopened:
        persisted = reopened.read_rows([0, 42, 127])
        assert np.array_equal(persisted["weight"], w_data[[0, 42, 127]])
        assert np.array_equal(persisted["weight_scale"], s_data[[0, 42, 127]])


# ---------------------------------------------------------------------------
# 4. Out-of-Tree OptaneKVSlotPool & OptaneSecondaryTierManager
# ---------------------------------------------------------------------------


def test_optane_kv_slot_pool_single_file_crud_eviction_and_guardrail(tmp_path: Path) -> None:
    optane_kv_dir = tmp_path / "optane_kv"
    nand_kv_dir = tmp_path / "nand_kv"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[
            ("/dev/nvme0n1", str(optane_kv_dir), "ext4", "rw,noatime"),
            ("/dev/nvme1n1", str(nand_kv_dir), "ext4", "rw"),
        ],
        block_devices={
            "nvme0n1": {"model": "INTEL OPTANE P5800X", "rotational": "0"},
            "nvme1n1": {"model": "Crucial_CT2000T500SSD8", "rotational": "0"},
        },
    )

    # Default fail-closed on NAND SSD
    with pytest.raises(UnsupportedStorageMediaError):
        OptaneKVSlotPool(
            nand_kv_dir,
            block_size_bytes=4096,
            num_slots=4,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )

    # Pre-allocated single file, write/read/overwrite/LRU eviction/manual evict
    block_sz = 3072  # intentionally non-4K multiple to verify 4K slot_stride alignment
    with OptaneKVSlotPool(
        optane_kv_dir,
        block_size_bytes=block_sz,
        num_slots=3,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as pool:
        assert pool.slot_stride_bytes == 4096
        assert pool.pool_file.stat().st_size == 3 * 4096
        # Strictly ONE backing file (zero per-block file/tmp fan-out!)
        assert [p.name for p in optane_kv_dir.iterdir()] == ["bitloom_kv_slots.bin"]

        b0 = bytes([0x11]) * block_sz
        b1 = bytes([0x22]) * block_sz
        b2 = bytes([0x33]) * block_sz
        b3 = bytes([0x44]) * block_sz
        b1_new = bytes([0x99]) * block_sz

        pool.store_block(b"k0", b0)
        pool.store_block(b"k1", b1)
        pool.store_block(b"k2", b2)
        assert pool.load_block(b"k0") == b0  # touches k0 -> k1 is now LRU

        # Overwrite existing k1 in-place -> k2 becomes LRU
        pool.store_block(b"k1", b1_new)
        assert pool.load_block(b"k1") == b1_new

        # Store k3 -> evicts k2 (LRU)
        pool.store_block(b"k3", b3)
        assert not pool.contains(b"k2")
        assert pool.load_block(b"k2") is None
        assert pool.load_block(b"k3") == b3
        assert pool.load_block(b"k0") == b0

        # Manual eviction frees a slot
        assert pool.evict_block(b"k0") is True
        assert pool.evict_block(b"k0") is False
        st = pool.stats()
        assert st.used_slots == 2
        assert st.free_slots == 1
        assert st.overwrites == 1
        assert st.evictions == 2  # 1 LRU + 1 manual
        assert st.hits == 4
        assert st.misses == 1
        assert st.media_class == "optane_nvm"
        # Still strictly 1 file on disk
        assert len(list(optane_kv_dir.iterdir())) == 1


def test_optane_secondary_tier_manager_async_store_and_promote(tmp_path: Path) -> None:
    optane_kv_dir = tmp_path / "optane_tier_mgr"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_kv_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )

    block_sz = 4096
    # Simulated primary CPU KV pool: 6 chunks of 4096 bytes
    primary_buf = np.zeros((6, block_sz), dtype=np.uint8)
    rng = np.random.default_rng(99)
    primary_buf[0] = rng.integers(0, 256, size=block_sz, dtype=np.uint8)
    primary_buf[1] = rng.integers(0, 256, size=block_sz, dtype=np.uint8)
    primary_view = memoryview(primary_buf)

    mgr = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=primary_view,
        tier_type="optane",
        root_dir=optane_kv_dir,
        capacity_bytes=4 * block_sz,
        n_io_workers=2,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        assert mgr.on_new_request(None) is not None
        k0, k1 = b"block_hash_0000", b"block_hash_0001"
        assert mgr.lookup(k0) == LookupResult.MISS

        # Async cascade: primary chunks [0, 1] -> Optane
        mgr.submit_store(
            TransferJob(
                job_id=1,
                keys=[k0, k1],
                chunk_ids=np.array([0, 1]),
                is_promotion=False,
                req_context=None,
            )
        )
        mgr.drain_jobs()
        store_results = list(mgr.get_finished_jobs())
        assert len(store_results) == 1
        assert store_results[0].job_id == 1
        assert store_results[0].success is True
        assert store_results[0].transfer_bytes == 2 * block_sz
        assert mgr.lookup(k0) == LookupResult.HIT
        assert mgr.lookup(k1) == LookupResult.HIT

        # Async promote: Optane -> primary chunks [4, 5]
        mgr.submit_load(
            TransferJob(
                job_id=2,
                keys=[k0, k1],
                chunk_ids=np.array([4, 5]),
                is_promotion=True,
                req_context=None,
            )
        )
        mgr.drain_jobs()
        load_results = list(mgr.get_finished_jobs())
        assert len(load_results) == 1
        assert load_results[0].success is True
        assert np.array_equal(primary_buf[4], primary_buf[0])
        assert np.array_equal(primary_buf[5], primary_buf[1])

        # Partial load recovery when second key was evicted before load
        assert mgr.evict_block(k1) is True
        mgr.submit_load(
            TransferJob(
                job_id=3,
                keys=[k0, k1],
                chunk_ids=np.array([2, 3]),
                is_promotion=True,
                req_context=None,
            )
        )
        mgr.drain_jobs()
        partial = list(mgr.get_finished_jobs())
        assert len(partial) == 1
        assert partial[0].success is False
        assert partial[0].successful_keys == (k0,)
        assert np.array_equal(primary_buf[2], primary_buf[0])
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 5. Unified Host RAM budgeter & Hybrid Attention SWA protection
# ---------------------------------------------------------------------------


def test_compute_host_memory_budget_boundaries_prevent_oom() -> None:
    # Case 1: Plenty of host RAM (256 GiB total, 220 GiB free) -> both fit, 0 spill
    b_ample = compute_host_memory_budget(
        total_ram_bytes=256 * GIB,
        available_ram_bytes=220 * GIB,
        engram_table_bytes=100 * GIB,
        kv_l2_requested_bytes=32 * GIB,
    )
    assert b_ample.os_reserve_bytes == int(round(256 * GIB * 0.15))
    assert b_ample.engram_ram_bytes == 100 * GIB
    assert b_ample.engram_optane_spill_bytes == 0
    assert b_ample.kv_l2_cpu_bytes == 32 * GIB
    assert b_ample.total_allocated_bytes <= b_ample.usable_host_ram_bytes
    assert not b_ample.oom_risk

    # Case 2: Dual-3080 host (64 GiB total, 52 GiB free) with 189 GiB Engram + 16 GiB KV L2
    b_tight = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=52 * GIB,
        engram_table_bytes=189 * GIB,
        kv_l2_requested_bytes=16 * GIB,
    )
    # OS reserve = max(9.6 GiB, 8 GiB) = 9.6 GiB -> usable ~= 42.4 GiB
    assert b_tight.total_allocated_bytes <= b_tight.usable_host_ram_bytes
    assert b_tight.engram_ram_bytes > 0
    assert b_tight.kv_l2_cpu_bytes > 0
    assert b_tight.engram_ram_bytes + b_tight.engram_optane_spill_bytes == 189 * GIB
    assert b_tight.engram_optane_spill_bytes > 140 * GIB
    assert not b_tight.oom_risk

    # Case 3: Contention where KV L2 asks for small slice -> unused remainder returns to Engram
    b_small_kv = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=50 * GIB,
        engram_table_bytes=60 * GIB,
        kv_l2_requested_bytes=4 * GIB,
    )
    assert b_small_kv.kv_l2_cpu_bytes == 4 * GIB
    assert b_small_kv.engram_ram_bytes == b_small_kv.usable_host_ram_bytes - 4 * GIB
    assert b_small_kv.unallocated_headroom_bytes == 0

    # Case 4: Critical low RAM (available <= OS reserve) -> 0 pinned, oom_risk=True
    b_crit = compute_host_memory_budget(
        total_ram_bytes=32 * GIB,
        available_ram_bytes=6 * GIB,
        engram_table_bytes=40 * GIB,
        kv_l2_requested_bytes=8 * GIB,
    )
    assert b_crit.usable_host_ram_bytes == 0
    assert b_crit.engram_ram_bytes == 0
    assert b_crit.kv_l2_cpu_bytes == 0
    assert b_crit.engram_optane_spill_bytes == 40 * GIB
    assert b_crit.oom_risk is True

    with pytest.raises(ValueError):
        compute_host_memory_budget(total_ram_bytes=0, available_ram_bytes=0)
    with pytest.raises(ValueError):
        compute_host_memory_budget(
            total_ram_bytes=64 * GIB, available_ram_bytes=32 * GIB, reserve_ratio=1.0
        )


def test_recommend_hybrid_cache_policy_gemma4_qwen4_and_uniform() -> None:
    # Gemma 4 26B-A4B: 5 Full + 25 SWA (sliding_window=1024)
    gemma4 = recommend_hybrid_cache_policy(
        num_full_layers=5,
        num_swa_layers=25,
        sliding_window=1024,
        max_model_len=131072,
        block_size=64,
        gpu_kv_blocks=3608,
    )
    assert gemma4.is_hybrid is True
    assert gemma4.swa_to_full_ratio == pytest.approx(5.0)
    assert gemma4.evict_swa_first is True
    assert gemma4.prefix_cache_retention_interval == 1024
    assert gemma4.suggested_vllm_kv_flags["prefix_cache_retention_interval"] == 1024

    # Tight GPU KV pool doubles retention interval to save decode headroom
    gemma4_tight = recommend_hybrid_cache_policy(
        num_full_layers=5,
        num_swa_layers=25,
        sliding_window=1024,
        max_model_len=131072,
        block_size=64,
        gpu_kv_blocks=1024,
    )
    assert gemma4_tight.prefix_cache_retention_interval == 2048

    # Uniform Full-Attention model does not enable SWA protection
    uniform = recommend_hybrid_cache_policy(num_full_layers=32, num_swa_layers=0)
    assert uniform.is_hybrid is False
    assert uniform.prefix_cache_retention_interval is None
    assert uniform.evict_swa_first is False


# ---------------------------------------------------------------------------
# 6. Regression suite for C1-C5, M1-M7, m1/m3/m4
# ---------------------------------------------------------------------------


def _build_fake_torch(*, capturing: bool = False, cuda_available: bool = False) -> Any:
    """Minimal pure-NumPy ``torch`` stand-in for testing Qwen4/DeepSeek adapters on CPU."""

    class _DType:
        def __init__(self, name: str, np_dtype: Any, itemsize: int) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize

        def __str__(self) -> str:
            return f"torch.{self.name}"

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    uint8 = _DType("uint8", np.uint8, 1)
    int32 = _DType("int32", np.int32, 4)
    int64 = _DType("int64", np.int64, 8)
    float32 = _DType("float32", np.float32, 4)
    bfloat16 = _DType("bfloat16", np.dtype("<u2"), 2)
    float8_e4m3fn = _DType("float8_e4m3fn", np.uint8, 1)

    class _Device:
        def __init__(self, spec: str | _Device = "cpu") -> None:
            self.type = spec.type if isinstance(spec, _Device) else str(spec).split(":")[0]

        def __eq__(self, other: object) -> bool:
            if isinstance(other, _Device):
                return self.type == other.type
            return self.type == str(other)

        def __repr__(self) -> str:
            return f"device({self.type!r})"

    def _decode_fp8_e4m3fn(arr_u8: np.ndarray) -> np.ndarray:
        u = arr_u8.astype(np.uint32)
        sign = np.where((u & 0x80) != 0, -1.0, 1.0)
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        out = np.zeros_like(sign, dtype=np.float32)
        normal = (exp > 0) & ~((exp == 15) & (mant == 7))
        subnormal = (exp == 0) & (mant != 0)
        out[normal] = (
            sign[normal]
            * (1.0 + mant[normal] / 8.0)
            * np.ldexp(1.0, exp[normal].astype(np.int32) - 7)
        )
        out[subnormal] = sign[subnormal] * (mant[subnormal] / 8.0) * (2.0**-6)
        return out

    def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
        u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
        return (u32 >> 16).astype(np.dtype("<u2"))

    def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
        u32 = arr_u16.astype(np.uint32) << 16
        return u32.view(np.float32)

    class _Tensor:
        def __init__(
            self,
            arr: np.ndarray,
            dtype: _DType,
            device: str | _Device = "cpu",
            *,
            pinned: bool = False,
        ) -> None:
            self._arr = arr
            self.dtype = dtype
            self.device = _Device(device)
            self._pinned = pinned
            self.weight_loader: Any = None
            self.engram_vocab_start: int = 0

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

        def element_size(self) -> int:
            return self.dtype.itemsize

        def detach(self) -> _Tensor:
            return self

        def contiguous(self) -> _Tensor:
            return _Tensor(
                np.ascontiguousarray(self._arr), self.dtype, self.device, pinned=self._pinned
            )

        def cpu(self) -> _Tensor:
            return _Tensor(self._arr.copy(), self.dtype, "cpu")

        def numpy(self) -> np.ndarray:
            return self._arr

        def view(self, *args: Any) -> _Tensor:
            if len(args) == 1 and isinstance(args[0], _DType):
                target = args[0]
                if target is self.dtype:
                    return _Tensor(self._arr, target, self.device, pinned=self._pinned)
                raw = np.ascontiguousarray(self._arr)
                if raw.ndim == 0:
                    viewed = raw.view(target.np_dtype)
                else:
                    last_bytes = raw.shape[-1] * self.dtype.itemsize
                    viewed = raw.view(target.np_dtype).reshape(
                        *raw.shape[:-1], last_bytes // target.itemsize
                    )
                return _Tensor(viewed, target, self.device, pinned=self._pinned)
            return _Tensor(self._arr.reshape(*args), self.dtype, self.device, pinned=self._pinned)

        def reshape(self, *args: Any) -> _Tensor:
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            return _Tensor(self._arr.reshape(*shape), self.dtype, self.device, pinned=self._pinned)

        def flatten(self, start_dim: int = 0) -> _Tensor:
            if start_dim < 0:
                start_dim += self.ndim
            new_shape = (*self.shape[:start_dim], -1)
            return self.reshape(*new_shape)

        def unsqueeze(self, dim: int) -> _Tensor:
            return _Tensor(
                np.expand_dims(self._arr, axis=dim), self.dtype, self.device, pinned=self._pinned
            )

        def clamp(self, lo: int, hi: int) -> _Tensor:
            return _Tensor(np.clip(self._arr, lo, hi), self.dtype, self.device, pinned=self._pinned)

        def masked_fill(self, mask: _Tensor, value: float | int) -> _Tensor:
            out = self._arr.copy()
            bmask = np.broadcast_to(mask._arr.astype(bool), out.shape)
            out[bmask] = value
            return _Tensor(out, self.dtype, self.device)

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
                else:
                    arr = arr.astype(target_dtype.np_dtype)
            return _Tensor(arr.copy(), target_dtype, target_dev)

        def copy_(self, src: _Tensor, non_blocking: bool = False) -> _Tensor:
            del non_blocking
            if src.dtype is not self.dtype:
                src = src.to(dtype=self.dtype)
            self._arr[...] = src._arr
            return self

        def zero_(self) -> _Tensor:
            self._arr[...] = 0
            return self

        def __getitem__(self, item: Any) -> _Tensor:
            return _Tensor(self._arr[item], self.dtype, self.device, pinned=self._pinned)

        def __sub__(self, other: Any) -> _Tensor:
            val = other._arr if isinstance(other, _Tensor) else other
            return _Tensor(self._arr - val, self.dtype, self.device)

        def __mul__(self, other: Any) -> _Tensor:
            val = other._arr if isinstance(other, _Tensor) else other
            return _Tensor(self._arr * val, self.dtype, self.device)

        def __lshift__(self, bits: int) -> _Tensor:
            return _Tensor(self._arr << bits, self.dtype, self.device)

        def __ge__(self, other: Any) -> _Tensor:
            return _Tensor(self._arr >= other, uint8, self.device)

        def __lt__(self, other: Any) -> _Tensor:
            return _Tensor(self._arr < other, uint8, self.device)

        def __and__(self, other: _Tensor) -> _Tensor:
            return _Tensor(np.logical_and(self._arr, other._arr), uint8, self.device)

        def __invert__(self) -> _Tensor:
            return _Tensor(np.logical_not(self._arr), uint8, self.device)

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
        return _Tensor(np.zeros(dims, dtype=dtype.np_dtype), dtype, device, pinned=pin_memory)

    def _zeros(*shape: Any, dtype: _DType = float32, device: Any = "cpu", pin_memory: bool = False):
        return _empty(*shape, dtype=dtype, device=device, pin_memory=pin_memory)

    def _arange(n: int, dtype: _DType = int64, device: Any = "cpu"):
        return _Tensor(np.arange(n, dtype=dtype.np_dtype), dtype, device)

    def _from_numpy(arr: np.ndarray):
        dtype_map = {
            np.dtype(np.uint8): uint8,
            np.dtype(np.int32): int32,
            np.dtype(np.int64): int64,
            np.dtype(np.float32): float32,
        }
        return _Tensor(arr, dtype_map.get(arr.dtype, uint8), "cpu")

    def _cat(tensors: tuple[_Tensor, ...] | list[_Tensor], dim: int = 0):
        return _Tensor(
            np.concatenate([t._arr for t in tensors], axis=dim),
            tensors[0].dtype,
            tensors[0].device,
        )

    fake.empty = _empty  # type: ignore[attr-defined]
    fake.zeros = _zeros  # type: ignore[attr-defined]
    fake.arange = _arange  # type: ignore[attr-defined]
    fake.from_numpy = _from_numpy  # type: ignore[attr-defined]
    fake.cat = _cat  # type: ignore[attr-defined]

    class _FakeEvent:
        def __init__(self) -> None:
            self.synced = False

        def record(self, _stream: Any) -> None:
            pass

        def synchronize(self) -> None:
            self.synced = True

    cuda_mod = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_current_stream_capturing=lambda: capturing,
        current_stream=lambda: object(),
        Event=_FakeEvent,
    )
    fake.cuda = cuda_mod  # type: ignore[attr-defined]
    return fake


def test_c1_c2_c4_qwen4_fp8_vs_nvfp4_and_cudagraph_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = _build_fake_torch(capturing=False, cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    decorated_fns: list[str] = []

    def _fake_eager_break(fn: Any) -> Any:
        decorated_fns.append(fn.__name__)
        return fn

    fake_vllm = types.ModuleType("vllm")
    fake_comp = types.ModuleType("vllm.compilation")
    fake_bcg = types.ModuleType("vllm.compilation.breakable_cudagraph")
    fake_bcg.eager_break_during_capture = _fake_eager_break  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.compilation", fake_comp)
    monkeypatch.setitem(sys.modules, "vllm.compilation.breakable_cudagraph", fake_bcg)

    optane_dir = tmp_path / "optane_qwen4"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )
    env = {
        "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
        "VLLM_BITLOOM_OPTANE_PATH": str(optane_dir),
        "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": "0.0000001",  # ~107 B < 264 B table -> Tier-1 Optane
    }
    assert (
        maybe_create_deepseek_engram_backend(
            table_id="disabled",
            num_rows=8,
            dim=32,
            block_size=32,
            vocab_start_idx=0,
            head_start=0,
            part_n_hash_cols=2,
            env={"VLLM_BITLOOM_ENGRAM_TIER": "off"},
        )
        is None
    )

    class _FakeBasePLE:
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
            self.tp_rank = 3
            self.data_parallel_rank = data_parallel_rank
            embedding_method.create_weights(self, embedding_dim, params_dtype)

    # 1) FP8 has a 1D global weight_scale -> MUST NOT be misclassified as NVFP4!
    orig_fp8_scale_loader = object()

    class Qwen4ExpPLEFp8EmbeddingMethod:
        def create_weights(self, layer: Any, dim: int, _params_dtype: Any) -> None:
            layer.weight = layer.allocate_embedding_weight(0, dim, fake_torch.float8_e4m3fn)
            layer.weight_scale = fake_torch.empty((1,), dtype=fake_torch.float32)
            layer.weight_scale.weight_loader = orig_fp8_scale_loader

        def lookup_dtype(self, layer: Any) -> Any:
            return layer.weight.dtype

    fp8_emb = maybe_create_qwen4_ple_embedding(
        base_cls=_FakeBasePLE,
        num_embeddings=16,
        embedding_dim=32,
        params_dtype=fake_torch.bfloat16,
        padding_size=16,
        prefix="layers.2.ple",
        embedding_method=Qwen4ExpPLEFp8EmbeddingMethod(),
        num_ngram_heads=2,
        max_total_tokens=4,
        data_parallel_rank=1,
        env=env,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    assert fp8_emb is not None
    try:
        assert fp8_emb._nvfp4 is False
        # C1: FP8 global weight_scale.weight_loader was NOT overwritten!
        assert fp8_emb.weight_scale.weight_loader is orig_fp8_scale_loader
        # C4: table_id includes etp_rank, dp_rank, and pid
        assert f"_etp3_dp1_p{os.getpid()}" in fp8_emb._store.table_id
        # C2: eager_break_during_capture applied to start_prefetch and _finalize_prefetch
        assert "start_prefetch" in decorated_fns
        assert "_finalize_prefetch" in decorated_fns
        # Load FP8 rows and verify static output buffer address stability
        w_fp8 = fake_torch.from_numpy(np.arange(16 * 32, dtype=np.uint8).reshape(16, 32)).view(
            fake_torch.float8_e4m3fn
        )
        fp8_emb.weight.weight_loader(fp8_emb.weight, w_fp8, checkpoint_start=0)
        ids = fake_torch.from_numpy(np.array([[1, 2], [3, 4]], dtype=np.int64))
        fp8_emb.start_prefetch(ids)
        out1 = fp8_emb.finalize_prefetch(2)
        fp8_emb.start_prefetch(ids)
        out2 = fp8_emb.finalize_prefetch(2)
        assert out1.shape == (2, 64)
        assert out1.numpy().ctypes.data == out2.numpy().ctypes.data
    finally:
        fp8_emb.close()

    # 2) True NVFP4 (2D weight_scale) decodes via embedding_method.decode_rows(..., weight_scale_2)
    decode_calls: list[dict[str, Any]] = []

    class Qwen4ExpPLENvFp4EmbeddingMethod:
        def create_weights(self, layer: Any, dim: int, _params_dtype: Any) -> None:
            layer.weight = layer.allocate_embedding_weight(0, dim // 2, fake_torch.uint8)
            layer.weight_scale = layer.allocate_embedding_weight(
                0, dim // 16, fake_torch.float8_e4m3fn
            )
            layer.weight_scale_2 = fake_torch.from_numpy(np.array([2.0], dtype=np.float32))

        def lookup_dtype(self, layer: Any) -> Any:
            return layer.params_dtype

        @staticmethod
        def decode_rows(
            weight: Any,
            weight_scale: Any,
            weight_scale_2: Any,
            ids: Any,
            output: Any,
            vocab_start: int,
            vocab_end: int,
        ) -> None:
            decode_calls.append(
                {
                    "w_shape": weight.shape,
                    "s_shape": weight_scale.shape,
                    "scale2": float(weight_scale_2.numpy()[0]),
                    "ids": ids.numpy().tolist(),
                    "vocab": (vocab_start, vocab_end),
                }
            )
            # Fill decoded output deterministically from weight byte 0 + scale byte 0
            w0 = weight.numpy()[..., :1].astype(np.uint16)
            s0 = weight_scale.numpy()[..., :1].astype(np.uint16)
            output.numpy()[...] = w0 + s0 * 256

    nvfp4_emb = maybe_create_qwen4_ple_embedding(
        base_cls=_FakeBasePLE,
        num_embeddings=16,
        embedding_dim=32,
        params_dtype=fake_torch.bfloat16,
        padding_size=16,
        prefix="layers.5.ple",
        embedding_method=Qwen4ExpPLENvFp4EmbeddingMethod(),
        num_ngram_heads=2,
        max_total_tokens=4,
        data_parallel_rank=0,
        env=env,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    assert nvfp4_emb is not None
    try:
        assert nvfp4_emb._nvfp4 is True
        w_nv = fake_torch.from_numpy(np.full((16, 16), 7, dtype=np.uint8))
        s_nv = fake_torch.from_numpy(np.full((16, 2), 3, dtype=np.uint8)).view(
            fake_torch.float8_e4m3fn
        )
        nvfp4_emb.weight.weight_loader(nvfp4_emb.weight, w_nv, checkpoint_start=0)
        nvfp4_emb.weight_scale.weight_loader(nvfp4_emb.weight_scale, s_nv, checkpoint_start=0)
        ids = fake_torch.from_numpy(np.array([[0, 5], [1, 2]], dtype=np.int64))
        nvfp4_emb.start_prefetch(ids)
        out = nvfp4_emb.finalize_prefetch(2)
        assert out.shape == (2, 64)
        assert len(decode_calls) == 1
        assert decode_calls[0]["w_shape"] == (2, 2, 16)
        assert decode_calls[0]["s_shape"] == (2, 2, 2)
        assert decode_calls[0]["scale2"] == 2.0
        assert decode_calls[0]["ids"] == [0, 1, 2, 3]
        assert decode_calls[0]["vocab"] == (0, 4)
        assert np.all(out.numpy() == (7 + 3 * 256))

        # M3: Verify pinned host staging buffers on CUDA-device Qwen4 NVFP4 & DeepSeek paths
        cuda_torch = _build_fake_torch(capturing=False, cuda_available=True)
        monkeypatch.setitem(sys.modules, "torch", cuda_torch)

        class _CudaBasePLE(_FakeBasePLE):
            def allocate_embedding_weight(
                self, num_embeddings_: int, embedding_dim_: int, dtype: Any
            ) -> Any:
                return cuda_torch.empty((0, embedding_dim_), dtype=dtype, device="cuda")

        class _CudaNvFp4Method(Qwen4ExpPLENvFp4EmbeddingMethod):
            def create_weights(self, layer: Any, dim: int, _params_dtype: Any) -> None:
                layer.weight = cuda_torch.empty(
                    (0, dim // 2), dtype=cuda_torch.uint8, device="cuda"
                )
                layer.weight_scale = cuda_torch.empty(
                    (0, dim // 16), dtype=cuda_torch.float8_e4m3fn, device="cuda"
                )
                layer.weight_scale_2 = cuda_torch.from_numpy(np.array([1.0], dtype=np.float32)).to(
                    "cuda"
                )

        _CudaNvFp4Method.__name__ = "Qwen4ExpPLENvFp4EmbeddingMethod"
        cuda_emb = maybe_create_qwen4_ple_embedding(
            base_cls=_CudaBasePLE,
            num_embeddings=8,
            embedding_dim=32,
            params_dtype=cuda_torch.bfloat16,
            padding_size=8,
            prefix="layers.9.ple",
            embedding_method=_CudaNvFp4Method(),
            num_ngram_heads=2,
            max_total_tokens=4,
            env=env,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )
        assert cuda_emb is not None
        try:
            assert cuda_emb._host_ids.is_pinned()
            assert cuda_emb._host_weight_staging.is_pinned()
            assert cuda_emb._host_scale_staging.is_pinned()
            assert cuda_emb._output_buffer.is_cuda
            cuda_ids = cuda_torch.from_numpy(np.array([[0, 1], [2, 3]], dtype=np.int64)).to("cuda")
            cuda_emb.start_prefetch(cuda_ids)
            cuda_out = cuda_emb.finalize_prefetch(2)
            assert cuda_out.is_cuda
            assert cuda_out.shape == (2, 64)
        finally:
            cuda_emb.close()

        # C2: FULL CUDA graph capture raises clear RuntimeError
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        fake_torch.cuda.is_available = lambda: True
        fake_torch.cuda.is_current_stream_capturing = lambda: True
        with pytest.raises(RuntimeError, match="FULL CUDA graph capture"):
            nvfp4_emb.start_prefetch(ids)
    finally:
        nvfp4_emb.close()


def test_c3_c4_m4_deepseek_packed_zero_pad_ue8m0_and_multi_layer_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = _build_fake_torch(capturing=False, cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    optane_dir = tmp_path / "optane_ds"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )
    env = {
        "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
        "VLLM_BITLOOM_OPTANE_PATH": str(optane_dir),
        "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": "0.0000001",  # ~107 B < 264 B table -> Tier-1 Optane
    }
    assert (
        maybe_create_deepseek_engram_backend(
            table_id="disabled",
            num_rows=8,
            dim=32,
            block_size=32,
            vocab_start_idx=0,
            head_start=0,
            part_n_hash_cols=2,
            env={"VLLM_BITLOOM_ENGRAM_TIER": "off"},
        )
        is None
    )

    # C4: Two DeepSeek layers with identical head_start=0, row_start=0 get distinct files!
    owner_l1 = types.SimpleNamespace(
        prefix="model.layers.1.engram",
        head_start=0,
        part_num_embeddings=8,
        dim=32,
        block_size=32,
        vocab_start_idx=0,
        part_n_hash_cols=3,
    )
    owner_l15 = types.SimpleNamespace(
        prefix="model.layers.15.engram",
        head_start=0,
        part_num_embeddings=8,
        dim=32,
        block_size=32,
        vocab_start_idx=0,
        part_n_hash_cols=3,
    )
    b1 = try_attach_deepseek_engram_backend(
        owner_l1, 0, env=env, is_dummy=True, sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    b2 = try_attach_deepseek_engram_backend(
        owner_l15, 0, env=env, is_dummy=False, sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert b1 is not None and b2 is not None
    try:
        assert b1.table_id != b2.table_id
        assert b1.store._optane_table is not None and b2.store._optane_table is not None
        assert b1.store._optane_table.file_path != b2.store._optane_table.file_path

        # C3: dummy init populates weight_scale_inv=127 and FP8 weight=1.0 (0x38)
        dummy_rows = b1.store.fetch_rows([0, 7])
        assert np.all(dummy_rows["weight_scale_inv"] == 127)
        assert np.all(dummy_rows["weight"] == 0x38)

        # Populate b2: FP8 (0x38=1.0, 0x40=2.0) and UE8M0 scales (0->0.0f, 127->1.0f, 128->2.0f)
        w_mat = np.full((8, 32), 0x38, dtype=np.uint8)
        w_mat[2] = 0x40  # 2.0 in FP8 E4M3FN
        s_mat = np.full((8, 1), 127, dtype=np.uint8)
        s_mat[0] = 0  # m4: UE8M0 scale == 0 MUST decode to exact 0.0f!
        s_mat[1] = 127  # 1.0f
        s_mat[2] = 128  # 2.0f -> 2.0 * 2.0 = 4.0f
        b2.store.write_rows("weight", 0, w_mat)
        b2.store.write_rows("weight_scale_inv", 0, s_mat)
        b2.store.finalize_writes()

        # indices has only 2 columns while part_n_hash_cols=3 (tests trailing column zeroing!)
        indices = fake_torch.from_numpy(np.array([[0, 1], [2, -1]], dtype=np.int64))

        # 1) BF16/float32 dequantized lookup + trailing column zeroing + exact UE8M0 scale==0
        out_f32 = fake_torch.from_numpy(np.full((2, 3, 32), 99.0, dtype=np.float32))
        b2.lookup(indices, out_f32)
        arr = out_f32.numpy()
        assert np.all(arr[0, 0] == 0.0)  # scale_inv == 0 -> exact 0.0f (m4)
        assert np.all(arr[0, 1] == 1.0)  # 1.0 * 1.0
        assert np.all(arr[1, 0] == 4.0)  # 2.0 * 2.0
        assert np.all(arr[1, 1] == 0.0)  # invalid id (-1) masked to 0.0
        assert np.all(arr[:, 2, :] == 0.0)  # C3: local_ids.shape[1] < out.shape[1] zeroed!

        # 2) C3: PACKED uint8 layout for EngramBatch: [T, part_n_hash_cols, dim + dim // 32]
        out_u8 = fake_torch.from_numpy(np.full((2, 3, 33), 0xEE, dtype=np.uint8))
        b2.lookup(indices, out_u8)
        packed = out_u8.numpy()
        assert np.all(packed[0, 1, :32] == 0x38)
        assert packed[0, 1, 32] == 127
        assert np.all(packed[1, 0, :32] == 0x40)
        assert packed[1, 0, 32] == 128
        assert np.all(packed[1, 1, :] == 0)  # invalid id masked to 0
        assert np.all(packed[:, 2, :] == 0)  # trailing padded head column zeroed!
    finally:
        b1.close()
        b2.close()


def test_c5_m3_slot_pool_layer_budget_bitmap_guard_and_eviction_accounting(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_c5"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )

    # 1) C5: bitmap_bf16 MUST be disabled for FP8 / NVFP4 planes!
    with TieredEngramStore.for_deepseek_engram(
        table_id="ds_no_bitmap_bf16",
        num_rows=32,
        dim=64,
        block_size=32,
        ram_budget_bytes=4096,
        num_engram_layers=2,
        optane_dir=optane_dir,
        use_bitmap_bf16=True,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as ds_store:
        assert ds_store.bitmap_bf16_plane is None
        assert ds_store.ram_budget_bytes == 2048  # split across 2 Engram layers
        assert "weight" in ds_store._slot_pools
        assert isinstance(ds_store._slot_pools["weight"], np.ndarray)
        assert ds_store._slot_pools["weight"].shape == (ds_store._hot_cache.capacity, 64)

    # 2) m3: compress_bf16_row accepts non-contiguous slices & eviction decrements byte counters!
    rng = np.random.default_rng(11)
    bf16_mat = (
        (rng.integers(0, 2, size=(20, 64), dtype=np.uint16) << 15)
        | (rng.choice([123, 124, 125], size=(20, 64)).astype(np.uint16) << 7)
        | rng.integers(0, 128, size=(20, 64), dtype=np.uint16)
    )
    non_contig = bf16_mat[:, ::2]  # strided non-contiguous view
    assert not non_contig.flags["C_CONTIGUOUS"]
    comp = compress_bf16_row(non_contig[0])
    assert np.array_equal(
        decompress_bf16_row(comp), np.ascontiguousarray(non_contig[0]).view(np.uint8)
    )

    # Small hot cache (capacity ~4 rows) -> evictions MUST keep uncompressed_cache_bytes bounded!
    bf16_u8 = np.ascontiguousarray(bf16_mat).view(np.uint8)
    with TieredEngramStore(
        table_id="bf16_evict_bytes",
        num_rows=20,
        planes=[PlaneSpec("weight", 128, "bfloat16")],
        ram_budget_bytes=4 * (128 + DEFAULT_HOT_SLOT_METADATA_BYTES),
        optane_dir=optane_dir,
        use_bitmap_bf16=True,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as store:
        store.write_rows("weight", 0, bf16_u8)
        store.finalize_writes()
        cap = store._hot_cache.capacity
        assert cap >= 4
        # Stream all 20 rows one by one to trigger many evictions
        for r in range(20):
            got = store.fetch_rows([r])["weight"]
            assert np.array_equal(got[0], bf16_u8[r])
        st = store.stats()
        assert st.hot_cache.evictions > 0
        # Live uncompressed_cache_bytes must equal current cached rows * row_bytes (NOT 20 * 128!)
        assert st.uncompressed_cache_bytes == st.hot_cache.size * 128
        assert st.compressed_cache_bytes < st.uncompressed_cache_bytes


def test_m1_storage_guardrail_symlinks_partitions_tlc_and_recursive_slaves(tmp_path: Path) -> None:
    # 1) _STD_PART_RE preserves md0/zram0/dm-0/pmem0 while stripping sda1/vda2/xvda1
    assert _base_block_device_name("/dev/md0", dev_realpath=lambda p: p) == "md0"
    assert _base_block_device_name("/dev/md0p1", dev_realpath=lambda p: p) == "md0"
    assert _base_block_device_name("/dev/zram0", dev_realpath=lambda p: p) == "zram0"
    assert _base_block_device_name("/dev/dm-0", dev_realpath=lambda p: p) == "dm-0"
    assert _base_block_device_name("/dev/pmem0", dev_realpath=lambda p: p) == "pmem0"
    assert _base_block_device_name("/dev/sda1", dev_realpath=lambda p: p) == "sda"
    assert _base_block_device_name("/dev/vda2", dev_realpath=lambda p: p) == "vda"
    assert _base_block_device_name("/dev/xvda1", dev_realpath=lambda p: p) == "xvda"

    # 2) Consumer TLC SSDs with 800P/900P substrings MUST NOT match Optane
    assert not _is_optane_model("Lexar SSD NM800PRO 2TB")
    assert not _is_optane_model("HP SSD FX900PRO 2TB")
    assert not _is_optane_model("INTEL NM800PRO")
    assert not _is_optane_model("Generic 905P NVMe")
    assert _is_optane_model("INTEL 905P SERIES")
    assert _is_optane_model("INTEL SSDPED1D480GA 900P")
    assert _is_optane_model("INTEL SSDPEK1W120GA 800P")

    # 3) Symlink bypass prevention, /dev/mapper realpath, recursive slaves & partial-model check
    optane_mp = tmp_path / "optane_real"
    nand_mp = tmp_path / "nand_real"
    mapper_mp = tmp_path / "mapper_vol"
    mixed_mp = tmp_path / "mixed_raid"
    tlc_mp = tmp_path / "tlc_nm800pro"
    optane_mp.mkdir()
    nand_mp.mkdir()
    bypass_link = optane_mp / "sneaky_link"
    bypass_link.symlink_to(nand_mp)

    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[
            ("/dev/nvme0n1", str(optane_mp), "ext4", "rw"),
            ("/dev/nvme1n1", str(nand_mp), "ext4", "rw"),
            ("/dev/mapper/vg_optane-lv0", str(mapper_mp), "xfs", "rw"),
            ("/dev/dm-2", str(mixed_mp), "xfs", "rw"),
            ("/dev/nvme3n1", str(tlc_mp), "ext4", "rw"),
        ],
        block_devices={
            "nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"},
            "nvme1n1": {"model": "SKHynix_HFS001TD9TNI", "rotational": "0"},
            "nvme2n1": {"rotational": "0"},  # missing model!
            "nvme3n1": {"model": "Lexar SSD NM800PRO 2TB", "rotational": "0"},
            # Multi-hop dm-1 -> md0 -> nvme0n1p1 (pure Optane)
            "dm-1": {"slaves": "md0"},
            "md0": {"slaves": "nvme0n1p1"},
            # Mixed dm-2 -> nvme0n1 + nvme2n1 (one Optane, one missing model -> MUST NOT pass!)
            "dm-2": {"slaves": "nvme0n1,nvme2n1"},
        },
    )

    # Symlink inside optane mount pointing to NAND mount is caught via realpath!
    link_cls = classify_storage_path(
        bypass_link / "table", sys_block_root=sys_block, proc_mounts=proc_mounts
    )
    assert link_cls.media_class is StorageMediaClass.NAND_SSD

    # /dev/mapper/* symlink -> /dev/dm-1 -> md0 -> nvme0n1 (recursive slaves -> OPTANE_NVM)
    mapper_cls = classify_storage_path(
        mapper_mp,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
        dev_realpath=lambda p: "/dev/dm-1" if p == "/dev/mapper/vg_optane-lv0" else p,
    )
    assert mapper_cls.media_class is StorageMediaClass.OPTANE_NVM
    assert mapper_cls.block_device == "dm-1"

    # Mixed/incomplete slaves (len(models) < len(candidates)) MUST fail closed (NAND_SSD)
    mixed_cls = classify_storage_path(mixed_mp, sys_block_root=sys_block, proc_mounts=proc_mounts)
    assert mixed_cls.media_class is StorageMediaClass.NAND_SSD

    # Consumer NM800PRO rejected as NAND_SSD
    tlc_cls = classify_storage_path(tlc_mp, sys_block_root=sys_block, proc_mounts=proc_mounts)
    assert tlc_cls.media_class is StorageMediaClass.NAND_SSD


def test_m2_disabled_env_and_sort_threshold_edge_cases() -> None:
    for off_val in ("0", "false", "off", "none", "OFF", "False"):
        assert not is_engram_tier_enabled(
            {
                "VLLM_BITLOOM_ENGRAM_TIER": off_val,
                "VLLM_BITLOOM_OPTANE_PATH": "/mnt/optane",  # sanitize: allow
            }
        )
    # VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD=off/false/none returns (None, None) without crashing
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "off"}) == (
        None,
        None,
    )
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "false"}) == (
        None,
        None,
    )
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "none"}) == (
        None,
        None,
    )
    # =0 has explicit semantics: always sort (0 rows), inline disabled (None)
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "0"}) == (0, None)
    assert parse_sort_threshold_override({"VLLM_BITLOOM_ENGRAM_SORT_THRESHOLD": "0,0"}) == (0, 0)


def test_c4_m4_m7_kv_pool_flock_engine_id_concurrent_io_pinning_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    optane_kv_dir = tmp_path / "optane_kv_m4"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_kv_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )

    # 1) C4: flock prevents second pool from clobbering same file
    p1 = OptaneKVSlotPool(
        optane_kv_dir,
        block_size_bytes=4096,
        num_slots=2,
        pool_filename="shared.bin",
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        with pytest.raises(RuntimeError, match="exclusively locked"):
            OptaneKVSlotPool(
                optane_kv_dir,
                block_size_bytes=4096,
                num_slots=2,
                pool_filename="shared.bin",
                sys_block_root=sys_block,
                proc_mounts=proc_mounts,
            )
    finally:
        p1.close()

    # After close(), flock is released so reopening succeeds
    p2 = OptaneKVSlotPool(
        optane_kv_dir,
        block_size_bytes=4096,
        num_slots=2,
        pool_filename="shared.bin",
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        # 2) M4: Lock-free concurrent pread/pwrite & pinned slot protection against LRU eviction
        b0 = bytes([0xA1]) * 4096
        b1 = bytes([0xB2]) * 4096
        b2 = bytes([0xC3]) * 4096
        p2.store_block(b"k0", b0)
        p2.store_block(b"k1", b1)  # k0 is now LRU!

        read_entered = threading.Event()
        release_read = threading.Event()
        real_pread = os.pread

        def _gated_pread(fd: int, n: int, offset: int) -> bytes:
            read_entered.set()
            assert release_read.wait(timeout=5.0)
            return real_pread(fd, n, offset)

        monkeypatch.setattr(os, "pread", _gated_pread)

        read_result: list[bytes | memoryview | None] = []
        t_read = threading.Thread(target=lambda: read_result.append(p2.load_block(b"k0")))
        t_read.start()
        assert read_entered.wait(timeout=5.0)

        # While k0 is mid-pread (outside lock & pinned!), store k2 MUST NOT block on k0's I/O
        # AND MUST evict unpinned k1 rather than pinned k0!
        p2.store_block(b"k2", b2)
        assert not p2.contains(b"k1")
        assert p2.contains(b"k0")
        assert p2.contains(b"k2")

        release_read.set()
        t_read.join(timeout=5.0)
        assert read_result == [b0]
    finally:
        monkeypatch.undo()
        p2.close()

    # 3) C4 + M4 + M7: engine_id filename isolation, Counter _storing_keys, memoryview.release()
    spec_a = types.SimpleNamespace(config=types.SimpleNamespace(engine_id="eng-dp0"))
    spec_b = types.SimpleNamespace(config=types.SimpleNamespace(engine_id="eng-dp1"))
    buf_a = np.zeros((4, 4096), dtype=np.uint8)
    buf_b = np.zeros((4, 4096), dtype=np.uint8)
    mgr_a = OptaneSecondaryTierManager(
        offloading_spec=spec_a,
        primary_kv_view=memoryview(buf_a),
        root_dir=optane_kv_dir,
        num_slots=2,
        n_io_workers=2,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    mgr_b = OptaneSecondaryTierManager(
        offloading_spec=spec_b,
        primary_kv_view=memoryview(buf_b),
        root_dir=optane_kv_dir,
        num_slots=2,
        n_io_workers=2,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        assert mgr_a.pool.pool_file.name == "bitloom_kv_slots_eng-dp0.bin"
        assert mgr_b.pool.pool_file.name == "bitloom_kv_slots_eng-dp1.bin"
        flat_view = mgr_a._flat_primary
        assert flat_view is not None
    finally:
        mgr_a.shutdown()
        mgr_b.shutdown()
    # M4: shutdown() explicitly released _flat_primary memoryview
    assert mgr_a._flat_primary is None
    with pytest.raises(ValueError):
        _ = len(flat_view)

    # 4) M4: Overlapping submit_store jobs on same key keep RETRY via Counter until BOTH finish
    buf_ov = np.zeros((4, 4096), dtype=np.uint8)
    buf_ov[0] = 0x5A
    mgr_ov = OptaneSecondaryTierManager(
        offloading_spec=None,
        primary_kv_view=memoryview(buf_ov),
        root_dir=optane_kv_dir,
        pool_filename="overlap.bin",
        num_slots=2,
        n_io_workers=2,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    try:
        gate_write = threading.Event()
        release_write = threading.Event()
        real_pwrite = os.pwrite

        def _slow_pwrite(fd: int, data: Any, offset: int) -> int:
            gate_write.set()
            assert release_write.wait(timeout=5.0)
            return real_pwrite(fd, data, offset)

        monkeypatch.setattr(os, "pwrite", _slow_pwrite)
        dup_key = b"overlap_key"
        mgr_ov.submit_store(
            TransferJob(
                job_id=10,
                keys=[dup_key],
                chunk_ids=np.array([0]),
                is_promotion=False,
                req_context=None,
            )
        )
        assert gate_write.wait(timeout=5.0)
        # Second overlapping store for same key increments Counter to 2
        mgr_ov.submit_store(
            TransferJob(
                job_id=11,
                keys=[dup_key],
                chunk_ids=np.array([0]),
                is_promotion=False,
                req_context=None,
            )
        )
        assert mgr_ov.lookup(dup_key) == LookupResult.RETRY
        release_write.set()
        mgr_ov.drain_jobs()
        assert mgr_ov.lookup(dup_key) == LookupResult.HIT
        assert len(list(mgr_ov.get_finished_jobs())) == 2
    finally:
        monkeypatch.undo()
        mgr_ov.shutdown()

    # 5) M7: OptaneSecondaryTierManager.__init__ closes pool if memoryview/executor init fails
    with pytest.raises(TypeError):
        OptaneSecondaryTierManager(
            offloading_spec=None,
            primary_kv_view=types.SimpleNamespace(strides=(4096,)),  # type: ignore[arg-type]
            root_dir=optane_kv_dir,
            pool_filename="init_fail_release.bin",
            num_slots=2,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )
    # Pool lock MUST have been released on __init__ failure so reopening succeeds immediately!
    reopened_pool = OptaneKVSlotPool(
        optane_kv_dir,
        block_size_bytes=4096,
        num_slots=2,
        pool_filename="init_fail_release.bin",
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    )
    reopened_pool.close()

    # 6) M7: OptaneMappedTable(create=False) closes fd if mmap fails (no leak)
    bad_file = optane_kv_dir / "tiny_corrupt.engram.bin"
    bad_file.write_bytes(b"short")
    closed_fds: list[int] = []
    real_close = os.close

    def _track_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "close", _track_close)
    with pytest.raises((OSError, ValueError)):
        OptaneMappedTable(
            optane_kv_dir,
            table_id="tiny_corrupt",
            num_rows=1024,
            planes=[PlaneSpec("weight", 64)],
            create=False,
            sys_block_root=sys_block,
            proc_mounts=proc_mounts,
        )
    assert len(closed_fds) == 1


def test_m5_m6_host_budget_max_share_cap_and_hybrid_block_alignment() -> None:
    # M5: Huge Engram table must NOT breach engram_max_share or starve kv_l2_cpu_bytes!
    b = compute_host_memory_budget(
        total_ram_bytes=64 * GIB,
        available_ram_bytes=50 * GIB,
        engram_table_bytes=400 * GIB,  # 20% floor (80 GiB) >> usable (~40.4 GiB)!
        kv_l2_requested_bytes=20 * GIB,
        engram_hot_min_ratio=0.20,
        engram_max_share=0.65,
    )
    assert b.kv_l2_cpu_bytes >= int(b.usable_host_ram_bytes * 0.35)
    assert b.engram_ram_bytes <= int(b.usable_host_ram_bytes * 0.65) + 1
    assert b.total_allocated_bytes <= b.usable_host_ram_bytes
    assert not b.oom_risk

    # M5: Tiny usable >= 2 clamps both sides to >= 1
    b_tiny = compute_host_memory_budget(
        total_ram_bytes=100,
        available_ram_bytes=100,
        engram_table_bytes=50,
        kv_l2_requested_bytes=50,
        reserve_ratio=0.0,
        min_reserve_bytes=98,
        engram_max_share=1.0,
    )
    assert b_tiny.usable_host_ram_bytes == 2
    assert b_tiny.engram_ram_bytes == 1
    assert b_tiny.kv_l2_cpu_bytes == 1

    # M6: Non-block-aligned max_model_len still produces interval % block_size == 0
    for max_len in (1000, 1500, 3000, 131000):
        rec = recommend_hybrid_cache_policy(
            num_full_layers=5,
            num_swa_layers=25,
            sliding_window=1024,
            max_model_len=max_len,
            block_size=64,
            gpu_kv_blocks=512,  # triggers 2x stride widening
        )
        assert rec.prefix_cache_retention_interval is not None
        assert rec.prefix_cache_retention_interval % 64 == 0
        assert rec.prefix_cache_retention_interval <= max_len
        assert "evict_swa_first" not in rec.suggested_vllm_kv_flags
        assert "SWA/Mamba" in rec.rationale


def test_m7_prefetch_handle_cleared_on_exception(tmp_path: Path) -> None:
    optane_dir = tmp_path / "optane_m7"
    sys_block, proc_mounts = _make_mock_storage_env(
        tmp_path,
        mounts=[("/dev/nvme0n1", str(optane_dir), "ext4", "rw")],
        block_devices={"nvme0n1": {"model": "INTEL SSDPE21K375GA", "rotational": "0"}},
    )
    with TieredEngramStore(
        table_id="m7_err",
        num_rows=8,
        planes=[PlaneSpec("weight", 16)],
        ram_budget_bytes=32,
        optane_dir=optane_dir,
        sys_block_root=sys_block,
        proc_mounts=proc_mounts,
    ) as store:
        store.finalize_writes()
        store.start_prefetch([999])  # out of bounds -> raises IndexError inside future
        with pytest.raises(IndexError):
            store.finalize_prefetch()
        # _latest_handle must be cleared in finally!
        assert store._latest_handle is None
        with pytest.raises(RuntimeError, match="without an active start_prefetch"):
            store.finalize_prefetch()
