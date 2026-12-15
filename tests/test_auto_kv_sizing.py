"""Pure-CPU unit tests for BitLoom Auto-KV sizing formulas and per-GPU startup lock."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from bitloom_vllm.auto_kv import (
    AUTO_KV_PROMPT_LOGPROB_CHUNK_SIZE,
    DEFAULT_AUTO_KV_MARGIN_MIB,
    DEFAULT_PROMPT_LOGPROB_CHUNK_SIZE,
    MIN_AUTO_KV_MARGIN_MIB,
    AutoKVConfig,
    GpuStartupLock,
    compute_auto_kv_available_bytes,
    compute_auto_kv_torch_limit,
    compute_fit_kv_blocks,
    compute_fit_kv_blocks_from_vllm,
    compute_fit_kv_blocks_uniform,
    is_auto_kv_enabled,
    parse_auto_kv_config,
    resolve_prompt_logprob_chunk_size,
)

MIB = 1 << 20
GIB = 1 << 30


@pytest.mark.parametrize("raw", [None, "", "0", "false", "FALSE", "off", "none", "  "])
def test_auto_kv_disabled_preserves_native_defaults(raw: str | None) -> None:
    env = {} if raw is None else {"VLLM_BITLOOM_AUTO_KV": raw}
    assert not is_auto_kv_enabled(env)
    assert parse_auto_kv_config(env) is None
    assert resolve_prompt_logprob_chunk_size(env) == DEFAULT_PROMPT_LOGPROB_CHUNK_SIZE


@pytest.mark.parametrize("raw", ["fill", "FILL", "1", "true", " True "])
def test_parse_fill_mode_and_default_chunk_size(raw: str) -> None:
    env = {"VLLM_BITLOOM_AUTO_KV": raw}
    cfg = parse_auto_kv_config(env)
    assert cfg == AutoKVConfig(
        mode="fill",
        share_num=1,
        share_den=1,
        margin_bytes=DEFAULT_AUTO_KV_MARGIN_MIB * MIB,
        reserve_bytes=0,
    )
    assert cfg.mode_tag == "fill"
    assert resolve_prompt_logprob_chunk_size(env) == AUTO_KV_PROMPT_LOGPROB_CHUNK_SIZE


def test_prompt_logprob_chunk_size_override_and_validation() -> None:
    assert (
        resolve_prompt_logprob_chunk_size(
            {
                "VLLM_BITLOOM_AUTO_KV": "fill",
                "VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE": "256",
            }
        )
        == 256
    )
    assert (
        resolve_prompt_logprob_chunk_size({"VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE": "512"}) == 512
    )
    with pytest.raises(ValueError, match="> 0"):
        resolve_prompt_logprob_chunk_size({"VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE": "0"})
    with pytest.raises(ValueError, match="Invalid"):
        resolve_prompt_logprob_chunk_size({"VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE": "abc"})


def test_parse_fit_and_share_modes_and_validation() -> None:
    fit_cfg = parse_auto_kv_config({"VLLM_BITLOOM_AUTO_KV": "fit"})
    assert fit_cfg is not None
    assert fit_cfg.mode == "fit"
    assert fit_cfg.mode_tag == "fit"

    share_cfg = parse_auto_kv_config(
        {
            "VLLM_BITLOOM_AUTO_KV": "share:2/3",
            "VLLM_BITLOOM_AUTO_KV_MARGIN_MIB": "256",
            "VLLM_BITLOOM_AUTO_KV_RESERVE_MIB": "1024",
        }
    )
    assert share_cfg == AutoKVConfig(
        mode="share",
        share_num=2,
        share_den=3,
        margin_bytes=256 * MIB,
        reserve_bytes=1024 * MIB,
    )
    assert share_cfg.mode_tag == "share:2/3"

    for bad in ("auto", "share:", "share:1", "share:0/2", "share:3/2", "share:1/0", "share:a/b"):
        with pytest.raises(ValueError):
            parse_auto_kv_config({"VLLM_BITLOOM_AUTO_KV": bad})


def test_margin_lower_bound_and_reserve_validation() -> None:
    # Exact lower bound passes
    cfg = parse_auto_kv_config(
        {
            "VLLM_BITLOOM_AUTO_KV": "fill",
            "VLLM_BITLOOM_AUTO_KV_MARGIN_MIB": str(MIN_AUTO_KV_MARGIN_MIB),
            "VLLM_BITLOOM_AUTO_KV_RESERVE_MIB": "0",
        }
    )
    assert cfg is not None
    assert cfg.margin_bytes == MIN_AUTO_KV_MARGIN_MIB * MIB
    assert cfg.reserve_bytes == 0

    for bad_margin in ("0", "64", "127.9", "-32", "nan", "inf", "abc"):
        with pytest.raises(ValueError):
            parse_auto_kv_config(
                {"VLLM_BITLOOM_AUTO_KV": "fill", "VLLM_BITLOOM_AUTO_KV_MARGIN_MIB": bad_margin}
            )

    for bad_reserve in ("-1", "-0.5", "nan", "inf", "xyz"):
        with pytest.raises(ValueError):
            parse_auto_kv_config(
                {"VLLM_BITLOOM_AUTO_KV": "fill", "VLLM_BITLOOM_AUTO_KV_RESERVE_MIB": bad_reserve}
            )


def test_fill_mode_sizing_and_zero_clamp() -> None:
    cfg = AutoKVConfig(mode="fill", margin_bytes=512 * MIB, reserve_bytes=0)
    # Realistic 32 GiB GPU after warmup: 9.18 GiB free, 0.01 GiB committed, 0.45 GiB peak
    avail = compute_auto_kv_available_bytes(
        free_memory=int(9.18 * GIB),
        committed_bytes=int(0.01 * GIB),
        transient_peak_bytes=int(0.40 * GIB),
        torch_reserve_growth_bytes=int(0.45 * GIB),
        config=cfg,
    )
    expected = int(9.18 * GIB) + int(0.01 * GIB) - int(0.45 * GIB) - 512 * MIB
    assert avail == expected
    assert avail > 8.2 * GIB

    # Non-negative clamping when headroom < peak + margin + reserve
    clamped = compute_auto_kv_available_bytes(
        free_memory=300 * MIB,
        committed_bytes=16 * MIB,
        transient_peak_bytes=200 * MIB,
        torch_reserve_growth_bytes=400 * MIB,
        config=cfg,
    )
    assert clamped == 0


def test_reserve_and_share_sizing_for_coexistence() -> None:
    # 16 GiB free, 0.5 GiB peak, 0.5 GiB margin, 3 GiB explicit reserve -> 12 GiB pool
    cfg_half = AutoKVConfig(
        mode="share",
        share_num=1,
        share_den=2,
        margin_bytes=512 * MIB,
        reserve_bytes=3 * GIB,
    )
    avail_half = compute_auto_kv_available_bytes(
        free_memory=16 * GIB,
        committed_bytes=0,
        transient_peak_bytes=512 * MIB,
        torch_reserve_growth_bytes=256 * MIB,
        config=cfg_half,
    )
    assert avail_half == 6 * GIB

    # share:1/1 matches fill identically
    cfg_all_share = AutoKVConfig(mode="share", share_num=1, share_den=1, margin_bytes=512 * MIB)
    cfg_fill = AutoKVConfig(mode="fill", margin_bytes=512 * MIB)
    kwargs = dict(
        free_memory=10 * GIB,
        committed_bytes=16 * MIB,
        transient_peak_bytes=384 * MIB,
        torch_reserve_growth_bytes=512 * MIB,
    )
    assert compute_auto_kv_available_bytes(**kwargs, config=cfg_all_share) == (
        compute_auto_kv_available_bytes(**kwargs, config=cfg_fill)
    )


def test_fit_mode_uniform_and_hybrid_groups() -> None:
    # TTS service: max_num_seqs=4, max_model_len=2048, block_size=16 -> 4*128 + 1 = 513 blocks
    assert compute_fit_kv_blocks_uniform(max_num_seqs=4, max_model_len=2048, block_size=16) == 513
    # Non-divisible length rounds up: ceil(1000/64) = 16 -> 2*16 + 1 = 33
    assert compute_fit_kv_blocks_uniform(max_num_seqs=2, max_model_len=1000, block_size=64) == 33
    assert (
        compute_fit_kv_blocks(max_num_seqs=3, blocks_per_request=10, include_null_block=False) == 30
    )

    # Hybrid model matching 5 sliding groups (95 blocks each) + 1 full group (1024 blocks)
    # plus a host_resident group that must be ignored.
    @dataclass
    class _UniformSpec:
        pages: int

        def max_memory_usage_pages(self, _cfg: object) -> int:
            return self.pages

    @dataclass
    class _ByteSpec:
        total_bytes: int
        page_size_bytes: int

        def max_memory_usage_bytes(self, _cfg: object) -> int:
            return self.total_bytes

    vllm_cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=2))
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(host_resident=False, kv_cache_spec=_UniformSpec(pages=95))
            for _ in range(5)
        ]
        + [
            SimpleNamespace(
                host_resident=False,
                kv_cache_spec=_ByteSpec(total_bytes=1024 * 65536, page_size_bytes=65536),
            ),
            SimpleNamespace(host_resident=True, kv_cache_spec=_UniformSpec(pages=9999)),
        ]
    )
    # Per request: 5 * 95 + 1024 = 1499 blocks; 2 seqs + 1 null = 2999 blocks
    assert compute_fit_kv_blocks_from_vllm(vllm_cfg, kv_cfg) == 2 * 1499 + 1

    with pytest.raises(ValueError):
        compute_fit_kv_blocks(max_num_seqs=0, blocks_per_request=10)
    with pytest.raises(ValueError):
        compute_fit_kv_blocks_uniform(max_num_seqs=1, max_model_len=128, block_size=0)


def test_torch_memory_limit_guardrail_for_fill_and_fit() -> None:
    cfg_fill = AutoKVConfig(mode="fill", margin_bytes=512 * MIB, reserve_bytes=0)
    # After fill commit: 9.18 GiB free -> commit 8.23 GiB -> 0.95 GiB left
    # peak = 0.45 GiB, margin = 0.50 GiB -> non_torch = 0.25 GiB, torch_margin = 0.25 GiB
    # torch_headroom = 0.45 + 0.25 = 0.70 GiB
    limit_fill = compute_auto_kv_torch_limit(
        memory_reserved=21 * GIB,
        free_memory=int(9.18 * GIB),
        kv_growth_bytes=int(8.23 * GIB),
        mm_ipc_reserved_bytes=0,
        transient_peak_bytes=int(0.40 * GIB),
        torch_reserve_growth_bytes=int(0.45 * GIB),
        config=cfg_fill,
    )
    assert limit_fill == 21 * GIB + int(0.45 * GIB) + 256 * MIB

    # In fit mode with 20 GiB left for sibling service, torch MUST stay capped
    # at peak + torch_margin.
    cfg_fit = AutoKVConfig(mode="fit", margin_bytes=512 * MIB, reserve_bytes=0)
    limit_fit = compute_auto_kv_torch_limit(
        memory_reserved=4 * GIB,
        free_memory=24 * GIB,
        kv_growth_bytes=1 * GIB,
        mm_ipc_reserved_bytes=0,
        transient_peak_bytes=256 * MIB,
        torch_reserve_growth_bytes=384 * MIB,
        config=cfg_fit,
    )
    assert limit_fit == 4 * GIB + 384 * MIB + 256 * MIB

    # Clamps cleanly to memory_reserved when physical_left < 0
    limit_tight = compute_auto_kv_torch_limit(
        memory_reserved=10 * GIB,
        free_memory=100 * MIB,
        kv_growth_bytes=100 * MIB,
        mm_ipc_reserved_bytes=0,
        transient_peak_bytes=256 * MIB,
        torch_reserve_growth_bytes=256 * MIB,
        config=cfg_fill,
    )
    assert limit_tight == 10 * GIB


def test_gpu_startup_lock_serialization_and_exception_release(tmp_path: Path) -> None:
    lock_dir = str(tmp_path)
    gpu_id = "test-gpu-uuid-0"

    # Exception inside context manager releases lock immediately
    with pytest.raises(RuntimeError, match="boom"):
        with GpuStartupLock(gpu_id, lock_dir=lock_dir) as lock:
            assert lock.is_locked
            assert Path(lock.path).name == "bitloom-gpu-test-gpu-uuid-0.lock"
            raise RuntimeError("boom")
    assert not lock.is_locked

    # Idempotent acquire/release and fallback naming for non-CUDA mock device
    fallback_lock = GpuStartupLock.for_device(SimpleNamespace(index=3), lock_dir=lock_dir)
    assert Path(fallback_lock.path).name == "bitloom-gpu-idx3.lock"
    fallback_lock.acquire()
    fallback_lock.acquire()
    fallback_lock.release()
    fallback_lock.release()

    # True cross-process serialization: two child processes contend on the same GPU lock.
    worker_code = "\n".join(
        [
            "import json, sys, time",
            "from bitloom_vllm.auto_kv import GpuStartupLock",
            "gpu_id, lock_dir, hold_s = sys.argv[1], sys.argv[2], float(sys.argv[3])",
            "with GpuStartupLock(gpu_id, lock_dir=lock_dir):",
            "    t0 = time.monotonic()",
            "    time.sleep(hold_s)",
            "    t1 = time.monotonic()",
            "print(json.dumps([t0, t1]))",
        ]
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, gpu_id, lock_dir, "0.18"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, gpu_id, lock_dir, "0.18"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=10)
    out2, err2 = p2.communicate(timeout=10)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2

    a0, a1 = json.loads(out1.strip())
    b0, b1 = json.loads(out2.strip())
    # Intervals [a0, a1] and [b0, b1] must not overlap (strict serialization).
    first_end, second_start = (a1, b0) if a0 <= b0 else (b1, a0)
    assert second_start >= first_end - 0.005, (
        f"Lock intervals overlapped: [{a0:.4f}, {a1:.4f}] vs [{b0:.4f}, {b1:.4f}]"
    )
    assert (time.monotonic() > 0) and (a1 - a0 >= 0.15) and (b1 - b0 >= 0.15)

    # Pre-existing read-only lock file (simulates cross-UID sticky /tmp)
    ro_lock = GpuStartupLock("GPU-readonly-test", lock_dir=lock_dir)
    ro_path = Path(ro_lock.path)
    ro_path.write_text("", encoding="utf-8")
    ro_path.chmod(0o444)
    try:
        with ro_lock:
            assert ro_lock.is_locked
        assert not ro_lock.is_locked
    finally:
        ro_path.chmod(0o644)
