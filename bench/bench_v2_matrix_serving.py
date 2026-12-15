#!/usr/bin/env python3
"""Unified 3-model x 3-format online serving benchmark for BitLoom Format v2.

Supports `{gemma4-26b, qwen4-35b, qwen35-4b} x {bf16, nvfp4, bitloom-v2}` across
`{sm120-1x32gb, sm86-2x20gb}` with strict experimental hygiene:
  - Deterministic BF16 OOM pre-check (`gpu_resident_gib` vs target VRAM) + short-timeout
    no-offload `vllm serve` OOM probe (never sets `--cpu-offload-gb`).
  - Format v2 (`format_version == "0.2"`) pre-launch checkpoint + draft-head guard and
    startup-log execution-mode verification (`--require-format-v2`).
  - Anti-APC pollution guard: unique UUID prefix per throughput request + Prometheus
    `/metrics` delta assertion `prefix_cache_hits == 0` + exact `spec_alpha_pct`.
  - Complete workload coverage: `B=1 Code`, `B=1 Prose`, `B=4`, `B=8`, 8-item deterministic
    VQA (`bench_gemma4_vqa_regression.py`, all 3 models), 8-item business + 16K NIAH, and
    13-item Gemma 4 Thinking+Tools (total 29/29 for Gemma 4, 16/16 for Qwen4 / Qwen3.5).
  - Supports `--attach-url http://host:port` to benchmark an already-running server directly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bench.bench_gemma4_mtp2_showdown import (  # noqa: E402
    _chat_post,
    _chat_stream_timed,
    _http_get_text,
    _parse_startup_log,
    _query_gpu_vram_mib,
    _run_business_accuracy_8_tasks,
    _run_thinking_tools_13_checks,
)
from bench.bench_gemma4_vqa_regression import run_vqa_suite_against_server  # noqa: E402
from bench.bench_v2_matrix_accuracy import (  # noqa: E402
    FORMAT_TO_CHART_ID,
    MODEL_SPECS,
    FormatVersionGuardError,
    compute_checkpoint_provenance,
    compute_physical_ledger,
    validate_bitloom_v2_checkpoint,
    validate_bitloom_v3_checkpoint,
)

DEVICE_PROFILES: dict[str, dict[str, Any]] = {
    "sm120-1x32gb": {
        "chart_profile_id": "sm120_1x32gb",
        "num_gpus": 1,
        "vram_per_gpu_gib": 32.0,
        "total_vram_gib": 32.0,
        "label_en": "1× SM120 (32 GB)",
        "label_zh": "单卡 SM120 (32 GB)",
    },
    "sm86-2x20gb": {
        "chart_profile_id": "sm86_2x20gb",
        "num_gpus": 2,
        "vram_per_gpu_gib": 20.0,
        "total_vram_gib": 40.0,
        "label_en": "2× SM86 (2×20 GB)",
        "label_zh": "双卡 SM86 (2×20 GB)",
    },
    "sm80-1x40gb": {
        "chart_profile_id": "sm80_1x40gb",
        "num_gpus": 1,
        "vram_per_gpu_gib": 40.0,
        "total_vram_gib": 40.0,
        "label_en": "1× SM80 (40 GB HBM2e)",
        "label_zh": "单卡 SM80 (40 GB HBM2e)",
    },
}

DEFAULT_SERVED_NAME: dict[str, str] = {
    "gemma4-26b": "gemma4-26b",
    "qwen4-35b": "qwen4-35b",
    "qwen35-4b": "qwen35-4b",
}

_MAX_PRELAUNCH_GPU_USED_MIB = 800
_PLE_RAM_ONLY_MIN_AVAIL_GIB = 46.0


# ---------------------------------------------------------------------------
# Deterministic Guards: OOM Feasibility, PLE Tiering, Format v2 Log, Prometheus
# ---------------------------------------------------------------------------


def evaluate_vram_feasibility(
    required_gpu_weight_gib: float,
    *,
    device_profile: str,
    parallel: str,
    draft_weight_gib: float = 0.0,
    runtime_reserve_gib: float = 1.0,
) -> dict[str, Any]:
    """Deterministically decide whether GPU-resident weights fit in target VRAM without offload."""
    prof = DEVICE_PROFILES[device_profile]
    if parallel == "tp1":
        available_vram_gib = float(prof["vram_per_gpu_gib"])
    elif parallel in ("tp2", "ep2"):
        if int(prof["num_gpus"]) < 2:
            return {
                "fits": False,
                "status": "oom_exceeds_vram",
                "required_gpu_weight_gib": round(required_gpu_weight_gib + draft_weight_gib, 4),
                "available_vram_gib": float(prof["total_vram_gib"]),
                "oom_reason": (
                    f"Parallel mode {parallel!r} requires 2 GPUs, "
                    f"but {device_profile} has {prof['num_gpus']} GPU(s)"
                ),
            }
        available_vram_gib = float(prof["total_vram_gib"])
    else:
        raise ValueError(f"Unsupported parallel mode: {parallel!r}")

    total_required = float(required_gpu_weight_gib) + float(draft_weight_gib)
    fits = (total_required + float(runtime_reserve_gib)) <= available_vram_gib
    reason = (
        None
        if fits
        else (
            f"GPU-resident weights ({total_required:.2f} GiB + {runtime_reserve_gib:.1f} GiB "
            f"runtime overhead) exceed available VRAM ({available_vram_gib:.1f} GiB on "
            f"{prof['label_en']}); CPU offload forbidden"
        )
    )
    return {
        "fits": fits,
        "status": "ok" if fits else "oom_exceeds_vram",
        "required_gpu_weight_gib": round(total_required, 4),
        "available_vram_gib": available_vram_gib,
        "oom_reason": reason,
    }


def read_host_mem_available_gib() -> float:
    """Return available Linux host RAM in GiB from `/proc/meminfo`."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / (1024.0 * 1024.0), 2)
    return 0.0


def resolve_ple_tier_env(
    model_slug: str,
    ple_tier: str,
    *,
    host_avail_gib: float | None = None,
    optane_path: str | None = None,
) -> tuple[dict[str, str], str | None]:
    """Resolve `VLLM_BITLOOM_ENGRAM_*` environment variables and report `ple_tier_mode`."""
    if not MODEL_SPECS[model_slug]["has_ple"]:
        return {}, None

    avail = read_host_mem_available_gib() if host_avail_gib is None else float(host_avail_gib)
    tier_choice = ple_tier.strip().lower()
    if tier_choice == "auto":
        if avail >= _PLE_RAM_ONLY_MIN_AVAIL_GIB:
            tier_choice = "ram"
        elif optane_path:
            tier_choice = "ram_optane"
        else:
            tier_choice = "ram_ssd"

    if tier_choice == "ram":
        return (
            {
                "VLLM_BITLOOM_ENGRAM_TIER": "ram",
                "VLLM_BITLOOM_ENGRAM_USE_THP": "1",
            },
            "ram_only",
        )
    budget_gib = max(8, int(avail - 8.0)) if avail > 0 else 24
    if tier_choice == "ram_optane":
        env = {
            "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
            "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": str(budget_gib),
            "VLLM_BITLOOM_ENGRAM_USE_THP": "1",
        }
        if optane_path:
            env["VLLM_BITLOOM_OPTANE_PATH"] = optane_path
        return env, "ram_optane_tiered"
    if tier_choice == "ram_ssd":
        env = {
            "VLLM_BITLOOM_ENGRAM_TIER": "ram,optane",
            "VLLM_BITLOOM_ENGRAM_ALLOW_SSD": "1",
            "VLLM_BITLOOM_ENGRAM_RAM_BUDGET_GIB": str(budget_gib),
            "VLLM_BITLOOM_ENGRAM_USE_THP": "1",
        }
        if optane_path:
            env["VLLM_BITLOOM_OPTANE_PATH"] = optane_path
        return env, "ram_nvme_tiered"
    raise ValueError(f"Unsupported --ple-tier value: {ple_tier!r}")


def check_startup_log_v2_guard(log_text: str, *, require_v2: bool) -> dict[str, Any]:
    """Inspect vLLM startup log for Format v2 execution mode and A-FP8 prefill status."""
    v1_fallback = "escape_int6_bf16_fallback" in log_text
    v2_fused_seen = bool(
        re.search(
            r"escape_int7_v2(?:_fused)?|lut5_sel|lut4_silver|format_version[\"']?\s*[:=]\s*[\"']?0\.[23]",
            log_text,
        )
    )
    afp8_active = bool(
        re.search(
            r"afp8_prefill_active[\"']?\s*[:=]\s*true|_bitloom_afp8_eligible\s*=\s*True",
            log_text,
            re.IGNORECASE,
        )
    )
    ep_plan_hits: int | None = None
    m_ep = re.search(r"ep_balance_plan.*?(\d+)\s*/\s*(\d+)\s*layers?", log_text, re.IGNORECASE)
    if m_ep:
        ep_plan_hits = int(m_ep.group(1))

    if require_v2 and v1_fallback:
        raise FormatVersionGuardError(
            "Startup log indicates silent fallback to legacy 'escape_int6_bf16_fallback'"
        )
    return {
        "v2_fused_detected": v2_fused_seen,
        "v1_fallback_detected": v1_fallback,
        "afp8_prefill_active": afp8_active,
        "ep_balance_plan_layers_hit": ep_plan_hits,
    }


def parse_prom_metrics(metrics_text: str) -> dict[str, Any]:
    """Parse Prometheus `/metrics` for speculative decode and APC prefix-cache counters."""
    drafts = 0.0
    draft_tokens = 0.0
    accepted_tokens = 0.0
    prefix_hits = 0.0
    prefix_queries = 0.0
    per_pos: dict[int, float] = {}

    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        if line.startswith("vllm:spec_decode_num_drafts_total"):
            drafts += val
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total"):
            draft_tokens += val
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total"):
            accepted_tokens += val
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            m_pos = re.search(r'position="(\d+)"', line)
            if m_pos:
                pos_idx = int(m_pos.group(1))
                per_pos[pos_idx] = per_pos.get(pos_idx, 0.0) + val
        elif line.startswith(("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")):
            prefix_hits += val
        elif line.startswith(
            ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
        ):
            prefix_queries += val

    return {
        "num_drafts": drafts,
        "num_draft_tokens": draft_tokens,
        "num_accepted_tokens": accepted_tokens,
        "prefix_cache_hits": prefix_hits,
        "prefix_cache_queries": prefix_queries,
        "per_pos": per_pos,
    }


def diff_prom_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute exact interval deltas for speculative acceptance and APC hit pollution."""
    d_drafts = max(0.0, float(after["num_drafts"]) - float(before["num_drafts"]))
    d_dtoks = max(0.0, float(after["num_draft_tokens"]) - float(before["num_draft_tokens"]))
    d_acc = max(0.0, float(after["num_accepted_tokens"]) - float(before["num_accepted_tokens"]))
    d_hits = max(0.0, float(after["prefix_cache_hits"]) - float(before["prefix_cache_hits"]))
    d_queries = max(
        0.0, float(after["prefix_cache_queries"]) - float(before["prefix_cache_queries"])
    )
    alpha = (d_acc / d_dtoks) if d_dtoks > 0 else None
    pos_rates: dict[str, float] = {}
    for pos, val in sorted((after.get("per_pos") or {}).items()):
        d_p = max(0.0, float(val) - float((before.get("per_pos") or {}).get(pos, 0.0)))
        pos_rates[str(pos)] = round(d_p / d_drafts, 4) if d_drafts > 0 else 0.0
    return {
        "num_drafts": int(round(d_drafts)),
        "num_draft_tokens": int(round(d_dtoks)),
        "num_accepted_tokens": int(round(d_acc)),
        "acceptance_rate_alpha": round(alpha, 4) if alpha is not None else None,
        "spec_alpha_pct": round(alpha * 100.0, 2) if alpha is not None else None,
        "mean_accepted_length": round(1.0 + (d_acc / d_drafts), 4) if d_drafts > 0 else None,
        "per_pos_acceptance": pos_rates,
        "prefix_cache_hits_delta": int(round(d_hits)),
        "prefix_cache_queries_delta": int(round(d_queries)),
    }


def build_vllm_serve_command(
    *,
    vllm_bin: str,
    model_slug: str,
    fmt: str,
    model_dir: Path,
    draft_dir: Path | None,
    spec_mode: str,
    parallel: str,
    auto_kv: str,
    ple_tier: str,
    port: int,
    served_name: str,
    max_model_len: int,
    max_num_seqs: int,
    gpu_mem_util: float,
    load_format: str | None = None,
    host_avail_gib: float | None = None,
) -> tuple[list[str], dict[str, str], str | None]:
    """Build deterministic `vllm serve` command and env (never uses `--cpu-offload-gb`)."""
    tp_size = 1 if parallel == "tp1" else 2
    cmd: list[str] = [
        vllm_bin,
        "serve",
        str(model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_name,
        "--tensor-parallel-size",
        str(tp_size),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--enable-prefix-caching",
        "--limit-mm-per-prompt",
        '{"image":16}',
        "--mm-processor-cache-type",
        "shm",
    ]
    if auto_kv != "fill":
        cmd.extend(["--gpu-memory-utilization", str(gpu_mem_util)])
    if load_format:
        cmd.extend(["--load-format", load_format])
    if model_slug == "gemma4-26b":
        cmd.extend(
            [
                "--mm-processor-kwargs",
                '{"max_soft_tokens": 280}',
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
            ]
        )
    if spec_mode == "mtp2":
        if draft_dir is None:
            raise ValueError("--spec-mode mtp2 requires --draft-dir")
        cmd.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "mtp",
                        "model": str(draft_dir),
                        "num_speculative_tokens": 2,
                    }
                ),
            ]
        )
    elif spec_mode == "dflash7":
        if draft_dir is None:
            raise ValueError("--spec-mode dflash7 requires --draft-dir")
        cmd.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "dflash",
                        "model": str(draft_dir),
                        "num_speculative_tokens": 7,
                    }
                ),
            ]
        )
    elif spec_mode == "mtp1":
        cmd.extend(
            [
                "--speculative-config",
                json.dumps({"method": "mtp", "num_speculative_tokens": 1}),
            ]
        )

    env = os.environ.copy()
    py_paths = [
        str(_REPO_ROOT / "packages" / p / "src")
        for p in ("core", "packer", "kernels", "vllm-plugin")
    ]
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join([*py_paths, *([existing_pp] if existing_pp else [])])
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if auto_kv == "fill":
        env["VLLM_BITLOOM_AUTO_KV"] = "fill"
    else:
        env.pop("VLLM_BITLOOM_AUTO_KV", None)

    if parallel == "ep2":
        env["VLLM_BITLOOM_GEMMA4_MOE_EP"] = "1"
        ep_plan_path = model_dir / "ep_balance_plan.json"
        if ep_plan_path.is_file():
            env["BITLOOM_EP_BALANCE_PLAN"] = str(ep_plan_path)
    else:
        env.pop("VLLM_BITLOOM_GEMMA4_MOE_EP", None)

    ple_env, ple_tier_mode = resolve_ple_tier_env(
        model_slug, ple_tier, host_avail_gib=host_avail_gib
    )
    env.update(ple_env)
    return cmd, env, ple_tier_mode


def _terminate_pid_group(pid: int) -> None:
    """Terminate ONLY the server process group recorded when we spawned it."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.3)
        except ProcessLookupError:
            break
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_oom_probe(
    cmd: list[str],
    env: dict[str, str],
    log_path: Path,
    *,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Run a short-timeout no-offload `vllm serve` pre-check to archive real OOM evidence."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        pid = proc.pid
        timed_out = False
        try:
            proc.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_pid_group(pid)
        finally:
            if proc.poll() is None:
                _terminate_pid_group(pid)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    oom_lines = [
        ln
        for ln in log_text.splitlines()
        if re.search(
            r"out of memory|cuda.*oom|insufficient.*memory|no available memory|valueerror.*cache",
            ln,
            re.IGNORECASE,
        )
    ]
    excerpt = "\n".join(oom_lines[-8:] if oom_lines else log_text.splitlines()[-12:])
    return {
        "executed": True,
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "oom_confirmed_in_log": bool(oom_lines),
        "log_excerpt": excerpt[:1200],
    }


# ---------------------------------------------------------------------------
# Cold-Prefix Throughput, VQA & Functional Regression Runner
# ---------------------------------------------------------------------------


def _run_cold_prefix_throughput(
    base_url: str,
    served_name: str,
    *,
    decode_trials: int = 3,
    batch_trials: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run cold-prefix `B=1 Code`, `B=1 Prose`, `B=4`, `B=8` with UUID prefixes & APC=0 check."""
    code_prompt = (
        "Implement a clean Python 3 asynchronous bounded priority queue with exponential backoff "
        "retries, per-worker latency histograms, graceful shutdown draining, and unit tests."
    )
    prose_prompt = (
        "Write an in-depth systems architecture analysis comparing tensor parallelism and expert "
        "parallelism for Mixture-of-Experts transformers over PCIe interconnects, covering memory "
        "bandwidth, all-reduce latency hiding, KV-cache hybrid sliding windows, and speculative "
        "decoding acceptance rates."
    )
    batch_topics = [
        "warp-level tensor core MMA scheduling and shared memory double buffering",
        "diagonal row-column variance balancing without orthogonal whitening",
        "lossless top-3 BF16 exponent bitmap compression for large vocabularies",
        "reverse MoE super-expert isolation in fused CUDA graphs",
        "multi-token speculative verification and draft acceptance scaling",
        "hybrid sliding-window and global attention KV-cache capacity planning",
        "all-reduce latency hiding and auxiliary stream overlap in MoE blocks",
        "quasi-logarithmic 6-bit escape codebooks aligned to IEEE FP8 E4M3 values",
    ]

    cases: list[dict[str, Any]] = []
    total_apc_hits = 0
    total_drafts = 0
    total_draft_toks = 0
    total_acc_toks = 0

    for case_name, base_p in (("b1_code", code_prompt), ("b1_prose", prose_prompt)):
        tot_s, dec_s, ttft_s, c_toks_l = [], [], [], []
        m_before = parse_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        for _ in range(decode_trials):
            uid = uuid.uuid4().hex
            payload = {
                "model": served_name,
                "messages": [{"role": "user", "content": f"[UUID:{uid}] {base_p}"}],
                "max_tokens": 256,
                "min_tokens": 256,
                "ignore_eos": True,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = _chat_stream_timed(base_url, payload, timeout=180)
            u = r.get("usage") or {}
            c_toks_l.append(int(u.get("completion_tokens") or 256))
            tot_s.append(float(r["_total_s"]))
            dec_s.append(float(r["_decode_s"]))
            ttft_s.append(float(r["_ttft_s"]))
        m_after = parse_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        delta = diff_prom_metrics(m_before, m_after)
        total_apc_hits += int(delta["prefix_cache_hits_delta"])
        total_drafts += int(delta["num_drafts"])
        total_draft_toks += int(delta["num_draft_tokens"])
        total_acc_toks += int(delta["num_accepted_tokens"])

        med_tot = statistics.median(tot_s)
        med_dec = statistics.median(dec_s)
        med_ttft = statistics.median(ttft_s)
        med_c = int(statistics.median(c_toks_l))
        e2e_tps = med_c / med_tot if med_tot > 0 else 0.0
        dec_tps = (med_c - 1) / med_dec if (med_dec > 0 and med_c > 1) else e2e_tps
        cases.append(
            {
                "name": case_name,
                "batch_size": 1,
                "decode_tps": round(dec_tps, 2),
                "e2e_tps": round(e2e_tps, 2),
                "ttft_ms": round(med_ttft * 1000.0, 2),
                "prom_delta": delta,
            }
        )

    for bsz in (4, 8):
        elapsed_l, out_l = [], []
        m_before = parse_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        for _ in range(batch_trials):
            payloads = [
                {
                    "model": served_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"[UUID:{uuid.uuid4().hex}] Write a concise technical analysis of "
                                f"{batch_topics[idx % len(batch_topics)]}."
                            ),
                        }
                    ],
                    "max_tokens": 128,
                    "min_tokens": 128,
                    "ignore_eos": True,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                for idx in range(bsz)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=bsz) as pool:
                resps = list(pool.map(lambda pl: _chat_post(base_url, pl, 180), payloads))
            elapsed_l.append(time.perf_counter() - t0)
            out_l.append(
                sum(int((r.get("usage") or {}).get("completion_tokens") or 128) for r in resps)
            )
        m_after = parse_prom_metrics(_http_get_text(f"{base_url}/metrics"))
        delta = diff_prom_metrics(m_before, m_after)
        total_apc_hits += int(delta["prefix_cache_hits_delta"])
        total_drafts += int(delta["num_drafts"])
        total_draft_toks += int(delta["num_draft_tokens"])
        total_acc_toks += int(delta["num_accepted_tokens"])

        med_dt = statistics.median(elapsed_l)
        med_out = int(statistics.median(out_l))
        cases.append(
            {
                "name": f"b{bsz}",
                "batch_size": bsz,
                "e2e_tps": round(med_out / med_dt if med_dt > 0 else 0.0, 2),
                "prom_delta": delta,
            }
        )

    agg_alpha = (
        round(100.0 * total_acc_toks / total_draft_toks, 2) if total_draft_toks > 0 else None
    )
    summary = {
        "apc_prefix_cache_hits_delta": total_apc_hits,
        "apc_clean": total_apc_hits == 0,
        "spec_alpha_pct": agg_alpha,
        "spec_num_drafts": total_drafts,
        "spec_num_draft_tokens": total_draft_toks,
        "spec_num_accepted_tokens": total_acc_toks,
    }
    return cases, summary


def _run_live_benchmarks_against_url(
    base_url: str,
    served_name: str,
    model_slug: str,
    *,
    decode_trials: int,
    batch_trials: int,
    skip_vqa: bool,
    skip_regression: bool,
) -> dict[str, Any]:
    """Execute warmup, cold-prefix throughput, 8-item VQA, and functional regression suite."""
    # Warmup: 2 non-overlapping 16-token short prompts with unique UUIDs
    for idx in range(2):
        _chat_post(
            base_url,
            {
                "model": served_name,
                "messages": [
                    {"role": "user", "content": f"[Warmup-{uuid.uuid4().hex}-{idx}] Reply ok."}
                ],
                "max_tokens": 16,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120,
        )

    tp_cases, tp_summary = _run_cold_prefix_throughput(
        base_url, served_name, decode_trials=decode_trials, batch_trials=batch_trials
    )
    if not tp_summary["apc_clean"]:
        raise RuntimeError(
            "APC pollution detected during cold-prefix throughput benchmark: "
            f"prefix_cache_hits_delta={tp_summary['apc_prefix_cache_hits_delta']}"
        )

    vqa_res: dict[str, Any] | None = None
    if not skip_vqa:
        vqa_res = run_vqa_suite_against_server(base_url, served_name, measure_vqa_throughput=True)

    biz_res: list[dict[str, Any]] | None = None
    thinking_res: dict[str, Any] | None = None
    if not skip_regression:
        biz_res = _run_business_accuracy_8_tasks(base_url, served_name)
        if model_slug == "gemma4-26b":
            thinking_res = _run_thinking_tools_13_checks(base_url, served_name)

    reg_passed = 0
    reg_total = 0
    if vqa_res is not None:
        reg_passed += int(vqa_res["summary"]["passed"])
        reg_total += int(vqa_res["summary"]["total"])
    if biz_res is not None:
        reg_passed += sum(1 for x in biz_res if x.get("passed"))
        reg_total += len(biz_res)
    if thinking_res is not None:
        reg_passed += int(thinking_res["passed"])
        reg_total += int(thinking_res["total"])

    by_name = {c["name"]: c for c in tp_cases}
    vqa_mean_tps = vqa_res["summary"].get("mean_decode_tok_per_s") if vqa_res else None
    vqa_1024_tps = (
        (vqa_res.get("mm_throughput_1024") or {}).get("decode_tok_per_s") if vqa_res else None
    )
    return {
        "throughput_cases": tp_cases,
        "throughput_summary": tp_summary,
        "vqa": vqa_res,
        "business_8": biz_res,
        "gemma4_thinking_tools_13": thinking_res,
        "summary_metrics": {
            "code_b1_decode_tps": by_name["b1_code"]["decode_tps"],
            "code_b1_ttft_ms": by_name["b1_code"]["ttft_ms"],
            "prose_b1_decode_tps": by_name["b1_prose"]["decode_tps"],
            "b4_e2e_tps": by_name["b4"]["e2e_tps"],
            "b8_e2e_tps": by_name["b8"]["e2e_tps"],
            "vqa_8item_mean_tps": vqa_mean_tps,
            "vqa_1024_decode_tps": vqa_1024_tps,
            "spec_alpha_pct": tp_summary["spec_alpha_pct"],
            "regression_passed": reg_passed,
            "regression_total": reg_total,
        },
    }


def _parallel_label(parallel: str, model_dir: Path | None) -> str:
    if parallel == "tp1":
        return "TP=1"
    if parallel == "tp2":
        return "TP=2"
    if model_dir is not None and (model_dir / "ep_balance_plan.json").is_file():
        return "EP=2 (ep_balance_v1)"
    return "EP=2"


def run_serving_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run full online serving evaluation (or deterministic OOM check / attach-url mode)."""
    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir).resolve() if args.model_dir else None
    draft_dir = Path(args.draft_dir).resolve() if args.draft_dir else None
    served_name = args.served_model_name or DEFAULT_SERVED_NAME[args.model]
    auto_kv = args.auto_kv or ("fill" if args.format in ("bitloom-v2", "bitloom-v3") else "none")
    prof = DEVICE_PROFILES[args.device_profile]

    v2_guard_info: dict[str, Any] | None = None
    draft_v2_info: dict[str, Any] | None = None
    if (
        args.format in ("bitloom-v2", "bitloom-v3") or args.require_format_v2
    ) and model_dir is not None:
        if args.format == "bitloom-v2":
            v2_guard_info = validate_bitloom_v2_checkpoint(model_dir, is_draft=False)
        elif args.format == "bitloom-v3":
            v2_guard_info = validate_bitloom_v3_checkpoint(model_dir, is_draft=False)
        if draft_dir is not None and (draft_dir / "bitloom_config.json").is_file():
            draft_cfg = json.loads((draft_dir / "bitloom_config.json").read_text(encoding="utf-8"))
            if str(draft_cfg.get("format_version", "")) == "0.3":
                draft_v2_info = validate_bitloom_v3_checkpoint(draft_dir, is_draft=True)
            else:
                draft_v2_info = validate_bitloom_v2_checkpoint(draft_dir, is_draft=True)

    provenance = compute_checkpoint_provenance(model_dir) if model_dir is not None else None
    draft_provenance = compute_checkpoint_provenance(draft_dir) if draft_dir is not None else None
    ledger = compute_physical_ledger(model_dir, fmt=args.format) if model_dir is not None else None
    draft_gib = 0.0
    if draft_dir is not None and draft_dir.is_dir():
        draft_gib = float(compute_physical_ledger(draft_dir, fmt=args.format)["gpu_resident_gib"])

    base_record: dict[str, Any] = {
        "schema_version": "bitloom.v2.serving_eval.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device_profile": args.device_profile,
        "hardware_profile_id": prof["chart_profile_id"],
        "model": args.model,
        "model_id": MODEL_SPECS[args.model]["chart_model_id"],
        "format": args.format,
        "format_id": FORMAT_TO_CHART_ID[args.format],
        "format_version": v2_guard_info["format_version"] if v2_guard_info else None,
        "gold_version": v2_guard_info["gold_version"] if v2_guard_info else None,
        "draft_format_version": draft_v2_info["format_version"] if draft_v2_info else None,
        "spec_mode": args.spec_mode,
        "parallel": _parallel_label(args.parallel, model_dir),
        "auto_kv": auto_kv,
        "provenance": provenance,
        "draft_provenance": draft_provenance,
    }

    # Mode A: Attach directly to an already-running vLLM endpoint
    if args.attach_url:
        base_url = args.attach_url.rstrip("/")
        _http_get_text(f"{base_url}/health", timeout=10)
        live = _run_live_benchmarks_against_url(
            base_url,
            served_name,
            args.model,
            decode_trials=int(args.decode_trials),
            batch_trials=int(args.batch_trials),
            skip_vqa=bool(args.skip_vqa),
            skip_regression=bool(args.skip_regression),
        )
        m = live["summary_metrics"]
        serving_block = {
            "status": "ok",
            "attach_mode": True,
            "oom_reason": None,
            "required_gpu_weight_gib": ledger["gpu_resident_gib"] if ledger else None,
            "available_vram_gib": prof["total_vram_gib"],
            "parallel": base_record["parallel"],
            "afp8_prefill_active": False,
            "ple_tier_mode": None,
            "model_memory_gib_per_gpu": None,
            "kv_cache_tokens_128k": None,
            "kv_concurrency_128k_x": None,
            **m,
            "spec_off_code_b1_tps": m["code_b1_decode_tps"] if args.spec_mode == "none" else None,
        }
        payload = {**base_record, "serving": serving_block, "details": live}
        out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return payload

    if model_dir is None:
        raise ValueError("--model-dir is required unless --attach-url is specified")

    assert ledger is not None
    feas = evaluate_vram_feasibility(
        float(ledger["gpu_resident_gib"]),
        device_profile=args.device_profile,
        parallel=args.parallel,
        draft_weight_gib=draft_gib,
    )

    vllm_bin = str(
        os.environ.get("BITLOOM_VLLM_BIN")
        or shutil.which("vllm")
        or (Path(sys.executable).parent / "vllm")
    )
    log_path = (
        Path(args.log_file).resolve() if args.log_file else out_json.with_suffix(".serve.log")
    )

    # Mode B: Deterministic OOM pre-check + real no-offload vllm serve OOM probe
    if not feas["fits"]:
        oom_probe: dict[str, Any] = {"executed": False, "skipped": bool(args.skip_oom_probe)}
        if not args.skip_oom_probe:
            probe_cmd, probe_env, _ = build_vllm_serve_command(
                vllm_bin=vllm_bin,
                model_slug=args.model,
                fmt=args.format,
                model_dir=model_dir,
                draft_dir=draft_dir,
                spec_mode="none",
                parallel=args.parallel,
                auto_kv="none",
                ple_tier=args.ple_tier,
                port=int(args.port),
                served_name=served_name,
                max_model_len=int(args.max_model_len),
                max_num_seqs=int(args.max_num_seqs),
                gpu_mem_util=float(args.gpu_mem_util),
                load_format="safetensors",
            )
            oom_probe = _run_oom_probe(
                probe_cmd, probe_env, log_path, timeout_s=int(args.oom_probe_timeout)
            )
        serving_block = {
            "status": "oom_exceeds_vram",
            "oom_reason": feas["oom_reason"],
            "required_gpu_weight_gib": feas["required_gpu_weight_gib"],
            "available_vram_gib": feas["available_vram_gib"],
            "parallel": base_record["parallel"],
            "afp8_prefill_active": False,
            "ple_tier_mode": None,
            "model_memory_gib_per_gpu": None,
            "kv_cache_tokens_128k": None,
            "kv_concurrency_128k_x": None,
            "code_b1_decode_tps": None,
            "code_b1_ttft_ms": None,
            "prose_b1_decode_tps": None,
            "b4_e2e_tps": None,
            "b8_e2e_tps": None,
            "vqa_8item_mean_tps": None,
            "vqa_1024_decode_tps": None,
            "spec_alpha_pct": None,
            "spec_off_code_b1_tps": None,
            "regression_passed": None,
            "regression_total": None,
            "oom_probe": oom_probe,
        }
        payload = {**base_record, "serving": serving_block}
        out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[v2-serving] {args.model}/{args.format} @ {args.device_profile}: "
            f"OOM ({feas['required_gpu_weight_gib']:.2f} GiB > {feas['available_vram_gib']} GiB)",
            flush=True,
        )
        return payload

    # Mode C: Full isolated `vllm serve` launch with GPU exclusivity guard
    used_mib = _query_gpu_vram_mib()
    if used_mib and any(u >= _MAX_PRELAUNCH_GPU_USED_MIB for u in used_mib):
        raise RuntimeError(
            f"GPU exclusivity guard failed (used MiB={used_mib}, "
            f"limit < {_MAX_PRELAUNCH_GPU_USED_MIB} MiB); use --attach-url for live instances"
        )

    cmd, env, ple_tier_mode = build_vllm_serve_command(
        vllm_bin=vllm_bin,
        model_slug=args.model,
        fmt=args.format,
        model_dir=model_dir,
        draft_dir=draft_dir,
        spec_mode=args.spec_mode,
        parallel=args.parallel,
        auto_kv=auto_kv,
        ple_tier=args.ple_tier,
        port=int(args.port),
        served_name=served_name,
        max_model_len=int(args.max_model_len),
        max_num_seqs=int(args.max_num_seqs),
        gpu_mem_util=float(args.gpu_mem_util),
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{int(args.port)}"
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    server_pid = proc.pid
    print(f"[v2-serving] Spawned vllm serve pid={server_pid} on {base_url}", flush=True)
    try:
        deadline = time.monotonic() + float(args.startup_timeout)
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fh.flush()
                tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-40:])
                raise RuntimeError(f"vllm serve exited early (code={proc.returncode}):\n{tail}")
            try:
                _http_get_text(f"{base_url}/health", timeout=3)
                ready = True
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.5)
        if not ready:
            raise TimeoutError(f"vllm serve not ready within {args.startup_timeout}s")

        log_fh.flush()
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        log_guard = check_startup_log_v2_guard(
            log_text,
            require_v2=(
                args.format in ("bitloom-v2", "bitloom-v3") and bool(args.require_format_v2)
            ),
        )
        startup = _parse_startup_log(log_text)
        live = _run_live_benchmarks_against_url(
            base_url,
            served_name,
            args.model,
            decode_trials=int(args.decode_trials),
            batch_trials=int(args.batch_trials),
            skip_vqa=bool(args.skip_vqa),
            skip_regression=bool(args.skip_regression),
        )
        log_fh.flush()
        final_startup = _parse_startup_log(log_path.read_text(encoding="utf-8", errors="replace"))
        for k, v in final_startup.items():
            if v is not None:
                startup[k] = v

        kv_tokens = startup.get("kv_cache_tokens")
        kv_conc = (
            startup.get("max_concurrency")
            if startup.get("max_concurrency") is not None
            else (round(float(kv_tokens) / 131072.0, 2) if kv_tokens else None)
        )
        m = live["summary_metrics"]
        serving_block = {
            "status": "ok",
            "oom_reason": None,
            "required_gpu_weight_gib": feas["required_gpu_weight_gib"],
            "available_vram_gib": feas["available_vram_gib"],
            "parallel": base_record["parallel"],
            "afp8_prefill_active": log_guard["afp8_prefill_active"],
            "ple_tier_mode": ple_tier_mode,
            "model_memory_gib_per_gpu": startup.get("model_memory_gib_per_gpu"),
            "kv_cache_tokens_128k": kv_tokens,
            "kv_concurrency_128k_x": kv_conc,
            **m,
            "spec_off_code_b1_tps": m["code_b1_decode_tps"] if args.spec_mode == "none" else None,
        }
        payload = {
            **base_record,
            "serving": serving_block,
            "startup_log_guard": log_guard,
            "startup": startup,
            "details": live,
        }
        out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return payload
    finally:
        _terminate_pid_group(server_pid)
        log_fh.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified 3-model x 3-format Format v2 online serving benchmark."
    )
    parser.add_argument("--device-profile", choices=tuple(DEVICE_PROFILES.keys()), required=True)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS.keys()), required=True)
    parser.add_argument(
        "--format", choices=("bf16", "nvfp4", "bitloom-v2", "bitloom-v3"), required=True
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--draft-dir", type=Path, default=None)
    parser.add_argument("--spec-mode", choices=("mtp2", "dflash7", "mtp1", "none"), default="none")
    parser.add_argument("--parallel", choices=("tp1", "tp2", "ep2"), default="tp1")
    parser.add_argument("--require-format-v2", action="store_true")
    parser.add_argument("--auto-kv", choices=("fill", "none"), default=None)
    parser.add_argument(
        "--ple-tier", choices=("auto", "ram", "ram_optane", "ram_ssd"), default="auto"
    )
    parser.add_argument("--attach-url", type=str, default=None)
    parser.add_argument("--served-model-name", type=str, default=None)
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--decode-trials", type=int, default=3)
    parser.add_argument("--batch-trials", type=int, default=2)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--oom-probe-timeout", type=int, default=60)
    parser.add_argument("--skip-vqa", action="store_true")
    parser.add_argument("--skip-regression", action="store_true")
    parser.add_argument("--skip-oom-probe", action="store_true")
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_serving_eval(args)
    except FormatVersionGuardError as exc:
        print(f"[v2-serving] FORMAT V2 GUARD FAILED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
