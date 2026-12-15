#!/usr/bin/env python3
"""End-to-end vLLM 0.34.0 (V1 + CUDA Graph) benchmark: BF16 vs BitLoom `escape_int7`.

Runs isolated subprocesses per `(mode, tp_size)` configuration with hard timeouts so
CUDA/NCCL lifecycles stay clean and never hang. Evaluates:
  1. Offline `bitloom pack` metrics (elapsed time, SINQ absorption, size, bpw, SQNR).
  2. vLLM startup metrics parsed from real EngineCore logs (weight GiB/GPU, load time,
     GPU KV cache tokens, maximum concurrency).
  3. Post-warmup throughput & latency:
       - Decode `B=1`, `max_tokens=256` (TPOT ms/tok & single-stream tok/s)
       - Batched `B=8` & `B=32` on short (~64 tok) and medium (~1024 tok) prompts,
         `max_tokens=128` (total output tok/s & end-to-end latency)
  4. Greedy (`temperature=0.0`) business accuracy regression:
       - Python code generation (LRU Cache & Merge Intervals, compiled & unit-tested)
       - Multi-step math reasoning (algebra & linear system)
       - Strict JSON extraction & structured tool calling (`json.loads` + field accuracy)
       - Long-context Needle-in-a-Haystack (~2.5k tokens)
       - `TP=1` vs `TP=2` greedy output consistency
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = os.path.join(
    os.environ.get("BITLOOM_MODEL_DIR", "/models"), "Qwen", "Qwen3.5-4B"
)
DEFAULT_PACKED_DIR = os.environ.get(
    "BITLOOM_PACKED_DIR", os.path.join(tempfile.gettempdir(), "bitloom_qwen35_4b_packed")
)
DEFAULT_REPORT_MD = ".local/reports/vllm-e2e-qwen35-4b.md"


@dataclass
class PackMetrics:
    source_dir: str
    packed_dir: str
    pack_time_s: float
    packed_layers: int
    absorbed_layers: int
    unabsorbed_layers: int
    skipped_layers: int
    passthrough_tensors: int
    source_disk_gb: float
    packed_disk_gb: float
    linear_bf16_gb: float
    linear_packed_gb: float
    linear_compression_ratio: float
    checkpoint_compression_ratio: float
    weighted_escape_rate: float
    weighted_bpw_esc8: float
    weighted_bpw_esc6: float
    weighted_sqnr_db: float | None
    rmsnorm_zero_centered: bool


@dataclass
class StartupLogMetrics:
    model_load_time_s: float | None = None
    model_memory_gib_per_gpu: float | None = None
    kv_cache_tokens: int | None = None
    kv_cache_gib: float | None = None
    max_concurrency: float | None = None
    max_concurrency_len: int | None = None
    cuda_graph_capture_s: float | None = None
    mamba_cache_note: str | None = None


@dataclass
class ThroughputCaseResult:
    name: str
    batch_size: int
    prompt_tokens_mean: float
    max_tokens: int
    trials: int
    median_elapsed_s: float
    output_tokens_total: int
    output_tok_per_s: float
    tpot_ms: float | None = None


@dataclass
class AccuracyTaskResult:
    task_id: str
    category: str
    passed: bool
    score: float
    detail: str
    prompt_tokens: int
    output_tokens: int
    raw_output: str


@dataclass
class ConfigRunResult:
    mode: str
    tp_size: int
    model_path: str
    max_model_len: int
    gpu_memory_utilization: float
    wall_time_s: float
    startup: StartupLogMetrics
    throughput: list[ThroughputCaseResult] = field(default_factory=list)
    accuracy: list[AccuracyTaskResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _format_qwen_chat_prompt(user_text: str, *, system_text: str | None = None) -> str:
    """Format a Qwen3.5 ChatML prompt with `enable_thinking=False` for deterministic outputs."""
    parts: list[str] = []
    if system_text:
        parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _build_short_prompts(batch_size: int) -> list[str]:
    base = (
        "Summarize the architectural trade-offs between hybrid linear-attention "
        "(Gated DeltaNet) layers and periodic full grouped-query attention layers in "
        "modern long-context transformer models, focusing on KV-cache footprint and "
        "hardware memory bandwidth utilization."
    )
    return [_format_qwen_chat_prompt(f"[Request #{i + 1:02d}] {base}") for i in range(batch_size)]


def _build_medium_prompts(batch_size: int) -> list[str]:
    """Construct distinct ~1024-token technical prompts (unique header prevents 100% APC skip)."""
    topics = [
        "SM86 Ampere warp scheduling and cp.async double-buffered shared memory pipelines",
        "SINQ diagonal row-column variance balancing across RMSNorm and SwiGLU projections",
        "Escape-coded 4-bit nibble streams with per-K-group prefix-sum escape tables",
        "Tensor-parallel all-reduce overlap in RowParallelLinear and ColumnParallelLinear",
        "PagedAttention block table fragmentation under mixed prefill and decode workloads",
        "CUDA Graph capture constraints for custom PyTorch opaque operators in vLLM V1",
        "Grouped-Query Attention KV cache compression versus hybrid recurrent state caching",
        "FP32 accumulation precision guarantees for WxA16 BF16 tensor-core MMA instructions",
    ]
    paragraphs = [
        (
            f"Section {idx + 1}: In production GPU inference engines, {topics[idx % len(topics)]} "
            f"directly affects tail latency, HBM bandwidth efficiency, and arithmetic intensity. "
            f"For batch size scaling analysis (profile P-{idx + 101}), engineers track decode "
            f"time-per-output-token, L2 cache hit rate, warp occupancy, register pressure per "
            f"thread, and synchronization overhead across PCIe or NVLink interconnects. "
            f"Empirical telemetry collected on dual 20GB Ampere GPUs demonstrates that keeping "
            f"weights compact in HBM and unpacking on-the-fly inside registers avoids extra "
            f"intermediate global-memory round-trips while preserving BF16 activation fidelity."
        )
        for idx in range(7)
    ]
    body = "\n\n".join(paragraphs)
    prompts: list[str] = []
    for i in range(batch_size):
        user_text = (
            f"[Benchmark Session #{i + 1:02d} / Profile-Med-1K]\n"
            f"{body}\n\n"
            "Based on the notes above, write a concise technical assessment covering memory "
            "bandwidth, register-level decoding, and multi-GPU scaling."
        )
        prompts.append(_format_qwen_chat_prompt(user_text))
    return prompts


def _build_niah_prompt() -> str:
    """Build a deterministic ~2.5k-token engineering log with a hidden needle at ~55% depth."""
    subsystems = [
        "scheduler-core",
        "paged-kv-allocator",
        "gdn-state-manager",
        "nccl-ring-watchdog",
        "tensor-loader-io",
        "cuda-graph-pool",
        "tokenizer-worker",
        "metrics-exporter",
        "health-probe-agent",
        "checkpoint-verifier",
    ]
    regions = [
        "us-east-alpha-1",
        "eu-central-beta-2",
        "ap-south-gamma-3",
        "us-west-delta-4",
        "ap-east-epsilon-5",
    ]
    sections: list[str] = []
    for i in range(1, 25):
        sub = subsystems[(i - 1) % len(subsystems)]
        reg = regions[(i - 1) % len(regions)]
        latency = 11.4 + (i * 0.37) % 8.5
        qps = 140 + (i * 19) % 210
        sections.append(
            f"[Entry {i:02d} | 2026-11-{(i % 28) + 1:02d} | {reg} | {sub}] "
            f"Canary rollout revision r{4200 + i * 7} completed soak verification across "
            f"{4 + (i % 6)} worker replicas. Median decode latency stabilized at {latency:.2f} ms "
            f"under {qps} req/min synthetic traffic with zero OOM events and zero checksum "
            f"mismatches on sharded safetensors streams. Operator notes indicate routine buffer "
            f"compaction ran smoothly during off-peak maintenance window W{(i % 4) + 1}."
        )
        if i == 13:
            sections.append(
                "[Security Audit Addendum | 2026-11-21 | us-west-delta-4 | vault-ops] "
                "For disaster-recovery verification on cluster us-west-delta-4, the emergency "
                "vault override code is AURORA-7492-KESTREL and the dedicated diagnostic "
                "telemetry port is 18443. Store this addendum strictly for read-only audit recall."
            )

    doc = "\n".join(sections)
    user_text = (
        f"Below is a distributed inference cluster engineering log:\n\n{doc}\n\n"
        "Question: Based strictly on the log above, what are (1) the emergency vault override "
        "code and (2) the dedicated diagnostic telemetry port for cluster `us-west-delta-4`? "
        "Reply concisely with both exact values."
    )
    return _format_qwen_chat_prompt(user_text)


def _get_accuracy_tasks() -> list[dict[str, Any]]:
    return [
        {
            "task_id": "code_lru",
            "category": "code",
            "max_tokens": 512,
            "prompt": _format_qwen_chat_prompt(
                "Implement a Python class `LRUCache` with O(1) average time complexity for "
                "`__init__(self, capacity: int)`, `get(self, key: int) -> int` (return -1 if "
                "missing), and `put(self, key: int, value: int) -> None` (evict the least "
                "recently used key when capacity is exceeded). Output only a single ```python "
                "code block with no extra explanation."
            ),
        },
        {
            "task_id": "code_intervals",
            "category": "code",
            "max_tokens": 384,
            "prompt": _format_qwen_chat_prompt(
                "Write a Python function `merge_intervals(intervals: list[list[int]]) -> "
                "list[list[int]]` that merges all overlapping or touching closed intervals "
                "(e.g. `[1, 4]` and `[4, 5]` merge to `[1, 5]`) and returns them sorted by "
                "start coordinate. Handle empty lists cleanly. Output only a single ```python "
                "code block with no extra explanation."
            ),
        },
        {
            "task_id": "math_algebra",
            "category": "math",
            "max_tokens": 384,
            "prompt": _format_qwen_chat_prompt(
                "A factory produces widgets on two lines. Line A produces 40 widgets per hour "
                "and Line B produces 65 widgets per hour. Line A starts at 8:00 AM and runs "
                "continuously. Line B starts 2 hours later at 10:00 AM. At 2:00 PM, 15% of all "
                "widgets produced so far fail inspection and are discarded. How many passing "
                "widgets remain at 2:00 PM? Show brief steps and end with `FINAL_ANSWER: <int>`."
            ),
        },
        {
            "task_id": "math_system",
            "category": "math",
            "max_tokens": 384,
            "prompt": _format_qwen_chat_prompt(
                "A warehouse stores Type X boxes (7 kg each) and Type Y boxes (11 kg each). "
                "There are 46 boxes in total weighing 410 kg combined. Find the number of Type X "
                "boxes and Type Y boxes. Show brief steps and end with "
                "`FINAL_ANSWER: X=<int>, Y=<int>`."
            ),
        },
        {
            "task_id": "json_extract",
            "category": "json",
            "max_tokens": 384,
            "prompt": _format_qwen_chat_prompt(
                "Extract the order details into a single strictly valid JSON object with ONLY "
                "these keys: `order_id` (string), `customer` (string), `items` (array of "
                "objects with `sku` string, `qty` int, `unit_price` number), `total_usd` "
                "(number), and `expedited` (boolean). Do not output markdown fences or prose.\n\n"
                "Order Note: Customer Elena Rostova placed order ORD-2026-8841 requesting "
                "expedited overnight shipping. Items ordered: 3 units of GPU-FAN-90 at $24.50 "
                "each, and 2 units of NVME-HS-04 at $18.00 each. Confirmed total is $109.50."
            ),
        },
        {
            "task_id": "tool_call",
            "category": "json",
            "max_tokens": 384,
            "prompt": _format_qwen_chat_prompt(
                "You have three tools:\n"
                "1. `search_flights(origin: str, destination: str, date: str)`\n"
                "2. `convert_currency(amount: float, from_ccy: str, to_ccy: str)`\n"
                "3. `create_incident(service: str, region: str, severity: str, title: str, "
                "team: str)`\n\n"
                "Return ONLY a strictly valid JSON object of the form "
                '`{"tool": "<name>", "arguments": {...}}` (no markdown fences, no extra text) '
                "for this user request:\n"
                "Open a `high` severity incident for service `kv-cache-router` in region "
                "`ap-northeast-1` titled `Latency spike on TP2 decode` assigned to team "
                "`inference-core`."
            ),
        },
        {
            "task_id": "niah_2500",
            "category": "long_context",
            "max_tokens": 128,
            "prompt": _build_niah_prompt(),
        },
    ]


def _extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def _extract_json_text(text: str) -> str:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return stripped


def _evaluate_accuracy_task(
    task_id: str, category: str, raw_output: str
) -> tuple[bool, float, str]:
    if task_id == "code_lru":
        code = _extract_python_code(raw_output)
        ns: dict[str, Any] = {}
        try:
            exec(compile(code, "<code_lru>", "exec"), ns)
            cls = ns.get("LRUCache")
            if cls is None:
                return False, 0.0, "LRUCache class not defined"
            cache = cls(2)
            cache.put(1, 10)
            cache.put(2, 20)
            assert cache.get(1) == 10
            cache.put(3, 30)
            assert cache.get(2) == -1
            assert cache.get(3) == 30
            cache.put(1, 100)
            cache.put(4, 40)
            assert cache.get(3) == -1
            assert cache.get(1) == 100
            assert cache.get(4) == 40
            return True, 1.0, "compiled & passed 6/6 assertions"
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"failed: {type(exc).__name__}: {exc}"

    if task_id == "code_intervals":
        code = _extract_python_code(raw_output)
        ns = {}
        try:
            exec(compile(code, "<code_intervals>", "exec"), ns)
            fn = ns.get("merge_intervals")
            if fn is None:
                return False, 0.0, "merge_intervals function not defined"
            assert fn([]) == []
            assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            assert fn([[1, 4], [4, 5]]) == [[1, 5]]
            assert fn([[5, 10], [1, 3], [2, 6], [12, 15], [13, 14]]) == [[1, 10], [12, 15]]
            return True, 1.0, "compiled & passed 4/4 assertions"
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"failed: {type(exc).__name__}: {exc}"

    if task_id == "math_algebra":
        m = re.search(r"FINAL_ANSWER\s*:\s*(-?\d+(?:\.\d+)?)", raw_output, flags=re.IGNORECASE)
        val = m.group(1) if m else None
        if val is None:
            nums = re.findall(r"\b425\b", raw_output)
            passed = bool(nums)
            return passed, 1.0 if passed else 0.0, f"fallback match 425={passed}"
        passed = abs(float(val) - 425.0) < 1e-6
        return passed, 1.0 if passed else 0.0, f"FINAL_ANSWER={val} (expected 425)"

    if task_id == "math_system":
        m = re.search(
            r"FINAL_ANSWER\s*:\s*X\s*=\s*(\d+)\s*,\s*Y\s*=\s*(\d+)",
            raw_output,
            flags=re.IGNORECASE,
        )
        if m:
            x_val, y_val = int(m.group(1)), int(m.group(2))
            passed = x_val == 24 and y_val == 22
            return passed, 1.0 if passed else 0.0, f"X={x_val}, Y={y_val} (expected X=24, Y=22)"
        has_x = bool(re.search(r"\b24\b", raw_output))
        has_y = bool(re.search(r"\b22\b", raw_output))
        passed = has_x and has_y
        return passed, 1.0 if passed else 0.0, f"fallback X=24({has_x}), Y=22({has_y})"

    if task_id == "json_extract":
        raw_json = _extract_json_text(raw_output)
        try:
            obj = json.loads(raw_json)
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return False, 0.0, "JSON root is not object"
        checks = [
            obj.get("order_id") == "ORD-2026-8841",
            obj.get("customer") == "Elena Rostova",
            obj.get("expedited") is True,
            isinstance(obj.get("total_usd"), (int, float))
            and abs(float(obj["total_usd"]) - 109.5) < 1e-4,
        ]
        items = obj.get("items")
        if isinstance(items, list) and len(items) == 2:
            by_sku = {str(it.get("sku")): it for it in items if isinstance(it, dict)}
            it0 = by_sku.get("GPU-FAN-90", {})
            it1 = by_sku.get("NVME-HS-04", {})
            checks.append(
                it0.get("qty") == 3
                and isinstance(it0.get("unit_price"), (int, float))
                and abs(float(it0["unit_price"]) - 24.5) < 1e-4
            )
            checks.append(
                it1.get("qty") == 2
                and isinstance(it1.get("unit_price"), (int, float))
                and abs(float(it1["unit_price"]) - 18.0) < 1e-4
            )
        else:
            checks.extend([False, False])
        hits = sum(1 for c in checks if c)
        score = hits / len(checks)
        return hits == len(checks), score, f"valid JSON, {hits}/{len(checks)} fields matched"

    if task_id == "tool_call":
        raw_json = _extract_json_text(raw_output)
        try:
            obj = json.loads(raw_json)
        except Exception as exc:  # noqa: BLE001
            return False, 0.0, f"invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return False, 0.0, "JSON root is not object"
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
        checks = [
            obj.get("tool") == "create_incident",
            args.get("service") == "kv-cache-router",
            args.get("region") == "ap-northeast-1",
            str(args.get("severity", "")).lower() == "high",
            args.get("title") == "Latency spike on TP2 decode",
            args.get("team") == "inference-core",
        ]
        hits = sum(1 for c in checks if c)
        score = hits / len(checks)
        return hits == len(checks), score, f"valid JSON, {hits}/{len(checks)} fields matched"

    if task_id == "niah_2500":
        has_code = "AURORA-7492-KESTREL" in raw_output
        has_port = "18443" in raw_output
        hits = int(has_code) + int(has_port)
        return (
            hits == 2,
            hits / 2.0,
            f"code={'OK' if has_code else 'MISS'}, port={'OK' if has_port else 'MISS'}",
        )

    return False, 0.0, f"unknown task_id={task_id} ({category})"


def parse_vllm_startup_logs(log_text: str) -> StartupLogMetrics:
    """Parse real vLLM V1 startup log lines for weight memory, load time, and KV capacity."""
    metrics = StartupLogMetrics()

    # Format A: "Model loading took 8.81 GiB memory and 10.42 seconds"
    m_a = re.search(
        r"Model loading took\s+([0-9.]+)\s+GiB(?:\s+memory)?\s+and\s+([0-9.]+)\s+seconds",
        log_text,
    )
    # Format B: "Model loading took 10.42 seconds and 8.81 GiB memory"
    m_b = re.search(
        r"Model loading took\s+([0-9.]+)\s+seconds\s+and\s+([0-9.]+)\s+GiB",
        log_text,
    )
    if m_a:
        metrics.model_memory_gib_per_gpu = float(m_a.group(1))
        metrics.model_load_time_s = float(m_a.group(2))
    elif m_b:
        metrics.model_load_time_s = float(m_b.group(1))
        metrics.model_memory_gib_per_gpu = float(m_b.group(2))

    # Available KV cache memory: "Available KV cache memory: 6.12 GiB"
    m_kv_mem = re.search(r"Available KV cache memory:\s*([0-9.]+)\s+GiB", log_text)
    if m_kv_mem:
        metrics.kv_cache_gib = float(m_kv_mem.group(1))

    # "GPU KV cache size: 145,920 tokens"
    m_kv_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s+tokens", log_text)
    if m_kv_tok:
        metrics.kv_cache_tokens = int(m_kv_tok.group(1).replace(",", ""))

    # "Maximum concurrency for 4,096 tokens per request: 35.62x"
    m_conc = re.search(
        r"Maximum concurrency for\s+([0-9,]+)\s+tokens per request:\s*([0-9.]+)x",
        log_text,
    )
    if m_conc:
        metrics.max_concurrency_len = int(m_conc.group(1).replace(",", ""))
        metrics.max_concurrency = float(m_conc.group(2))

    # "Graph capturing finished in 8 secs"
    m_cg = re.search(r"Graph capturing finished in\s+([0-9.]+)\s+secs?", log_text)
    if m_cg:
        metrics.cuda_graph_capture_s = float(m_cg.group(1))

    # Hybrid Mamba / GDN note if present
    m_mamba = re.search(r"(Mamba[^\n]*cache[^\n]*)", log_text, flags=re.IGNORECASE)
    if m_mamba:
        metrics.mamba_cache_note = m_mamba.group(1).strip()

    return metrics


def _run_worker(config_path: Path) -> None:
    """Subprocess entrypoint: run one isolated vLLM configuration and dump JSON metrics."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    out_path = Path(cfg["out_json"])

    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm_kwargs: dict[str, Any] = {
        "model": cfg["model_path"],
        "tensor_parallel_size": int(cfg["tp_size"]),
        "dtype": "bfloat16",
        "max_model_len": int(cfg["max_model_len"]),
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "disable_log_stats": True,
    }
    llm = LLM(**llm_kwargs)

    # Warmup CUDA Graphs & BitLoom fused kernels
    warm_params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate([_format_qwen_chat_prompt("Say ready.")], warm_params, use_tqdm=False)

    # 1. Throughput & latency benchmarks
    throughput_results: list[dict[str, Any]] = []
    decode_prompt = _build_short_prompts(1)
    short_b8 = _build_short_prompts(8)
    short_b32 = _build_short_prompts(32)
    med_b8 = _build_medium_prompts(8)
    med_b32 = _build_medium_prompts(32)

    bench_cases: list[tuple[str, list[str], int, int]] = [
        ("decode_b1_256", decode_prompt, 256, int(cfg.get("decode_trials", 3))),
        ("batch_b8_short64_128", short_b8, 128, int(cfg.get("batch_trials", 2))),
        ("batch_b32_short64_128", short_b32, 128, int(cfg.get("batch_trials", 2))),
        ("batch_b8_med1024_128", med_b8, 128, int(cfg.get("batch_trials", 2))),
        ("batch_b32_med1024_128", med_b32, 128, int(cfg.get("batch_trials", 2))),
    ]

    for case_name, prompts, max_toks, n_trials in bench_cases:
        sp = SamplingParams(temperature=0.0, max_tokens=max_toks, ignore_eos=True)
        elapsed_list: list[float] = []
        last_prompt_lens: list[int] = []
        last_out_tokens = 0
        for _ in range(n_trials):
            ts = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            dt = time.perf_counter() - ts
            elapsed_list.append(dt)
            last_prompt_lens = [len(o.prompt_token_ids or []) for o in outs]
            last_out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)

        med_s = statistics.median(elapsed_list)
        tok_s = last_out_tokens / med_s if med_s > 0 else 0.0
        tpot_ms = (
            (med_s * 1000.0 / last_out_tokens) if len(prompts) == 1 and last_out_tokens else None
        )
        throughput_results.append(
            asdict(
                ThroughputCaseResult(
                    name=case_name,
                    batch_size=len(prompts),
                    prompt_tokens_mean=round(statistics.mean(last_prompt_lens), 1)
                    if last_prompt_lens
                    else 0.0,
                    max_tokens=max_toks,
                    trials=n_trials,
                    median_elapsed_s=round(med_s, 4),
                    output_tokens_total=last_out_tokens,
                    output_tok_per_s=round(tok_s, 2),
                    tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                )
            )
        )

    # 2. Greedy business accuracy regression
    accuracy_results: list[dict[str, Any]] = []
    for task in _get_accuracy_tasks():
        sp = SamplingParams(temperature=0.0, max_tokens=int(task["max_tokens"]))
        outs = llm.generate([task["prompt"]], sp, use_tqdm=False)
        req_out = outs[0]
        text = req_out.outputs[0].text
        passed, score, detail = _evaluate_accuracy_task(task["task_id"], task["category"], text)
        accuracy_results.append(
            asdict(
                AccuracyTaskResult(
                    task_id=task["task_id"],
                    category=task["category"],
                    passed=passed,
                    score=round(score, 4),
                    detail=detail,
                    prompt_tokens=len(req_out.prompt_token_ids or []),
                    output_tokens=len(req_out.outputs[0].token_ids),
                    raw_output=text,
                )
            )
        )

    wall_s = time.perf_counter() - t0
    payload = {
        "mode": cfg["mode"],
        "tp_size": int(cfg["tp_size"]),
        "model_path": cfg["model_path"],
        "max_model_len": int(cfg["max_model_len"]),
        "gpu_memory_utilization": float(cfg["gpu_memory_utilization"]),
        "wall_time_s": round(wall_s, 2),
        "throughput": throughput_results,
        "accuracy": accuracy_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _pack_or_load_metrics(
    model_dir: Path,
    packed_dir: Path,
    *,
    skip_pack: bool,
    pack_time_override_s: float | None,
) -> PackMetrics:
    manifest_path = packed_dir / "pack_manifest.json"
    if skip_pack and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pack_time_s = float(pack_time_override_s or 0.0)
    else:
        from bitloom_packer.encoders.checkpoint import pack_model_dir

        t0 = time.perf_counter()
        manifest = pack_model_dir(
            model_dir,
            packed_dir,
            logical_bits=7,
            escape_target=0.18,
            use_sinq=True,
            sinq_iters=8,
            k_group=256,
            skip_embed_and_head=True,
            skip_vision=True,
            output_format="safetensors",
        )
        pack_time_s = time.perf_counter() - t0

    summary = manifest["summary"]
    src_bytes = _dir_size_bytes(model_dir)
    dst_bytes = _dir_size_bytes(packed_dir)
    orig_lin = int(summary["original_bf16_bytes"])
    pack_lin = int(summary["packed_bytes"])
    return PackMetrics(
        source_dir=str(model_dir),
        packed_dir=str(packed_dir),
        pack_time_s=round(pack_time_s, 2),
        packed_layers=int(summary["packed_layers"]),
        absorbed_layers=int(summary["absorbed_layers"]),
        unabsorbed_layers=int(summary["unabsorbed_layers"]),
        skipped_layers=int(summary["skipped_layers"]),
        passthrough_tensors=int(summary["passthrough_tensors"]),
        source_disk_gb=round(src_bytes / (1024**3), 3),
        packed_disk_gb=round(dst_bytes / (1024**3), 3),
        linear_bf16_gb=round(orig_lin / (1024**3), 3),
        linear_packed_gb=round(pack_lin / (1024**3), 3),
        linear_compression_ratio=float(summary["compression_ratio_vs_bf16"]),
        checkpoint_compression_ratio=round(src_bytes / dst_bytes, 4) if dst_bytes else 0.0,
        weighted_escape_rate=float(summary["weighted_escape_rate"]),
        weighted_bpw_esc8=float(summary["weighted_bpw_esc8"]),
        weighted_bpw_esc6=float(summary["weighted_bpw_esc6"]),
        weighted_sqnr_db=(
            float(summary["weighted_sqnr_db"])
            if summary.get("weighted_sqnr_db") is not None
            else None
        ),
        rmsnorm_zero_centered=bool(manifest.get("rmsnorm_zero_centered", False)),
    )


def _launch_isolated_run(
    *,
    mode: str,
    tp_size: int,
    model_path: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    timeout_s: int,
    decode_trials: int,
    batch_trials: int,
    log_dir: Path,
) -> ConfigRunResult:
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"bitloom_e2e_{mode}_tp{tp_size}_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "worker_cfg.json"
        out_json = Path(tmp_dir) / "worker_out.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "tp_size": tp_size,
                    "model_path": model_path,
                    "max_model_len": max_model_len,
                    "gpu_memory_utilization": gpu_memory_utilization,
                    "decode_trials": decode_trials,
                    "batch_trials": batch_trials,
                    "out_json": str(out_json),
                }
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        if tp_size == 1 and "CUDA_VISIBLE_DEVICES" not in env:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        elif tp_size == 2 and "CUDA_VISIBLE_DEVICES" not in env:
            env["CUDA_VISIBLE_DEVICES"] = "0,1"

        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-config", str(cfg_path)]
        print(f"[e2e] launching mode={mode} tp={tp_size} timeout={timeout_s}s ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_s = time.perf_counter() - t0
        log_file = log_dir / f"{mode}_tp{tp_size}.log"
        log_file.write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-40:])
            raise RuntimeError(
                f"Worker failed for mode={mode} tp={tp_size} (exit={proc.returncode}); "
                f"log saved to {log_file}\n--- tail ---\n{tail}"
            )
        if not out_json.is_file():
            raise RuntimeError(f"Worker produced no output JSON for mode={mode} tp={tp_size}")

        data = json.loads(out_json.read_text(encoding="utf-8"))
        startup = parse_vllm_startup_logs(proc.stdout)
        return ConfigRunResult(
            mode=mode,
            tp_size=tp_size,
            model_path=model_path,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            wall_time_s=round(wall_s, 2),
            startup=startup,
            throughput=[ThroughputCaseResult(**x) for x in data["throughput"]],
            accuracy=[AccuracyTaskResult(**x) for x in data["accuracy"]],
        )


def _tp_consistency(
    run_tp1: ConfigRunResult | None, run_tp2: ConfigRunResult | None
) -> list[dict[str, Any]]:
    if run_tp1 is None or run_tp2 is None:
        return []
    by_id_2 = {a.task_id: a for a in run_tp2.accuracy}
    rows: list[dict[str, Any]] = []
    for a1 in run_tp1.accuracy:
        a2 = by_id_2.get(a1.task_id)
        if a2 is None:
            continue
        exact = a1.raw_output.strip() == a2.raw_output.strip()
        both_pass = a1.passed and a2.passed
        rows.append(
            {
                "task_id": a1.task_id,
                "exact_match": exact,
                "both_pass": both_pass,
                "tp1_pass": a1.passed,
                "tp2_pass": a2.passed,
            }
        )
    return rows


def render_markdown_report(
    pack: PackMetrics,
    runs: list[ConfigRunResult],
    *,
    hardware_desc: str,
    vllm_version: str,
    torch_version: str,
) -> str:
    by_key = {(r.mode, r.tp_size): r for r in runs}

    lines: list[str] = [
        "# Qwen3.5-4B 真实 `vllm 0.34.0` 端到端基准报告（BF16 vs BitLoom `escape_int7`）",
        "",
        "## 1. 测试环境与配置",
        "",
        f"- **硬件**：{hardware_desc}",
        f"- **软件栈**：`vllm {vllm_version}`（V1 引擎 + CUDA Graph）、`torch {torch_version}`",
        (
            f"- **模型**：`{pack.source_dir}`"
            "（`Qwen3_5ForConditionalGeneration`，32 层混合 GDN + Full Attention）"
        ),
        (
            f"- **vLLM 推理配置**：`dtype=bfloat16`、`max_model_len={runs[0].max_model_len}`、"
            f"`gpu_memory_utilization={runs[0].gpu_memory_utilization}`、"
            "`enable_prefix_caching=False`、"
            '`limit_mm_per_prompt={"image": 0, "video": 0}`、`enforce_eager=False`'
            if runs
            else "- **vLLM 推理配置**：N/A"
        ),
        "",
        "## 2. 离线打包指标（`bitloom pack`, `escape_int7`）",
        "",
        "| 指标 | 实测值 |",
        "| --- | --- |",
        f"| 离线打包耗时 | {pack.pack_time_s:.2f} s |",
        (
            f"| 量化线性层数 | {pack.packed_layers} 层"
            f"（跳过 {pack.skipped_layers} 个 2D 视觉/Embedding 层） |"
        ),
        (
            f"| 跨层 SINQ 吸收 vs 阻断层 | 吸收 {pack.absorbed_layers} 层 / "
            f"阻断（保留 `.input_scale`）{pack.unabsorbed_layers} 层 |"
        ),
        f"| 零中心 RMSNorm（`1+w`）检测 | `{pack.rmsnorm_zero_centered}` |",
        (
            f"| 线性层权重体积（BF16 → Packed） | {pack.linear_bf16_gb:.3f} GiB → "
            f"{pack.linear_packed_gb:.3f} GiB（**{pack.linear_compression_ratio:.2f}×**） |"
        ),
        (
            f"| 完整 Checkpoint 磁盘体积 | {pack.source_disk_gb:.3f} GiB → "
            f"{pack.packed_disk_gb:.3f} GiB（**{pack.checkpoint_compression_ratio:.2f}×**） |"
        ),
        (
            f"| 加权平均物理 bpw（esc8 / esc6） | {pack.weighted_bpw_esc8:.4f} / "
            f"{pack.weighted_bpw_esc6:.4f} bpw"
            f"（逃逸率 {pack.weighted_escape_rate * 100:.2f}%） |"
        ),
        (
            f"| 加权平均 SQNR | {pack.weighted_sqnr_db:.2f} dB |"
            if pack.weighted_sqnr_db is not None
            else "| 加权平均 SQNR | N/A |"
        ),
        "",
        "## 3. 显存与 KV Cache 容量对比（`TP=1` & `TP=2`）",
        "",
        (
            "| 配置 | 模型显存 (GiB/卡) | 权重加载耗时 (s) | 可用 KV Cache (GiB) | "
            "KV Cache 容量 (tokens) | 最大并发倍数 | CUDA Graph 捕获 (s) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mode, tp in [("bf16", 1), ("bitloom", 1), ("bf16", 2), ("bitloom", 2)]:
        r = by_key.get((mode, tp))
        if r is None:
            continue
        s = r.startup
        label = f"{'BF16' if mode == 'bf16' else 'BitLoom esc7'} TP={tp}"
        mem_s = (
            f"{s.model_memory_gib_per_gpu:.2f}" if s.model_memory_gib_per_gpu is not None else "N/A"
        )
        load_s = f"{s.model_load_time_s:.2f}" if s.model_load_time_s is not None else "N/A"
        kv_g = f"{s.kv_cache_gib:.2f}" if s.kv_cache_gib is not None else "N/A"
        kv_t = f"{s.kv_cache_tokens:,}" if s.kv_cache_tokens is not None else "N/A"
        conc = f"{s.max_concurrency:.2f}x" if s.max_concurrency is not None else "N/A"
        cg = f"{s.cuda_graph_capture_s:.1f}" if s.cuda_graph_capture_s is not None else "N/A"
        lines.append(f"| {label} | {mem_s} | {load_s} | {kv_g} | {kv_t} | {conc} | {cg} |")

    lines.extend(
        [
            "",
            "## 4. 吞吐与延迟对比（预热后实测）",
            "",
            (
                "| 场景 | Prompt Tokens | 输出 Tokens | BF16 TP=1 | "
                "BitLoom TP=1 (加速比) | BF16 TP=2 | BitLoom TP=2 (加速比) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    case_order = [
        ("decode_b1_256", "Decode B=1 (256 tok)"),
        ("batch_b8_short64_128", "Batched B=8 Short (~64 tok, gen 128)"),
        ("batch_b32_short64_128", "Batched B=32 Short (~64 tok, gen 128)"),
        ("batch_b8_med1024_128", "Batched B=8 Med (~1024 tok, gen 128)"),
        ("batch_b32_med1024_128", "Batched B=32 Med (~1024 tok, gen 128)"),
    ]

    def _get_case(r: ConfigRunResult | None, name: str) -> ThroughputCaseResult | None:
        if r is None:
            return None
        for tc in r.throughput:
            if tc.name == name:
                return tc
        return None

    for cid, cname in case_order:
        c_b1 = _get_case(by_key.get(("bf16", 1)), cid)
        c_l1 = _get_case(by_key.get(("bitloom", 1)), cid)
        c_b2 = _get_case(by_key.get(("bf16", 2)), cid)
        c_l2 = _get_case(by_key.get(("bitloom", 2)), cid)
        ref = c_b1 or c_l1 or c_b2 or c_l2
        if ref is None:
            continue

        def _fmt_cell(c: ThroughputCaseResult | None, base: ThroughputCaseResult | None) -> str:
            if c is None:
                return "N/A"
            ratio = (
                f" ({c.output_tok_per_s / base.output_tok_per_s:.2f}×)"
                if base is not None and base.output_tok_per_s > 0
                else ""
            )
            if c.tpot_ms is not None:
                return f"{c.output_tok_per_s:.1f} tok/s / {c.tpot_ms:.2f} ms{ratio}"
            return f"{c.output_tok_per_s:.1f} tok/s / {c.median_elapsed_s:.2f}s{ratio}"

        lines.append(
            f"| {cname} | {ref.prompt_tokens_mean:.0f} | {ref.output_tokens_total} | "
            f"{_fmt_cell(c_b1, None)} | {_fmt_cell(c_l1, c_b1)} | "
            f"{_fmt_cell(c_b2, None)} | {_fmt_cell(c_l2, c_b2)} |"
        )

    lines.extend(
        [
            "",
            "## 5. 业务精度回归对照（`temperature=0.0` 贪婪解码）",
            "",
            "| 任务 | 类别 | Prompt Tok | BF16 TP=1 | BitLoom TP=1 | BF16 TP=2 | BitLoom TP=2 |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )

    task_ids = [t["task_id"] for t in _get_accuracy_tasks()]
    for tid in task_ids:
        cells: list[str] = []
        cat = ""
        ptok = 0
        for mode, tp in [("bf16", 1), ("bitloom", 1), ("bf16", 2), ("bitloom", 2)]:
            r = by_key.get((mode, tp))
            found = next((a for a in r.accuracy if a.task_id == tid), None) if r else None
            if found is None:
                cells.append("N/A")
            else:
                cat = found.category
                ptok = found.prompt_tokens
                mark = "PASS" if found.passed else "FAIL"
                cells.append(f"**{mark}** ({found.detail})")
        lines.append(f"| `{tid}` | {cat} | {ptok} | {' | '.join(cells)} |")

    # TP=1 vs TP=2 consistency table
    lines.extend(["", "### `TP=1` vs `TP=2` 贪婪解码一致性", ""])
    lines.append("| 模式 | 完全一致任务数 | 双端均 PASS 任务数 | 明细 |")
    lines.append("| --- | ---: | ---: | --- |")
    for mode in ("bf16", "bitloom"):
        cons = _tp_consistency(by_key.get((mode, 1)), by_key.get((mode, 2)))
        if not cons:
            continue
        exact_n = sum(1 for x in cons if x["exact_match"])
        pass_n = sum(1 for x in cons if x["both_pass"])
        detail = ", ".join(
            f"{x['task_id']}:{'EXACT' if x['exact_match'] else 'DIFF'}" for x in cons
        )
        label = "BF16" if mode == "bf16" else "BitLoom `escape_int7`"
        lines.append(f"| {label} | {exact_n}/{len(cons)} | {pass_n}/{len(cons)} | {detail} |")

    # Sample snippets (TP=1 BF16 vs BitLoom)
    lines.extend(["", "### 回归输出样本对照（`TP=1`: BF16 vs BitLoom `escape_int7`）", ""])
    r_b1 = by_key.get(("bf16", 1))
    r_l1 = by_key.get(("bitloom", 1))
    if r_b1 and r_l1:
        l1_map = {a.task_id: a for a in r_l1.accuracy}
        for a_bf in r_b1.accuracy:
            a_bl = l1_map.get(a_bf.task_id)
            if a_bl is None:
                continue
            lines.append(f"#### `{a_bf.task_id}` ({a_bf.category})")
            lines.append(
                f"- **BF16 TP=1** (`{'PASS' if a_bf.passed else 'FAIL'}` - {a_bf.detail}):"
            )
            lines.append("```text")
            lines.append(a_bf.raw_output.strip()[:600])
            lines.append("```")
            lines.append(
                f"- **BitLoom TP=1** (`{'PASS' if a_bl.passed else 'FAIL'}` - {a_bl.detail}):"
            )
            lines.append("```text")
            lines.append(a_bl.raw_output.strip()[:600])
            lines.append("```")
            lines.append("")

    return "\n".join(lines) + "\n"


def _detect_env_versions() -> tuple[str, str, str]:
    vllm_ver = "unknown"
    torch_ver = "unknown"
    hw = "unknown"
    try:
        import vllm

        vllm_ver = str(getattr(vllm, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        torch_ver = str(torch.__version__)
        if torch.cuda.is_available():
            cnt = torch.cuda.device_count()
            name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            hw = f"{cnt}× {name} ({mem_gb:.0f} GiB)"
    except Exception:  # noqa: BLE001
        pass
    return hw, vllm_ver, torch_ver


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end vLLM 0.34.0 benchmark comparing BF16 vs BitLoom escape_int7."
    )
    parser.add_argument("--worker-config", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--packed-dir", type=Path, default=Path(DEFAULT_PACKED_DIR))
    parser.add_argument("--skip-pack", action="store_true")
    parser.add_argument("--pack-time-s", type=float, default=None)
    parser.add_argument("--modes", type=str, default="bf16,bitloom")
    parser.add_argument("--tp-sizes", type=str, default="1,2")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--decode-trials", type=int, default=3)
    parser.add_argument("--batch-trials", type=int, default=2)
    parser.add_argument("--report-md", type=Path, default=Path(DEFAULT_REPORT_MD))
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--cleanup-packed", action="store_true")
    args = parser.parse_args()

    if args.worker_config is not None:
        _run_worker(args.worker_config)
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tp_sizes = [int(t.strip()) for t in args.tp_sizes.split(",") if t.strip()]

    pack_metrics = _pack_or_load_metrics(
        args.model_dir,
        args.packed_dir,
        skip_pack=args.skip_pack,
        pack_time_override_s=args.pack_time_s,
    )
    print(
        f"[e2e] packed={pack_metrics.packed_layers} layers "
        f"(absorbed={pack_metrics.absorbed_layers}, unabsorbed={pack_metrics.unabsorbed_layers}), "
        f"bpw_esc8={pack_metrics.weighted_bpw_esc8:.4f}, sqnr={pack_metrics.weighted_sqnr_db} dB",
        flush=True,
    )

    log_dir = args.report_md.parent / "vllm_e2e_logs"
    runs: list[ConfigRunResult] = []
    for tp in tp_sizes:
        for mode in modes:
            model_path = str(args.model_dir if mode == "bf16" else args.packed_dir)
            res = _launch_isolated_run(
                mode=mode,
                tp_size=tp,
                model_path=model_path,
                max_model_len=args.max_model_len,
                gpu_memory_utilization=args.gpu_memory_utilization,
                timeout_s=args.timeout_s,
                decode_trials=args.decode_trials,
                batch_trials=args.batch_trials,
                log_dir=log_dir,
            )
            runs.append(res)
            print(
                f"[e2e] done mode={mode} tp={tp}: mem={res.startup.model_memory_gib_per_gpu} GiB, "
                f"kv={res.startup.kv_cache_tokens} tok, wall={res.wall_time_s}s",
                flush=True,
            )

    hw, vllm_ver, torch_ver = _detect_env_versions()
    md = render_markdown_report(
        pack_metrics,
        runs,
        hardware_desc=hw,
        vllm_version=vllm_ver,
        torch_version=torch_ver,
    )
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(md, encoding="utf-8")
    print(f"[e2e] wrote report: {args.report_md}", flush=True)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(
                {
                    "hardware": hw,
                    "vllm_version": vllm_ver,
                    "torch_version": torch_ver,
                    "pack": asdict(pack_metrics),
                    "runs": [asdict(r) for r in runs],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    if args.cleanup_packed and args.packed_dir.exists():
        shutil.rmtree(args.packed_dir)
        print(f"[e2e] cleaned up {args.packed_dir}", flush=True)


if __name__ == "__main__":
    main()
