"""Startup `<2 ms` empirical compute capability micro-probe for BitLoom A-FP8 Prefill.

Implements BitLoom Gold Principle 4 (Capability Probe):
- Never hardcodes GPU SKU names to decide whether to activate A-FP8 Prefill.
- On devices with SM < 8.9 (no hardware FP8 Tensor Core), returns immediately at zero cost
  with ``supports_fp8_tc=False, prefill_mode="bf16", bf16_to_fp8_ratio=1.0``.
- On devices with SM >= 8.9, runs a lightweight compute-bound GEMM micro-probe comparing
  BF16 ``torch.mm`` vs FP8 E4M3 ``torch._scaled_mm`` under identical conditions (< 24 MiB peak
  tensor footprint, < 2 ms timed wall time) and activates ``prefill_mode="fp8"`` only when
  ``R = t_bf16 / t_fp8 >= threshold`` (default ``2.8``), proving BF16 is hardware-throttled.

All ``torch`` imports are strictly deferred so the pure-CPU workspace gate runs without PyTorch.
"""

from __future__ import annotations

import importlib.util
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_AFP8_MIN_M = 48
DEFAULT_AFP8_RATIO_THRESHOLD = 2.8
DEFAULT_AFP8_ROUTED_ENABLE = True
DEFAULT_AFP8_ROUTED_MIN_PAIRS = 256
DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT = 4.0
_VALID_PREFILL_MODES = ("auto", "bf16", "fp8")

# 2048x2048x2048 saturates 170-SM Blackwell (RTX 5090) & 128-SM Ada (RTX 4090) while keeping
# sequential peak tensor footprint at 24 MiB (3 x 2048 x 2048 x 2B) and timed wall time < 1 ms.
_PROBE_M = 2048
_PROBE_N = 2048
_PROBE_K = 2048
_PROBE_WARMUP_ITERS = 3
_PROBE_TIMED_ITERS = 5


@dataclass(frozen=True)
class DeviceCapability:
    """Empirical compute capability & Prefill routing policy for a single CUDA device."""

    compute_capability: tuple[int, int]
    supports_fp8_tc: bool
    t_bf16_ms: float
    t_fp8_ms: float
    bf16_to_fp8_ratio: float
    prefill_mode: str
    afp8_min_m: int
    probe_wall_ms: float
    afp8_routed_enable: bool = DEFAULT_AFP8_ROUTED_ENABLE
    afp8_routed_min_pairs: int = DEFAULT_AFP8_ROUTED_MIN_PAIRS
    afp8_routed_min_pairs_per_expert: float = DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT

    @property
    def sm(self) -> int:
        """Numeric compute capability (e.g. ``86`` for ``(8, 6)``, ``120`` for ``(12, 0)``)."""
        return self.compute_capability[0] * 10 + self.compute_capability[1]

    @property
    def is_bf16_throttled(self) -> bool:
        """True when device supports FP8 TC and active prefill policy selects ``fp8``."""
        return bool(self.supports_fp8_tc and self.prefill_mode == "fp8")


def should_use_dense_afp8(
    capability: DeviceCapability,
    num_tokens: int,
    *,
    shape_ok: bool = True,
) -> bool:
    """Pure-Python dense A-FP8 Prefill gate (zero host/device sync)."""
    if not shape_ok or not capability.supports_fp8_tc or capability.prefill_mode != "fp8":
        return False
    min_m = int(capability.afp8_min_m)
    return min_m > 0 and int(num_tokens) >= min_m


def should_use_routed_afp8(
    capability: DeviceCapability,
    num_pairs: int,
    num_experts: int,
    *,
    shape_ok: bool = True,
) -> bool:
    """Pure-Python routed MoE A-FP8 Prefill gate (zero host/device sync).

    Requires ALL of:
    - ``shape_ok`` and ``capability.supports_fp8_tc`` and ``capability.prefill_mode == "fp8"``
    - ``capability.afp8_routed_enable`` is True
    - ``num_pairs >= capability.afp8_routed_min_pairs``
    - ``num_pairs / max(num_experts, 1) >= capability.afp8_routed_min_pairs_per_expert``
    """
    if (
        not shape_ok
        or not capability.supports_fp8_tc
        or capability.prefill_mode != "fp8"
        or not capability.afp8_routed_enable
    ):
        return False
    p = int(num_pairs)
    min_pairs = int(capability.afp8_routed_min_pairs)
    if min_pairs < 1 or p < min_pairs:
        return False
    e_eff = max(int(num_experts), 1)
    return (float(p) / float(e_eff)) >= float(capability.afp8_routed_min_pairs_per_expert)


# Process-level per-device cache keyed by
# (device_key, eff_mode, afp8_min_m, ratio_threshold,
#  afp8_routed_enable, afp8_routed_min_pairs, afp8_routed_min_pairs_per_expert).
_CACHE_LOCK = threading.Lock()
_CAPABILITY_CACHE: dict[tuple[str, str, int, float, bool, int, float], DeviceCapability] = {}
_CACHE_EPOCH: int = 0


def capability_cache_epoch() -> int:
    """Return monotonically increasing epoch incremented by ``clear_capability_cache``."""
    return _CACHE_EPOCH


def clear_capability_cache() -> None:
    """Clear the process-level device capability probe cache."""
    global _CACHE_EPOCH
    with _CACHE_LOCK:
        _CAPABILITY_CACHE.clear()
        _CACHE_EPOCH += 1


def _parse_prefill_mode(force_mode: str | None) -> str:
    if force_mode is not None:
        raw = force_mode
    elif "BITLOOM_PREFILL_MODE" in os.environ:
        raw = os.environ["BITLOOM_PREFILL_MODE"]
    else:
        raw_alias = os.environ.get("VLLM_BITLOOM_AFP8_PREFILL", "").strip().lower()
        if raw_alias in ("1", "true", "yes", "on", "fp8"):
            raw = "fp8"
        elif raw_alias in ("0", "false", "no", "off", "bf16"):
            raw = "bf16"
        else:
            raw = "auto"
    mode = str(raw).strip().lower()
    if mode not in _VALID_PREFILL_MODES:
        raise ValueError(f"Invalid prefill mode {raw!r}; expected one of {_VALID_PREFILL_MODES}")
    return mode


def _parse_afp8_min_m() -> int:
    raw = os.environ.get("BITLOOM_AFP8_MIN_M")
    if raw is None or not raw.strip():
        return DEFAULT_AFP8_MIN_M
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid BITLOOM_AFP8_MIN_M={raw!r}; expected a positive integer"
        ) from exc
    if val < 1:
        raise ValueError(f"BITLOOM_AFP8_MIN_M must be >= 1, got {val}")
    return val


def _parse_ratio_threshold() -> float:
    raw = os.environ.get("BITLOOM_AFP8_RATIO_THRESHOLD")
    if raw is None or not raw.strip():
        return DEFAULT_AFP8_RATIO_THRESHOLD
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid BITLOOM_AFP8_RATIO_THRESHOLD={raw!r}; expected a positive float"
        ) from exc
    if val <= 0.0:
        raise ValueError(f"BITLOOM_AFP8_RATIO_THRESHOLD must be > 0, got {val}")
    return val


def _parse_afp8_routed_enable() -> bool:
    raw = os.environ.get("BITLOOM_AFP8_ROUTED_ENABLE")
    if raw is None or not raw.strip():
        return DEFAULT_AFP8_ROUTED_ENABLE
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid BITLOOM_AFP8_ROUTED_ENABLE={raw!r}; expected boolean (1/0, true/false)"
    )


def _parse_afp8_routed_min_pairs() -> int:
    raw = os.environ.get("BITLOOM_AFP8_ROUTED_MIN_PAIRS")
    if raw is None or not raw.strip():
        return DEFAULT_AFP8_ROUTED_MIN_PAIRS
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid BITLOOM_AFP8_ROUTED_MIN_PAIRS={raw!r}; expected a positive integer"
        ) from exc
    if val < 1:
        raise ValueError(f"BITLOOM_AFP8_ROUTED_MIN_PAIRS must be >= 1, got {val}")
    return val


def _parse_afp8_routed_min_pairs_per_expert() -> float:
    raw = os.environ.get("BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT")
    if raw is None or not raw.strip():
        return DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT={raw!r}; "
            "expected a non-negative finite float"
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT must be a finite float >= 0, got {val}"
        )
    return val


def _supports_fp8_tc_cc(cc: tuple[int, int]) -> bool:
    major, minor = cc
    return major > 8 or (major == 8 and minor >= 9)


def _resolve_device_key_and_cc(device: Any) -> tuple[str, tuple[int, int], Any | None]:
    """Return ``(cache_key, compute_capability, torch_device_or_none)`` without eager GPU work."""
    if importlib.util.find_spec("torch") is None:
        return "cpu", (0, 0), None

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return "cpu", (0, 0), None

    if device is None:
        dev_idx = int(torch.cuda.current_device())
        torch_dev = torch.device("cuda", dev_idx)
    else:
        torch_dev = torch.device(device)
        if torch_dev.type != "cuda":
            return str(torch_dev), (0, 0), None
        dev_idx = (
            int(torch.cuda.current_device()) if torch_dev.index is None else int(torch_dev.index)
        )
        torch_dev = torch.device("cuda", dev_idx)

    major, minor = torch.cuda.get_device_capability(dev_idx)
    return f"cuda:{dev_idx}", (int(major), int(minor)), torch_dev


def _run_cuda_micro_probe(torch_dev: Any) -> tuple[float, float, float]:
    """Measure ``(t_bf16_ms, t_fp8_ms, probe_wall_ms)`` on ``torch_dev`` (SM >= 8.9)."""
    import torch  # noqa: PLC0415

    if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return 0.0, 0.0, 0.0

    with torch.cuda.device(torch_dev), torch.no_grad():
        # Stage 1: BF16 GEMM (peak 24 MiB: a16 + b16 + out16 = 3 * 8 MiB)
        a16 = torch.empty((_PROBE_M, _PROBE_K), device=torch_dev, dtype=torch.bfloat16).fill_(0.01)
        b16 = (
            torch.empty((_PROBE_N, _PROBE_K), device=torch_dev, dtype=torch.bfloat16)
            .fill_(0.01)
            .t()
        )
        out16 = torch.empty((_PROBE_M, _PROBE_N), device=torch_dev, dtype=torch.bfloat16)
        for _ in range(_PROBE_WARMUP_ITERS):
            torch.mm(a16, b16, out=out16)
        torch.cuda.synchronize(torch_dev)

        s1 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t_wall_bf16_0 = time.perf_counter()
        s1.record()
        for _ in range(_PROBE_TIMED_ITERS):
            torch.mm(a16, b16, out=out16)
        e1.record()
        torch.cuda.synchronize(torch_dev)
        wall_bf16_ms = (time.perf_counter() - t_wall_bf16_0) * 1000.0
        t_bf16_ms = float(s1.elapsed_time(e1)) / float(_PROBE_TIMED_ITERS)
        del a16, b16

        # Stage 2: FP8 E4M3 GEMM reusing `out16` (peak 16 MiB, zero per-iter output allocation)
        a8 = (
            torch.empty((_PROBE_M, _PROBE_K), device=torch_dev, dtype=torch.uint8)
            .fill_(0x38)
            .view(torch.float8_e4m3fn)
        )
        b8 = (
            torch.empty((_PROBE_N, _PROBE_K), device=torch_dev, dtype=torch.uint8)
            .fill_(0x38)
            .view(torch.float8_e4m3fn)
            .t()
        )
        sa = torch.ones((1,), device=torch_dev, dtype=torch.float32)
        sb = torch.ones((1,), device=torch_dev, dtype=torch.float32)

        use_out_arg = True
        try:
            torch._scaled_mm(
                a8,
                b8,
                scale_a=sa,
                scale_b=sb,
                out_dtype=torch.bfloat16,
                out=out16,
            )
        except TypeError:
            use_out_arg = False

        for _ in range(_PROBE_WARMUP_ITERS):
            if use_out_arg:
                torch._scaled_mm(
                    a8,
                    b8,
                    scale_a=sa,
                    scale_b=sb,
                    out_dtype=torch.bfloat16,
                    out=out16,
                )
            else:
                _ = torch._scaled_mm(
                    a8,
                    b8,
                    scale_a=sa,
                    scale_b=sb,
                    out_dtype=torch.bfloat16,
                )
        torch.cuda.synchronize(torch_dev)

        s2 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        t_wall_fp8_0 = time.perf_counter()
        s2.record()
        for _ in range(_PROBE_TIMED_ITERS):
            if use_out_arg:
                torch._scaled_mm(
                    a8,
                    b8,
                    scale_a=sa,
                    scale_b=sb,
                    out_dtype=torch.bfloat16,
                    out=out16,
                )
            else:
                _ = torch._scaled_mm(
                    a8,
                    b8,
                    scale_a=sa,
                    scale_b=sb,
                    out_dtype=torch.bfloat16,
                )
        e2.record()
        torch.cuda.synchronize(torch_dev)
        wall_fp8_ms = (time.perf_counter() - t_wall_fp8_0) * 1000.0
        t_fp8_ms = float(s2.elapsed_time(e2)) / float(_PROBE_TIMED_ITERS)
        del a8, b8, out16, sa, sb

    return t_bf16_ms, t_fp8_ms, wall_bf16_ms + wall_fp8_ms


def _decide_capability(
    cc: tuple[int, int],
    *,
    eff_mode: str,
    afp8_min_m: int,
    ratio_threshold: float,
    benchmark_fn: Callable[[], tuple[float, float, float]] | None,
    afp8_routed_enable: bool = DEFAULT_AFP8_ROUTED_ENABLE,
    afp8_routed_min_pairs: int = DEFAULT_AFP8_ROUTED_MIN_PAIRS,
    afp8_routed_min_pairs_per_expert: float = DEFAULT_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT,
) -> DeviceCapability:
    supports_fp8 = _supports_fp8_tc_cc(cc)
    if not supports_fp8:
        return DeviceCapability(
            compute_capability=cc,
            supports_fp8_tc=False,
            t_bf16_ms=0.0,
            t_fp8_ms=0.0,
            bf16_to_fp8_ratio=1.0,
            prefill_mode="bf16",
            afp8_min_m=afp8_min_m,
            probe_wall_ms=0.0,
            afp8_routed_enable=afp8_routed_enable,
            afp8_routed_min_pairs=afp8_routed_min_pairs,
            afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
        )

    if eff_mode == "bf16":
        return DeviceCapability(
            compute_capability=cc,
            supports_fp8_tc=True,
            t_bf16_ms=0.0,
            t_fp8_ms=0.0,
            bf16_to_fp8_ratio=1.0,
            prefill_mode="bf16",
            afp8_min_m=afp8_min_m,
            probe_wall_ms=0.0,
            afp8_routed_enable=afp8_routed_enable,
            afp8_routed_min_pairs=afp8_routed_min_pairs,
            afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
        )

    if eff_mode == "fp8":
        return DeviceCapability(
            compute_capability=cc,
            supports_fp8_tc=True,
            t_bf16_ms=0.0,
            t_fp8_ms=0.0,
            bf16_to_fp8_ratio=ratio_threshold,
            prefill_mode="fp8",
            afp8_min_m=afp8_min_m,
            probe_wall_ms=0.0,
            afp8_routed_enable=afp8_routed_enable,
            afp8_routed_min_pairs=afp8_routed_min_pairs,
            afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
        )

    if benchmark_fn is None:
        return DeviceCapability(
            compute_capability=cc,
            supports_fp8_tc=True,
            t_bf16_ms=0.0,
            t_fp8_ms=0.0,
            bf16_to_fp8_ratio=1.0,
            prefill_mode="bf16",
            afp8_min_m=afp8_min_m,
            probe_wall_ms=0.0,
            afp8_routed_enable=afp8_routed_enable,
            afp8_routed_min_pairs=afp8_routed_min_pairs,
            afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
        )

    t_bf16_ms, t_fp8_ms, probe_wall_ms = benchmark_fn()
    if t_bf16_ms <= 0.0 or t_fp8_ms <= 0.0:
        return DeviceCapability(
            compute_capability=cc,
            supports_fp8_tc=True,
            t_bf16_ms=max(0.0, float(t_bf16_ms)),
            t_fp8_ms=max(0.0, float(t_fp8_ms)),
            bf16_to_fp8_ratio=1.0,
            prefill_mode="bf16",
            afp8_min_m=afp8_min_m,
            probe_wall_ms=max(0.0, float(probe_wall_ms)),
            afp8_routed_enable=afp8_routed_enable,
            afp8_routed_min_pairs=afp8_routed_min_pairs,
            afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
        )

    ratio = float(t_bf16_ms) / float(t_fp8_ms)
    prefill_mode = "fp8" if ratio >= ratio_threshold else "bf16"
    return DeviceCapability(
        compute_capability=cc,
        supports_fp8_tc=True,
        t_bf16_ms=float(t_bf16_ms),
        t_fp8_ms=float(t_fp8_ms),
        bf16_to_fp8_ratio=ratio,
        prefill_mode=prefill_mode,
        afp8_min_m=afp8_min_m,
        probe_wall_ms=float(probe_wall_ms),
        afp8_routed_enable=afp8_routed_enable,
        afp8_routed_min_pairs=afp8_routed_min_pairs,
        afp8_routed_min_pairs_per_expert=afp8_routed_min_pairs_per_expert,
    )


def probe_device_capability(
    device: Any = None,
    force_mode: str | None = None,
    *,
    _mock_compute_capability: tuple[int, int] | None = None,
    _mock_timings_ms: tuple[float, float] | tuple[float, float, float] | None = None,
    _probe_fn: Callable[[Any], tuple[float, float, float]] | None = None,
) -> DeviceCapability:
    """Empirically probe whether ``device`` should enable A-FP8 Prefill (process-cached).

    Environment variables:
    - ``BITLOOM_PREFILL_MODE``: ``auto`` (default) | ``bf16`` | ``fp8``
    - ``BITLOOM_AFP8_MIN_M``: minimum dense batch tokens to switch from WxA16 to A-FP8
      (default ``48``)
    - ``BITLOOM_AFP8_RATIO_THRESHOLD``: minimum ``t_bf16 / t_fp8`` ratio to activate A-FP8
      in ``auto`` mode (default ``2.8``)
    - ``BITLOOM_AFP8_ROUTED_ENABLE``: ``1`` (default) | ``0`` toggle for routed MoE A-FP8
      (dense A-FP8 remains unaffected)
    - ``BITLOOM_AFP8_ROUTED_MIN_PAIRS``: minimum routed ``token * top_k`` pairs ``P`` to
      activate routed MoE A-FP8 (default ``256``)
    - ``BITLOOM_AFP8_ROUTED_MIN_PAIRS_PER_EXPERT``: minimum average pairs per expert
      ``P / max(E, 1)`` to activate routed MoE A-FP8 (default ``4.0``)

    Pure-CPU unit tests may inject ``_mock_compute_capability`` and ``_mock_timings_ms`` (or
    ``_probe_fn``) to deterministically exercise every branch without a GPU or PyTorch.
    """
    eff_mode = _parse_prefill_mode(force_mode)
    afp8_min_m = _parse_afp8_min_m()
    ratio_threshold = _parse_ratio_threshold()
    routed_enable = _parse_afp8_routed_enable()
    routed_min_pairs = _parse_afp8_routed_min_pairs()
    routed_min_pairs_per_expert = _parse_afp8_routed_min_pairs_per_expert()

    # Pure-CPU mock injection path (never pollutes the global GPU cache).
    if (
        _mock_compute_capability is not None
        or _mock_timings_ms is not None
        or _probe_fn is not None
    ):
        cc = _mock_compute_capability if _mock_compute_capability is not None else (0, 0)
        bench_fn: Callable[[], tuple[float, float, float]] | None = None
        if _probe_fn is not None:
            bench_fn = lambda: _probe_fn(device)  # noqa: E731
        elif _mock_timings_ms is not None:
            if len(_mock_timings_ms) == 2:
                t16, t8 = float(_mock_timings_ms[0]), float(_mock_timings_ms[1])
                wall = t16 + t8
            else:
                t16, t8, wall = (
                    float(_mock_timings_ms[0]),
                    float(_mock_timings_ms[1]),
                    float(_mock_timings_ms[2]),
                )
            bench_fn = lambda: (t16, t8, wall)  # noqa: E731
        return _decide_capability(
            cc,
            eff_mode=eff_mode,
            afp8_min_m=afp8_min_m,
            ratio_threshold=ratio_threshold,
            benchmark_fn=bench_fn,
            afp8_routed_enable=routed_enable,
            afp8_routed_min_pairs=routed_min_pairs,
            afp8_routed_min_pairs_per_expert=routed_min_pairs_per_expert,
        )

    dev_key, cc, torch_dev = _resolve_device_key_and_cc(device)
    cache_key = (
        dev_key,
        eff_mode,
        afp8_min_m,
        ratio_threshold,
        routed_enable,
        routed_min_pairs,
        routed_min_pairs_per_expert,
    )

    # Lock-free fast read (atomic under CPython GIL and safe if ever traced by Dynamo).
    cached = _CAPABILITY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _CACHE_LOCK:
        cached = _CAPABILITY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Guard against launching probe kernels / host syncs during CUDA Graph capture or FakeTensor.
    if torch_dev is not None and _supports_fp8_tc_cc(cc) and eff_mode == "auto":
        import torch  # noqa: PLC0415

        in_fake_mode = False
        try:
            from torch.utils._python_dispatch import _get_current_dispatch_mode  # noqa: PLC0415

            in_fake_mode = _get_current_dispatch_mode() is not None
        except Exception:
            in_fake_mode = False

        with torch.cuda.device(torch_dev):
            capturing = torch.cuda.is_current_stream_capturing()

        if capturing or in_fake_mode:
            return DeviceCapability(
                compute_capability=cc,
                supports_fp8_tc=True,
                t_bf16_ms=0.0,
                t_fp8_ms=0.0,
                bf16_to_fp8_ratio=1.0,
                prefill_mode="bf16",
                afp8_min_m=afp8_min_m,
                probe_wall_ms=0.0,
                afp8_routed_enable=routed_enable,
                afp8_routed_min_pairs=routed_min_pairs,
                afp8_routed_min_pairs_per_expert=routed_min_pairs_per_expert,
            )

    bench_fn_gpu: Callable[[], tuple[float, float, float]] | None = (
        (lambda: _run_cuda_micro_probe(torch_dev)) if torch_dev is not None else None
    )
    result = _decide_capability(
        cc,
        eff_mode=eff_mode,
        afp8_min_m=afp8_min_m,
        ratio_threshold=ratio_threshold,
        benchmark_fn=bench_fn_gpu,
        afp8_routed_enable=routed_enable,
        afp8_routed_min_pairs=routed_min_pairs,
        afp8_routed_min_pairs_per_expert=routed_min_pairs_per_expert,
    )
    with _CACHE_LOCK:
        _CAPABILITY_CACHE[cache_key] = result
    return result
