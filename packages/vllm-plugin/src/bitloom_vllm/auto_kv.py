"""Pure-Python sizing formulas and per-GPU startup lock for BitLoom Auto-KV.

Provides the single source of truth used by the thin ``vllm-bitloom`` fork
when ``VLLM_BITLOOM_AUTO_KV`` is enabled:

- ``fill`` (or ``1``): commit all post-warmup physical VRAM after reserving
  ``max(transient_peak, torch_reserve_growth) + hard_margin + reserve``.
- ``fit``: allocate only the exact minimum KV blocks required by
  ``max_num_seqs * max_model_len`` (plus the mandatory null block), leaving
  remaining VRAM untouched for sibling services on the same GPU.
- ``share:<p>/<q>``: take ``p / q`` of the post-warmup allocatable KV pool,
  allowing multi-service coexistence without manual utilization fractions.
- ``GpuStartupLock``: cross-process ``fcntl.flock`` keyed by physical GPU UUID
  so concurrent container startups on the same GPU serialize cleanly.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

AUTO_KV_ENV = "VLLM_BITLOOM_AUTO_KV"
AUTO_KV_MARGIN_ENV = "VLLM_BITLOOM_AUTO_KV_MARGIN_MIB"
AUTO_KV_RESERVE_ENV = "VLLM_BITLOOM_AUTO_KV_RESERVE_MIB"
GPU_LOCK_DIR_ENV = "VLLM_BITLOOM_GPU_LOCK_DIR"
AUTO_KV_LOCK_DIR_ENV = "VLLM_BITLOOM_AUTO_KV_LOCK_DIR"
PROMPT_LOGPROB_CHUNK_ENV = "VLLM_BITLOOM_PROMPT_LOGPROB_CHUNK_SIZE"

DEFAULT_AUTO_KV_MARGIN_MIB = 512
MIN_AUTO_KV_MARGIN_MIB = 128
DEFAULT_PROMPT_LOGPROB_CHUNK_SIZE = 1024
AUTO_KV_PROMPT_LOGPROB_CHUNK_SIZE = 512

_DISABLED_VALUES = frozenset({"", "0", "false", "off", "none"})
_MIB = 1 << 20
_GIB = 1 << 30
DEFAULT_HOST_RESERVE_RATIO = 0.15
DEFAULT_HOST_MIN_RESERVE_BYTES = 8 * _GIB
DEFAULT_MIN_KV_L2_FLOOR_BYTES = 4 * _GIB
DEFAULT_MIN_KV_L2_USABLE_RATIO = 0.25


def _cdiv(num: int, den: int) -> int:
    return (num + den - 1) // den


@dataclass(frozen=True)
class AutoKVConfig:
    """Validated configuration for ``VLLM_BITLOOM_AUTO_KV``."""

    mode: Literal["fill", "fit", "share"]
    share_num: int = 1
    share_den: int = 1
    margin_bytes: int = DEFAULT_AUTO_KV_MARGIN_MIB * _MIB
    reserve_bytes: int = 0

    @property
    def mode_tag(self) -> str:
        if self.mode == "share":
            return f"share:{self.share_num}/{self.share_den}"
        return self.mode


def is_auto_kv_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Fast check for whether ``VLLM_BITLOOM_AUTO_KV`` is active."""
    source = os.environ if env is None else env
    return source.get(AUTO_KV_ENV, "").strip().lower() not in _DISABLED_VALUES


def parse_auto_kv_config(env: Mapping[str, str] | None = None) -> AutoKVConfig | None:
    """Parse and validate ``VLLM_BITLOOM_AUTO_KV*`` environment variables.

    Returns ``None`` when ``VLLM_BITLOOM_AUTO_KV`` is unset or disabled,
    preserving 100% native vLLM behavior.
    """
    source = os.environ if env is None else env
    raw = source.get(AUTO_KV_ENV, "").strip().lower()
    if raw in _DISABLED_VALUES:
        return None

    mode: Literal["fill", "fit", "share"]
    share_num, share_den = 1, 1
    if raw in ("fill", "1", "true"):
        mode = "fill"
    elif raw == "fit":
        mode = "fit"
    elif raw.startswith("share:"):
        frac = raw.split(":", 1)[1].strip()
        parts = frac.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid {AUTO_KV_ENV} share spec {raw!r}; expected share:<p>/<q>")
        try:
            share_num = int(parts[0].strip())
            share_den = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid {AUTO_KV_ENV} share spec {raw!r}; p and q must be integers"
            ) from exc
        if not (0 < share_num <= share_den):
            raise ValueError(f"Invalid {AUTO_KV_ENV}={raw!r}; share:<p>/<q> requires 0 < p <= q")
        mode = "share"
    else:
        raise ValueError(f"Invalid {AUTO_KV_ENV}={raw!r}; expected fill, fit, or share:<p>/<q>")

    raw_margin = source.get(AUTO_KV_MARGIN_ENV, "").strip()
    try:
        margin_mib = float(raw_margin) if raw_margin else float(DEFAULT_AUTO_KV_MARGIN_MIB)
    except ValueError as exc:
        raise ValueError(f"Invalid {AUTO_KV_MARGIN_ENV}={raw_margin!r}") from exc
    if not math.isfinite(margin_mib) or margin_mib < MIN_AUTO_KV_MARGIN_MIB:
        raise ValueError(
            f"{AUTO_KV_MARGIN_ENV} must be >= {MIN_AUTO_KV_MARGIN_MIB} MiB, got {margin_mib}"
        )

    raw_reserve = source.get(AUTO_KV_RESERVE_ENV, "").strip()
    try:
        reserve_mib = float(raw_reserve) if raw_reserve else 0.0
    except ValueError as exc:
        raise ValueError(f"Invalid {AUTO_KV_RESERVE_ENV}={raw_reserve!r}") from exc
    if not math.isfinite(reserve_mib) or reserve_mib < 0.0:
        raise ValueError(f"{AUTO_KV_RESERVE_ENV} must be >= 0 MiB, got {reserve_mib}")

    return AutoKVConfig(
        mode=mode,
        share_num=share_num,
        share_den=share_den,
        margin_bytes=int(round(margin_mib * _MIB)),
        reserve_bytes=int(round(reserve_mib * _MIB)),
    )


def resolve_prompt_logprob_chunk_size(env: Mapping[str, str] | None = None) -> int:
    """Resolve ``PromptLogprobsWorker`` chunk size from environment."""
    source = os.environ if env is None else env
    raw = source.get(PROMPT_LOGPROB_CHUNK_ENV, "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid {PROMPT_LOGPROB_CHUNK_ENV}={raw!r}") from exc
        if val <= 0:
            raise ValueError(f"{PROMPT_LOGPROB_CHUNK_ENV} must be > 0, got {val}")
        return val
    if is_auto_kv_enabled(source):
        return AUTO_KV_PROMPT_LOGPROB_CHUNK_SIZE
    return DEFAULT_PROMPT_LOGPROB_CHUNK_SIZE


def compute_auto_kv_available_bytes(
    *,
    free_memory: int,
    committed_bytes: int,
    transient_peak_bytes: int,
    torch_reserve_growth_bytes: int,
    config: AutoKVConfig,
    sibling_allocated_kv_bytes: int = 0,
) -> int:
    """Compute post-warmup physical KV byte budget under Auto-KV.

    For ``fill`` and ``fit``, returns the full allocatable physical pool
    (``fit`` then clamps the block count to ``max_num_seqs * blocks_per_req``).
    For ``share:<p>/<q>``, reconstructs the shared pool across live ``share``
    peers on the same GPU (``pool_now + sibling_allocated_kv_bytes``) so
    sequential service startups get consistent ``p / q`` shares (e.g. ``4:4``
    instead of ``4:2`` for two ``share:1/2`` services), clamped to ``pool_now``.
    """
    headroom = max(int(free_memory), 0) + max(int(committed_bytes), 0)
    peak = max(int(transient_peak_bytes), int(torch_reserve_growth_bytes), 0)
    pool_now = max(headroom - peak - config.margin_bytes - config.reserve_bytes, 0)
    if config.mode == "share":
        reconstructed_pool = pool_now + max(int(sibling_allocated_kv_bytes), 0)
        target = (reconstructed_pool * config.share_num) // config.share_den
        return min(target, pool_now)
    return pool_now


def compute_fit_kv_blocks(
    *,
    max_num_seqs: int,
    blocks_per_request: int,
    include_null_block: bool = True,
) -> int:
    """Compute exact minimum KV blocks for ``fit`` mode."""
    if max_num_seqs <= 0:
        raise ValueError(f"max_num_seqs must be > 0, got {max_num_seqs}")
    if blocks_per_request <= 0:
        raise ValueError(f"blocks_per_request must be > 0, got {blocks_per_request}")
    return max_num_seqs * blocks_per_request + (1 if include_null_block else 0)


def compute_fit_kv_blocks_uniform(
    *,
    max_num_seqs: int,
    max_model_len: int,
    block_size: int,
    num_groups: int = 1,
    include_null_block: bool = True,
) -> int:
    """Compute exact minimum KV blocks for uniform-attention models in ``fit`` mode."""
    if max_model_len <= 0:
        raise ValueError(f"max_model_len must be > 0, got {max_model_len}")
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    if num_groups <= 0:
        raise ValueError(f"num_groups must be > 0, got {num_groups}")
    blocks_per_req = _cdiv(max_model_len, block_size) * num_groups
    return compute_fit_kv_blocks(
        max_num_seqs=max_num_seqs,
        blocks_per_request=blocks_per_req,
        include_null_block=include_null_block,
    )


def compute_fit_kv_blocks_from_vllm(
    vllm_config: Any,
    kv_cache_config: Any,
) -> int | None:
    """Derive exact ``fit`` KV blocks from vLLM's grouped KV cache specs."""
    groups = getattr(kv_cache_config, "kv_cache_groups", None)
    if not groups:
        return None
    blocks_per_req = 0
    for group in groups:
        if getattr(group, "host_resident", False):
            continue
        spec = group.kv_cache_spec
        if hasattr(spec, "max_memory_usage_pages"):
            blocks_per_req += int(spec.max_memory_usage_pages(vllm_config))
        else:
            blocks_per_req += _cdiv(
                int(spec.max_memory_usage_bytes(vllm_config)),
                int(spec.page_size_bytes),
            )
    if blocks_per_req <= 0:
        return None
    max_num_seqs = max(int(vllm_config.scheduler_config.max_num_seqs), 1)
    return compute_fit_kv_blocks(
        max_num_seqs=max_num_seqs,
        blocks_per_request=blocks_per_req,
        include_null_block=True,
    )


def compute_auto_kv_torch_limit(
    *,
    memory_reserved: int,
    free_memory: int,
    kv_growth_bytes: int,
    mm_ipc_reserved_bytes: int,
    transient_peak_bytes: int,
    torch_reserve_growth_bytes: int,
    config: AutoKVConfig,
    non_torch_reserve_cap_bytes: int = 512 * _MIB,
) -> int:
    """Compute PyTorch caching-allocator ceiling after KV commit.

    Splits ``config.margin_bytes`` between non-torch CUDA/driver scratch
    (``min(non_torch_reserve_cap_bytes, margin // 2)``) and dynamic PyTorch
    slack above the measured peak. In ``fit`` / ``share`` modes, also caps
    PyTorch strictly to its own ``peak + torch_margin`` so it never creeps
    into VRAM left for sibling processes.
    """
    peak = max(int(transient_peak_bytes), int(torch_reserve_growth_bytes), 0)
    non_torch_reserve = min(int(non_torch_reserve_cap_bytes), config.margin_bytes // 2)
    torch_margin = config.margin_bytes - non_torch_reserve
    physical_left = (
        int(free_memory)
        - int(kv_growth_bytes)
        - max(int(mm_ipc_reserved_bytes), 0)
        - config.reserve_bytes
        - non_torch_reserve
    )
    torch_headroom = max(min(physical_left, peak + torch_margin), 0)
    return max(int(memory_reserved), 0) + torch_headroom


def _sanitize_gpu_id(gpu_id: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(gpu_id))
    return safe or "0"


def resolve_gpu_lock_dir(
    lock_dir: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve shared cross-container GPU lock & ledger directory.

    Precedence: explicit ``lock_dir`` -> ``VLLM_BITLOOM_GPU_LOCK_DIR`` ->
    legacy ``VLLM_BITLOOM_AUTO_KV_LOCK_DIR`` -> ``/tmp``.
    """
    if lock_dir is not None and str(lock_dir).strip():
        return str(lock_dir).strip()
    source = os.environ if env is None else env
    for var in (GPU_LOCK_DIR_ENV, AUTO_KV_LOCK_DIR_ENV):
        val = source.get(var, "").strip()
        if val:
            return val
    return "/tmp"


def resolve_physical_gpu_id(
    device: Any,
    env: Mapping[str, str] | None = None,
) -> tuple[str, bool]:
    """Resolve a stable physical GPU UUID for ``device``, returning ``(gpu_id, is_uuid)``."""
    direct_uuid = getattr(device, "uuid", None)
    if direct_uuid is not None and str(direct_uuid).strip():
        return str(direct_uuid).strip(), True

    try:
        import torch

        prop_uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        if prop_uuid is not None and str(prop_uuid).strip():
            return str(prop_uuid).strip(), True
    except Exception:
        pass

    idx = device if isinstance(device, int) else getattr(device, "index", None)
    logical_idx = 0 if idx is None else int(idx)
    source = os.environ if env is None else env
    visible = source.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if 0 <= logical_idx < len(tokens) and tokens[logical_idx].startswith(("GPU-", "MIG-")):
            return tokens[logical_idx], True

    return f"idx{logical_idx}", False


def _read_proc_start_ticks(pid: int) -> int | None:
    """Read Linux ``/proc/<pid>/stat`` field 22 (``starttime``) to detect PID recycling."""
    if pid <= 0:
        return None
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 2 :].split()
        if len(fields) > 19:
            return int(fields[19])
    except (OSError, ValueError):
        pass
    return None


def _default_is_pid_alive(pid: int, expected_start_ticks: int | None = None) -> bool:
    if pid <= 0:
        return False
    if pid != os.getpid():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        except OSError:
            return False
    if expected_start_ticks is not None:
        cur_ticks = _read_proc_start_ticks(pid)
        if cur_ticks is not None and cur_ticks != expected_start_ticks:
            return False
    return True


@dataclass(frozen=True)
class GpuBudgetSnapshot:
    """Recorded Auto-KV budget snapshot for one active process on a physical GPU."""

    pid: int
    gpu_id: str
    is_physical_uuid: bool
    lock_path: str
    ledger_path: str
    mode_tag: str
    share_num: int
    share_den: int
    pool_now_bytes: int
    sibling_allocated_kv_bytes: int
    reconstructed_pool_bytes: int
    allocated_kv_bytes: int
    margin_bytes: int
    reserve_bytes: int
    timestamp: float
    proc_start_ticks: int | None = None


class GpuShareLedger:
    """Cross-process per-GPU ``share:p/q`` budget ledger with dead-PID cleanup.

    Eliminates startup-order bias when multiple co-located services on the same
    physical GPU specify ``share:p/q`` (e.g. two ``share:1/2`` services starting
    sequentially on an 8 GiB allocatable pool allocate ``4 GiB : 4 GiB`` rather
    than ``4 GiB : 2 GiB``). Callers should invoke ledger mutations while holding
    :class:`GpuStartupLock` for the same ``gpu_id`` and ``lock_dir``.
    """

    def __init__(
        self,
        gpu_id: str,
        lock_dir: str | None = None,
        *,
        is_physical_uuid: bool | None = None,
        env: Mapping[str, str] | None = None,
        pid_alive_fn: Callable[[int], bool] | None = None,
    ) -> None:
        self.raw_gpu_id = str(gpu_id)
        self.gpu_id = _sanitize_gpu_id(gpu_id)
        self.is_physical_uuid = (
            (not self.gpu_id.startswith("idx") and self.gpu_id != "0")
            if is_physical_uuid is None
            else bool(is_physical_uuid)
        )
        self.lock_dir = resolve_gpu_lock_dir(lock_dir, env)
        self.lock_path = os.path.join(self.lock_dir, f"bitloom-gpu-{self.gpu_id}.lock")
        self.path = os.path.join(self.lock_dir, f"bitloom-gpu-{self.gpu_id}.ledger.json")
        self._pid_alive_fn = pid_alive_fn

    def _is_entry_alive(self, raw_entry: Mapping[str, Any]) -> bool:
        try:
            pid = int(raw_entry["pid"])
        except (KeyError, TypeError, ValueError):
            return False
        if self._pid_alive_fn is not None:
            return bool(self._pid_alive_fn(pid))
        raw_ticks = raw_entry.get("proc_start_ticks")
        ticks = int(raw_ticks) if isinstance(raw_ticks, int) else None
        return _default_is_pid_alive(pid, ticks)

    def _parse_snapshot(self, raw_entry: Mapping[str, Any]) -> GpuBudgetSnapshot | None:
        try:
            raw_ticks = raw_entry.get("proc_start_ticks")
            return GpuBudgetSnapshot(
                pid=int(raw_entry["pid"]),
                gpu_id=str(raw_entry.get("gpu_id", self.gpu_id)),
                is_physical_uuid=bool(raw_entry.get("is_physical_uuid", self.is_physical_uuid)),
                lock_path=str(raw_entry.get("lock_path", self.lock_path)),
                ledger_path=str(raw_entry.get("ledger_path", self.path)),
                mode_tag=str(raw_entry["mode_tag"]),
                share_num=int(raw_entry.get("share_num", 1)),
                share_den=int(raw_entry.get("share_den", 1)),
                pool_now_bytes=int(raw_entry.get("pool_now_bytes", 0)),
                sibling_allocated_kv_bytes=int(raw_entry.get("sibling_allocated_kv_bytes", 0)),
                reconstructed_pool_bytes=int(raw_entry.get("reconstructed_pool_bytes", 0)),
                allocated_kv_bytes=int(raw_entry["allocated_kv_bytes"]),
                margin_bytes=int(raw_entry.get("margin_bytes", 0)),
                reserve_bytes=int(raw_entry.get("reserve_bytes", 0)),
                timestamp=float(raw_entry.get("timestamp", 0.0)),
                proc_start_ticks=int(raw_ticks) if isinstance(raw_ticks, int) else None,
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _write_snapshots(self, snapshots: list[GpuBudgetSnapshot]) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = json.dumps(
            {
                "schema_version": 1,
                "gpu_id": self.gpu_id,
                "raw_gpu_id": self.raw_gpu_id,
                "is_physical_uuid": self.is_physical_uuid,
                "entries": [asdict(s) for s in snapshots],
            },
            indent=2,
            sort_keys=True,
        )
        tmp_path = f"{self.path}.tmp.{os.getpid()}"
        try:
            fd = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o666)
            try:
                try:
                    os.fchmod(fd, 0o666)
                except OSError:
                    pass
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(tmp_path, self.path)
        except OSError:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(payload)

    def load_active_snapshots(self, *, persist_prune: bool = True) -> list[GpuBudgetSnapshot]:
        """Load alive process snapshots for this GPU and prune dead/recycled PIDs."""
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return []
        raw_entries = data.get("entries") if isinstance(data, dict) else None
        if not isinstance(raw_entries, list):
            return []

        alive: list[GpuBudgetSnapshot] = []
        pruned = False
        for item in raw_entries:
            if not isinstance(item, Mapping) or not self._is_entry_alive(item):
                pruned = True
                continue
            snap = self._parse_snapshot(item)
            if snap is None:
                pruned = True
                continue
            alive.append(snap)

        if pruned and persist_prune:
            try:
                self._write_snapshots(alive)
            except OSError:
                pass
        return alive

    def sibling_allocated_kv_bytes(self, *, pid: int | None = None) -> int:
        """Sum KV bytes allocated by alive ``share:*`` sibling processes on this GPU."""
        self_pid = os.getpid() if pid is None else int(pid)
        snapshots = self.load_active_snapshots(persist_prune=True)
        return sum(
            s.allocated_kv_bytes
            for s in snapshots
            if s.pid != self_pid and s.mode_tag.startswith("share:")
        )

    def allocate_available_bytes(
        self,
        *,
        free_memory: int,
        committed_bytes: int,
        transient_peak_bytes: int,
        torch_reserve_growth_bytes: int,
        config: AutoKVConfig,
        pid: int | None = None,
    ) -> GpuBudgetSnapshot:
        """Compute order-consistent Auto-KV budget, persist PID snapshot, and log GPU metadata."""
        resolved_pid = os.getpid() if pid is None else int(pid)
        active = [
            s for s in self.load_active_snapshots(persist_prune=False) if s.pid != resolved_pid
        ]
        sibling_kv = sum(s.allocated_kv_bytes for s in active if s.mode_tag.startswith("share:"))
        headroom = max(int(free_memory), 0) + max(int(committed_bytes), 0)
        peak = max(int(transient_peak_bytes), int(torch_reserve_growth_bytes), 0)
        pool_now = max(headroom - peak - config.margin_bytes - config.reserve_bytes, 0)
        allocated = compute_auto_kv_available_bytes(
            free_memory=free_memory,
            committed_bytes=committed_bytes,
            transient_peak_bytes=transient_peak_bytes,
            torch_reserve_growth_bytes=torch_reserve_growth_bytes,
            config=config,
            sibling_allocated_kv_bytes=sibling_kv,
        )
        reconstructed = (pool_now + sibling_kv) if config.mode == "share" else pool_now
        start_ticks = _read_proc_start_ticks(resolved_pid) if self._pid_alive_fn is None else None
        snapshot = GpuBudgetSnapshot(
            pid=resolved_pid,
            gpu_id=self.gpu_id,
            is_physical_uuid=self.is_physical_uuid,
            lock_path=self.lock_path,
            ledger_path=self.path,
            mode_tag=config.mode_tag,
            share_num=config.share_num,
            share_den=config.share_den,
            pool_now_bytes=pool_now,
            sibling_allocated_kv_bytes=sibling_kv,
            reconstructed_pool_bytes=reconstructed,
            allocated_kv_bytes=allocated,
            margin_bytes=config.margin_bytes,
            reserve_bytes=config.reserve_bytes,
            timestamp=time.time(),
            proc_start_ticks=start_ticks,
        )
        active.append(snapshot)
        self._write_snapshots(active)
        logger.info(
            "BitLoom Auto-KV GPU budget snapshot: gpu_id=%s (physical_uuid=%s) mode=%s "
            "allocated_kv_bytes=%d pool_now_bytes=%d sibling_kv_bytes=%d reconstructed_pool=%d "
            "lock_path=%s ledger_path=%s",
            self.gpu_id,
            self.is_physical_uuid,
            config.mode_tag,
            allocated,
            pool_now,
            sibling_kv,
            reconstructed,
            self.lock_path,
            self.path,
        )
        return snapshot

    def remove_pid(self, pid: int | None = None) -> bool:
        """Remove ``pid`` (default current process) from the GPU share ledger on shutdown."""
        target_pid = os.getpid() if pid is None else int(pid)
        active = self.load_active_snapshots(persist_prune=False)
        kept = [s for s in active if s.pid != target_pid]
        if len(kept) == len(active):
            return False
        self._write_snapshots(kept)
        return True


class GpuStartupLock:
    """Cross-process per-GPU ``fcntl.flock`` serializing startup KV sizing."""

    def __init__(
        self,
        gpu_id: str,
        lock_dir: str | None = None,
        *,
        is_physical_uuid: bool | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.raw_gpu_id = str(gpu_id)
        safe = _sanitize_gpu_id(gpu_id)
        self.gpu_id = safe
        self.is_physical_uuid = (
            (not safe.startswith("idx") and safe != "0")
            if is_physical_uuid is None
            else bool(is_physical_uuid)
        )
        self.lock_dir = resolve_gpu_lock_dir(lock_dir, env)
        self.path = os.path.join(self.lock_dir, f"bitloom-gpu-{safe}.lock")
        self.ledger_path = os.path.join(self.lock_dir, f"bitloom-gpu-{safe}.ledger.json")
        self._fd: int | None = None

    @classmethod
    def for_device(
        cls,
        device: Any,
        lock_dir: str | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> GpuStartupLock:
        resolved_dir = resolve_gpu_lock_dir(lock_dir, env)
        gpu_id, is_uuid = resolve_physical_gpu_id(device, env)
        if not is_uuid:
            logger.warning(
                "BitLoom GpuStartupLock could not resolve physical GPU UUID for device=%r; "
                "falling back to logical id %r in lock_dir=%r. Mount a shared %s across "
                "containers and expose physical GPU UUIDs for multi-container coexistence.",
                device,
                gpu_id,
                resolved_dir,
                GPU_LOCK_DIR_ENV,
            )
        return cls(gpu_id=gpu_id, lock_dir=resolved_dir, is_physical_uuid=is_uuid, env=env)

    @property
    def is_locked(self) -> bool:
        return self._fd is not None

    def snapshot_info(self) -> dict[str, Any]:
        """Return structured physical GPU identity and lock/ledger path metadata."""
        return {
            "gpu_id": self.gpu_id,
            "raw_gpu_id": self.raw_gpu_id,
            "is_physical_uuid": self.is_physical_uuid,
            "lock_dir": self.lock_dir,
            "lock_path": self.path,
            "ledger_path": self.ledger_path,
            "is_locked": self.is_locked,
        }

    def make_ledger(
        self,
        *,
        pid_alive_fn: Callable[[int], bool] | None = None,
    ) -> GpuShareLedger:
        """Create a :class:`GpuShareLedger` bound to this lock's GPU identity and directory."""
        return GpuShareLedger(
            self.raw_gpu_id,
            lock_dir=self.lock_dir,
            is_physical_uuid=self.is_physical_uuid,
            pid_alive_fn=pid_alive_fn,
        )

    def allocate_available_bytes(
        self,
        *,
        free_memory: int,
        committed_bytes: int,
        transient_peak_bytes: int,
        torch_reserve_growth_bytes: int,
        config: AutoKVConfig,
        pid: int | None = None,
        pid_alive_fn: Callable[[int], bool] | None = None,
    ) -> GpuBudgetSnapshot:
        """Compute & record Auto-KV budget snapshot in this GPU's shared ledger."""
        return self.make_ledger(pid_alive_fn=pid_alive_fn).allocate_available_bytes(
            free_memory=free_memory,
            committed_bytes=committed_bytes,
            transient_peak_bytes=transient_peak_bytes,
            torch_reserve_growth_bytes=torch_reserve_growth_bytes,
            config=config,
            pid=pid,
        )

    def acquire(self) -> None:
        if self._fd is not None:
            return
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Linux `fs.protected_regular=2` rejects `O_CREAT` on existing sticky-dir
        # files owned by another UID (e.g. host uid=1000 vs root container uid=0).
        # `flock(LOCK_EX)` works on an `O_RDONLY` fd, so open without `O_CREAT` first.
        created = False
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o666)
                created = True
            except (FileExistsError, PermissionError):
                fd = os.open(self.path, os.O_RDONLY)
        try:
            if created:
                try:
                    os.chmod(self.path, 0o666)
                except OSError:
                    pass
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._fd = fd
            logger.info(
                "Acquired BitLoom GPU startup lock: gpu_id=%s (physical_uuid=%s) lock_path=%s",
                self.gpu_id,
                self.is_physical_uuid,
                self.path,
            )
        except BaseException:
            os.close(fd)
            raise

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> GpuStartupLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


@dataclass(frozen=True)
class HostMemoryBudget:
    """Unified host Pinned RAM budget coordinating Engram hot cache and KV L2 CPU pool."""

    total_ram_bytes: int
    available_ram_bytes: int
    os_reserve_bytes: int
    usable_host_ram_bytes: int
    engram_ram_bytes: int
    engram_optane_spill_bytes: int
    kv_l2_cpu_bytes: int
    unallocated_headroom_bytes: int
    oom_risk: bool
    notes: tuple[str, ...] = ()

    @property
    def total_allocated_bytes(self) -> int:
        return self.engram_ram_bytes + self.kv_l2_cpu_bytes


def compute_host_memory_budget(
    total_ram_bytes: int,
    available_ram_bytes: int,
    *,
    engram_table_bytes: int = 0,
    kv_l2_requested_bytes: int = 0,
    reserve_ratio: float = DEFAULT_HOST_RESERVE_RATIO,
    min_reserve_bytes: int = DEFAULT_HOST_MIN_RESERVE_BYTES,
    engram_hot_min_ratio: float = 0.20,
    engram_max_share: float = 0.65,
    full_residency_first: bool = True,
    min_kv_l2_bytes: int | None = None,
) -> HostMemoryBudget:
    """Coordinate Host Pinned RAM between Engram hot-row cache and KV L2 CPU pool.

    Guarantees ``engram_ram_bytes + kv_l2_cpu_bytes <= usable_host_ram_bytes`` so
    co-enabling Engram offload and KV CPU offload never exhausts host DRAM.
    When ``full_residency_first`` is enabled (default) and keeping 100% of the
    Engram/PLE table in RAM still leaves at least ``min_kv_l2_bytes`` (default
    ``min(kv_l2_requested_bytes, max(4 GiB, 0.25 * usable_host_ram_bytes))``)
    for KV L2, full RAM residency is preferred over the static 65%/35% split to
    avoid pushing the entire PLE table into Optane tiering over a small overflow.
    Any Engram capacity exceeding ``engram_ram_bytes`` is accounted in
    ``engram_optane_spill_bytes`` for Tier-1 Intel Optane/DAX backing.
    """
    if total_ram_bytes <= 0:
        raise ValueError(f"total_ram_bytes must be > 0, got {total_ram_bytes}")
    if available_ram_bytes < 0:
        raise ValueError(f"available_ram_bytes must be >= 0, got {available_ram_bytes}")
    if engram_table_bytes < 0:
        raise ValueError(f"engram_table_bytes must be >= 0, got {engram_table_bytes}")
    if kv_l2_requested_bytes < 0:
        raise ValueError(f"kv_l2_requested_bytes must be >= 0, got {kv_l2_requested_bytes}")
    if not math.isfinite(reserve_ratio) or not (0.0 <= reserve_ratio < 1.0):
        raise ValueError(f"reserve_ratio must be in [0.0, 1.0), got {reserve_ratio}")
    if min_reserve_bytes < 0:
        raise ValueError(f"min_reserve_bytes must be >= 0, got {min_reserve_bytes}")
    if not math.isfinite(engram_hot_min_ratio) or not (0.0 <= engram_hot_min_ratio <= 1.0):
        raise ValueError(f"engram_hot_min_ratio must be in [0.0, 1.0], got {engram_hot_min_ratio}")
    if not math.isfinite(engram_max_share) or not (0.0 < engram_max_share <= 1.0):
        raise ValueError(f"engram_max_share must be in (0.0, 1.0], got {engram_max_share}")
    if min_kv_l2_bytes is not None and min_kv_l2_bytes < 0:
        raise ValueError(f"min_kv_l2_bytes must be >= 0, got {min_kv_l2_bytes}")

    effective_available = min(int(available_ram_bytes), int(total_ram_bytes))
    os_reserve = max(int(round(total_ram_bytes * reserve_ratio)), int(min_reserve_bytes))
    usable = max(effective_available - os_reserve, 0)
    engram_req = int(engram_table_bytes)
    kv_req = int(kv_l2_requested_bytes)
    notes: list[str] = []

    if usable == 0:
        oom_risk = (engram_req > 0) or (kv_req > 0)
        if oom_risk:
            notes.append(
                "Available host RAM is at or below OS safety reserve; pin zero host RAM "
                "and spill cold Engram/KV tiers to Intel Optane/DAX."
            )
        return HostMemoryBudget(
            total_ram_bytes=int(total_ram_bytes),
            available_ram_bytes=effective_available,
            os_reserve_bytes=os_reserve,
            usable_host_ram_bytes=0,
            engram_ram_bytes=0,
            engram_optane_spill_bytes=engram_req,
            kv_l2_cpu_bytes=0,
            unallocated_headroom_bytes=0,
            oom_risk=oom_risk,
            notes=tuple(notes),
        )

    if engram_req + kv_req <= usable:
        engram_ram = engram_req
        kv_l2 = kv_req
        notes.append("Full Engram table and requested KV L2 CPU pool fit inside host RAM budget.")
    elif kv_req == 0:
        engram_ram = min(engram_req, usable)
        kv_l2 = 0
        notes.append("Engram exceeds usable host RAM; spilling cold rows to Intel Optane/DAX.")
    elif engram_req == 0:
        engram_ram = 0
        kv_l2 = min(kv_req, usable)
        notes.append("KV L2 CPU pool clamped to usable host RAM budget.")
    else:
        # Both Engram and KV L2 contend for pinned host DRAM.
        # First check full-residency-first: if 100% of Engram/PLE fits in RAM and
        # still leaves >= effective_min_kv_l2 for KV L2, avoid pushing the entire
        # table into Optane tiering over a small overflow (e.g. 38.2 GiB PLE on 64 GiB RAM).
        effective_min_kv_l2 = (
            min(
                kv_req,
                max(DEFAULT_MIN_KV_L2_FLOOR_BYTES, int(usable * DEFAULT_MIN_KV_L2_USABLE_RATIO)),
            )
            if min_kv_l2_bytes is None
            else int(min_kv_l2_bytes)
        )
        remainder_after_full_engram = usable - engram_req
        if (
            full_residency_first
            and engram_req <= usable
            and min(kv_req, remainder_after_full_engram) >= max(1, effective_min_kv_l2)
        ):
            engram_ram = engram_req
            kv_l2 = min(kv_req, remainder_after_full_engram)
            notes.append(
                "Full-residency-first policy kept 100% of Engram/PLE table resident in host RAM "
                "to avoid Optane tiering cliff while preserving minimum effective KV L2 CPU pool."
            )
        else:
            # Cap Engram at `engram_max_share` so KV L2 is never starved (clamping to
            # `[1, usable - 1]` when both sides request >0 and `usable >= 2`), allocate
            # KV L2 from the remainder, and return any unused KV L2 budget to Engram.
            engram_cap = int(usable * engram_max_share)
            engram_target = min(engram_req, engram_cap)
            if usable >= 2:
                engram_target = max(1, min(engram_target, usable - 1))
            kv_l2 = min(kv_req, usable - engram_target)
            remaining_for_engram = usable - kv_l2
            engram_ram = min(engram_req, remaining_for_engram)
            engram_hot_floor = min(engram_req, int(round(engram_req * engram_hot_min_ratio)))
            notes.append(
                "Host RAM contention detected; split pinned DRAM between Zipfian Engram hot cache "
                "and KV L2 CPU pool, spilling remaining Engram rows to Intel Optane/DAX."
            )
            if engram_ram < engram_hot_floor:
                notes.append(
                    "Engram RAM allocation is below engram_hot_min_ratio to preserve KV L2 "
                    "headroom under engram_max_share; Tier-1 Optane/DAX absorbs the extra "
                    "cold rows."
                )

    spill = max(engram_req - engram_ram, 0)
    headroom = max(usable - engram_ram - kv_l2, 0)
    oom_risk = (engram_req > 0 and engram_ram == 0) or (kv_req > 0 and kv_l2 == 0)
    return HostMemoryBudget(
        total_ram_bytes=int(total_ram_bytes),
        available_ram_bytes=effective_available,
        os_reserve_bytes=os_reserve,
        usable_host_ram_bytes=usable,
        engram_ram_bytes=engram_ram,
        engram_optane_spill_bytes=spill,
        kv_l2_cpu_bytes=kv_l2,
        unallocated_headroom_bytes=headroom,
        oom_risk=oom_risk,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class HybridCachePolicyRecommendation:
    """SWA / Full / Mamba hybrid KV cache eviction-protection recommendation.

    ``evict_swa_first`` is an advisory policy signal for callers/schedulers (not a
    native vLLM CLI flag, so it is intentionally omitted from
    ``suggested_vllm_kv_flags``).
    """

    is_hybrid: bool
    swa_to_full_ratio: float
    prefix_cache_retention_interval: int | None
    evict_swa_first: bool
    suggested_vllm_kv_flags: dict[str, Any]
    rationale: str


def recommend_hybrid_cache_policy(
    *,
    num_full_layers: int,
    num_swa_layers: int,
    num_mamba_layers: int = 0,
    sliding_window: int | None = None,
    max_model_len: int = 32768,
    block_size: int = 16,
    gpu_kv_blocks: int | None = None,
) -> HybridCachePolicyRecommendation:
    """Recommend SWA/Mamba eviction protection for hybrid-attention models (Gemma 4 / Qwen 4).

    vLLM 0.34.0 shares one ``BlockPool`` across all KV groups; on SWA/Mamba-heavy
    hybrid models (e.g. Gemma 4 with 25 SWA + 5 Full layers), retaining dense
    short-lived SWA/Mamba blocks can evict high-value Full-Attention prefix blocks
    and collapse cross-group prefix hit intersection. Setting
    ``prefix_cache_retention_interval`` sparsifies **SWA / Mamba prefix checkpoints**
    to block-aligned anchor strides so transient SWA/Mamba blocks recycle early
    while Full-Attention prefix blocks remain resident. ``evict_swa_first`` is an
    advisory policy field (not a native vLLM CLI flag).
    """
    if num_full_layers < 0 or num_swa_layers < 0 or num_mamba_layers < 0:
        raise ValueError("Layer counts must be >= 0")
    if max_model_len <= 0 or block_size <= 0:
        raise ValueError("max_model_len and block_size must be > 0")

    is_hybrid = num_full_layers > 0 and (num_swa_layers > 0 or num_mamba_layers > 0)
    swa_ratio = (num_swa_layers / num_full_layers) if num_full_layers > 0 else 0.0
    if not is_hybrid:
        return HybridCachePolicyRecommendation(
            is_hybrid=False,
            swa_to_full_ratio=swa_ratio,
            prefix_cache_retention_interval=None,
            evict_swa_first=False,
            suggested_vllm_kv_flags={},
            rationale="Uniform attention layout; default prefix caching eviction applies.",
        )

    # Align upper bound and target stride to block_size so interval % block_size == 0 always holds.
    aligned_max = max(block_size, (max_model_len // block_size) * block_size)
    base_span = sliding_window if (sliding_window and sliding_window > 0) else 2048
    target_tokens = max(block_size * 16, min(base_span, max_model_len // 4))
    interval = min(aligned_max, max(block_size, (target_tokens // block_size) * block_size))

    # Under tight GPU KV pools, widen SWA/Mamba checkpoint stride to preserve decode headroom.
    if gpu_kv_blocks is not None and gpu_kv_blocks < 2048:
        interval = min(aligned_max, interval * 2)

    flags: dict[str, Any] = {
        "enable_prefix_caching": True,
        "prefix_cache_retention_interval": interval,
    }
    return HybridCachePolicyRecommendation(
        is_hybrid=True,
        swa_to_full_ratio=swa_ratio,
        prefix_cache_retention_interval=interval,
        evict_swa_first=num_swa_layers > 0,
        suggested_vllm_kv_flags=flags,
        rationale=(
            f"Hybrid layout ({num_full_layers} Full, {num_swa_layers} SWA, "
            f"{num_mamba_layers} Mamba; SWA:Full={swa_ratio:.1f}:1): sparsify SWA/Mamba "
            f"prefix checkpoints every {interval} tokens so transient SWA/Mamba blocks "
            "recycle before evicting Full-Attention prefix blocks (evict_swa_first is an "
            "advisory policy field)."
        ),
    )
