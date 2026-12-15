"""vLLM V1 KV offloading secondary-tier compatibility shim.

Isolates all optional ``vllm.v1.kv_offload`` imports inside ``compat/`` so
``bitloom_vllm.optane_kv_tier`` remains cleanly decoupled from vLLM internals
and works in pure-Python CPU environments without ``vllm`` installed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, ClassVar

try:
    from vllm.v1.kv_offload.base import (
        Locality,
        LookupResult,
        Medium,
        RequestOffloadingContext,
    )
    from vllm.v1.kv_offload.tiering.base import (
        JobResult,
        SecondaryTierManager,
        TransferJob,
    )

    HAS_VLLM_TIERING = True
except ImportError:
    HAS_VLLM_TIERING = False

    class LookupResult(Enum):  # type: ignore[no-redef]
        MISS = auto()
        HIT = auto()
        HIT_PENDING = auto()
        RETRY = auto()

    class Medium(Enum):  # type: ignore[no-redef]
        CPU = "CPU"
        STORAGE = "STORAGE"

    class Locality(Enum):  # type: ignore[no-redef]
        LOCAL = "LOCAL"
        REMOTE = "REMOTE"

    @dataclass
    class RequestOffloadingContext:  # type: ignore[no-redef]
        policy: str = "chunk_level"

    @dataclass
    class TransferJob:  # type: ignore[no-redef]
        job_id: int
        keys: Collection[bytes]
        chunk_ids: Any
        is_promotion: bool
        req_context: Any = None
        submit_time: float = 0.0

    @dataclass
    class JobResult:  # type: ignore[no-redef]
        job_id: int
        success: bool
        successful_keys: Collection[bytes] | None = None
        transfer_time: float | None = None
        transfer_bytes: int | None = None
        deferred_release: threading.Event | None = None

    class SecondaryTierManager:  # type: ignore[no-redef]
        """Pure-Python compatible stand-in for ``vllm.v1.kv_offload.tiering.base``."""

        medium: ClassVar[Any] = None

        def __init__(
            self,
            offloading_spec: Any,
            primary_kv_view: memoryview,
            tier_type: str,
            backpressure_detector: Any = None,
        ) -> None:
            self._offloading_spec = offloading_spec
            self._primary_kv_view = primary_kv_view
            self._block_size_bytes = int(
                primary_kv_view.strides[0]
                if getattr(primary_kv_view, "strides", None)
                else len(primary_kv_view)
            )
            self.tier_type = tier_type
            self.locality: Any = None
            self._bp_detector = backpressure_detector

        @property
        def block_size_bytes(self) -> int:
            return self._block_size_bytes


def get_eager_break_decorator() -> Callable[[Any], Any]:
    """Return vLLM's ``eager_break_during_capture`` decorator if available."""
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture

        return eager_break_during_capture
    except ImportError:
        return lambda fn: fn


__all__ = [
    "HAS_VLLM_TIERING",
    "JobResult",
    "Locality",
    "LookupResult",
    "Medium",
    "RequestOffloadingContext",
    "SecondaryTierManager",
    "TransferJob",
    "get_eager_break_decorator",
]
