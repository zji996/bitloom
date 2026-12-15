"""Out-of-Tree vLLM plugin for BitLoom single-path WxA16 execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from bitloom_vllm.compat import VllmCompatStatus, check_vllm_abi_compat, probe_vllm_runtime
from bitloom_vllm.config import (
    BitLoomQuantConfig,
    BitLoomVllmPlan,
    ModelReplacementReport,
    build_execution_plan,
    replace_linear_modules_with_bitloom,
)
from bitloom_vllm.linear import BitLoomEmbeddingMethod, BitLoomLinearMethod, OnlinePackStats
from bitloom_vllm.moe import BitLoomFusedMoEMethod, ReverseMoEPartition, RouteSplitResult
from bitloom_vllm.plugin import BitLoomQuantConfigAdapter, register

if TYPE_CHECKING:
    from bitloom_vllm.nn_linear import BitLoomLinear


def __getattr__(name: str) -> Any:
    if name == "BitLoomLinear":
        from bitloom_vllm.nn_linear import BitLoomLinear

        return BitLoomLinear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BitLoomEmbeddingMethod",
    "BitLoomFusedMoEMethod",
    "BitLoomLinear",
    "BitLoomLinearMethod",
    "BitLoomQuantConfig",
    "BitLoomQuantConfigAdapter",
    "BitLoomVllmPlan",
    "ModelReplacementReport",
    "OnlinePackStats",
    "ReverseMoEPartition",
    "RouteSplitResult",
    "VllmCompatStatus",
    "build_execution_plan",
    "check_vllm_abi_compat",
    "probe_vllm_runtime",
    "register",
    "replace_linear_modules_with_bitloom",
]
