"""Entry point declared in `vllm.general_plugins` for zero-fork vLLM registration."""

from __future__ import annotations

from dataclasses import replace

from bitloom_vllm.compat.vllm_v1 import (
    VllmCompatStatus,
    install_modelscope_not_exist_guard,
    install_qwen4_moe_config_alias,
    probe_vllm_runtime,
    register_with_vllm,
)
from bitloom_vllm.config import BitLoomQuantConfig


class BitLoomQuantConfigAdapter(BitLoomQuantConfig):
    """Backward-compatible alias subclass for `BitLoomQuantConfig`."""


_install_modelscope_not_exist_guard = install_modelscope_not_exist_guard
_install_qwen4_moe_config_alias = install_qwen4_moe_config_alias


def register() -> VllmCompatStatus:
    """Plugin hook invoked by vLLM at startup (idempotent; safe no-op if vLLM is absent)."""
    install_modelscope_not_exist_guard()
    install_qwen4_moe_config_alias()
    status = probe_vllm_runtime()
    if not status.supports_register_quant_config:
        return status

    registered = register_with_vllm("bitloom", BitLoomQuantConfig)
    return replace(status, registered=registered)


__all__ = [
    "BitLoomQuantConfig",
    "BitLoomQuantConfigAdapter",
    "register",
]
