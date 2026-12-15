"""vLLM compatibility anti-corruption layer."""

from bitloom_vllm.compat.vllm_v1 import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfigBase,
    UnquantizedLinearMethodBase,
    VllmCompatStatus,
    apply_external_shared_experts,
    check_vllm_abi_compat,
    is_fused_moe_layer,
    is_linear_layer,
    make_unquantized_linear_method,
    probe_vllm_runtime,
    register_with_vllm,
    reset_registration_cache,
    select_experts,
)

__all__ = [
    "FusedMoEMethodBase",
    "LinearMethodBase",
    "QuantizationConfigBase",
    "UnquantizedLinearMethodBase",
    "VllmCompatStatus",
    "apply_external_shared_experts",
    "check_vllm_abi_compat",
    "is_fused_moe_layer",
    "is_linear_layer",
    "make_unquantized_linear_method",
    "probe_vllm_runtime",
    "register_with_vllm",
    "reset_registration_cache",
    "select_experts",
]
