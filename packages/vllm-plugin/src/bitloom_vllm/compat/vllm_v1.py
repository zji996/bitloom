"""Anti-corruption layer isolating vLLM private APIs from BitLoom core logic.

All imports from `vllm.*` are strictly quarantined in this module so that:
1. BitLoom's pure-CPU workspace gate runs without `vllm` or `torch` installed.
2. Upstream vLLM refactors only require updating this thin boundary.
3. Unit tests and live vLLM deployments execute the exact same BitLoom config,
   linear, and Reverse MoE classes via unified base protocols.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

MIN_VLLM_VERSION = (0, 6, 0)

# Tracks (id(quant_mod), name) -> registered_cls for idempotent registration
# while remaining isolated across fresh mocked modules in unit tests.
_REGISTERED_CONFIGS: dict[tuple[int, str], type[Any]] = {}


class _FallbackQuantizationConfig(ABC):
    """Lightweight ABC protocol fallback for `vllm...QuantizationConfig` when vLLM is absent."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        raise NotImplementedError

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> Any:
        raise NotImplementedError

    @abstractmethod
    def get_quant_method(self, layer: Any, prefix: str) -> Any:
        raise NotImplementedError

    def get_scaled_act_names(self) -> list[str]:
        return []


class _FallbackLinearMethodBase(ABC):
    """Lightweight ABC protocol fallback for `vllm...LinearMethodBase` when vLLM is absent."""

    @abstractmethod
    def create_weights(
        self,
        layer: Any,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: Any) -> None:
        return None

    @abstractmethod
    def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
        raise NotImplementedError

    def embedding(self, layer: Any, input_: Any) -> Any:
        raise NotImplementedError

    def tie_weights(self, layer: Any, embed_tokens: Any) -> Any:
        layer.weight = embed_tokens.weight
        return layer

    def dequantize_weight(self, layer: Any) -> Any:
        raise NotImplementedError


class _FallbackUnquantizedLinearMethod(_FallbackLinearMethodBase):
    """Lightweight unquantized linear fallback matching vLLM's `UnquantizedLinearMethod`."""

    def create_weights(
        self,
        layer: Any,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        import torch

        out_features = sum(output_partition_sizes)
        weight = torch.nn.Parameter(
            torch.empty((out_features, input_size_per_partition), dtype=params_dtype),
            requires_grad=False,
        )
        for key, value in extra_weight_attrs.items():
            setattr(weight, key, value)
        layer.register_parameter("weight", weight)

    def apply(self, layer: Any, x: Any, bias: Any = None) -> Any:
        import torch

        weight = layer.weight
        x_in = x if x.dtype == weight.dtype else x.to(weight.dtype)
        b_in = bias if (bias is None or bias.dtype == weight.dtype) else bias.to(weight.dtype)
        out = torch.nn.functional.linear(x_in, weight, b_in)
        return out if out.dtype == x.dtype else out.to(x.dtype)


class _FallbackFusedMoEMethodBase(ABC):
    """Lightweight ABC protocol fallback for `vllm...FusedMoEMethodBase` when vLLM is absent."""

    accepts_quantized_input: bool = False
    moe_kernel: Any = None

    @property
    def is_monolithic(self) -> bool:
        return False

    @abstractmethod
    def create_weights(
        self,
        layer: Any,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_fused_moe_quant_config(self, layer: Any) -> Any:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: Any) -> None:
        return None

    def apply(
        self,
        layer: Any,
        x: Any,
        topk_weights: Any = None,
        topk_ids: Any = None,
        shared_experts: Any = None,
        shared_experts_input: Any = None,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError


@dataclass(frozen=True)
class _VllmRuntimeSymbols:
    quant_config_cls: type[Any]
    linear_method_base_cls: type[Any]
    unquantized_linear_method_cls: type[Any]
    fused_moe_method_base_cls: type[Any]
    linear_base_cls: type[Any] | None = None
    column_parallel_linear_cls: type[Any] | None = None
    merged_column_parallel_linear_cls: type[Any] | None = None
    qkv_parallel_linear_cls: type[Any] | None = None
    row_parallel_linear_cls: type[Any] | None = None
    vocab_parallel_embedding_cls: type[Any] | None = None
    parallel_lm_head_cls: type[Any] | None = None
    moe_layer_classes: tuple[type[Any], ...] = ()
    set_weight_attrs_fn: Any | None = None
    fused_moe_router_cls: type[Any] | None = None
    fused_topk_fn: Any | None = None
    grouped_topk_fn: Any | None = None
    shared_experts_cls: type[Any] | None = None
    shared_experts_order_cls: Any | None = None


_FALLBACK_SYMBOLS = _VllmRuntimeSymbols(
    quant_config_cls=_FallbackQuantizationConfig,
    linear_method_base_cls=_FallbackLinearMethodBase,
    unquantized_linear_method_cls=_FallbackUnquantizedLinearMethod,
    fused_moe_method_base_cls=_FallbackFusedMoEMethodBase,
)


def _import_vllm_attr(module_paths: tuple[str, ...], attr_name: str, fallback: Any) -> Any:
    """Try importing a vLLM symbol from candidate module paths; return fallback if absent."""
    for mod_path in module_paths:
        try:
            mod = importlib.import_module(mod_path)
        except ImportError:
            continue
        symbol = getattr(mod, attr_name, None)
        if symbol is not None:
            return symbol
    return fallback


@lru_cache(maxsize=1)
def _resolve_vllm_symbols_for_mod(vllm_mod_id: int) -> _VllmRuntimeSymbols:
    """Resolve and cache vLLM runtime classes for the active `sys.modules['vllm']` instance."""
    del vllm_mod_id
    quant_cfg = _import_vllm_attr(
        ("vllm.model_executor.layers.quantization.base_config",),
        "QuantizationConfig",
        _FallbackQuantizationConfig,
    )
    linear_method_base = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",),
        "LinearMethodBase",
        _FallbackLinearMethodBase,
    )
    unquant_linear_method = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",),
        "UnquantizedLinearMethod",
        _FallbackUnquantizedLinearMethod,
    )
    fused_moe_method_base = _import_vllm_attr(
        (
            "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
            "vllm.model_executor.layers.fused_moe",
            "vllm.model_executor.layers.fused_moe.layer",
        ),
        "FusedMoEMethodBase",
        _FallbackFusedMoEMethodBase,
    )

    linear_base = _import_vllm_attr(("vllm.model_executor.layers.linear",), "LinearBase", None)
    col_parallel = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",), "ColumnParallelLinear", None
    )
    merged_col = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",), "MergedColumnParallelLinear", None
    )
    qkv_parallel = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",), "QKVParallelLinear", None
    )
    row_parallel = _import_vllm_attr(
        ("vllm.model_executor.layers.linear",), "RowParallelLinear", None
    )
    vocab_emb = _import_vllm_attr(
        ("vllm.model_executor.layers.vocab_parallel_embedding",),
        "VocabParallelEmbedding",
        None,
    )
    parallel_lm_head = _import_vllm_attr(
        ("vllm.model_executor.layers.vocab_parallel_embedding",),
        "ParallelLMHead",
        None,
    )

    moe_classes: list[type[Any]] = []
    for mod_paths, cls_name in (
        (("vllm.model_executor.layers.fused_moe.routed_experts",), "RoutedExperts"),
        (
            (
                "vllm.model_executor.layers.fused_moe.runner.moe_runner",
                "vllm.model_executor.layers.fused_moe",
            ),
            "MoERunner",
        ),
        (
            (
                "vllm.model_executor.layers.fused_moe",
                "vllm.model_executor.layers.fused_moe.layer",
            ),
            "FusedMoE",
        ),
    ):
        cand = _import_vllm_attr(mod_paths, cls_name, None)
        if isinstance(cand, type) and cand not in moe_classes:
            moe_classes.append(cand)

    set_attrs_fn = _import_vllm_attr(
        (
            "vllm.model_executor.utils",
            "vllm.model_executor.model_loader.weight_utils",
        ),
        "set_weight_attrs",
        None,
    )
    router_cls = _import_vllm_attr(
        (
            "vllm.model_executor.layers.fused_moe.router.fused_moe_router",
            "vllm.model_executor.layers.fused_moe",
        ),
        "FusedMoERouter",
        None,
    )
    fused_topk_fn = _import_vllm_attr(
        (
            "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
            "vllm.model_executor.layers.fused_moe.fused_moe",
            "vllm.model_executor.layers.fused_moe",
        ),
        "fused_topk",
        None,
    )
    grouped_topk_fn = _import_vllm_attr(
        (
            "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
            "vllm.model_executor.layers.fused_moe.fused_moe",
            "vllm.model_executor.layers.fused_moe",
        ),
        "grouped_topk",
        None,
    )
    shared_experts_cls = _import_vllm_attr(
        ("vllm.model_executor.layers.fused_moe.runner.shared_experts",),
        "SharedExperts",
        None,
    )
    shared_experts_order_cls = _import_vllm_attr(
        ("vllm.model_executor.layers.fused_moe.runner.shared_experts",),
        "SharedExpertsOrder",
        None,
    )

    return _VllmRuntimeSymbols(
        quant_config_cls=quant_cfg,
        linear_method_base_cls=linear_method_base,
        unquantized_linear_method_cls=unquant_linear_method,
        fused_moe_method_base_cls=fused_moe_method_base,
        linear_base_cls=linear_base if isinstance(linear_base, type) else None,
        column_parallel_linear_cls=col_parallel if isinstance(col_parallel, type) else None,
        merged_column_parallel_linear_cls=merged_col if isinstance(merged_col, type) else None,
        qkv_parallel_linear_cls=qkv_parallel if isinstance(qkv_parallel, type) else None,
        row_parallel_linear_cls=row_parallel if isinstance(row_parallel, type) else None,
        vocab_parallel_embedding_cls=vocab_emb if isinstance(vocab_emb, type) else None,
        parallel_lm_head_cls=parallel_lm_head if isinstance(parallel_lm_head, type) else None,
        moe_layer_classes=tuple(moe_classes),
        set_weight_attrs_fn=set_attrs_fn if callable(set_attrs_fn) else None,
        fused_moe_router_cls=router_cls if isinstance(router_cls, type) else None,
        fused_topk_fn=fused_topk_fn if callable(fused_topk_fn) else None,
        grouped_topk_fn=grouped_topk_fn if callable(grouped_topk_fn) else None,
        shared_experts_cls=shared_experts_cls if isinstance(shared_experts_cls, type) else None,
        shared_experts_order_cls=shared_experts_order_cls,
    )


def _get_vllm_symbols() -> _VllmRuntimeSymbols:
    """Return cached vLLM symbols without touching `torch`/`vllm` when vLLM is not installed."""
    vllm_mod = sys.modules.get("vllm")
    if vllm_mod is None:
        if importlib.util.find_spec("vllm") is None:
            return _FALLBACK_SYMBOLS
        try:
            vllm_mod = importlib.import_module("vllm")
        except ImportError:
            return _FALLBACK_SYMBOLS
    return _resolve_vllm_symbols_for_mod(id(vllm_mod))


_INITIAL_SYMBOLS = _get_vllm_symbols()
QuantizationConfigBase: type[Any] = _INITIAL_SYMBOLS.quant_config_cls
LinearMethodBase: type[Any] = _INITIAL_SYMBOLS.linear_method_base_cls
UnquantizedLinearMethodBase: type[Any] = _INITIAL_SYMBOLS.unquantized_linear_method_cls
FusedMoEMethodBase: type[Any] = _INITIAL_SYMBOLS.fused_moe_method_base_cls


def _try_rebind_single_base(target_cls: type[Any], new_base: type[Any]) -> None:
    if target_cls.__bases__ == (new_base,):
        return
    try:
        target_cls.__bases__ = (new_base,)
    except TypeError:
        # Plain non-ABC mocks (`type("QuantizationConfig", (), {})`) have a different CPython
        # object layout than `abc.ABC`; real vLLM base classes all inherit `abc.ABC`.
        pass


def sync_vllm_base_classes(*extra_quant_subclasses: type[Any]) -> _VllmRuntimeSymbols:
    """Synchronize BitLoom config/method base classes with the active vLLM runtime."""
    global QuantizationConfigBase, LinearMethodBase
    global UnquantizedLinearMethodBase, FusedMoEMethodBase

    syms = _get_vllm_symbols()
    QuantizationConfigBase = syms.quant_config_cls
    LinearMethodBase = syms.linear_method_base_cls
    UnquantizedLinearMethodBase = syms.unquantized_linear_method_cls
    FusedMoEMethodBase = syms.fused_moe_method_base_cls

    cfg_mod = sys.modules.get("bitloom_vllm.config")
    if cfg_mod is not None and hasattr(cfg_mod, "BitLoomQuantConfig"):
        _try_rebind_single_base(cfg_mod.BitLoomQuantConfig, syms.quant_config_cls)

    lin_mod = sys.modules.get("bitloom_vllm.linear")
    if lin_mod is not None and hasattr(lin_mod, "BitLoomLinearMethod"):
        _try_rebind_single_base(lin_mod.BitLoomLinearMethod, syms.linear_method_base_cls)

    moe_mod = sys.modules.get("bitloom_vllm.moe")
    if moe_mod is not None and hasattr(moe_mod, "BitLoomFusedMoEMethod"):
        _try_rebind_single_base(moe_mod.BitLoomFusedMoEMethod, syms.fused_moe_method_base_cls)

    for sub_cls in extra_quant_subclasses:
        if (
            isinstance(sub_cls, type)
            and not issubclass(sub_cls, syms.quant_config_cls)
            and _FallbackQuantizationConfig in sub_cls.__bases__
        ):
            try:
                sub_cls.__bases__ = tuple(
                    syms.quant_config_cls if b is _FallbackQuantizationConfig else b
                    for b in sub_cls.__bases__
                )
            except TypeError:
                pass

    return syms


@dataclass(frozen=True)
class VllmCompatStatus:
    """Runtime status of the local vLLM installation and BitLoom plugin registration."""

    installed: bool
    version: str | None
    supports_register_quant_config: bool
    reason: str | None = None
    abi_ok: bool = False
    registered: bool = False


def _parse_semver(version: str) -> tuple[int, int, int] | None:
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def check_vllm_abi_compat() -> tuple[bool, str | None]:
    """Validate that the installed vLLM exposes BitLoom's required out-of-tree plugin ABI."""
    if "vllm" not in sys.modules and importlib.util.find_spec("vllm") is None:
        return False, "vllm is not installed in this environment"

    try:
        vllm = importlib.import_module("vllm")
    except ImportError:
        return False, "vllm is not installed in this environment"

    version_str = str(getattr(vllm, "__version__", "unknown"))
    parsed = _parse_semver(version_str)
    if parsed is not None and parsed < MIN_VLLM_VERSION:
        min_str = ".".join(str(x) for x in MIN_VLLM_VERSION)
        return False, f"vLLM {version_str} is older than minimum supported {min_str}"

    try:
        quant_mod = importlib.import_module("vllm.model_executor.layers.quantization")
    except ImportError:
        return False, "vllm.model_executor.layers.quantization module not found"

    if not callable(getattr(quant_mod, "register_quantization_config", None)):
        return False, "vllm.model_executor.layers.quantization missing register_quantization_config"

    missing: list[str] = []
    checks = (
        ("vllm.model_executor.layers.quantization.base_config", "QuantizationConfig"),
        ("vllm.model_executor.layers.linear", "LinearMethodBase"),
    )
    for mod_name, attr_name in checks:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            missing.append(f"{mod_name}.{attr_name}")
            continue
        if not hasattr(mod, attr_name):
            missing.append(f"{mod_name}.{attr_name}")

    if missing:
        return False, f"vLLM quantization ABI missing symbols: {', '.join(missing)}"

    return True, None


def probe_vllm_runtime() -> VllmCompatStatus:
    """Check whether vLLM is installed, ABI-compatible, and exposes registration hooks."""
    if "vllm" not in sys.modules and importlib.util.find_spec("vllm") is None:
        return VllmCompatStatus(
            installed=False,
            version=None,
            supports_register_quant_config=False,
            reason="vllm is not installed in this environment",
            abi_ok=False,
            registered=False,
        )

    try:
        vllm = importlib.import_module("vllm")
    except ImportError:
        return VllmCompatStatus(
            installed=False,
            version=None,
            supports_register_quant_config=False,
            reason="vllm is not installed in this environment",
            abi_ok=False,
            registered=False,
        )

    version = str(getattr(vllm, "__version__", "unknown"))
    try:
        quant_mod = importlib.import_module("vllm.model_executor.layers.quantization")
        has_reg = callable(getattr(quant_mod, "register_quantization_config", None))
    except ImportError:
        quant_mod = None
        has_reg = False

    abi_ok, abi_reason = check_vllm_abi_compat()
    reason = None if (has_reg and abi_ok) else (abi_reason or "vllm missing registration hook")
    is_registered = quant_mod is not None and (id(quant_mod), "bitloom") in _REGISTERED_CONFIGS

    return VllmCompatStatus(
        installed=True,
        version=version,
        supports_register_quant_config=has_reg,
        reason=reason,
        abi_ok=abi_ok,
        registered=is_registered,
    )


def register_with_vllm(name: str, config_cls: type[Any]) -> bool:
    """Idempotently register a BitLoom quantization config class into vLLM if available."""
    status = probe_vllm_runtime()
    if not status.supports_register_quant_config:
        return False

    sync_vllm_base_classes(config_cls)

    quant_mod = importlib.import_module("vllm.model_executor.layers.quantization")
    cache_key = (id(quant_mod), name)
    if cache_key in _REGISTERED_CONFIGS:
        return True

    decorator = quant_mod.register_quantization_config(name)
    try:
        decorator(config_cls)
    except ValueError as exc:
        # Handle vLLM raising ValueError when a plugin is invoked more than once in the
        # same process (e.g., worker re-initialization or explicit register() call).
        if "already registered" in str(exc).lower():
            _REGISTERED_CONFIGS[cache_key] = config_cls
            return True
        raise

    _REGISTERED_CONFIGS[cache_key] = config_cls
    return True


def reset_registration_cache() -> None:
    """Clear local idempotency and symbol caches (intended for test isolation)."""
    _REGISTERED_CONFIGS.clear()
    _resolve_vllm_symbols_for_mod.cache_clear()
    sync_vllm_base_classes()


def set_weight_attrs(weight: Any, weight_attrs: dict[str, Any] | None) -> None:
    """Attach vLLM weight attributes (e.g. `weight_loader`) to a Parameter without leaking vLLM."""
    if not weight_attrs:
        return
    fn = _get_vllm_symbols().set_weight_attrs_fn
    if fn is not None:
        fn(weight, weight_attrs)
        return
    for key, value in weight_attrs.items():
        setattr(weight, key, value)


def is_qkv_parallel_linear(layer: Any) -> bool:
    """Detect vLLM `QKVParallelLinear` (or duck-typed QKV parallel test layers)."""
    qkv_cls = _get_vllm_symbols().qkv_parallel_linear_cls
    if qkv_cls is not None and isinstance(layer, qkv_cls):
        return True
    if "QKVParallelLinear" in type(layer).__name__:
        return True
    return (
        hasattr(layer, "num_kv_head_replicas")
        and hasattr(layer, "total_num_kv_heads")
        and hasattr(layer, "head_size")
    )


def is_merged_column_parallel_linear(layer: Any) -> bool:
    """Detect vLLM `MergedColumnParallelLinear` (excluding `QKVParallelLinear`)."""
    if is_qkv_parallel_linear(layer):
        return False
    merged_cls = _get_vllm_symbols().merged_column_parallel_linear_cls
    if merged_cls is not None and isinstance(layer, merged_cls):
        return True
    if "MergedColumnParallelLinear" in type(layer).__name__:
        return True
    output_sizes = getattr(layer, "output_sizes", None)
    return isinstance(output_sizes, (list, tuple)) and len(output_sizes) > 0


def is_row_parallel_linear(layer: Any) -> bool:
    """Detect vLLM `RowParallelLinear` (or duck-typed K-sharded row parallel test layers)."""
    row_cls = _get_vllm_symbols().row_parallel_linear_cls
    if row_cls is not None and isinstance(layer, row_cls):
        return True
    return "RowParallelLinear" in type(layer).__name__


def is_column_parallel_linear(layer: Any) -> bool:
    """Detect vLLM `ColumnParallelLinear` (including QKV and MergedColumn subclasses)."""
    col_cls = _get_vllm_symbols().column_parallel_linear_cls
    if col_cls is not None and isinstance(layer, col_cls):
        return True
    cls_name = type(layer).__name__
    return (
        "ColumnParallelLinear" in cls_name
        or is_qkv_parallel_linear(layer)
        or is_merged_column_parallel_linear(layer)
    )


def is_parallel_lm_head(layer: Any) -> bool:
    """Detect vLLM `ParallelLMHead` (or duck-typed test subclasses)."""
    head_cls = _get_vllm_symbols().parallel_lm_head_cls
    if head_cls is not None and isinstance(layer, head_cls):
        return True
    return any("ParallelLMHead" in cls.__name__ for cls in type(layer).__mro__)


def is_vocab_parallel_embedding(layer: Any) -> bool:
    """Detect vLLM `VocabParallelEmbedding` (including `ParallelLMHead`)."""
    emb_cls = _get_vllm_symbols().vocab_parallel_embedding_cls
    if emb_cls is not None and isinstance(layer, emb_cls):
        return True
    if is_parallel_lm_head(layer):
        return True
    return any("VocabParallelEmbedding" in cls.__name__ for cls in type(layer).__mro__)


def is_linear_layer(layer: Any) -> bool:
    """Detect vLLM LinearBase or PyTorch nn.Linear layers without leaking vLLM imports."""
    if is_vocab_parallel_embedding(layer):
        return False

    syms = _get_vllm_symbols()
    if syms.linear_base_cls is not None and isinstance(layer, syms.linear_base_cls):
        return True

    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        if isinstance(layer, torch.nn.Linear):
            return True

    cls_name = type(layer).__name__
    if "Embedding" in cls_name:
        return False
    if "Linear" in cls_name and not is_fused_moe_layer(layer):
        return True

    return (hasattr(layer, "input_size") and hasattr(layer, "output_size")) or (
        hasattr(layer, "in_features") and hasattr(layer, "out_features")
    )


def is_fused_moe_layer(layer: Any) -> bool:
    """Detect vLLM FusedMoE/RoutedExperts/MoERunner layers or duck-typed MoE layers."""
    moe_classes = _get_vllm_symbols().moe_layer_classes
    if moe_classes and isinstance(layer, moe_classes):
        return True

    cls_name = type(layer).__name__
    if "FusedMoE" in cls_name or "RoutedExperts" in cls_name or "MoE" in cls_name:
        return True

    return hasattr(layer, "num_experts") or hasattr(layer, "global_num_experts")


def make_unquantized_linear_method() -> Any:
    """Instantiate vLLM's UnquantizedLinearMethod (or local fallback when vLLM is absent)."""
    return _get_vllm_symbols().unquantized_linear_method_cls()


def select_experts(
    hidden_states: Any,
    router_logits: Any,
    top_k: int | None = None,
    renormalize: bool = True,
    *,
    router: Any = None,
    scoring_func: str = "softmax",
    topk_indices_dtype: Any = None,
    use_grouped_topk: bool = False,
    num_expert_group: int = 0,
    topk_group: int = 0,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: Any = None,
    input_ids: Any = None,
) -> tuple[Any, Any]:
    """Select top-k experts by delegating to vLLM 0.34 `FusedMoERouter` / `fused_topk`.

    Falls back to pure PyTorch `softmax`/`sigmoid` + `topk` + `renormalize` when vLLM is not
    installed or when inputs reside on CPU. Zero host-device synchronization (CUDA-Graph-Safe).
    """
    import torch  # noqa: PLC0415

    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    num_tokens = int(x_2d.shape[0])
    logits_2d = router_logits.reshape(num_tokens, -1)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if not logits_2d.is_contiguous():
        logits_2d = logits_2d.contiguous()

    if router is not None and callable(getattr(router, "select_experts", None)):
        topk_weights, topk_ids = router.select_experts(
            x_2d,
            logits_2d,
            topk_indices_dtype=topk_indices_dtype,
            input_ids=input_ids,
        )
        return topk_weights, topk_ids

    if top_k is None or int(top_k) <= 0:
        raise ValueError(f"top_k must be a positive integer when router is omitted, got {top_k!r}")
    k = int(top_k)
    idx_dtype = torch.int32 if topk_indices_dtype is None else topk_indices_dtype

    if num_tokens == 0:
        return (
            torch.empty((0, k), dtype=torch.float32, device=x_2d.device),
            torch.empty((0, k), dtype=idx_dtype, device=x_2d.device),
        )

    syms = _get_vllm_symbols()
    if x_2d.is_cuda and logits_2d.is_cuda:
        if use_grouped_topk and syms.grouped_topk_fn is not None:
            topk_weights, topk_ids = syms.grouped_topk_fn(
                hidden_states=x_2d,
                gating_output=logits_2d,
                topk=k,
                renormalize=bool(renormalize),
                num_expert_group=int(num_expert_group),
                topk_group=int(topk_group),
                scoring_func=scoring_func,
                routed_scaling_factor=float(routed_scaling_factor),
                e_score_correction_bias=e_score_correction_bias,
            )
            if topk_indices_dtype is not None and topk_ids.dtype != topk_indices_dtype:
                topk_ids = topk_ids.to(topk_indices_dtype)
            return topk_weights, topk_ids

        if syms.fused_topk_fn is not None and e_score_correction_bias is None:
            res = syms.fused_topk_fn(
                hidden_states=x_2d,
                gating_output=logits_2d,
                topk=k,
                renormalize=bool(renormalize),
                indices_type=topk_indices_dtype,
                scoring_func=scoring_func,
            )
            topk_weights, topk_ids = res[0], res[1]
            if routed_scaling_factor != 1.0:
                topk_weights = topk_weights * float(routed_scaling_factor)
            return topk_weights, topk_ids

    # Pure-PyTorch CUDA-Graph-Safe fallback (CPU or environments without vLLM)
    logits_f32 = logits_2d.to(torch.float32)
    if scoring_func == "softmax":
        scores = torch.softmax(logits_f32, dim=-1)
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits_f32)
    else:
        raise ValueError(f"Unsupported scoring_func: {scoring_func!r}")

    if e_score_correction_bias is not None:
        biased = scores + e_score_correction_bias.to(device=scores.device, dtype=scores.dtype)
        _, topk_ids_i64 = torch.topk(biased, k=k, dim=-1)
        topk_weights = scores.gather(-1, topk_ids_i64)
    else:
        topk_weights, topk_ids_i64 = torch.topk(scores, k=k, dim=-1)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * float(routed_scaling_factor)

    return topk_weights.contiguous(), topk_ids_i64.to(idx_dtype).contiguous()


def apply_external_shared_experts(
    shared_experts: Any,
    shared_experts_input: Any,
) -> Any | None:
    """Invoke an external `shared_experts` module/callback safely across vLLM 0.34 and PyTorch."""
    if shared_experts is None or shared_experts_input is None:
        return None

    syms = _get_vllm_symbols()
    se_cls = syms.shared_experts_cls
    if se_cls is not None and isinstance(shared_experts, se_cls):
        out_list = getattr(shared_experts, "_output", None)
        out_idx = int(getattr(shared_experts, "_output_idx", 0))
        if isinstance(out_list, list) and 0 <= out_idx < len(out_list):
            if out_list[out_idx] is not None:
                # MoERunner already executed/enqueued SharedExperts and will pop `.output` itself.
                return None
        order_cls = syms.shared_experts_order_cls
        if order_cls is not None and hasattr(order_cls, "NO_OVERLAP"):
            shared_experts(shared_experts_input, order_cls.NO_OVERLAP)
            if isinstance(out_list, list) and 0 <= out_idx < len(out_list):
                if out_list[out_idx] is not None:
                    return shared_experts.output
        inner = getattr(shared_experts, "_layer", None)
        if callable(inner):
            res = inner(shared_experts_input)
            return res[0] if isinstance(res, tuple) else res
        return None

    res = shared_experts(shared_experts_input)
    if isinstance(res, tuple):
        return res[0]
    if res is None and hasattr(shared_experts, "output"):
        return shared_experts.output
    return res


def install_modelscope_not_exist_guard() -> bool:
    """Treat ModelScope `NotExistError` as an absent optional file in vLLM.

    When `VLLM_USE_MODELSCOPE=1`, `modelscope.utils.hf_util.patcher` patches
    `hf_hub_download` and raises `modelscope.hub.errors.NotExistError` for absent
    optional metadata files (such as `processor_config.json` on repos that ship
    `preprocessor_config.json`). Upstream vLLM only catches Hugging Face
    `EntryNotFoundError`, which crashes EngineCore startup unless guarded.
    """
    try:
        from vllm.transformers_utils import repo_utils
    except Exception:
        return False

    orig = getattr(repo_utils, "_try_download_from_hf_hub", None)
    if orig is None or getattr(orig, "_bitloom_ms_guard", False):
        return bool(orig is not None)

    def _guarded_try_download(model: Any, file_name: Any, revision: Any) -> Any:
        try:
            return orig(model, file_name, revision)
        except Exception as exc:
            if type(exc).__name__ == "NotExistError" and "modelscope" in (
                type(exc).__module__ or ""
            ):
                return None
            raise

    _guarded_try_download._bitloom_ms_guard = True  # type: ignore[attr-defined]
    repo_utils._try_download_from_hf_hub = _guarded_try_download
    return True


_QWEN4_MOE_CONFIG_ALIASES: tuple[tuple[str, str], ...] = (
    ("qwen4_moe", "qwen4_exp"),
    ("qwen4_moe_text", "qwen4_exp_text"),
    ("qwen4_moe_vision", "qwen4_exp_vision"),
)


def install_qwen4_moe_config_alias() -> bool:
    """Register `qwen4_moe*` config aliases pointing to `qwen4_exp*` when absent.

    In `transformers 5.25.1`, Qwen4-35B-A3B checkpoints declare `"model_type": "qwen4_moe"`
    (with nested `"qwen4_moe_text"` / `"qwen4_moe_vision"`), whereas `transformers` only
    registers `"qwen4_exp*"`. This hook registers non-destructive aliases in both
    `transformers.models.auto.configuration_auto.CONFIG_MAPPING` and
    `vllm.transformers_utils.config._CONFIG_REGISTRY` (when present), never overwriting an
    already-registered native `"qwen4_moe"` implementation. Idempotent and safe no-op in
    pure-CPU environments lacking `transformers`/`vllm`.
    """
    registered = False

    try:
        from transformers.models.auto import configuration_auto  # noqa: PLC0415

        config_mapping = getattr(configuration_auto, "CONFIG_MAPPING", None)
    except Exception:
        config_mapping = None

    if (
        config_mapping is not None
        and "qwen4_exp" in config_mapping
        and "qwen4_moe" not in config_mapping
    ):
        for alias, target_key in _QWEN4_MOE_CONFIG_ALIASES:
            if target_key in config_mapping and alias not in config_mapping:
                target_cls = config_mapping[target_key]
                reg_fn = getattr(config_mapping, "register", None)
                if callable(reg_fn):
                    try:
                        reg_fn(alias, target_cls, exist_ok=False)
                    except TypeError:
                        reg_fn(alias, target_cls)
                else:
                    config_mapping[alias] = target_cls
                registered = True

    try:
        vllm_cfg_mod = importlib.import_module("vllm.transformers_utils.config")
        cfg_registry = getattr(vllm_cfg_mod, "_CONFIG_REGISTRY", None)
    except Exception:
        cfg_registry = None

    if cfg_registry is not None and "qwen4_exp" in cfg_registry and "qwen4_moe" not in cfg_registry:
        for alias, target_key in _QWEN4_MOE_CONFIG_ALIASES:
            if target_key in cfg_registry and alias not in cfg_registry:
                cfg_registry[alias] = cfg_registry[target_key]
                registered = True

    return registered
