"""BitLoom vLLM QuantizationConfig, execution planning, and model replacement helpers."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from bitloom_core.schema import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    VALID_K_GROUPS,
    ActivationDtype,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    ScaleGranularity,
    SuperExpertPolicy,
)
from bitloom_kernels.dispatcher import DispatchDecision, select_backend

from bitloom_vllm.compat.vllm_v1 import (
    QuantizationConfigBase,
    is_fused_moe_layer,
    is_linear_layer,
    is_parallel_lm_head,
    is_vocab_parallel_embedding,
    make_unquantized_linear_method,
)
from bitloom_vllm.linear import BitLoomEmbeddingMethod, BitLoomLinearMethod
from bitloom_vllm.moe import BitLoomFusedMoEMethod

DEFAULT_SKIP_PATTERNS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "visual",
    "vision_tower",
    "mm_projector",
    "multi_modal_projector",
)


@dataclass(frozen=True)
class LayerPlan:
    """Resolved execution plan for a single model layer."""

    layer_name: str
    spec: LayerFormatSpec
    dispatch: DispatchDecision
    stripped_super_experts: tuple[int, ...] = ()


@dataclass(frozen=True)
class BitLoomVllmPlan:
    """Full model execution plan consumed by vLLM Linear/FusedMoE adapters."""

    config: BitLoomConfig
    sm: int
    layers: tuple[LayerPlan, ...]


@dataclass(frozen=True)
class ModelReplacementReport:
    """Summary returned by `replace_linear_modules_with_bitloom`."""

    replaced_layers: tuple[str, ...]
    skipped_layers: tuple[str, ...]
    original_bf16_bytes: int
    packed_bytes: int
    weighted_bpw: float
    compression_ratio_vs_bf16: float


def build_execution_plan(
    config: BitLoomConfig,
    layer_names: list[str],
    *,
    sm: int = 86,
    allow_unimplemented: bool = False,
) -> BitLoomVllmPlan:
    """Build a deterministic per-layer WxA16 execution plan from a BitLoomConfig."""
    plans: list[LayerPlan] = []
    super_map = (
        config.super_expert_policy.super_expert_indices
        if config.super_expert_policy.enabled
        else {}
    )
    for name in layer_names:
        spec = config.spec_for_layer(name)
        decision = select_backend(
            spec,
            activation=config.activation_dtype,
            sm=sm,
            allow_unimplemented=allow_unimplemented,
        )
        stripped = tuple(super_map.get(name, ()))
        plans.append(
            LayerPlan(
                layer_name=name,
                spec=spec,
                dispatch=decision,
                stripped_super_experts=stripped,
            )
        )
    return BitLoomVllmPlan(config=config, sm=sm, layers=tuple(plans))


_CANONICAL_LAYER_RE = re.compile(r"(?:^|\.)(layers\.\d+\..+)$")


def _canonical_layer_tail(name: str) -> str | None:
    m = _CANONICAL_LAYER_RE.search(name)
    if m is not None:
        tail = m.group(1)
        if name.startswith("mtp.") or ".mtp." in name:
            return f"mtp.{tail}"
        return tail
    for tail in ("embed_tokens", "lm_head"):
        if name == tail or name.endswith(f".{tail}"):
            return tail
    return None


def _matches_any_pattern(name: str, patterns: Sequence[str]) -> bool:
    return any(pat in name or fnmatch.fnmatch(name, pat) for pat in patterns)


class BitLoomQuantConfig(QuantizationConfigBase):
    """Out-of-Tree vLLM `QuantizationConfig` enforcing single-path WxA16 execution.

    Maps:
    - Dense linear layers -> `BitLoomLinearMethod`
    - FusedMoE layers -> `BitLoomFusedMoEMethod` (Reverse MoE Super Expert stripping)
    - Skipped layers (e.g., vision / lm_head) -> `UnquantizedLinearMethod`
    """

    quant_method = "bitloom"

    def __init__(
        self,
        config: BitLoomConfig | None = None,
        *,
        online_packing: bool | None = None,
        use_sinq: bool = True,
        sinq_iters: int = 8,
        escape_target: float = 0.18,
        k_group: int | None = None,
        skip_layers: Sequence[str] = (),
        lm_head_bitmap_bf16: bool | None = None,
        draft_quant_mode: str | None = None,
        quantize_multimodal_towers: bool | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            resolved_online = True if online_packing is None else bool(online_packing)
            resolved_k_group = 256 if k_group is None else int(k_group)
            config = BitLoomConfig(
                activation_dtype=ActivationDtype.BF16,
                online_packing=resolved_online,
                default_layer_spec=LayerFormatSpec(
                    primitive=FormatPrimitive.ESCAPE_INT6,
                    logical_bits=7,
                    k_group=resolved_k_group,
                    sinq_absorbed=False,
                    use_hadamard=False,
                ),
            )
        else:
            resolved_online = (
                config.online_packing if online_packing is None else bool(online_packing)
            )
            resolved_k_group = (
                config.default_layer_spec.k_group if k_group is None else int(k_group)
            )
        if config.activation_dtype not in (ActivationDtype.BF16, ActivationDtype.FP16):
            raise ValueError(
                f"BitLoom enforces single-path WxA16 (BF16/FP16); got {config.activation_dtype!r}"
            )
        meta = config.metadata
        self.bitloom_config = config
        self.online_packing = resolved_online
        self.use_sinq = bool(use_sinq)
        self.sinq_iters = int(sinq_iters)
        self.escape_target = float(escape_target)
        self.k_group = resolved_k_group
        self.skip_layers: tuple[str, ...] = tuple(str(p) for p in skip_layers)
        if lm_head_bitmap_bf16 is not None:
            self.lm_head_bitmap_bf16 = bool(lm_head_bitmap_bf16)
        elif "lm_head_bitmap_bf16" in meta:
            self.lm_head_bitmap_bf16 = bool(meta["lm_head_bitmap_bf16"])
        else:
            self.lm_head_bitmap_bf16 = False
        self.draft_quant_mode: str = (
            str(draft_quant_mode)
            if draft_quant_mode is not None
            else str(meta.get("draft_quant_mode", "bitmap_bf16"))
        )
        self.quantize_multimodal_towers: bool = (
            bool(quantize_multimodal_towers)
            if quantize_multimodal_towers is not None
            else bool(meta.get("quantize_multimodal_towers", False))
        )

    @property
    def config(self) -> BitLoomConfig:
        """Alias to `bitloom_config` for backward compatibility."""
        return self.bitloom_config

    def __repr__(self) -> str:
        prim = self.bitloom_config.default_layer_spec.primitive.value
        return (
            f"BitLoomQuantConfig(primitive={prim!r}, "
            f"logical_bits={self.bitloom_config.default_layer_spec.logical_bits}, "
            f"activation={self.bitloom_config.activation_dtype.value!r}, "
            f"online_packing={self.online_packing})"
        )

    @classmethod
    def get_name(cls) -> str:
        return "bitloom"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        """Single-path WxA16 activation contract: strictly BF16 and FP16 (never INT8/FP8)."""
        try:
            import torch

            return [torch.bfloat16, torch.float16]
        except ImportError:
            return [ActivationDtype.BF16, ActivationDtype.FP16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Native BF16 fused decode kernel targets Ampere SM80+ (RTX 3080 = SM86).
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["bitloom_config.json"]

    def get_scaled_act_names(self) -> list[str]:
        # Single-path WxA16 uses zero activation quantization scales.
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> BitLoomQuantConfig:
        """Instantiate from either a full `BitLoomConfig` dict or a concise HF quantization dict."""
        if "default_layer_spec" in config:
            bl_cfg = BitLoomConfig.from_dict(config)
            meta = bl_cfg.metadata
            resolved_online = (
                bool(config["online_packing"])
                if "online_packing" in config
                else (
                    bool(meta["online_packing"])
                    if "online_packing" in meta
                    else bl_cfg.online_packing
                )
            )
        else:
            meta = dict(config.get("metadata", {}))
            format_version = str(
                config.get("format_version", meta.get("format_version", FORMAT_VERSION))
            )
            default_ev_bits = 6 if format_version == FORMAT_VERSION_V2 else 8
            resolved_online = (
                bool(config["online_packing"])
                if "online_packing" in config
                else bool(meta.get("online_packing", True))
            )
            default_prim = (
                FormatPrimitive.LUT5_SEL.value
                if format_version == FORMAT_VERSION_V3
                else FormatPrimitive.ESCAPE_INT6.value
            )
            primitive = FormatPrimitive(config.get("primitive", default_prim))
            if primitive is FormatPrimitive.LUT4_SILVER:
                resolved_k_group = int(config.get("k_group", meta.get("k_group", 64)))
                logical_bits = int(config.get("logical_bits", 4))
                layer_spec = LayerFormatSpec(
                    primitive=primitive,
                    logical_bits=logical_bits,
                    scale_granularity=ScaleGranularity.GROUP_64,
                    k_group=resolved_k_group,
                    sinq_absorbed=False,
                    use_hadamard=False,
                )
            elif primitive is FormatPrimitive.LUT5_SEL:
                resolved_k_group = int(config.get("k_group", meta.get("k_group", 32)))
                logical_bits = int(config.get("logical_bits", 5))
                scale_gran = (
                    ScaleGranularity.GROUP_32
                    if resolved_k_group == 32
                    else ScaleGranularity.GROUP_64
                )
                layer_spec = LayerFormatSpec(
                    primitive=primitive,
                    logical_bits=logical_bits,
                    scale_granularity=scale_gran,
                    k_group=resolved_k_group,
                    sinq_absorbed=False,
                    use_hadamard=False,
                )
            else:
                resolved_k_group = int(config.get("k_group", meta.get("k_group", 256)))
                logical_bits = int(config.get("logical_bits", 7))
                layer_spec = LayerFormatSpec(
                    primitive=primitive,
                    logical_bits=logical_bits,
                    k_group=resolved_k_group,
                    sinq_absorbed=bool(config.get("sinq_absorbed", False)),
                    use_hadamard=bool(config.get("use_hadamard", False)),
                    escape_value_bits=int(
                        config.get(
                            "escape_value_bits", meta.get("escape_value_bits", default_ev_bits)
                        )
                    ),
                )
            super_policy_raw = config.get("super_expert_policy", {})
            super_policy = (
                SuperExpertPolicy.from_dict(super_policy_raw)
                if super_policy_raw
                else SuperExpertPolicy()
            )
            layer_overrides = {
                str(k): LayerFormatSpec.from_dict(v)
                for k, v in config.get("layer_overrides", {}).items()
            }
            bl_cfg = BitLoomConfig(
                format_version=format_version,
                activation_dtype=ActivationDtype(
                    config.get("activation_dtype", ActivationDtype.BF16.value)
                ),
                online_packing=resolved_online,
                default_layer_spec=layer_spec,
                layer_overrides=layer_overrides,
                super_expert_policy=super_policy,
                metadata=meta,
            )

        meta = bl_cfg.metadata
        raw_lm_bm = config.get("lm_head_bitmap_bf16", meta.get("lm_head_bitmap_bf16"))
        raw_draft_mode = config.get("draft_quant_mode", meta.get("draft_quant_mode"))
        raw_mm_towers = config.get(
            "quantize_multimodal_towers", meta.get("quantize_multimodal_towers")
        )
        return cls(
            bl_cfg,
            online_packing=resolved_online,
            use_sinq=bool(config.get("use_sinq", meta.get("use_sinq", True))),
            sinq_iters=int(config.get("sinq_iters", meta.get("sinq_iters", 8))),
            escape_target=float(config.get("escape_target", meta.get("target_escape_rate", 0.18))),
            k_group=int(
                config.get("k_group", meta.get("k_group", bl_cfg.default_layer_spec.k_group))
            ),
            skip_layers=tuple(config.get("skip_layers", meta.get("skip_layers", ()))),
            lm_head_bitmap_bf16=bool(raw_lm_bm) if raw_lm_bm is not None else None,
            draft_quant_mode=str(raw_draft_mode) if raw_draft_mode is not None else None,
            quantize_multimodal_towers=bool(raw_mm_towers) if raw_mm_towers is not None else None,
        )

    @classmethod
    def from_config_file(cls, file_path: str | Path) -> BitLoomQuantConfig:
        raw = json.loads(Path(file_path).read_text(encoding="utf-8"))
        return cls.from_config(raw)

    @classmethod
    def from_config_dict_json(cls, raw_json: str) -> BitLoomQuantConfig:
        return cls.from_config(json.loads(raw_json))

    def apply_vllm_mapper(self, mapper: Any) -> None:
        """Augment HF checkpoint prefixes with vLLM module prefixes (preserving originals)."""
        if mapper is None:
            return
        apply_dict = getattr(mapper, "apply_dict", None)
        apply_list = getattr(mapper, "apply_list", None)

        new_overrides = dict(self.bitloom_config.layer_overrides)
        if callable(apply_dict) and new_overrides:
            for mapped_k, spec in apply_dict(new_overrides).items():
                new_overrides.setdefault(str(mapped_k), spec)

        policy = self.bitloom_config.super_expert_policy
        if callable(apply_dict) and policy.enabled and policy.super_expert_indices:
            merged_super = dict(policy.super_expert_indices)
            for mapped_k, ids in apply_dict(policy.super_expert_indices).items():
                merged_super.setdefault(str(mapped_k), list(ids))
            policy = replace(policy, super_expert_indices=merged_super)

        if callable(apply_list) and self.skip_layers:
            mapped_skips = apply_list(list(self.skip_layers))
            self.skip_layers = tuple(dict.fromkeys([*self.skip_layers, *mapped_skips]))

        self.bitloom_config = replace(
            self.bitloom_config,
            layer_overrides=new_overrides,
            super_expert_policy=policy,
        )

    def make_draft_quant_config(
        self,
        mode: str | None = None,
        *,
        draft_model_config: Any = None,
    ) -> BitLoomQuantConfig | None:
        """Build 0-ULP lossless `bitmap_bf16` (or `None`/BF16) quant config for MTP draft heads."""
        del draft_model_config
        eff_mode = (
            mode
            or os.environ.get("VLLM_BITLOOM_DRAFT_QUANT")
            or self.draft_quant_mode
            or "bitmap_bf16"
        )
        norm = eff_mode.strip().lower()
        if norm in ("none", "bf16", "off", "unquantized", "0", "false"):
            return None
        if norm == "inherit":
            return self
        if norm not in ("bitmap_bf16", "bitmap", "lossless", "auto", "1", "true"):
            raise ValueError(
                f"Unsupported BitLoom draft_quant_mode {eff_mode!r}; "
                "expected 'bitmap_bf16', 'bf16'/'none', or 'inherit'"
            )
        draft_k_group = self.k_group if self.k_group in VALID_K_GROUPS else 256
        draft_bl = BitLoomConfig(
            activation_dtype=self.bitloom_config.activation_dtype,
            online_packing=True,
            default_layer_spec=LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                k_group=draft_k_group,
                sinq_absorbed=False,
                use_hadamard=False,
            ),
            metadata={"online_packing": True, "lm_head_bitmap_bf16": True},
        )
        return BitLoomQuantConfig(
            draft_bl,
            online_packing=True,
            use_sinq=False,
            k_group=draft_k_group,
            lm_head_bitmap_bf16=True,
        )

    def _resolve_spec_for_prefix(self, prefix: str) -> tuple[LayerFormatSpec, bool]:
        """Resolve `(LayerFormatSpec, has_explicit_override)` across HF & vLLM module names."""
        overrides = self.bitloom_config.layer_overrides
        if prefix in overrides:
            return overrides[prefix], True

        best_prefix = ""
        best_spec: LayerFormatSpec | None = None
        for cand_prefix, spec in overrides.items():
            if prefix.startswith(cand_prefix) and len(cand_prefix) > len(best_prefix):
                best_prefix = cand_prefix
                best_spec = spec
        if best_spec is not None:
            return best_spec, True

        tail = _canonical_layer_tail(prefix)
        if tail is not None:
            for cand_prefix, spec in overrides.items():
                cand_tail = _canonical_layer_tail(cand_prefix)
                if cand_tail is not None and (
                    tail == cand_tail or tail.startswith(f"{cand_tail}.")
                ):
                    return spec, True

        return self.bitloom_config.default_layer_spec, False

    def _expand_packed_prefixes(self, prefix: str) -> tuple[str, ...]:
        """Expand fused vLLM prefix (e.g. ``...ple.kv_proj``) via ``packed_modules_mapping``."""
        mapping = getattr(self, "packed_modules_mapping", None)
        if not isinstance(mapping, dict) or not mapping:
            return ()
        head, sep, leaf = prefix.rpartition(".")
        sources = mapping.get(leaf)
        if not sources:
            return ()
        return tuple(f"{head}{sep}{src}" if sep else str(src) for src in sources)

    def should_skip_layer(self, prefix: str) -> bool:
        """Return True if `prefix` (or all its fused source projections) matches skip patterns."""
        if not self.skip_layers:
            return False
        if _matches_any_pattern(prefix, self.skip_layers):
            return True
        sub_prefixes = self._expand_packed_prefixes(prefix)
        if sub_prefixes and all(
            _matches_any_pattern(sub, self.skip_layers) for sub in sub_prefixes
        ):
            return True
        skip_tails = tuple(
            t for pat in self.skip_layers if (t := _canonical_layer_tail(pat)) is not None
        )
        if not skip_tails:
            return False
        tail = _canonical_layer_tail(prefix)
        if tail is not None and _matches_any_pattern(tail, skip_tails):
            return True
        if sub_prefixes:
            sub_tails = [_canonical_layer_tail(sub) for sub in sub_prefixes]
            if all(st is not None and _matches_any_pattern(st, skip_tails) for st in sub_tails):
                return True
        return False

    def get_quant_method(self, layer: Any, prefix: str) -> Any:
        """Dispatch vLLM layers to BitLoom linear, FusedMoE, or embedding methods."""
        spec, has_override = self._resolve_spec_for_prefix(prefix)
        eff_k_group = (
            spec.k_group
            if self.k_group == self.bitloom_config.default_layer_spec.k_group
            else self.k_group
        )

        if is_vocab_parallel_embedding(layer):
            is_lm_head = is_parallel_lm_head(layer)
            env_val = os.environ.get("VLLM_BITLOOM_LM_HEAD_BITMAP", "").strip().lower()
            if env_val in ("0", "false", "no", "off"):
                return None
            explicit_lm_opt_in = self.lm_head_bitmap_bf16 or env_val in ("1", "true", "yes", "on")

            use_bitmap = False
            if is_lm_head and explicit_lm_opt_in:
                use_bitmap = True
            elif not self.should_skip_layer(prefix):
                if spec.primitive is FormatPrimitive.BITMAP_BF16_FP8 and spec.logical_bits == 16:
                    use_bitmap = True
                elif is_lm_head and not has_override:
                    emb_spec, emb_has_ov = self._resolve_spec_for_prefix("embed_tokens")
                    if (
                        emb_has_ov
                        and emb_spec.primitive is FormatPrimitive.BITMAP_BF16_FP8
                        and emb_spec.logical_bits == 16
                    ):
                        use_bitmap = True

            if not use_bitmap:
                return None

            bm_k_group = eff_k_group if eff_k_group in VALID_K_GROUPS else 256
            bm_spec = LayerFormatSpec(
                primitive=FormatPrimitive.BITMAP_BF16_FP8,
                logical_bits=16,
                k_group=bm_k_group,
                sinq_absorbed=False,
                use_hadamard=False,
            )
            return BitLoomEmbeddingMethod(
                self,
                bm_spec,
                prefix=prefix,
                online_packing=self.online_packing,
                k_group=bm_k_group,
            )

        if self.should_skip_layer(prefix):
            return make_unquantized_linear_method() if is_linear_layer(layer) else None

        if is_fused_moe_layer(layer):
            raw_act = getattr(layer, "activation", None)
            if raw_act is None:
                raw_act = getattr(getattr(layer, "moe_config", None), "activation", None)
            moe_kwargs: dict[str, Any] = {}
            if raw_act is not None:
                moe_kwargs["activation"] = raw_act
            return BitLoomFusedMoEMethod(
                self,
                spec,
                prefix=prefix,
                online_packing=self.online_packing,
                use_sinq=self.use_sinq,
                sinq_iters=self.sinq_iters,
                escape_target=self.escape_target,
                k_group=eff_k_group,
                **moe_kwargs,
            )

        if is_linear_layer(layer):
            return BitLoomLinearMethod(
                self,
                spec,
                prefix=prefix,
                online_packing=self.online_packing,
                use_sinq=self.use_sinq,
                sinq_iters=self.sinq_iters,
                escape_target=self.escape_target,
                k_group=eff_k_group,
            )

        return None


def replace_linear_modules_with_bitloom(
    model: Any,
    config: BitLoomConfig | BitLoomQuantConfig | None = None,
    *,
    skip_patterns: Sequence[str] = DEFAULT_SKIP_PATTERNS,
    min_features: int = 16,
    use_sinq: bool = True,
    sinq_iters: int = 8,
    escape_target: float = 0.18,
    k_group: int = 256,
    target_device: Any = None,
) -> ModelReplacementReport:
    """Replace eligible `torch.nn.Linear` submodules in-place with fused `BitLoomLinear` modules.

    Designed for rapid end-to-end verification of HuggingFace / ModelScope checkpoints
    (e.g., Qwen3.5-0.8B / Qwen3.5-4B) directly on RTX 3080 SM86 without offline repacking.
    """
    import torch

    from bitloom_vllm.nn_linear import BitLoomLinear

    if isinstance(config, BitLoomQuantConfig):
        quant_cfg = config
        bl_cfg = config.bitloom_config
    elif isinstance(config, BitLoomConfig):
        quant_cfg = BitLoomQuantConfig(
            config,
            online_packing=True,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            escape_target=escape_target,
            k_group=k_group,
        )
        bl_cfg = config
    else:
        quant_cfg = BitLoomQuantConfig(
            online_packing=True,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            escape_target=escape_target,
            k_group=k_group,
        )
        bl_cfg = quant_cfg.bitloom_config

    # Collect target Linear modules before mutating the module tree.
    candidates: list[tuple[Any, str, str, torch.nn.Linear]] = []

    def _collect(parent: Any, prefix: str) -> None:
        for child_name, child in parent.named_children():
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, torch.nn.Linear) and not isinstance(child, BitLoomLinear):
                candidates.append((parent, child_name, full_name, child))
            else:
                _collect(child, full_name)

    _collect(model, "")

    replaced: list[str] = []
    skipped: list[str] = []
    total_bf16_bytes = 0
    total_packed_bytes = 0
    total_elems = 0

    for parent, child_name, full_name, linear in candidates:
        if (
            _matches_any_pattern(full_name, skip_patterns)
            or quant_cfg.should_skip_layer(full_name)
            or linear.in_features < min_features
            or linear.out_features < min_features
        ):
            skipped.append(full_name)
            continue

        spec = bl_cfg.spec_for_layer(full_name)
        replacement = BitLoomLinear.from_linear(
            linear,
            quant_config=quant_cfg,
            layer_spec=spec,
            prefix=full_name,
            use_sinq=use_sinq,
            sinq_iters=sinq_iters,
            escape_target=escape_target,
            k_group=k_group,
            device=target_device,
        )
        setattr(parent, child_name, replacement)

        replaced.append(full_name)
        total_bf16_bytes += replacement.weight_bytes_bf16()
        total_packed_bytes += replacement.weight_bytes_packed()
        total_elems += linear.in_features * linear.out_features

    weighted_bpw = (total_packed_bytes * 8.0 / total_elems) if total_elems else 0.0
    comp_ratio = (total_bf16_bytes / total_packed_bytes) if total_packed_bytes else 0.0

    return ModelReplacementReport(
        replaced_layers=tuple(replaced),
        skipped_layers=tuple(skipped),
        original_bf16_bytes=total_bf16_bytes,
        packed_bytes=total_packed_bytes,
        weighted_bpw=weighted_bpw,
        compression_ratio_vs_bf16=comp_ratio,
    )


__all__ = [
    "BitLoomQuantConfig",
    "BitLoomVllmPlan",
    "DEFAULT_SKIP_PATTERNS",
    "LayerPlan",
    "ModelReplacementReport",
    "build_execution_plan",
    "replace_linear_modules_with_bitloom",
]
