"""Checkpoint recipe/topology discovery, RMSNorm detection, and HF auxiliary config helpers."""

from __future__ import annotations

import fnmatch
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bitloom_core.schema import BitLoomConfig

from bitloom_packer.safetensors_io import SafetensorEntry

# Model families whose RMSNorm forward applies `x * (1.0 + self.weight)` (zero-centered).
_ZERO_CENTERED_RMSNORM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
    }
)

_ATTN_NORM_NAMES: tuple[str, ...] = (
    "input_layernorm",
    "attention_norm",
    "attn_norm",
    "ln_1",
)
_MLP_NORM_NAMES: tuple[str, ...] = (
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "ffn_norm",
    "ln_2",
)
_ATTN_SUBBLOCKS: frozenset[str] = frozenset({"self_attn", "attn", "attention"})
_LINEAR_ATTN_SUBBLOCKS: frozenset[str] = frozenset({"linear_attn", "mamba", "ssm"})
_ATTN_INPUT_PROJ_STEMS: frozenset[str] = frozenset(
    {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "qkv_proj.weight",
        "qkv.weight",
        "c_attn.weight",
        "wq.weight",
        "wk.weight",
        "wv.weight",
        "wqkv.weight",
        "W_pack.weight",
    }
)
_MLP_SUBBLOCKS: frozenset[str] = frozenset({"mlp", "feed_forward"})
_MLP_INPUT_PROJ_STEMS: frozenset[str] = frozenset(
    {
        "gate_proj.weight",
        "up_proj.weight",
        "gate_up_proj.weight",
        "fc1.weight",
        "w1.weight",
        "w3.weight",
        "c_fc.weight",
        "dense_h_to_4h.weight",
    }
)
_AUX_COPY_SUFFIXES: frozenset[str] = frozenset(
    {".json", ".txt", ".jinja", ".model", ".tiktoken", ".py", ".md", ".spm"}
)
_AUX_SKIP_FILENAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "bitloom_config.json",
        "pack_manifest.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)


def _strip_weight_suffix(tensor_name: str) -> str:
    if tensor_name.endswith(".weight"):
        return tensor_name[: -len(".weight")]
    return tensor_name


def _safe_round(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _detect_zero_centered_rmsnorm(hf_config: Mapping[str, Any] | None) -> bool:
    if not hf_config:
        return False
    top_type = str(hf_config.get("model_type", "")).strip().lower()
    if top_type in _ZERO_CENTERED_RMSNORM_MODEL_TYPES:
        return True
    text_cfg = hf_config.get("text_config")
    if isinstance(text_cfg, Mapping):
        sub_type = str(text_cfg.get("model_type", "")).strip().lower()
        if sub_type in _ZERO_CENTERED_RMSNORM_MODEL_TYPES:
            return True
    return False


def _matches_skip_pattern(name: str, patterns: Sequence[str]) -> bool:
    return any(pat in name or fnmatch.fnmatch(name, pat) for pat in patterns)


def _discover_sinq_topology(
    entries_by_name: Mapping[str, SafetensorEntry],
    selected_names: set[str],
) -> tuple[
    dict[str, tuple[str, str | None]],
    dict[str, tuple[str | None, list[str]]],
]:
    """Discover safe cross-layer SINQ absorption groups across Transformer / Qwen topologies.

    Returns:
    - ``down_to_up``: ``down_weight_name -> (up_weight_name, opt_up_bias)`` for SwiGLU/GEGLU
      gated linear branches (``down_proj -> up_proj`` or ``w2 -> w3`` when ``w1`` exists).
    - ``norm_groups``: ``norm_weight_name -> (optional_norm_bias_name, [consumer_weight_names...])``
      for sibling input projections sharing one ``input_layernorm`` or ``post_attention_layernorm``.
    """
    down_to_up: dict[str, tuple[str, str | None]] = {}
    for name in sorted(selected_names):
        down_entry = entries_by_name[name]
        if name.endswith(".down_proj.weight"):
            mlp_prefix = name[: -len(".down_proj.weight")]
            up_name = f"{mlp_prefix}.up_proj.weight"
            up_bias = f"{mlp_prefix}.up_proj.bias"
            if (
                up_name in selected_names
                and entries_by_name[up_name].shape[0] == down_entry.shape[1]
            ):
                down_to_up[name] = (up_name, up_bias if up_bias in entries_by_name else None)
        elif name.endswith(".w2.weight"):
            mlp_prefix = name[: -len(".w2.weight")]
            w1_name = f"{mlp_prefix}.w1.weight"
            up_name = f"{mlp_prefix}.w3.weight"
            up_bias = f"{mlp_prefix}.w3.bias"
            if (
                w1_name in entries_by_name
                and up_name in selected_names
                and entries_by_name[up_name].shape[0] == down_entry.shape[1]
            ):
                down_to_up[name] = (up_name, up_bias if up_bias in entries_by_name else None)

    # Index 2D tensors by block prefix to keep topology resolution O(N).
    two_d_names = [n for n, e in entries_by_name.items() if len(e.shape) == 2]
    norm_groups: dict[str, tuple[str | None, list[str]]] = {}
    claimed_consumers: set[str] = set()

    for norm_name, norm_entry in sorted(entries_by_name.items()):
        if len(norm_entry.shape) != 1 or not norm_name.endswith(".weight"):
            continue
        norm_prefix = norm_name[: -len(".weight")]
        dot_idx = norm_prefix.rfind(".")
        if dot_idx <= 0:
            continue
        block_prefix = norm_prefix[:dot_idx]
        norm_attr = norm_prefix[dot_idx + 1 :]
        hidden_dim = int(norm_entry.shape[0])
        norm_bias_name = f"{norm_prefix}.bias"
        resolved_norm_bias = norm_bias_name if norm_bias_name in entries_by_name else None

        if norm_attr in _ATTN_NORM_NAMES:
            # Guard against parallel-residual blocks where input_layernorm also feeds an MLP
            # of matching input width without a separate post_attention_layernorm.
            has_separate_mlp_norm = any(
                f"{block_prefix}.{mn}.weight" in entries_by_name for mn in _MLP_NORM_NAMES
            )
            has_parallel_mlp_consumer = False
            consumers: list[str] = []
            prefix_dot = f"{block_prefix}."
            for cand in two_d_names:
                if not cand.startswith(prefix_dot):
                    continue
                rel = cand[len(prefix_dot) :]
                parts = rel.split(".")
                if len(parts) != 3:
                    continue
                subblock, stem_part, leaf = parts[0], parts[1], parts[2]
                if leaf != "weight":
                    continue
                full_stem = f"{stem_part}.{leaf}"
                if subblock in _ATTN_SUBBLOCKS and full_stem in _ATTN_INPUT_PROJ_STEMS:
                    consumers.append(cand)
                elif subblock in _LINEAR_ATTN_SUBBLOCKS and stem_part.startswith("in_proj"):
                    consumers.append(cand)
                elif (
                    not has_separate_mlp_norm
                    and subblock in _MLP_SUBBLOCKS
                    and full_stem in _MLP_INPUT_PROJ_STEMS
                    and entries_by_name[cand].shape[1] == hidden_dim
                ):
                    has_parallel_mlp_consumer = True

            if (
                consumers
                and not has_parallel_mlp_consumer
                and all(
                    c in selected_names
                    and c not in claimed_consumers
                    and entries_by_name[c].shape[1] == hidden_dim
                    for c in consumers
                )
            ):
                ordered = sorted(consumers)
                norm_groups[norm_name] = (resolved_norm_bias, ordered)
                claimed_consumers.update(ordered)

        elif norm_attr in _MLP_NORM_NAMES:
            # In Gemma 2/3/4 sandwich-norm blocks, `post_attention_layernorm` normalizes the
            # attention output *before* the residual add, while `pre_feedforward_layernorm` is
            # the actual MLP input norm. Never absorb MLP SINQ into `post_attention_layernorm`
            # when `pre_feedforward_layernorm` is present.
            if (
                norm_attr == "post_attention_layernorm"
                and f"{block_prefix}.pre_feedforward_layernorm.weight" in entries_by_name
            ):
                continue

            # Skip MoE blocks where the MLP norm also feeds the router gate & experts.
            # Gemma 4 uses a dedicated `pre_feedforward_layernorm_2` for `experts` while `router`
            # reads raw residual, so `pre_feedforward_layernorm` feeds exclusively `mlp`.
            prefix_dot = f"{block_prefix}."
            has_dedicated_moe_norm = (
                norm_attr == "pre_feedforward_layernorm"
                and f"{block_prefix}.pre_feedforward_layernorm_2.weight" in entries_by_name
            )
            has_moe_under_block = not has_dedicated_moe_norm and any(
                n.startswith(prefix_dot)
                and (
                    n[len(prefix_dot) :].startswith(
                        ("experts.", "shared_expert", "block_sparse_moe.")
                    )
                    or ".experts." in n[len(prefix_dot) :]
                    or ".shared_expert" in n[len(prefix_dot) :]
                    or "block_sparse_moe." in n[len(prefix_dot) :]
                    or n[len(prefix_dot) :] in {"mlp.gate.weight", "feed_forward.gate.weight"}
                )
                for n in entries_by_name
            )
            if has_moe_under_block:
                continue

            consumers = []
            for cand in two_d_names:
                if not cand.startswith(prefix_dot):
                    continue
                rel = cand[len(prefix_dot) :]
                parts = rel.split(".")
                if len(parts) != 3:
                    continue
                subblock, stem_part, leaf = parts[0], parts[1], parts[2]
                if leaf != "weight":
                    continue
                full_stem = f"{stem_part}.{leaf}"
                if subblock in _MLP_SUBBLOCKS and full_stem in _MLP_INPUT_PROJ_STEMS:
                    consumers.append(cand)

            if consumers and all(
                c in selected_names
                and c not in claimed_consumers
                and entries_by_name[c].shape[1] == hidden_dim
                for c in consumers
            ):
                ordered = sorted(consumers)
                norm_groups[norm_name] = (resolved_norm_bias, ordered)
                claimed_consumers.update(ordered)

    return down_to_up, norm_groups


def _discover_unabsorbed_sibling_groups(
    entries_by_name: Mapping[str, SafetensorEntry],
    selected_names: set[str],
    claimed_consumers: set[str],
) -> dict[str, list[str]]:
    """Group unabsorbed sibling 2D projections sharing one input activation for fused vLLM layers.

    Ensures sibling shards loaded into vLLM ``MergedColumnParallelLinear`` or
    ``QKVParallelLinear`` receive bit-identical BF16 ``.input_scale`` vectors when upstream
    LayerNorm/RMSNorm absorption is not applicable (e.g. 2D
    ``*.shared_expert(s).{gate_proj,up_proj}`` / ``{w1,w3}``, unabsorbed
    ``*.mlp.{gate_proj,up_proj}``, or unabsorbed ``*.self_attn.{q_proj,k_proj,v_proj}``).
    """
    unclaimed = {n for n in selected_names if n not in claimed_consumers}
    sibling_groups: dict[str, list[str]] = {}
    grouped: set[str] = set()

    by_parent: dict[str, set[str]] = {}
    for name in sorted(unclaimed):
        if not name.endswith(".weight"):
            continue
        stem = name[: -len(".weight")]
        dot_idx = stem.rfind(".")
        if dot_idx <= 0:
            continue
        parent = stem[:dot_idx]
        leaf_proj = stem[dot_idx + 1 :]
        by_parent.setdefault(parent, set()).add(leaf_proj)

    sibling_families: tuple[tuple[str, ...], ...] = (
        ("gate_proj", "up_proj"),
        ("w1", "w3"),
        ("q_proj", "k_proj", "v_proj"),
        ("wq", "wk", "wv"),
    )

    for parent, leaves in sorted(by_parent.items()):
        for fam in sibling_families:
            present = [
                f"{parent}.{leaf}.weight"
                for leaf in fam
                if leaf in leaves and f"{parent}.{leaf}.weight" not in grouped
            ]
            if len(present) < 2:
                continue
            widths = {int(entries_by_name[n].shape[1]) for n in present}
            if len(widths) != 1:
                continue
            sibling_groups[f"{parent}::{','.join(fam)}"] = present
            grouped.update(present)

    return sibling_groups


def _copy_hf_auxiliary_files(
    src_path: Path,
    dst_path: Path,
    *,
    hf_config: Mapping[str, Any] | None,
    bitloom_config: BitLoomConfig,
) -> None:
    """Copy tokenizer/preprocessor files and write `config.json` with `quantization_config`."""
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".npz"}
    if src_path.is_dir() and src_path.resolve() != dst_path.resolve():
        for item in sorted(src_path.iterdir()):
            if item.name.startswith(".") or item.name in _AUX_SKIP_FILENAMES:
                continue
            if item.is_file():
                if item.suffix in weight_suffixes:
                    continue
                if item.suffix in _AUX_COPY_SUFFIXES or item.name in {"LICENSE", "NOTICE"}:
                    shutil.copy2(item, dst_path / item.name)
            elif item.is_dir():
                sub_files = [
                    sub
                    for sub in sorted(item.rglob("*"))
                    if sub.is_file()
                    and not sub.name.startswith(".")
                    and sub.suffix not in weight_suffixes
                    and (sub.suffix in _AUX_COPY_SUFFIXES or sub.name in {"LICENSE", "NOTICE"})
                ]
                for sub in sub_files:
                    rel = sub.relative_to(src_path)
                    target = dst_path / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sub, target)

    out_hf_cfg: dict[str, Any] = dict(hf_config) if hf_config is not None else {}
    hf_quant_cfg: dict[str, Any] = {
        "quant_method": "bitloom",
        "format_version": bitloom_config.format_version,
        "online_packing": False,
        "activation_dtype": bitloom_config.activation_dtype.value,
        "primitive": bitloom_config.default_layer_spec.primitive.value,
        "logical_bits": bitloom_config.default_layer_spec.logical_bits,
        "k_group": bitloom_config.default_layer_spec.k_group,
        "sinq_absorbed": bitloom_config.default_layer_spec.sinq_absorbed,
        "skip_layers": list(bitloom_config.metadata.get("skip_layers", [])),
        "config_file": "bitloom_config.json",
    }
    if bitloom_config.default_layer_spec.escape_value_bits != 8:
        hf_quant_cfg["escape_value_bits"] = bitloom_config.default_layer_spec.escape_value_bits
    if bitloom_config.layer_overrides:
        hf_quant_cfg["layer_overrides"] = {
            k: v.to_dict() for k, v in bitloom_config.layer_overrides.items()
        }
    if bitloom_config.super_expert_policy.enabled:
        hf_quant_cfg["super_expert_policy"] = bitloom_config.super_expert_policy.to_dict()
    for opt_key in ("lm_head_bitmap_bf16", "draft_quant_mode", "quantize_multimodal_towers"):
        if opt_key in bitloom_config.metadata:
            hf_quant_cfg[opt_key] = bitloom_config.metadata[opt_key]
    out_hf_cfg["quantization_config"] = hf_quant_cfg
    (dst_path / "config.json").write_text(json.dumps(out_hf_cfg, indent=2) + "\n", encoding="utf-8")
