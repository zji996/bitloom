"""MoE tensor routing, Super Expert selection, and checkpoint discovery helpers."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.schema import SuperExpertPolicy

from bitloom_packer.encoders.checkpoint import _strip_weight_suffix
from bitloom_packer.safetensors_io import (
    SafetensorEntry,
    iter_loaded_safetensors,
    iter_safetensors_entries,
    round_f32_to_bf16,
)

DEFAULT_GOLD_V2_SINQ_TOL: float = 1e-2

_PER_EXPERT_RE = re.compile(
    r"^(?P<prefix>.+?)\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj|gate_and_up_proj|w1|w2|w3)\.weight$"
)
_CANONICAL_MOE_TAIL_RE = re.compile(r"(?:^|\.)(layers\.\d+\..+)$")


def resolve_super_expert_ids(
    layer_name: str,
    num_experts: int,
    policy: SuperExpertPolicy | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve `(super_expert_ids, backbone_expert_ids)` matching `ReverseMoEPartition`."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    eff_policy = policy if policy is not None else SuperExpertPolicy()
    raw_ids: list[int] = []
    if eff_policy.enabled:
        if layer_name in eff_policy.super_expert_indices:
            raw_ids = list(eff_policy.super_expert_indices[layer_name])
        else:
            best_prefix = ""
            for prefix, ids in eff_policy.super_expert_indices.items():
                if layer_name.startswith(prefix) and len(prefix) > len(best_prefix):
                    best_prefix = prefix
                    raw_ids = list(ids)
            if not best_prefix:
                m_tail = _CANONICAL_MOE_TAIL_RE.search(layer_name)
                if m_tail is not None:
                    tail = m_tail.group(1)
                    for prefix, ids in eff_policy.super_expert_indices.items():
                        m_cand = _CANONICAL_MOE_TAIL_RE.search(prefix)
                        if m_cand is not None and (
                            tail == m_cand.group(1) or tail.startswith(f"{m_cand.group(1)}.")
                        ):
                            raw_ids = list(ids)
                            break

    unique_super = tuple(sorted(set(int(x) for x in raw_ids)))
    if len(unique_super) > eff_policy.max_super_experts_per_layer:
        raise ValueError(
            f"layer {layer_name!r} specifies {len(unique_super)} super experts, "
            f"exceeding max_super_experts_per_layer={eff_policy.max_super_experts_per_layer}"
        )
    for eid in unique_super:
        if not (0 <= eid < num_experts):
            raise ValueError(
                f"super expert id {eid} out of range [0, {num_experts}) for layer {layer_name!r}"
            )
    super_set = set(unique_super)
    backbone_ids = tuple(eid for eid in range(num_experts) if eid not in super_set)
    return unique_super, backbone_ids


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "detach")


def _tensor_shape_3d(obj: Any, name: str) -> tuple[int, int, int]:
    shape = tuple(int(d) for d in obj.shape)
    if len(shape) != 3:
        raise ValueError(f"{name} must be a 3D tensor [E, N, K], got shape {shape}")
    return shape[0], shape[1], shape[2]


def _tensor_shape_2d(obj: Any, name: str) -> tuple[int, int]:
    shape = tuple(int(d) for d in obj.shape)
    if len(shape) != 2:
        raise ValueError(f"{name} must be a 2D tensor [N, K], got shape {shape}")
    return shape[0], shape[1]


def _extract_bf16_as_f32_numpy(obj: Any) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to exact BF16-rounded float32 NumPy."""
    if _is_torch_tensor(obj):
        import torch  # noqa: PLC0415

        with torch.no_grad():
            return obj.detach().to(dtype=torch.bfloat16).to(dtype=torch.float32).cpu().numpy()
    return round_f32_to_bf16(np.asarray(obj, dtype=np.float32))


def _discover_moe_layers_from_entries(
    by_name: Mapping[str, SafetensorEntry],
    *,
    allow_empty: bool = False,
    skip_mtp: bool = False,
) -> tuple[
    Iterator[tuple[str, dict[str, np.ndarray]]],
    set[str],
]:
    """Discover and stream 3D or per-expert 2D MoE layers from parsed safetensors entries."""
    consumed: set[str] = set()
    fused_specs: list[tuple[str, str, str, str | None, str | None]] = []

    for name, entry in sorted(by_name.items()):
        if len(entry.shape) != 3:
            continue
        if skip_mtp and _is_draft_head_tensor(name):
            continue
        for w13_suf, w2_suf in (
            (".w13_weight", ".w2_weight"),
            (".gate_up_proj", ".down_proj"),
            (".gate_up_proj.weight", ".down_proj.weight"),
            (".gate_and_up_proj", ".down_proj"),
            (".gate_and_up_proj.weight", ".down_proj.weight"),
        ):
            if name.endswith(w13_suf):
                pref = name[: -len(w13_suf)]
                cand_w2 = f"{pref}{w2_suf}"
                if cand_w2 in by_name and len(by_name[cand_w2].shape) == 3:
                    sh13 = f"{pref}.shared_w13_weight"
                    sh2 = f"{pref}.shared_w2_weight"
                    has_sh = sh13 in by_name and sh2 in by_name
                    fused_specs.append(
                        (pref, name, cand_w2, sh13 if has_sh else None, sh2 if has_sh else None)
                    )
                    consumed.update({name, cand_w2})
                    if has_sh:
                        consumed.update({sh13, sh2})
                    break

    per_exp_groups: dict[str, dict[int, dict[str, str]]] = {}
    for name, entry in by_name.items():
        if name in consumed or len(entry.shape) != 2:
            continue
        if skip_mtp and _is_draft_head_tensor(name):
            continue
        m = _PER_EXPERT_RE.match(name)
        if m is None:
            continue
        pref = m.group("prefix")
        eid = int(m.group("eid"))
        proj = m.group("proj")
        per_exp_groups.setdefault(pref, {}).setdefault(eid, {})[proj] = name

    valid_per_exp: list[tuple[str, int, tuple[str, ...]]] = []
    for pref, e_map in sorted(per_exp_groups.items()):
        num_e = len(e_map)
        if sorted(e_map.keys()) != list(range(num_e)):
            continue
        if all({"gate_proj", "up_proj", "down_proj"} <= set(e_map[i]) for i in range(num_e)):
            keys_tuple: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
        elif all({"w1", "w3", "w2"} <= set(e_map[i]) for i in range(num_e)):
            keys_tuple = ("w1", "w3", "w2")
        elif all({"gate_and_up_proj", "down_proj"} <= set(e_map[i]) for i in range(num_e)):
            keys_tuple = ("gate_and_up_proj", "down_proj")
        else:
            continue
        valid_per_exp.append((pref, num_e, keys_tuple))
        for i in range(num_e):
            for p_key in keys_tuple:
                consumed.add(e_map[i][p_key])

    if not allow_empty and not fused_specs and not valid_per_exp:
        raise ValueError("No 3D or per-expert MoE weight groups discovered")

    def _stream() -> Iterator[tuple[str, dict[str, np.ndarray]]]:
        for pref, w13_n, w2_n, sh13_n, sh2_n in fused_specs:
            names = [w13_n, w2_n]
            if sh13_n is not None and sh2_n is not None:
                names.extend([sh13_n, sh2_n])
            loaded = {
                e.name: arr for e, arr in iter_loaded_safetensors([by_name[n] for n in names])
            }
            spec: dict[str, np.ndarray] = {"w13": loaded[w13_n], "w2": loaded[w2_n]}
            if sh13_n is not None and sh2_n is not None:
                spec["shared_w13"] = loaded[sh13_n]
                spec["shared_w2"] = loaded[sh2_n]
            yield pref, spec

        for pref, num_e, keys_tuple in valid_per_exp:
            e_map = per_exp_groups[pref]
            req_entries = [by_name[e_map[i][pk]] for i in range(num_e) for pk in keys_tuple]
            loaded = {e.name: arr for e, arr in iter_loaded_safetensors(req_entries)}
            if len(keys_tuple) == 2:
                gu_k, d_k = keys_tuple
                w13_stack = np.stack([loaded[e_map[i][gu_k]] for i in range(num_e)], axis=0)
                w2_stack = np.stack([loaded[e_map[i][d_k]] for i in range(num_e)], axis=0)
            else:
                g_k, u_k, d_k = keys_tuple
                w13_stack = np.stack(
                    [
                        np.concatenate([loaded[e_map[i][g_k]], loaded[e_map[i][u_k]]], axis=0)
                        for i in range(num_e)
                    ],
                    axis=0,
                )
                w2_stack = np.stack([loaded[e_map[i][d_k]] for i in range(num_e)], axis=0)
            yield pref, {"w13": w13_stack, "w2": w2_stack}

    return _stream(), consumed


def _iter_discovered_moe_layers_from_path(
    src_path: Path,
) -> tuple[
    Iterator[tuple[str, dict[str, np.ndarray]]],
    dict[str, SafetensorEntry],
]:
    """Discover and stream 3D or per-expert 2D MoE layers from safetensors shards."""
    all_entries = list(iter_safetensors_entries(src_path))
    by_name = {e.name: e for e in all_entries}
    try:
        stream, consumed = _discover_moe_layers_from_entries(by_name, allow_empty=False)
    except ValueError as exc:
        raise ValueError(f"No 3D or per-expert MoE weight groups discovered in {src_path}") from exc
    passthrough = {k: e for k, e in by_name.items() if k not in consumed}
    return stream, passthrough


def _is_router_tensor(name: str) -> bool:
    parts = set(name.strip().lower().split("."))
    return "router" in parts


def _is_host_offload_ngram_tensor(name: str) -> bool:
    """Return True for Qwen4 PLE N-gram embedding shards offloaded to Host RAM / Optane."""
    return "ngram_embedding" in name.strip().lower()


def _is_mtp_tensor(name: str) -> bool:
    """Return True for built-in Multi-Token Prediction (MTP) draft-head tensors."""
    lower = name.strip().lower()
    return lower.startswith("mtp.") or ".mtp." in lower


def _is_draft_head_tensor(name: str) -> bool:
    """Return True for MTP, DSpark, DFlash2, or Assistant draft-head tensors kept at 0-ULP."""
    lower = name.strip().lower()
    if _is_mtp_tensor(lower):
        return True
    parts = set(lower.split("."))
    return bool({"assistant", "dflash", "dflash2", "dspark", "dspark2"} & parts)


def _per_expert_2d_moe_prefix(name: str) -> str | None:
    """Return the ``...experts`` module prefix if ``name`` is a per-expert 2D MoE weight."""
    parts = name.strip().split(".")
    for idx in range(len(parts) - 1):
        if parts[idx].lower() == "experts" and parts[idx + 1].isdigit():
            return ".".join(parts[: idx + 1])
    return None


def _is_control_plane_tensor(name: str) -> bool:
    """Return True for <1% control-plane tensors preserved in native BF16/FP32.

    Covers Gemma4 routers, Hunyuan/Hy-MT3 MoE routers (`*.mlp.gate.wg.weight`), as well as
    Qwen4 / Qwen3.5 control-plane modules:
    - ``router``
    - ``*hyper_connection*`` (``attn_hyper_connection``, ``mlp_hyper_connection``,
      ``hyper_connection_mixer``)
    - ``mhc_attn``, ``mhc_ffn``, ``loop_gate`` (SenseNova-Loop mHC routers / loop gate)
    - ``candidate_selector`` (DFlash2 codebooks & ``hidden_projection``)
    - ``*.indexer.*``
    - ``*.mlp.gate.weight``, ``*.mlp.gate.wg.weight``, and ``*.shared_expert_gate.weight``
      (never ``gate_proj`` / ``gate_and_up_proj``)
    - ``*.conv1d.*``, ``*.A_log``, ``*.dt_bias``, ``*norm*``
    - non-N-gram ``*.ple.*`` adapter tensors (e.g. ``ple.key_proj``, ``ple.value_proj``)
    """
    lower = name.strip().lower()
    parts = lower.split(".")
    part_set = set(parts)
    if "router" in part_set:
        return True
    if "hyper_connection" in lower:
        return True
    if {"mhc_attn", "mhc_ffn", "loop_gate", "candidate_selector"} & part_set:
        return True
    if "indexer" in part_set or "conv1d" in part_set:
        return True
    if "ple" in part_set and not _is_host_offload_ngram_tensor(lower):
        return True
    if parts[-1] in {"a_log", "dt_bias", "gate", "shared_expert_gate"}:
        return True
    if len(parts) >= 2 and parts[-1] == "weight" and parts[-2] in {"gate", "shared_expert_gate"}:
        return True
    if len(parts) >= 3 and parts[-1] == "weight" and parts[-2] == "wg" and parts[-3] == "gate":
        return True
    if len(parts) >= 2 and parts[-1] == "wg" and parts[-2] == "gate":
        return True
    return any("norm" in p for p in parts)


def _control_plane_skip_hint(name: str) -> str | None:
    lower = name.strip().lower()
    parts = lower.split(".")
    if "hyper_connection" in lower:
        return "hyper_connection"
    for token in ("mhc_attn", "mhc_ffn", "loop_gate", "candidate_selector"):
        if token in parts:
            return token
    if "indexer" in parts:
        return "indexer"
    if len(parts) >= 3 and parts[-1] == "weight" and parts[-2] == "wg" and parts[-3] == "gate":
        return "*.mlp.gate.wg" if len(parts) >= 4 and parts[-4] == "mlp" else "*.gate.wg"
    if len(parts) >= 2 and parts[-1] == "weight" and parts[-2] == "gate":
        return "*.mlp.gate" if len(parts) >= 3 and parts[-3] == "mlp" else "*.gate"
    if len(parts) >= 2 and parts[-1] == "weight" and parts[-2] == "shared_expert_gate":
        return "*.shared_expert_gate"
    if "ple" in parts:
        return _strip_weight_suffix(name)
    if "router" in parts:
        return "router"
    return _strip_weight_suffix(name)
