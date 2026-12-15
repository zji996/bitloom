"""Capability-driven A-FP8 policy resolution and layer tracking for BitLoom linear layers."""

from __future__ import annotations

import logging
import os
import sys
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import bitloom_kernels.afp8 as _afp8_mod
from bitloom_core.schema import FormatPrimitive
from bitloom_kernels.capability import (
    capability_cache_epoch,
    clear_capability_cache,
    probe_device_capability,
)

logger = logging.getLogger("bitloom_vllm.linear")


def _linear_facade(name: str, fallback: Any) -> Any:
    mod = sys.modules.get("bitloom_vllm.linear")
    return getattr(mod, name, fallback) if mod is not None else fallback


_AFP8_REG_WARNED_KEYS: set[tuple[int, str, str]] = set()
_TRACKED_LAYERS: list[weakref.ReferenceType[Any]] = []


@dataclass(frozen=True)
class Afp8LoadSummary:
    """Model-level observability summary for BitLoom A-FP8 Prefill policy after weight loading."""

    device: str
    prefill_mode: str
    bf16_to_fp8_ratio: float
    effective_afp8_min_m: int
    esc6_eligible_layers: int
    esc8_excluded_layers: int
    other_excluded_layers: int = 0
    registration_error: str | None = None


def _track_layer(layer: Any) -> None:
    try:
        ref = weakref.ref(layer)
    except TypeError:
        return
    alive: list[weakref.ReferenceType[Any]] = []
    seen = False
    for existing in _TRACKED_LAYERS:
        obj = existing()
        if obj is None:
            continue
        if obj is layer:
            seen = True
        alive.append(existing)
    if not seen:
        alive.append(ref)
    _TRACKED_LAYERS[:] = alive


def _inspect_layer_afp8_eligibility(layer: Any) -> tuple[bool | None, int | None, bool]:
    """Return `(is_esc6, logical_bits, afp8_eligible)` for `layer`."""
    if getattr(layer, "bitloom_q_mag", None) is not None:
        return None, 5, True
    if getattr(layer, "bitloom_offset_page_bases", None) is not None:
        return True, 7, True
    ev = getattr(layer, "bitloom_escape_values", None)
    if ev is not None:
        import torch  # noqa: PLC0415

        is_esc6 = bool(ev.dtype == torch.uint8)
        spec = getattr(layer, "bitloom_spec", None)
        default_bits = int(spec.logical_bits) if spec is not None else 7
        eff_bits = int(getattr(layer, "bitloom_logical_bits", default_bits))
        return is_esc6, eff_bits, bool(is_esc6 and eff_bits == 7)

    sm = getattr(layer, "bitloom_sign_mant", None)
    if sm is not None:
        if getattr(layer, "bitloom_group_scales", None) is not None:
            return None, 8, True
        return None, 16, False

    if hasattr(layer, "_bitloom_is_esc6"):
        raw_is_esc6 = layer._bitloom_is_esc6
        if raw_is_esc6 is not None:
            is_esc6 = bool(raw_is_esc6)
            eff_bits = int(
                getattr(
                    layer,
                    "_bitloom_logical_bits",
                    getattr(layer, "bitloom_logical_bits", 7),
                )
            )
            return is_esc6, eff_bits, bool(is_esc6 and eff_bits == 7)

    spec = getattr(layer, "bitloom_spec", None)
    if spec is not None and getattr(spec, "primitive", None) is FormatPrimitive.LUT5_SEL:
        return None, 5, True
    if spec is not None and getattr(spec, "primitive", None) is FormatPrimitive.ESCAPE_INT6:
        is_esc6 = int(getattr(spec, "escape_value_bits", 8)) == 6
        eff_bits = int(getattr(layer, "bitloom_logical_bits", spec.logical_bits))
        return is_esc6, eff_bits, bool(is_esc6 and eff_bits == 7)

    return None, None, True


def _resolve_layer_afp8_policy(layer: Any, device: Any) -> int:
    """Resolve and freeze per-layer A-FP8 policy invariants outside the `forward()` hot path."""
    norm_dev = device
    if isinstance(device, str):
        try:
            import torch  # noqa: PLC0415

            norm_dev = torch.device(device)
        except Exception:
            norm_dev = device

    is_esc6, eff_bits, eligible = _inspect_layer_afp8_eligibility(layer)
    if is_esc6 is not None:
        layer._bitloom_is_esc6 = is_esc6
    if eff_bits is not None:
        layer._bitloom_logical_bits = eff_bits
    layer._bitloom_afp8_eligible = eligible

    cap = _linear_facade("probe_device_capability", probe_device_capability)(norm_dev)
    epoch = capability_cache_epoch()
    reg_error: str | None = None
    if not eligible:
        afp8_min_m = 0
    else:
        afp8_min_m = int(cap.afp8_min_m) if cap.prefill_mode == "fp8" else 0
        if afp8_min_m > 0:
            try:
                spec_chk = getattr(layer, "bitloom_spec", None)
                is_lut5_layer = getattr(layer, "bitloom_q_mag", None) is not None or (
                    spec_chk is not None
                    and getattr(spec_chk, "primitive", None) is FormatPrimitive.LUT5_SEL
                )
                if is_lut5_layer:
                    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                        ensure_lut5_sel_ops_registered,
                    )

                    ensure_lut5_sel_ops_registered()
                else:
                    _afp8_mod.ensure_afp8_prefill_ops_registered()
            except Exception as exc:
                reg_error = f"{type(exc).__name__}: {exc}"
                warn_key = (epoch, str(norm_dev), reg_error)
                if warn_key not in _AFP8_REG_WARNED_KEYS:
                    _AFP8_REG_WARNED_KEYS.add(warn_key)
                    logger.warning(
                        "BitLoom A-FP8 prefill op registration failed on %s (%s); "
                        "falling back to WxA16 BF16 (afp8_min_m=0)",
                        norm_dev,
                        reg_error,
                    )
                afp8_min_m = 0

    layer._bitloom_afp8_min_m = afp8_min_m
    layer._bitloom_afp8_epoch = epoch
    layer._bitloom_afp8_device = norm_dev
    layer._bitloom_afp8_reg_error = reg_error
    layer._bitloom_afp8_prefill_mode = cap.prefill_mode
    layer._bitloom_afp8_probe_ratio = float(cap.bf16_to_fp8_ratio)

    env_sig = (
        epoch,
        norm_dev,
        os.environ.get("BITLOOM_PREFILL_MODE"),
        os.environ.get("BITLOOM_AFP8_MIN_M"),
        os.environ.get("BITLOOM_AFP8_RATIO_THRESHOLD"),
        os.environ.get("VLLM_BITLOOM_AFP8_PREFILL"),
    )
    layer._bitloom_afp8_policy = (env_sig, afp8_min_m)
    _track_layer(layer)
    return afp8_min_m


def _warm_layer_afp8_policy(layer: Any, device: Any) -> int:
    """Backward-compatible warmup entrypoint delegating to `_resolve_layer_afp8_policy`."""
    return _resolve_layer_afp8_policy(layer, device)


def _collect_bitloom_layers(target: Any = None) -> list[Any]:
    if target is None:
        layers: list[Any] = []
        alive: list[weakref.ReferenceType[Any]] = []
        for ref in _TRACKED_LAYERS:
            obj = ref()
            if obj is not None:
                alive.append(ref)
                layers.append(obj)
        _TRACKED_LAYERS[:] = alive
        return layers

    if hasattr(target, "modules") and callable(target.modules):
        found: list[Any] = []
        for mod in target.modules():
            if any(
                hasattr(mod, attr)
                for attr in (
                    "bitloom_q_mag",
                    "bitloom_main_plane",
                    "bitloom_escape_values",
                    "bitloom_sign_mant",
                    "bitloom_spec",
                    "_bitloom_afp8_policy",
                    "_bitloom_afp8_min_m",
                )
            ):
                found.append(mod)
        return found if found else [target]

    if isinstance(target, Iterable) and not isinstance(target, (str, bytes, Mapping)):
        return list(target)

    return [target]


def _infer_layer_device(layer: Any, fallback: Any = None) -> Any:
    if fallback is not None:
        return fallback
    for buf_name in (
        "bitloom_q_mag",
        "bitloom_main_plane",
        "bitloom_sign_mant",
        "bitloom_qweight",
        "weight",
    ):
        buf = getattr(layer, buf_name, None)
        if buf is not None and hasattr(buf, "device"):
            return buf.device
    return getattr(layer, "_bitloom_afp8_device", None)


def refresh_afp8_policy(
    target: Any = None,
    *,
    device: Any = None,
    clear_cache: bool = True,
    log_summary: bool = False,
) -> int:
    """Explicitly refresh frozen per-layer A-FP8 policies after env/config changes."""
    if clear_cache:
        clear_capability_cache()

    layers = _collect_bitloom_layers(target)
    effective_min_m = 0
    for lyr in layers:
        eff_dev = _infer_layer_device(lyr, device)
        if eff_dev is None:
            continue
        is_cuda_dev = getattr(eff_dev, "type", str(eff_dev).split(":")[0]) == "cuda"
        if device is not None or is_cuda_dev:
            resolved = _resolve_layer_afp8_policy(lyr, eff_dev)
            if resolved > effective_min_m:
                effective_min_m = resolved

    if log_summary:
        summarize_afp8_load_policy(layers if target is not None else None, device=device, log=True)
    return effective_min_m


def summarize_afp8_load_policy(
    target: Any = None,
    *,
    device: Any = None,
    log: bool = True,
) -> Afp8LoadSummary:
    """Aggregate and log model-wide A-FP8 load policy (`prefill_mode`, `min_m`, `esc6`/`esc8`)."""
    layers = _collect_bitloom_layers(target)
    esc6_eligible = 0
    esc8_excluded = 0
    other_excluded = 0
    reg_error: str | None = None
    inferred_dev: Any = device
    resolved_esc6_min_ms: list[int] = []

    for lyr in layers:
        if inferred_dev is None:
            cand_dev = _infer_layer_device(lyr)
            if cand_dev is not None:
                if getattr(cand_dev, "type", str(cand_dev).split(":")[0]) == "cuda":
                    inferred_dev = cand_dev
        is_esc6, eff_bits, eligible = _inspect_layer_afp8_eligibility(lyr)
        if is_esc6 is True:
            if eff_bits == 7 and eligible:
                esc6_eligible += 1
                min_m_attr = getattr(lyr, "_bitloom_afp8_min_m", None)
                if isinstance(min_m_attr, int):
                    resolved_esc6_min_ms.append(min_m_attr)
            else:
                other_excluded += 1
        elif is_esc6 is False:
            esc8_excluded += 1

        if reg_error is None:
            err_attr = getattr(lyr, "_bitloom_afp8_reg_error", None)
            if err_attr:
                reg_error = str(err_attr)

    if inferred_dev is None and layers:
        inferred_dev = _infer_layer_device(layers[0])
    eff_dev = inferred_dev if inferred_dev is not None else "cpu"
    cap = _linear_facade("probe_device_capability", probe_device_capability)(eff_dev)

    if resolved_esc6_min_ms:
        eff_min_m = max(resolved_esc6_min_ms)
    elif esc6_eligible > 0 and cap.prefill_mode == "fp8" and reg_error is None:
        eff_min_m = int(cap.afp8_min_m)
    else:
        eff_min_m = 0

    summary = Afp8LoadSummary(
        device=str(eff_dev),
        prefill_mode=cap.prefill_mode,
        bf16_to_fp8_ratio=float(cap.bf16_to_fp8_ratio),
        effective_afp8_min_m=eff_min_m,
        esc6_eligible_layers=esc6_eligible,
        esc8_excluded_layers=esc8_excluded,
        other_excluded_layers=other_excluded,
        registration_error=reg_error,
    )
    if log:
        logger.info(
            "BitLoom A-FP8 load policy summary [device=%s]: prefill_mode=%s "
            "bf16_to_fp8_ratio=%.2fx effective_afp8_min_m=%d esc6_eligible_layers=%d "
            "esc8_excluded_layers=%d other_excluded_layers=%d registration_error=%s",
            summary.device,
            summary.prefill_mode,
            summary.bf16_to_fp8_ratio,
            summary.effective_afp8_min_m,
            summary.esc6_eligible_layers,
            summary.esc8_excluded_layers,
            summary.other_excluded_layers,
            summary.registration_error,
        )
    return summary


def _is_compiling_or_capturing(torch_mod: Any) -> bool:
    compiler = getattr(torch_mod, "compiler", None)
    if compiler is not None and callable(getattr(compiler, "is_compiling", None)):
        if bool(compiler.is_compiling()):
            return True
    dynamo = getattr(torch_mod, "_dynamo", None)
    if dynamo is not None and callable(getattr(dynamo, "is_compiling", None)):
        if bool(dynamo.is_compiling()):
            return True
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_current_stream_capturing", None)):
        try:
            if bool(cuda.is_available()) and bool(cuda.is_current_stream_capturing()):
                return True
        except Exception:
            return False
    return False
