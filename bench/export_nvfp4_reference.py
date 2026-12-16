#!/usr/bin/env python3
"""Reference NVFP4 exporter & EP load-balance planner for the 3-model v2 benchmark matrix.

Provides two zero-extra-dependency subcommands:
  1. `nvfp4`: Generates a reproducible `compressed-tensors` `nvfp4-pack-quantized`
     checkpoint (e.g., for Qwen3.5-4B) directly from a BF16 master using vLLM's built-in
     `ref_nvfp4_quant` utility (zero external quantization packages required), skipping
     `embed_tokens`, `lm_head`, `model.visual.*`, and `mtp.*`, plus emitting
     `calibration_manifest.json` and `SHA256SUMS`.
  2. `ep-plan`: Collects deterministic corpus MoE routing activation statistics on a
     BitLoom Gold v2 MoE checkpoint (Gemma 4 26B / Qwen4-35B) and solves a balanced
     `ep_balance_plan.json` via `bitloom_vllm.ep_balance` without repacking weights.

All heavy ML imports (`torch`, `transformers`, `vllm`, `safetensors`) are deferred so
CLI parsing and pure-CPU helpers run cleanly in minimal environments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_vllm.ep_balance import (  # noqa: E402
    EP_BALANCE_PLAN_FILENAME,
    EPBalancePlan,
    LayerRoutingStatsInput,
    balance_model_experts,
    collect_routing_stats,
)

DEFAULT_CORPUS_JSON = "eval/corpora/builtin_multi_domain.json"
DEFAULT_SKIP_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "model.visual",
    "visual.",
    "vision_tower",
    "multi_modal_projector",
    "mtp.",
    ".mtp.",
    "mhc_attn",
    "mhc_ffn",
    "loop_gate",
)
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
_E2M1_POS_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_FULL_LUT = np.concatenate([_E2M1_POS_LEVELS, -_E2M1_POS_LEVELS]).astype(np.float32)


def should_skip_nvfp4_linear(
    module_name: str,
    *,
    extra_skip: Sequence[str] = (),
) -> bool:
    """Return True if a linear module must remain unquantized BF16 in NVFP4 export."""
    clean = module_name.strip().lower()
    if clean in ("lm_head", "embed_tokens") or clean.endswith((".lm_head", ".embed_tokens")):
        return True
    if clean.startswith("mtp.") or ".mtp." in clean:
        return True
    if clean.startswith(("model.visual.", "visual.", "vision_tower.")):
        return True
    for needle in (*DEFAULT_SKIP_SUBSTRINGS, *(s.lower() for s in extra_skip)):
        if needle and needle in clean:
            return True
    return False


def pack_fp4_e2m1_nibbles_numpy(fp4_values: np.ndarray) -> np.ndarray:
    """Encode float E2M1 values `[N, K]` (even K) into little-endian uint8 `[N, K // 2]`."""
    arr = np.asarray(fp4_values, dtype=np.float32)
    if arr.ndim != 2 or (arr.shape[1] % 2) != 0:
        raise ValueError(f"Expected 2D array with even K, got shape {arr.shape}")
    sign_bit = (np.signbit(arr).astype(np.uint8) & np.uint8(1)) << np.uint8(3)
    abs_vals = np.abs(arr)
    # Map each magnitude to nearest E2M1 index in 0..7
    diffs = np.abs(abs_vals[..., None] - _E2M1_POS_LEVELS[None, None, :])
    mag_code = np.argmin(diffs, axis=-1).astype(np.uint8)
    nibbles = np.where(mag_code == 0, np.uint8(0), sign_bit | mag_code)
    lo = nibbles[:, 0::2] & np.uint8(0x0F)
    hi = (nibbles[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return np.ascontiguousarray(lo | hi)


def unpack_fp4_e2m1_nibbles_numpy(packed_u8: np.ndarray) -> np.ndarray:
    """Decode little-endian uint8 `[N, K // 2]` E2M1 nibbles back to float32 `[N, K]`."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D uint8 array, got shape {arr.shape}")
    n_rows, half_k = arr.shape
    nibbles = np.empty((n_rows, half_k * 2), dtype=np.uint8)
    nibbles[:, 0::2] = arr & np.uint8(0x0F)
    nibbles[:, 1::2] = (arr >> np.uint8(4)) & np.uint8(0x0F)
    return _E2M1_FULL_LUT[nibbles]


def build_compressed_tensors_quant_config(
    *,
    ignore_patterns: Sequence[str] | None = None,
    group_size: int = 16,
) -> dict[str, Any]:
    """Return standard vLLM `compressed-tensors` `nvfp4-pack-quantized` config block."""
    ignores = list(
        ignore_patterns
        if ignore_patterns is not None
        else [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*visual.*",
            "re:.*vision_tower.*",
            "re:.*mtp.*",
            "re:.*mhc_attn.*",
            "re:.*mhc_ffn.*",
            "re:.*loop_gate.*",
        ]
    )
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "ignore": ignores,
        "global_compression_ratio": None,
        "kv_cache_scheme": None,
        "config_groups": {
            "group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": False,
                    "strategy": "tensor_group",
                    "group_size": int(group_size),
                    "scale_dtype": "torch.float8_e4m3fn",
                    "zp_dtype": None,
                },
                "input_activations": {
                    "num_bits": 4,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": "local",
                    "strategy": "tensor_group",
                    "group_size": int(group_size),
                    "scale_dtype": "torch.float8_e4m3fn",
                    "zp_dtype": None,
                },
                "output_activations": None,
            }
        },
    }


def sha256_file(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(
    directory: Path,
    *,
    exclude: Sequence[str] = ("SHA256SUMS",),
) -> dict[str, str]:
    """Write deterministic `SHA256SUMS` covering all regular files directly under `directory`."""
    skip = set(exclude)
    checksums: dict[str, str] = {}
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name in skip:
            continue
        checksums[entry.name] = sha256_file(entry)
    lines = [f"{digest}  {name}" for name, digest in checksums.items()]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums


def _load_corpus_texts(corpus_path: Path) -> tuple[list[dict[str, Any]], str]:
    raw_text = corpus_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    data = json.loads(raw_text)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON list corpus in {corpus_path}")
    return data, digest


def _copy_aux_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy tokenizer and auxiliary JSON/model files (excluding weights & manifests)."""
    skip_suffixes = (".safetensors", ".bin", ".pt", ".pth")
    skip_names = {
        "config.json",
        "model.safetensors.index.json",
        "SHA256SUMS",
        "calibration_manifest.json",
    }
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.name.startswith(".") or entry.name in skip_names:
            continue
        if entry.suffix.lower() in skip_suffixes:
            continue
        shutil.copy2(entry, dst_dir / entry.name)


def run_export_nvfp4(args: argparse.Namespace) -> dict[str, Any]:
    """Export a standard `compressed-tensors` `nvfp4-pack-quantized` checkpoint."""
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # noqa: PLC0415
        ref_nvfp4_quant,
    )

    t0 = time.perf_counter()
    bf16_dir = Path(args.bf16_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    corpus_path = Path(args.corpus).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(args.seed))
    samples, corpus_sha = _load_corpus_texts(corpus_path)
    trust_remote_code = bool(getattr(args, "trust_remote_code", True))
    tokenizer = AutoTokenizer.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=trust_remote_code
    )
    hf_cfg = AutoConfig.from_pretrained(
        str(bf16_dir), local_files_only=True, trust_remote_code=trust_remote_code
    )

    dev = torch.device(args.device)
    device_map = getattr(args, "device_map", None)
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "trust_remote_code": trust_remote_code,
        "use_kernels": False,
    }
    if device_map:
        load_kwargs["device_map"] = device_map
    try:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        model = AutoModelForImageTextToText.from_pretrained(str(bf16_dir), **load_kwargs)
    except Exception:  # noqa: BLE001
        model = AutoModelForCausalLM.from_pretrained(str(bf16_dir), **load_kwargs)
    if not device_map:
        model = model.to(dev)
    model.eval()
    emb_mod = model.get_input_embeddings()
    input_dev = (
        emb_mod.weight.device
        if (
            emb_mod is not None
            and hasattr(emb_mod, "weight")
            and emb_mod.weight.device.type != "meta"
        )
        else dev
    )

    # 1. Single-pass deterministic activation calibration hooks
    act_amax: dict[str, float] = {}
    hooks: list[Any] = []
    target_linears: dict[str, Any] = {}
    skipped_linears: list[str] = []

    for mod_name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if should_skip_nvfp4_linear(mod_name) or (mod.in_features % 16) != 0:
            skipped_linears.append(mod_name)
            continue
        target_linears[mod_name] = mod

        def _make_hook(name: str) -> Any:
            def _hook(_module: Any, inputs: tuple[Any, ...]) -> None:
                if not inputs or inputs[0] is None:
                    return
                x = inputs[0]
                if not isinstance(x, torch.Tensor) or x.numel() == 0:
                    return
                cur = float(x.detach().abs().max().item())
                prev = act_amax.get(name, 0.0)
                if cur > prev:
                    act_amax[name] = cur

            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook(mod_name)))

    from eval.gate1_ppl_kl import encode_text_with_bos  # noqa: PLC0415

    # Compatibility shim: SenseNova-Loop remote code references Qwen3_5ModelOutputWithPast,
    # which newer transformers (>=5.25) replaced with BaseModelOutputWithPast.
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as _q35_hf  # noqa: PLC0415

        if not hasattr(_q35_hf, "Qwen3_5ModelOutputWithPast") and hasattr(
            _q35_hf, "BaseModelOutputWithPast"
        ):
            _q35_hf.Qwen3_5ModelOutputWithPast = _q35_hf.BaseModelOutputWithPast  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    with torch.no_grad():
        for sample in samples:
            ids = encode_text_with_bos(tokenizer, sample["text"], max_length=int(args.max_seq_len))
            input_ids = torch.tensor([ids], dtype=torch.long, device=input_dev)
            model(input_ids=input_ids, use_cache=False)

    for h in hooks:
        h.remove()

    # 2. Pack target linear weights into standard compressed-tensors NVFP4 format
    packed_state: dict[str, torch.Tensor] = {}
    quantized_names: list[str] = []
    full_sd = model.state_dict()
    quant_weight_keys = {f"{name}.weight" for name in target_linears}

    with torch.no_grad():
        for key, tensor in full_sd.items():
            if key not in quant_weight_keys:
                packed_state[key] = tensor.detach().cpu().contiguous()
                continue
            mod_name = key[: -len(".weight")]
            w_gpu = tensor.detach().to(device=dev, dtype=torch.float32).contiguous()
            w_amax = max(float(w_gpu.abs().max().item()), 1e-12)
            x_amax = max(float(act_amax.get(mod_name, 1.0)), 1e-12)
            # compressed-tensors stores inverse global scales: gs_inv = (6 * 448) / amax
            wgs_inv = torch.tensor(
                [(FP4_E2M1_MAX * FP8_E4M3_MAX) / w_amax],
                dtype=torch.float32,
                device=dev,
            )
            igs_inv = torch.tensor(
                [(FP4_E2M1_MAX * FP8_E4M3_MAX) / x_amax],
                dtype=torch.float32,
                device=dev,
            )
            w_fp4, w_bs = ref_nvfp4_quant(w_gpu, wgs_inv, 16)
            wp_np = pack_fp4_e2m1_nibbles_numpy(w_fp4.detach().cpu().numpy())
            packed_state[f"{mod_name}.weight_packed"] = torch.from_numpy(wp_np)
            packed_state[f"{mod_name}.weight_scale"] = (
                w_bs.detach().to(torch.float8_e4m3fn).cpu().contiguous()
            )
            packed_state[f"{mod_name}.weight_global_scale"] = wgs_inv.detach().cpu().contiguous()
            packed_state[f"{mod_name}.input_global_scale"] = igs_inv.detach().cpu().contiguous()
            quantized_names.append(mod_name)

    del model, full_sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Save sharded or single safetensors + config.json + manifest + SHA256SUMS
    max_shard_bytes = int(float(args.max_shard_gb) * (1024**3))
    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k in sorted(packed_state):
        t = packed_state[k]
        nbytes = int(t.numel() * t.element_size())
        if cur_shard and (cur_bytes + nbytes) > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = t
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    if len(shards) == 1:
        fname = "model.safetensors"
        save_file(shards[0], str(out_dir / fname))
        for k, t in shards[0].items():
            weight_map[k] = fname
            total_tensor_bytes += int(t.numel() * t.element_size())
    else:
        n_sh = len(shards)
        for idx, sh in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_sh:05d}.safetensors"
            save_file(sh, str(out_dir / fname))
            for k, t in sh.items():
                weight_map[k] = fname
                total_tensor_bytes += int(t.numel() * t.element_size())
        index_obj = {"metadata": {"total_size": total_tensor_bytes}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )

    _copy_aux_files(bf16_dir, out_dir)
    raw_cfg = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))
    raw_cfg["quantization_config"] = build_compressed_tensors_quant_config()
    (out_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "bitloom.nvfp4_reference.v1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint_origin": "reference_compressed_tensors_nvfp4_g16",
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "group_size": 16,
        "seed": int(args.seed),
        "max_seq_len": int(args.max_seq_len),
        "corpus_samples": len(samples),
        "corpus_sha256": corpus_sha,
        "architecture": getattr(hf_cfg, "architectures", None),
        "quantized_linear_count": len(quantized_names),
        "skipped_linear_count": len(skipped_linears),
        "quantized_linears": sorted(quantized_names),
        "skipped_linears": sorted(skipped_linears),
        "total_tensor_bytes": total_tensor_bytes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "calibration_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    checksums = write_sha256sums(out_dir)
    manifest["sha256_file_count"] = len(checksums)
    print(
        f"[export-nvfp4] Wrote {len(quantized_names)} quantized linears "
        f"({total_tensor_bytes / (1024**3):.2f} GiB) -> {out_dir}",
        flush=True,
    )
    return manifest


def build_ep_plan_from_routing_traces(
    layer_topk_ids: Mapping[str, np.ndarray],
    *,
    num_experts_by_layer: Mapping[str, int],
    ep_size: int = 2,
    super_experts_by_layer: Mapping[str, Sequence[int]] | None = None,
    expert_bytes_by_layer: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    tokens_per_step: int = 3,
    metadata: Mapping[str, Any] | None = None,
) -> EPBalancePlan:
    """Solve a whole-model `EPBalancePlan` from collected per-layer `[tokens, top_k]` routes."""
    layer_stats: dict[str, LayerRoutingStatsInput] = {}
    for layer_name in sorted(layer_topk_ids):
        num_e = int(num_experts_by_layer[layer_name])
        routes = np.asarray(layer_topk_ids[layer_name], dtype=np.int32)
        if tokens_per_step > 1 and routes.shape[0] >= tokens_per_step:
            usable = (routes.shape[0] // tokens_per_step) * tokens_per_step
            routes = routes[:usable]
        freq, cooccur = collect_routing_stats(
            routes,
            num_experts=num_e,
            tokens_per_step=tokens_per_step,
        )
        supers = (
            tuple(int(x) for x in super_experts_by_layer.get(layer_name, ()))
            if super_experts_by_layer is not None
            else ()
        )
        ebytes = (
            expert_bytes_by_layer.get(layer_name) if expert_bytes_by_layer is not None else None
        )
        layer_stats[layer_name] = LayerRoutingStatsInput(
            freq=freq,
            cooccur=cooccur,
            expert_bytes=ebytes,
            super_experts=supers,
            eval_topk_ids=routes,
            tokens_per_step=tokens_per_step,
        )
    return balance_model_experts(layer_stats, ep_size=int(ep_size), metadata=metadata)


def _extract_super_experts_from_dir(model_dir: Path) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Extract per-layer super_expert_ids and num_experts from manifest or bitloom_config."""
    supers: dict[str, list[int]] = {}
    num_e_map: dict[str, int] = {}
    manifest_path = model_dir / "pack_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rec in manifest.get("moe_layers", []):
            pref = str(rec.get("prefix", ""))
            if not pref:
                continue
            supers[pref] = [int(x) for x in rec.get("super_expert_ids", ())]
            if "num_experts" in rec:
                num_e_map[pref] = int(rec["num_experts"])
    bcfg_path = model_dir / "bitloom_config.json"
    if bcfg_path.is_file():
        bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
        pol = bcfg.get("super_expert_policy", {})
        for pref, ids in (pol.get("super_expert_indices") or {}).items():
            supers.setdefault(str(pref), [int(x) for x in ids])
    return supers, num_e_map


def run_generate_ep_plan(args: argparse.Namespace) -> EPBalancePlan:
    """Collect MoE routing stats on standard corpus and write `ep_balance_plan.json`."""
    import torch  # noqa: PLC0415
    from bitloom_packer.safetensors_io import iter_safetensors_entries  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir).resolve()
    corpus_path = Path(args.corpus).resolve()
    out_path = (
        Path(args.out_plan).resolve() if args.out_plan else (model_dir / EP_BALANCE_PLAN_FILENAME)
    )

    bcfg_path = model_dir / "bitloom_config.json"
    if args.require_format_v2 and bcfg_path.is_file():
        bcfg = json.loads(bcfg_path.read_text(encoding="utf-8"))
        if str(bcfg.get("format_version", "")) != "0.2":
            fv = bcfg.get("format_version")
            raise SystemExit(f"[ep-plan] Refusing non-v2 checkpoint format_version={fv!r}")

    samples, corpus_sha = _load_corpus_texts(corpus_path)
    tok_src = str(args.bf16_dir) if args.bf16_dir else str(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
    hf_cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    top_k = int(getattr(tcfg, "top_k_experts", getattr(tcfg, "num_experts_per_tok", 8)))
    default_num_e = int(getattr(tcfg, "num_experts", 128))

    supers_map, num_e_map = _extract_super_experts_from_dir(model_dir)
    entries = {e.name: e for e in iter_safetensors_entries(model_dir)}

    # Locate router gate weights directly in safetensors (zero repacking, < 100 MiB VRAM).
    router_keys = sorted(
        k
        for k in entries
        if k.endswith((".router.proj.weight", ".mlp.gate.weight")) and ".mtp." not in k
    )
    if not router_keys:
        raise RuntimeError(f"No MoE router gate weights discovered in {model_dir}")

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    from eval.gate1_ppl_kl import encode_text_with_bos  # noqa: PLC0415

    # Build deterministic token embeddings for corpus samples to drive router logits.
    token_ids_list: list[torch.Tensor] = []
    for sample in samples:
        ids = encode_text_with_bos(tokenizer, sample["text"], max_length=int(args.max_seq_len))
        token_ids_list.append(torch.tensor(ids, dtype=torch.long))
    all_ids = torch.cat(token_ids_list, dim=0)

    # Load embedding table (either native BF16 or unpacked from BitLoom bitmap_bf16).
    embed_key = next(
        (k for k in entries if k.endswith("embed_tokens.weight") and ".mtp." not in k), None
    )
    if embed_key is not None:
        e_ent = entries[embed_key]
        with safe_open(str(e_ent.shard_path), framework="pt", device="cpu") as fh:
            emb_w = fh.get_tensor(embed_key).to(dtype=torch.float32)
        hidden = emb_w[all_ids].to(device=dev)
    else:
        from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight  # noqa: PLC0415
        from bitloom_kernels.ops import bitmap_bf16_embedding  # noqa: PLC0415

        emb_pref = next(
            k[: -len(".sign_mant")]
            for k in entries
            if k.endswith("embed_tokens.sign_mant") and ".mtp." not in k
        )
        bm_tensors: dict[str, torch.Tensor] = {}
        for suf in (
            "sign_mant",
            "exp_bitmap",
            "exp_dict",
            "escape_exps",
            "block_escape_offsets",
        ):
            ent = entries[f"{emb_pref}.{suf}"]
            with safe_open(str(ent.shard_path), framework="pt", device="cpu") as fh:
                bm_tensors[suf] = fh.get_tensor(ent.name).to(dev)
        bm_gw = BitmapBf16GpuWeight.from_tensors(
            bm_tensors, prefix="", in_features=int(tcfg.hidden_size), device=dev
        )
        hidden = bitmap_bf16_embedding(
            all_ids.to(dev),
            bm_gw.sign_mant,
            bm_gw.exp_bitmap,
            bm_gw.exp_dict,
            bm_gw.escape_exps,
            bm_gw.block_escape_offsets,
            bm_gw.in_features,
        ).to(dtype=torch.float32)

    # Normalize token representations (RMSNorm) before router projection.
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    layer_topk: dict[str, np.ndarray] = {}
    resolved_num_e: dict[str, int] = {}
    for rk in router_keys:
        ent = entries[rk]
        with safe_open(str(ent.shard_path), framework="pt", device="cpu") as fh:
            w_router = fh.get_tensor(rk).to(device=dev, dtype=torch.float32)
        logits = torch.nn.functional.linear(hidden, w_router)
        topk_idx = torch.topk(logits, k=min(top_k, int(w_router.shape[0])), dim=-1).indices
        # Map router weight key to canonical MoE experts layer prefix
        if rk.endswith(".router.proj.weight"):
            moe_pref = rk[: -len(".router.proj.weight")] + ".experts"
        else:
            moe_pref = rk[: -len(".gate.weight")] + ".experts"
        layer_topk[moe_pref] = topk_idx.detach().cpu().numpy().astype(np.int32)
        resolved_num_e[moe_pref] = num_e_map.get(moe_pref, int(w_router.shape[0]) or default_num_e)

    plan = build_ep_plan_from_routing_traces(
        layer_topk,
        num_experts_by_layer=resolved_num_e,
        ep_size=int(args.ep_size),
        super_experts_by_layer=supers_map,
        tokens_per_step=int(args.tokens_per_step),
        metadata={
            "corpus_sha256": corpus_sha,
            "corpus_samples": len(samples),
            "total_tokens": int(all_ids.numel()),
            "ep_size": int(args.ep_size),
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        },
    )
    saved = plan.save(out_path)
    agg = plan.aggregate_summary()
    print(
        f"[ep-plan] Saved {saved} ({agg['num_layers']} layers, ep_size={args.ep_size}, "
        f"p95_skew {agg.get('mean_before_p95_skew')} -> {agg.get('mean_after_p95_skew')})",
        flush=True,
    )
    return plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export reference compressed-tensors NVFP4 checkpoints or EP balance plans."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_nv = sub.add_parser(
        "nvfp4",
        help="Generate standard compressed-tensors nvfp4-pack-quantized reference weights.",
    )
    p_nv.add_argument("--bf16-dir", type=Path, required=True, help="Source BF16 checkpoint dir.")
    p_nv.add_argument("--output-dir", type=Path, required=True, help="Output NVFP4 directory.")
    p_nv.add_argument("--corpus", type=Path, default=Path(DEFAULT_CORPUS_JSON))
    p_nv.add_argument("--max-seq-len", type=int, default=1024)
    p_nv.add_argument("--seed", type=int, default=42)
    p_nv.add_argument("--device", type=str, default="cuda:0")
    p_nv.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional transformers device_map (e.g. 'auto' across multiple GPUs for 9B+ models).",
    )
    p_nv.add_argument("--max-shard-gb", type=float, default=4.5)
    p_nv.add_argument("--trust-remote-code", action="store_true", default=True)
    p_nv.add_argument(
        "--no-trust-remote-code",
        dest="trust_remote_code",
        action="store_false",
    )

    p_ep = sub.add_parser(
        "ep-plan",
        help="Collect corpus MoE routing stats and write ep_balance_plan.json (zero repacking).",
    )
    p_ep.add_argument("--model-dir", type=Path, required=True, help="BitLoom Gold v2 MoE dir.")
    p_ep.add_argument("--bf16-dir", type=Path, default=None, help="Optional BF16 tokenizer dir.")
    p_ep.add_argument("--corpus", type=Path, default=Path(DEFAULT_CORPUS_JSON))
    p_ep.add_argument("--ep-size", type=int, default=2)
    p_ep.add_argument("--max-seq-len", type=int, default=1024)
    p_ep.add_argument("--tokens-per-step", type=int, default=3)
    p_ep.add_argument("--device", type=str, default="cuda:0")
    p_ep.add_argument("--out-plan", type=Path, default=None)
    p_ep.add_argument("--require-format-v2", action="store_true", default=True)
    p_ep.add_argument("--no-require-format-v2", dest="require_format_v2", action="store_false")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "nvfp4":
        run_export_nvfp4(args)
        return 0
    if args.command == "ep-plan":
        run_generate_ep_plan(args)
        return 0
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
