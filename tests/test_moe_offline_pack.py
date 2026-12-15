"""Tests for offline 3D Reverse MoE packing and `BitLoomFusedMoEMethod` TP/EP `weight_loader`."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import EscapeInt6BlockPack, unpack_escape_int6_matrix  # noqa: E402
from bitloom_core.schema import (  # noqa: E402
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    SuperExpertPolicy,
)
from bitloom_packer.cli import build_parser  # noqa: E402
from bitloom_packer.encoders.checkpoint import pack_model_dir, resolve_pack_device  # noqa: E402
from bitloom_packer.encoders.moe_checkpoint import (  # noqa: E402
    export_packed_moe_layer,
    pack_gold_checkpoint,
    pack_moe_checkpoint,
    resolve_super_expert_ids,
)
from bitloom_packer.safetensors_io import (  # noqa: E402
    iter_safetensors_entries,
    write_safetensors_file,
)
from bitloom_vllm.config import BitLoomQuantConfig  # noqa: E402
from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: E402
from bitloom_vllm.moe_weight_loader import (  # noqa: E402
    OFFLINE_MOE_PARAM_NAMES,
    feed_offline_moe_weights,
)
from bitloom_vllm.plugin import register  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = (
    pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")
    if pytest is not None
    else (lambda fn: fn)
)


def _load_safetensors_torch(st_path: Path, device: str = "cpu") -> dict[str, Any]:
    import torch

    if importlib.util.find_spec("safetensors") is not None:
        from safetensors.torch import load_file

        return load_file(str(st_path), device=device)

    out: dict[str, Any] = {}
    entries = list(iter_safetensors_entries(st_path))
    with st_path.open("rb") as fh:
        for e in entries:
            begin, end = e.data_offsets
            fh.seek(e.data_start + begin)
            raw = fh.read(end - begin)
            if e.dtype == "U32":
                arr = np.frombuffer(raw, dtype="<u4").reshape(e.shape)
                t = torch.from_numpy(arr.view(np.int32).copy()).view(torch.uint32)
            elif e.dtype == "I8":
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.int8).reshape(e.shape).copy())
            elif e.dtype == "F32":
                t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(e.shape).copy())
            elif e.dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(e.shape)
                t = torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16)
            else:
                raise ValueError(f"Unexpected dtype {e.dtype}")
            out[e.name] = t.to(device)
    return out


def _build_offline_test_layer(
    qcfg: BitLoomQuantConfig,
    st_tensors: dict[str, Any],
    *,
    prefix: str,
    global_experts: int,
    h_dim: int,
    inter_full: int,
    dev: Any,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
    reverse_feed: bool = False,
) -> Any:
    import torch

    lyr = torch.nn.Module()
    lyr.global_num_experts = global_experts  # type: ignore[assignment]
    lyr.num_experts = global_experts // ep_size  # type: ignore[assignment]
    lyr.tp_size = tp_size  # type: ignore[assignment]
    lyr.tp_rank = tp_rank  # type: ignore[assignment]
    lyr.ep_size = ep_size  # type: ignore[assignment]
    lyr.ep_rank = ep_rank  # type: ignore[assignment]
    qm = qcfg.get_quant_method(lyr, prefix)
    with dev:
        qm.create_weights(
            lyr,
            global_experts // ep_size,
            h_dim,
            inter_full // tp_size,
            params_dtype=torch.bfloat16,
            global_num_experts=global_experts,
        )
    assert not hasattr(lyr, "w13_weight") and not hasattr(lyr, "w2_weight")
    assert sum(p.numel() for p in lyr.parameters()) == 0
    items = list(st_tensors.items())
    if reverse_feed:
        items = list(reversed(items))
    loaded = feed_offline_moe_weights(lyr, items, prefix=prefix)
    assert len(loaded) >= 8
    qm.process_weights_after_loading(lyr)
    assert len(list(lyr.parameters())) == 0
    lyr.quant_method = qm  # type: ignore[assignment]
    return lyr


def _reference_repacked_w2_shard_gemm(
    full_lyr: Any,
    act_r: Any,
    b_slots: Any,
    *,
    h_dim: int,
    inter_full: int,
    g0: int,
    g1: int,
    k_group: int = 256,
) -> Any:
    import torch
    from bitloom_kernels.escape_int6 import (
        EscapeInt6GpuWeight,
        pack_escape_int6_for_gpu,
        unpack_escape_int6_from_gpu,
    )
    from bitloom_kernels.ops import escape_int6_moe_gemm

    dev = act_r.device
    e_b = int(full_lyr.bitloom_w2_main_plane.shape[0])
    bpe = h_dim * ((inter_full + k_group - 1) // k_group)
    ref_mp, ref_ev, ref_bo, cur_e = [], [], [], 0
    for s in range(e_b):
        bo_s = full_lyr.bitloom_w2_block_escape_offsets[s * bpe : (s + 1) * bpe + 1].long()
        e0, e1 = int(bo_s[0].item()), int(bo_s[-1].item())
        q_full = unpack_escape_int6_from_gpu(
            EscapeInt6GpuWeight(
                main_plane=full_lyr.bitloom_w2_main_plane[s],
                escape_values=full_lyr.bitloom_w2_escape_values[e0:e1],
                block_escape_offsets=(bo_s - e0).to(torch.uint32),
                row_scale=full_lyr.bitloom_w2_row_scale[s],
                out_features=h_dim,
                in_features=inter_full,
                logical_bits=7,
                k_group=k_group,
            ),
            dequantize=False,
        )
        p_half = pack_escape_int6_for_gpu(
            q_full[:, g0:g1].to(dev),
            full_lyr.bitloom_w2_row_scale[s],
            logical_bits=7,
            k_group=k_group,
        )
        ref_mp.append(p_half.main_plane)
        ref_ev.append(p_half.escape_values)
        ref_bo.append(p_half.block_escape_offsets[:-1].long() + cur_e)
        cur_e += int(p_half.escape_values.numel())
    ref_bo_t = torch.cat([*ref_bo, torch.tensor([cur_e], device=dev)], dim=0).to(torch.uint32)
    isc = full_lyr.bitloom_w2_input_scale
    return escape_int6_moe_gemm(
        act_r,
        b_slots,
        torch.stack(ref_mp, dim=0),
        torch.cat(ref_ev, dim=0),
        ref_bo_t,
        full_lyr.bitloom_w2_row_scale,
        input_scale=(isc[:, g0:g1] if isc is not None else None),
        top_k=1,
    )


def _build_real_vllm_routed_experts(
    qcfg: BitLoomQuantConfig,
    st_tensors: dict[str, Any],
    *,
    prefix: str,
    num_e: int,
    h_dim: int,
    inter: int,
    dev: Any,
    tp_size: int,
    tp_rank: int,
    ep_size: int,
    ep_rank: int,
) -> Any:
    import torch

    act_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.activation")
    cfg_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.config")
    emm_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.expert_map_manager")
    re_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.routed_experts")
    utils_mod = importlib.import_module("vllm.model_executor.models.utils")

    mpc = cfg_mod.FusedMoEParallelConfig(
        tp_size=tp_size,
        pcp_size=1,
        dp_size=1,
        ep_size=ep_size,
        tp_rank=tp_rank,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=ep_rank,
        sp_size=1,
        use_ep=(ep_size > 1),
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    emm = emm_mod.ExpertMapManager(
        max_num_batched_tokens=64,
        top_k=2,
        global_num_experts=num_e,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=mpc,
        placement_strategy="linear",
        enable_eplb=False,
    )
    mcfg = cfg_mod.FusedMoEConfig(
        num_experts=num_e,
        experts_per_token=2,
        hidden_dim=h_dim,
        intermediate_size=inter,
        num_local_experts=emm.local_num_experts,
        num_logical_experts=num_e,
        activation=act_mod.MoEActivation.SILU,
        device=dev,
        routing_method=cfg_mod.RoutingMethodType.RenormalizeNaive,
        moe_parallel_config=mpc,
        in_dtype=torch.bfloat16,
    )
    with dev:
        routed = re_mod.RoutedExperts(
            layer_name=prefix,
            params_dtype=torch.bfloat16,
            moe_config=mcfg,
            quant_config=qcfg,
            expert_map_manager=emm,
        )
    # Wrap as a child inside a parent model to verify zero-Fork AutoWeightsLoader traversal
    shell = torch.nn.Module()
    cur = shell
    for part in prefix.split(".")[:-1]:
        nxt = torch.nn.Module()
        cur.add_module(part, nxt)
        cur = nxt
    cur.add_module(prefix.split(".")[-1], routed)
    loaded_set = set(utils_mod.AutoWeightsLoader(shell).load_weights(st_tensors.items()))
    assert f"{prefix}.w13_main_plane" in loaded_set and f"{prefix}.super_w13" in loaded_set
    routed.quant_method.process_weights_after_loading(routed)
    routed._ensure_moe_quant_config_init()
    return routed


# ---------------------------------------------------------------------------
# 1. Pure-CPU offline MoE packing, safetensors schema, and isolation tests
# ---------------------------------------------------------------------------


def test_cpu_moe_offline_export_and_safetensors_contract() -> None:
    assert resolve_pack_device("cpu") == "cpu"
    parser = build_parser()
    parsed = parser.parse_args(["pack", "in.safetensors", "--output-dir", "out", "--device", "cpu"])
    assert parsed.device == "cpu"

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
        assert resolve_pack_device("auto") == "cpu"

    rng = np.random.default_rng(202612)
    num_e, h_dim, inter = 6, 128, 128
    w13 = rng.laplace(0.0, 0.25, (num_e, 2 * inter, h_dim)).astype(np.float32)
    w2 = rng.laplace(0.0, 0.25, (num_e, h_dim, inter)).astype(np.float32)
    sh13 = rng.laplace(0.0, 0.25, (2 * inter, h_dim)).astype(np.float32)
    sh2 = rng.laplace(0.0, 0.25, (h_dim, inter)).astype(np.float32)

    policy = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={"model.layers.0": [1, 4]},
    )
    pref = "model.layers.0.mlp.experts"
    s_ids, b_ids = resolve_super_expert_ids(pref, num_e, policy)
    assert s_ids == (1, 4) and b_ids == (0, 2, 3, 5)

    exp = export_packed_moe_layer(
        pref,
        w13,
        w2,
        shared_w13=sh13,
        shared_w2=sh2,
        super_expert_policy=policy,
        k_group=128,
        device="cpu",
    )
    assert exp.pack_device == "cpu" and exp.shared_mode == "escape_int7"
    assert exp.compression_ratio_vs_bf16 > 1.8

    mp13 = exp.tensors[f"{pref}.w13_main_plane"]
    ev13 = exp.tensors[f"{pref}.w13_escape_values"]
    bo13 = exp.tensors[f"{pref}.w13_block_escape_offsets"]
    assert mp13.shape == (4, 2 * inter, 1, 16)
    assert bo13.shape == (4 * (2 * inter) + 1,) and int(bo13[-1]) == int(ev13.size)
    assert exp.tensors[f"{pref}.super_w13"].shape == (2, 2 * inter, h_dim)

    bpe = 2 * inter
    for slot in range(4):
        s_bo = bo13[slot * bpe : (slot + 1) * bpe + 1]
        e0, e1 = int(s_bo[0]), int(s_bo[-1])
        blk_pack = EscapeInt6BlockPack(
            rows=2 * inter,
            cols=h_dim,
            k_group=128,
            logical_bits=7,
            main_plane=mp13[slot].astype("<u4").tobytes(),
            escape_values=ev13[e0:e1].tobytes(),
            block_escape_offsets=tuple(int(v - e0) for v in s_bo.tolist()),
        )
        unpacked = unpack_escape_int6_matrix(blk_pack)
        assert len(unpacked) == 2 * inter and len(unpacked[0]) == h_dim

    pol_all = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=4, super_expert_indices={"all_s": [0, 1]}
    )
    exp_all = export_packed_moe_layer(
        "all_s", w13[:2], w2[:2], super_expert_policy=pol_all, device="cpu"
    )
    assert exp_all.tensors["all_s.w13_block_escape_offsets"].shape == (0,)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_st = tmp_dir / "raw_moe.safetensors"
        per_exp_raw: dict[str, np.ndarray] = {"model.norm.weight": np.ones((h_dim,), np.float32)}
        for eid in range(num_e):
            per_exp_raw[f"{pref}.{eid}.gate_proj.weight"] = w13[eid, :inter]
            per_exp_raw[f"{pref}.{eid}.up_proj.weight"] = w13[eid, inter:]
            per_exp_raw[f"{pref}.{eid}.down_proj.weight"] = w2[eid]
        write_safetensors_file(src_st, per_exp_raw, bf16_keys=set(per_exp_raw))

        out_dir = tmp_dir / "packed_moe"
        manifest = pack_moe_checkpoint(
            src_st, out_dir, super_expert_policy=policy, k_group=128, device="cpu"
        )
        assert manifest["online_packing"] is False
        assert manifest["summary"]["packed_moe_layers"] == 1
        assert manifest["summary"]["passthrough_tensors"] == 1
        bl_cfg = BitLoomConfig.from_json((out_dir / "bitloom_config.json").read_text("utf-8"))
        assert bl_cfg.online_packing is False
        assert bl_cfg.super_expert_policy.super_expert_indices == {"model.layers.0": [1, 4]}
        hf_cfg = json.loads((out_dir / "config.json").read_text("utf-8"))
        assert hf_cfg["quantization_config"]["online_packing"] is False
        st_keys = {e.name for e in iter_safetensors_entries(out_dir / "model.bitloom.safetensors")}
        assert "model.norm.weight" in st_keys and f"{pref}.super_w13" in st_keys
        assert len(OFFLINE_MOE_PARAM_NAMES) == 24


# ---------------------------------------------------------------------------
# 2. GPU streaming pack (<2 GiB) & 0-ULP offline vs online `torch.equal`
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_streaming_pack_and_zero_ulp_offline_vs_online_parity() -> None:
    import torch

    assert resolve_pack_device("auto") == "cuda"
    dev = torch.device("cuda:0")
    torch.manual_seed(5150)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dense_src = tmp_dir / "dense.safetensors"
        w_dense = (torch.randn((128, 256), dtype=torch.bfloat16) * 0.1).float().numpy()
        write_safetensors_file(
            dense_src, {"blk.proj.weight": w_dense}, bf16_keys={"blk.proj.weight"}
        )
        dense_manifest = pack_model_dir(
            dense_src, tmp_dir / "dense_out", output_format="safetensors"
        )
        assert dense_manifest["pack_device"] == "cuda"

        num_e, h_dim, inter = 12, 512, 1024
        w13 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (
            h_dim**-0.5
        )
        w2 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
        sh13 = torch.randn((2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
        sh2 = torch.randn((h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)

        x = torch.randn((10, h_dim), device=dev, dtype=torch.bfloat16)
        tw = torch.tensor([[0.62, 0.38]] * 10, device=dev, dtype=torch.float32)
        tids = torch.tensor(
            [[0, 2], [2, 9], [1, 4], [9, 11], [3, 5], [6, 7], [8, 10], [2, 2], [0, 9], [5, 11]],
            device=dev,
            dtype=torch.int32,
        )

        prefix = "model.layers.0.mlp.experts"
        for shared_kind in ("none", "escape_int7", "bf16"):
            pol = SuperExpertPolicy(
                enabled=True,
                max_super_experts_per_layer=4,
                quantize_shared_experts=(shared_kind == "escape_int7"),
                super_expert_indices={prefix: [2, 9]},
            )
            spec_dict: dict[str, Any] = {"w13": w13.cpu(), "w2": w2.cpu()}
            if shared_kind != "none":
                spec_dict["shared_w13"] = sh13.cpu()
                spec_dict["shared_w2"] = sh2.cpu()

            torch.cuda.reset_peak_memory_stats(dev)
            base_mem = torch.cuda.memory_allocated(dev)
            ckpt_dir = tmp_dir / f"moe_ckpt_{shared_kind}"
            m_info = pack_moe_checkpoint(
                {prefix: spec_dict}, ckpt_dir, super_expert_policy=pol, k_group=256, device="auto"
            )
            peak_delta_gib = (torch.cuda.max_memory_allocated(dev) - base_mem) / float(1 << 30)
            assert m_info["pack_device"] == "cuda"
            assert peak_delta_gib < 2.0, f"Peak pack VRAM {peak_delta_gib:.3f} GiB >= 2 GiB"

            qcfg = BitLoomQuantConfig.from_config(
                json.loads((ckpt_dir / "bitloom_config.json").read_text("utf-8"))
            )
            assert qcfg.online_packing is False
            st_tensors = _load_safetensors_torch(
                ckpt_dir / "model.bitloom.safetensors", device="cpu"
            )
            # Reversed arrival order tests escape_values arriving before block_escape_offsets
            off_layer = _build_offline_test_layer(
                qcfg,
                st_tensors,
                prefix=prefix,
                global_experts=num_e,
                h_dim=h_dim,
                inter_full=inter,
                dev=dev,
                reverse_feed=True,
            )
            assert off_layer.bitloom_shared_mode == shared_kind
            y_off = off_layer.quant_method.apply(off_layer, x, tw, tids, None, None)

            on_method = BitLoomFusedMoEMethod(
                None,
                LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256),
                prefix=prefix,
                online_packing=True,
                super_expert_policy=pol,
            )
            on_method.load_from_bf16_weights(
                w13,
                w2,
                shared_w13=(sh13 if shared_kind != "none" else None),
                shared_w2=(sh2 if shared_kind != "none" else None),
            )
            y_on = on_method.forward(x, tw, tids)
            assert torch.equal(y_off, y_on), f"0-ULP mismatch on shared_kind={shared_kind}"


# ---------------------------------------------------------------------------
# 3. Single `CUDAGraph` replay across 0-hit / all-Super / mixed on offline MoE
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_offline_moe_cuda_graph_three_regimes() -> None:
    import torch

    dev = torch.device("cuda:0")
    torch.manual_seed(6060)
    num_e, h_dim, inter = 12, 512, 1024
    prefix = "moe_graph"
    w13 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
    w2 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
    sh13 = torch.randn((2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
    sh2 = torch.randn((h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
    pol = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={prefix: [1, 8]},
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "graph_ckpt"
        pack_moe_checkpoint(
            {
                prefix: {
                    "w13": w13.cpu(),
                    "w2": w2.cpu(),
                    "shared_w13": sh13.cpu(),
                    "shared_w2": sh2.cpu(),
                }
            },
            ckpt_dir,
            super_expert_policy=pol,
            device="auto",
        )
        qcfg = BitLoomQuantConfig.from_config(
            json.loads((ckpt_dir / "bitloom_config.json").read_text("utf-8"))
        )
        st_tensors = _load_safetensors_torch(ckpt_dir / "model.bitloom.safetensors")
        layer = _build_offline_test_layer(
            qcfg,
            st_tensors,
            prefix=prefix,
            global_experts=num_e,
            h_dim=h_dim,
            inter_full=inter,
            dev=dev,
        )
        method = layer.quant_method

    on_ref = BitLoomFusedMoEMethod(
        None,
        LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256),
        prefix=prefix,
        super_expert_policy=pol,
    )
    on_ref.load_from_bf16_weights(w13, w2, shared_w13=sh13, shared_w2=sh2)

    static_x = torch.randn((8, h_dim), device=dev, dtype=torch.bfloat16)
    static_w = torch.tensor([[0.6, 0.4]] * 8, device=dev, dtype=torch.float32)
    static_ids = torch.zeros((8, 2), device=dev, dtype=torch.int32)

    _ = method.apply(layer, static_x, static_w, static_ids, None, None)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = method.apply(layer, static_x, static_w, static_ids, None, None)

    regimes = [
        ("no_hit", [[0, 2], [3, 4], [5, 6], [7, 9], [10, 11], [2, 5], [4, 7], [0, 11]], 0),
        ("all_super", [[1, 8], [8, 1], [1, 1], [8, 8], [1, 8], [8, 1], [1, 8], [8, 1]], 16),
        ("mixed", [[1, 0], [8, 2], [3, 1], [5, 8], [0, 4], [6, 7], [1, 8], [9, 11]], 6),
    ]
    for mode_name, raw_routes, expected_hits in regimes:
        route_ids = torch.tensor(raw_routes, device=dev, dtype=torch.int32)
        nx = torch.randn((8, h_dim), device=dev, dtype=torch.bfloat16)
        method.reset_stats(layer)
        static_x.copy_(nx)
        static_ids.copy_(route_ids)
        graph.replay()
        torch.cuda.synchronize(dev)

        assert method.get_runtime_stats(layer)["super_slot_hits"] == expected_hits, mode_name
        eager_y = method.apply(layer, nx, static_w, route_ids, None, None)
        online_y = on_ref.forward(nx, static_w, route_ids)
        assert torch.equal(static_y, eager_y), f"CUDAGraph vs eager mismatch on {mode_name}"
        assert torch.equal(static_y, online_y), f"CUDAGraph vs online mismatch on {mode_name}"


# ---------------------------------------------------------------------------
# 4. `TP=2` zero-unpack N-dim (gate+up) + K-dim (256-block) sharding parity
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_offline_moe_tp2_zero_unpack_sharding_parity() -> None:
    import torch
    import torch.nn.functional as F
    from bitloom_kernels.ops import escape_int6_moe_gemm

    dev = torch.device("cuda:0")
    torch.manual_seed(7070)
    num_e, h_dim, inter_full = 8, 512, 1024
    inter_part = inter_full // 2
    prefix = "moe_tp2"
    w13 = torch.randn((num_e, 2 * inter_full, h_dim), device=dev, dtype=torch.bfloat16) * (
        h_dim**-0.5
    )
    w2 = torch.randn((num_e, h_dim, inter_full), device=dev, dtype=torch.bfloat16) * (
        inter_full**-0.5
    )
    sh13 = torch.randn((2 * inter_full, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
    sh2 = torch.randn((h_dim, inter_full), device=dev, dtype=torch.bfloat16) * (inter_full**-0.5)
    pol = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        quantize_shared_experts=True,
        super_expert_indices={prefix: [2, 6]},
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "tp2_ckpt"
        pack_moe_checkpoint(
            {
                prefix: {
                    "w13": w13.cpu(),
                    "w2": w2.cpu(),
                    "shared_w13": sh13.cpu(),
                    "shared_w2": sh2.cpu(),
                }
            },
            ckpt_dir,
            super_expert_policy=pol,
            k_group=256,
            device="auto",
        )
        st_tensors = _load_safetensors_torch(ckpt_dir / "model.bitloom.safetensors")
        qcfg = BitLoomQuantConfig.from_config(
            json.loads((ckpt_dir / "bitloom_config.json").read_text("utf-8"))
        )
        full_lyr, tp0_lyr, tp1_lyr = [
            _build_offline_test_layer(
                qcfg,
                st_tensors,
                prefix=prefix,
                global_experts=num_e,
                h_dim=h_dim,
                inter_full=inter_full,
                dev=dev,
                tp_size=ts,
                tp_rank=tr,
                reverse_feed=(tr == 1),
            )
            for tr, ts in ((0, 1), (0, 2), (1, 2))
        ]

    x = torch.randn((12, h_dim), device=dev, dtype=torch.bfloat16)
    tw = torch.tensor([[0.65, 0.35]] * 12, device=dev, dtype=torch.float32)
    raw_tids = [
        [0, 1],
        [2, 6],
        [2, 3],
        [4, 6],
        [5, 7],
        [0, 2],
        [1, 6],
        [3, 5],
        [4, 7],
        [0, 5],
        [1, 3],
        [2, 7],
    ]
    tids = torch.tensor(raw_tids, device=dev, dtype=torch.int32)

    # 1. Single-shard 0-ULP `torch.equal` on BOTH w13 N-slice and w2 K-block slice
    b_slots = full_lyr.bitloom_backbone_slot_map.index_select(0, tids.reshape(-1).long())
    gu_full = escape_int6_moe_gemm(
        x,
        b_slots,
        full_lyr.bitloom_w13_main_plane,
        full_lyr.bitloom_w13_escape_values,
        full_lyr.bitloom_w13_block_escape_offsets,
        full_lyr.bitloom_w13_row_scale,
        input_scale=full_lyr.bitloom_w13_input_scale,
        top_k=2,
    )
    for r, r_lyr in enumerate((tp0_lyr, tp1_lyr)):
        g0, g1 = r * inter_part, (r + 1) * inter_part
        u0, u1 = inter_full + g0, inter_full + g1
        gu_r = escape_int6_moe_gemm(
            x,
            b_slots,
            r_lyr.bitloom_w13_main_plane,
            r_lyr.bitloom_w13_escape_values,
            r_lyr.bitloom_w13_block_escape_offsets,
            r_lyr.bitloom_w13_row_scale,
            input_scale=r_lyr.bitloom_w13_input_scale,
            top_k=2,
        )
        assert torch.equal(gu_r, torch.cat([gu_full[:, g0:g1], gu_full[:, u0:u1]], dim=-1))
        bg_r, bu_r = gu_r.chunk(2, dim=-1)
        act_r = F.silu(bg_r) * bu_r
        w2_out_r = escape_int6_moe_gemm(
            act_r,
            b_slots,
            r_lyr.bitloom_w2_main_plane,
            r_lyr.bitloom_w2_escape_values,
            r_lyr.bitloom_w2_block_escape_offsets,
            r_lyr.bitloom_w2_row_scale,
            input_scale=r_lyr.bitloom_w2_input_scale,
            top_k=1,
        )
        w2_ref_r = _reference_repacked_w2_shard_gemm(
            full_lyr, act_r, b_slots, h_dim=h_dim, inter_full=inter_full, g0=g0, g1=g1
        )
        assert torch.equal(w2_out_r, w2_ref_r)

    # 2. Full TP=2 AllReduce sum vs unsharded full MoE (`cos > 0.9999`)
    y_full = full_lyr.quant_method.apply(full_lyr, x, tw, tids, None, None)
    y_tp_sum = tp0_lyr.quant_method.apply(tp0_lyr, x, tw, tids, None, None) + (
        tp1_lyr.quant_method.apply(tp1_lyr, x, tw, tids, None, None)
    )
    min_cos = float(F.cosine_similarity(y_tp_sum.float(), y_full.float(), dim=-1).min().item())
    assert min_cos > 0.9999, f"TP=2 aggregated min cosine {min_cos:.6f} <= 0.9999"


# ---------------------------------------------------------------------------
# 5. `EP=2` zero-unpack expert-dim sharding & 0-ULP `torch.equal` aggregation
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_gpu_offline_moe_ep2_zero_unpack_sharding_parity() -> None:
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    torch.manual_seed(8080)
    num_e, h_dim, inter = 12, 512, 1024
    prefix = "moe_ep2"
    w13 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
    w2 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
    pol = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=4, super_expert_indices={prefix: [2, 9]}
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "ep2_ckpt"
        pack_moe_checkpoint(
            {prefix: {"w13": w13.cpu(), "w2": w2.cpu()}},
            ckpt_dir,
            super_expert_policy=pol,
            device="auto",
        )
        st_tensors = _load_safetensors_torch(ckpt_dir / "model.bitloom.safetensors")
        qcfg = BitLoomQuantConfig.from_config(
            json.loads((ckpt_dir / "bitloom_config.json").read_text("utf-8"))
        )
        full_lyr, ep0_lyr, ep1_lyr = [
            _build_offline_test_layer(
                qcfg,
                st_tensors,
                prefix=prefix,
                global_experts=num_e,
                h_dim=h_dim,
                inter_full=inter,
                dev=dev,
                ep_size=es,
                ep_rank=er,
                reverse_feed=(er == 1),
            )
            for er, es in ((0, 1), (0, 2), (1, 2))
        ]

    assert ep0_lyr.bitloom_partition.backbone_expert_ids == (0, 1, 3, 4, 5)
    assert ep0_lyr.bitloom_partition.super_expert_ids == (2,)
    assert ep1_lyr.bitloom_partition.backbone_expert_ids == (6, 7, 8, 10, 11)
    assert ep1_lyr.bitloom_partition.super_expert_ids == (9,)

    x = torch.randn((10, h_dim), device=dev, dtype=torch.bfloat16)

    # 1. top_k=1 & top_k=2 cross-rank straddling routes -> strict 0-ULP `torch.equal`
    tids_k1 = torch.tensor(
        [[0], [2], [5], [6], [9], [11], [1], [8], [3], [10]], device=dev, dtype=torch.int32
    )
    tw_k1 = torch.ones((10, 1), device=dev, dtype=torch.float32)
    y_full_k1 = full_lyr.quant_method.apply(full_lyr, x, tw_k1, tids_k1, None, None)
    y_ep_k1 = ep0_lyr.quant_method.apply(ep0_lyr, x, tw_k1, tids_k1, None, None) + (
        ep1_lyr.quant_method.apply(ep1_lyr, x, tw_k1, tids_k1, None, None)
    )
    assert torch.equal(y_ep_k1, y_full_k1)

    tids_k2 = torch.tensor(
        [[0, 6], [2, 9], [1, 8], [2, 11], [4, 9], [0, 2], [6, 9], [3, 7], [5, 10], [1, 11]],
        device=dev,
        dtype=torch.int32,
    )
    tw_k2_dyadic = torch.full((10, 2), 0.5, device=dev, dtype=torch.float32)
    y_full_k2 = full_lyr.quant_method.apply(full_lyr, x, tw_k2_dyadic, tids_k2, None, None)
    y_ep_k2 = ep0_lyr.quant_method.apply(ep0_lyr, x, tw_k2_dyadic, tids_k2, None, None) + (
        ep1_lyr.quant_method.apply(ep1_lyr, x, tw_k2_dyadic, tids_k2, None, None)
    )
    assert torch.equal(y_ep_k2, y_full_k2)

    # Arbitrary non-dyadic softmax weights straddling EP ranks: BF16 cos > 0.99999 & FP32-sum 0-ULP
    logits = torch.randn((10, num_e), device=dev, dtype=torch.bfloat16)
    y_rot_full = full_lyr.quant_method.apply(full_lyr, x, router_logits=logits, top_k=2)
    y_rot_ep = ep0_lyr.quant_method.apply(ep0_lyr, x, router_logits=logits, top_k=2) + (
        ep1_lyr.quant_method.apply(ep1_lyr, x, router_logits=logits, top_k=2)
    )
    assert torch.allclose(y_rot_ep, y_rot_full, rtol=1e-2, atol=1e-2)
    assert (
        float(F.cosine_similarity(y_rot_ep.float(), y_rot_full.float(), dim=-1).min().item())
        > 0.99999
    )
    y_fp32_ep = (
        ep0_lyr.quant_method.apply(ep0_lyr, x.float(), router_logits=logits, top_k=2)
        + ep1_lyr.quant_method.apply(ep1_lyr, x.float(), router_logits=logits, top_k=2)
    ).to(torch.bfloat16)
    assert torch.equal(y_fp32_ep, y_rot_full)

    # Degenerate asymmetric EP=2: rank 0 owns ONLY Supers (E_b_local == 0), rank 1 ONLY Backbone
    pol_asym = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=4, super_expert_indices={"asym": [0, 1]}
    )
    with tempfile.TemporaryDirectory() as tmp2:
        asym_dir = Path(tmp2) / "asym_ckpt"
        pack_moe_checkpoint(
            {"asym": {"w13": w13[:4].cpu(), "w2": w2[:4].cpu()}},
            asym_dir,
            super_expert_policy=pol_asym,
            device="auto",
        )
        asym_st = _load_safetensors_torch(asym_dir / "model.bitloom.safetensors")
        asym_qcfg = BitLoomQuantConfig.from_config(
            json.loads((asym_dir / "bitloom_config.json").read_text("utf-8"))
        )
        asym_ranks = [
            _build_offline_test_layer(
                asym_qcfg,
                asym_st,
                prefix="asym",
                global_experts=4,
                h_dim=h_dim,
                inter_full=inter,
                dev=dev,
                ep_size=r_size,
                ep_rank=r_idx,
            )
            for r_idx, r_size in ((0, 1), (0, 2), (1, 2))
        ]
        assert asym_ranks[1].bitloom_w13_block_escape_offsets.numel() == 0
        assert asym_ranks[2].bitloom_super_w13.shape[0] == 0
        a_ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3]], device=dev, dtype=torch.int32)
        a_w = torch.full((4, 2), 0.5, device=dev, dtype=torch.float32)
        y_a_ref = asym_ranks[0].quant_method.apply(asym_ranks[0], x[:4], a_w, a_ids, None, None)
        y_a_ep = asym_ranks[1].quant_method.apply(asym_ranks[1], x[:4], a_w, a_ids, None, None) + (
            asym_ranks[2].quant_method.apply(asym_ranks[2], x[:4], a_w, a_ids, None, None)
        )
        assert torch.equal(y_a_ep, y_a_ref)


# ---------------------------------------------------------------------------
# 6. Live `vllm 0.34.0` `RoutedExperts` + `AutoWeightsLoader` lifecycle parity
# ---------------------------------------------------------------------------


@_SKIP_GPU
def test_live_vllm_034_routed_experts_offline_lifecycle() -> None:
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    torch.manual_seed(9090)
    num_e, h_dim, inter = 8, 256, 512
    prefix = "model.layers.0.mlp.experts"
    w13 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * (h_dim**-0.5)
    w2 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * (inter**-0.5)
    pol = SuperExpertPolicy(
        enabled=True, max_super_experts_per_layer=4, super_expert_indices={prefix: [1, 6]}
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(tmp) / "vllm_moe_ckpt"
        pack_moe_checkpoint(
            {prefix: {"w13": w13.cpu(), "w2": w2.cpu()}},
            ckpt_dir,
            super_expert_policy=pol,
            k_group=256,
            device="auto",
        )
        st_tensors = _load_safetensors_torch(ckpt_dir / "model.bitloom.safetensors")
        cfg_dict = json.loads((ckpt_dir / "bitloom_config.json").read_text("utf-8"))

    on_ref = BitLoomFusedMoEMethod(
        None,
        LayerFormatSpec(primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256),
        prefix=prefix,
        super_expert_policy=pol,
    )
    on_ref.load_from_bf16_weights(w13, w2)
    x = torch.randn((6, h_dim), device=dev, dtype=torch.bfloat16)
    tw = torch.full((6, 2), 0.5, device=dev, dtype=torch.float32)
    tids = torch.tensor(
        [[0, 1], [1, 6], [2, 5], [0, 6], [3, 4], [1, 7]], device=dev, dtype=torch.int32
    )
    y_ref = on_ref.forward(x, tw, tids)
    qcfg = BitLoomQuantConfig.from_config(cfg_dict)

    # Also verify unaligned TP=2 K-partition fallback (inter=256, k_group=256 -> inter_part=128)
    un_p0 = _build_offline_test_layer(
        qcfg,
        st_tensors,
        prefix=prefix,
        global_experts=num_e,
        h_dim=h_dim,
        inter_full=inter,
        dev=dev,
        tp_size=4,
        tp_rank=0,
    )
    assert un_p0.bitloom_w2_main_plane.shape == (6, h_dim, 1, 32)

    if importlib.util.find_spec("vllm") is None:
        # Exercise non-contiguous `_expert_map` round-robin EP placement in gpu-venv
        rr_outs: list[torch.Tensor] = []
        for rr_rank in (0, 1):
            lyr = torch.nn.Module()
            emap = torch.full((num_e,), -1, dtype=torch.int32)
            emap[rr_rank::2] = torch.arange(num_e // 2, dtype=torch.int32)
            lyr.register_buffer("_expert_map", emap, persistent=False)
            lyr.ep_size, lyr.ep_rank, lyr.global_num_experts = 2, rr_rank, num_e  # type: ignore[attr-defined]
            qm = qcfg.get_quant_method(lyr, prefix)
            with dev:
                qm.create_weights(
                    lyr, num_e // 2, h_dim, inter, torch.bfloat16, global_num_experts=num_e
                )
            feed_offline_moe_weights(lyr, st_tensors, prefix=prefix)
            qm.process_weights_after_loading(lyr)
            rr_outs.append(qm.apply(lyr, x, tw, tids, None, None))
        assert torch.equal(rr_outs[0] + rr_outs[1], y_ref)
        return

    status = register()
    assert status.installed is True and status.registered is True
    base_mod = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe_method_base")
    assert issubclass(BitLoomFusedMoEMethod, base_mod.FusedMoEMethodBase)

    kw = dict(prefix=prefix, num_e=num_e, h_dim=h_dim, inter=inter, dev=dev)
    r_tp1 = _build_real_vllm_routed_experts(
        qcfg, st_tensors, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, **kw
    )
    assert isinstance(r_tp1.quant_method, BitLoomFusedMoEMethod)
    assert torch.equal(r_tp1.forward_modular(x, tw, tids), y_ref)

    r_ep0 = _build_real_vllm_routed_experts(
        qcfg, st_tensors, tp_size=1, tp_rank=0, ep_size=2, ep_rank=0, **kw
    )
    r_ep1 = _build_real_vllm_routed_experts(
        qcfg, st_tensors, tp_size=1, tp_rank=0, ep_size=2, ep_rank=1, **kw
    )
    assert torch.equal(
        r_ep0.forward_modular(x, tw, tids) + r_ep1.forward_modular(x, tw, tids), y_ref
    )

    r_tp2_0 = _build_real_vllm_routed_experts(
        qcfg, st_tensors, tp_size=2, tp_rank=0, ep_size=1, ep_rank=0, **kw
    )
    r_tp2_1 = _build_real_vllm_routed_experts(
        qcfg, st_tensors, tp_size=2, tp_rank=1, ep_size=1, ep_rank=0, **kw
    )
    y_vllm_tp2 = r_tp2_0.forward_modular(x, tw, tids) + r_tp2_1.forward_modular(x, tw, tids)
    assert (
        float(F.cosine_similarity(y_vllm_tp2.float(), y_ref.float(), dim=-1).min().item()) > 0.9999
    )


def test_pack_gold_checkpoint_gemma4_hybrid_topology_cpu() -> None:
    """Verify unified `pack_gold_checkpoint` on a Gemma4 hybrid MoE + Dense + Embed + Vision dir."""
    from bitloom_packer.encoders.bitmap_bf16 import unpack_bitmap_bf16_numpy
    from bitloom_packer.safetensors_io import float32_to_bf16_u16, load_safetensor_entry

    rng = np.random.default_rng(2026)
    h, inter_dense, inter_moe, num_e, vocab = 64, 96, 32, 6, 40
    lp = "model.language_model.layers.0"

    w2_experts = (rng.standard_normal((num_e, h, inter_moe)) * 0.05).astype(np.float32)
    # Inject strong heavy-tailed outlier spikes into experts 1 and 4 so probe picks [1, 4].
    w2_experts[1, 0, 0] = 8.5
    w2_experts[4, 3, 2] = -9.2
    w13_experts = (rng.standard_normal((num_e, 2 * inter_moe, h)) * 0.05).astype(np.float32)

    raw_arrays: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (rng.standard_normal((vocab, h)) * 0.03).astype(
            np.float32
        ),
        f"{lp}.input_layernorm.weight": np.ones((h,), dtype=np.float32) * 1.1,
        f"{lp}.post_attention_layernorm.weight": np.ones((h,), dtype=np.float32) * 0.9,
        f"{lp}.pre_feedforward_layernorm.weight": np.ones((h,), dtype=np.float32) * 1.05,
        f"{lp}.pre_feedforward_layernorm_2.weight": np.ones((h,), dtype=np.float32) * 0.95,
        f"{lp}.self_attn.q_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(np.float32),
        f"{lp}.self_attn.k_proj.weight": (rng.standard_normal((h // 2, h)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.self_attn.o_proj.weight": (rng.standard_normal((h, h)) * 0.04).astype(np.float32),
        f"{lp}.mlp.gate_proj.weight": (rng.standard_normal((inter_dense, h)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.mlp.up_proj.weight": (rng.standard_normal((inter_dense, h)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.mlp.down_proj.weight": (rng.standard_normal((h, inter_dense)) * 0.04).astype(
            np.float32
        ),
        f"{lp}.router.proj.weight": (rng.standard_normal((num_e, h)) * 0.02).astype(np.float32),
        f"{lp}.router.per_expert_scale": np.ones((num_e,), dtype=np.float32),
        f"{lp}.experts.gate_up_proj": w13_experts,
        f"{lp}.experts.down_proj": w2_experts,
        "model.vision_tower.encoder.layers.0.mlp.fc1.weight": (
            rng.standard_normal((32, 32)) * 0.04
        ).astype(np.float32),
    }

    with tempfile.TemporaryDirectory() as tmp:
        src_dir = Path(tmp) / "src"
        out_dir = Path(tmp) / "gold"
        src_dir.mkdir(parents=True)
        write_safetensors_file(
            src_dir / "model.safetensors",
            raw_arrays,
            bf16_keys=set(raw_arrays.keys()),
        )
        (src_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Gemma4ForConditionalGeneration"],
                    "model_type": "gemma4",
                    "tie_word_embeddings": True,
                    "text_config": {"model_type": "gemma4_text", "tie_word_embeddings": True},
                }
            ),
            encoding="utf-8",
        )

        parser = build_parser()
        parsed_cli = parser.parse_args(
            ["pack-gold", str(src_dir), "--output-dir", str(out_dir), "--max-super-experts", "2"]
        )
        assert parsed_cli.escape_value_bits == 6 and parsed_cli.max_super_experts == 2

        manifest = pack_gold_checkpoint(
            src_dir,
            out_dir,
            logical_bits=7,
            escape_value_bits=6,
            escape_target=0.18,
            k_group=128,
            max_super_experts=2,
            pack_embed_bitmap=True,
            device="cpu",
        )
        assert manifest["summary"]["packed_moe_layers"] == 1
        assert manifest["summary"]["packed_dense_layers"] == 6
        assert manifest["summary"]["absorbed_dense_layers"] == 5
        assert manifest["summary"]["unabsorbed_dense_layers"] == 1
        assert manifest["summary"]["packed_bitmap_embed_layers"] == 1
        assert manifest["moe_layers"][0]["super_expert_ids"] == [1, 4]

        entries = {
            e.name: e for e in iter_safetensors_entries(out_dir / "model.bitloom.safetensors")
        }
        # Router & Vision stay raw BF16; post_attention_layernorm untouched; embed_tokens is bitmap.
        assert f"{lp}.router.proj.weight" in entries
        assert "model.vision_tower.encoder.layers.0.mlp.fc1.weight" in entries
        assert "model.language_model.embed_tokens.weight" not in entries
        assert "model.language_model.embed_tokens.sign_mant" in entries
        assert entries[f"{lp}.experts.w13_escape_values"].dtype == "U8"
        assert entries[f"{lp}.self_attn.q_proj.escape_values"].dtype == "U8"
        assert f"{lp}.self_attn.o_proj.input_scale" in entries
        assert f"{lp}.self_attn.q_proj.input_scale" not in entries

        post_attn_after = load_safetensor_entry(entries[f"{lp}.post_attention_layernorm.weight"])
        pre_ffn_after = load_safetensor_entry(entries[f"{lp}.pre_feedforward_layernorm.weight"])
        assert np.allclose(post_attn_after, 0.9, atol=1e-2)
        assert not np.allclose(pre_ffn_after, 1.05, atol=1e-3)

        # Verify 0-ULP lossless bitmap_bf16 reconstruction of embed_tokens
        from bitloom_core.bitmap import BitmapBf16BlockPack

        with (out_dir / "model.bitloom.safetensors").open("rb") as fh:

            def _raw_bytes(key: str) -> bytes:
                ent = entries[key]
                fh.seek(ent.data_start + ent.data_offsets[0])
                return fh.read(ent.data_offsets[1] - ent.data_offsets[0])

            bo_u32 = np.frombuffer(
                _raw_bytes("model.language_model.embed_tokens.block_escape_offsets"), dtype="<u4"
            )
            bm_pack = BitmapBf16BlockPack(
                rows=vocab,
                cols=h,
                k_group=128,
                per_row_dict=True,
                sign_mant=_raw_bytes("model.language_model.embed_tokens.sign_mant"),
                exp_bitmap=_raw_bytes("model.language_model.embed_tokens.exp_bitmap"),
                exp_dict=_raw_bytes("model.language_model.embed_tokens.exp_dict"),
                escape_exps=_raw_bytes("model.language_model.embed_tokens.escape_exps"),
                block_escape_offsets=tuple(int(x) for x in bo_u32.tolist()),
            )
        ref_u16 = float32_to_bf16_u16(raw_arrays["model.language_model.embed_tokens.weight"])
        assert np.array_equal(unpack_bitmap_bf16_numpy(bm_pack), ref_u16)

        # Verify both bitloom_config.json and config.json["quantization_config"] round-trip cleanly
        qcfg_file = BitLoomQuantConfig.from_config_file(out_dir / "bitloom_config.json")
        hf_out = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        qcfg_hf = BitLoomQuantConfig.from_config(hf_out["quantization_config"])
        for qc in (qcfg_file, qcfg_hf):
            assert qc.online_packing is False
            assert qc.lm_head_bitmap_bf16 is True
            assert qc.draft_quant_mode == "bitmap_bf16"
            assert qc.should_skip_layer(f"{lp}.router.proj") is True
            assert qc.should_skip_layer("model.vision_tower.encoder.layers.0.mlp.fc1") is True
            assert qc.should_skip_layer("model.language_model.embed_tokens") is False
            moe_spec, _ = qc._resolve_spec_for_prefix(f"{lp}.experts")
            assert moe_spec.sinq_absorbed is False and moe_spec.escape_value_bits == 6
            q_spec, _ = qc._resolve_spec_for_prefix(f"{lp}.self_attn.qkv_proj")
            assert q_spec.sinq_absorbed is True and q_spec.escape_value_bits == 6
            o_spec, _ = qc._resolve_spec_for_prefix(f"{lp}.self_attn.o_proj")
            assert o_spec.sinq_absorbed is False and o_spec.escape_value_bits == 6


if __name__ == "__main__":
    test_cpu_moe_offline_export_and_safetensors_contract()
    test_pack_gold_checkpoint_gemma4_hybrid_topology_cpu()
    if _HAS_CUDA_SM80:
        test_gpu_streaming_pack_and_zero_ulp_offline_vs_online_parity()
        test_gpu_offline_moe_cuda_graph_three_regimes()
        test_gpu_offline_moe_tp2_zero_unpack_sharding_parity()
        test_gpu_offline_moe_ep2_zero_unpack_sharding_parity()
        test_live_vllm_034_routed_experts_offline_lifecycle()
        print("ALL CPU + CUDA SM86 OFFLINE MOE PACK & LOADER TESTS PASSED!")
    else:
        print("ALL CPU OFFLINE MOE PACK TESTS PASSED (CUDA SM>=80 not available).")
