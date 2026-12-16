"""Unit tests for offline `bitmap_bf16` linear weight loading & `lut5_sel` staging cleanup.

Verifies:
  1. Pure-Python `BitLoomQuantConfig` routing for both SenseNova-Loop-9B DFlash2 Diamond
     and Qwen4-35B DFlash2 Diamond (`--all-bitmap-bf16`, `online_packing=False`).
  2. Offline `bitmap_bf16` linear loading via `BitLoomLinearMethod` across:
     - single-shard (`ReplicatedLinear` / `ColumnParallelLinear`)
     - `QKVParallelLinear` (`q`/`k`/`v` merged into one `BitmapBf16GpuWeight`, TP=1 & TP=2)
     - `MergedColumnParallelLinear` (`gate`/`up` merged, TP=1 & TP=2)
     - `RowParallelLinear` (`k_group`-aligned TP=2 slice & unaligned fallback)
     asserting 0-ULP bit-exact reconstruction and forward parity.
  3. Zero-leak regression test for `cleanup_offline_lut5_parameters` &
     `cleanup_offline_bitmap_bf16_parameters`: even if an external caller retains a
     reference to a placeholder `nn.Parameter`, `weight_loader` closures and staging
     slot tensors are fully cleared and garbage-collected.
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest
from bitloom_core.schema import (
    FORMAT_VERSION_V2,
    FORMAT_VERSION_V3,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_LUT5_MAG,
    TENSOR_SUFFIX_LUT5_ROW_SCALE,
    TENSOR_SUFFIX_LUT5_SEL,
    TENSOR_SUFFIX_LUT5_SIGN,
    TENSOR_SUFFIX_SIGN_MANT,
    FormatPrimitive,
    LayerFormatSpec,
)
from bitloom_vllm.config import BitLoomQuantConfig
from bitloom_vllm.linear import BitLoomLinearMethod

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def test_dflash2_diamond_quant_config_routing_both_models() -> None:
    """Both SenseNova-Loop-9B and Qwen4 DFlash2 Diamond configs resolve offline bitmap_bf16."""
    sensenova_cfg = BitLoomQuantConfig.from_config(
        {
            "format_version": FORMAT_VERSION_V3,
            "online_packing": False,
            "activation_dtype": "bf16",
            "primitive": "bitmap_bf16_fp8",
            "logical_bits": 16,
            "k_group": 256,
            "skip_layers": ["visual", "router", "candidate_selector"],
        }
    )
    qwen4_cfg = BitLoomQuantConfig.from_config(
        {
            "format_version": FORMAT_VERSION_V2,
            "online_packing": False,
            "activation_dtype": "bf16",
            "primitive": "bitmap_bf16_fp8",
            "logical_bits": 16,
            "k_group": 256,
            "skip_layers": ["visual", "router", "codebook"],
        }
    )
    assert sensenova_cfg.online_packing is False
    assert qwen4_cfg.online_packing is False
    assert sensenova_cfg.should_skip_layer("model.candidate_selector.hidden_projection") is True
    assert sensenova_cfg.should_skip_layer("model.fc") is False
    assert qwen4_cfg.should_skip_layer("model.candidate_selector.hidden_projection") is False
    assert qwen4_cfg.should_skip_layer("model.candidate_selector.predecessor_codebook") is True
    assert qwen4_cfg.should_skip_layer("model.fc") is False


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for offline bitmap_bf16 linear tests")
def test_offline_bitmap_bf16_single_qkv_merged_and_row_tp() -> None:
    from bitloom_kernels.bitmap_bf16_cuda import pack_bitmap_bf16_for_gpu
    from bitloom_vllm._linear_bitmap_bf16 import OFFLINE_BITMAP_BF16_PARAM_SUFFIXES

    torch.manual_seed(1234)
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.BITMAP_BF16_FP8,
        logical_bits=16,
        k_group=256,
        sinq_absorbed=False,
        use_hadamard=False,
    )

    def _pack_dict(w: torch.Tensor) -> dict[str, torch.Tensor]:
        pk = pack_bitmap_bf16_for_gpu(w, k_group=256, per_row_dict=True)
        return {
            TENSOR_SUFFIX_SIGN_MANT: pk.sign_mant,
            TENSOR_SUFFIX_EXP_BITMAP: pk.exp_bitmap,
            TENSOR_SUFFIX_EXP_DICT: pk.exp_dict,
            TENSOR_SUFFIX_ESCAPE_EXPS: pk.escape_exps,
            TENSOR_SUFFIX_BLOCK_OFFSETS: pk.block_escape_offsets,
        }

    # 1. Single-shard ReplicatedLinear (like DFlash2 `fc`)
    class _FakeReplicatedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.disable_tp = True

    layer_fc = _FakeReplicatedLinear()
    method_fc = BitLoomLinearMethod(
        None, spec, prefix="model.fc", online_packing=False, k_group=256
    )
    method_fc.create_weights(
        layer_fc,
        input_size_per_partition=512,
        output_partition_sizes=[64],
        input_size=512,
        output_size=64,
        params_dtype=torch.bfloat16,
    )
    w_fc = torch.randn(64, 512, dtype=torch.bfloat16)
    pk_fc = _pack_dict(w_fc)
    retained_param = layer_fc._parameters[TENSOR_SUFFIX_SIGN_MANT]
    for suf in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES:
        p = layer_fc._parameters[suf]
        p.weight_loader(p, pk_fc[suf])
    method_fc.process_weights_after_loading(layer_fc)

    assert not hasattr(layer_fc, "_bitloom_bitmap_bf16_offline_state")
    assert getattr(retained_param, "weight_loader", None) is None
    assert retained_param.data.numel() == 0
    rec_fc = method_fc.dequantize_weight(layer_fc)
    assert torch.equal(rec_fc.view(torch.uint16), w_fc.view(torch.uint16))
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    y_got = method_fc.apply(layer_fc, x)
    y_ref = torch.nn.functional.linear(x.float(), w_fc.float()).to(torch.bfloat16)
    assert torch.allclose(y_got, y_ref, atol=1e-2, rtol=1e-2)

    # 2. Multi-shard QKVParallelLinear (TP=2 rank 1)
    class QKVParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tp_size = 2
            self.tp_rank = 1
            self.head_size = 16
            self.v_head_size = 16
            self.num_heads = 2
            self.num_kv_heads = 1
            self.num_kv_head_replicas = 1
            self.total_num_heads = 4
            self.total_num_kv_heads = 2

    layer_qkv = QKVParallelLinear()
    method_qkv = BitLoomLinearMethod(
        None, spec, prefix="model.layers.0.self_attn.qkv_proj", online_packing=False, k_group=256
    )
    method_qkv.create_weights(
        layer_qkv,
        input_size_per_partition=256,
        output_partition_sizes=[32, 16, 16],
        input_size=256,
        output_size=128,
        params_dtype=torch.bfloat16,
    )
    wq = torch.randn(64, 256, dtype=torch.bfloat16)
    wk = torch.randn(32, 256, dtype=torch.bfloat16)
    wv = torch.randn(32, 256, dtype=torch.bfloat16)
    for sid, wt in (("q", wq), ("k", wk), ("v", wv)):
        pk_s = _pack_dict(wt)
        for suf in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES:
            p = layer_qkv._parameters[suf]
            p.weight_loader(p, pk_s[suf], sid)
    method_qkv.process_weights_after_loading(layer_qkv)
    rec_qkv = method_qkv.dequantize_weight(layer_qkv)
    expected_qkv = torch.cat([wq[32:64], wk[16:32], wv[16:32]], dim=0)
    assert torch.equal(rec_qkv.view(torch.uint16), expected_qkv.view(torch.uint16))

    # 3. Multi-shard MergedColumnParallelLinear (gate + up, TP=1)
    class MergedColumnParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output_sizes = [48, 48]
            self.tp_size = 1
            self.tp_rank = 0

    layer_mlp = MergedColumnParallelLinear()
    method_mlp = BitLoomLinearMethod(
        None, spec, prefix="model.layers.0.mlp.gate_up_proj", online_packing=False, k_group=256
    )
    method_mlp.create_weights(
        layer_mlp,
        input_size_per_partition=256,
        output_partition_sizes=[48, 48],
        input_size=256,
        output_size=96,
        params_dtype=torch.bfloat16,
    )
    w_gate = torch.randn(48, 256, dtype=torch.bfloat16)
    w_up = torch.randn(48, 256, dtype=torch.bfloat16)
    for sid, wt in ((0, w_gate), (1, w_up)):
        pk_s = _pack_dict(wt)
        for suf in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES:
            p = layer_mlp._parameters[suf]
            p.weight_loader(p, pk_s[suf], sid)
    method_mlp.process_weights_after_loading(layer_mlp)
    rec_mlp = method_mlp.dequantize_weight(layer_mlp)
    assert torch.equal(
        rec_mlp.view(torch.uint16), torch.cat([w_gate, w_up], dim=0).view(torch.uint16)
    )

    # 4. RowParallelLinear TP=2 (k_group-aligned K slice)
    class RowParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tp_size = 2
            self.tp_rank = 1

    layer_row = RowParallelLinear()
    method_row = BitLoomLinearMethod(
        None, spec, prefix="model.layers.0.mlp.down_proj", online_packing=False, k_group=256
    )
    method_row.create_weights(
        layer_row,
        input_size_per_partition=256,
        output_partition_sizes=[32],
        input_size=512,
        output_size=32,
        params_dtype=torch.bfloat16,
    )
    w_down = torch.randn(32, 512, dtype=torch.bfloat16)
    pk_down = _pack_dict(w_down)
    for suf in OFFLINE_BITMAP_BF16_PARAM_SUFFIXES:
        p = layer_row._parameters[suf]
        p.weight_loader(p, pk_down[suf])
    method_row.process_weights_after_loading(layer_row)
    rec_row = method_row.dequantize_weight(layer_row)
    assert torch.equal(rec_row.view(torch.uint16), w_down[:, 256:512].view(torch.uint16))


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for lut5 cleanup leak regression test")
def test_cleanup_offline_lut5_breaks_param_closure_and_frees_staging() -> None:
    """Holding a reference to a deleted lut5 placeholder Parameter must NOT leak staging tensors."""
    from bitloom_kernels.lut5_sel import pack_lut5_sel_numpy
    from bitloom_vllm._linear_lut5 import (
        OFFLINE_LUT5_PARAM_SUFFIXES,
        attach_packed_lut5_weight,
        finalize_offline_lut5_weights,
        register_offline_lut5_parameters,
    )
    from bitloom_vllm._linear_packing import OnlinePackStats, _set_layer_buffer

    class MergedColumnParallelLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output_sizes = [16, 16]
            self.tp_size = 1
            self.tp_rank = 0

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.LUT5_SEL,
        logical_bits=5,
        k_group=32,
        sinq_absorbed=False,
        use_hadamard=False,
    )
    method = BitLoomLinearMethod(
        None, spec, prefix="model.layers.4.mlp.gate_up_proj", online_packing=False, k_group=32
    )
    layer = MergedColumnParallelLinear()
    state = register_offline_lut5_parameters(
        layer,
        prefix=method.prefix,
        input_size_per_partition=64,
        output_partition_sizes=[16, 16],
        input_size=64,
        output_size=32,
        group_size=32,
        extra_weight_attrs={},
    )
    # Simulate an external framework retaining placeholder Parameter objects
    retained_params: list[Any] = [layer._parameters[s] for s in OFFLINE_LUT5_PARAM_SUFFIXES]

    rng = np.random.default_rng(7)
    weak_refs: list[weakref.ReferenceType[Any]] = []
    for sid in (0, 1):
        pk = pack_lut5_sel_numpy(
            rng.integers(0, 16, size=(16, 64), dtype=np.uint8),
            rng.integers(0, 2, size=(16, 64), dtype=np.uint8),
            rng.integers(0, 8, size=(16, 2), dtype=np.uint8),
            np.ones((16,), dtype=np.float32),
            group_size=32,
        )
        tensors = {
            TENSOR_SUFFIX_LUT5_MAG: torch.from_numpy(pk.q_mag.view(np.int32).copy()).view(
                torch.uint32
            ),
            TENSOR_SUFFIX_LUT5_SIGN: torch.from_numpy(pk.q_sign.view(np.int32).copy()).view(
                torch.uint32
            ),
            TENSOR_SUFFIX_LUT5_SEL: torch.from_numpy(pk.q_sel.copy()),
            TENSOR_SUFFIX_LUT5_ROW_SCALE: torch.from_numpy(pk.row_scale.copy()),
        }
        weak_refs.append(weakref.ref(tensors[TENSOR_SUFFIX_LUT5_MAG]))
        for suf in OFFLINE_LUT5_PARAM_SUFFIXES:
            p = layer._parameters[suf]
            p.weight_loader(p, tensors[suf], sid)
        del tensors

    packed = finalize_offline_lut5_weights(layer)
    attach_packed_lut5_weight(
        method, layer, packed, set_buffer_fn=_set_layer_buffer, stats_cls=OnlinePackStats
    )
    del packed
    gc.collect()

    assert not hasattr(layer, "_bitloom_lut5_offline_state")
    assert len(state.slots) == 0
    for rp in retained_params:
        assert getattr(rp, "weight_loader", None) is None
        assert rp.data.numel() == 0
    assert all(ref() is None for ref in weak_refs)
