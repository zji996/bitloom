"""Reverse MoE Super Expert stripping and CUDA-Graph-Safe `BitLoomFusedMoEMethod`.

Implements ADR-0003 & W030:
- Homogeneous routed backbone experts packed into contiguous 3D/4D `[E_b, ...]` buffers
  (`main_plane`, `escape_values`, `block_escape_offsets`, `row_scale`, optional `input_scale`)
  and executed via a single `bitloom::escape_int6_moe_gemm` kernel with CTA-uniform early exit
  on masked slots (zero HBM weight reads on Super Expert slots).
- Fixed-slot (`m <= 4`) high-precision BF16 Super Expert branch stored as contiguous
  `[m, 2*inter, hidden]` / `[m, hidden, inter]` buffers and executed via predicated
  `bitloom::bf16_indexed_moe_gemm` (zero host sync, zero HBM weight reads on non-hit slots).
- 100% `torch.cuda.CUDAGraph` compatible: zero `.item()`, `.tolist()`, `torch.unique()`,
  dynamic `torch.where()`, or data-dependent Python branching in `apply()`.
- Aligned with `vllm 0.34.0` `FusedMoEMethodBase.apply(layer, x, topk_weights, topk_ids,
  shared_experts, shared_experts_input)` and `compat.vllm_v1.select_experts`.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import bitloom_kernels.afp8 as _afp8_mod  # noqa: F401
from bitloom_core.schema import (
    VALID_K_GROUPS,
    VALID_LUT4_K_GROUPS,
    VALID_LUT5_K_GROUPS,
    FormatPrimitive,
    LayerFormatSpec,
    SuperExpertPolicy,
)
from bitloom_kernels.afp8 import (  # noqa: F401
    afp8_escape_int7_v2_gemm,
    afp8_escape_int7_v2_moe_gemm,
)
from bitloom_kernels.capability import (  # noqa: F401
    capability_cache_epoch,
    probe_device_capability,
)
from bitloom_kernels.escape_int6 import (
    EscapeInt6GpuWeight,
    EscapeInt7V2GpuWeight,
    _pack_codes_6bit_torch,
    _unpack_codes_6bit_torch,
    unpack_escape_int6_from_gpu,
    unpack_escape_int7_v2_from_gpu,
)
from bitloom_kernels.ops import (  # noqa: F401
    bf16_indexed_moe_gemm,
    ensure_escape_int6_ops_registered,
    escape_int6_gemm,
    escape_int6_moe_build_groups,
    escape_int6_moe_gemm,
    escape_int7_v2_gemm,
    escape_int7_v2_moe_gemm,
    moe_gated_act,
    moe_route_prepare,
    moe_weighted_combine,
)
from bitloom_kernels.quantize import online_pack_escape_int6

from bitloom_vllm._moe_dispatch import (
    _moe_apply,
    _moe_apply_builtin_shared,
    _moe_apply_routed_chunk,
    _moe_apply_routed_cuda,
)
from bitloom_vllm._moe_lut4_silver import (
    finalize_offline_lut4_silver_moe_weights,
    online_pack_lut4_silver_moe_stage,
    register_offline_lut4_silver_moe_parameters,
    unpack_cpu_lut4_silver_moe_expert,
)
from bitloom_vllm._moe_lut5 import (
    finalize_offline_lut5_moe_weights,
    online_pack_lut5_moe_stage,
    register_offline_lut5_moe_parameters,
    unpack_cpu_lut5_moe_expert,
)
from bitloom_vllm._moe_policy import (  # noqa: F401
    _AFP8_MOE_CAPS_CACHE,
    _GATED_ACT_CAPS_CACHE,
    _MOE_AFP8_REG_WARNED_KEYS,
    _MOE_CANONICAL_RE,
    _VALID_MOE_ACTIVATIONS,
    DEFAULT_MOE_CHUNK_SIZE,
    ReverseMoEPartition,
    RouteSplitResult,
    _Afp8MoePrebuiltCaps,
    _apply_gated_activation,
    _cpu_dequant_linear,
    _cpu_dequant_linear_v2,
    _detect_afp8_moe_prebuilt_caps,
    _detect_gated_act_scale_caps,
    _gated_bf16_mlp,
    _GatedActScaleCaps,
    _get_moe_afp8_min_m,
    _get_moe_routed_afp8_policy,
    _moe_v2_afp8_shape_ok,
    _normalize_moe_activation,
    _resolve_moe_afp8_policy,
    _resolve_moe_chunk_size,
    _run_moe_gated_act_with_optional_scale,
    _should_use_moe_routed_afp8,
    _swiglu_bf16_mlp,
)
from bitloom_vllm.compat.vllm_v1 import (  # noqa: F401
    FusedMoEMethodBase,
    apply_external_shared_experts,
    select_experts,
    set_weight_attrs,
)
from bitloom_vllm.linear import (  # noqa: F401
    _is_compiling_or_capturing,
    _set_layer_buffer,
    _validate_wxa16_activation,
)
from bitloom_vllm.moe_weight_loader import (
    _gather_v2_escape_segments,
    finalize_offline_moe_weights,
    register_offline_moe_parameters,
)

if TYPE_CHECKING:
    import torch

    from bitloom_vllm.config import BitLoomQuantConfig

logger = logging.getLogger(__name__)


class BitLoomFusedMoEMethod(FusedMoEMethodBase):
    """CUDA-Graph-Safe Reverse MoE method with contiguous `[E_b, ...]` backbone + BF16 Supers.

    Supports both:
    - vLLM 0.34+ `FusedMoEMethodBase` lifecycle (`create_weights` ->
      `process_weights_after_loading` -> `apply(layer, x, topk_weights, topk_ids, ...)`).
    - Direct standalone PyTorch usage (`load_from_bf16_weights(...)` -> `forward(...)`).
    """

    accepts_quantized_input: bool = False
    moe_kernel: Any = None
    moe_quant_config: Any = None

    def __init__(
        self,
        quant_config: BitLoomQuantConfig | None,
        layer_spec: LayerFormatSpec,
        *,
        prefix: str = "",
        online_packing: bool = True,
        use_sinq: bool = True,
        sinq_iters: int = 8,
        escape_target: float = 0.18,
        k_group: int = 256,
        super_expert_policy: SuperExpertPolicy | None = None,
        activation: str | Any = "silu",
        moe_chunk_size: int | None = None,
        ep_expert_to_rank: Sequence[int] | Mapping[Any, Any] | None = None,
        ep_balance_plan: Any = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if layer_spec.use_hadamard:
            raise ValueError("BitLoom MoE forbids Hadamard rotation on entropy-compressed formats")
        if layer_spec.primitive is FormatPrimitive.LUT4_SILVER:
            if k_group not in VALID_LUT4_K_GROUPS:
                raise ValueError(
                    f"lut4_silver MoE k_group must be one of {VALID_LUT4_K_GROUPS}, got {k_group}"
                )
        elif layer_spec.primitive is FormatPrimitive.LUT5_SEL:
            if k_group not in VALID_LUT5_K_GROUPS:
                raise ValueError(
                    f"lut5_sel MoE k_group must be one of {VALID_LUT5_K_GROUPS}, got {k_group}"
                )
        elif k_group not in VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")

        self.moe_kernel = None
        self.moe_quant_config = None
        self.quant_config = quant_config
        self.layer_spec = layer_spec
        self.prefix = prefix
        self.online_packing = online_packing
        self.use_sinq = use_sinq
        self.sinq_iters = sinq_iters
        self.escape_target = escape_target
        self.k_group = k_group
        self.activation: str = _normalize_moe_activation(activation)
        self.moe_chunk_size: int | None = moe_chunk_size
        self._resolved_moe_chunk_size: int = _resolve_moe_chunk_size(moe_chunk_size)
        if super_expert_policy is not None:
            self.super_expert_policy = super_expert_policy
        elif quant_config is not None:
            self.super_expert_policy = quant_config.bitloom_config.super_expert_policy
        else:
            self.super_expert_policy = SuperExpertPolicy()

        meta = quant_config.bitloom_config.metadata if quant_config is not None else {}
        qcfg_ep_map = (
            getattr(quant_config, "ep_expert_to_rank", None) if quant_config is not None else None
        )
        qcfg_ep_plan = (
            getattr(quant_config, "ep_balance_plan", None) if quant_config is not None else None
        )
        qcfg_ckpt = (
            (
                getattr(quant_config, "checkpoint_dir", None)
                or getattr(quant_config, "model_dir", None)
            )
            if quant_config is not None
            else None
        )
        self.ep_expert_to_rank = (
            ep_expert_to_rank
            if ep_expert_to_rank is not None
            else (qcfg_ep_map if qcfg_ep_map is not None else meta.get("ep_expert_to_rank"))
        )
        self.ep_balance_plan = (
            ep_balance_plan
            if ep_balance_plan is not None
            else (qcfg_ep_plan if qcfg_ep_plan is not None else meta.get("ep_balance_plan"))
        )
        self.checkpoint_dir = (
            checkpoint_dir
            if checkpoint_dir is not None
            else (qcfg_ckpt or meta.get("checkpoint_dir") or meta.get("model_dir"))
        )

        self.partition: ReverseMoEPartition | None = None
        self._default_layer: Any = None
        self.stats: dict[str, int] = {
            "forward_calls": 0,
            "backbone_kernel_calls": 0,
            "super_kernel_calls": 0,
            "shared_expert_calls": 0,
        }

    def reset_stats(self, layer: Any = None) -> None:
        """Reset static Python dispatch counters and device-side Super Expert hit accumulator."""
        for key in self.stats:
            self.stats[key] = 0
        target = layer if layer is not None else self._default_layer
        hit_buf = getattr(target, "bitloom_super_hit_count", None) if target is not None else None
        if hit_buf is not None:
            hit_buf.zero_()

    def get_runtime_stats(self, layer: Any = None) -> dict[str, int]:
        """Read static counters plus device-side `super_slot_hits` (call outside graph capture)."""
        target = layer if layer is not None else self._default_layer
        hit_buf = getattr(target, "bitloom_super_hit_count", None) if target is not None else None
        hits = int(hit_buf.item()) if hit_buf is not None else 0
        return {**self.stats, "super_slot_hits": hits}

    def get_fused_moe_quant_config(self, layer: Any) -> Any:
        """Return vLLM 0.34+ modular FusedMoE quant config (`None` for custom Reverse MoE apply)."""
        del layer
        return None

    def create_weights(
        self,
        layer: Any,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: Any,
        **extra_weight_attrs: Any,
    ) -> None:
        """Allocate raw expert tensors (`online_packing=True`) or offline loader slots."""
        if not self.online_packing and self.layer_spec.primitive is FormatPrimitive.LUT4_SILVER:
            state_l4 = register_offline_lut4_silver_moe_parameters(
                layer,
                prefix=self.prefix,
                num_experts=int(num_experts),
                hidden_size=int(hidden_size),
                intermediate_size_per_partition=int(intermediate_size_per_partition),
                k_group=self.k_group,
                super_expert_policy=self.super_expert_policy,
                extra_weight_attrs=extra_weight_attrs,
                ep_expert_to_rank=extra_weight_attrs.get(
                    "ep_expert_to_rank", self.ep_expert_to_rank
                ),
                ep_balance_plan=extra_weight_attrs.get("ep_balance_plan", self.ep_balance_plan),
                checkpoint_dir=extra_weight_attrs.get("checkpoint_dir", self.checkpoint_dir),
            )
            self.partition = state_l4.local_partition
            return

        if not self.online_packing and self.layer_spec.primitive is FormatPrimitive.LUT5_SEL:
            state_l5 = register_offline_lut5_moe_parameters(
                layer,
                prefix=self.prefix,
                num_experts=int(num_experts),
                hidden_size=int(hidden_size),
                intermediate_size_per_partition=int(intermediate_size_per_partition),
                group_size=self.k_group,
                super_expert_policy=self.super_expert_policy,
                extra_weight_attrs=extra_weight_attrs,
                ep_expert_to_rank=extra_weight_attrs.get(
                    "ep_expert_to_rank", self.ep_expert_to_rank
                ),
                ep_balance_plan=extra_weight_attrs.get("ep_balance_plan", self.ep_balance_plan),
                checkpoint_dir=extra_weight_attrs.get("checkpoint_dir", self.checkpoint_dir),
            )
            self.partition = state_l5.local_partition
            return

        if not self.online_packing and self.layer_spec.primitive is FormatPrimitive.ESCAPE_INT6:
            state = register_offline_moe_parameters(
                layer,
                prefix=self.prefix,
                num_experts=int(num_experts),
                hidden_size=int(hidden_size),
                intermediate_size_per_partition=int(intermediate_size_per_partition),
                k_group=self.k_group,
                logical_bits=self.layer_spec.logical_bits,
                super_expert_policy=self.super_expert_policy,
                backbone_primitive=self.layer_spec.primitive,
                extra_weight_attrs=extra_weight_attrs,
                escape_value_bits=self.layer_spec.escape_value_bits,
                ep_expert_to_rank=extra_weight_attrs.get(
                    "ep_expert_to_rank", self.ep_expert_to_rank
                ),
                ep_balance_plan=extra_weight_attrs.get("ep_balance_plan", self.ep_balance_plan),
                checkpoint_dir=extra_weight_attrs.get("checkpoint_dir", self.checkpoint_dir),
            )
            self.partition = state.local_partition
            return

        import torch

        partition = ReverseMoEPartition.from_policy(
            self.prefix,
            int(num_experts),
            self.super_expert_policy,
            backbone_primitive=self.layer_spec.primitive,
        )
        self.partition = partition
        layer.bitloom_partition = partition
        layer.bitloom_num_experts = int(num_experts)
        layer.bitloom_hidden_size = int(hidden_size)
        layer.bitloom_intermediate_size = int(intermediate_size_per_partition)

        w13 = torch.nn.Parameter(
            torch.empty(
                (num_experts, 2 * intermediate_size_per_partition, hidden_size),
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        w2 = torch.nn.Parameter(
            torch.empty(
                (num_experts, hidden_size, intermediate_size_per_partition),
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w13, extra_weight_attrs)
        set_weight_attrs(w2, extra_weight_attrs)

        if hasattr(layer, "register_parameter"):
            layer.register_parameter("w13_weight", w13)
            layer.register_parameter("w2_weight", w2)
        else:
            layer.w13_weight = w13
            layer.w2_weight = w2

    def _pack_backbone_stage(
        self,
        weights_3d: torch.Tensor,
        expert_ids: tuple[int, ...],
        *,
        logical_bits: int,
        escape_value_bits: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Pack `E_b` homogeneous experts into contiguous 4D/1D/2D `escape_int6/7` buffers."""
        import torch

        n_rows = int(weights_3d.shape[1])
        k_cols = int(weights_3d.shape[2])
        device = weights_3d.device
        words_per_block = self.k_group // 8
        num_k_blocks = (
            (k_cols + self.k_group - 1) // self.k_group if (n_rows > 0 and k_cols > 0) else 0
        )
        empty_ev_dtype = torch.uint8 if escape_value_bits == 6 else torch.int8

        if not expert_ids:
            return (
                torch.empty(
                    (0, n_rows, num_k_blocks, words_per_block), dtype=torch.uint32, device=device
                ),
                torch.empty((0,), dtype=empty_ev_dtype, device=device),
                torch.empty((0,), dtype=torch.uint32, device=device),
                torch.empty((0, n_rows), dtype=torch.float32, device=device),
                None,
            )

        mp_list: list[torch.Tensor] = []
        ev_list: list[torch.Tensor] = []
        codes6_list: list[torch.Tensor] = []
        bo_parts: list[torch.Tensor] = []
        rs_list: list[torch.Tensor] = []
        is_list: list[torch.Tensor | None] = []
        esc_cursor = 0

        for eid in expert_ids:
            packed_e, is_e = online_pack_escape_int6(
                weights_3d[eid],
                logical_bits=logical_bits,
                escape_target=self.escape_target,
                use_sinq=self.use_sinq,
                sinq_iters=self.sinq_iters,
                k_group=self.k_group,
                escape_value_bits=escape_value_bits,
            )
            mp_list.append(packed_e.main_plane)
            num_esc_e = packed_e.num_escapes
            if escape_value_bits == 6:
                if num_esc_e > 0:
                    codes6_list.append(_unpack_codes_6bit_torch(packed_e.escape_values, num_esc_e))
            else:
                ev_list.append(packed_e.escape_values)
            bo_parts.append(packed_e.block_escape_offsets[:-1].to(torch.int64) + esc_cursor)
            esc_cursor += num_esc_e
            rs_list.append(packed_e.row_scale)
            is_list.append(is_e)

        main_plane = torch.stack(mp_list, dim=0).contiguous()
        if escape_value_bits == 6:
            escape_values = (
                _pack_codes_6bit_torch(torch.cat(codes6_list, dim=0).to(torch.int32))
                if esc_cursor > 0
                else torch.empty((0,), dtype=torch.uint8, device=device)
            )
        else:
            escape_values = (
                torch.cat(ev_list, dim=0).contiguous()
                if esc_cursor > 0
                else torch.empty((0,), dtype=torch.int8, device=device)
            )
        sentinel = torch.tensor([esc_cursor], dtype=torch.int64, device=device)
        block_escape_offsets = torch.cat([*bo_parts, sentinel], dim=0).to(torch.uint32).contiguous()
        row_scale = torch.stack(rs_list, dim=0).contiguous()

        input_scale: torch.Tensor | None = None
        if any(sc is not None for sc in is_list):
            ones_is = torch.ones((k_cols,), dtype=torch.bfloat16, device=device)
            input_scale = torch.stack(
                [sc if sc is not None else ones_is for sc in is_list],
                dim=0,
            ).contiguous()

        return main_plane, escape_values, block_escape_offsets, row_scale, input_scale

    def _register_shared_expert_buffers(
        self,
        layer: Any,
        partition: ReverseMoEPartition,
        shared_w13_raw: Any,
        shared_w2_raw: Any,
    ) -> None:
        import torch

        if shared_w13_raw is None or shared_w2_raw is None:
            layer.bitloom_shared_mode = "none"
            return

        if partition.quantize_shared_experts:
            if self.layer_spec.primitive in (
                FormatPrimitive.LUT5_SEL,
                FormatPrimitive.LUT4_SILVER,
            ):
                layer.bitloom_shared_mode = "lut5_sel"
                shared_g = 32
                for tag, raw_t in (("w13", shared_w13_raw.data), ("w2", shared_w2_raw.data)):
                    qm, qs, qsel, rs = online_pack_lut5_moe_stage(
                        raw_t.unsqueeze(0), (0,), group_size=shared_g
                    )
                    _set_layer_buffer(layer, f"bitloom_shared_{tag}_q_mag", qm[0].contiguous())
                    _set_layer_buffer(layer, f"bitloom_shared_{tag}_q_sign", qs[0].contiguous())
                    _set_layer_buffer(layer, f"bitloom_shared_{tag}_q_sel", qsel[0].contiguous())
                    _set_layer_buffer(layer, f"bitloom_shared_{tag}_row_scale", rs[0].contiguous())
                    setattr(layer, f"bitloom_shared_{tag}_lut5_group_size", shared_g)
                return
            layer.bitloom_shared_mode = "escape_int7"
            for tag, raw_t in (("w13", shared_w13_raw.data), ("w2", shared_w2_raw.data)):
                packed_s, is_s = online_pack_escape_int6(
                    raw_t,
                    logical_bits=7,
                    escape_target=self.escape_target,
                    use_sinq=self.use_sinq,
                    sinq_iters=self.sinq_iters,
                    k_group=self.k_group,
                    escape_value_bits=self.layer_spec.escape_value_bits,
                )
                _set_layer_buffer(
                    layer, f"bitloom_shared_{tag}_main_plane", packed_s.main_plane.contiguous()
                )
                _set_layer_buffer(
                    layer,
                    f"bitloom_shared_{tag}_escape_values",
                    packed_s.escape_values.contiguous(),
                )
                _set_layer_buffer(
                    layer,
                    f"bitloom_shared_{tag}_block_escape_offsets",
                    packed_s.block_escape_offsets.contiguous(),
                )
                _set_layer_buffer(
                    layer, f"bitloom_shared_{tag}_row_scale", packed_s.row_scale.contiguous()
                )
                _set_layer_buffer(layer, f"bitloom_shared_{tag}_input_scale", is_s)
        else:
            layer.bitloom_shared_mode = "bf16"
            _set_layer_buffer(
                layer,
                "bitloom_shared_w13",
                shared_w13_raw.data.detach().to(dtype=torch.bfloat16).contiguous(),
            )
            _set_layer_buffer(
                layer,
                "bitloom_shared_w2",
                shared_w2_raw.data.detach().to(dtype=torch.bfloat16).contiguous(),
            )

    def process_weights_after_loading(self, layer: Any) -> None:
        """Finalize offline Reverse MoE shards or online-pack raw BF16 experts."""
        import torch

        if getattr(layer, "_bitloom_lut4_silver_moe_offline_state", None) is not None:
            self.partition = finalize_offline_lut4_silver_moe_weights(
                layer, set_buffer_fn=_set_layer_buffer
            )
            raw_pes = getattr(layer, "per_expert_scale", None)
            if raw_pes is not None:
                _set_layer_buffer(
                    layer,
                    "per_expert_scale",
                    raw_pes.detach().to(dtype=torch.float32).contiguous(),
                )
            self._default_layer = layer
            return

        if getattr(layer, "_bitloom_lut5_moe_offline_state", None) is not None:
            self.partition = finalize_offline_lut5_moe_weights(
                layer, set_buffer_fn=_set_layer_buffer
            )
            raw_pes = getattr(layer, "per_expert_scale", None)
            if raw_pes is not None:
                _set_layer_buffer(
                    layer,
                    "per_expert_scale",
                    raw_pes.detach().to(dtype=torch.float32).contiguous(),
                )
            self._default_layer = layer
            return

        if getattr(layer, "_bitloom_moe_offline_state", None) is not None:
            self.partition = finalize_offline_moe_weights(layer)
            raw_pes = getattr(layer, "per_expert_scale", None)
            if raw_pes is not None:
                _set_layer_buffer(
                    layer,
                    "per_expert_scale",
                    raw_pes.detach().to(dtype=torch.float32).contiguous(),
                )
            if (
                getattr(layer, "bitloom_backbone_mode", None) == "escape_int7_v2"
                or getattr(layer, "bitloom_shared_mode", None) == "escape_int7_v2"
            ):
                dev_buf = getattr(layer, "bitloom_w13_main_plane", None)
                if dev_buf is None:
                    dev_buf = getattr(layer, "bitloom_shared_w13_main_plane", None)
                if dev_buf is not None and dev_buf.is_cuda:
                    _resolve_moe_afp8_policy(layer, dev_buf.device)
                else:
                    layer._bitloom_afp8_eligible = True
                    layer._bitloom_afp8_min_m = None
                    layer._bitloom_afp8_routed_policy = None
            self._default_layer = layer
            return

        w13_raw = getattr(layer, "w13_weight", None)
        w2_raw = getattr(layer, "w2_weight", None)
        if w13_raw is None or w2_raw is None:
            raise RuntimeError(
                f"MoE layer {self.prefix!r} requires w13_weight and w2_weight before processing"
            )

        device = w13_raw.device
        num_experts = int(w13_raw.shape[0])
        hidden_size = int(w13_raw.shape[2])
        inter_size = int(w2_raw.shape[2])
        partition = ReverseMoEPartition.from_policy(
            self.prefix,
            num_experts,
            self.super_expert_policy,
            backbone_primitive=self.layer_spec.primitive,
        )
        self.partition = partition
        layer.bitloom_partition = partition
        layer.bitloom_num_experts = num_experts
        layer.bitloom_hidden_size = hidden_size
        layer.bitloom_intermediate_size = inter_size
        layer.bitloom_k_group = self.k_group
        layer.bitloom_logical_bits = self.layer_spec.logical_bits
        layer.bitloom_escape_value_bits = self.layer_spec.escape_value_bits

        b_map = [-1] * num_experts
        for slot_idx, eid in enumerate(partition.backbone_expert_ids):
            b_map[eid] = slot_idx
        s_map = [-1] * num_experts
        for slot_idx, eid in enumerate(partition.super_expert_ids):
            s_map[eid] = slot_idx

        _set_layer_buffer(
            layer,
            "bitloom_backbone_slot_map",
            torch.tensor(b_map, dtype=torch.int32, device=device),
        )
        _set_layer_buffer(
            layer,
            "bitloom_super_slot_map",
            torch.tensor(s_map, dtype=torch.int32, device=device),
        )
        _set_layer_buffer(
            layer,
            "bitloom_super_hit_count",
            torch.zeros((1,), dtype=torch.int32, device=device),
        )

        with torch.no_grad():
            if self.layer_spec.primitive is FormatPrimitive.LUT4_SILVER:
                layer.bitloom_backbone_mode = "lut4_silver"
                for tag, raw_3d in (("w13", w13_raw.data), ("w2", w2_raw.data)):
                    qn, qs, rs = online_pack_lut4_silver_moe_stage(
                        raw_3d,
                        partition.backbone_expert_ids,
                    )
                    _set_layer_buffer(layer, f"bitloom_{tag}_q_nib", qn)
                    _set_layer_buffer(layer, f"bitloom_{tag}_q_sel", qs)
                    _set_layer_buffer(layer, f"bitloom_{tag}_row_scale", rs)
            elif self.layer_spec.primitive is FormatPrimitive.LUT5_SEL:
                layer.bitloom_backbone_mode = "lut5_sel"
                for tag, raw_3d in (("w13", w13_raw.data), ("w2", w2_raw.data)):
                    qm, qs, qsel, rs = online_pack_lut5_moe_stage(
                        raw_3d,
                        partition.backbone_expert_ids,
                        group_size=self.k_group,
                    )
                    _set_layer_buffer(layer, f"bitloom_{tag}_q_mag", qm)
                    _set_layer_buffer(layer, f"bitloom_{tag}_q_sign", qs)
                    _set_layer_buffer(layer, f"bitloom_{tag}_q_sel", qsel)
                    _set_layer_buffer(layer, f"bitloom_{tag}_row_scale", rs)
                    setattr(layer, f"bitloom_{tag}_lut5_group_size", int(self.k_group))
            elif self.layer_spec.primitive is FormatPrimitive.ESCAPE_INT6:
                layer.bitloom_backbone_mode = "escape_int6"
                for tag, raw_3d in (("w13", w13_raw.data), ("w2", w2_raw.data)):
                    mp, ev, bo, rs, isc = self._pack_backbone_stage(
                        raw_3d,
                        partition.backbone_expert_ids,
                        logical_bits=self.layer_spec.logical_bits,
                        escape_value_bits=self.layer_spec.escape_value_bits,
                    )
                    _set_layer_buffer(layer, f"bitloom_{tag}_main_plane", mp)
                    _set_layer_buffer(layer, f"bitloom_{tag}_escape_values", ev)
                    _set_layer_buffer(layer, f"bitloom_{tag}_block_escape_offsets", bo)
                    _set_layer_buffer(layer, f"bitloom_{tag}_row_scale", rs)
                    _set_layer_buffer(layer, f"bitloom_{tag}_input_scale", isc)
            else:
                layer.bitloom_backbone_mode = "bf16_fallback"
                b_ids = list(partition.backbone_expert_ids)
                if b_ids:
                    b_idx = torch.tensor(b_ids, dtype=torch.long, device=device)
                    bw13 = w13_raw.data.index_select(0, b_idx).to(torch.bfloat16).contiguous()
                    bw2 = w2_raw.data.index_select(0, b_idx).to(torch.bfloat16).contiguous()
                else:
                    bw13 = torch.empty(
                        (0, 2 * inter_size, hidden_size), dtype=torch.bfloat16, device=device
                    )
                    bw2 = torch.empty(
                        (0, hidden_size, inter_size), dtype=torch.bfloat16, device=device
                    )
                _set_layer_buffer(layer, "bitloom_backbone_bf16_w13", bw13)
                _set_layer_buffer(layer, "bitloom_backbone_bf16_w2", bw2)

            m = len(partition.super_expert_ids)
            if m > 0:
                s_idx = torch.tensor(
                    list(partition.super_expert_ids), dtype=torch.long, device=device
                )
                sw13 = w13_raw.data.index_select(0, s_idx).to(dtype=torch.bfloat16).contiguous()
                sw2 = w2_raw.data.index_select(0, s_idx).to(dtype=torch.bfloat16).contiguous()
            else:
                sw13 = torch.empty(
                    (0, 2 * inter_size, hidden_size), dtype=torch.bfloat16, device=device
                )
                sw2 = torch.empty((0, hidden_size, inter_size), dtype=torch.bfloat16, device=device)
            _set_layer_buffer(layer, "bitloom_super_w13", sw13)
            _set_layer_buffer(layer, "bitloom_super_w2", sw2)

            self._register_shared_expert_buffers(
                layer,
                partition,
                getattr(layer, "shared_w13_weight", None),
                getattr(layer, "shared_w2_weight", None),
            )

            raw_pes = getattr(layer, "per_expert_scale", None)
            if raw_pes is not None:
                _set_layer_buffer(
                    layer,
                    "per_expert_scale",
                    raw_pes.detach().to(device=device, dtype=torch.float32).contiguous(),
                )

        if device.type == "cuda":
            ensure_escape_int6_ops_registered()
            if self.layer_spec.primitive is FormatPrimitive.LUT4_SILVER:
                from bitloom_kernels.lut4_silver import (  # noqa: PLC0415
                    ensure_lut4_silver_ops_registered,
                )

                ensure_lut4_silver_ops_registered()
                if getattr(layer, "bitloom_shared_mode", None) == "lut5_sel":
                    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                        ensure_lut5_sel_ops_registered,
                    )

                    ensure_lut5_sel_ops_registered()
                _resolve_moe_afp8_policy(layer, device)
            elif self.layer_spec.primitive is FormatPrimitive.LUT5_SEL:
                from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
                    ensure_lut5_sel_ops_registered,
                )

                ensure_lut5_sel_ops_registered()

        params = getattr(layer, "_parameters", None)
        for attr in ("w13_weight", "w2_weight", "shared_w13_weight", "shared_w2_weight"):
            if isinstance(params, dict) and attr in params:
                del params[attr]
            elif hasattr(layer, attr):
                try:
                    delattr(layer, attr)
                except AttributeError:
                    setattr(layer, attr, None)

        self._default_layer = layer

    def load_from_bf16_weights(
        self,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        *,
        shared_w13: torch.Tensor | None = None,
        shared_w2: torch.Tensor | None = None,
        per_expert_scale: torch.Tensor | None = None,
        activation: str | Any | None = None,
    ) -> ReverseMoEPartition:
        """Convenience loader for direct PyTorch/GPU testing without a vLLM FusedMoE shell."""
        if (shared_w13 is None) != (shared_w2 is None):
            raise ValueError("shared_w13 and shared_w2 must both be provided or both None")
        if activation is not None:
            self.activation = _normalize_moe_activation(activation)

        layer = SimpleNamespace(
            w13_weight=w13_weight.detach(),
            w2_weight=w2_weight.detach(),
            shared_w13_weight=shared_w13.detach() if shared_w13 is not None else None,
            shared_w2_weight=shared_w2.detach() if shared_w2 is not None else None,
            per_expert_scale=per_expert_scale.detach() if per_expert_scale is not None else None,
            activation=self.activation,
        )
        self.process_weights_after_loading(layer)
        assert self.partition is not None
        return self.partition

    def _resolve_activation(self, layer: Any, activation: str | Any | None = None) -> str:
        if activation is not None:
            return _normalize_moe_activation(activation)
        layer_act = getattr(layer, "activation", None)
        if layer_act is None:
            layer_act = getattr(getattr(layer, "moe_config", None), "activation", None)
        if layer_act is not None:
            return _normalize_moe_activation(layer_act)
        return self.activation

    def _apply_routed_cuda(
        self,
        layer: Any,
        x_2d: torch.Tensor,
        backbone_slots: torch.Tensor,
        super_slots: torch.Tensor,
        num_topk: int,
        *,
        activation: str = "silu",
        eff_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _moe_apply_routed_cuda(
            self,
            layer,
            x_2d,
            backbone_slots,
            super_slots,
            num_topk,
            activation=activation,
            eff_weights=eff_weights,
        )

    def _unpack_cpu_backbone_expert(
        self,
        layer: Any,
        tag: str,
        slot: int,
        *,
        in_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        import torch

        mp = getattr(layer, f"bitloom_{tag}_main_plane")
        ev = getattr(layer, f"bitloom_{tag}_escape_values")
        bo = getattr(layer, f"bitloom_{tag}_block_escape_offsets")
        rs = getattr(layer, f"bitloom_{tag}_row_scale")
        isc = getattr(layer, f"bitloom_{tag}_input_scale")

        n_rows = int(mp.shape[1])
        num_kb = int(mp.shape[2])
        blocks_per_exp = n_rows * num_kb
        blk_start = slot * blocks_per_exp
        blk_end = blk_start + blocks_per_exp

        bo_slice = bo[blk_start : blk_end + 1]
        esc_start = int(bo_slice[0].item())
        esc_end = int(bo_slice[-1].item())
        local_bo = (bo_slice.to(torch.int64) - esc_start).to(torch.uint32).contiguous()

        ev_bits = 6 if ev.dtype == torch.uint8 else 8
        if ev_bits == 6:
            total_esc = int(bo[-1].item())
            if esc_end > esc_start:
                all_codes = _unpack_codes_6bit_torch(ev, total_esc)
                local_ev = _pack_codes_6bit_torch(all_codes[esc_start:esc_end].to(torch.int32))
            else:
                local_ev = torch.empty((0,), dtype=torch.uint8, device=ev.device)
        else:
            local_ev = ev[esc_start:esc_end].contiguous()

        packed = EscapeInt6GpuWeight(
            main_plane=mp[slot].contiguous(),
            escape_values=local_ev,
            block_escape_offsets=local_bo,
            row_scale=rs[slot].contiguous(),
            out_features=n_rows,
            in_features=in_features,
            logical_bits=int(getattr(layer, "bitloom_logical_bits", self.layer_spec.logical_bits)),
            k_group=int(getattr(layer, "bitloom_k_group", self.k_group)),
            escape_value_bits=ev_bits,
        )
        w_f32 = unpack_escape_int6_from_gpu(packed, dequantize=True)
        is_slot = isc[slot] if isc is not None else None
        return w_f32, is_slot

    def _unpack_cpu_backbone_expert_v2(
        self,
        layer: Any,
        tag: str,
        slot: int,
        *,
        in_features: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        mp = getattr(layer, f"bitloom_{tag}_main_plane")
        ev = getattr(layer, f"bitloom_{tag}_escape_values")
        pb = getattr(layer, f"bitloom_{tag}_offset_page_bases")
        loc = getattr(layer, f"bitloom_{tag}_offset_local_u16")
        rs = getattr(layer, f"bitloom_{tag}_row_scale")
        isc = getattr(layer, f"bitloom_{tag}_input_scale")

        n_rows = int(mp.shape[1])
        num_kb = int(mp.shape[2])
        blocks_per_exp = n_rows * num_kb
        blk_start = slot * blocks_per_exp
        blk_end = blk_start + blocks_per_exp

        local_pb, local_loc, local_ev = _gather_v2_escape_segments(
            pb, loc, ev, [(blk_start, blk_end)], mp.device
        )
        packed_v2 = EscapeInt7V2GpuWeight(
            main_plane=mp[slot].contiguous(),
            escape_values=local_ev,
            offset_page_bases=local_pb,
            offset_local_u16=local_loc,
            row_scale=rs[slot].contiguous(),
            out_features=n_rows,
            in_features=in_features,
            k_group=int(getattr(layer, "bitloom_k_group", self.k_group)),
        )
        w_f32 = unpack_escape_int7_v2_from_gpu(packed_v2, dequantize=True)
        is_slot = isc[slot] if isc is not None else None
        return w_f32, is_slot

    def _apply_routed_cpu(
        self,
        layer: Any,
        x_2d: torch.Tensor,
        backbone_slots: torch.Tensor,
        super_slots: torch.Tensor,
        num_topk: int,
        *,
        activation: str = "silu",
    ) -> torch.Tensor:
        import torch
        import torch.nn.functional as F

        partition: ReverseMoEPartition = layer.bitloom_partition
        num_pairs = int(backbone_slots.shape[0])
        hidden_size = int(layer.bitloom_hidden_size)
        inter_size = int(layer.bitloom_intermediate_size)
        e_b = len(partition.backbone_expert_ids)
        m_s = len(partition.super_expert_ids)

        pair_out = torch.zeros((num_pairs, hidden_size), dtype=torch.float32, device=x_2d.device)

        if e_b > 0:
            self.stats["backbone_kernel_calls"] += 2
            mode = getattr(layer, "bitloom_backbone_mode", "escape_int6")
            for slot in range(e_b):
                pair_idx = torch.nonzero(backbone_slots == slot, as_tuple=False).squeeze(-1)
                if pair_idx.numel() == 0:
                    continue
                tok_idx = torch.div(pair_idx, num_topk, rounding_mode="floor")
                x_e = x_2d.index_select(0, tok_idx).to(torch.float32)
                if mode == "lut4_silver":
                    w13_f32 = unpack_cpu_lut4_silver_moe_expert(
                        layer, "w13", slot, in_features=hidden_size
                    )
                    w2_f32 = unpack_cpu_lut4_silver_moe_expert(
                        layer, "w2", slot, in_features=inter_size
                    )
                    gu = F.linear(x_e, w13_f32)
                    g, u = gu.chunk(2, dim=-1)
                    act = _apply_gated_activation(
                        g.to(x_2d.dtype), u.to(x_2d.dtype), activation
                    ).to(torch.float32)
                    y_e = F.linear(act, w2_f32)
                elif mode == "lut5_sel":
                    w13_f32 = unpack_cpu_lut5_moe_expert(
                        layer, "w13", slot, in_features=hidden_size
                    )
                    w2_f32 = unpack_cpu_lut5_moe_expert(layer, "w2", slot, in_features=inter_size)
                    gu = F.linear(x_e, w13_f32)
                    g, u = gu.chunk(2, dim=-1)
                    act = _apply_gated_activation(
                        g.to(x_2d.dtype), u.to(x_2d.dtype), activation
                    ).to(torch.float32)
                    y_e = F.linear(act, w2_f32)
                elif mode in ("escape_int6", "escape_int7_v2"):
                    unpack_fn = (
                        self._unpack_cpu_backbone_expert_v2
                        if mode == "escape_int7_v2"
                        else self._unpack_cpu_backbone_expert
                    )
                    w13_f32, is13 = unpack_fn(layer, "w13", slot, in_features=hidden_size)
                    w2_f32, is2 = unpack_fn(layer, "w2", slot, in_features=inter_size)
                    x13 = x_e * is13.to(torch.float32) if is13 is not None else x_e
                    gu = F.linear(x13, w13_f32)
                    g, u = gu.chunk(2, dim=-1)
                    act = _apply_gated_activation(
                        g.to(x_2d.dtype), u.to(x_2d.dtype), activation
                    ).to(torch.float32)
                    act2 = act * is2.to(torch.float32) if is2 is not None else act
                    y_e = F.linear(act2, w2_f32)
                else:
                    y_e = _gated_bf16_mlp(
                        x_e.to(torch.bfloat16),
                        layer.bitloom_backbone_bf16_w13[slot],
                        layer.bitloom_backbone_bf16_w2[slot],
                        activation=activation,
                    ).to(torch.float32)
                pair_out.index_copy_(0, pair_idx, y_e)

        if m_s > 0:
            self.stats["super_kernel_calls"] += 2
            hit_buf = getattr(layer, "bitloom_super_hit_count", None)
            for slot in range(m_s):
                pair_idx = torch.nonzero(super_slots == slot, as_tuple=False).squeeze(-1)
                if pair_idx.numel() == 0:
                    continue
                if hit_buf is not None:
                    hit_buf.add_(int(pair_idx.numel()))
                tok_idx = torch.div(pair_idx, num_topk, rounding_mode="floor")
                x_s = x_2d.index_select(0, tok_idx).to(torch.bfloat16)
                y_s = _gated_bf16_mlp(
                    x_s,
                    layer.bitloom_super_w13[slot],
                    layer.bitloom_super_w2[slot],
                    activation=activation,
                ).to(torch.float32)
                pair_out.index_copy_(0, pair_idx, y_s)

        return pair_out.to(torch.bfloat16)

    def _apply_builtin_shared(
        self,
        layer: Any,
        x_2d: torch.Tensor,
        *,
        activation: str = "silu",
    ) -> torch.Tensor | None:
        return _moe_apply_builtin_shared(self, layer, x_2d, activation=activation)

    def _apply_routed_chunk(
        self,
        layer: Any,
        x_chunk: torch.Tensor,
        topk_weights_chunk: torch.Tensor,
        topk_ids_chunk: torch.Tensor,
        *,
        num_experts: int,
        hidden_size: int,
        eff_activation: str,
        pes_f32: torch.Tensor | None,
    ) -> torch.Tensor:
        return _moe_apply_routed_chunk(
            self,
            layer,
            x_chunk,
            topk_weights_chunk,
            topk_ids_chunk,
            num_experts=num_experts,
            hidden_size=hidden_size,
            eff_activation=eff_activation,
            pes_f32=pes_f32,
        )

    def apply(
        self,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | int | None = None,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
        *,
        router_logits: torch.Tensor | None = None,
        top_k: int | None = None,
        renormalize: bool = True,
        router: Any = None,
        scoring_func: str = "softmax",
        use_grouped_topk: bool = False,
        num_expert_group: int = 0,
        topk_group: int = 0,
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        activation: str | Any | None = None,
        per_expert_scale: torch.Tensor | None = None,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        """CUDA-Graph-Safe Reverse MoE forward (`vllm 0.34.0` + standalone signature)."""
        return _moe_apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
            router_logits=router_logits,
            top_k=top_k,
            renormalize=renormalize,
            router=router,
            scoring_func=scoring_func,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            input_ids=input_ids,
            activation=activation,
            per_expert_scale=per_expert_scale,
            **extra_kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        activation: str | Any | None = None,
        per_expert_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standalone PyTorch forward entry point using the loaded Reverse MoE state."""
        if self._default_layer is None:
            raise RuntimeError(
                "Call load_from_bf16_weights(...) or process_weights_after_loading(layer) first"
            )
        return self.apply(
            self._default_layer,
            hidden_states,
            topk_weights,
            topk_ids,
            activation=activation,
            per_expert_scale=per_expert_scale,
        )


__all__ = [
    "DEFAULT_MOE_CHUNK_SIZE",
    "BitLoomFusedMoEMethod",
    "ReverseMoEPartition",
    "RouteSplitResult",
]
