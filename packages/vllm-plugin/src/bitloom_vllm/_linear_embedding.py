"""Lossless `bitmap_bf16` embedding & `lm_head` method for BitLoom."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
    FormatPrimitive,
    LayerFormatSpec,
)
from bitloom_kernels.bitmap_bf16_cuda import BitmapBf16GpuWeight, pack_bitmap_bf16_for_gpu
from bitloom_kernels.ops import bitmap_bf16_embedding

from bitloom_vllm._linear_packing import _remove_raw_weight, _set_layer_buffer
from bitloom_vllm.compat.vllm_v1 import set_weight_attrs
from bitloom_vllm.linear import BitLoomLinearMethod

if TYPE_CHECKING:
    import torch

    from bitloom_vllm.config import BitLoomQuantConfig

logger = logging.getLogger("bitloom_vllm.linear")
_VALID_K_GROUPS = VALID_K_GROUPS


def _linear_facade(name: str) -> Any:
    return getattr(sys.modules["bitloom_vllm.linear"], name)


_BITMAP_PARAM_SUFFIXES: tuple[str, ...] = (
    TENSOR_SUFFIX_SIGN_MANT,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_BLOCK_OFFSETS,
)


@dataclass
class _OfflineBitmapStaging:
    """Order-independent staging state for pre-packed `bitmap_bf16` weights."""

    out_features: int
    in_features: int
    k_group: int
    start_idx: int = 0
    shard_size: int = 0
    output_size_total: int = 0
    org_vocab_size: int | None = None
    layout: str | None = None
    tensors: dict[str, Any] = field(default_factory=dict)


def _resolve_offline_bitmap_vocab_slice(
    staging: _OfflineBitmapStaging,
    total_rows: int,
) -> tuple[str, int, int]:
    """Classify offline `bitmap_bf16` vocab tensor layout and compute `(layout, s0, s_cnt)`."""
    if staging.out_features < 0 or staging.start_idx < 0 or staging.shard_size < 0:
        raise ValueError(
            f"Invalid offline bitmap vocab staging bounds: out_features={staging.out_features}, "
            f"start_idx={staging.start_idx}, shard_size={staging.shard_size}"
        )
    if staging.shard_size > staging.out_features:
        raise ValueError(
            f"Offline bitmap vocab shard_size ({staging.shard_size}) exceeds "
            f"out_features ({staging.out_features})"
        )
    if total_rows < 0:
        raise ValueError(f"Invalid offline bitmap vocab total_rows={total_rows}")

    min_global_rows = staging.start_idx + staging.shard_size
    explicit_layout = staging.layout
    if explicit_layout is not None:
        if explicit_layout == "local_unpadded":
            if total_rows != staging.shard_size:
                raise ValueError(
                    f"Offline bitmap_bf16 layout='local_unpadded' expects {staging.shard_size} "
                    f"rows, got {total_rows}"
                )
            return "local_unpadded", 0, staging.shard_size
        if explicit_layout == "local_padded":
            if total_rows != staging.out_features:
                raise ValueError(
                    f"Offline bitmap_bf16 layout='local_padded' expects {staging.out_features} "
                    f"rows, got {total_rows}"
                )
            return "local_padded", 0, staging.out_features
        if explicit_layout == "global":
            if total_rows < min_global_rows:
                raise ValueError(
                    f"Offline bitmap_bf16 layout='global' row count {total_rows} < "
                    f"start_idx + shard_size ({min_global_rows})"
                )
            return "global", staging.start_idx, staging.shard_size
        raise ValueError(
            f"Unsupported offline bitmap_bf16 vocab layout {explicit_layout!r}; "
            f"expected 'global', 'local_unpadded', or 'local_padded'"
        )

    # 1. Pre-sharded unpadded tensor (for start_idx > 0, global requires >= start_idx + shard_size)
    if total_rows == staging.shard_size:
        return "local_unpadded", 0, staging.shard_size

    # 2. Pre-sharded already-padded tensor (`total_rows == out_features` and `< out_features` shard)
    if total_rows == staging.out_features:
        if total_rows < min_global_rows:
            return "local_padded", 0, staging.out_features
        if staging.org_vocab_size is not None:
            org_v = int(staging.org_vocab_size)
            if total_rows == org_v and staging.output_size_total > staging.out_features:
                return "global", staging.start_idx, staging.shard_size
            if total_rows < org_v:
                return "local_padded", 0, staging.out_features
        if staging.start_idx == 0 and (
            staging.output_size_total <= 0 or staging.output_size_total <= staging.out_features
        ):
            return "local_padded", 0, staging.out_features
        raise ValueError(
            f"Ambiguous offline bitmap_bf16 vocab tensor with total_rows={total_rows} == "
            f"out_features ({staging.out_features}) >= start_idx + shard_size ({min_global_rows}) "
            f"on multi-rank TP shard (start_idx={staging.start_idx}, "
            f"output_size_total={staging.output_size_total}); specify org_vocab_size or layout"
        )

    # 3. Full global vocab tensor
    if total_rows < min_global_rows:
        raise ValueError(
            f"Offline bitmap_bf16 vocab row count {total_rows} is invalid for TP shard "
            f"[{staging.start_idx}:{min_global_rows}] (shard_size={staging.shard_size}, "
            f"out_features={staging.out_features})"
        )
    if staging.org_vocab_size is not None and total_rows < int(staging.org_vocab_size):
        raise ValueError(
            f"Offline bitmap_bf16 global vocab row count {total_rows} < "
            f"org_vocab_size ({int(staging.org_vocab_size)})"
        )
    return "global", staging.start_idx, staging.shard_size


def _slice_and_pad_offline_bitmap_vocab(
    staging: _OfflineBitmapStaging,
    target_device: Any,
) -> BitmapBf16GpuWeight:
    """Slice TP vocab shard `[start_idx : start_idx + shard_size]` and pad to `out_features`."""
    import torch

    missing = [s for s in _BITMAP_PARAM_SUFFIXES if s not in staging.tensors]
    if missing:
        raise RuntimeError(f"Incomplete offline bitmap_bf16 tensors; missing {missing}")

    sm_all = staging.tensors[TENSOR_SUFFIX_SIGN_MANT]
    bm_all = staging.tensors[TENSOR_SUFFIX_EXP_BITMAP]
    ed_all = staging.tensors[TENSOR_SUFFIX_EXP_DICT]
    ee_all = staging.tensors[TENSOR_SUFFIX_ESCAPE_EXPS]
    bo_all = staging.tensors[TENSOR_SUFFIX_BLOCK_OFFSETS]

    if sm_all.ndim != 3:
        raise ValueError(f"sign_mant must be 3D [N, kb, k_group], got shape {tuple(sm_all.shape)}")
    if bm_all.ndim != 3:
        raise ValueError(f"exp_bitmap must be 3D [N, kb, words], got shape {tuple(bm_all.shape)}")
    if ed_all.ndim not in (1, 2):
        raise ValueError(f"exp_dict must be 1D [3] or 2D [N, 3], got shape {tuple(ed_all.shape)}")
    if ee_all.ndim != 1:
        raise ValueError(f"escape_exps must be 1D [E], got shape {tuple(ee_all.shape)}")
    if bo_all.ndim != 1:
        raise ValueError(
            f"block_escape_offsets must be 1D [N * kb + 1], got shape {tuple(bo_all.shape)}"
        )

    num_kb = int(sm_all.shape[1])
    k_group = int(sm_all.shape[2])
    if k_group not in _VALID_K_GROUPS:
        raise ValueError(f"k_group must be one of {_VALID_K_GROUPS}, got {k_group}")
    total_rows = int(sm_all.shape[0])
    bm_u32_words = k_group // 16

    expected_bo_len = (total_rows * num_kb + 1) if (total_rows > 0 and num_kb > 0) else 1
    if int(bo_all.numel()) != expected_bo_len:
        raise ValueError(
            f"Offline bitmap_bf16 block_escape_offsets length {int(bo_all.numel())} != "
            f"N * kb + 1 ({expected_bo_len})"
        )

    _, s0, s_cnt = _resolve_offline_bitmap_vocab_slice(staging, total_rows)

    sm_sub = sm_all[s0 : s0 + s_cnt].to(device=target_device, dtype=torch.uint8)
    if bm_all.dtype in (torch.uint32, torch.int32):
        if tuple(bm_all.shape) != (total_rows, num_kb, bm_u32_words):
            raise ValueError(
                f"uint32 exp_bitmap shape {tuple(bm_all.shape)} != "
                f"({total_rows}, {num_kb}, {bm_u32_words})"
            )
        bm_sub = (
            bm_all[s0 : s0 + s_cnt]
            .contiguous()
            .view(torch.uint32)
            .to(device=target_device)
            .contiguous()
        )
    elif bm_all.dtype in (torch.uint16, torch.int16):
        bm_u16_words = k_group // 8
        if tuple(bm_all.shape) != (total_rows, num_kb, bm_u16_words):
            raise ValueError(
                f"uint16 exp_bitmap shape {tuple(bm_all.shape)} != "
                f"({total_rows}, {num_kb}, {bm_u16_words})"
            )
        # Bit-repack pairs of 16-bit words (8 x 2-bit codes/word) into 32-bit words (16 codes/word)
        # without numeric widening that would zero-extend upper 16 bits and halve packing density.
        bm_sub = bm_all[s0 : s0 + s_cnt].to(device=target_device).contiguous().view(torch.uint32)
    else:
        raise ValueError(
            f"Unsupported offline bitmap_bf16 exp_bitmap dtype {bm_all.dtype}; "
            f"expected uint32 or uint16"
        )

    if ed_all.ndim == 2:
        if tuple(ed_all.shape) != (total_rows, 3):
            raise ValueError(f"2D exp_dict shape {tuple(ed_all.shape)} != ({total_rows}, 3)")
        ed_sub = ed_all[s0 : s0 + s_cnt].to(device=target_device, dtype=torch.uint8)
    else:
        if int(ed_all.shape[0]) != 3:
            raise ValueError(f"1D exp_dict must have shape (3,), got {tuple(ed_all.shape)}")
        ed_sub = ed_all.to(device=target_device, dtype=torch.uint8)

    blk0 = s0 * num_kb
    blk1 = (s0 + s_cnt) * num_kb
    if int(bo_all[0].item()) != 0:
        raise ValueError(
            f"Offline bitmap_bf16 block_escape_offsets[0] must be 0, got {int(bo_all[0].item())}"
        )
    bo_i64 = bo_all[blk0 : blk1 + 1].to(dtype=torch.int64)
    if int(bo_i64.numel()) > 1:
        diffs = bo_i64[1:] - bo_i64[:-1]
        min_step = int(diffs.min().item())
        max_step = int(diffs.max().item())
        if min_step < 0 or max_step > k_group:
            raise ValueError(
                f"Corrupt offline bitmap_bf16 block_escape_offsets step range "
                f"[{min_step}, {max_step}]; expected 0 <= bo[i+1] - bo[i] <= {k_group}"
            )
    e0 = int(bo_i64[0].item())
    e1 = int(bo_i64[-1].item())
    if e0 < 0 or e1 < e0 or e1 > int(ee_all.numel()):
        raise ValueError(
            f"Corrupt offline bitmap_bf16 block_escape_offsets range [{e0}:{e1}] "
            f"for escape_exps of length {int(ee_all.numel())}"
        )
    bo_sub = (bo_i64 - e0).to(device=target_device, dtype=torch.uint32)
    ee_sub = ee_all[e0:e1].to(device=target_device, dtype=torch.uint8).contiguous()

    pad_rows = staging.out_features - s_cnt
    if pad_rows > 0:
        sm_pad = torch.zeros((pad_rows, num_kb, k_group), dtype=torch.uint8, device=target_device)
        bm_pad = torch.zeros(
            (pad_rows, num_kb, bm_u32_words), dtype=torch.uint32, device=target_device
        )
        sm_sub = torch.cat([sm_sub, sm_pad], dim=0)
        bm_sub = torch.cat([bm_sub, bm_pad], dim=0)
        if ed_sub.ndim == 1:
            ed_sub = ed_sub.unsqueeze(0).expand(s_cnt, 3).contiguous()
        pad_ed = (
            torch.tensor([[0, 1, 2]], dtype=torch.uint8, device=target_device)
            .expand(pad_rows, 3)
            .contiguous()
        )
        ed_sub = torch.cat([ed_sub, pad_ed], dim=0)
        bo_tail = bo_sub[-1:].expand(pad_rows * num_kb)
        bo_sub = torch.cat([bo_sub, bo_tail], dim=0)

    return BitmapBf16GpuWeight(
        sign_mant=sm_sub.contiguous(),
        exp_bitmap=bm_sub.contiguous(),
        exp_dict=ed_sub.contiguous(),
        escape_exps=ee_sub,
        block_escape_offsets=bo_sub.contiguous(),
        out_features=staging.out_features,
        in_features=staging.in_features,
        k_group=k_group,
    )


def _cleanup_offline_bitmap_parameters(layer: Any) -> None:
    import torch  # noqa: PLC0415

    params = getattr(layer, "_parameters", None)
    for suffix in _BITMAP_PARAM_SUFFIXES:
        param = None
        if isinstance(params, dict) and suffix in params:
            param = params.pop(suffix)
        elif hasattr(layer, suffix):
            param = getattr(layer, suffix, None)
            try:
                delattr(layer, suffix)
            except AttributeError:
                setattr(layer, suffix, None)
        if param is not None:
            if hasattr(param, "weight_loader"):
                try:
                    delattr(param, "weight_loader")
                except AttributeError:
                    param.weight_loader = None
            if isinstance(param, torch.nn.Parameter):
                param.data = torch.empty((0,), dtype=param.dtype)
    staging = getattr(layer, "_bitloom_bitmap_staging", None)
    if staging is not None:
        staging.tensors.clear()
        delattr(layer, "_bitloom_bitmap_staging")


class BitLoomEmbeddingMethod(BitLoomLinearMethod):
    """Lossless 0-ULP `bitmap_bf16` method for `ParallelLMHead` & `VocabParallelEmbedding`.

    - Logits projection (`apply`): executes `torch.ops.bitloom.bitmap_bf16_gemm` (0-ULP, ~1.3x
      decode speedup on 262k vocab, ~32% VRAM reduction).
    - Embedding lookup (`embedding`): 100% CUDA-Graph-Safe vectorized 0-ULP row gather with
      zero host-device sync.
    - Tied embeddings (`tie_weights`): shares a single `bitmap_bf16` buffer set across both
      `embed_tokens` and `lm_head` and releases the raw BF16 weight tensor (unless
      `VLLM_BITLOOM_KEEP_BF16_EMBED=1` is set).
    """

    def __init__(
        self,
        quant_config: BitLoomQuantConfig | None,
        layer_spec: LayerFormatSpec | None = None,
        *,
        prefix: str = "",
        online_packing: bool = True,
        k_group: int = 256,
    ) -> None:
        eff_spec = layer_spec or LayerFormatSpec(
            primitive=FormatPrimitive.BITMAP_BF16_FP8,
            logical_bits=16,
            k_group=k_group,
            sinq_absorbed=False,
            use_hadamard=False,
        )
        if eff_spec.primitive is not FormatPrimitive.BITMAP_BF16_FP8 or eff_spec.logical_bits != 16:
            raise ValueError(
                "BitLoomEmbeddingMethod strictly enforces 0-ULP lossless bitmap_bf16 "
                f"(logical_bits=16); got {eff_spec!r}"
            )
        super().__init__(
            quant_config,
            eff_spec,
            prefix=prefix,
            online_packing=online_packing,
            use_sinq=False,
            k_group=k_group,
        )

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
        in_features = int(input_size_per_partition)

        layer.bitloom_spec = self.layer_spec
        layer.bitloom_prefix = self.prefix
        layer.bitloom_in_features = in_features
        layer.bitloom_out_features = out_features
        layer.bitloom_k_group = self.k_group
        layer.bitloom_logical_bits = 16
        layer.bitloom_execution_mode = "uninitialized"
        layer.bitloom_fallback_reason = None
        layer.bitloom_pack_stats = None

        shard_indices = getattr(layer, "shard_indices", None)
        if shard_indices is not None:
            start_idx = int(shard_indices.org_vocab_start_index)
            shard_size = int(shard_indices.org_vocab_end_index) - start_idx
        else:
            start_idx = 0
            shard_size = out_features

        orig_weight_loader = extra_weight_attrs.get("weight_loader")
        filtered_extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}

        if self.online_packing:
            init_weight = torch.empty((out_features, in_features), dtype=params_dtype)
        else:
            # Zero upfront BF16 allocation for offline checkpoints; materializes on the fly
            # only if the checkpoint stores raw `.weight` instead of pre-packed `sign_mant/...`.
            init_weight = torch.empty((0,), dtype=params_dtype)

        weight = torch.nn.Parameter(init_weight, requires_grad=False)

        def _lazy_raw_weight_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> Any:
            if param.data.ndim != 2 or param.data.shape != (out_features, in_features):
                param.data = torch.empty(
                    (out_features, in_features),
                    dtype=params_dtype,
                    device=param.data.device,
                )
            if callable(orig_weight_loader):
                return orig_weight_loader(param, loaded_weight)
            param.data.copy_(loaded_weight)
            return None

        set_weight_attrs(
            weight,
            {
                "input_dim": 1,
                "output_dim": 0,
                **filtered_extra,
                "weight_loader": _lazy_raw_weight_loader,
            },
        )
        if hasattr(layer, "register_parameter"):
            layer.register_parameter("weight", weight)
        else:
            layer.weight = weight

        org_vocab_raw = getattr(layer, "org_vocab_size", None)
        staging = _OfflineBitmapStaging(
            out_features=out_features,
            in_features=in_features,
            k_group=self.k_group,
            start_idx=start_idx,
            shard_size=shard_size,
            output_size_total=int(output_size),
            org_vocab_size=int(org_vocab_raw) if org_vocab_raw is not None else None,
        )
        layer._bitloom_bitmap_staging = staging

        def _dtype_for_bitmap_suffix(suf: str) -> torch.dtype:
            if suf in (TENSOR_SUFFIX_EXP_BITMAP, TENSOR_SUFFIX_BLOCK_OFFSETS):
                return torch.uint32
            return torch.uint8

        def _make_bitmap_loader(suf: str) -> Any:
            def _bm_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
                del param
                staging.tensors[suf] = loaded_weight

            return _bm_loader

        for suf in _BITMAP_PARAM_SUFFIXES:
            p = torch.nn.Parameter(
                torch.empty((0,), dtype=_dtype_for_bitmap_suffix(suf)),
                requires_grad=False,
            )
            set_weight_attrs(p, {**filtered_extra, "weight_loader": _make_bitmap_loader(suf)})
            if hasattr(layer, "register_parameter"):
                layer.register_parameter(suf, p)
            else:
                setattr(layer, suf, p)

    def tie_weights(self, layer: Any, embed_tokens: Any) -> Any:
        """Share tied `embed_tokens` storage and propagate 0-ULP `bitmap_bf16` compression."""
        if hasattr(embed_tokens, "weight") and getattr(embed_tokens, "weight", None) is not None:
            layer.weight = embed_tokens.weight
        # Store inside a 1-tuple in `__dict__` so `nn.Module.__setattr__` does not register
        # `embed_tokens` as a duplicate child submodule of `ParallelLMHead`.
        layer.__dict__["_bitloom_tied_embed"] = (embed_tokens,)

        keep_bf16_embed = os.environ.get("VLLM_BITLOOM_KEEP_BF16_EMBED", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if not keep_bf16_embed and not isinstance(
            getattr(embed_tokens, "quant_method", None), BitLoomEmbeddingMethod
        ):
            embed_tokens.quant_method = BitLoomEmbeddingMethod(
                self.quant_config,
                self.layer_spec,
                prefix=getattr(embed_tokens, "prefix", f"{self.prefix}.tied_embed"),
                online_packing=self.online_packing,
                k_group=self.k_group,
            )
            if hasattr(embed_tokens, "use_fused_embedding"):
                embed_tokens.use_fused_embedding = False
            embed_tokens.bitloom_in_features = int(
                getattr(
                    embed_tokens,
                    "input_size_per_partition",
                    getattr(
                        embed_tokens, "embedding_dim", getattr(layer, "bitloom_in_features", 0)
                    ),
                )
            )
            embed_tokens.bitloom_out_features = int(
                getattr(
                    embed_tokens,
                    "output_size_per_partition",
                    getattr(layer, "bitloom_out_features", 0),
                )
            )
            embed_tokens.bitloom_k_group = self.k_group
        return layer

    def _alias_bitmap_from_source(self, dst_layer: Any, src_layer: Any) -> None:
        for buf_name in (
            "bitloom_sign_mant",
            "bitloom_exp_bitmap",
            "bitloom_exp_dict",
            "bitloom_escape_exps",
            "bitloom_block_escape_offsets",
        ):
            _set_layer_buffer(dst_layer, buf_name, getattr(src_layer, buf_name))
        for aux_name in ("_bitloom_bm_shifts16", "_bitloom_bm_shifts8", "_bitloom_bm_kb_offs"):
            if aux_name in src_layer.__dict__:
                dst_layer.__dict__[aux_name] = src_layer.__dict__[aux_name]
        sm = src_layer.bitloom_sign_mant
        if sm.is_cuda:
            _linear_facade("_ensure_bitmap_ops_registered")()
        dst_layer.bitloom_spec = self.layer_spec
        dst_layer.bitloom_in_features = getattr(src_layer, "bitloom_in_features", int(sm.shape[1]))
        dst_layer.bitloom_out_features = int(sm.shape[0])
        dst_layer.bitloom_k_group = getattr(src_layer, "bitloom_k_group", int(sm.shape[2]))
        dst_layer.bitloom_logical_bits = 16
        dst_layer.bitloom_execution_mode = "bitmap_bf16_fused"
        dst_layer.bitloom_fallback_reason = None
        dst_layer.bitloom_pack_stats = getattr(src_layer, "bitloom_pack_stats", None)

    def process_weights_after_loading(self, layer: Any) -> None:
        import torch

        if (
            getattr(layer, "bitloom_sign_mant", None) is not None
            and getattr(layer, "bitloom_execution_mode", None) == "bitmap_bf16_fused"
        ):
            _cleanup_offline_bitmap_parameters(layer)
            _remove_raw_weight(layer)
            return

        # 1. Check if tied `embed_tokens` was already packed into `bitmap_bf16`
        tied_ref = layer.__dict__.get("_bitloom_tied_embed")
        tied_embed = tied_ref[0] if isinstance(tied_ref, tuple) and tied_ref else None
        if tied_embed is not None and getattr(tied_embed, "bitloom_sign_mant", None) is not None:
            self._alias_bitmap_from_source(layer, tied_embed)
            _cleanup_offline_bitmap_parameters(layer)
            _remove_raw_weight(layer)
            return

        # 2. Check offline pre-packed `bitmap_bf16` tensors (on `layer` or on `tied_embed`)
        staging: _OfflineBitmapStaging | None = getattr(layer, "_bitloom_bitmap_staging", None)
        if (staging is None or not staging.tensors) and tied_embed is not None:
            tied_staging = getattr(tied_embed, "_bitloom_bitmap_staging", None)
            if tied_staging is not None and tied_staging.tensors:
                staging = tied_staging

        if staging is not None and staging.tensors:
            ref_param = getattr(layer, "weight", None)
            dev = (
                ref_param.device
                if (ref_param is not None and ref_param.device.type != "meta")
                else next(iter(staging.tensors.values())).device
            )
            packed = _slice_and_pad_offline_bitmap_vocab(staging, dev)
            self._attach_packed_bitmap_weight(layer, packed)
            _cleanup_offline_bitmap_parameters(layer)
            _remove_raw_weight(layer)
            if tied_embed is not None and isinstance(
                getattr(tied_embed, "quant_method", None), BitLoomEmbeddingMethod
            ):
                self._alias_bitmap_from_source(tied_embed, layer)
                _cleanup_offline_bitmap_parameters(tied_embed)
                _remove_raw_weight(tied_embed)
            return

        # 3. Pack from raw BF16 `weight` (on `layer` or on `tied_embed`)
        raw_weight = getattr(layer, "weight", None)
        if (raw_weight is None or raw_weight.numel() == 0) and tied_embed is not None:
            raw_weight = getattr(tied_embed, "weight", None)

        if raw_weight is None or raw_weight.numel() == 0:
            raise RuntimeError(
                f"Embedding/LMHead {self.prefix!r} has neither pre-packed bitmap_bf16 tensors "
                f"nor a populated raw weight tensor"
            )

        with torch.no_grad():
            packed = pack_bitmap_bf16_for_gpu(
                raw_weight.data,
                k_group=self.k_group,
                per_row_dict=True,
            )
        self._attach_packed_bitmap_weight(layer, packed)
        _cleanup_offline_bitmap_parameters(layer)
        _remove_raw_weight(layer)
        if tied_embed is not None and isinstance(
            getattr(tied_embed, "quant_method", None), BitLoomEmbeddingMethod
        ):
            self._alias_bitmap_from_source(tied_embed, layer)
            _cleanup_offline_bitmap_parameters(tied_embed)
            _remove_raw_weight(tied_embed)

    def embedding(self, layer: Any, input_: torch.Tensor) -> torch.Tensor:
        """100% CUDA-Graph-Safe, zero-host-sync, 0-ULP `bitmap_bf16` row gather."""
        import torch

        sm = getattr(layer, "bitloom_sign_mant", None)
        if sm is None:
            weight = getattr(layer, "weight", None)
            if weight is None:
                raise RuntimeError(f"Embedding layer {self.prefix!r} has no weights")
            return torch.nn.functional.embedding(input_, weight)

        in_features = int(
            getattr(layer, "bitloom_in_features", int(sm.shape[1]) * int(sm.shape[2]))
        )
        out_dtype = (
            torch.float16
            if getattr(layer, "params_dtype", torch.bfloat16) == torch.float16
            else torch.bfloat16
        )
        if input_.numel() == 0 or in_features == 0:
            return torch.empty((*input_.shape, in_features), dtype=out_dtype, device=sm.device)

        bm = layer.bitloom_exp_bitmap
        ed = layer.bitloom_exp_dict
        ee = layer.bitloom_escape_exps
        bo = layer.bitloom_block_escape_offsets

        dev = sm.device
        num_kb = int(sm.shape[1])
        k_group = int(sm.shape[2])

        if sm.is_cuda and k_group in (128, 256) and bm.dtype in (torch.uint32, torch.uint16):
            _linear_facade("_ensure_bitmap_ops_registered")()
            out = bitmap_bf16_embedding(input_, sm, bm, ed, ee, bo, in_features)
            return out if out_dtype == torch.bfloat16 else out.to(out_dtype)

        capturing = bool(sm.is_cuda and torch.cuda.is_current_stream_capturing())
        flat_ids = input_.reshape(-1).to(device=dev, dtype=torch.long)
        num_tokens = int(flat_ids.shape[0])

        sm_rows = sm.index_select(0, flat_ids)
        if bm.dtype == torch.uint32:
            bm_i32 = bm.view(torch.int32).index_select(0, flat_ids)
            shifts = getattr(layer, "_bitloom_bm_shifts16", None)
            if shifts is None or shifts.device != dev:
                shifts = (torch.arange(16, dtype=torch.int32, device=dev) * 2).view(1, 1, 1, 16)
                if not capturing:
                    layer.__dict__["_bitloom_bm_shifts16"] = shifts
            codes = ((bm_i32.unsqueeze(-1) >> shifts) & 0x3).reshape(num_tokens, num_kb, k_group)
        else:
            bm_i32 = bm.view(torch.int16).index_select(0, flat_ids).to(torch.int32)
            shifts = getattr(layer, "_bitloom_bm_shifts8", None)
            if shifts is None or shifts.device != dev:
                shifts = (torch.arange(8, dtype=torch.int32, device=dev) * 2).view(1, 1, 1, 8)
                if not capturing:
                    layer.__dict__["_bitloom_bm_shifts8"] = shifts
            codes = ((bm_i32.unsqueeze(-1) >> shifts) & 0x3).reshape(num_tokens, num_kb, k_group)

        ed_rows = (
            ed.index_select(0, flat_ids) if ed.ndim == 2 else ed.unsqueeze(0).expand(num_tokens, 3)
        )
        dict_idx = codes.clamp(max=2).reshape(num_tokens, num_kb * k_group).to(torch.long)
        dict_exps = ed_rows.gather(1, dict_idx).reshape(num_tokens, num_kb, k_group)

        if ee.numel() == 0:
            exps = dict_exps
        else:
            is_esc = codes == 3
            kb_offs = getattr(layer, "_bitloom_bm_kb_offs", None)
            if kb_offs is None or kb_offs.device != dev or int(kb_offs.shape[1]) != num_kb:
                kb_offs = torch.arange(num_kb, dtype=torch.long, device=dev).unsqueeze(0)
                if not capturing:
                    layer.__dict__["_bitloom_bm_kb_offs"] = kb_offs
            blk_ids = (flat_ids.unsqueeze(1) * num_kb + kb_offs).reshape(-1)
            base_offs = (
                bo.view(torch.int32).index_select(0, blk_ids).to(torch.int64) & 0xFFFFFFFF
            ).reshape(num_tokens, num_kb, 1)
            intra_rank = is_esc.to(torch.int64).cumsum(dim=-1) - 1
            esc_idx = (base_offs + intra_rank).clamp(min=0, max=int(ee.numel()) - 1).reshape(-1)
            esc_vals = ee.index_select(0, esc_idx).reshape(num_tokens, num_kb, k_group)
            exps = torch.where(is_esc, esc_vals, dict_exps)

        sm_i32 = sm_rows.to(torch.int32)
        u16 = (((sm_i32 & 0x80) << 8) | (exps.to(torch.int32) << 7) | (sm_i32 & 0x7F)).to(
            torch.int16
        )
        bf16_rows = u16.view(torch.bfloat16).reshape(num_tokens, num_kb * k_group)
        if num_kb * k_group != in_features:
            bf16_rows = bf16_rows[:, :in_features].contiguous()
        out = bf16_rows.reshape(*input_.shape, in_features)
        return out if out_dtype == torch.bfloat16 else out.to(out_dtype)
