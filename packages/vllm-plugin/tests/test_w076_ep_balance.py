"""Pure-CPU & real-PyTorch unit tests for W076 `ep_balance` and `moe_weight_loader` EP mapping.

Covers all W076 acceptance gates on pure CPU (using real `torch` when installed, or a bit-exact
NumPy-backed `torch` shim in the zero-heavy-dep workspace gate):
1. `ep_balance.py` solver determinism, 30-layer x 128-expert millisecond solve speed, and
   `EP=2` / `EP=4` strict per-rank capacity (`E // ep_size`).
2. Super Expert strict even dispersion (`m_s=2, ep_size=2 -> 1 per rank`, `m_s=4 -> 2 per rank`,
   `m_s=3 -> diff <= 1`).
3. Physical byte-cost balancing + 2-opt anti-co-occurrence clique splitting (driving same-rank
   co-occurrence strictly below random expectation `63/127 = 0.4961`).
4. Held-out routing trace P50/P95 straggler ratio reduction (`M=1 P=8`, `M=3 P=24`, `M=24 P=192`)
   on realistic Zipf + semantic co-occurrence + MTP=2 Gemma 4 (`E=128, top_k=8, m_s=2`) routes.
5. `ep_balance_plan.json` round-trip serialization, dot-bounded canonical layer-name matching
   (`layers.1` never colliding with `layers.10`..`layers.19`), and `ep_size` mismatch fallback.
6. Strict bijection validation & rejection of malformed/unbalanced/out-of-range/boolean maps.
7. `moe_weight_loader.py` & `BitLoomFusedMoEMethod` offline loading integration: 100% legacy
   backward compatibility, precedence over pre-populated `layer._expert_map`, exact non-contiguous
   `backbone_slot_map` / `super_slot_map` & weight-slice parity (`esc8` & `esc6` + `TP=2, EP=2`)
   with zero checkpoint repacking.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.schema import (  # noqa: E402
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ROW_SCALE,
    BitLoomConfig,
    FormatPrimitive,
    LayerFormatSpec,
    SuperExpertPolicy,
)
from bitloom_kernels.escape_int6 import (  # noqa: E402
    _pack_codes_6bit_torch,
    _unpack_codes_6bit_torch,
)
from bitloom_vllm.config import BitLoomQuantConfig  # noqa: E402
from bitloom_vllm.ep_balance import (  # noqa: E402
    EP_BALANCE_PLAN_FILENAME,
    EPBalancePlan,
    LayerRoutingStatsInput,
    balance_layer_experts,
    balance_model_experts,
    canonical_moe_layer_key,
    collect_routing_stats,
    default_sequential_expert_to_rank,
    evaluate_partition_skew,
    match_layer_entry,
    owned_experts_for_rank,
    random_balanced_expert_to_rank,
    simulate_clustered_zipf_moe_routes,
    steps_to_expert_counts,
    validate_expert_to_rank_map,
)
from bitloom_vllm.moe import BitLoomFusedMoEMethod  # noqa: E402
from bitloom_vllm.moe_weight_loader import (  # noqa: E402
    feed_offline_moe_weights,
    finalize_offline_moe_weights,
    register_offline_moe_parameters,
)

_HAS_REAL_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed PyTorch shim for pure-CPU workspace gate
# ---------------------------------------------------------------------------


def _contig(arr: Any, dtype: Any = None) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    return a if a.ndim == 0 else np.ascontiguousarray(a)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded).astype(np.uint16)
    return _contig(rounded, np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return _contig(u32.view(np.float32), np.float32)


def _build_fake_torch() -> types.ModuleType:
    class _DType:
        def __init__(
            self,
            name: str,
            np_dtype: Any,
            itemsize: int,
            *,
            is_float: bool = False,
            is_bf16: bool = False,
        ) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize
            self.is_float = is_float
            self.is_bf16 = is_bf16

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    bool_dt = _DType("bool", np.bool_, 1)
    uint8 = _DType("uint8", np.uint8, 1)
    int8 = _DType("int8", np.int8, 1)
    uint16 = _DType("uint16", np.uint16, 2)
    int16 = _DType("int16", np.int16, 2)
    uint32 = _DType("uint32", np.uint32, 4)
    int32 = _DType("int32", np.int32, 4)
    int64 = _DType("int64", np.int64, 8)
    float16 = _DType("float16", np.float16, 2, is_float=True)
    bfloat16 = _DType("bfloat16", np.uint16, 2, is_float=True, is_bf16=True)
    float32 = _DType("float32", np.float32, 4, is_float=True)

    class _Device:
        def __init__(self, spec: Any = "cpu") -> None:
            if isinstance(spec, _Device):
                self.type = spec.type
                self.index = spec.index
            else:
                s = str(spec)
                if ":" in s:
                    t, idx_s = s.split(":", 1)
                    self.type, self.index = t, int(idx_s)
                else:
                    self.type, self.index = s, None

        def __eq__(self, other: object) -> bool:
            if isinstance(other, str):
                other = _Device(other)
            return isinstance(other, _Device) and self.type == other.type

    def _to_logical(t: Any) -> np.ndarray:
        if isinstance(t, _Tensor):
            return _bf16_u16_to_f32(t._arr) if t.dtype.is_bf16 else t._arr
        return np.asarray(t)

    def _infer_dt(a_dt: _DType, b_dt: _DType | None) -> _DType:
        if b_dt is None:
            return a_dt
        if a_dt is float32 or b_dt is float32:
            return float32
        if a_dt.is_bf16 or b_dt.is_bf16:
            return bfloat16 if (a_dt.is_bf16 and b_dt.is_bf16) else float32
        if a_dt is int64 or b_dt is int64:
            return int64
        if a_dt is int32 or b_dt is int32:
            return int32
        return a_dt

    def _wrap(arr: np.ndarray, dtype: _DType, device: Any) -> _Tensor:
        raw = _f32_to_bf16_u16(arr) if dtype.is_bf16 else _contig(arr, dtype.np_dtype)
        return _Tensor(raw, dtype, device, _direct=True)

    class _Tensor:
        def __init__(
            self,
            arr: np.ndarray,
            dtype: _DType,
            device: Any = "cpu",
            *,
            _direct: bool = False,
        ) -> None:
            if _direct:
                self._arr = _contig(arr)
            elif dtype.is_bf16:
                self._arr = _f32_to_bf16_u16(arr)
            else:
                self._arr = _contig(arr, dtype.np_dtype)
            self.dtype = dtype
            self.device = device if isinstance(device, _Device) else _Device(device)

        @property
        def data(self) -> _Tensor:
            return self

        @data.setter
        def data(self, other: _Tensor) -> None:
            self._arr = other._arr
            self.dtype = other.dtype
            self.device = other.device

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        def is_floating_point(self) -> bool:
            return self.dtype.is_float

        def contiguous(self) -> _Tensor:
            if self._arr.flags["C_CONTIGUOUS"]:
                return self
            return _Tensor(np.ascontiguousarray(self._arr), self.dtype, self.device, _direct=True)

        def clone(self) -> _Tensor:
            return _Tensor(self._arr.copy(), self.dtype, self.device, _direct=True)

        def detach(self) -> _Tensor:
            return self

        def cpu(self) -> _Tensor:
            return self.to(device="cpu")

        def tolist(self) -> Any:
            return _to_logical(self).tolist()

        def numpy(self) -> np.ndarray:
            return _to_logical(self)

        def numel(self) -> int:
            return int(self._arr.size)

        def item(self) -> Any:
            return _to_logical(self).item()

        def all(self) -> _Tensor:
            return _Tensor(
                np.asarray(bool(np.all(_to_logical(self))), dtype=np.bool_),
                bool_dt,
                self.device,
                _direct=True,
            )

        def any(self) -> _Tensor:
            return _Tensor(
                np.asarray(bool(np.any(_to_logical(self))), dtype=np.bool_),
                bool_dt,
                self.device,
                _direct=True,
            )

        def min(self) -> _Tensor:
            return _wrap(np.asarray(np.min(_to_logical(self))), self.dtype, self.device)

        def max(self) -> _Tensor:
            return _wrap(np.asarray(np.max(_to_logical(self))), self.dtype, self.device)

        def sum(self, dim: int | None = None, dtype: _DType | None = None) -> _Tensor:
            out_dt = dtype or (int64 if self.dtype is bool_dt else self.dtype)
            np_dt = np.float32 if out_dt.is_bf16 else out_dt.np_dtype
            return _wrap(
                np.asarray(np.sum(_to_logical(self), axis=dim, dtype=np_dt)),
                out_dt,
                self.device,
            )

        def cumsum(self, dim: int = 0) -> _Tensor:
            out_dt = int64 if self.dtype is bool_dt else self.dtype
            np_dt = np.float32 if out_dt.is_bf16 else out_dt.np_dtype
            return _wrap(np.cumsum(_to_logical(self), axis=dim, dtype=np_dt), out_dt, self.device)

        def clamp(self, min: Any = None, max: Any = None) -> _Tensor:
            return _wrap(np.clip(_to_logical(self), min, max), self.dtype, self.device)

        def unsqueeze(self, dim: int) -> _Tensor:
            return _Tensor(
                np.expand_dims(self._arr, axis=dim), self.dtype, self.device, _direct=True
            )

        def expand(self, *sizes: int) -> _Tensor:
            target = sizes[0] if len(sizes) == 1 and isinstance(sizes[0], tuple) else sizes
            return _Tensor(
                np.ascontiguousarray(np.broadcast_to(self._arr, target)),
                self.dtype,
                self.device,
                _direct=True,
            )

        def copy_(self, src: _Tensor) -> _Tensor:
            conv = src.to(dtype=self.dtype, device=self.device)
            self._arr[...] = conv._arr
            return self

        def reshape(self, *shape: int) -> _Tensor:
            target = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
            return _Tensor(
                np.ascontiguousarray(self._arr.reshape(target)),
                self.dtype,
                self.device,
                _direct=True,
            )

        def view(self, *args: Any) -> _Tensor:
            if len(args) == 1 and isinstance(args[0], _DType):
                target_dt = args[0]
                if target_dt is self.dtype:
                    return self
                raw = np.ascontiguousarray(self._arr)
                return _Tensor(raw.view(target_dt.np_dtype), target_dt, self.device, _direct=True)
            return self.reshape(*args)

        def to(self, *args: Any, **kwargs: Any) -> _Tensor:
            target_dev = kwargs.get("device", self.device)
            target_dt = kwargs.get("dtype", self.dtype)
            for a in args:
                if isinstance(a, _DType):
                    target_dt = a
                elif a is not None:
                    target_dev = a
            eff_dev = target_dev if isinstance(target_dev, _Device) else _Device(target_dev)
            if target_dt is self.dtype:
                return (
                    self
                    if eff_dev == self.device
                    else _Tensor(self._arr.copy(), self.dtype, eff_dev, _direct=True)
                )
            return _wrap(_to_logical(self), target_dt, eff_dev)

        def index_select(self, dim: int, index: _Tensor) -> _Tensor:
            taken = np.take(self._arr, index._arr.astype(np.int64), axis=dim)
            return _Tensor(np.ascontiguousarray(taken), self.dtype, self.device, _direct=True)

        def __len__(self) -> int:
            return int(self._arr.shape[0])

        def __getitem__(self, idx: Any) -> _Tensor:
            def _norm(x: Any) -> Any:
                if isinstance(x, _Tensor):
                    return x._arr
                if isinstance(x, tuple):
                    return tuple(_norm(i) for i in x)
                return x

            sub = self._arr[_norm(idx)]
            return _Tensor(_contig(sub, self._arr.dtype), self.dtype, self.device, _direct=True)

        def __setitem__(self, idx: Any, val: Any) -> None:
            def _norm(x: Any) -> Any:
                if isinstance(x, _Tensor):
                    return x._arr
                if isinstance(x, tuple):
                    return tuple(_norm(i) for i in x)
                return x

            if isinstance(val, _Tensor):
                v_conv = val.to(dtype=self.dtype)
                self._arr[_norm(idx)] = v_conv._arr.item() if v_conv._arr.ndim == 0 else v_conv._arr
            elif self.dtype.is_bf16:
                bf = _f32_to_bf16_u16(np.asarray(val, dtype=np.float32))
                self._arr[_norm(idx)] = bf.item() if bf.ndim == 0 else bf
            else:
                self._arr[_norm(idx)] = val

        def _binop(self, other: Any, op: Any, *, is_cmp: bool = False) -> _Tensor:
            other_dt = other.dtype if isinstance(other, _Tensor) else None
            res = op(_to_logical(self), _to_logical(other))
            if is_cmp:
                return _Tensor(
                    np.ascontiguousarray(res, dtype=np.bool_), bool_dt, self.device, _direct=True
                )
            return _wrap(np.asarray(res), _infer_dt(self.dtype, other_dt), self.device)

        def __add__(self, other: Any) -> _Tensor:
            return self._binop(other, np.add)

        def __sub__(self, other: Any) -> _Tensor:
            return self._binop(other, np.subtract)

        def __mul__(self, other: Any) -> _Tensor:
            return self._binop(other, np.multiply)

        def __lshift__(self, other: Any) -> _Tensor:
            return self._binop(other, np.left_shift)

        def __rshift__(self, other: Any) -> _Tensor:
            return self._binop(other, np.right_shift)

        def __and__(self, other: Any) -> _Tensor:
            return self._binop(other, np.bitwise_and)

        def __or__(self, other: Any) -> _Tensor:
            return self._binop(other, np.bitwise_or)

        def __lt__(self, other: Any) -> _Tensor:
            return self._binop(other, np.less, is_cmp=True)

        def __le__(self, other: Any) -> _Tensor:
            return self._binop(other, np.less_equal, is_cmp=True)

        def __gt__(self, other: Any) -> _Tensor:
            return self._binop(other, np.greater, is_cmp=True)

        def __ge__(self, other: Any) -> _Tensor:
            return self._binop(other, np.greater_equal, is_cmp=True)

        def __eq__(self, other: object) -> _Tensor:  # type: ignore[override]
            return self._binop(other, np.equal, is_cmp=True)

        def __ne__(self, other: object) -> _Tensor:  # type: ignore[override]
            return self._binop(other, np.not_equal, is_cmp=True)

    class _Parameter(_Tensor):
        def __init__(self, data: _Tensor, requires_grad: bool = False) -> None:
            super().__init__(data._arr.copy(), data.dtype, data.device, _direct=True)
            self.requires_grad = requires_grad

    class _Module:
        def __init__(self) -> None:
            self.__dict__["_parameters"] = {}
            self.__dict__["_buffers"] = {}
            self.__dict__["_modules"] = {}

        def __setattr__(self, name: str, value: Any) -> None:
            params = self.__dict__.get("_parameters")
            if isinstance(value, _Parameter) and isinstance(params, dict):
                params[name] = value
                return
            if isinstance(params, dict) and name in params and value is None:
                params[name] = None
                return
            object.__setattr__(self, name, value)

        def __getattr__(self, name: str) -> Any:
            for table in ("_parameters", "_buffers", "_modules"):
                d = self.__dict__.get(table)
                if isinstance(d, dict) and name in d:
                    return d[name]
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

        def __delattr__(self, name: str) -> None:
            for table in ("_parameters", "_buffers", "_modules"):
                d = self.__dict__.get(table)
                if isinstance(d, dict) and name in d:
                    del d[name]
                    return
            object.__delattr__(self, name)

        def register_parameter(self, name: str, param: _Parameter | None) -> None:
            self._parameters[name] = param

        def register_buffer(
            self, name: str, tensor: _Tensor | None, persistent: bool = True
        ) -> None:
            del persistent
            self._buffers[name] = tensor

        def parameters(self) -> list[_Parameter]:
            return [v for v in self._parameters.values() if v is not None]

    fake = types.ModuleType("torch")
    fake.Tensor = _Tensor  # type: ignore[attr-defined]
    fake.bool = bool_dt  # type: ignore[attr-defined]
    fake.uint8 = uint8  # type: ignore[attr-defined]
    fake.int8 = int8  # type: ignore[attr-defined]
    fake.uint16 = uint16  # type: ignore[attr-defined]
    fake.int16 = int16  # type: ignore[attr-defined]
    fake.uint32 = uint32  # type: ignore[attr-defined]
    fake.int32 = int32  # type: ignore[attr-defined]
    fake.int64 = int64  # type: ignore[attr-defined]
    fake.long = int64  # type: ignore[attr-defined]
    fake.float16 = float16  # type: ignore[attr-defined]
    fake.bfloat16 = bfloat16  # type: ignore[attr-defined]
    fake.float32 = float32  # type: ignore[attr-defined]
    fake.device = _Device  # type: ignore[attr-defined]

    def _norm_shape(s: tuple[Any, ...]) -> tuple[int, ...]:
        return tuple(s[0]) if (len(s) == 1 and isinstance(s[0], (tuple, list))) else tuple(s)

    def _empty(*shape: Any, dtype: _DType = float32, device: Any = "cpu") -> _Tensor:
        return _Tensor(
            np.zeros(_norm_shape(shape), dtype=dtype.np_dtype), dtype, device, _direct=True
        )

    def _zeros(*shape: Any, dtype: _DType = float32, device: Any = "cpu") -> _Tensor:
        return _empty(*shape, dtype=dtype, device=device)

    def _full(
        shape: Any, fill_value: Any, *, dtype: _DType = int64, device: Any = "cpu"
    ) -> _Tensor:
        return _wrap(np.full(_norm_shape((shape,)), fill_value), dtype, device)

    def _tensor(data: Any, *, dtype: _DType | None = None, device: Any = "cpu") -> _Tensor:
        if isinstance(data, _Tensor):
            return data.to(dtype=dtype or data.dtype, device=device).clone()
        arr = np.asarray(data)
        if dtype is None:
            if np.issubdtype(arr.dtype, np.floating):
                dtype = float32
            elif arr.dtype == np.bool_:
                dtype = bool_dt
            else:
                dtype = int64
        return _wrap(arr, dtype, device)

    def _arange(n: int, *, dtype: _DType = int64, device: Any = "cpu") -> _Tensor:
        return _wrap(np.arange(n, dtype=np.int64), dtype, device)

    def _cat(tensors: list[_Tensor], dim: int = 0) -> _Tensor:
        first = tensors[0]
        arrs = [t.to(dtype=first.dtype)._arr for t in tensors]
        return _Tensor(
            np.ascontiguousarray(np.concatenate(arrs, axis=dim)),
            first.dtype,
            first.device,
            _direct=True,
        )

    def _stack(tensors: Sequence[_Tensor], dim: int = 0) -> _Tensor:
        first = tensors[0]
        arrs = [t.to(dtype=first.dtype)._arr for t in tensors]
        return _Tensor(
            np.ascontiguousarray(np.stack(arrs, axis=dim)),
            first.dtype,
            first.device,
            _direct=True,
        )

    def _where(cond: _Tensor, x: Any, y: Any) -> _Tensor:
        x_t = x if isinstance(x, _Tensor) else _tensor(x, device=cond.device)
        y_t = y if isinstance(y, _Tensor) else _tensor(y, dtype=x_t.dtype, device=cond.device)
        out_dt = _infer_dt(x_t.dtype, y_t.dtype)
        res = np.where(cond._arr.astype(np.bool_), _to_logical(x_t), _to_logical(y_t))
        return _wrap(res, out_dt, x_t.device)

    def _cumsum(inp: _Tensor, dim: int = 0, *, out: _Tensor | None = None) -> _Tensor:
        res = inp.cumsum(dim=dim)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _repeat_interleave(inp: _Tensor, repeats: _Tensor) -> _Tensor:
        rep = np.repeat(inp._arr, repeats._arr.astype(np.int64))
        return _Tensor(np.ascontiguousarray(rep), inp.dtype, inp.device, _direct=True)

    def _equal(a: _Tensor, b: _Tensor) -> bool:
        if a.dtype is not b.dtype or a.shape != b.shape:
            return False
        return bool(np.array_equal(_to_logical(a), _to_logical(b)))

    fake.empty = _empty  # type: ignore[attr-defined]
    fake.zeros = _zeros  # type: ignore[attr-defined]
    fake.full = _full  # type: ignore[attr-defined]
    fake.tensor = _tensor  # type: ignore[attr-defined]
    fake.as_tensor = _tensor  # type: ignore[attr-defined]
    fake.arange = _arange  # type: ignore[attr-defined]
    fake.cat = _cat  # type: ignore[attr-defined]
    fake.stack = _stack  # type: ignore[attr-defined]
    fake.where = _where  # type: ignore[attr-defined]
    fake.cumsum = _cumsum  # type: ignore[attr-defined]
    fake.repeat_interleave = _repeat_interleave  # type: ignore[attr-defined]
    fake.equal = _equal  # type: ignore[attr-defined]

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _Module  # type: ignore[attr-defined]
    nn_mod.Parameter = _Parameter  # type: ignore[attr-defined]
    fake.nn = nn_mod  # type: ignore[attr-defined]
    fake.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    return fake


def _get_torch_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    if _HAS_REAL_TORCH:
        import torch  # noqa: PLC0415

        return torch
    fake = _build_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(sys.modules, "torch.nn", fake.nn)
    return fake


def _make_synthetic_offline_moe_checkpoint_tensors(
    torch_mod: Any,
    *,
    prefix: str,
    num_experts: int,
    super_ids: tuple[int, ...],
    hidden_size: int,
    inter_size: int,
    k_group: int = 256,
    escape_value_bits: int = 8,
    seed: int = 123,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Create distinct per-expert packed Reverse MoE tensors + raw per-expert ground truth."""
    rng = np.random.default_rng(seed)
    super_set = set(super_ids)
    backbone_ids = [e for e in range(num_experts) if e not in super_set]
    e_b = len(backbone_ids)
    m_s = len(super_ids)
    words = k_group // 8
    kb_w13 = (hidden_size + k_group - 1) // k_group
    kb_w2 = (inter_size + k_group - 1) // k_group

    # Make every backbone expert's data uniquely identifiable by its global expert id.
    w13_mp = np.empty((e_b, 2 * inter_size, kb_w13, words), dtype=np.uint32)
    w2_mp = np.empty((e_b, hidden_size, kb_w2, words), dtype=np.uint32)
    w13_rs = np.empty((e_b, 2 * inter_size), dtype=np.float32)
    w2_rs = np.empty((e_b, hidden_size), dtype=np.float32)
    w13_is = np.empty((e_b, hidden_size), dtype=np.float32)
    w2_is = np.empty((e_b, inter_size), dtype=np.float32)

    w13_esc_chunks: list[np.ndarray] = []
    w2_esc_chunks: list[np.ndarray] = []
    w13_bo_counts: list[int] = []
    w2_bo_counts: list[int] = []

    raw_ref: dict[str, Any] = {"backbone_ids": backbone_ids, "super_ids": list(super_ids)}
    per_exp_w13_esc: dict[int, np.ndarray] = {}
    per_exp_w2_esc: dict[int, np.ndarray] = {}

    for b_slot, eid in enumerate(backbone_ids):
        w13_mp[b_slot] = rng.integers(
            0, 1 << 31, size=(2 * inter_size, kb_w13, words), dtype=np.uint32
        )
        w2_mp[b_slot] = rng.integers(0, 1 << 31, size=(hidden_size, kb_w2, words), dtype=np.uint32)
        w13_rs[b_slot] = (eid + 1) * 0.01 + np.arange(2 * inter_size, dtype=np.float32) * 1e-4
        w2_rs[b_slot] = (eid + 1) * 0.02 + np.arange(hidden_size, dtype=np.float32) * 1e-4
        w13_is[b_slot] = 1.0 + (eid + 1) * 0.03125
        w2_is[b_slot] = 0.5 + (eid + 1) * 0.03125

        cnt_13 = rng.integers(0, 4, size=(2 * inter_size * kb_w13,), dtype=np.int32)
        cnt_2 = rng.integers(0, 4, size=(hidden_size * kb_w2,), dtype=np.int32)
        w13_bo_counts.extend(cnt_13.tolist())
        w2_bo_counts.extend(cnt_2.tolist())
        tot_13 = int(cnt_13.sum())
        tot_2 = int(cnt_2.sum())

        if escape_value_bits == 6:
            e13 = rng.integers(1, 63, size=(tot_13,), dtype=np.uint8)
            e2 = rng.integers(1, 63, size=(tot_2,), dtype=np.uint8)
        else:
            e13 = rng.integers(-120, 120, size=(tot_13,), dtype=np.int8)
            e2 = rng.integers(-120, 120, size=(tot_2,), dtype=np.int8)
        w13_esc_chunks.append(e13)
        w2_esc_chunks.append(e2)
        per_exp_w13_esc[eid] = e13
        per_exp_w2_esc[eid] = e2

    w13_bo = np.concatenate([[0], np.cumsum(w13_bo_counts, dtype=np.int64)]).astype(np.uint32)
    w2_bo = np.concatenate([[0], np.cumsum(w2_bo_counts, dtype=np.int64)]).astype(np.uint32)

    if escape_value_bits == 6:
        w13_ev_1d = (
            np.concatenate(w13_esc_chunks) if w13_esc_chunks else np.empty((0,), dtype=np.uint8)
        )
        w2_ev_1d = (
            np.concatenate(w2_esc_chunks) if w2_esc_chunks else np.empty((0,), dtype=np.uint8)
        )
        w13_ev_t = _pack_codes_6bit_torch(torch_mod.tensor(w13_ev_1d, dtype=torch_mod.int32))
        w2_ev_t = _pack_codes_6bit_torch(torch_mod.tensor(w2_ev_1d, dtype=torch_mod.int32))
    else:
        w13_ev_1d = (
            np.concatenate(w13_esc_chunks) if w13_esc_chunks else np.empty((0,), dtype=np.int8)
        )
        w2_ev_1d = np.concatenate(w2_esc_chunks) if w2_esc_chunks else np.empty((0,), dtype=np.int8)
        w13_ev_t = torch_mod.tensor(w13_ev_1d, dtype=torch_mod.int8)
        w2_ev_t = torch_mod.tensor(w2_ev_1d, dtype=torch_mod.int8)

    super_w13 = np.empty((m_s, 2 * inter_size, hidden_size), dtype=np.float32)
    super_w2 = np.empty((m_s, hidden_size, inter_size), dtype=np.float32)
    for s_slot, s_eid in enumerate(super_ids):
        super_w13[s_slot] = float(s_eid + 10) * 0.125
        super_w2[s_slot] = float(s_eid + 20) * 0.25

    raw_ref["w13_mp"] = w13_mp
    raw_ref["w2_mp"] = w2_mp
    raw_ref["w13_rs"] = w13_rs
    raw_ref["w2_rs"] = w2_rs
    raw_ref["per_exp_w13_esc"] = per_exp_w13_esc
    raw_ref["per_exp_w2_esc"] = per_exp_w2_esc
    raw_ref["super_w13"] = super_w13
    raw_ref["super_w2"] = super_w2

    p = f"{prefix}."
    st = {
        f"{p}w13_{TENSOR_SUFFIX_MAIN_PLANE}": torch_mod.tensor(w13_mp, dtype=torch_mod.uint32),
        f"{p}w13_{TENSOR_SUFFIX_BLOCK_OFFSETS}": torch_mod.tensor(w13_bo, dtype=torch_mod.uint32),
        f"{p}w13_{TENSOR_SUFFIX_ESCAPE_VALUES}": w13_ev_t,
        f"{p}w13_{TENSOR_SUFFIX_ROW_SCALE}": torch_mod.tensor(w13_rs, dtype=torch_mod.float32),
        f"{p}w13_{TENSOR_SUFFIX_INPUT_SCALE}": torch_mod.tensor(w13_is, dtype=torch_mod.bfloat16),
        f"{p}w2_{TENSOR_SUFFIX_MAIN_PLANE}": torch_mod.tensor(w2_mp, dtype=torch_mod.uint32),
        f"{p}w2_{TENSOR_SUFFIX_BLOCK_OFFSETS}": torch_mod.tensor(w2_bo, dtype=torch_mod.uint32),
        f"{p}w2_{TENSOR_SUFFIX_ESCAPE_VALUES}": w2_ev_t,
        f"{p}w2_{TENSOR_SUFFIX_ROW_SCALE}": torch_mod.tensor(w2_rs, dtype=torch_mod.float32),
        f"{p}w2_{TENSOR_SUFFIX_INPUT_SCALE}": torch_mod.tensor(w2_is, dtype=torch_mod.bfloat16),
    }
    if m_s > 0:
        st[f"{p}super_w13"] = torch_mod.tensor(super_w13, dtype=torch_mod.bfloat16)
        st[f"{p}super_w2"] = torch_mod.tensor(super_w2, dtype=torch_mod.bfloat16)
    return st, raw_ref


# ---------------------------------------------------------------------------
# 1. `ep_balance.py` Solver Determinism, Super Dispersion, Co-occurrence & Speed
# ---------------------------------------------------------------------------


def test_ep_balance_determinism_and_super_dispersion() -> None:
    rng = np.random.default_rng(202612)
    num_e = 128
    freq = 1.0 / (np.arange(1, num_e + 1, dtype=np.float64) ** 1.1)
    rng.shuffle(freq)
    cooccur = rng.uniform(0.0, 5.0, size=(num_e, num_e))
    # Intentionally asymmetric + non-zero diagonal to verify automatic canonicalization.
    np.fill_diagonal(cooccur, 999.0)
    expert_bytes = rng.uniform(3.5e6, 4.0e6, size=num_e)
    # Put both Super Experts inside [0..63] so sequential split concentrates them on Rank 0.
    supers = (5, 19)
    for s in supers:
        expert_bytes[s] = 11.89e6
        freq[s] = float(freq.max()) * 1.4

    res_a = balance_layer_experts(
        freq,
        cooccur,
        ep_size=2,
        expert_bytes=expert_bytes,
        super_experts=supers,
        layer_name="model.layers.0.mlp.experts",
    )
    res_b = balance_layer_experts(
        freq.tolist(),
        cooccur.tolist(),
        ep_size=2,
        expert_bytes=expert_bytes.tolist(),
        super_experts=[19, 5, 5],
        layer_name="model.layers.0.mlp.experts",
    )

    assert res_a.expert_to_rank == res_b.expert_to_rank
    assert res_a.summary.to_dict() == res_b.summary.to_dict()
    assert res_a.summary.experts_per_rank == (64, 64)
    assert res_a.summary.super_per_rank_before == (2, 0)
    assert res_a.summary.super_per_rank_after == (1, 1)
    assert res_a.expert_to_rank[5] != res_a.expert_to_rank[19]
    assert res_a.summary.objective_after < res_a.summary.objective_before


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "supers", "expected_counts"),
    [
        (128, 2, (), (0, 0)),
        (128, 2, (3, 12), (1, 1)),
        (128, 2, (1, 2, 3, 4), (2, 2)),
        (128, 2, (0, 1, 2), (1, 2)),  # sorted per-rank super counts == [1, 2]
        (128, 4, (0, 1, 2, 3), (1, 1, 1, 1)),
        (128, 4, (0, 1), (0, 0, 1, 1)),
    ],
)
def test_ep_balance_multi_ep_size_and_super_edge_cases(
    num_experts: int,
    ep_size: int,
    supers: tuple[int, ...],
    expected_counts: tuple[int, ...],
) -> None:
    # Include zero-traffic check on the first case.
    if not supers:
        freq = np.zeros(num_experts, dtype=np.float64)
        cooccur = np.zeros((num_experts, num_experts), dtype=np.float64)
    else:
        rng = np.random.default_rng(77 + ep_size + len(supers))
        freq = rng.uniform(1.0, 20.0, size=num_experts)
        cooccur = rng.uniform(0.0, 3.0, size=(num_experts, num_experts))

    res = balance_layer_experts(
        freq,
        cooccur,
        ep_size=ep_size,
        super_experts=supers,
    )
    validated = validate_expert_to_rank_map(
        res.expert_to_rank,
        num_experts=num_experts,
        ep_size=ep_size,
        super_experts=supers,
    )
    assert validated == res.expert_to_rank
    assert res.summary.experts_per_rank == (num_experts // ep_size,) * ep_size
    assert tuple(sorted(res.summary.super_per_rank_after)) == expected_counts


def test_ep_balance_byte_cost_and_anti_cooccurrence_clique_splitting() -> None:
    num_e = 128
    # 1. Pure byte imbalance with uniform frequencies: first 64 experts are 4x heavier.
    uniform_freq = np.ones(num_e, dtype=np.float64)
    skewed_bytes = np.where(np.arange(num_e) < 64, 12.0e6, 3.0e6)
    res_bytes = balance_layer_experts(
        uniform_freq,
        None,
        ep_size=2,
        expert_bytes=skewed_bytes,
    )
    assert res_bytes.summary.rank_static_byte_shares_before[0] == pytest.approx(0.8, abs=1e-6)
    assert res_bytes.summary.rank_static_byte_shares_after[0] == pytest.approx(0.5, abs=1e-6)
    assert res_bytes.summary.rank_static_byte_shares_after[1] == pytest.approx(0.5, abs=1e-6)

    # 2. Block-diagonal 16 x 8 co-occurrence cliques: optimal 2-opt cut splits each 8-clique 4:4.
    # For an 8-clique split 4:4, intra-rank pairs = C(4,2)+C(4,2) = 12 out of C(8,2) = 28
    # -> exact theoretical minimum ratio = 12/28 = 3/7 ~= 0.42857 (vs 1.0 sequential, 0.496 random).
    clique_cooccur = np.zeros((num_e, num_e), dtype=np.float64)
    for c in range(16):
        s = c * 8
        clique_cooccur[s : s + 8, s : s + 8] = 10.0
    np.fill_diagonal(clique_cooccur, 0.0)

    res_clique = balance_layer_experts(
        uniform_freq,
        clique_cooccur,
        ep_size=2,
        super_experts=(0, 7),
    )
    assert res_clique.summary.same_rank_cooccur_before == pytest.approx(1.0, abs=1e-6)
    assert res_clique.summary.same_rank_cooccur_after == pytest.approx(12.0 / 28.0, abs=1e-4)
    assert res_clique.summary.same_rank_cooccur_after < 63.0 / 127.0


def test_ep_balance_held_out_straggler_p95_reduction_gemma4_regimes() -> None:
    """Verify P95 straggler reduction across M=1, M=3, and M=24 held-out Gemma 4 traces."""
    supers = (5, 19)
    cal_routes, eb = simulate_clustered_zipf_moe_routes(
        num_steps=800,
        tokens_per_step=3,
        num_experts=128,
        top_k=8,
        super_experts=supers,
        seed=2026,
        route_seed=101,
    )
    # Also test padding (-1) ignore invariance in `collect_routing_stats`.
    padded = np.concatenate(
        [cal_routes, np.full((800, 1, 8), -1, dtype=np.int32)],
        axis=1,
    )
    freq, cooccur = collect_routing_stats(cal_routes, 128)
    freq_pad, cooccur_pad = collect_routing_stats(padded, 128)
    assert np.array_equal(freq, freq_pad)
    assert np.array_equal(cooccur, cooccur_pad)

    res = balance_layer_experts(
        freq,
        cooccur,
        ep_size=2,
        expert_bytes=eb,
        super_experts=supers,
        eval_topk_ids=cal_routes,
    )
    seq_map = default_sequential_expert_to_rank(128, 2)
    rnd_map = random_balanced_expert_to_rank(128, 2, seed=42)

    for m_tok in (1, 3, 24):
        eval_routes, _ = simulate_clustered_zipf_moe_routes(
            num_steps=1000,
            tokens_per_step=m_tok,
            num_experts=128,
            top_k=8,
            super_experts=supers,
            seed=2026,
            route_seed=8000 + m_tok,
        )
        sk_seq = evaluate_partition_skew(
            seq_map,
            eval_routes,
            num_experts=128,
            ep_size=2,
            expert_bytes=eb,
            super_experts=supers,
        )
        sk_rnd = evaluate_partition_skew(
            rnd_map,
            eval_routes,
            num_experts=128,
            ep_size=2,
            expert_bytes=eb,
            super_experts=supers,
        )
        sk_opt = evaluate_partition_skew(
            res.expert_to_rank,
            eval_routes,
            num_experts=128,
            ep_size=2,
            expert_bytes=eb,
            super_experts=supers,
        )

        assert sk_opt.p95_pair_skew < sk_seq.p95_pair_skew
        assert sk_opt.p95_byte_skew < sk_seq.p95_byte_skew
        assert sk_opt.mean_pair_skew < sk_seq.mean_pair_skew
        assert sk_opt.mean_pair_skew <= sk_rnd.mean_pair_skew
        assert sk_opt.same_rank_cooccur_ratio < sk_seq.same_rank_cooccur_ratio
        assert sk_opt.super_single_card_rate < sk_seq.super_single_card_rate
        if m_tok == 1:
            assert sk_opt.super_single_card_rate == 0.0


def test_balance_model_experts_30x128_plan_io_and_canonical_matching(tmp_path: Path) -> None:
    rng = np.random.default_rng(30128)
    layer_inputs: dict[str, LayerRoutingStatsInput] = {}
    # Pre-supply lightweight step_counts [64, 128] so we benchmark the pure 30x128 solver + skew.
    dummy_steps = rng.integers(0, 2, size=(64, 128)).astype(np.float64)
    for l_idx in range(30):
        f = rng.uniform(0.1, 10.0, size=128)
        c = rng.uniform(0.0, 2.0, size=(128, 128))
        c = 0.5 * (c + c.T)
        np.fill_diagonal(c, 0.0)
        b = rng.uniform(3.5e6, 4.0e6, size=128)
        s0, s1 = (l_idx % 64), ((l_idx * 3 + 7) % 64)
        if s0 == s1:
            s1 = (s0 + 1) % 64
        b[s0] = b[s1] = 11.89e6
        layer_inputs[f"model.language_model.layers.{l_idx}.mlp.experts"] = LayerRoutingStatsInput(
            freq=f,
            cooccur=c,
            expert_bytes=b,
            super_experts=(s0, s1),
            eval_step_counts=dummy_steps,
        )

    t0 = time.perf_counter()
    plan = balance_model_experts(
        layer_inputs,
        ep_size=2,
        metadata={"model": "gemma4-26b-a4b"},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1500.0  # Typically ~35-80 ms on desktop CPU
    assert len(plan.ep_expert_to_rank) == 30

    saved_file = plan.save(tmp_path)
    assert saved_file == tmp_path / EP_BALANCE_PLAN_FILENAME
    raw_json = json.loads(saved_file.read_text(encoding="utf-8"))
    assert raw_json["ep_size"] == 2
    assert len(raw_json["ep_expert_to_rank"]["model.language_model.layers.1.mlp.experts"]) == 128
    assert raw_json["aggregate_summary"]["num_layers"] == 30

    reloaded = EPBalancePlan.load(tmp_path)
    assert reloaded.ep_expert_to_rank == plan.ep_expert_to_rank

    # Cross-prefix canonical matching WITHOUT `layers.1` vs `layers.10` collision!
    map_l1 = reloaded.resolve_layer_map(
        "language_model.model.layers.1.mlp.experts", num_experts=128, ep_size=2
    )
    map_l10 = reloaded.resolve_layer_map(
        "language_model.model.layers.10.mlp.experts", num_experts=128, ep_size=2
    )
    assert map_l1 == plan.ep_expert_to_rank["model.language_model.layers.1.mlp.experts"]
    assert map_l10 == plan.ep_expert_to_rank["model.language_model.layers.10.mlp.experts"]
    assert map_l1 != map_l10

    # `layers.1` query on a table containing only `layers.10` must return None.
    only_l10 = {"model.layers.10.mlp.experts": list(map_l10)}
    assert match_layer_entry("model.layers.1.mlp.experts", only_l10) is None
    assert canonical_moe_layer_key("model.language_model.layers.12.mlp.experts") == (
        "layers.12.mlp.experts"
    )

    # Mismatched runtime `ep_size` safely returns None instead of applying a wrong-arity map.
    assert (
        reloaded.resolve_layer_map("model.layers.1.mlp.experts", num_experts=128, ep_size=1) is None
    )
    assert (
        reloaded.resolve_layer_map("model.layers.1.mlp.experts", num_experts=128, ep_size=4) is None
    )


# ---------------------------------------------------------------------------
# 2. Bijection & Malformed Mapping Rejection Tests
# ---------------------------------------------------------------------------


def test_validate_expert_to_rank_map_accepts_valid_and_rejects_malformed() -> None:
    valid_seq = [0, 1, 1, 0, 1, 0, 0, 1]
    valid_dict_str = {str(i): rk for i, rk in enumerate(valid_seq)}
    valid_dict_int = {i: rk for i, rk in enumerate(valid_seq)}
    assert validate_expert_to_rank_map(valid_seq, num_experts=8, ep_size=2) == tuple(valid_seq)
    assert validate_expert_to_rank_map(valid_dict_str, num_experts=8, ep_size=2) == tuple(valid_seq)
    assert validate_expert_to_rank_map(valid_dict_int, num_experts=8, ep_size=2) == tuple(valid_seq)
    assert owned_experts_for_rank(valid_seq, num_experts=8, ep_size=2, ep_rank=0) == (0, 3, 5, 6)
    assert owned_experts_for_rank(valid_seq, num_experts=8, ep_size=2, ep_rank=1) == (1, 2, 4, 7)

    # Reject non-divisible E % ep_size != 0
    with pytest.raises(ValueError, match="divisible"):
        validate_expert_to_rank_map([0, 1, 2, 0, 1], num_experts=5, ep_size=3)

    # Reject wrong length
    with pytest.raises(ValueError, match="length"):
        validate_expert_to_rank_map([0, 1, 0], num_experts=4, ep_size=2)

    # Reject unbalanced counts (3 on rank 0, 1 on rank 1)
    with pytest.raises(ValueError, match="Unbalanced"):
        validate_expert_to_rank_map([0, 0, 0, 1], num_experts=4, ep_size=2)

    # Reject out-of-range ranks (< 0 or >= ep_size)
    with pytest.raises(ValueError, match="out of range"):
        validate_expert_to_rank_map([0, 2, 0, 1], num_experts=4, ep_size=2)
    with pytest.raises(ValueError, match="out of range"):
        validate_expert_to_rank_map([-1, 0, 1, 1], num_experts=4, ep_size=2)

    # Reject boolean / float / string rank containers
    with pytest.raises(ValueError, match="integer"):
        validate_expert_to_rank_map([True, False, True, False], num_experts=4, ep_size=2)
    with pytest.raises(ValueError, match="integer"):
        validate_expert_to_rank_map([0.0, 1.0, 0.0, 1.0], num_experts=4, ep_size=2)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Unsupported"):
        validate_expert_to_rank_map("0101", num_experts=4, ep_size=2)  # type: ignore[arg-type]

    # Reject non-bijective dictionary keys (leading zero "00", out-of-range key, non-digit key)
    with pytest.raises(ValueError, match="Invalid expert_id"):
        validate_expert_to_rank_map({"00": 0, "1": 1, "2": 0, "3": 1}, num_experts=4, ep_size=2)
    with pytest.raises(ValueError, match="out of range"):
        validate_expert_to_rank_map({0: 0, 1: 1, 2: 0, 4: 1}, num_experts=4, ep_size=2)

    # Reject uneven Super Expert concentration when super_experts check is active
    with pytest.raises(ValueError, match="Super Experts"):
        validate_expert_to_rank_map([0, 0, 1, 1], num_experts=4, ep_size=2, super_experts=(0, 1))

    # Reject corrupt `ep_balance_plan.json` on load
    with pytest.raises(ValueError, match="Unbalanced"):
        EPBalancePlan.from_dict(
            {"schema_version": 1, "ep_size": 2, "ep_expert_to_rank": {"layers.0": [0, 0, 0, 1]}}
        )

    # Reject invalid solver inputs
    with pytest.raises(ValueError, match="ep_size"):
        balance_layer_experts([1.0, 2.0], ep_size=1)
    with pytest.raises(ValueError, match="non-negative"):
        balance_layer_experts([1.0, -2.0], ep_size=2)
    with pytest.raises(ValueError, match="2D or 3D"):
        steps_to_expert_counts(np.array([0, 1, 2]), num_experts=4)


# ---------------------------------------------------------------------------
# 3. `moe_weight_loader.py` & `BitLoomFusedMoEMethod` Offline Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("escape_value_bits", [8, 6])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_moe_weight_loader_ep2_balanced_plan_vs_legacy_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    escape_value_bits: int,
    tp_size: int,
) -> None:
    torch_mod = _get_torch_env(monkeypatch)
    prefix = "model.layers.3.mlp.experts"
    num_e = 8
    # Both Super Experts (0, 1) live in the lower half [0..3], so default sequential EP=2 puts
    # BOTH Super Experts on Rank 0 and 0 Super Experts on Rank 1!
    supers = (0, 1)
    h_dim = 256
    inter_full = 512
    inter_part = inter_full // tp_size
    k_group = 256

    st_tensors, raw_ref = _make_synthetic_offline_moe_checkpoint_tensors(
        torch_mod,
        prefix=prefix,
        num_experts=num_e,
        super_ids=supers,
        hidden_size=h_dim,
        inter_size=inter_full,
        k_group=k_group,
        escape_value_bits=escape_value_bits,
        seed=404 + escape_value_bits + tp_size,
    )
    pol = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        super_expert_indices={prefix: list(supers)},
    )

    # A. Legacy default backward compatibility (no plan, no map): Rank 0 -> [0..3], Rank 1 -> [4..7]
    for ep_rk, exp_supers, exp_backbones in (
        (0, (0, 1), (2, 3)),
        (1, (), (4, 5, 6, 7)),
    ):
        legacy_lyr = torch_mod.nn.Module()
        legacy_lyr.ep_size = 2
        legacy_lyr.ep_rank = ep_rk
        legacy_lyr.tp_size = tp_size
        legacy_lyr.tp_rank = 0
        legacy_lyr.global_num_experts = num_e
        register_offline_moe_parameters(
            legacy_lyr,
            prefix=prefix,
            num_experts=num_e // 2,
            hidden_size=h_dim,
            intermediate_size_per_partition=inter_part,
            k_group=k_group,
            logical_bits=7,
            super_expert_policy=pol,
            backbone_primitive=FormatPrimitive.ESCAPE_INT6,
            extra_weight_attrs={"global_num_experts": num_e},
            escape_value_bits=escape_value_bits,
        )
        feed_offline_moe_weights(legacy_lyr, st_tensors, prefix=prefix)
        part = finalize_offline_moe_weights(legacy_lyr)
        assert legacy_lyr.bitloom_ep_expert_to_rank is None
        assert part.super_expert_ids == exp_supers
        assert part.backbone_expert_ids == exp_backbones

    # B. Generate non-contiguous balanced `ep_balance_plan.json` in `tmp_path`
    # Force strong co-occurrence on (0, 1), (2, 3), (4, 5), (6, 7) so adjacent pairs split.
    freq = np.array([50.0, 48.0, 30.0, 29.0, 20.0, 19.0, 10.0, 9.0], dtype=np.float64)
    cooccur = np.zeros((num_e, num_e), dtype=np.float64)
    for a, b in ((0, 1), (2, 3), (4, 5), (6, 7)):
        cooccur[a, b] = cooccur[b, a] = 100.0
    plan = balance_model_experts(
        {
            "language_model.model.layers.3.mlp.experts": {
                "freq": freq,
                "cooccur": cooccur,
                "super_experts": supers,
            }
        },
        ep_size=2,
    )
    plan_path = plan.save(tmp_path)
    assert plan_path.is_file()
    expected_map = plan.resolve_layer_map(prefix, num_experts=num_e, ep_size=2)
    assert expected_map is not None
    # Verify non-contiguous split and 1 Super per rank
    assert expected_map != (0, 0, 0, 0, 1, 1, 1, 1)
    assert expected_map[0] != expected_map[1]

    # Instantiate via `BitLoomQuantConfig` + `BitLoomFusedMoEMethod` (`checkpoint_dir` metadata)
    # and pre-attach sequential `layer._expert_map` to verify `ep_balance_plan.json` precedence.
    bl_cfg = BitLoomConfig(
        online_packing=False,
        default_layer_spec=LayerFormatSpec(
            primitive=FormatPrimitive.ESCAPE_INT6,
            logical_bits=7,
            k_group=k_group,
            escape_value_bits=escape_value_bits,
        ),
        super_expert_policy=pol,
        metadata={"online_packing": False, "checkpoint_dir": str(tmp_path)},
    )
    qcfg = BitLoomQuantConfig(bl_cfg, online_packing=False, k_group=k_group)

    rank_layers: list[Any] = []
    for ep_rk in (0, 1):
        lyr = torch_mod.nn.Module()
        # Pre-populate conflicting sequential `_expert_map` (as vLLM RoutedExperts does).
        seq_emap = torch_mod.full((num_e,), -1, dtype=torch_mod.int32)
        seq_start = ep_rk * (num_e // 2)
        seq_emap[seq_start : seq_start + (num_e // 2)] = torch_mod.arange(
            num_e // 2, dtype=torch_mod.int32
        )
        lyr.register_buffer("_expert_map", seq_emap, persistent=False)
        lyr.ep_size = 2
        lyr.ep_rank = ep_rk
        lyr.tp_size = tp_size
        lyr.tp_rank = tp_size - 1  # Exercise non-zero TP rank when tp_size == 2
        lyr.global_num_experts = num_e

        qm = qcfg.get_quant_method(lyr, prefix)
        assert isinstance(qm, BitLoomFusedMoEMethod)
        qm.create_weights(
            lyr,
            num_e // 2,
            h_dim,
            inter_part,
            params_dtype=torch_mod.bfloat16,
            global_num_experts=num_e,
        )
        # Feed tensors in reversed order on rank 1 to exercise order-independent escape staging.
        items = list(st_tensors.items())
        if ep_rk == 1:
            items = list(reversed(items))
        feed_offline_moe_weights(lyr, items, prefix=prefix)
        finalize_offline_moe_weights(lyr)
        rank_layers.append(lyr)

    # Verify strict global <-> (ep_rank, local_slot) bijection on backbone & super slot maps
    b_map_0 = rank_layers[0].bitloom_backbone_slot_map.tolist()
    b_map_1 = rank_layers[1].bitloom_backbone_slot_map.tolist()
    s_map_0 = rank_layers[0].bitloom_super_slot_map.tolist()
    s_map_1 = rank_layers[1].bitloom_super_slot_map.tolist()

    backbone_global_order: list[int] = raw_ref["backbone_ids"]  # type: ignore[assignment]
    g0 = (tp_size - 1) * inter_part
    g1 = g0 + inter_part
    u0 = inter_full + g0
    u1 = inter_full + g1
    kb_w13 = (h_dim + k_group - 1) // k_group
    kb_w2_local = (inter_part + k_group - 1) // k_group

    for eid in range(num_e):
        assigned_rk = expected_map[eid]
        other_rk = 1 - assigned_rk
        b_maps = (b_map_0, b_map_1)
        s_maps = (s_map_0, s_map_1)
        lyr_assigned = rank_layers[assigned_rk]

        assert lyr_assigned.bitloom_ep_expert_to_rank == expected_map
        assert b_maps[other_rk][eid] == -1
        assert s_maps[other_rk][eid] == -1

        if eid in supers:
            assert b_maps[assigned_rk][eid] == -1
            s_slot = s_maps[assigned_rk][eid]
            assert s_slot == 0  # Strictly 1 Super per rank!
            s_global_idx = supers.index(eid)
            ref_sw13 = raw_ref["super_w13"][s_global_idx]
            if tp_size > 1:
                ref_sw13 = np.concatenate([ref_sw13[g0:g1, :], ref_sw13[u0:u1, :]], axis=0)
            got_sw13 = lyr_assigned.bitloom_super_w13[s_slot].to(torch_mod.float32).cpu().numpy()
            assert np.allclose(got_sw13, ref_sw13, atol=1e-3)
        else:
            assert s_maps[assigned_rk][eid] == -1
            b_slot = b_maps[assigned_rk][eid]
            assert 0 <= b_slot < 3
            b_global_idx = backbone_global_order.index(eid)

            # Verify `w13_main_plane` and `w13_row_scale` match the exact global expert shard
            ref_mp13 = raw_ref["w13_mp"][b_global_idx]
            ref_rs13 = raw_ref["w13_rs"][b_global_idx]
            if tp_size > 1:
                ref_mp13 = np.concatenate([ref_mp13[g0:g1], ref_mp13[u0:u1]], axis=0)
                ref_rs13 = np.concatenate([ref_rs13[g0:g1], ref_rs13[u0:u1]], axis=0)
            got_mp13 = (
                lyr_assigned.bitloom_w13_main_plane[b_slot]
                .to(torch_mod.int64)
                .cpu()
                .numpy()
                .astype(np.uint32)
            )
            got_rs13 = lyr_assigned.bitloom_w13_row_scale[b_slot].cpu().numpy()
            assert np.array_equal(got_mp13, ref_mp13)
            assert np.allclose(got_rs13, ref_rs13)

            # Verify rebased `w2_block_escape_offsets` & `w2_escape_values` on non-contiguous slot
            if tp_size == 1:
                bpe_w2 = h_dim * kb_w2_local
                bo2 = (
                    lyr_assigned.bitloom_w2_block_escape_offsets.to(torch_mod.int64)
                    .cpu()
                    .numpy()
                    .astype(np.uint32)
                )
                e0 = int(bo2[b_slot * bpe_w2])
                e1 = int(bo2[(b_slot + 1) * bpe_w2])
                ev2_raw = lyr_assigned.bitloom_w2_escape_values.cpu().numpy()
                if escape_value_bits == 6:
                    ev2_all = (
                        _unpack_codes_6bit_torch(
                            lyr_assigned.bitloom_w2_escape_values, int(bo2[-1])
                        )
                        .numpy()
                        .astype(np.uint8)
                    )
                else:
                    ev2_all = ev2_raw
                assert np.array_equal(ev2_all[e0:e1], raw_ref["per_exp_w2_esc"][eid])
            else:
                assert lyr_assigned.bitloom_w13_main_plane.shape == (
                    3,
                    2 * inter_part,
                    kb_w13,
                    k_group // 8,
                )


def test_moe_weight_loader_ep_size_mismatch_fallback_and_bad_map_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch_mod = _get_torch_env(monkeypatch)
    prefix = "model.layers.0.mlp.experts"
    num_e = 8
    pol = SuperExpertPolicy(enabled=False)

    # Save a valid `ep_size=2` plan to `tmp_path/ep_balance_plan.json`.
    plan = EPBalancePlan(
        ep_size=2,
        ep_expert_to_rank={prefix: (0, 1, 1, 0, 0, 1, 1, 0)},
    )
    plan.save(tmp_path)

    # 1. Loading the `ep_size=2` checkpoint dir under `ep_size=1` or `ep_size=4` safely falls back!
    for runtime_ep_size in (1, 4):
        lyr = torch_mod.nn.Module()
        lyr.ep_size = runtime_ep_size
        lyr.ep_rank = 0
        lyr.global_num_experts = num_e
        state = register_offline_moe_parameters(
            lyr,
            prefix=prefix,
            num_experts=num_e // runtime_ep_size,
            hidden_size=256,
            intermediate_size_per_partition=256,
            k_group=256,
            logical_bits=7,
            super_expert_policy=pol,
            backbone_primitive=FormatPrimitive.ESCAPE_INT6,
            extra_weight_attrs={"global_num_experts": num_e},
            checkpoint_dir=tmp_path,
        )
        assert state.ep_expert_to_rank is None
        assert lyr.bitloom_ep_expert_to_rank is None
        assert state.local_partition.backbone_expert_ids == tuple(range(num_e // runtime_ep_size))

    # 2. Explicit malformed `ep_expert_to_rank` (unbalanced / out-of-range / wrong len) must raise!
    for bad_map in (
        [0, 0, 0, 0, 0, 1, 1, 1],  # Unbalanced 5 vs 3
        [0, 1, 2, 0, 1, 0, 1, 0],  # Rank 2 out of range for ep_size=2
        [0, 1, 0, 1],  # Length 4 != num_experts=8
        {prefix: [0, 0, 0, 0, 0, 1, 1, 1]},  # Multi-layer dict with unbalanced entry
    ):
        bad_lyr = torch_mod.nn.Module()
        bad_lyr.ep_size = 2
        bad_lyr.ep_rank = 0
        bad_lyr.global_num_experts = num_e
        with pytest.raises(ValueError):
            register_offline_moe_parameters(
                bad_lyr,
                prefix=prefix,
                num_experts=num_e // 2,
                hidden_size=256,
                intermediate_size_per_partition=256,
                k_group=256,
                logical_bits=7,
                super_expert_policy=pol,
                backbone_primitive=FormatPrimitive.ESCAPE_INT6,
                extra_weight_attrs={"global_num_experts": num_e},
                ep_expert_to_rank=bad_map,
            )

    # 3. Corrupt `ep_balance_plan.json` in `checkpoint_dir` must raise ValueError.
    corrupt_dir = tmp_path / "corrupt_ckpt"
    corrupt_dir.mkdir()
    (corrupt_dir / EP_BALANCE_PLAN_FILENAME).write_text(
        json.dumps(
            {"schema_version": 1, "ep_size": 2, "ep_expert_to_rank": {prefix: [0, 0, 0, 1]}}
        ),
        encoding="utf-8",
    )
    corrupt_lyr = torch_mod.nn.Module()
    corrupt_lyr.ep_size = 2
    corrupt_lyr.ep_rank = 0
    corrupt_lyr.global_num_experts = 4
    with pytest.raises(ValueError, match="Unbalanced"):
        register_offline_moe_parameters(
            corrupt_lyr,
            prefix=prefix,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=256,
            k_group=256,
            logical_bits=7,
            super_expert_policy=pol,
            backbone_primitive=FormatPrimitive.ESCAPE_INT6,
            extra_weight_attrs={"global_num_experts": 4},
            checkpoint_dir=corrupt_dir,
        )

    # 4. Verify `BITLOOM_EP_BALANCE_PLAN` env discovery when no explicit kwarg/metadata is passed.
    monkeypatch.setenv("BITLOOM_EP_BALANCE_PLAN", str(tmp_path / EP_BALANCE_PLAN_FILENAME))
    env_lyr = torch_mod.nn.Module()
    env_lyr.ep_size = 2
    env_lyr.ep_rank = 1
    env_lyr.global_num_experts = num_e
    env_state = register_offline_moe_parameters(
        env_lyr,
        prefix=prefix,
        num_experts=num_e // 2,
        hidden_size=256,
        intermediate_size_per_partition=256,
        k_group=256,
        logical_bits=7,
        super_expert_policy=pol,
        backbone_primitive=FormatPrimitive.ESCAPE_INT6,
        extra_weight_attrs={"global_num_experts": num_e},
    )
    assert env_state.ep_expert_to_rank == (0, 1, 1, 0, 0, 1, 1, 0)
    assert env_state.local_partition.backbone_expert_ids == (1, 2, 5, 6)


@pytest.mark.skipif(not _HAS_REAL_TORCH, reason="Requires real PyTorch for full MoE forward")
def test_ep2_balanced_plan_end_to_end_forward_parity_real_torch(tmp_path: Path) -> None:
    """Verify 0-ULP `y_rank0 + y_rank1 == y_ep1_full` with `pack_moe_checkpoint` + plan JSON."""
    import torch  # noqa: PLC0415
    from bitloom_packer.encoders.moe_checkpoint import pack_moe_checkpoint  # noqa: PLC0415
    from bitloom_packer.safetensors_io import iter_safetensors_entries  # noqa: PLC0415

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026076)
    num_e, h_dim, inter = 8, 256, 256
    prefix = "model.layers.0.mlp.experts"
    supers = (0, 1)

    w13 = torch.randn((num_e, 2 * inter, h_dim), device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_e, h_dim, inter), device=dev, dtype=torch.bfloat16) * 0.05
    pol = SuperExpertPolicy(
        enabled=True,
        max_super_experts_per_layer=4,
        super_expert_indices={prefix: list(supers)},
    )
    ckpt_dir = tmp_path / "moe_ep2_ckpt"
    pack_moe_checkpoint(
        {prefix: {"w13": w13.cpu(), "w2": w2.cpu()}},
        ckpt_dir,
        super_expert_policy=pol,
        k_group=256,
        device="cpu",
    )

    # Write a non-contiguous `ep_balance_plan.json` dispersing Supers (0, 1) across ranks.
    freq = np.array([40.0, 39.0, 25.0, 24.0, 18.0, 17.0, 11.0, 10.0], dtype=np.float64)
    cooccur = np.zeros((num_e, num_e), dtype=np.float64)
    for a, b in ((0, 1), (2, 3), (4, 5), (6, 7)):
        cooccur[a, b] = cooccur[b, a] = 50.0
    plan = balance_model_experts(
        {prefix: {"freq": freq, "cooccur": cooccur, "super_experts": supers}}
    )
    plan.save(ckpt_dir)

    st_path = ckpt_dir / "model.bitloom.safetensors"
    st_tensors: dict[str, Any] = {}
    with st_path.open("rb") as fh:
        for entry in iter_safetensors_entries(st_path):
            begin, end = entry.data_offsets
            fh.seek(entry.data_start + begin)
            raw = fh.read(end - begin)
            if entry.dtype == "U32":
                arr = np.frombuffer(raw, dtype="<u4").reshape(entry.shape)
                t = torch.from_numpy(arr.view(np.int32).copy()).view(torch.uint32)
            elif entry.dtype == "U8":
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(entry.shape).copy())
            elif entry.dtype == "I8":
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.int8).reshape(entry.shape).copy())
            elif entry.dtype == "F32":
                t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(entry.shape).copy())
            elif entry.dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(entry.shape)
                t = torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16)
            else:
                raise ValueError(f"Unexpected safetensors dtype {entry.dtype}")
            st_tensors[entry.name] = t.to(dev)

    cfg_dict = json.loads((ckpt_dir / "bitloom_config.json").read_text(encoding="utf-8"))
    cfg_dict.setdefault("metadata", {})["checkpoint_dir"] = str(ckpt_dir)
    qcfg = BitLoomQuantConfig.from_config(cfg_dict)

    def _build(ep_size: int, ep_rank: int) -> Any:
        lyr = torch.nn.Module()
        lyr.global_num_experts = num_e  # type: ignore[assignment]
        lyr.ep_size = ep_size  # type: ignore[assignment]
        lyr.ep_rank = ep_rank  # type: ignore[assignment]
        qm = qcfg.get_quant_method(lyr, prefix)
        with dev:
            qm.create_weights(
                lyr,
                num_e // ep_size,
                h_dim,
                inter,
                params_dtype=torch.bfloat16,
                global_num_experts=num_e,
            )
        feed_offline_moe_weights(lyr, st_tensors, prefix=prefix)
        qm.process_weights_after_loading(lyr)
        lyr.quant_method = qm  # type: ignore[assignment]
        return lyr

    full_lyr = _build(1, 0)
    ep0_lyr = _build(2, 0)
    ep1_lyr = _build(2, 1)

    assert len(ep0_lyr.bitloom_partition.super_expert_ids) == 1
    assert len(ep1_lyr.bitloom_partition.super_expert_ids) == 1
    assert ep0_lyr.bitloom_ep_expert_to_rank == plan.ep_expert_to_rank[prefix]

    x = torch.randn((6, h_dim), device=dev, dtype=torch.bfloat16)
    tw = torch.full((6, 2), 0.5, device=dev, dtype=torch.float32)
    tids = torch.tensor(
        [[0, 1], [0, 5], [1, 6], [2, 3], [4, 7], [1, 2]], device=dev, dtype=torch.int32
    )
    y_full = full_lyr.quant_method.apply(full_lyr, x, tw, tids, None, None)
    y_ep0 = ep0_lyr.quant_method.apply(ep0_lyr, x, tw, tids, None, None)
    y_ep1 = ep1_lyr.quant_method.apply(ep1_lyr, x, tw, tids, None, None)
    assert torch.equal(y_ep0 + y_ep1, y_full)
