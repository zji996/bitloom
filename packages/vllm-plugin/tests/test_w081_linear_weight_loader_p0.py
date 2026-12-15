"""Pure-CPU P0/P1 regression suite for W081 `linear.py` and `weight_loader.py` audit fixes.

Covers all 5 repair groups on pure CPU (automatically using real `torch` when installed, or a
bit-exact IEEE-754 BF16 NumPy-backed `torch` shim in the zero-heavy-dep workspace gate):
1. P0 `weight_loader.py`: fused `input_scale` exact BF16 equality (`0.0001` vs `0.0009` rejected),
   length == local `K`, finiteness, strict positivity (including BF16 subnormal underflow/overflow),
   and all-or-none shard presence consistency.
2. P0 `weight_loader.py`: `OfflineEscapeLoadState.escape_value_bits` persistence, strict
   `esc6 (uint8)` / `esc8 (int8)` shard & fusion consistency, and centralized `block_offsets`
   validation (`bo[0] == 0`, `0 <= bo[i+1] - bo[i] <= k_group`, `len == N * ceil(K/k_group) + 1`).
3. P1 `weight_loader.py`: `TP=1` zero-unpack fast path across N-slice, K-slice, Col/Row, and
   pre-fused QKV / MergedColumn offline loading (0 escape decode/re-encode calls).
4. P1 `linear.py`: load-time frozen A-FP8 policy (`_resolve_layer_afp8_policy`,
   `_bitloom_afp8_min_m`, `_bitloom_is_esc6`), zero `os.environ.get` on hot-path `apply()`,
   unified op-registration failure `WARNING` + `afp8_min_m=0` fallback, `refresh_afp8_policy()` /
   `clear_capability_cache()` refresh, and `summarize_afp8_load_policy()` observability logging.
5. P1 `linear.py`: non-zero TP rank pre-sharded padded/unpadded/global `bitmap_bf16` vocab
   disambiguation and lossless `uint16` `exp_bitmap` repacking into `uint32` words.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_core.schema import (  # noqa: E402
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_ESCAPE_VALUES,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_INPUT_SCALE,
    TENSOR_SUFFIX_MAIN_PLANE,
    TENSOR_SUFFIX_ROW_SCALE,
    TENSOR_SUFFIX_SIGN_MANT,
    FormatPrimitive,
    LayerFormatSpec,
)
from bitloom_kernels.capability import (  # noqa: E402
    DeviceCapability,
    capability_cache_epoch,
    clear_capability_cache,
)

_HAS_REAL_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# Bit-exact NumPy-backed PyTorch shim for the zero-heavy-dep pure-CPU gate
# ---------------------------------------------------------------------------


def _contig(arr: Any, dtype: Any = None) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    return a if a.ndim == 0 else np.ascontiguousarray(a)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even conversion from float32 to raw BF16 uint16 bits."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded).astype(np.uint16)
    return _contig(rounded, np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact bit-shift widening from raw BF16 uint16 bits to float32."""
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return _contig(u32.view(np.float32), np.float32)


def _build_bit_exact_fake_torch() -> types.ModuleType:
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
    float8_e4m3fn = _DType("float8_e4m3fn", np.uint8, 1, is_float=True)

    class _Device:
        def __init__(self, spec: Any = "cpu", index: int | None = None) -> None:
            if isinstance(spec, _Device):
                self.type = spec.type
                self.index = spec.index if index is None else index
            else:
                s = str(spec)
                if ":" in s:
                    t, idx_s = s.split(":", 1)
                    self.type = t
                    self.index = int(idx_s)
                else:
                    self.type = s
                    self.index = index if index is not None else (0 if s == "cuda" else None)

        def __repr__(self) -> str:
            return f"device(type='{self.type}')" if self.index is None else f"device('{self}')"

        def __str__(self) -> str:
            return self.type if self.index is None else f"{self.type}:{self.index}"

        def __eq__(self, other: object) -> bool:
            if isinstance(other, str):
                other = _Device(other)
            if not isinstance(other, _Device):
                return False
            if self.type != other.type:
                return False
            if self.type == "cpu":
                return True
            return (self.index or 0) == (other.index or 0)

        def __hash__(self) -> int:
            return hash((self.type, 0 if self.type == "cpu" else (self.index or 0)))

    def _to_logical_numpy(t: Any) -> np.ndarray:
        if isinstance(t, _Tensor):
            if t.dtype.is_bf16:
                return _bf16_u16_to_f32(t._arr)
            return t._arr
        return np.asarray(t)

    def _infer_result_dtype(a_dt: _DType, b_dt: _DType | None) -> _DType:
        if b_dt is None:
            return a_dt
        if a_dt is float32 or b_dt is float32:
            return float32
        if a_dt.is_bf16 or b_dt.is_bf16:
            return bfloat16 if (a_dt.is_bf16 and b_dt.is_bf16) else float32
        if a_dt is float16 or b_dt is float16:
            return float16
        if a_dt is int64 or b_dt is int64:
            return int64
        if a_dt is int32 or b_dt is int32:
            return int32
        return a_dt

    def _wrap_array(arr: np.ndarray, dtype: _DType, device: Any) -> _Tensor:
        if dtype.is_bf16:
            raw = _f32_to_bf16_u16(arr)
        else:
            raw = _contig(arr, dtype.np_dtype)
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

        @property
        def is_cuda(self) -> bool:
            return self.device.type == "cuda"

        def is_floating_point(self) -> bool:
            return self.dtype.is_float

        def is_contiguous(self) -> bool:
            return bool(self._arr.flags["C_CONTIGUOUS"])

        def contiguous(self) -> _Tensor:
            if self._arr.flags["C_CONTIGUOUS"]:
                return self
            return _Tensor(np.ascontiguousarray(self._arr), self.dtype, self.device, _direct=True)

        def clone(self) -> _Tensor:
            return _Tensor(self._arr.copy(), self.dtype, self.device, _direct=True)

        def detach(self) -> _Tensor:
            return self

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return self.dtype.itemsize

        def item(self) -> Any:
            if self.dtype.is_bf16:
                return float(_bf16_u16_to_f32(self._arr).item())
            return self._arr.item()

        def numpy(self) -> np.ndarray:
            return _to_logical_numpy(self)

        def float(self) -> _Tensor:
            return self.to(dtype=float32)

        def abs(self) -> _Tensor:
            return _wrap_array(np.abs(_to_logical_numpy(self)), self.dtype, self.device)

        def min(self) -> _Tensor:
            val = np.min(_to_logical_numpy(self))
            return _wrap_array(np.asarray(val), self.dtype, self.device)

        def max(self) -> _Tensor:
            val = np.max(_to_logical_numpy(self))
            return _wrap_array(np.asarray(val), self.dtype, self.device)

        def all(self) -> _Tensor:
            return _Tensor(
                np.asarray(bool(np.all(_to_logical_numpy(self))), dtype=np.bool_),
                bool_dt,
                self.device,
                _direct=True,
            )

        def any(self) -> _Tensor:
            return _Tensor(
                np.asarray(bool(np.any(_to_logical_numpy(self))), dtype=np.bool_),
                bool_dt,
                self.device,
                _direct=True,
            )

        def sum(self, dim: int | None = None, dtype: _DType | None = None) -> _Tensor:
            out_dt = dtype or (int64 if self.dtype is bool_dt else self.dtype)
            np_dt = np.float32 if out_dt.is_bf16 else out_dt.np_dtype
            res = np.sum(_to_logical_numpy(self), axis=dim, dtype=np_dt)
            return _wrap_array(np.asarray(res), out_dt, self.device)

        def cumsum(self, dim: int = 0) -> _Tensor:
            out_dt = int64 if self.dtype is bool_dt else self.dtype
            np_dt = np.float32 if out_dt.is_bf16 else out_dt.np_dtype
            res = np.cumsum(_to_logical_numpy(self), axis=dim, dtype=np_dt)
            return _wrap_array(res, out_dt, self.device)

        def clamp(self, min: Any = None, max: Any = None) -> _Tensor:
            res = np.clip(_to_logical_numpy(self), min, max)
            return _wrap_array(res, self.dtype, self.device)

        def unsqueeze(self, dim: int) -> _Tensor:
            return _Tensor(
                np.expand_dims(self._arr, axis=dim), self.dtype, self.device, _direct=True
            )

        def expand(self, *sizes: int) -> _Tensor:
            target = sizes[0] if len(sizes) == 1 and isinstance(sizes[0], tuple) else sizes
            bcast = np.broadcast_to(self._arr, target)
            return _Tensor(np.ascontiguousarray(bcast), self.dtype, self.device, _direct=True)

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
                if raw.size == 0:
                    shape = list(raw.shape)
                    if shape and target_dt.itemsize != self.dtype.itemsize:
                        if (shape[-1] * self.dtype.itemsize) % target_dt.itemsize != 0:
                            raise RuntimeError("view size is not compatible with input tensor")
                        shape[-1] = (shape[-1] * self.dtype.itemsize) // target_dt.itemsize
                    return _Tensor(
                        np.empty(tuple(shape), dtype=target_dt.np_dtype),
                        target_dt,
                        self.device,
                        _direct=True,
                    )
                viewed = raw.view(target_dt.np_dtype)
                return _Tensor(viewed, target_dt, self.device, _direct=True)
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
                if eff_dev == self.device:
                    return self
                return _Tensor(self._arr.copy(), self.dtype, eff_dev, _direct=True)
            logical = _to_logical_numpy(self)
            return _wrap_array(logical, target_dt, eff_dev)

        def copy_(self, src: _Tensor) -> _Tensor:
            converted = src.to(dtype=self.dtype, device=self.device)
            self._arr[...] = converted._arr
            return self

        def index_select(self, dim: int, index: _Tensor) -> _Tensor:
            taken = np.take(self._arr, index._arr.astype(np.int64), axis=dim)
            return _Tensor(np.ascontiguousarray(taken), self.dtype, self.device, _direct=True)

        def gather(self, dim: int, index: _Tensor) -> _Tensor:
            gathered = np.take_along_axis(self._arr, index._arr.astype(np.int64), axis=dim)
            return _Tensor(np.ascontiguousarray(gathered), self.dtype, self.device, _direct=True)

        def scatter_add_(self, dim: int, index: _Tensor, src: _Tensor) -> _Tensor:
            idx = index._arr.astype(np.int64)
            s_arr = _to_logical_numpy(src)
            if dim == 1 and self.ndim == 2:
                rows = np.arange(self.shape[0])[:, None]
                np.add.at(self._arr, (rows, idx), s_arr)
                return self
            raise NotImplementedError("scatter_add_ shim only implements 2D dim=1")

        def __len__(self) -> int:
            return int(self._arr.shape[0])

        def __getitem__(self, idx: Any) -> _Tensor:
            def _norm_idx(x: Any) -> Any:
                if isinstance(x, _Tensor):
                    return x._arr
                if isinstance(x, tuple):
                    return tuple(_norm_idx(i) for i in x)
                return x

            sub = self._arr[_norm_idx(idx)]
            return _Tensor(_contig(sub, self._arr.dtype), self.dtype, self.device, _direct=True)

        def __setitem__(self, idx: Any, val: Any) -> None:
            def _norm_idx(x: Any) -> Any:
                if isinstance(x, _Tensor):
                    return x._arr
                if isinstance(x, tuple):
                    return tuple(_norm_idx(i) for i in x)
                return x

            if isinstance(val, _Tensor):
                v_conv = val.to(dtype=self.dtype)
                rhs_val = v_conv._arr.item() if v_conv._arr.ndim == 0 else v_conv._arr
                self._arr[_norm_idx(idx)] = rhs_val
            else:
                if self.dtype.is_bf16:
                    bf16_arr = _f32_to_bf16_u16(np.asarray(val, dtype=np.float32))
                    self._arr[_norm_idx(idx)] = bf16_arr.item() if bf16_arr.ndim == 0 else bf16_arr
                else:
                    self._arr[_norm_idx(idx)] = val

        def _binop(self, other: Any, op: Any, *, is_cmp: bool = False) -> _Tensor:
            other_dt = other.dtype if isinstance(other, _Tensor) else None
            lhs = _to_logical_numpy(self)
            rhs = _to_logical_numpy(other)
            res = op(lhs, rhs)
            if is_cmp:
                return _Tensor(
                    np.ascontiguousarray(res, dtype=np.bool_), bool_dt, self.device, _direct=True
                )
            out_dt = _infer_result_dtype(self.dtype, other_dt)
            return _wrap_array(np.asarray(res), out_dt, self.device)

        def __add__(self, other: Any) -> _Tensor:
            return self._binop(other, np.add)

        def __radd__(self, other: Any) -> _Tensor:
            return self._binop(other, lambda a, b: np.add(b, a))

        def __sub__(self, other: Any) -> _Tensor:
            return self._binop(other, np.subtract)

        def __rsub__(self, other: Any) -> _Tensor:
            return self._binop(other, lambda a, b: np.subtract(b, a))

        def __mul__(self, other: Any) -> _Tensor:
            return self._binop(other, np.multiply)

        def __rmul__(self, other: Any) -> _Tensor:
            return self._binop(other, np.multiply)

        def __lshift__(self, other: Any) -> _Tensor:
            return self._binop(other, np.left_shift)

        def __rshift__(self, other: Any) -> _Tensor:
            return self._binop(other, np.right_shift)

        def __and__(self, other: Any) -> _Tensor:
            return self._binop(other, np.bitwise_and)

        def __or__(self, other: Any) -> _Tensor:
            return self._binop(other, np.bitwise_or)

        def __xor__(self, other: Any) -> _Tensor:
            return self._binop(other, np.bitwise_xor)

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
            modules = self.__dict__.get("_modules")
            if isinstance(value, _Parameter) and isinstance(params, dict):
                params[name] = value
                return
            if isinstance(value, _Module) and isinstance(modules, dict):
                modules[name] = value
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

        def register_buffer(self, name: str, tensor: _Tensor | None) -> None:
            self._buffers[name] = tensor

        def named_parameters(self) -> list[tuple[str, _Parameter]]:
            return [(k, v) for k, v in self._parameters.items() if v is not None]

        def modules(self) -> list[_Module]:
            out = [self]
            for child in self._modules.values():
                if child is not None:
                    out.extend(child.modules())
            return out

        def to(self, device: Any) -> _Module:
            for k, p in list(self._parameters.items()):
                if p is not None:
                    moved = p.to(device=device)
                    np_p = _Parameter(moved, requires_grad=p.requires_grad)
                    for ak, av in p.__dict__.items():
                        if ak not in ("_arr", "dtype", "device", "requires_grad"):
                            setattr(np_p, ak, av)
                    self._parameters[k] = np_p
            for k, b in list(self._buffers.items()):
                if b is not None:
                    self._buffers[k] = b.to(device=device)
            for child in self._modules.values():
                if child is not None:
                    child.to(device)
            return self

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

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
    fake.float8_e4m3fn = float8_e4m3fn  # type: ignore[attr-defined]
    fake.device = _Device  # type: ignore[attr-defined]
    fake.no_grad = _NoGrad  # type: ignore[attr-defined]

    def _norm_shape(s: tuple[Any, ...]) -> tuple[int, ...]:
        return tuple(s[0]) if (len(s) == 1 and isinstance(s[0], (tuple, list))) else tuple(s)

    def _empty(*shape: Any, dtype: _DType = float32, device: Any = "cpu") -> _Tensor:
        shp = _norm_shape(shape)
        return _Tensor(np.zeros(shp, dtype=dtype.np_dtype), dtype, device, _direct=True)

    def _zeros(*shape: Any, dtype: _DType = float32, device: Any = "cpu") -> _Tensor:
        return _empty(*shape, dtype=dtype, device=device)

    def _ones(*shape: Any, dtype: _DType = float32, device: Any = "cpu") -> _Tensor:
        shp = _norm_shape(shape)
        return _wrap_array(np.ones(shp, dtype=np.float32), dtype, device)

    def _full(
        shape: Any, fill_value: Any, *, dtype: _DType = int64, device: Any = "cpu"
    ) -> _Tensor:
        shp = _norm_shape((shape,))
        return _wrap_array(np.full(shp, fill_value), dtype, device)

    def _zeros_like(t: _Tensor) -> _Tensor:
        return _zeros(t.shape, dtype=t.dtype, device=t.device)

    def _ones_like(t: _Tensor) -> _Tensor:
        return _ones(t.shape, dtype=t.dtype, device=t.device)

    def _full_like(t: _Tensor, fill_value: Any) -> _Tensor:
        return _full(t.shape, fill_value, dtype=t.dtype, device=t.device)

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
        return _wrap_array(arr, dtype, device)

    def _as_tensor(data: Any, dtype: _DType | None = None, device: Any = None) -> _Tensor:
        if isinstance(data, _Tensor):
            return data.to(dtype=dtype or data.dtype, device=device or data.device)
        return _tensor(data, dtype=dtype, device=device or "cpu")

    def _arange(n: int, *, dtype: _DType = int64, device: Any = "cpu") -> _Tensor:
        return _wrap_array(np.arange(n, dtype=np.int64), dtype, device)

    def _cat(tensors: list[_Tensor], dim: int = 0) -> _Tensor:
        first = tensors[0]
        arrs = [t.to(dtype=first.dtype)._arr for t in tensors]
        return _Tensor(
            np.ascontiguousarray(np.concatenate(arrs, axis=dim)),
            first.dtype,
            first.device,
            _direct=True,
        )

    def _stack(tensors: list[_Tensor], dim: int = 0) -> _Tensor:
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
        out_dt = _infer_result_dtype(x_t.dtype, y_t.dtype)
        if x_t.dtype is out_dt and y_t.dtype is out_dt:
            res_raw = np.where(cond._arr.astype(np.bool_), x_t._arr, y_t._arr)
            return _Tensor(np.ascontiguousarray(res_raw), out_dt, x_t.device, _direct=True)
        res = np.where(cond._arr.astype(np.bool_), _to_logical_numpy(x_t), _to_logical_numpy(y_t))
        return _wrap_array(res, out_dt, x_t.device)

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
        if a.dtype.is_bf16:
            a_nan = ((a._arr & np.uint16(0x7F80)) == np.uint16(0x7F80)) & (
                (a._arr & np.uint16(0x007F)) != 0
            )
            b_nan = ((b._arr & np.uint16(0x7F80)) == np.uint16(0x7F80)) & (
                (b._arr & np.uint16(0x007F)) != 0
            )
            if np.any(a_nan) or np.any(b_nan):
                return False
            # Handle +0.0 (0x0000) == -0.0 (0x8000) per IEEE-754 torch.equal semantics
            a_norm = np.where(a._arr == np.uint16(0x8000), np.uint16(0x0000), a._arr)
            b_norm = np.where(b._arr == np.uint16(0x8000), np.uint16(0x0000), b._arr)
            return bool(np.array_equal(a_norm, b_norm))
        return bool(np.array_equal(_to_logical_numpy(a), _to_logical_numpy(b)))

    def _allclose(a: _Tensor, b: _Tensor, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        return bool(np.allclose(_to_logical_numpy(a), _to_logical_numpy(b), rtol=rtol, atol=atol))

    def _isfinite(a: _Tensor) -> _Tensor:
        res = np.isfinite(_to_logical_numpy(a))
        return _Tensor(np.ascontiguousarray(res, dtype=np.bool_), bool_dt, a.device, _direct=True)

    def _clamp(a: _Tensor, min: Any = None, max: Any = None) -> _Tensor:
        return a.clamp(min=min, max=max)

    def _gather(inp: _Tensor, dim: int, index: _Tensor) -> _Tensor:
        return inp.gather(dim, index)

    def _topk(
        inp: _Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True
    ) -> Any:
        del sorted
        arr = _to_logical_numpy(inp)
        order = np.argsort(-arr if largest else arr, axis=dim, kind="stable")
        idx = np.take(order, np.arange(k), axis=dim)
        vals = np.take_along_axis(arr, idx, axis=dim)
        return SimpleNamespace(
            values=_wrap_array(vals, inp.dtype, inp.device),
            indices=_wrap_array(idx, int64, inp.device),
        )

    def _bincount(inp: _Tensor, minlength: int = 0) -> _Tensor:
        cnt = np.bincount(inp._arr.astype(np.int64).reshape(-1), minlength=minlength)
        return _wrap_array(cnt, int64, inp.device)

    def _linear(x: _Tensor, w: _Tensor, b: _Tensor | None = None) -> _Tensor:
        x_np = _to_logical_numpy(x).astype(np.float32)
        w_np = _to_logical_numpy(w).astype(np.float32)
        y_np = np.matmul(x_np, w_np.T)
        if b is not None:
            y_np = y_np + _to_logical_numpy(b).astype(np.float32)
        return _wrap_array(y_np, x.dtype, x.device)

    def _embedding(ids: _Tensor, weight: _Tensor) -> _Tensor:
        flat = ids._arr.astype(np.int64)
        out = weight._arr[flat]
        return _Tensor(np.ascontiguousarray(out), weight.dtype, weight.device, _direct=True)

    fake.empty = _empty  # type: ignore[attr-defined]
    fake.zeros = _zeros  # type: ignore[attr-defined]
    fake.ones = _ones  # type: ignore[attr-defined]
    fake.full = _full  # type: ignore[attr-defined]
    fake.zeros_like = _zeros_like  # type: ignore[attr-defined]
    fake.ones_like = _ones_like  # type: ignore[attr-defined]
    fake.full_like = _full_like  # type: ignore[attr-defined]
    fake.tensor = _tensor  # type: ignore[attr-defined]
    fake.as_tensor = _as_tensor  # type: ignore[attr-defined]
    fake.arange = _arange  # type: ignore[attr-defined]
    fake.cat = _cat  # type: ignore[attr-defined]
    fake.stack = _stack  # type: ignore[attr-defined]
    fake.where = _where  # type: ignore[attr-defined]
    fake.cumsum = _cumsum  # type: ignore[attr-defined]
    fake.repeat_interleave = _repeat_interleave  # type: ignore[attr-defined]
    fake.equal = _equal  # type: ignore[attr-defined]
    fake.allclose = _allclose  # type: ignore[attr-defined]
    fake.isfinite = _isfinite  # type: ignore[attr-defined]
    fake.clamp = _clamp  # type: ignore[attr-defined]
    fake.gather = _gather  # type: ignore[attr-defined]
    fake.topk = _topk  # type: ignore[attr-defined]
    fake.bincount = _bincount  # type: ignore[attr-defined]

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _Module  # type: ignore[attr-defined]
    nn_mod.Parameter = _Parameter  # type: ignore[attr-defined]
    func_mod = types.ModuleType("torch.nn.functional")
    func_mod.linear = _linear  # type: ignore[attr-defined]
    func_mod.embedding = _embedding  # type: ignore[attr-defined]
    nn_mod.functional = func_mod  # type: ignore[attr-defined]
    fake.nn = nn_mod  # type: ignore[attr-defined]

    fake.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        is_current_stream_capturing=lambda: False,
    )
    fake.compiler = SimpleNamespace(is_compiling=lambda: False)  # type: ignore[attr-defined]
    fake.ops = SimpleNamespace(bitloom=SimpleNamespace())  # type: ignore[attr-defined]
    return fake


def _get_torch_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Provide real `torch` if installed, else bit-exact NumPy-backed `torch` shim."""
    if _HAS_REAL_TORCH:
        import torch  # noqa: PLC0415

        return torch
    fake_torch = _build_bit_exact_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch.nn.functional)
    return fake_torch


def _make_synthetic_escape_packed(
    torch_mod: Any,
    n_rows: int,
    k_cols: int,
    *,
    logical_bits: int = 7,
    escape_value_bits: int = 6,
    k_group: int = 256,
    input_scale: Any = None,
    seed: int = 0,
) -> Any:
    from bitloom_kernels.escape_int6 import pack_escape_int6_for_gpu  # noqa: PLC0415

    rng = np.random.default_rng(10_000 + seed)
    inner = rng.integers(-7, 8, size=(n_rows, k_cols), dtype=np.int8)
    is_esc = rng.random((n_rows, k_cols)) < 0.18
    if escape_value_bits == 6 and logical_bits == 7:
        lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int8)
        esc_vals = lut[rng.integers(0, len(lut), size=(n_rows, k_cols))]
    elif escape_value_bits == 6 and logical_bits == 6:
        esc_pool = np.asarray(list(range(-32, -7)) + list(range(8, 32)), dtype=np.int8)
        esc_vals = esc_pool[rng.integers(0, len(esc_pool), size=(n_rows, k_cols))]
    else:
        max_q = (1 << (logical_bits - 1)) - 1
        esc_pool = np.asarray(list(range(-max_q, -7)) + list(range(8, max_q + 1)), dtype=np.int8)
        esc_vals = esc_pool[rng.integers(0, len(esc_pool), size=(n_rows, k_cols))]
    q_np = np.where(is_esc, esc_vals, inner).astype(np.int8)
    rs_np = (rng.random(n_rows, dtype=np.float32) * 0.03 + 0.01).astype(np.float32)

    q_t = torch_mod.tensor(q_np, dtype=torch_mod.int8)
    rs_t = torch_mod.tensor(rs_np, dtype=torch_mod.float32)
    isc_t = None
    if input_scale is not None:
        isc_t = (
            input_scale
            if isinstance(input_scale, torch_mod.Tensor)
            else torch_mod.tensor(input_scale, dtype=torch_mod.bfloat16)
        )
    return pack_escape_int6_for_gpu(
        q_t,
        rs_t,
        logical_bits=logical_bits,
        k_group=k_group,
        input_scale=isc_t,
        escape_value_bits=escape_value_bits,
    )


def _feed_offline_escape_shard(
    layer: Any,
    packed: Any,
    *,
    shard_id: Any = None,
    include_input_scale: bool = True,
    override_tensors: dict[str, Any] | None = None,
    reverse_order: bool = False,
) -> None:
    params = dict(layer.named_parameters())
    overrides = override_tensors or {}
    items: list[tuple[str, Any]] = [
        (TENSOR_SUFFIX_MAIN_PLANE, overrides.get(TENSOR_SUFFIX_MAIN_PLANE, packed.main_plane)),
        (
            TENSOR_SUFFIX_BLOCK_OFFSETS,
            overrides.get(TENSOR_SUFFIX_BLOCK_OFFSETS, packed.block_escape_offsets),
        ),
        (
            TENSOR_SUFFIX_ESCAPE_VALUES,
            overrides.get(TENSOR_SUFFIX_ESCAPE_VALUES, packed.escape_values),
        ),
        (TENSOR_SUFFIX_ROW_SCALE, overrides.get(TENSOR_SUFFIX_ROW_SCALE, packed.row_scale)),
    ]
    if include_input_scale:
        sc = overrides.get(TENSOR_SUFFIX_INPUT_SCALE, packed.input_scale)
        if sc is not None:
            items.append((TENSOR_SUFFIX_INPUT_SCALE, sc))
    if reverse_order:
        items = list(reversed(items))

    for suffix, tensor in items:
        p = params[suffix]
        if shard_id is None:
            p.weight_loader(p, tensor.clone())
        else:
            p.weight_loader(p, tensor.clone(), shard_id)


def _build_qkv_shell(
    torch_mod: Any,
    *,
    hidden_size: int = 256,
    head_size: int = 32,
    total_heads: int = 4,
    total_kv_heads: int = 2,
    tp_rank: int = 0,
    tp_size: int = 1,
    escape_value_bits: int = 6,
    logical_bits: int = 7,
) -> Any:
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415

    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6,
        logical_bits=logical_bits,
        k_group=256,
        escape_value_bits=escape_value_bits,
    )

    class _SimQKV(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.head_size = head_size
            self.v_head_size = head_size
            self.total_num_heads = total_heads
            self.total_num_kv_heads = total_kv_heads
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.num_heads = total_heads // tp_size
            self.num_kv_heads = max(1, total_kv_heads // tp_size)
            self.num_kv_head_replicas = max(1, tp_size // total_kv_heads)
            self.output_sizes = [
                self.num_heads * head_size * tp_size,
                self.num_kv_heads * head_size * tp_size,
                self.num_kv_heads * head_size * tp_size,
            ]
            part_sizes = [s // tp_size for s in self.output_sizes]
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="layers.0.self_attn.qkv_proj", online_packing=False, k_group=256
            )
            self.quant_method.create_weights(
                self,
                input_size_per_partition=hidden_size,
                output_partition_sizes=part_sizes,
                input_size=hidden_size,
                output_size=sum(self.output_sizes),
                params_dtype=torch_mod.bfloat16,
            )

    return _SimQKV()


def _build_merged_col_shell(
    torch_mod: Any,
    *,
    in_features: int = 256,
    output_sizes: list[int] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    escape_value_bits: int = 6,
) -> Any:
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415

    eff_sizes = output_sizes or [128, 128]
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6,
        logical_bits=7,
        k_group=256,
        escape_value_bits=escape_value_bits,
    )

    class _SimMergedCol(torch_mod.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_size = in_features
            self.output_sizes = list(eff_sizes)
            self.output_size = sum(eff_sizes)
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="layers.0.mlp.gate_up_proj", online_packing=False, k_group=256
            )
            self.quant_method.create_weights(
                self,
                input_size_per_partition=in_features,
                output_partition_sizes=[s // tp_size for s in eff_sizes],
                input_size=in_features,
                output_size=sum(eff_sizes),
                params_dtype=torch_mod.bfloat16,
            )

    return _SimMergedCol()


# ---------------------------------------------------------------------------
# 0. Zero top-level heavy import contract
# ---------------------------------------------------------------------------


def test_w081_zero_top_level_torch_import() -> None:
    import bitloom_vllm  # noqa: F401
    import bitloom_vllm.linear  # noqa: F401
    import bitloom_vllm.weight_loader  # noqa: F401

    if not _HAS_REAL_TORCH:
        assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# 1. P0 `weight_loader.py` — fused `input_scale` BF16 exact equality & guards
# ---------------------------------------------------------------------------


def test_w081_p0_fused_input_scale_rejects_9x_small_scale_and_1ulp_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    k_dim = 256
    sc_q = torch_env.full((k_dim,), 0.0001, dtype=torch_env.bfloat16)
    sc_k = torch_env.full((k_dim,), 0.0009, dtype=torch_env.bfloat16)
    sc_v = torch_env.full((k_dim,), 0.0001, dtype=torch_env.bfloat16)

    pq = _make_synthetic_escape_packed(torch_env, 128, k_dim, input_scale=sc_q, seed=1)
    pk = _make_synthetic_escape_packed(torch_env, 64, k_dim, input_scale=sc_k, seed=2)
    pv = _make_synthetic_escape_packed(torch_env, 64, k_dim, input_scale=sc_v, seed=3)

    from bitloom_vllm.weight_loader import finalize_offline_escape_weights  # noqa: PLC0415

    # 1) Audit counterexample: 0.0001 vs 0.0009 (diff=0.0008 < old atol=1e-3, 9x ratio / 88.9% err)
    qkv_bad = _build_qkv_shell(torch_env)
    _feed_offline_escape_shard(qkv_bad, pq, shard_id="q")
    _feed_offline_escape_shard(qkv_bad, pk, shard_id="k")
    _feed_offline_escape_shard(qkv_bad, pv, shard_id="v")
    with pytest.raises(ValueError, match="incompatible BF16 input_scale"):
        finalize_offline_escape_weights(qkv_bad)
    # Multi-shard fallback preserves each shard's exact BF16 input_scale without merging/corrupting.
    qkv_bad.quant_method.process_weights_after_loading(qkv_bad)
    assert qkv_bad.bitloom_main_plane is None
    assert qkv_bad._bitloom_multi_shard_count == 3
    assert torch_env.equal(qkv_bad.bitloom_shard_0_input_scale, sc_q)
    assert torch_env.equal(qkv_bad.bitloom_shard_1_input_scale, sc_k)
    assert torch_env.equal(qkv_bad.bitloom_shard_2_input_scale, sc_v)

    # 2) Single BF16 ULP discrepancy on a single channel in Gate-Up MergedColumnParallelLinear
    sc_gate = torch_env.full((k_dim,), 1.0, dtype=torch_env.bfloat16)
    sc_up_u16 = sc_gate.view(torch_env.uint16).clone()
    sc_up_u16[137] = sc_up_u16[137] + 1  # +1 BF16 ULP (1.0 -> 1.0078125)
    sc_up = sc_up_u16.view(torch_env.bfloat16)
    p_gate = _make_synthetic_escape_packed(torch_env, 128, k_dim, input_scale=sc_gate, seed=4)
    p_up = _make_synthetic_escape_packed(torch_env, 128, k_dim, input_scale=sc_up, seed=5)
    gu_bad = _build_merged_col_shell(torch_env)
    _feed_offline_escape_shard(gu_bad, p_gate, shard_id=0)
    _feed_offline_escape_shard(gu_bad, p_up, shard_id=1)
    with pytest.raises(ValueError, match="incompatible BF16 input_scale"):
        finalize_offline_escape_weights(gu_bad)
    gu_bad.quant_method.process_weights_after_loading(gu_bad)
    assert gu_bad.bitloom_main_plane is None
    assert gu_bad._bitloom_multi_shard_count == 2
    assert gu_bad.bitloom_shard_0_input_scale is None  # exact all-ones collapsed cleanly
    assert torch_env.equal(gu_bad.bitloom_shard_1_input_scale, sc_up)

    # 3) Exact BF16 match succeeds and preserves exact BF16 scale
    pk_match = _make_synthetic_escape_packed(torch_env, 64, k_dim, input_scale=sc_q.clone(), seed=2)
    qkv_ok = _build_qkv_shell(torch_env)
    _feed_offline_escape_shard(qkv_ok, pq, shard_id="q")
    _feed_offline_escape_shard(qkv_ok, pk_match, shard_id="k")
    _feed_offline_escape_shard(qkv_ok, pv, shard_id="v")
    qkv_ok.quant_method.process_weights_after_loading(qkv_ok)
    assert torch_env.equal(qkv_ok.bitloom_input_scale, sc_q)


def test_w081_p0_input_scale_length_finiteness_positivity_and_all_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415

    k_dim = 256
    valid_sc = torch_env.full((k_dim,), 0.75, dtype=torch_env.bfloat16)
    base_q = _make_synthetic_escape_packed(torch_env, 128, k_dim, input_scale=valid_sc, seed=11)
    base_k = _make_synthetic_escape_packed(torch_env, 64, k_dim, input_scale=valid_sc, seed=12)
    base_v = _make_synthetic_escape_packed(torch_env, 64, k_dim, input_scale=None, seed=13)

    from bitloom_vllm.weight_loader import finalize_offline_escape_weights  # noqa: PLC0415

    # 1) All-or-none: single-tensor fusion rejects partial scale; multi-shard preserves per-shard.
    qkv_partial = _build_qkv_shell(torch_env)
    _feed_offline_escape_shard(qkv_partial, base_q, shard_id="q")
    _feed_offline_escape_shard(qkv_partial, base_k, shard_id="k")
    _feed_offline_escape_shard(qkv_partial, base_v, shard_id="v", include_input_scale=False)
    with pytest.raises(ValueError, match="inconsistent input_scale presence"):
        finalize_offline_escape_weights(qkv_partial)
    qkv_partial.quant_method.process_weights_after_loading(qkv_partial)
    assert qkv_partial.bitloom_main_plane is None
    assert qkv_partial._bitloom_multi_shard_count == 3
    assert torch_env.equal(qkv_partial.bitloom_shard_0_input_scale, valid_sc)
    assert torch_env.equal(qkv_partial.bitloom_shard_1_input_scale, valid_sc)
    assert qkv_partial.bitloom_shard_2_input_scale is None

    # 2) Invalid input_scale vectors: wrong length, 2D shape, 0, negative, NaN, Inf, BF16 underflow
    bad_scales: list[tuple[Any, str]] = [
        (torch_env.full((k_dim - 1,), 0.5, dtype=torch_env.float32), "!= local K"),
        (torch_env.full((1, k_dim), 0.5, dtype=torch_env.float32), "must be 1D"),
        (torch_env.zeros((k_dim,), dtype=torch_env.float32), "strictly positive"),
        (torch_env.full((k_dim,), -0.25, dtype=torch_env.float32), "strictly positive"),
        (torch_env.full((k_dim,), float("nan"), dtype=torch_env.float32), "NaN or Inf"),
        (torch_env.full((k_dim,), float("inf"), dtype=torch_env.float32), "NaN or Inf"),
        # Positive in FP32 (1e-42 > 0) but underflows to 0.0 in BF16!
        (torch_env.full((k_dim,), 1e-42, dtype=torch_env.float32), "underflowed"),
    ]
    for bad_sc, expected_msg in bad_scales:
        qkv_bad = _build_qkv_shell(torch_env)
        with pytest.raises(ValueError, match=expected_msg):
            _feed_offline_escape_shard(
                qkv_bad,
                base_q,
                shard_id="q",
                override_tensors={TENSOR_SUFFIX_INPUT_SCALE: bad_sc},
            )

    # 3) RowParallel TP=2 wrong global input_scale length != k_total
    spec = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=6
    )

    class _SimRowParallelLinearTP2(torch_env.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_size = 512
            self.output_size = 128
            self.tp_rank = 1
            self.tp_size = 2
            self.quant_method = BitLoomLinearMethod(
                None, spec, prefix="layers.0.mlp.down_proj", online_packing=False, k_group=256
            )
            self.quant_method.create_weights(
                self, 256, [128], 512, 128, params_dtype=torch_env.bfloat16
            )

    row_tp2 = _SimRowParallelLinearTP2()
    p_row = _make_synthetic_escape_packed(
        torch_env,
        128,
        512,
        input_scale=torch_env.full((512,), 0.8, dtype=torch_env.bfloat16),
        seed=14,
    )
    with pytest.raises(ValueError, match="k_total"):
        _feed_offline_escape_shard(
            row_tp2,
            p_row,
            override_tensors={
                TENSOR_SUFFIX_INPUT_SCALE: torch_env.full((256,), 0.8, dtype=torch_env.bfloat16)
            },
        )


# ---------------------------------------------------------------------------
# 2. P0 `weight_loader.py` — `esc6/esc8` consistency & `block_offsets` guards
# ---------------------------------------------------------------------------


def test_w081_p0_esc6_esc8_state_persistence_and_mixed_shard_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    from bitloom_vllm.weight_loader import (  # noqa: PLC0415
        finalize_offline_escape_weights,
        register_offline_escape_parameters,
    )

    # Invalid escape_value_bits rejected immediately
    dummy = torch_env.nn.Module()
    with pytest.raises(ValueError, match="escape_value_bits"):
        register_offline_escape_parameters(
            dummy,
            prefix="bad_ev",
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=256,
            output_size=128,
            k_group=256,
            logical_bits=7,
            extra_weight_attrs={},
            escape_value_bits=5,
        )

    # Verify OfflineEscapeLoadState stores escape_value_bits=6 vs 8
    qkv_esc6 = _build_qkv_shell(torch_env, escape_value_bits=6)
    assert qkv_esc6._bitloom_offline_state.escape_value_bits == 6
    qkv_esc8 = _build_qkv_shell(torch_env, escape_value_bits=8)
    assert qkv_esc8._bitloom_offline_state.escape_value_bits == 8

    pq_6 = _make_synthetic_escape_packed(torch_env, 128, 256, escape_value_bits=6, seed=21)
    pk_8 = _make_synthetic_escape_packed(torch_env, 64, 256, escape_value_bits=8, seed=22)
    pv_6 = _make_synthetic_escape_packed(torch_env, 64, 256, escape_value_bits=6, seed=23)

    # Q=esc6 (uint8), K=esc8 (int8), V=esc6 (uint8) -> K rejected immediately at weight_loader!
    _feed_offline_escape_shard(qkv_esc6, pq_6, shard_id="q")
    with pytest.raises(ValueError, match="mismatches expected escape_value_bits=6"):
        _feed_offline_escape_shard(qkv_esc6, pk_8, shard_id="k")

    # Conversely, esc6 (uint8) fed into esc8 layer -> rejected immediately!
    with pytest.raises(ValueError, match="mismatches expected escape_value_bits=8"):
        _feed_offline_escape_shard(qkv_esc8, pq_6, shard_id="q")

    # White-box defense-in-depth: even if staged slots were manually tampered to mix uint8 & int8,
    # finalize_offline_escape_weights still blocks mixed esc6/esc8 fusion!
    pk_6 = _make_synthetic_escape_packed(torch_env, 64, 256, escape_value_bits=6, seed=24)
    qkv_tampered = _build_qkv_shell(torch_env, escape_value_bits=6)
    _feed_offline_escape_shard(qkv_tampered, pq_6, shard_id="q")
    _feed_offline_escape_shard(qkv_tampered, pk_6, shard_id="k")
    _feed_offline_escape_shard(qkv_tampered, pv_6, shard_id="v")
    qkv_tampered._bitloom_offline_state.slots["k"].escape_values = pk_8.escape_values
    with pytest.raises(ValueError, match="mismatches expected escape_value_bits=6"):
        finalize_offline_escape_weights(qkv_tampered)


def test_w081_p0_block_offsets_monotonicity_step_and_length_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    from bitloom_vllm.weight_loader import (  # noqa: PLC0415
        _KSliceSpec,
        _slice_escape_k_blocks_bo_ev,
        _slice_escape_rows_bo_ev,
    )

    # 1 row, 3 K-blocks (k_group=256, K=768) -> expected length = 1 * 3 + 1 = 4
    ev_10_esc8 = torch_env.zeros((10,), dtype=torch_env.int8)
    k_spec = _KSliceSpec(k_start=0, k_count=512, k_total=768, k_group=256, out_features=1)

    # 1) Non-monotonic backward step [0, 8, 3, 10] (audit counterexample: row end - start = 10 >= 0)
    bo_non_mono = torch_env.tensor([0, 8, 3, 10], dtype=torch_env.uint32)
    with pytest.raises(ValueError, match="non-monotonic|step range"):
        _slice_escape_rows_bo_ev(bo_non_mono, ev_10_esc8, 0, 1, 3, "cpu", k_group=256, n_total=1)
    with pytest.raises(ValueError, match="non-monotonic|step range"):
        _slice_escape_k_blocks_bo_ev(bo_non_mono, ev_10_esc8, k_spec, "cpu")

    # 2) bo[0] != 0
    bo_nonzero_start = torch_env.tensor([2, 5, 8, 10], dtype=torch_env.uint32)
    with pytest.raises(ValueError, match=r"block_escape_offsets\[0\] must be 0"):
        _slice_escape_rows_bo_ev(
            bo_nonzero_start, ev_10_esc8, 0, 1, 3, "cpu", k_group=256, n_total=1
        )
    with pytest.raises(ValueError, match=r"block_escape_offsets\[0\] must be 0"):
        _slice_escape_k_blocks_bo_ev(bo_nonzero_start, ev_10_esc8, k_spec, "cpu")

    # 3) Step exceeding k_group (257 > 256)
    ev_300_esc8 = torch_env.zeros((300,), dtype=torch_env.int8)
    bo_step_too_big = torch_env.tensor([0, 257, 280, 300], dtype=torch_env.uint32)
    with pytest.raises(ValueError, match="step range"):
        _slice_escape_rows_bo_ev(
            bo_step_too_big, ev_300_esc8, 0, 1, 3, "cpu", k_group=256, n_total=1
        )
    with pytest.raises(ValueError, match="step range"):
        _slice_escape_k_blocks_bo_ev(bo_step_too_big, ev_300_esc8, k_spec, "cpu")

    # 4) Wrong length != N * ceil(K / k_group) + 1
    bo_wrong_len = torch_env.tensor([0, 4, 10], dtype=torch_env.uint32)  # len=3 != 4
    with pytest.raises(ValueError, match="length"):
        _slice_escape_rows_bo_ev(bo_wrong_len, ev_10_esc8, 0, 1, 3, "cpu", k_group=256, n_total=1)
    with pytest.raises(ValueError, match="length"):
        _slice_escape_k_blocks_bo_ev(bo_wrong_len, ev_10_esc8, k_spec, "cpu")

    # 5) Corrupt esc6 byte length vs expected_esc6_bytes(total_esc)
    bo_valid = torch_env.tensor([0, 4, 7, 10], dtype=torch_env.uint32)  # 10 esc6 -> 8 bytes aligned
    ev_bad_esc6 = torch_env.zeros((7,), dtype=torch_env.uint8)
    with pytest.raises(ValueError, match="escape_values length"):
        _slice_escape_rows_bo_ev(bo_valid, ev_bad_esc6, 0, 1, 3, "cpu", k_group=256, n_total=1)


# ---------------------------------------------------------------------------
# 3. P1 `weight_loader.py` — `TP=1` zero-unpack fast path
# ---------------------------------------------------------------------------


def test_w081_p1_tp1_zero_unpack_fast_path_and_tp2_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    import bitloom_vllm.weight_loader as wl_mod  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import unpack_escape_int6_from_gpu  # noqa: PLC0415
    from bitloom_vllm.linear import BitLoomLinearMethod  # noqa: PLC0415

    packed_col = _make_synthetic_escape_packed(
        torch_env, 128, 512, escape_value_bits=6, logical_bits=7, seed=31
    )
    packed_qkv_prefused = _make_synthetic_escape_packed(
        torch_env, 256, 256, escape_value_bits=6, logical_bits=7, seed=32
    )
    packed_gu_prefused = _make_synthetic_escape_packed(
        torch_env, 256, 256, escape_value_bits=6, logical_bits=7, seed=33
    )

    spec6 = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=6
    )

    class _SimColumnParallelLinearTP1(torch_env.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_size = 512
            self.output_size = 128
            self.tp_rank = 0
            self.tp_size = 1
            self.quant_method = BitLoomLinearMethod(
                None, spec6, prefix="col_tp1", online_packing=False, k_group=256
            )
            self.quant_method.create_weights(
                self, 512, [128], 512, 128, params_dtype=torch_env.bfloat16
            )

    class _SimRowParallelLinearTP1(torch_env.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_size = 512
            self.output_size = 128
            self.tp_rank = 0
            self.tp_size = 1
            self.quant_method = BitLoomLinearMethod(
                None, spec6, prefix="row_tp1", online_packing=False, k_group=256
            )
            self.quant_method.create_weights(
                self, 512, [128], 512, 128, params_dtype=torch_env.bfloat16
            )

    # Poison decode/encode/unpack/pack: TP=1 MUST invoke NONE of them (0 decode -> encode)!
    with (
        mock.patch.object(
            wl_mod, "_decode_escape_stream", side_effect=AssertionError("unexpected decode")
        ),
        mock.patch.object(
            wl_mod, "_encode_escape_stream", side_effect=AssertionError("unexpected encode")
        ),
        mock.patch.object(
            wl_mod, "_unpack_codes_6bit_torch", side_effect=AssertionError("unexpected unpack6")
        ),
        mock.patch.object(
            wl_mod, "_pack_codes_6bit_torch", side_effect=AssertionError("unexpected pack6")
        ),
    ):
        # Direct full-K slice fast path check
        full_k_spec = wl_mod._KSliceSpec(
            k_start=0, k_count=512, k_total=512, k_group=256, out_features=128
        )
        bo_k, ev_k = wl_mod._slice_escape_k_blocks_bo_ev(
            packed_col.block_escape_offsets, packed_col.escape_values, full_k_spec, "cpu"
        )
        assert torch_env.equal(bo_k, packed_col.block_escape_offsets)
        assert torch_env.equal(ev_k, packed_col.escape_values)

        # 1) ColumnParallel TP=1
        col1 = _SimColumnParallelLinearTP1()
        _feed_offline_escape_shard(col1, packed_col, reverse_order=True)
        col1.quant_method.process_weights_after_loading(col1)

        # 2) RowParallel TP=1
        row1 = _SimRowParallelLinearTP1()
        _feed_offline_escape_shard(row1, packed_col)
        row1.quant_method.process_weights_after_loading(row1)

        # 3) Pre-fused QKVParallelLinear TP=1 (shard_id=None: previously 4x decode + 4x encode!)
        qkv1 = _build_qkv_shell(torch_env, tp_size=1, escape_value_bits=6)
        _feed_offline_escape_shard(qkv1, packed_qkv_prefused, shard_id=None)
        qkv1.quant_method.process_weights_after_loading(qkv1)

        # 4) Pre-fused MergedColumnParallelLinear TP=1 (shard_id=None)
        gu1 = _build_merged_col_shell(torch_env, tp_size=1, escape_value_bits=6)
        _feed_offline_escape_shard(gu1, packed_gu_prefused, shard_id=None)
        gu1.quant_method.process_weights_after_loading(gu1)

    # Verify bit-exact reconstruction against reference unpacked weights
    w_col_ref = unpack_escape_int6_from_gpu(packed_col, dequantize=True)
    assert torch_env.equal(
        col1.quant_method.dequantize_weight(col1), w_col_ref.to(torch_env.bfloat16)
    )
    assert torch_env.equal(
        row1.quant_method.dequantize_weight(row1), w_col_ref.to(torch_env.bfloat16)
    )

    w_qkv_ref = unpack_escape_int6_from_gpu(packed_qkv_prefused, dequantize=True)
    assert torch_env.equal(
        qkv1.quant_method.dequantize_weight(qkv1), w_qkv_ref.to(torch_env.bfloat16)
    )

    # Also verify TP=2 partial slice still decodes/re-encodes accurately
    qkv_tp2_r0 = _build_qkv_shell(torch_env, tp_rank=0, tp_size=2, escape_value_bits=6)
    qkv_tp2_r1 = _build_qkv_shell(torch_env, tp_rank=1, tp_size=2, escape_value_bits=6)
    for mod in (qkv_tp2_r0, qkv_tp2_r1):
        _feed_offline_escape_shard(mod, packed_qkv_prefused, shard_id=None)
        mod.quant_method.process_weights_after_loading(mod)
    w_r0 = qkv_tp2_r0.quant_method.dequantize_weight(qkv_tp2_r0)
    w_r1 = qkv_tp2_r1.quant_method.dequantize_weight(qkv_tp2_r1)
    ref_bf16 = w_qkv_ref.to(torch_env.bfloat16)
    # Q=[0:128], K=[128:192], V=[192:256] -> r0=[Q0:64, K0:32, V0:32], r1=[Q64:128, K32:64, V32:64]
    exp_r0 = torch_env.cat([ref_bf16[0:64], ref_bf16[128:160], ref_bf16[192:224]], dim=0)
    exp_r1 = torch_env.cat([ref_bf16[64:128], ref_bf16[160:192], ref_bf16[224:256]], dim=0)
    assert torch_env.equal(w_r0, exp_r0)
    assert torch_env.equal(w_r1, exp_r1)


# ---------------------------------------------------------------------------
# 4. P1 `linear.py` — frozen A-FP8 policy, zero hot-path env reads, observability
# ---------------------------------------------------------------------------


def test_w081_p1_frozen_afp8_policy_zero_hotpath_env_warning_refresh_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    import bitloom_vllm.linear as lin_mod  # noqa: PLC0415
    from bitloom_vllm.linear import (  # noqa: PLC0415
        BitLoomLinearMethod,
        _resolve_layer_afp8_policy,
        _warm_layer_afp8_policy,
        refresh_afp8_policy,
        summarize_afp8_load_policy,
    )

    clear_capability_cache()

    cap_fp8_48 = DeviceCapability(
        compute_capability=(8, 9),
        supports_fp8_tc=True,
        t_bf16_ms=0.12,
        t_fp8_ms=0.03,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=48,
        probe_wall_ms=0.35,
    )
    cap_fp8_24 = DeviceCapability(
        compute_capability=(8, 9),
        supports_fp8_tc=True,
        t_bf16_ms=0.12,
        t_fp8_ms=0.03,
        bf16_to_fp8_ratio=4.0,
        prefill_mode="fp8",
        afp8_min_m=24,
        probe_wall_ms=0.35,
    )
    cap_bf16 = DeviceCapability(
        compute_capability=(8, 6),
        supports_fp8_tc=False,
        t_bf16_ms=0.0,
        t_fp8_ms=0.0,
        bf16_to_fp8_ratio=1.0,
        prefill_mode="bf16",
        afp8_min_m=48,
        probe_wall_ms=0.0,
    )

    # 1) Registration failure logs a single clear WARNING (with reason) and falls back to min_m=0
    caplog.set_level(logging.INFO, logger="bitloom_vllm.linear")
    fail_l1, fail_l2 = SimpleNamespace(), SimpleNamespace()
    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_fp8_48),
        mock.patch(
            "bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered",
            side_effect=RuntimeError("missing sm89 fatbin"),
        ),
    ):
        assert _resolve_layer_afp8_policy(fail_l1, "cuda:0") == 0
        assert _warm_layer_afp8_policy(fail_l2, "cuda:0") == 0

    assert fail_l1._bitloom_afp8_min_m == 0
    assert fail_l2._bitloom_afp8_min_m == 0
    assert fail_l1._bitloom_afp8_policy[0][0] == capability_cache_epoch()
    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warn_msgs) == 1
    assert "RuntimeError: missing sm89 fatbin" in warn_msgs[0]
    assert "afp8_min_m=0" in warn_msgs[0]

    # 2) Build simulated CUDA esc6 (logical_bits=7), esc8 (escape_value_bits=8), and 6-bit layers
    spec_esc6 = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=6
    )
    spec_esc8 = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=7, k_group=256, escape_value_bits=8
    )
    spec_6bit = LayerFormatSpec(
        primitive=FormatPrimitive.ESCAPE_INT6, logical_bits=6, k_group=256, escape_value_bits=6
    )

    p_esc6 = _make_synthetic_escape_packed(
        torch_env, 64, 256, logical_bits=7, escape_value_bits=6, seed=41
    ).to("cuda:0")
    p_esc8 = _make_synthetic_escape_packed(
        torch_env, 64, 256, logical_bits=7, escape_value_bits=8, seed=42
    ).to("cuda:0")
    p_6bit = _make_synthetic_escape_packed(
        torch_env, 64, 256, logical_bits=6, escape_value_bits=6, seed=43
    ).to("cuda:0")

    calls_log: list[tuple[str, int]] = []

    def _fake_afp8_gemm(x_2d: Any, mp: Any, *_args: Any, **_kwargs: Any) -> Any:
        calls_log.append(("afp8", int(x_2d.shape[0])))
        return torch_env.zeros(
            (int(x_2d.shape[0]), int(mp.shape[0])), dtype=torch_env.bfloat16, device=x_2d.device
        )

    def _fake_esc6_wxa16(x_2d: Any, mp: Any, *_args: Any) -> Any:
        calls_log.append(("esc6_wxa16", int(x_2d.shape[0])))
        return torch_env.zeros(
            (int(x_2d.shape[0]), int(mp.shape[0])), dtype=torch_env.bfloat16, device=x_2d.device
        )

    def _fake_esc8_wxa16(x_2d: Any, mp: Any, *_args: Any) -> Any:
        calls_log.append(("esc8_wxa16", int(x_2d.shape[0])))
        return torch_env.zeros(
            (int(x_2d.shape[0]), int(mp.shape[0])), dtype=torch_env.bfloat16, device=x_2d.device
        )

    fake_ops_ns = SimpleNamespace(
        escape_int6_esc6_gemm=_fake_esc6_wxa16,
        escape_int6_gemm=_fake_esc8_wxa16,
    )

    model = torch_env.nn.Module()
    model.l_esc6_a = torch_env.nn.Module()
    model.l_esc6_b = torch_env.nn.Module()
    model.l_esc8 = torch_env.nn.Module()
    model.l_6bit = torch_env.nn.Module()

    m_esc6 = BitLoomLinearMethod(None, spec_esc6, prefix="esc6", online_packing=False)
    m_esc8 = BitLoomLinearMethod(None, spec_esc8, prefix="esc8", online_packing=False)
    m_6bit = BitLoomLinearMethod(None, spec_6bit, prefix="esc6_6bit", online_packing=False)

    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_fp8_48),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered"),
        mock.patch.object(lin_mod, "_ensure_cuda_ops_registered"),
    ):
        m_esc6.load_prepacked_weights(model.l_esc6_a, p_esc6)
        m_esc6.load_prepacked_weights(model.l_esc6_b, p_esc6)
        m_esc8.load_prepacked_weights(model.l_esc8, p_esc8)
        m_6bit.load_prepacked_weights(model.l_6bit, p_6bit)

        assert model.l_esc6_a._bitloom_is_esc6 is True
        assert model.l_esc6_a._bitloom_logical_bits == 7
        assert model.l_esc6_a._bitloom_afp8_min_m == 48
        assert model.l_esc8._bitloom_is_esc6 is False
        assert model.l_esc8._bitloom_afp8_min_m == 0
        assert model.l_6bit._bitloom_is_esc6 is True
        assert model.l_6bit._bitloom_afp8_min_m == 0

        # Observability summary check
        caplog.clear()
        summary = summarize_afp8_load_policy(model, device="cuda:0", log=True)
        assert summary.prefill_mode == "fp8"
        assert summary.effective_afp8_min_m == 48
        assert summary.esc6_eligible_layers == 2
        assert summary.esc8_excluded_layers == 1
        assert summary.other_excluded_layers == 1
        info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            "prefill_mode=fp8" in msg
            and "effective_afp8_min_m=48" in msg
            and "esc6_eligible_layers=2" in msg
            and "esc8_excluded_layers=1" in msg
            for msg in info_msgs
        )

    # 3) Hot-path forward: ZERO os.environ.get and ZERO probe_device_capability calls!
    x_m32 = torch_env.zeros((32, 256), dtype=torch_env.bfloat16, device="cuda:0")
    x_m48 = torch_env.zeros((48, 256), dtype=torch_env.bfloat16, device="cuda:0")
    x_m128 = torch_env.zeros((128, 256), dtype=torch_env.bfloat16, device="cuda:0")

    with (
        mock.patch.object(
            lin_mod, "escape_int6_esc6_afp8_prefill_gemm", side_effect=_fake_afp8_gemm
        ),
        mock.patch.object(torch_env, "ops", SimpleNamespace(bitloom=fake_ops_ns)),
        mock.patch.object(lin_mod, "_ESCAPE_INT6_OPS_REGISTERED", True),
        mock.patch.object(
            os.environ,
            "get",
            side_effect=AssertionError("hot-path forward() must NOT call os.environ.get!"),
        ),
        mock.patch(
            "bitloom_vllm.linear.probe_device_capability",
            side_effect=AssertionError("hot-path forward() must NOT call probe_device_capability!"),
        ),
    ):
        _ = m_esc6.apply(model.l_esc6_a, x_m32)  # 32 < 48 -> WxA16
        _ = m_esc6.apply(model.l_esc6_a, x_m48)  # 48 >= 48 -> A-FP8
        _ = m_esc8.apply(model.l_esc8, x_m128)  # esc8 -> always WxA16
        _ = m_6bit.apply(model.l_6bit, x_m128)  # 6-bit -> always WxA16

    assert calls_log == [
        ("esc6_wxa16", 32),
        ("afp8", 48),
        ("esc8_wxa16", 128),
        ("esc6_wxa16", 128),
    ]

    # 4) Explicit refresh_afp8_policy(model) lowers threshold to 24 -> M=32 now routes to A-FP8!
    calls_log.clear()
    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_fp8_24),
        mock.patch("bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered"),
    ):
        assert refresh_afp8_policy(model) == 24
    assert model.l_esc6_a._bitloom_afp8_min_m == 24
    assert model.l_esc8._bitloom_afp8_min_m == 0

    with (
        mock.patch.object(
            lin_mod, "escape_int6_esc6_afp8_prefill_gemm", side_effect=_fake_afp8_gemm
        ),
        mock.patch.object(torch_env, "ops", SimpleNamespace(bitloom=fake_ops_ns)),
        mock.patch.object(lin_mod, "_ESCAPE_INT6_OPS_REGISTERED", True),
        mock.patch.object(
            os.environ,
            "get",
            side_effect=AssertionError("hot-path forward() must NOT call os.environ.get!"),
        ),
    ):
        _ = m_esc6.apply(model.l_esc6_a, x_m32)  # 32 >= 24 -> A-FP8!
    assert calls_log == [("afp8", 32)]

    # 5) Epoch invalidation via clear_capability_cache(): lazy apply() refresh ALSO catches op reg
    #    failure cleanly instead of crashing or silently leaving stale min_m=24!
    calls_log.clear()
    clear_capability_cache()
    caplog.clear()
    with (
        mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_fp8_24),
        mock.patch(
            "bitloom_kernels.afp8.ensure_afp8_prefill_ops_registered",
            side_effect=RuntimeError("lazy epoch reg failure"),
        ),
        mock.patch.object(
            lin_mod, "escape_int6_esc6_afp8_prefill_gemm", side_effect=_fake_afp8_gemm
        ),
        mock.patch.object(torch_env, "ops", SimpleNamespace(bitloom=fake_ops_ns)),
        mock.patch.object(lin_mod, "_ESCAPE_INT6_OPS_REGISTERED", True),
    ):
        _ = m_esc6.apply(model.l_esc6_a, x_m48)
    assert model.l_esc6_a._bitloom_afp8_min_m == 0
    assert calls_log == [("esc6_wxa16", 48)]
    assert any("lazy epoch reg failure" in r.getMessage() for r in caplog.records)

    # And refresh to BF16 mode keeps min_m=0 cleanly
    with mock.patch("bitloom_vllm.linear.probe_device_capability", return_value=cap_bf16):
        assert refresh_afp8_policy(model) == 0


# ---------------------------------------------------------------------------
# 5. P1 `linear.py` — non-zero TP rank padded vocab & `uint16` bitmap repack
# ---------------------------------------------------------------------------


def test_w081_p1_nonzero_tp_rank_padded_unpadded_global_vocab_and_uint16_bitmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_env = _get_torch_env(monkeypatch)
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        pack_bitmap_bf16_for_gpu,
        unpack_bitmap_bf16_from_gpu,
    )
    from bitloom_vllm.linear import (  # noqa: PLC0415
        BitLoomEmbeddingMethod,
        _OfflineBitmapStaging,
        _slice_and_pad_offline_bitmap_vocab,
    )

    rng = np.random.default_rng(20261213)
    # Audit exact geometry: total unpadded vocab = 228, TP = 2, padded per-rank out_features = 128
    # Rank 1 owns [128 : 228] (start_idx = 128, shard_size = 100, out_features = 128)
    k_hidden = 256
    global_vocab_np = (rng.standard_normal((228, k_hidden)) * 0.25).astype(np.float32)
    global_vocab_bf16 = torch_env.tensor(global_vocab_np, dtype=torch_env.bfloat16)

    rank1_unpadded_bf16 = global_vocab_bf16[128:228]
    rank1_padded_bf16 = torch_env.cat(
        [
            rank1_unpadded_bf16,
            torch_env.zeros((28, k_hidden), dtype=torch_env.bfloat16),
        ],
        dim=0,
    )

    packed_global = pack_bitmap_bf16_for_gpu(global_vocab_bf16, k_group=256, per_row_dict=True)
    packed_local_unpadded = pack_bitmap_bf16_for_gpu(
        rank1_unpadded_bf16, k_group=256, per_row_dict=True
    )
    packed_local_padded = pack_bitmap_bf16_for_gpu(
        rank1_padded_bf16, k_group=256, per_row_dict=True
    )

    def _to_tensor_dict(p: Any, *, as_uint16_bitmap: bool = False) -> dict[str, Any]:
        bm = p.exp_bitmap.view(torch_env.uint16) if as_uint16_bitmap else p.exp_bitmap
        return {
            TENSOR_SUFFIX_SIGN_MANT: p.sign_mant,
            TENSOR_SUFFIX_EXP_BITMAP: bm,
            TENSOR_SUFFIX_EXP_DICT: p.exp_dict,
            TENSOR_SUFFIX_ESCAPE_EXPS: p.escape_exps,
            TENSOR_SUFFIX_BLOCK_OFFSETS: p.block_escape_offsets,
        }

    # Test ALL 3 valid layouts (local_padded, local_unpadded, global) x BOTH uint32 & uint16 bitmap!
    for as_u16 in (False, True):
        for name, src_packed in (
            ("local_padded", packed_local_padded),
            ("local_unpadded", packed_local_unpadded),
            ("global", packed_global),
        ):
            staging = _OfflineBitmapStaging(
                out_features=128,
                in_features=k_hidden,
                k_group=256,
                start_idx=128,
                shard_size=100,
                output_size_total=256,
                tensors=_to_tensor_dict(src_packed, as_uint16_bitmap=as_u16),
            )
            sliced = _slice_and_pad_offline_bitmap_vocab(staging, "cpu")
            assert sliced.exp_bitmap.dtype == torch_env.uint32
            assert sliced.exp_bitmap.shape == (128, 1, 16), f"Failed shape on {name} u16={as_u16}"
            reconstructed = unpack_bitmap_bf16_from_gpu(sliced)
            assert torch_env.equal(
                reconstructed.view(torch_env.uint16),
                rank1_padded_bf16.view(torch_env.uint16),
            ), f"0-ULP mismatch on layout={name}, as_uint16_bitmap={as_u16}"

    # End-to-end BitLoomEmbeddingMethod offline load on Rank 1 with uint16 bitmap + padding!
    class _Rank1ShardIdx:
        org_vocab_start_index = 128
        org_vocab_end_index = 228

    class _Rank1LMHead(torch_env.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shard_indices = _Rank1ShardIdx()
            self.org_vocab_size = 228
            self.params_dtype = torch_env.bfloat16

    lm_r1 = _Rank1LMHead()
    emb_method = BitLoomEmbeddingMethod(None, prefix="lm_head", online_packing=False, k_group=256)
    emb_method.create_weights(lm_r1, k_hidden, [128], k_hidden, 256, torch_env.bfloat16)
    params_r1 = dict(lm_r1.named_parameters())
    for suf, t in _to_tensor_dict(packed_local_unpadded, as_uint16_bitmap=True).items():
        p = params_r1[suf]
        p.weight_loader(p, t.clone())
    emb_method.process_weights_after_loading(lm_r1)

    assert lm_r1.bitloom_exp_bitmap.dtype == torch_env.uint32
    assert lm_r1.bitloom_exp_bitmap.shape == (128, 1, 16)
    probe_ids = torch_env.tensor([[0, 17, 99, 105, 127]], dtype=torch_env.long)
    gathered = emb_method.embedding(lm_r1, probe_ids)
    expected_gathered = torch_env.nn.functional.embedding(probe_ids, rank1_padded_bf16)
    assert torch_env.equal(
        gathered.view(torch_env.uint16), expected_gathered.view(torch_env.uint16)
    )

    # Reject invalid/truncated row counts on non-zero rank (e.g. 64 rows or 180 rows < 228)
    for bad_rows in (64, 180):
        bad_packed = pack_bitmap_bf16_for_gpu(
            global_vocab_bf16[:bad_rows], k_group=256, per_row_dict=True
        )
        bad_staging = _OfflineBitmapStaging(
            out_features=128,
            in_features=k_hidden,
            k_group=256,
            start_idx=128,
            shard_size=100,
            output_size_total=256,
            tensors=_to_tensor_dict(bad_packed),
        )
        with pytest.raises(ValueError, match="invalid for TP shard"):
            _slice_and_pad_offline_bitmap_vocab(bad_staging, "cpu")

    # Reject malformed uint16 exp_bitmap with half-width shape [N, kb, 16] or invalid uint8 dtype
    bad_u16_tensors = _to_tensor_dict(packed_local_padded)
    bad_u16_tensors[TENSOR_SUFFIX_EXP_BITMAP] = torch_env.zeros(
        (128, 1, 16), dtype=torch_env.uint16
    )
    with pytest.raises(ValueError, match="uint16 exp_bitmap shape"):
        _slice_and_pad_offline_bitmap_vocab(
            _OfflineBitmapStaging(128, k_hidden, 256, 128, 100, 256, tensors=bad_u16_tensors),
            "cpu",
        )

    bad_u8_tensors = _to_tensor_dict(packed_local_padded)
    bad_u8_tensors[TENSOR_SUFFIX_EXP_BITMAP] = torch_env.zeros((128, 1, 64), dtype=torch_env.uint8)
    with pytest.raises(ValueError, match="Unsupported offline bitmap_bf16 exp_bitmap dtype"):
        _slice_and_pad_offline_bitmap_vocab(
            _OfflineBitmapStaging(128, k_hidden, 256, 128, 100, 256, tensors=bad_u8_tensors),
            "cpu",
        )
