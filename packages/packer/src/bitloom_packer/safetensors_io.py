"""Lightweight safetensors reader & writer supporting multi-shard directories and native BF16.

Loading priority for safetensors tensors:
1. ``safetensors`` + ``torch`` (if both are installed): ``safe_open(..., framework="pt")``
   followed by ``.float().numpy()``.
2. ``safetensors`` without ``torch``: uses ``framework="numpy"`` for NumPy-native dtypes and
   falls back to pure-Python JSON header + raw ``uint16 << 16`` decoding for ``BF16``.
3. Pure Python + NumPy fallback (when ``safetensors`` is not installed): parses the 8-byte
   little-endian header length + UTF-8 JSON header and decodes raw tensor buffers directly.

Writing ``.safetensors`` files uses pure Python + NumPy with 8-byte aligned headers and
descending-itemsize payload ordering so ``U32`` / ``F32`` / ``BF16`` / ``I8`` tensors are
naturally aligned on disk for zero-copy ``mmap`` into PyTorch and CUDA without requiring
``torch`` or ``ml_dtypes`` inside ``bitloom-packer``.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import re
import shutil
import struct
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from bitloom_core.bitmap_fp8 import fp8_e4m3_u8_to_bf16_u16

_FP8_E4M3_TO_F32_LUT: np.ndarray = (
    np.array([fp8_e4m3_u8_to_bf16_u16(b) for b in range(256)], dtype=np.uint16).astype(np.uint32)
    << np.uint32(16)
).view(np.float32)

_NUMPY_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "BOOL": ("?", 1),
    "U8": ("<u1", 1),
    "I8": ("<i1", 1),
    "F8_E4M3": ("<u1", 1),
    "F8_E8M0": ("<u1", 1),
    "U16": ("<u2", 2),
    "I16": ("<i2", 2),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "U32": ("<u4", 4),
    "I32": ("<i4", 4),
    "F32": ("<f4", 4),
    "U64": ("<u8", 8),
    "I64": ("<i8", 8),
    "F64": ("<f8", 8),
}

_KIND_SIZE_TO_SAFETENSORS: dict[tuple[str, int], str] = {
    ("b", 1): "BOOL",
    ("u", 1): "U8",
    ("i", 1): "I8",
    ("u", 2): "U16",
    ("i", 2): "I16",
    ("f", 2): "F16",
    ("u", 4): "U32",
    ("i", 4): "I32",
    ("f", 4): "F32",
    ("u", 8): "U64",
    ("i", 8): "I64",
    ("f", 8): "F64",
}

_COPY_CHUNK_BYTES = 16 * 1024 * 1024
_STREAM_ENCODE_CHUNK_ELEMS = (
    512 * 1024
)  # ~2 MiB FP32 -> 1 MiB BF16 per chunk (keeps temporaries <8 MiB)
_DEFAULT_GC_THRESHOLD_BYTES = 256 * 1024 * 1024  # Trigger gc.collect() after >=256 MiB released
_OVERSIZED_VIEW_MIN_BYTES = 16 * 1024 * 1024
_SHARD_FILENAME_RE = re.compile(r"^model-\d+-of-\d+\.safetensors$")


@dataclass(frozen=True)
class SafetensorEntry:
    """Metadata for a single tensor inside a safetensors shard."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    shard_path: Path
    data_start: int


def float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert a float array to IEEE-754 BF16 ``<u2`` using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.ravel().view("<u4")
    nan_mask = np.isnan(f32.ravel())
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if bool(np.any(nan_mask)):
        bf16 = np.where(nan_mask, np.uint16(0x7FC0), bf16)
    return bf16.reshape(f32.shape)


def round_f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Round a float array to exact BF16 precision while returning a ``float32`` NumPy array."""
    u16 = float32_to_bf16_u16(arr)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(u16.shape)


def decode_bf16_bytes(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian raw BF16 bytes into a float32 NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return f32.reshape(shape)


def decode_fp8_e4m3_bytes(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw ``F8_E4M3`` (``float8_e4m3fn``) bytes into an exact float32 NumPy array."""
    u8 = np.frombuffer(raw, dtype="<u1")
    return _FP8_E4M3_TO_F32_LUT[u8].reshape(shape).copy()


def decode_fp8_e8m0_bytes(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw ``F8_E8M0`` (``float8_e8m0fnu``) bytes into an exact float32 NumPy array."""
    u8 = np.frombuffer(raw, dtype="<u1")
    u32 = u8.astype(np.uint32) << np.uint32(23)
    u32 = np.where(u8 == np.uint8(0), np.uint32(0x00400000), u32)
    u32 = np.where(u8 == np.uint8(0xFF), np.uint32(0x7FC00000), u32)
    return u32.view(np.float32).reshape(shape).copy()


def decode_safetensor_bytes(
    raw: bytes | memoryview,
    dtype: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Decode raw safetensors payload bytes of a supported dtype into float32."""
    if dtype not in _NUMPY_DTYPE_MAP:
        raise ValueError(f"unsupported safetensors dtype for pure-Python decoding: {dtype!r}")
    np_dtype, itemsize = _NUMPY_DTYPE_MAP[dtype]
    expected_bytes = math.prod(shape) * itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"safetensors byte length mismatch for dtype={dtype} shape={shape}: "
            f"expected {expected_bytes}, got {len(raw)}"
        )
    if expected_bytes == 0:
        return np.empty(shape, dtype=np.float32)
    if dtype == "BF16":
        return decode_bf16_bytes(raw, shape)
    if dtype == "F8_E4M3":
        return decode_fp8_e4m3_bytes(raw, shape)
    if dtype == "F8_E8M0":
        return decode_fp8_e8m0_bytes(raw, shape)
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
    if arr.dtype == np.float32:
        return arr.copy()
    return arr.astype(np.float32)


def _iter_bf16_u16_chunks(
    arr: np.ndarray,
    *,
    chunk_elems: int = _STREAM_ENCODE_CHUNK_ELEMS,
) -> Iterator[np.ndarray]:
    """Stream-encode a float array into ``<u2`` BF16 chunks without full-tensor copies."""
    if arr.size == 0:
        return
    step = max(1, int(chunk_elems))
    if arr.flags.c_contiguous:
        flat = arr.reshape(-1)
        for start in range(0, flat.size, step):
            yield float32_to_bf16_u16(flat[start : start + step])
        return

    work = arr
    while work.ndim > 1 and work.shape[0] == 1:
        work = work[0]
    if work.ndim == 1:
        for start in range(0, work.size, step):
            yield float32_to_bf16_u16(work[start : start + step])
        return

    row_elems = max(1, int(math.prod(work.shape[1:])))
    rows_per_chunk = max(1, step // row_elems)
    for r0 in range(0, work.shape[0], rows_per_chunk):
        sub = work[r0 : r0 + rows_per_chunk]
        if sub.shape[0] == 1 and sub.size > step and sub.ndim > 1:
            yield from _iter_bf16_u16_chunks(sub[0], chunk_elems=step)
        else:
            yield float32_to_bf16_u16(sub)


def _iter_typed_array_chunks(
    arr: np.ndarray,
    le_dtype: str,
    *,
    chunk_elems: int = _STREAM_ENCODE_CHUNK_ELEMS,
) -> Iterator[np.ndarray]:
    """Stream-cast a non-contiguous or non-little-endian array in bounded chunks."""
    if arr.size == 0:
        return
    step = max(1, int(chunk_elems))
    target_dt = np.dtype(le_dtype)
    if arr.flags.c_contiguous and arr.dtype == target_dt:
        yield arr
        return
    if arr.flags.c_contiguous:
        flat = arr.reshape(-1)
        for start in range(0, flat.size, step):
            yield np.ascontiguousarray(flat[start : start + step], dtype=target_dt)
        return

    work = arr
    while work.ndim > 1 and work.shape[0] == 1:
        work = work[0]
    if work.ndim == 1:
        for start in range(0, work.size, step):
            yield np.ascontiguousarray(work[start : start + step], dtype=target_dt)
        return

    row_elems = max(1, int(math.prod(work.shape[1:])))
    rows_per_chunk = max(1, step // row_elems)
    for r0 in range(0, work.shape[0], rows_per_chunk):
        sub = work[r0 : r0 + rows_per_chunk]
        if sub.shape[0] == 1 and sub.size > step and sub.ndim > 1:
            yield from _iter_typed_array_chunks(sub[0], le_dtype, chunk_elems=step)
        else:
            yield np.ascontiguousarray(sub, dtype=target_dt)


def write_safetensors_file(
    path: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    bf16_keys: set[str] | frozenset[str] = frozenset(),
    dtype_overrides: Mapping[str, str] | None = None,
    passthrough_entries: Mapping[str, SafetensorEntry] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write an 8-byte-aligned `.safetensors` file (NumPy, BF16, FP8, and passthrough)."""
    passthrough = passthrough_entries or {}
    overrides = dtype_overrides or {}
    overlap = set(arrays) & set(passthrough)
    if overlap:
        raise ValueError(
            f"Duplicate tensor keys in arrays and passthrough_entries: {sorted(overlap)}"
        )

    # Prepare descriptors without materializing full-tensor BF16/contiguous copies in RAM:
    # (itemsize, name, st_dtype, shape_list, byte_len, source_kind, payload)
    descriptors: list[tuple[int, str, str, list[int], int, str, Any]] = []

    for name, raw_arr in arrays.items():
        arr = np.asarray(raw_arr)
        shape = [int(d) for d in arr.shape]
        if name in bf16_keys:
            byte_len = int(arr.size) * 2
            descriptors.append((2, name, "BF16", shape, byte_len, "bf16_stream", arr))
        elif name in overrides:
            st_dtype = str(overrides[name])
            if st_dtype not in _NUMPY_DTYPE_MAP:
                raise ValueError(
                    f"Unsupported override safetensors dtype {st_dtype!r} for tensor {name!r}"
                )
            le_dtype, itemsize = _NUMPY_DTYPE_MAP[st_dtype]
            if arr.dtype.itemsize != itemsize:
                raise ValueError(
                    f"Override dtype {st_dtype!r} (itemsize={itemsize}) does not match array "
                    f"dtype {arr.dtype} (itemsize={arr.dtype.itemsize}) for tensor {name!r}"
                )
            raw_view = arr.view(np.dtype(le_dtype))
            byte_len = int(raw_view.size) * itemsize
            if raw_view.flags.c_contiguous:
                descriptors.append((itemsize, name, st_dtype, shape, byte_len, "array", raw_view))
            else:
                descriptors.append(
                    (
                        itemsize,
                        name,
                        st_dtype,
                        shape,
                        byte_len,
                        "array_stream",
                        (raw_view, le_dtype),
                    )
                )
        else:
            key = (arr.dtype.kind, arr.dtype.itemsize)
            if key not in _KIND_SIZE_TO_SAFETENSORS:
                raise ValueError(
                    f"Unsupported NumPy dtype {arr.dtype} for safetensors tensor {name!r}"
                )
            st_dtype = _KIND_SIZE_TO_SAFETENSORS[key]
            le_dtype, itemsize = _NUMPY_DTYPE_MAP[st_dtype]
            byte_len = int(arr.size) * itemsize
            if arr.flags.c_contiguous and arr.dtype == np.dtype(le_dtype):
                descriptors.append((itemsize, name, st_dtype, shape, byte_len, "array", arr))
            else:
                descriptors.append(
                    (itemsize, name, st_dtype, shape, byte_len, "array_stream", (arr, le_dtype))
                )

    for name, entry in passthrough.items():
        if entry.dtype not in _NUMPY_DTYPE_MAP:
            raise ValueError(
                f"Unsupported passthrough safetensors dtype {entry.dtype!r} for {name!r}"
            )
        _, itemsize = _NUMPY_DTYPE_MAP[entry.dtype]
        begin, end = entry.data_offsets
        byte_len = end - begin
        expected = math.prod(entry.shape) * itemsize
        if byte_len != expected:
            raise ValueError(
                f"Passthrough tensor {name!r} byte length {byte_len} != expected {expected}"
            )
        descriptors.append(
            (itemsize, name, entry.dtype, list(entry.shape), byte_len, "passthrough", entry)
        )

    # Sort by descending itemsize (8 -> 4 -> 2 -> 1), then name, guaranteeing natural alignment.
    descriptors.sort(key=lambda item: (-item[0], item[1]))

    meta_dict = {"format": "pt"}
    if metadata:
        for k, v in metadata.items():
            meta_dict[str(k)] = str(v)

    header: dict[str, Any] = {"__metadata__": meta_dict}
    offset = 0
    for _, name, st_dtype, shape, byte_len, _, _ in descriptors:
        end = offset + byte_len
        header[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        offset = end

    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_raw) % 8)) % 8
    if pad_len:
        header_raw = header_raw + (b" " * pad_len)

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".bitloom_write_{os.getpid()}_{uuid.uuid4().hex[:12]}.part"
    open_shards: dict[Path, Any] = {}
    try:
        try:
            with tmp_path.open("wb") as out_fh:
                out_fh.write(struct.pack("<Q", len(header_raw)))
                out_fh.write(header_raw)
                for _, _, _, _, byte_len, kind, payload in descriptors:
                    if byte_len == 0:
                        continue
                    if kind == "array":
                        out_fh.write(memoryview(payload).cast("B"))
                    elif kind == "bf16_stream":
                        for u16_chunk in _iter_bf16_u16_chunks(payload):
                            out_fh.write(memoryview(u16_chunk).cast("B"))
                    elif kind == "array_stream":
                        src_arr, le_dt = payload
                        for typed_chunk in _iter_typed_array_chunks(src_arr, le_dt):
                            out_fh.write(memoryview(typed_chunk).cast("B"))
                    else:
                        entry = payload
                        in_fh = open_shards.get(entry.shard_path)
                        if in_fh is None:
                            in_fh = entry.shard_path.open("rb")
                            open_shards[entry.shard_path] = in_fh
                        in_fh.seek(entry.data_start + entry.data_offsets[0])
                        remaining = byte_len
                        while remaining > 0:
                            chunk = in_fh.read(min(_COPY_CHUNK_BYTES, remaining))
                            if not chunk:
                                raise ValueError(
                                    f"Unexpected EOF while copying {entry.name!r} "
                                    f"from {entry.shard_path}"
                                )
                            out_fh.write(chunk)
                            remaining -= len(chunk)
        finally:
            for fh in open_shards.values():
                fh.close()
        tmp_path.replace(target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _array_payload_nbytes(
    name: str,
    raw_arr: np.ndarray,
    bf16_keys: set[str] | frozenset[str],
) -> int:
    arr = np.asarray(raw_arr)
    if name in bf16_keys:
        return int(arr.size) * 2
    return int(arr.nbytes)


def _prepare_buffered_array(raw_arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Detach small views pinning oversized parent arrays and return ``(arr, resident_bytes)``."""
    arr = np.asarray(raw_arr)
    base = arr.base
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    if isinstance(base, np.ndarray) and int(base.nbytes) > max(
        int(arr.nbytes) * 2, _OVERSIZED_VIEW_MIN_BYTES
    ):
        arr = np.ascontiguousarray(arr)
    return arr, int(arr.nbytes)


class ShardedSafetensorsWriter:
    """Streaming safetensors writer that spills shards to disk to keep peak RAM bounded.

    - Distinguishes output ``payload_bytes`` from in-memory ``resident_bytes`` (e.g., FP32 arrays
      destined for BF16 occupy 2x resident RAM relative to disk payload).
    - Stages shards inside a private non-``.safetensors`` staging directory, atomically commits
      all shards + index at ``finalize()``, cleans stale ``model.safetensors.index.json`` / old
      shards on mode transition, and rolls back without corrupting a prior checkpoint on error.
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        max_shard_bytes: int = 5_000_000_000,
        max_resident_bytes: int | None = None,
        gc_threshold_bytes: int = _DEFAULT_GC_THRESHOLD_BYTES,
        single_file_name: str = "model.bitloom.safetensors",
        metadata: Mapping[str, str] | None = None,
        staging_dir: Path | None = None,
        preserve_staging_on_error: bool = False,
    ) -> None:
        if int(max_shard_bytes) < 0:
            raise ValueError(f"max_shard_bytes must be >= 0, got {max_shard_bytes}")
        if max_resident_bytes is not None and int(max_resident_bytes) < 0:
            raise ValueError(f"max_resident_bytes must be >= 0, got {max_resident_bytes}")
        self.out_dir = Path(out_dir)
        self.max_shard_bytes = int(max_shard_bytes)
        self.max_resident_bytes = (
            int(self.max_shard_bytes) if max_resident_bytes is None else int(max_resident_bytes)
        )
        self.gc_threshold_bytes = int(gc_threshold_bytes)
        self.single_file_name = str(single_file_name)
        self.metadata = dict(metadata) if metadata is not None else None
        self._staging_dir = (
            Path(staging_dir)
            if staging_dir is not None
            else (self.out_dir / f".bitloom_staging_{os.getpid()}_{uuid.uuid4().hex[:12]}")
        )
        self._preserve_staging_on_error = bool(preserve_staging_on_error)
        self._buf_arrays: dict[str, np.ndarray] = {}
        self._buf_bf16_keys: set[str] = set()
        self._buf_dtype_overrides: dict[str, str] = {}
        self._buf_passthrough: dict[str, SafetensorEntry] = {}
        self._buf_bytes = 0
        self._buf_resident_bytes = 0
        self._total_bytes = 0
        self._released_since_gc_bytes = 0
        self._gc_collect_count = 0
        self._seen_names: set[str] = set()
        self._flushed_shards: list[tuple[Path, list[str], int]] = []
        self._finalized = False

    def __enter__(self) -> ShardedSafetensorsWriter:
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is not None or not self._finalized:
            self.cleanup()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def payload_bytes(self) -> int:
        """Currently buffered output payload bytes awaiting shard flush."""
        return self._buf_bytes

    @property
    def resident_bytes(self) -> int:
        """Currently buffered host RAM resident bytes awaiting shard flush."""
        return self._buf_resident_bytes

    @property
    def gc_collect_count(self) -> int:
        """Number of on-demand ``gc.collect()`` runs triggered across shard flushes."""
        return self._gc_collect_count

    @property
    def staging_dir(self) -> Path:
        """Private staging directory used for unflushed and flushed ``.part`` shards."""
        return self._staging_dir

    @property
    def flushed_shards(self) -> tuple[tuple[Path, tuple[str, ...], int], ...]:
        """Read-only view of already-flushed ``(part_path, tensor_names, payload_bytes)``."""
        return tuple((p, tuple(names), nbytes) for p, names, nbytes in self._flushed_shards)

    def adopt_staged_shard(
        self,
        part_path: Path,
        tensor_names: Sequence[str],
        payload_bytes: int,
    ) -> None:
        """Adopt an already-written staged shard ``.part`` file when resuming a streaming pack."""
        if self._finalized:
            raise RuntimeError("Cannot adopt staged shard after finalize()")
        if self._has_buffered_entries():
            raise RuntimeError("Cannot adopt staged shard while unflushed buffers are present")
        p = Path(part_path)
        if not p.is_file():
            raise FileNotFoundError(f"Resumed staged shard not found: {p}")
        names = [str(n) for n in tensor_names]
        overlap = self._seen_names.intersection(names)
        if overlap:
            raise ValueError(f"Duplicate tensor keys in adopted staged shard: {sorted(overlap)}")
        nbytes = int(payload_bytes)
        if nbytes < 0:
            raise ValueError(f"payload_bytes must be >= 0, got {nbytes}")
        self._flushed_shards.append((p, names, nbytes))
        self._seen_names.update(names)
        self._total_bytes += nbytes

    def _has_buffered_entries(self) -> bool:
        return bool(self._buf_arrays or self._buf_passthrough)

    def _would_exceed_budget(self, add_payload: int, add_resident: int) -> bool:
        if not self._has_buffered_entries():
            return False
        if self.max_shard_bytes > 0 and (self._buf_bytes + add_payload > self.max_shard_bytes):
            return True
        if self.max_resident_bytes > 0 and (
            self._buf_resident_bytes + add_resident > self.max_resident_bytes
        ):
            return True
        return False

    def add_arrays(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        bf16_keys: set[str] | frozenset[str] = frozenset(),
        dtype_overrides: Mapping[str, str] | None = None,
        keep_group_together: bool = True,
    ) -> None:
        if self._finalized:
            raise RuntimeError("Cannot add arrays after finalize()")
        if not arrays:
            return
        overrides = dtype_overrides or {}
        overlap = self._seen_names.intersection(arrays.keys())
        if overlap:
            raise ValueError(f"Duplicate tensor keys added to writer: {sorted(overlap)}")

        prepared: dict[str, tuple[np.ndarray, int, int]] = {}
        for name, raw_arr in arrays.items():
            arr, res_bytes = _prepare_buffered_array(raw_arr)
            pay_bytes = _array_payload_nbytes(name, arr, bf16_keys)
            prepared[name] = (arr, pay_bytes, res_bytes)

        group_payload = sum(v[1] for v in prepared.values())
        group_resident = sum(v[2] for v in prepared.values())
        fits_payload = self.max_shard_bytes <= 0 or group_payload <= self.max_shard_bytes
        fits_resident = self.max_resident_bytes <= 0 or group_resident <= self.max_resident_bytes

        if keep_group_together and fits_payload and fits_resident:
            if self._would_exceed_budget(group_payload, group_resident):
                self.flush_shard()
            for name, (arr, _, _) in prepared.items():
                self._buf_arrays[name] = arr
                if name in bf16_keys:
                    self._buf_bf16_keys.add(name)
                if name in overrides:
                    self._buf_dtype_overrides[name] = str(overrides[name])
                self._seen_names.add(name)
            self._buf_bytes += group_payload
            self._buf_resident_bytes += group_resident
            self._total_bytes += group_payload
            return

        for name, (arr, pay_bytes, res_bytes) in prepared.items():
            if self._would_exceed_budget(pay_bytes, res_bytes):
                self.flush_shard()
            self._buf_arrays[name] = arr
            if name in bf16_keys:
                self._buf_bf16_keys.add(name)
            if name in overrides:
                self._buf_dtype_overrides[name] = str(overrides[name])
            self._seen_names.add(name)
            self._buf_bytes += pay_bytes
            self._buf_resident_bytes += res_bytes
            self._total_bytes += pay_bytes

    def add_passthrough(self, name: str, entry: SafetensorEntry) -> None:
        if self._finalized:
            raise RuntimeError("Cannot add passthrough tensor after finalize()")
        if name in self._seen_names:
            raise ValueError(f"Duplicate tensor key added to writer: {name!r}")
        nbytes = int(entry.data_offsets[1] - entry.data_offsets[0])
        if self._would_exceed_budget(nbytes, 0):
            self.flush_shard()
        self._buf_passthrough[name] = entry
        self._seen_names.add(name)
        self._buf_bytes += nbytes
        self._total_bytes += nbytes

    def flush_shard(self) -> None:
        if not self._buf_arrays and not self._buf_passthrough:
            return
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        idx = len(self._flushed_shards) + 1
        tmp_path = self._staging_dir / f"shard_{idx:05d}.part"
        names = sorted(set(self._buf_arrays) | set(self._buf_passthrough))
        try:
            write_safetensors_file(
                tmp_path,
                self._buf_arrays,
                bf16_keys=self._buf_bf16_keys,
                dtype_overrides=self._buf_dtype_overrides,
                passthrough_entries=self._buf_passthrough,
                metadata=self.metadata,
            )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        self._flushed_shards.append((tmp_path, names, self._buf_bytes))
        released_resident = self._buf_resident_bytes
        self._buf_arrays.clear()
        self._buf_bf16_keys.clear()
        self._buf_dtype_overrides.clear()
        self._buf_passthrough.clear()
        self._buf_bytes = 0
        self._buf_resident_bytes = 0
        self._released_since_gc_bytes += released_resident
        if self.gc_threshold_bytes > 0 and self._released_since_gc_bytes >= self.gc_threshold_bytes:
            gc.collect()
            self._released_since_gc_bytes = 0
            self._gc_collect_count += 1

    def cleanup(self, *, force: bool = False) -> None:
        if force or not self._preserve_staging_on_error:
            for tmp_path, _, _ in self._flushed_shards:
                tmp_path.unlink(missing_ok=True)
            if self._staging_dir.exists():
                shutil.rmtree(self._staging_dir, ignore_errors=True)
            self._flushed_shards.clear()
        self._buf_arrays.clear()
        self._buf_bf16_keys.clear()
        self._buf_dtype_overrides.clear()
        self._buf_passthrough.clear()
        self._buf_bytes = 0
        self._buf_resident_bytes = 0

    def _collect_existing_managed_files(self) -> dict[str, Path]:
        if not self.out_dir.is_dir():
            return {}
        managed: dict[str, Path] = {}
        index_path = self.out_dir / "model.safetensors.index.json"
        if index_path.is_file():
            managed["model.safetensors.index.json"] = index_path
            try:
                idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            except Exception:
                idx_data = None
            if isinstance(idx_data, dict) and isinstance(idx_data.get("weight_map"), dict):
                for shard_rel in set(idx_data["weight_map"].values()):
                    if (
                        isinstance(shard_rel, str)
                        and shard_rel not in ("", ".", "..")
                        and "/" not in shard_rel
                        and "\\" not in shard_rel
                    ):
                        cand = self.out_dir / shard_rel
                        if cand.is_file() and not cand.is_symlink():
                            managed[shard_rel] = cand

        single_path = self.out_dir / self.single_file_name
        if single_path.is_file():
            managed[self.single_file_name] = single_path

        for p in self.out_dir.iterdir():
            if _SHARD_FILENAME_RE.match(p.name) and p.is_file():
                managed[p.name] = p
        return managed

    def _commit_replace(self, src: Path, dst: Path) -> None:
        src.replace(dst)

    def finalize(self) -> tuple[list[str], str | None, int, dict[str, str]]:
        """Finalize shards and return ``(shard_files, index_file, total_bytes, weight_map)``."""
        if self._finalized:
            raise RuntimeError("ShardedSafetensorsWriter already finalized")
        try:
            self.flush_shard()
        except Exception:
            self._finalized = True
            self.cleanup()
            raise

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._staging_dir.mkdir(parents=True, exist_ok=True)

        planned_moves: list[tuple[Path, str]] = []
        shard_files: list[str] = []
        index_filename: str | None = None
        weight_map: dict[str, str] = {}

        try:
            if not self._flushed_shards:
                staged_empty = self._staging_dir / "empty_single.part"
                write_safetensors_file(staged_empty, {}, metadata=self.metadata)
                planned_moves.append((staged_empty, self.single_file_name))
                shard_files = [self.single_file_name]
            elif len(self._flushed_shards) == 1:
                tmp_path, names, _ = self._flushed_shards[0]
                planned_moves.append((tmp_path, self.single_file_name))
                shard_files = [self.single_file_name]
                weight_map = {name: self.single_file_name for name in names}
            else:
                num_shards = len(self._flushed_shards)
                for idx, (tmp_path, names, _) in enumerate(self._flushed_shards, start=1):
                    shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
                    planned_moves.append((tmp_path, shard_name))
                    shard_files.append(shard_name)
                    for name in names:
                        weight_map[name] = shard_name
                index_filename = "model.safetensors.index.json"
                index_payload = {
                    "metadata": {"total_size": self._total_bytes},
                    "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
                }
                staged_index = self._staging_dir / "index.json.part"
                staged_index.write_text(
                    json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
                )
                planned_moves.append((staged_index, index_filename))
        except Exception:
            self._finalized = True
            self.cleanup()
            raise

        existing_managed = self._collect_existing_managed_files()
        backup_dir = self._staging_dir / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name, old_path in existing_managed.items():
            bkp_path = backup_dir / name
            try:
                os.link(old_path, bkp_path)
            except OSError:
                shutil.copy2(old_path, bkp_path)

        placed_names: list[str] = []
        try:
            for src_path, dst_name in planned_moves:
                self._commit_replace(src_path, self.out_dir / dst_name)
                placed_names.append(dst_name)

            new_names = {dst_name for _, dst_name in planned_moves}
            stale_names = [name for name in existing_managed if name not in new_names]
            # Unlink stale index.json before stale shards so readers never see a dangling index.
            stale_names.sort(key=lambda n: (0 if n == "model.safetensors.index.json" else 1, n))
            for stale_name in stale_names:
                (self.out_dir / stale_name).unlink(missing_ok=True)
        except Exception:
            for dst_name in placed_names:
                if dst_name not in existing_managed:
                    (self.out_dir / dst_name).unlink(missing_ok=True)
            for old_name in existing_managed:
                bkp_path = backup_dir / old_name
                if bkp_path.exists():
                    bkp_path.replace(self.out_dir / old_name)
            self._finalized = True
            self.cleanup()
            raise

        self._finalized = True
        self.cleanup(force=True)
        return shard_files, index_filename, self._total_bytes, weight_map


def write_sharded_safetensors(
    out_dir: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    bf16_keys: set[str] | frozenset[str] = frozenset(),
    passthrough_entries: Mapping[str, SafetensorEntry] | None = None,
    max_shard_bytes: int = 5_000_000_000,
    single_file_name: str = "model.bitloom.safetensors",
    metadata: Mapping[str, str] | None = None,
) -> tuple[list[str], str | None, int, dict[str, str]]:
    """Write arrays + passthrough entries to a single file or sharded directory with index JSON."""
    writer = ShardedSafetensorsWriter(
        out_dir,
        max_shard_bytes=max_shard_bytes,
        single_file_name=single_file_name,
        metadata=metadata,
    )
    try:
        if arrays:
            writer.add_arrays(arrays, bf16_keys=bf16_keys, keep_group_together=False)
        if passthrough_entries:
            for name in sorted(passthrough_entries):
                writer.add_passthrough(name, passthrough_entries[name])
        return writer.finalize()
    except Exception:
        writer.cleanup()
        raise


def read_safetensors_header(path: Path) -> tuple[int, dict[str, SafetensorEntry]]:
    """Parse a safetensors file header using pure Python.

    Returns ``(data_start_offset, entries_by_name)``.
    """
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"invalid safetensors file (too small): {path}")

    with path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len == 0 or 8 + header_len > file_size:
            raise ValueError(f"invalid safetensors header length {header_len} in {path}")
        header_raw = fh.read(header_len)

    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors JSON header in {path}")

    data_start = 8 + header_len
    entries: dict[str, SafetensorEntry] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            continue
        offsets = meta["data_offsets"]
        shape = tuple(int(d) for d in meta["shape"])
        if any(d < 0 for d in shape):
            raise ValueError(f"negative tensor shape {shape} for {key!r} in {path}")
        begin, end = int(offsets[0]), int(offsets[1])
        if begin < 0 or end < begin or data_start + end > file_size:
            raise ValueError(
                f"invalid data_offsets {(begin, end)} for {key!r} in {path} (file_size={file_size})"
            )
        entry = SafetensorEntry(
            name=key,
            dtype=str(meta["dtype"]),
            shape=shape,
            data_offsets=(begin, end),
            shard_path=path,
            data_start=data_start,
        )
        entries[key] = entry
    return data_start, entries


def discover_safetensors_shards(path: Path) -> list[tuple[Path, list[str] | None]]:
    """Discover safetensors shards from a single file or a model directory.

    Returns a list of ``(shard_path, allowed_tensor_names_or_None)``.
    When ``model.safetensors.index.json`` is present in a directory, shards and their
    tensor assignments follow ``weight_map``; otherwise all ``*.safetensors`` files are
    scanned in sorted filename order.
    """
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"expected a .safetensors file, got {path}")
        return [(path, None)]

    if not path.is_dir():
        raise FileNotFoundError(f"safetensors path not found: {path}")

    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map in {index_file}")
        grouped: dict[str, list[str]] = {}
        for tensor_name, shard_rel in weight_map.items():
            grouped.setdefault(str(shard_rel), []).append(str(tensor_name))
        shards: list[tuple[Path, list[str] | None]] = []
        for shard_rel in sorted(grouped):
            shard_path = path / shard_rel
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"shard {shard_rel!r} referenced by {index_file} not found at {shard_path}"
                )
            shards.append((shard_path, grouped[shard_rel]))
        return shards

    shard_files = sorted(
        p for p in path.glob("*.safetensors") if p.is_file() and not p.name.startswith(".bitloom_")
    )
    if not shard_files:
        raise FileNotFoundError(f"no .safetensors files found in directory: {path}")
    return [(shard, None) for shard in shard_files]


def _load_optional_module(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _read_entry_raw_file(fh: Any, entry: SafetensorEntry) -> np.ndarray:
    begin, end = entry.data_offsets
    if begin < 0 or end < begin:
        raise ValueError(
            f"invalid data_offsets {entry.data_offsets} for {entry.name} in {entry.shard_path}"
        )
    expected = end - begin
    fh.seek(entry.data_start + begin)
    raw = fh.read(expected)
    if len(raw) != expected:
        raise ValueError(
            f"truncated safetensors payload for {entry.name!r} in {entry.shard_path}: "
            f"expected {expected} bytes, got {len(raw)}"
        )
    return decode_safetensor_bytes(raw, entry.dtype, entry.shape)


def load_safetensor_raw_bytes(entry: SafetensorEntry) -> bytes:
    """Read the raw payload bytes of a single ``SafetensorEntry`` without dtype conversion."""
    begin, end = entry.data_offsets
    if begin < 0 or end < begin:
        raise ValueError(
            f"invalid data_offsets {entry.data_offsets} for {entry.name} in {entry.shard_path}"
        )
    expected = end - begin
    with entry.shard_path.open("rb") as fh:
        fh.seek(entry.data_start + begin)
        raw = fh.read(expected)
    if len(raw) != expected:
        raise ValueError(
            f"truncated safetensors payload for {entry.name!r} in {entry.shard_path}: "
            f"expected {expected} bytes, got {len(raw)}"
        )
    return raw


def load_safetensor_raw_slice(
    entry: SafetensorEntry,
    byte_offset: int,
    byte_len: int,
) -> bytes:
    """Read a bounded raw byte slice ``[byte_offset, byte_offset + byte_len)`` of an entry."""
    begin, end = entry.data_offsets
    total = end - begin
    if begin < 0 or end < begin:
        raise ValueError(
            f"invalid data_offsets {entry.data_offsets} for {entry.name} in {entry.shard_path}"
        )
    off = int(byte_offset)
    length = int(byte_len)
    if off < 0 or length < 0 or off + length > total:
        raise ValueError(
            f"raw slice [{off}, {off + length}) out of bounds for {entry.name!r} "
            f"(payload_bytes={total})"
        )
    if length == 0:
        return b""
    with entry.shard_path.open("rb") as fh:
        fh.seek(entry.data_start + begin + off)
        raw = fh.read(length)
    if len(raw) != length:
        raise ValueError(
            f"truncated safetensors slice for {entry.name!r} in {entry.shard_path}: "
            f"expected {length} bytes, got {len(raw)}"
        )
    return raw


def load_safetensor_entry(entry: SafetensorEntry) -> np.ndarray:
    """Load a single tensor entry as float32 using pure Python + NumPy decoding."""
    with entry.shard_path.open("rb") as fh:
        return _read_entry_raw_file(fh, entry)


def iter_safetensors_entries(path: Path) -> Iterator[SafetensorEntry]:
    """Yield ``SafetensorEntry`` metadata across a single shard or model directory."""
    for shard_path, allowed_names in discover_safetensors_shards(path):
        _, entries = read_safetensors_header(shard_path)
        if allowed_names is None:
            yield from entries.values()
        else:
            for name in allowed_names:
                if name not in entries:
                    raise KeyError(
                        f"tensor {name!r} referenced by model.safetensors.index.json "
                        f"not found in shard {shard_path}"
                    )
                yield entries[name]


def iter_loaded_safetensors(
    entries: list[SafetensorEntry],
) -> Iterator[tuple[SafetensorEntry, np.ndarray]]:
    """Stream-load selected safetensors entries as float32 arrays, grouped by shard.

    Prefers ``safetensors`` + ``torch`` when both are installed; otherwise uses
    ``safetensors`` (for non-BF16) and pure-Python binary decoding (for BF16 or when
    ``safetensors`` is not installed).
    """
    safetensors_mod = _load_optional_module("safetensors")
    torch_mod = _load_optional_module("torch") if safetensors_mod is not None else None

    # Preserve caller order while batching consecutive entries from the same shard
    grouped: list[tuple[Path, list[SafetensorEntry]]] = []
    for entry in entries:
        if grouped and grouped[-1][0] == entry.shard_path:
            grouped[-1][1].append(entry)
        else:
            grouped.append((entry.shard_path, [entry]))

    for shard_path, shard_entries in grouped:
        if safetensors_mod is not None and torch_mod is not None:
            with safetensors_mod.safe_open(str(shard_path), framework="pt", device="cpu") as fh:
                for entry in shard_entries:
                    arr = fh.get_tensor(entry.name).float().numpy()
                    yield entry, np.asarray(arr, dtype=np.float32)
            continue

        if safetensors_mod is not None:
            has_non_bf16 = any(e.dtype != "BF16" for e in shard_entries)
            with shard_path.open("rb") as raw_fh:
                if has_non_bf16:
                    with safetensors_mod.safe_open(str(shard_path), framework="numpy") as np_fh:
                        for entry in shard_entries:
                            if entry.dtype in ("BF16", "F8_E4M3", "F8_E8M0"):
                                arr = _read_entry_raw_file(raw_fh, entry)
                            else:
                                try:
                                    arr = np.asarray(np_fh.get_tensor(entry.name), dtype=np.float32)
                                except TypeError:
                                    arr = _read_entry_raw_file(raw_fh, entry)
                            yield entry, arr
                else:
                    for entry in shard_entries:
                        yield entry, _read_entry_raw_file(raw_fh, entry)
            continue

        with shard_path.open("rb") as raw_fh:
            for entry in shard_entries:
                yield entry, _read_entry_raw_file(raw_fh, entry)
