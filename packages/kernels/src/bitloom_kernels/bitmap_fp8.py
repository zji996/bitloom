"""Independent JIT loader and GPU physical layout for single-pass ``bitmap_fp8`` (SM86+).

Physical layout per row (along K, partitioned into 1D blocks of ``k_group=256`` or ``128``,
with per-group ``group_size=128`` BF16 scales):
- ``sign_mant``: ``uint8 [N, num_k_blocks, k_group // 2]`` (2 x 4-bit ``(sign << 3) | mant``/byte).
- ``exp_bitmap``: ``uint32 [N, num_k_blocks, k_group // 16]`` (16 consecutive 2-bit codes / word;
  ``0..2`` select ``exp_dict[..., code]``, ``3`` marks an escaped 4-bit exponent).
- ``exp_dict``: ``uint8 [N, 3]`` (per-row Top-3 4-bit FP8 E4M3 exponents) or ``uint8 [3]``.
- ``escape_exps``: ``uint8 [(num_escapes + 1) // 2]`` (2 x 4-bit escaped exponents / byte).
- ``block_escape_offsets``: ``uint32 [N * num_k_blocks + 1]`` cumulative escape nibble offsets.
- ``group_scales``: ``bfloat16 [N, ceil(K / 128)]`` per-group scale factors.

All ``torch`` imports are strictly deferred so the pure-CPU workspace gate runs without PyTorch.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bitloom_core.bitmap import BITMAP_ESCAPE_CODE
from bitloom_core.bitmap_fp8 import BITMAP_FP8_GROUP_SIZE, FP8_E4M3_MAX, BitmapFp8BlockPack
from bitloom_core.schema import (
    TENSOR_SUFFIX_BLOCK_OFFSETS,
    TENSOR_SUFFIX_ESCAPE_EXPS,
    TENSOR_SUFFIX_EXP_BITMAP,
    TENSOR_SUFFIX_EXP_DICT,
    TENSOR_SUFFIX_GROUP_SCALES,
    TENSOR_SUFFIX_SIGN_MANT,
    VALID_K_GROUPS,
)

from bitloom_kernels._bitmap_fp8_codec import (
    _ARENA_ALIGN,
    _ARENA_FIELD_ORDER,
    _GPU_ROW_CHUNK,
    _align_up,
    _pack_layer_planes_layout,
    _quantize_to_fp8_e4m3_group_torch,
    pack_bitmap_fp8_block_arena,
    pack_bitmap_fp8_block_arena_numpy,
    pack_bitmap_fp8_for_gpu,
    unpack_bitmap_fp8_block_arena_numpy,
    unpack_bitmap_fp8_from_gpu,
)
from bitloom_kernels.jit import (
    compile_kernel_extension,
    csrc_dir_for,
    find_prebuilt_extension_so,
    is_kernel_extension_cuda_available,
    load_prebuilt_extension_so,
)

if TYPE_CHECKING:
    import torch

_LOADED_BITMAP_FP8_SO_PATH: Path | None = None

logger = logging.getLogger(__name__)


def csrc_bitmap_fp8_dir() -> Path:
    """Return the directory containing ``bitmap_fp8`` CUDA/C++ extension sources."""
    return csrc_dir_for("bitmap_fp8")


def is_bitmap_fp8_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    return is_kernel_extension_cuda_available(
        "bitmap_fp8",
        loaded_so_path=_LOADED_BITMAP_FP8_SO_PATH,
        min_sm=min_sm,
    )


def load_bitmap_fp8_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled ``bitloom::bitmap_fp8_gemm`` CUDA library."""
    global _LOADED_BITMAP_FP8_SO_PATH
    if _LOADED_BITMAP_FP8_SO_PATH is not None and not force_rebuild:
        return _LOADED_BITMAP_FP8_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom bitmap_fp8 kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom bitmap_fp8 CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            "bitmap_fp8",
            target_arch=arch,
            source_dir=csrc_bitmap_fp8_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_BITMAP_FP8_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        "bitmap_fp8",
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_BITMAP_FP8_SO_PATH = so_path
    return so_path


def _lookup_tensor(tensors: Mapping[str, Any], suffix: str, prefix: str) -> Any | None:
    if prefix:
        key = f"{prefix}.{suffix}"
        if key in tensors:
            return tensors[key]
    return tensors.get(suffix)


@dataclass(frozen=True)
class BitmapFp8GpuWeight:
    """Packed GPU weight representation for fused SM86 single-pass ``bitmap_fp8`` GEMM."""

    sign_mant: Any  # torch.Tensor [N, num_k_blocks, k_group // 2], uint8
    exp_bitmap: Any  # torch.Tensor [N, num_k_blocks, k_group // 16], uint32
    exp_dict: Any  # torch.Tensor [N, 3] or [3], uint8
    escape_exps: Any  # torch.Tensor [(num_escapes + 1) // 2], uint8
    block_escape_offsets: Any  # torch.Tensor [N * num_k_blocks + 1], uint32
    group_scales: Any  # torch.Tensor [N, ceil(K / group_size)], bfloat16
    out_features: int
    in_features: int
    k_group: int = 256
    group_size: int = BITMAP_FP8_GROUP_SIZE
    _num_escapes_cached: int | None = None

    @property
    def per_row_dict(self) -> bool:
        return int(self.exp_dict.ndim) == 2

    @property
    def num_elements(self) -> int:
        return self.out_features * self.in_features

    @property
    def num_escapes(self) -> int:
        if self._num_escapes_cached is not None:
            return int(self._num_escapes_cached)
        if int(self.block_escape_offsets.numel()) == 0:
            return 0
        return int(self.block_escape_offsets[-1].item())

    @property
    def escape_rate(self) -> float:
        return self.num_escapes / self.num_elements if self.num_elements else 0.0

    @property
    def top3_coverage(self) -> float:
        return 1.0 - self.escape_rate if self.num_elements else 0.0

    @property
    def total_bytes(self) -> int:
        return (
            int(self.sign_mant.numel() * self.sign_mant.element_size())
            + int(self.exp_bitmap.numel() * self.exp_bitmap.element_size())
            + int(self.exp_dict.numel() * self.exp_dict.element_size())
            + int(self.escape_exps.numel() * self.escape_exps.element_size())
            + int(self.block_escape_offsets.numel() * self.block_escape_offsets.element_size())
            + int(self.group_scales.numel() * self.group_scales.element_size())
        )

    def effective_bpw(self) -> float:
        """Actual physical bits per weight stored in GPU HBM across all 6 tensors."""
        if self.num_elements == 0:
            return 0.0
        return (self.total_bytes * 8.0) / self.num_elements

    def compression_ratio(self) -> float:
        """Compression ratio relative to 16-bit dense BF16."""
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0

    def to(self, device: Any, *, non_blocking: bool = False) -> BitmapFp8GpuWeight:
        """Move all 6 packed weight tensors to ``device`` (supports async ``non_blocking=True``)."""
        return BitmapFp8GpuWeight(
            sign_mant=self.sign_mant.to(device=device, non_blocking=non_blocking).contiguous(),
            exp_bitmap=self.exp_bitmap.to(device=device, non_blocking=non_blocking).contiguous(),
            exp_dict=self.exp_dict.to(device=device, non_blocking=non_blocking).contiguous(),
            escape_exps=self.escape_exps.to(device=device, non_blocking=non_blocking).contiguous(),
            block_escape_offsets=self.block_escape_offsets.to(
                device=device, non_blocking=non_blocking
            ).contiguous(),
            group_scales=self.group_scales.to(
                device=device, non_blocking=non_blocking
            ).contiguous(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
            group_size=self.group_size,
            _num_escapes_cached=self._num_escapes_cached,
        )

    def pin_memory(self) -> BitmapFp8GpuWeight:
        """Pin all CPU tensors in page-locked memory for async PCIe H2D streaming."""
        if self.sign_mant.is_cuda:
            return self
        return BitmapFp8GpuWeight(
            sign_mant=self.sign_mant.contiguous().pin_memory(),
            exp_bitmap=self.exp_bitmap.contiguous().pin_memory(),
            exp_dict=self.exp_dict.contiguous().pin_memory(),
            escape_exps=self.escape_exps.contiguous().pin_memory(),
            block_escape_offsets=self.block_escape_offsets.contiguous().pin_memory(),
            group_scales=self.group_scales.contiguous().pin_memory(),
            out_features=self.out_features,
            in_features=self.in_features,
            k_group=self.k_group,
            group_size=self.group_size,
            _num_escapes_cached=self._num_escapes_cached,
        )

    def to_tensors(self, prefix: str = "") -> dict[str, Any]:
        """Return the 6 flat contiguous PyTorch tensors keyed by BitLoom suffix contract."""
        p = f"{prefix}." if prefix else ""
        return {
            f"{p}{TENSOR_SUFFIX_SIGN_MANT}": self.sign_mant.contiguous(),
            f"{p}{TENSOR_SUFFIX_EXP_BITMAP}": self.exp_bitmap.contiguous(),
            f"{p}{TENSOR_SUFFIX_EXP_DICT}": self.exp_dict.contiguous(),
            f"{p}{TENSOR_SUFFIX_ESCAPE_EXPS}": self.escape_exps.contiguous(),
            f"{p}{TENSOR_SUFFIX_BLOCK_OFFSETS}": self.block_escape_offsets.contiguous(),
            f"{p}{TENSOR_SUFFIX_GROUP_SCALES}": self.group_scales.contiguous(),
        }

    def to_flat_arena(self) -> tuple[Any, dict[str, Any]]:
        """Pack all 6 planes into ONE 128B-aligned contiguous ``uint8`` tensor + view metadata.

        Supports ``video-shard-studio`` style streaming offload where an entire layer moves
        across PCIe via a single ``arena.to(device, non_blocking=True)`` call and reconstructs
        zero-copy GPU views via ``BitmapFp8GpuWeight.from_flat_arena(arena_gpu, meta)``.
        """
        import torch  # noqa: PLC0415

        planes = self.to_tensors()
        slices_meta: dict[str, dict[str, Any]] = {}
        cursor = 0
        raw_views: list[tuple[int, int, torch.Tensor]] = []
        for suffix in _ARENA_FIELD_ORDER:
            t = planes[suffix].contiguous()
            nbytes = int(t.numel() * t.element_size())
            off = _align_up(cursor, _ARENA_ALIGN)
            slices_meta[suffix] = {
                "offset": off,
                "nbytes": nbytes,
                "shape": [int(d) for d in t.shape],
            }
            raw_views.append((off, nbytes, t.reshape(-1).view(torch.uint8)))
            cursor = off + nbytes

        total_arena_bytes = _align_up(cursor, _ARENA_ALIGN)
        arena = torch.zeros((total_arena_bytes,), dtype=torch.uint8, device=self.sign_mant.device)
        for off, nbytes, flat_u8 in raw_views:
            if nbytes > 0:
                arena[off : off + nbytes].copy_(flat_u8)

        meta: dict[str, Any] = {
            "out_features": self.out_features,
            "in_features": self.in_features,
            "k_group": self.k_group,
            "group_size": self.group_size,
            "num_escapes": self.num_escapes,
            "total_arena_bytes": total_arena_bytes,
            "slices": slices_meta,
        }
        return arena, meta

    @classmethod
    def from_flat_arena(
        cls,
        arena: Any,
        meta: Mapping[str, Any],
    ) -> BitmapFp8GpuWeight:
        """Zero-copy reconstruct ``BitmapFp8GpuWeight`` views directly onto ``arena``."""
        import torch  # noqa: PLC0415

        if arena.ndim != 1 or arena.dtype != torch.uint8 or not arena.is_contiguous():
            raise ValueError("arena must be a contiguous 1D torch.uint8 tensor")

        dtype_map = {
            TENSOR_SUFFIX_SIGN_MANT: torch.uint8,
            TENSOR_SUFFIX_EXP_BITMAP: torch.uint32,
            TENSOR_SUFFIX_EXP_DICT: torch.uint8,
            TENSOR_SUFFIX_ESCAPE_EXPS: torch.uint8,
            TENSOR_SUFFIX_BLOCK_OFFSETS: torch.uint32,
            TENSOR_SUFFIX_GROUP_SCALES: torch.bfloat16,
        }
        slices = meta["slices"]
        views: dict[str, torch.Tensor] = {}
        for suffix in _ARENA_FIELD_ORDER:
            info = slices[suffix]
            off = int(info["offset"])
            nbytes = int(info["nbytes"])
            shape = tuple(int(d) for d in info["shape"])
            dt = dtype_map[suffix]
            views[suffix] = arena[off : off + nbytes].view(dt).reshape(shape)

        return cls(
            sign_mant=views[TENSOR_SUFFIX_SIGN_MANT],
            exp_bitmap=views[TENSOR_SUFFIX_EXP_BITMAP],
            exp_dict=views[TENSOR_SUFFIX_EXP_DICT],
            escape_exps=views[TENSOR_SUFFIX_ESCAPE_EXPS],
            block_escape_offsets=views[TENSOR_SUFFIX_BLOCK_OFFSETS],
            group_scales=views[TENSOR_SUFFIX_GROUP_SCALES],
            out_features=int(meta["out_features"]),
            in_features=int(meta["in_features"]),
            k_group=int(meta.get("k_group", 256)),
            group_size=int(meta.get("group_size", BITMAP_FP8_GROUP_SIZE)),
            _num_escapes_cached=(
                int(meta["num_escapes"]) if meta.get("num_escapes") is not None else None
            ),
        )

    @classmethod
    def from_pack(
        cls,
        pack: BitmapFp8BlockPack,
        *,
        device: Any = "cpu",
    ) -> BitmapFp8GpuWeight:
        """Zero-loss materialization from a pure-Python/NumPy ``BitmapFp8BlockPack``."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        rows, cols = pack.rows, pack.cols
        num_kb = pack.num_k_blocks
        num_sg = pack.num_scale_groups
        k_group = pack.k_group
        sm_bpb = pack.sign_mant_bytes_per_block
        bm_words = pack.bitmap_words_per_block

        if rows == 0 or cols == 0:
            sm_t = torch.empty((rows, 0, sm_bpb), dtype=torch.uint8, device=device)
            bm_t = torch.empty((rows, 0, bm_words), dtype=torch.uint32, device=device)
            gs_t = torch.empty((rows, 0), dtype=torch.bfloat16, device=device)
        else:
            sm_np = (
                np.frombuffer(pack.sign_mant, dtype=np.uint8).copy().reshape(rows, num_kb, sm_bpb)
            )
            bm_np = (
                np.frombuffer(pack.exp_bitmap, dtype="<u4")
                .astype(np.uint32, copy=True)
                .reshape(rows, num_kb, bm_words)
            )
            gs_i16 = (
                np.frombuffer(pack.group_scales, dtype="<u2")
                .astype(np.uint16, copy=True)
                .view(np.int16)
                .reshape(rows, num_sg)
            )
            sm_t = torch.from_numpy(sm_np).to(device=device).contiguous()
            bm_t = torch.from_numpy(bm_np).to(device=device).contiguous()
            gs_t = torch.from_numpy(gs_i16).view(torch.bfloat16).to(device=device).contiguous()

        dict_np = np.frombuffer(pack.exp_dict, dtype=np.uint8).copy()
        dict_shape = (rows, 3) if pack.per_row_dict else (3,)
        ed_t = torch.from_numpy(dict_np.reshape(dict_shape)).to(device=device).contiguous()
        esc_np = np.frombuffer(pack.escape_exps, dtype=np.uint8).copy()
        ee_t = torch.from_numpy(esc_np).to(device=device).contiguous()
        bo_np = np.asarray(pack.block_escape_offsets, dtype=np.uint32)
        bo_t = torch.from_numpy(bo_np).to(device=device).contiguous()

        return cls(
            sign_mant=sm_t,
            exp_bitmap=bm_t,
            exp_dict=ed_t,
            escape_exps=ee_t,
            block_escape_offsets=bo_t,
            group_scales=gs_t,
            out_features=rows,
            in_features=cols,
            k_group=k_group,
            group_size=pack.group_size,
            _num_escapes_cached=pack.num_escapes,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        prefix: str = "",
        in_features: int | None = None,
        group_size: int = BITMAP_FP8_GROUP_SIZE,
        device: Any = None,
    ) -> BitmapFp8GpuWeight:
        """Zero-conversion loader from exported BitLoom ``bitmap_fp8`` checkpoint tensors."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        sign_mant = _lookup_tensor(tensors, TENSOR_SUFFIX_SIGN_MANT, prefix)
        exp_bitmap = _lookup_tensor(tensors, TENSOR_SUFFIX_EXP_BITMAP, prefix)
        exp_dict = _lookup_tensor(tensors, TENSOR_SUFFIX_EXP_DICT, prefix)
        escape_exps = _lookup_tensor(tensors, TENSOR_SUFFIX_ESCAPE_EXPS, prefix)
        block_offsets = _lookup_tensor(tensors, TENSOR_SUFFIX_BLOCK_OFFSETS, prefix)
        group_scales = _lookup_tensor(tensors, TENSOR_SUFFIX_GROUP_SCALES, prefix)

        if (
            sign_mant is None
            or exp_bitmap is None
            or exp_dict is None
            or escape_exps is None
            or block_offsets is None
            or group_scales is None
        ):
            raise KeyError(
                f"Missing required bitmap_fp8 packed tensors for prefix={prefix!r}; expected "
                f"{TENSOR_SUFFIX_SIGN_MANT}, {TENSOR_SUFFIX_EXP_BITMAP}, "
                f"{TENSOR_SUFFIX_EXP_DICT}, {TENSOR_SUFFIX_ESCAPE_EXPS}, "
                f"{TENSOR_SUFFIX_BLOCK_OFFSETS}, and {TENSOR_SUFFIX_GROUP_SCALES}"
            )

        target_dev = (
            device
            if device is not None
            else (sign_mant.device if hasattr(sign_mant, "device") else "cpu")
        )
        sm_t = torch.as_tensor(sign_mant, dtype=torch.uint8, device=target_dev).contiguous()
        raw_bm = torch.as_tensor(exp_bitmap, device=target_dev).contiguous()
        if raw_bm.dtype == torch.uint16:
            bm_t = raw_bm.view(torch.uint32)
        else:
            bm_t = raw_bm.to(dtype=torch.uint32).contiguous()
        ed_t = torch.as_tensor(exp_dict, dtype=torch.uint8, device=target_dev).contiguous()
        ee_t = torch.as_tensor(escape_exps, dtype=torch.uint8, device=target_dev).contiguous()
        bo_t = torch.as_tensor(block_offsets, dtype=torch.uint32, device=target_dev).contiguous()

        if isinstance(group_scales, np.ndarray) and group_scales.dtype in (np.uint16, np.int16):
            gs_i16 = np.ascontiguousarray(group_scales).view(np.int16)
            gs_t = torch.from_numpy(gs_i16).view(torch.bfloat16).to(device=target_dev).contiguous()
        else:
            raw_gs = torch.as_tensor(group_scales, device=target_dev)
            if raw_gs.dtype in (torch.uint16, torch.int16):
                gs_t = raw_gs.contiguous().view(torch.int16).view(torch.bfloat16)
            else:
                gs_t = raw_gs.to(dtype=torch.bfloat16).contiguous()

        if sm_t.ndim != 3:
            raise ValueError(
                f"sign_mant must be 3D [N, kb, k_group // 2], got shape {tuple(sm_t.shape)}"
            )
        if bm_t.ndim != 3:
            raise ValueError(f"exp_bitmap must be 3D [N, kb, words], got shape {tuple(bm_t.shape)}")
        if ed_t.ndim not in (1, 2):
            raise ValueError(f"exp_dict must be 1D [3] or 2D [N, 3], got shape {tuple(ed_t.shape)}")
        if ee_t.ndim != 1:
            raise ValueError(f"escape_exps must be 1D [(E+1)//2], got shape {tuple(ee_t.shape)}")
        if bo_t.ndim != 1:
            raise ValueError(
                f"block_escape_offsets must be 1D [N * kb + 1], got shape {tuple(bo_t.shape)}"
            )
        if gs_t.ndim != 2:
            raise ValueError(
                f"group_scales must be 2D [N, num_groups], got shape {tuple(gs_t.shape)}"
            )

        out_features = int(sm_t.shape[0])
        num_kb = int(sm_t.shape[1])
        k_group = int(sm_t.shape[2]) * 2
        if k_group not in VALID_K_GROUPS:
            raise ValueError(f"k_group must be one of {VALID_K_GROUPS}, got {k_group}")
        if tuple(bm_t.shape) != (out_features, num_kb, k_group // 16):
            raise ValueError(
                f"exp_bitmap shape {tuple(bm_t.shape)} != ({out_features}, {num_kb}, "
                f"{k_group // 16})"
            )
        if ed_t.ndim == 1 and int(ed_t.shape[0]) != 3:
            raise ValueError(f"1D exp_dict must have shape (3,), got {tuple(ed_t.shape)}")
        if ed_t.ndim == 2 and tuple(ed_t.shape) != (out_features, 3):
            raise ValueError(f"2D exp_dict shape {tuple(ed_t.shape)} != ({out_features}, 3)")
        if int(gs_t.shape[0]) != out_features:
            raise ValueError(
                f"group_scales row count ({gs_t.shape[0]}) != out_features ({out_features})"
            )

        expected_bo_len = out_features * num_kb + 1
        if int(bo_t.shape[0]) != expected_bo_len:
            raise ValueError(
                f"block_escape_offsets length ({bo_t.shape[0]}) != N * kb + 1 ({expected_bo_len})"
            )

        if in_features is not None:
            resolved_in = int(in_features)
        elif int(gs_t.shape[1]) > 1 and int(gs_t.shape[1]) * group_size <= num_kb * k_group:
            resolved_in = int(gs_t.shape[1]) * group_size
        else:
            resolved_in = num_kb * k_group

        if out_features > 0 and resolved_in > 0:
            expected_kb = (resolved_in + k_group - 1) // k_group
            if expected_kb != num_kb:
                raise ValueError(
                    f"in_features={resolved_in} with k_group={k_group} expects {expected_kb} "
                    f"K-blocks, but sign_mant has {num_kb}"
                )
            expected_sg = (resolved_in + group_size - 1) // group_size
            if int(gs_t.shape[1]) not in (expected_sg, 1):
                raise ValueError(
                    f"group_scales shape {tuple(gs_t.shape)} != ({out_features}, {expected_sg})"
                )

        return cls(
            sign_mant=sm_t,
            exp_bitmap=bm_t,
            exp_dict=ed_t,
            escape_exps=ee_t,
            block_escape_offsets=bo_t,
            group_scales=gs_t,
            out_features=out_features,
            in_features=resolved_in,
            k_group=k_group,
            group_size=group_size,
        )

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        prefix: str,
        *,
        in_features: int | None = None,
        group_size: int = BITMAP_FP8_GROUP_SIZE,
        device: Any = "cpu",
    ) -> BitmapFp8GpuWeight:
        """Zero-conversion mmap load of a single layer directly from a ``.safetensors`` file."""
        from safetensors import safe_open  # noqa: PLC0415

        st_device = str(device)
        if st_device == "cuda":
            import torch  # noqa: PLC0415

            st_device = f"cuda:{torch.cuda.current_device()}"

        loaded: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device=st_device) as fh:
            keys = set(fh.keys())
            for suffix in _ARENA_FIELD_ORDER:
                full_key = f"{prefix}.{suffix}" if prefix else suffix
                if full_key not in keys:
                    raise KeyError(f"Tensor {full_key!r} not found in {path}")
                loaded[full_key] = fh.get_tensor(full_key)

        return cls.from_tensors(
            loaded,
            prefix=prefix,
            in_features=in_features,
            group_size=group_size,
            device=device,
        )


@dataclass(frozen=True)
class BitmapFp8BlockArena:
    """Single 128B-aligned contiguous ``uint8`` arena holding all ``bitmap_fp8`` layers of a block.

    Collapses an entire DiT transformer block (e.g. 6 linear layers x 6 planes = 36 tensors) into
    ONE contiguous buffer so streaming offload transfers the full block with a single
    ``cudaMemcpyAsync`` and reconstructs zero-copy GPU ``BitmapFp8GpuWeight`` views.
    """

    arena: Any  # 1D contiguous torch.uint8 tensor
    meta: dict[str, Any]

    @property
    def nbytes(self) -> int:
        return int(self.arena.numel())

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(str(entry["name"]) for entry in self.meta["layers"])

    @property
    def total_params(self) -> int:
        return int(self.meta["total_params"])

    @property
    def total_packed_bytes(self) -> int:
        return int(self.meta["total_packed_bytes"])

    @property
    def total_escapes(self) -> int:
        return int(self.meta.get("total_escapes", 0))

    @property
    def is_pinned(self) -> bool:
        return bool(hasattr(self.arena, "is_pinned") and self.arena.is_pinned())

    def effective_bpw(self) -> float:
        """Physical bits per weight across the full aligned block arena (includes padding)."""
        if self.total_params == 0:
            return 0.0
        return (self.nbytes * 8.0) / self.total_params

    def payload_bpw(self) -> float:
        """Physical bits per weight across raw packed planes (excluding 128B alignment padding)."""
        if self.total_params == 0:
            return 0.0
        return (self.total_packed_bytes * 8.0) / self.total_params

    def compression_ratio(self) -> float:
        """Compression ratio relative to 16-bit dense BF16."""
        bpw = self.effective_bpw()
        return 16.0 / bpw if bpw > 0.0 else 0.0

    def pin_memory(self) -> BitmapFp8BlockArena:
        """Pin the single contiguous CPU arena in page-locked host memory."""
        if getattr(self.arena, "is_cuda", False) or self.is_pinned:
            return self
        return BitmapFp8BlockArena(
            arena=self.arena.contiguous().pin_memory(),
            meta=self.meta,
        )

    def to(self, device: Any, *, non_blocking: bool = False) -> BitmapFp8BlockArena:
        """Transfer the entire block arena to ``device`` in a single memory copy."""
        return BitmapFp8BlockArena(
            arena=self.arena.to(device=device, non_blocking=non_blocking).contiguous(),
            meta=self.meta,
        )

    def unpack_views(self, arena: Any | None = None) -> dict[str, BitmapFp8GpuWeight]:
        """Zero-copy reconstruct all layer ``BitmapFp8GpuWeight`` views onto ``arena``."""
        import torch  # noqa: PLC0415

        buf = self.arena if arena is None else arena
        if buf.ndim != 1 or buf.dtype != torch.uint8 or not buf.is_contiguous():
            raise ValueError("arena must be a contiguous 1D torch.uint8 tensor")
        req_bytes = int(self.meta["total_arena_bytes"])
        if int(buf.numel()) < req_bytes:
            raise ValueError(
                f"Destination arena too small: got {int(buf.numel())} bytes, need {req_bytes}"
            )
        out: dict[str, BitmapFp8GpuWeight] = {}
        for entry in self.meta["layers"]:
            off = int(entry["offset"])
            nbytes = int(entry["nbytes"])
            sub_arena = buf[off : off + nbytes]
            out[str(entry["name"])] = BitmapFp8GpuWeight.from_flat_arena(
                sub_arena, entry["layer_meta"]
            )
        return out

    def copy_into(
        self,
        dst_buffer: Any,
        *,
        non_blocking: bool = True,
    ) -> dict[str, BitmapFp8GpuWeight]:
        """Copy arena into a pre-allocated staging buffer in ONE copy call + zero-copy views."""
        req_bytes = self.nbytes
        if int(dst_buffer.numel()) < req_bytes:
            raise ValueError(
                f"Staging buffer too small: got {int(dst_buffer.numel())} bytes, need {req_bytes}"
            )
        dst_slice = dst_buffer[:req_bytes]
        dst_slice.copy_(self.arena, non_blocking=non_blocking)
        return self.unpack_views(dst_slice)

    @classmethod
    def from_flat_arena(
        cls,
        arena: Any,
        meta: Mapping[str, Any],
    ) -> BitmapFp8BlockArena:
        """Wrap an existing contiguous 1D ``torch.uint8`` tensor and block arena metadata."""
        import torch  # noqa: PLC0415

        if arena.ndim != 1 or arena.dtype != torch.uint8 or not arena.is_contiguous():
            raise ValueError("arena must be a contiguous 1D torch.uint8 tensor")
        req_bytes = int(meta["total_arena_bytes"])
        if int(arena.numel()) < req_bytes:
            raise ValueError(
                f"arena length {int(arena.numel())} < required total_arena_bytes {req_bytes}"
            )
        return cls(arena=arena[:req_bytes], meta=dict(meta))


class PrefetchSlotState(str, Enum):
    """Explicit lifecycle state for one staging slot of :class:`BitmapFp8DoubleBufferPrefetcher`."""

    FREE = "free"
    PREFETCHED = "prefetched"
    ACQUIRED = "acquired"


class _BlockStreamSession:
    """Iterator and context manager guaranteeing slot release on early exit or exception."""

    def __init__(
        self,
        gen: Iterator[tuple[int, dict[str, BitmapFp8GpuWeight]]],
    ) -> None:
        self._gen = gen
        self._closed = False

    def __iter__(self) -> _BlockStreamSession:
        return self

    def __next__(self) -> tuple[int, dict[str, BitmapFp8GpuWeight]]:
        return next(self._gen)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            close_fn = getattr(self._gen, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> _BlockStreamSession:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BitmapFp8DoubleBufferPrefetcher:
    """Ping-pong double-buffered GPU staging prefetcher for Zero-D2H block arena offload.

    Pre-allocates fixed-size contiguous GPU staging slots (eliminating per-block CUDA allocator
    churn) and overlaps Block ``i+1`` single-call ``cudaMemcpyAsync`` on a dedicated
    ``copy_stream`` with Block ``i`` GEMM execution on ``compute_stream``.
    """

    def __init__(
        self,
        max_arena_bytes: int,
        *,
        device: Any = "cuda",
        num_slots: int = 2,
        warn_on_unpinned: bool | None = None,
    ) -> None:
        import torch  # noqa: PLC0415

        if max_arena_bytes <= 0:
            raise ValueError(f"max_arena_bytes must be positive, got {max_arena_bytes}")
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for double buffering, got {num_slots}")

        self.device = torch.device(device)
        self.max_arena_bytes = int(max_arena_bytes)
        self.num_slots = int(num_slots)
        self.staging_buffers = [
            torch.empty((self.max_arena_bytes,), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_slots)
        ]
        self._slot_views: list[dict[str, BitmapFp8GpuWeight] | None] = [None] * self.num_slots
        self._slot_states: list[PrefetchSlotState] = [PrefetchSlotState.FREE] * self.num_slots
        self._slot_streams: list[Any | None] = [None] * self.num_slots
        self._slot_has_done_event: list[bool] = [False] * self.num_slots
        self._slot_in_use: list[bool] = [False] * self.num_slots
        self._is_cuda = self.device.type == "cuda"
        self._warn_on_unpinned = (
            self._is_cuda if warn_on_unpinned is None else bool(warn_on_unpinned)
        )
        self._warned_non_pinned = False
        self.non_pinned_prefetches = 0
        if self._is_cuda:
            self.copy_stream: Any = torch.cuda.Stream(device=self.device)
            self._ready_events: list[Any] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots)
            ]
            self._done_events: list[Any] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots)
            ]
        else:
            self.copy_stream = None
            self._ready_events = []
            self._done_events = []

    @property
    def staging_vram_bytes(self) -> int:
        """Total persistent GPU staging buffer footprint across all ping-pong slots."""
        return self.max_arena_bytes * self.num_slots

    def slot_state(self, slot: int) -> PrefetchSlotState:
        """Return the current :class:`PrefetchSlotState` of ``slot``."""
        return self._slot_states[int(slot) % self.num_slots]

    def reset(self) -> None:
        """Synchronize all active compute/copy events and reset slot tracking to ``FREE``."""
        if self._is_cuda:
            import torch  # noqa: PLC0415

            for i in range(self.num_slots):
                if (
                    self._slot_states[i] == PrefetchSlotState.ACQUIRED
                    and self._slot_streams[i] is not None
                ):
                    self._slot_streams[i].synchronize()
                if self._slot_has_done_event[i]:
                    self._done_events[i].synchronize()
            self.copy_stream.synchronize()
            torch.cuda.current_stream(self.device).synchronize()
        for i in range(self.num_slots):
            self._slot_states[i] = PrefetchSlotState.FREE
            self._slot_views[i] = None
            self._slot_streams[i] = None
            self._slot_has_done_event[i] = False
            self._slot_in_use[i] = False

    def prefetch(
        self,
        block_arena: BitmapFp8BlockArena,
        *,
        slot: int,
    ) -> dict[str, BitmapFp8GpuWeight]:
        """Enqueue async single-arena H2D copy of ``block_arena`` into ``slot``."""
        import torch  # noqa: PLC0415

        slot_idx = int(slot) % self.num_slots
        cur_state = self._slot_states[slot_idx]
        if cur_state != PrefetchSlotState.FREE:
            raise RuntimeError(
                f"Cannot prefetch into staging slot {slot_idx} while in state "
                f"{cur_state.value!r}; release() or reset() required before reuse"
            )
        if block_arena.nbytes > self.max_arena_bytes:
            raise ValueError(
                f"Block arena ({block_arena.nbytes} B) exceeds staging slot capacity "
                f"({self.max_arena_bytes} B)"
            )
        if not getattr(block_arena.arena, "is_cuda", False) and not block_arena.is_pinned:
            self.non_pinned_prefetches += 1
            if self._warn_on_unpinned and not self._warned_non_pinned:
                self._warned_non_pinned = True
                logger.warning(
                    "BitmapFp8DoubleBufferPrefetcher.prefetch() received a non-pinned CPU "
                    "BitmapFp8BlockArena (%d B); async H2D overlap may degrade to synchronous "
                    "staging. Call arena.pin_memory() or pack_bitmap_fp8_block_arena(..., "
                    "pin_memory=True).",
                    block_arena.nbytes,
                )
        if self._is_cuda:
            with torch.cuda.stream(self.copy_stream):
                if self._slot_has_done_event[slot_idx]:
                    self.copy_stream.wait_event(self._done_events[slot_idx])
                views = block_arena.copy_into(self.staging_buffers[slot_idx], non_blocking=True)
                self._ready_events[slot_idx].record(self.copy_stream)
        else:
            views = block_arena.copy_into(self.staging_buffers[slot_idx], non_blocking=False)
        self._slot_views[slot_idx] = views
        self._slot_states[slot_idx] = PrefetchSlotState.PREFETCHED
        return views

    def acquire(
        self,
        slot: int,
        *,
        compute_stream: Any | None = None,
    ) -> dict[str, BitmapFp8GpuWeight]:
        """Wait for ``slot`` H2D transfer on ``compute_stream`` and return zero-copy GPU views."""
        import torch  # noqa: PLC0415

        slot_idx = int(slot) % self.num_slots
        cur_state = self._slot_states[slot_idx]
        views = self._slot_views[slot_idx]
        if cur_state != PrefetchSlotState.PREFETCHED or views is None:
            raise RuntimeError(
                f"Staging slot {slot_idx} cannot be acquired in state {cur_state.value!r} "
                "(expected 'prefetched')"
            )
        if self._is_cuda:
            cstream = (
                compute_stream
                if compute_stream is not None
                else torch.cuda.current_stream(self.device)
            )
            cstream.wait_event(self._ready_events[slot_idx])
            self._slot_streams[slot_idx] = cstream
        self._slot_states[slot_idx] = PrefetchSlotState.ACQUIRED
        return views

    def release(
        self,
        slot: int,
        *,
        compute_stream: Any | None = None,
    ) -> None:
        """Mark ``slot`` reusable once ``compute_stream`` (or ``copy_stream``) finishes."""
        import torch  # noqa: PLC0415

        slot_idx = int(slot) % self.num_slots
        cur_state = self._slot_states[slot_idx]
        if cur_state == PrefetchSlotState.FREE:
            raise RuntimeError(f"Staging slot {slot_idx} is already FREE; cannot release twice")
        if self._is_cuda:
            if cur_state == PrefetchSlotState.ACQUIRED:
                cstream = (
                    compute_stream
                    if compute_stream is not None
                    else (self._slot_streams[slot_idx] or torch.cuda.current_stream(self.device))
                )
                self._done_events[slot_idx].record(cstream)
            else:
                # Unconsumed PREFETCHED lookahead slot cancelled on early loop exit.
                self._done_events[slot_idx].record(self.copy_stream)
            self._slot_has_done_event[slot_idx] = True
        self._slot_in_use[slot_idx] = True
        self._slot_views[slot_idx] = None
        self._slot_streams[slot_idx] = None
        self._slot_states[slot_idx] = PrefetchSlotState.FREE

    def _stream_blocks_gen(
        self,
        blocks: Sequence[BitmapFp8BlockArena],
        *,
        compute_stream: Any | None = None,
    ) -> Iterator[tuple[int, dict[str, BitmapFp8GpuWeight]]]:
        if not blocks:
            return
        self.prefetch(blocks[0], slot=0)
        completed_normally = False
        try:
            for idx in range(len(blocks)):
                cur_slot = idx % self.num_slots
                views = self.acquire(cur_slot, compute_stream=compute_stream)
                try:
                    if idx + 1 < len(blocks):
                        self.prefetch(blocks[idx + 1], slot=(idx + 1) % self.num_slots)
                    yield idx, views
                finally:
                    if self._slot_states[cur_slot] == PrefetchSlotState.ACQUIRED:
                        self.release(cur_slot, compute_stream=compute_stream)
            completed_normally = True
        finally:
            if not completed_normally:
                for s in range(self.num_slots):
                    if self._slot_states[s] == PrefetchSlotState.PREFETCHED:
                        self.release(s)

    def stream_blocks(
        self,
        blocks: Sequence[BitmapFp8BlockArena],
        *,
        compute_stream: Any | None = None,
    ) -> _BlockStreamSession:
        """Iterate ``blocks`` with lookahead async prefetch and guaranteed ``finally`` release."""
        return _BlockStreamSession(self._stream_blocks_gen(blocks, compute_stream=compute_stream))

    iter_blocks = stream_blocks


__all__ = [
    "BITMAP_ESCAPE_CODE",
    "BITMAP_FP8_GROUP_SIZE",
    "BitmapFp8BlockArena",
    "BitmapFp8DoubleBufferPrefetcher",
    "BitmapFp8GpuWeight",
    "FP8_E4M3_MAX",
    "PrefetchSlotState",
    "_ARENA_ALIGN",
    "_ARENA_FIELD_ORDER",
    "_BlockStreamSession",
    "_GPU_ROW_CHUNK",
    "_LOADED_BITMAP_FP8_SO_PATH",
    "_align_up",
    "_lookup_tensor",
    "_pack_layer_planes_layout",
    "_quantize_to_fp8_e4m3_group_torch",
    "csrc_bitmap_fp8_dir",
    "is_bitmap_fp8_cuda_available",
    "load_bitmap_fp8_extension",
    "logger",
    "pack_bitmap_fp8_block_arena",
    "pack_bitmap_fp8_block_arena_numpy",
    "pack_bitmap_fp8_for_gpu",
    "unpack_bitmap_fp8_block_arena_numpy",
    "unpack_bitmap_fp8_from_gpu",
]
